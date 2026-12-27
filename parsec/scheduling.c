/*
 * Copyright (c) 2009-2024 The University of Tennessee and The University
 *                         of Tennessee Research Foundation.  All rights
 *                         reserved.
 * Copyright (c) 2025-2026 NVIDIA Corporation.  All rights reserved.
 */

#include "parsec/runtime.h"
#include "parsec/mca/mca_repository.h"
#include "parsec/mca/sched/sched.h"
#include "parsec/mca/device/device.h"
#include "parsec/profiling_internal.h"
#include "datarepo.h"
#include "parsec/execution_stream.h"
#include "parsec/vpmap.h"
#include "parsec/mca/pins/pins.h"
#include "parsec/os-spec-timing.h"
#include "parsec/remote_dep.h"
#include "parsec/scheduling.h"
#include "parsec/taskpool_merge.h"
#include "parsec/papi_sde.h"

#include "parsec/debug_marks.h"
#include "parsec/ayudame.h"
#include "parsec/constants.h"
#include "parsec/interfaces/dtd/insert_function_internal.h"
#include "parsec/class/list.h"
#include "parsec/utils/debug.h"
#include "parsec/dictionary.h"
#include "parsec/utils/backoff.h"

#include <signal.h>
#if defined(PARSEC_HAVE_STRING_H)
#include <string.h>
#endif /* defined(PARSEC_HAVE_STRING_H) */
#include <sched.h>
#include <sys/types.h>
#if defined(PARSEC_HAVE_ERRNO_H)
#include <errno.h>
#endif  /* defined(PARSEC_HAVE_ERRNO_H) */
#if defined(PARSEC_HAVE_UNISTD_H)
#include <unistd.h>
#endif  /* defined(PARSEC_HAVE_UNISTD_H) */
#if defined(PARSEC_PROF_RUSAGE_EU) && defined(PARSEC_HAVE_GETRUSAGE) && defined(PARSEC_HAVE_RUSAGE_THREAD) && !defined(__bgp__)
#include <sys/time.h>
#include <sys/resource.h>

static void parsec_rusage_per_es(parsec_execution_stream_t* es, bool print)
{
    struct rusage current;
    getrusage(RUSAGE_THREAD, &current);
    if( print ) {
        double usr, sys;

        usr = ((current.ru_utime.tv_sec - es->_es_rusage.ru_utime.tv_sec) +
               (current.ru_utime.tv_usec - es->_es_rusage.ru_utime.tv_usec) / 1000000.0);
        sys = ((current.ru_stime.tv_sec - es->_es_rusage.ru_stime.tv_sec) +
               (current.ru_stime.tv_usec - es->_es_rusage.ru_stime.tv_usec) / 1000000.0);

        parsec_inform(
                      "Resource Usage Exec. Unit VP: %i Thread: %i (Core %i, socket %i)\n"
                      "-------------------------------------------------------------\n"
                      "User Time   (secs)          : %10.3f\n"
                      "System Time (secs)          : %10.3f\n"
                      "Total Time  (secs)          : %10.3f\n"
                      "Minor Page Faults           : %10ld\n"
                      "Major Page Faults           : %10ld\n"
                      "Swap Count                  : %10ld\n"
                      "Voluntary Context Switches  : %10ld\n"
                      "Involuntary Context Switches: %10ld\n"
                      "Block Input Operations      : %10ld\n"
                      "Block Output Operations     : %10ld\n"
                      "Maximum Resident Memory     : %10ld\n"
                      "=============================================================\n"
                      , es->virtual_process->vp_id, es->th_id, es->core_id, es->socket_id,
                      usr, sys, usr + sys,
                      (current.ru_minflt  - es->_es_rusage.ru_minflt), (current.ru_majflt  - es->_es_rusage.ru_majflt),
                      (current.ru_nswap   - es->_es_rusage.ru_nswap) , (current.ru_nvcsw   - es->_es_rusage.ru_nvcsw),
                      (current.ru_inblock - es->_es_rusage.ru_inblock), (current.ru_oublock - es->_es_rusage.ru_oublock),
                      current.ru_maxrss);

    }
    es->_es_rusage = current;
    return;
}
#define parsec_rusage_per_es(eu, b) do { if(parsec_want_rusage > 1) parsec_rusage_per_es(eu, b); } while(0)
#else
#define parsec_rusage_per_es(eu, b) do {} while(0)
#endif /* defined(PARSEC_HAVE_GETRUSAGE) defined(PARSEC_PROF_RUSAGE_EU) */

#if 0
/*
 * Disabled by now.
 */
int __parsec_context_wait_task( parsec_execution_stream_t* es,
                                parsec_task_t* task )
{
    (void)es;
    switch(task->status) {
    case PARSEC_TASK_STATUS_NONE:
#if defined(PARSEC_DEBUG_NOISIER)
        char tmp[MAX_TASK_STRLEN];
        parsec_debug_verbose(5, parsec_debug_output, "thread %d of VP %d Execute %s\n", es->th_id, es->virtual_process->vp_id,
                             parsec_task_snprintf(tmp, MAX_TASK_STRLEN, task));
#endif
        return -1;

    case PARSEC_TASK_STATUS_PREPARE_INPUT:
        task->status = PARSEC_TASK_STATUS_EVAL;
        break;
    case PARSEC_TASK_STATUS_EVAL:
        task->status = PARSEC_TASK_STATUS_HOOK;
        break;
    case PARSEC_TASK_STATUS_HOOK:
        task->status = PARSEC_TASK_STATUS_PREPARE_OUTPUT;
        break;
    case PARSEC_TASK_STATUS_PREPARE_OUTPUT:
        task->status = PARSEC_TASK_STATUS_COMPLETE;
        break;
    case PARSEC_TASK_STATUS_COMPLETE:
        break;
    }
    return -1;
}
#endif

/** Hand back the readers __parsec_execute() took on a task's host inputs. Idempotent. */
static void parsec_task_unpin_inputs( parsec_task_t* task )
{
    uint32_t mask = task->pinned_input_mask;

    task->pinned_input_mask = 0;
    for( int i = 0; mask >> i; i++ ) {
        if( !((1U << i) & mask) ) continue;
        parsec_device_data_copy_unpin_reader(task->data[i].data_in);
    }
}

int __parsec_execute( parsec_execution_stream_t* es,
                      parsec_task_t* task )
{
    const parsec_task_class_t* tc = task->task_class;
    int rc;
#if defined(PARSEC_DEBUG_NOISIER)
    char tmp[MAX_TASK_STRLEN];
    parsec_task_snprintf(tmp, MAX_TASK_STRLEN, task);
#endif
    PARSEC_AYU_TASK_RUN(es->th_id, task);

    rc = parsec_select_best_device(task);
    if( PARSEC_ERROR == rc ) return PARSEC_HOOK_RETURN_ERROR;

    /* The inputs only had to hold the latest value when the dependencies were
     * built. The device is known now: a flow that is only read gets the copy it
     * reaches fastest, unless another flow of the task writes the same data. */
    for( int i = 0; i < task->task_class->nb_flows; i++ ) {
        parsec_data_copy_t *closest;
        int aliased = 0;
        if( NULL == task->task_class->in[i] ) continue;
        if( PARSEC_FLOW_ACCESS_READ != (PARSEC_FLOW_ACCESS_MASK & task->task_class->in[i]->flow_flags) ) continue;
        if( (NULL == task->data[i].data_in) || (NULL != task->data[i].data_out) ) continue;
        for( int j = i + 1; j < task->task_class->nb_flows; j++ ) {
            aliased |= (NULL != task->task_class->in[j]) && (NULL != task->data[j].data_in) &&
                       (PARSEC_FLOW_ACCESS_WRITE & task->task_class->in[j]->flow_flags) &&
                       (task->data[j].data_in->original == task->data[i].data_in->original);
        }
        if( aliased ) continue;
        closest = parsec_device_closest_copy(task->selected_device, task->data[i].data_in);
        if( NULL != closest ) {
            PARSEC_DATA_COPY_RELEASE(task->data[i].data_in);
            task->data[i].data_in = closest;
        }
    }
#if defined(PARSEC_HAVE_DEV_CUDA_SUPPORT) || defined(PARSEC_HAVE_DEV_HIP_SUPPORT) || \
    defined(PARSEC_HAVE_DEV_LEVEL_ZERO_SUPPORT)
    /* A pushout is planned when the task that wrote the value completes,
     * from the successors it knows about. One that came later, or that
     * ended up reading elsewhere than expected, finds the value on an
     * accelerator the device it runs on cannot read: ask the owner to write
     * it back to the host, and try again once it has. Nothing has been
     * touched yet, so there is nothing to undo before leaving. */
    int waiting_for_writeback = 0;
    for( int i = 0; i < task->task_class->nb_flows; i++ ) {
        if( NULL == task->task_class->in[i] ) continue;
        if( NULL == task->data[i].data_in ) continue;
        if( PARSEC_FLOW_ACCESS_NONE == (PARSEC_FLOW_ACCESS_MASK & task->task_class->in[i]->flow_flags) )  continue;
        if( parsec_device_copy_needs_writeback(task->selected_device, task->data[i].data_in) ) {
            int rc_writeback = parsec_device_request_writeback(es, task->data[i].data_in, task, i);
            /* A value that cannot be brought back is reported below, where the
             * flow it belongs to is known. */
            if( PARSEC_ERR_NOT_SUPPORTED == rc_writeback ) continue;
            if( PARSEC_SUCCESS != rc_writeback ) return PARSEC_HOOK_RETURN_ERROR;
            waiting_for_writeback = 1;
        }
    }
    if( waiting_for_writeback ) return PARSEC_HOOK_RETURN_AGAIN;
#endif  /* accelerator support */

    if( PARSEC_DEV_IS_GPU(task->selected_device->type) ) {
        /* counting load on CPU is useless because it would move from 0->1->0 during the span of execute.
         * If we run get_best_device, the caller core is available to run a task, so directly using time_estimate with a 0 base is accurate. */
        parsec_atomic_fetch_add_int64(&task->selected_device->device_load, task->load);
    }
    else {
        /* For every input flow, check if we received a GPU copy, and revert to the
         * CPU copy since this is a CPU hook. Note: at this point copy versions
         * should be synchronized already from a pushout. */
        for( int i = 0; i < task->task_class->nb_flows; i++ ) {
            /* Ignore output-only flows */
            if( NULL == task->task_class->in[i] ) continue;
            /* Make sure data_in is not NULL */
            if( NULL == task->data[i].data_in ) continue;
            if( PARSEC_FLOW_ACCESS_NONE == (PARSEC_FLOW_ACCESS_MASK & task->task_class->in[i]->flow_flags) )  continue;  /* control flow */

            parsec_data_copy_t* copy = task->data[i].data_in;
            if(parsec_mca_device_is_gpu(copy->device_index)) {
                /* A copy whose device reclaimed its memory has nothing to read
                 * from, and the mirror it was emptied into is the only place its
                 * value survives. That mirror holds the version the copy still
                 * claims, so it stands in for it here as any shared copy would.
                 * The state of the device copy says nothing about that: it is
                 * invalid while its device refills it or empties it, and what
                 * matters is that the mirror is valid and holds the same version. */
                if( NULL == copy->original || NULL == copy->original->device_copies[0] ) {
                    char task_str[MAX_TASK_STRLEN];
                    parsec_fatal("Task %s is about to read flow %s on device %d:%s from copy %p, which "
                                 "has no host mirror: whoever took it off its accelerator left the "
                                 "value nowhere a CPU body can read it.",
                                 parsec_task_snprintf(task_str, MAX_TASK_STRLEN, task),
                                 task->task_class->in[i]->name,
                                 task->selected_device->device_index, task->selected_device->name,
                                 copy);
                }
                assert(PARSEC_DATA_COHERENCY_INVALID != copy->original->device_copies[0]->coherency_state);
                /* A PARSEC_FLOW_CONCURRENT_WRITE flow shares its copy with the other tasks of its
                 * run (DTD's PARSEC_ATOMIC_WRITE): those that executed on the host before this one
                 * have written the host copy and bumped its version. It may be ahead of the copy
                 * this task was handed, never behind. */
                assert((copy->version == copy->original->device_copies[0]->version) ||
                       ((PARSEC_FLOW_CONCURRENT_WRITE & task->task_class->in[i]->flow_flags) &&
                        (copy->version < copy->original->device_copies[0]->version)));
                task->data[i].data_in = copy->original->device_copies[0];
                PARSEC_DATA_COPY_RETAIN(task->data[i].data_in);
                PARSEC_DATA_COPY_RELEASE(copy);
            }
#if defined(PARSEC_HAVE_DEV_CUDA_SUPPORT) || defined(PARSEC_HAVE_DEV_HIP_SUPPORT) || \
    defined(PARSEC_HAVE_DEV_LEVEL_ZERO_SUPPORT)
            /* The body is about to read these bytes, and a write-back coming
             * down from an accelerator would land on the very same host mirror.
             * Say that the mirror is being read, for as long as that is true.
             * Remember the flows rather than look for them again afterwards, so
             * what is handed back cannot drift from what was taken.
             *
             * Without an accelerator nothing writes back to a host copy, and
             * the count is not needed here to keep a writer away from a running
             * task either: DTD counts its own local readers until they complete.
             * So skip the two atomic operations per input flow, on a counter
             * that every reader of the same data shares. The readers that DTD
             * does not count itself, the communication engine and the
             * forwarders, are pinned on their own paths.
             */
            assert(i < MAX_PARAM_COUNT);
            if( parsec_device_data_copy_pin_reader(task->data[i].data_in) ) {
                task->pinned_input_mask |= (1U << i);
            }
#endif  /* accelerator support */
        }
    }

#if defined(PARSEC_DEBUG_NOISIER)
    char tmp2[4096]; int len = 0;
    len += snprintf(&tmp2[len], 4096-len, "Thread %2d:%d\tExecute %s\tchore[%d] dev %d:%s",
                    es->th_id, es->virtual_process->vp_id,
                    tmp, task->selected_chore,
                    task->selected_device->device_index, task->selected_device->name);
    for( int i = 0; parsec_debug_verbose > 5 && i < task->task_class->nb_flows; i++ ) {
        parsec_data_copy_t* copy = task->data[i].data_in;
        if( NULL == copy ) continue; /* Make sure data_in is not NULL */
        if( NULL == task->task_class->in[i] ) continue; /* Ignore output-only flows */
        if( PARSEC_FLOW_ACCESS_NONE == (PARSEC_FLOW_ACCESS_MASK & task->task_class->in[i]->flow_flags) )  continue;  /* control flow */
        len += snprintf(&tmp2[len], 4096-len, "\n\t  Data[%d] key %llx\ton dev:%d version:%d readers:%d ptr:%p", i, copy->original->key, copy->device_index, copy->version, copy->readers, copy->device_private);
    }
    PARSEC_DEBUG_VERBOSE(5, parsec_debug_output, "%s", tmp2);
#endif

    parsec_hook_t *hook = tc->incarnations[task->selected_chore].hook;
    assert( NULL != hook );
    /* Read the device the task runs on now: once the hook returns, the task
     * may no longer name it. A GPU that gives up on a task, or declines it,
     * cleans it out and forgets its device, and a task handed back to the
     * scheduler may already have been given another one by another thread.
     */
    parsec_device_module_t *dev = task->selected_device;
    assert( NULL != dev );
#if defined(PARSEC_PROF_TRACE) && defined(PARSEC_PROF_PINS)
    /* A hook can run another task on this stream before it returns. */
    parsec_profiling_stream_t *stream = es->es_profile;
    parsec_exec_profile_t outer;
    if( NULL != stream ) {
        outer = stream->exec;
        stream->exec.end_key = -1;
    }
#endif
    PARSEC_PINS(es, EXEC_BEGIN, task);
    rc = hook( es, task );
#if defined(PARSEC_PROF_TRACE) && defined(PARSEC_PROF_PINS)
    if( NULL != stream ) {
        parsec_profile_exec_end(stream, rc, PARSEC_PROFILING_EVENT_TIME_AT_START);
        stream->exec = outer;
    }
#endif
    /* On ASYNC another thread may already have released the task. No
     * callback that needs the task itself can run here (#908). */
    if( PARSEC_HOOK_RETURN_ASYNC == rc )
        return rc;

    /* A body that declines is not reading anything either, and will pin again
     * when tried afresh. A body that returned ASYNC is still reading, and is
     * not handled here: its pins stay until the task is completed.
     */
    parsec_task_unpin_inputs(task);
#if defined(PARSEC_PROF_TRACE)
    task->prof_info.task_return_code = rc;
#endif
    PARSEC_PINS(es, EXEC_END, task);

    assert( PARSEC_HOOK_RETURN_NEXT != rc );
    /* Let's assume everything goes just fine */
    task->status = PARSEC_TASK_STATUS_COMPLETE;
    if(!PARSEC_DEV_IS_GPU(dev->type)) {
        /* accelerators count their own executed tasks */
        parsec_atomic_fetch_inc_int64((int64_t*)&dev->executed_tasks);
    }

    return rc;
}

/* Update the number of runtime associated activities. When this counter
 * reaches zero the taskpool is considered as completed, and all
 * resources will be marked for release. It should be noted that for as long
 * as the DSL might add additional tasks into the taskpool, it should hold
 * one reference to the runtime activities, preventing the runtime from
 * completing the taskpool too early.
 */
int parsec_taskpool_update_runtime_nbtask(parsec_taskpool_t *tp, int32_t nb_tasks)
{
    tp->tdm.module->taskpool_addto_runtime_actions(tp, nb_tasks);
    return 0;
}

static inline int all_tasks_done(parsec_context_t* context)
{
    return (context->active_taskpools == 0);
}

#if !defined(NDEBUG)
/* The number of execution streams that hold task-count decrements for tp. A
 * taskpool cannot be detected as terminated while one does: the published
 * count includes the decrements the streams hold. A stream that held decrements
 * and then cancelled them all (a DTD insertion) still points to the taskpool,
 * with nothing held. The streams are read while they run: only call this for a
 * taskpool whose termination has been detected, which no stream can start
 * holding decrements for. */
static int parsec_taskpool_nb_tasks_streams_holding(const parsec_context_t *context,
                                                    const parsec_taskpool_t *tp)
{
    int nb_holding = 0;

    for( int32_t vp_id = 0; vp_id < context->nb_vp; vp_id++ ) {
        const parsec_vp_t *vp = context->virtual_processes[vp_id];
        for( int32_t th_id = 0; th_id < vp->nb_cores; th_id++ ) {
            const parsec_execution_stream_t *es = vp->execution_streams[th_id];
            if( tp == *(const parsec_taskpool_t * volatile *)&es->nb_tasks_deferred_tp &&
                0 != *(const volatile int32_t *)&es->nb_tasks_deferred ) {
                nb_holding++;
            }
        }
    }
    return nb_holding;
}
#endif  /* !defined(NDEBUG) */

static void parsec_taskpool_complete_now(parsec_taskpool_t *tp)
{
    /* Let the later taskpools have the tiles before anything the completion
     * callback might add to the context is queued behind this one. */
    parsec_merge_taskpool_terminated(tp);
    if( NULL != tp->on_complete ) {
        (void)tp->on_complete( tp, tp->on_complete_data );
    }
    (void)parsec_atomic_fetch_dec_int32( &(tp->context->active_taskpools) );
    PARSEC_PINS_TASKPOOL_FINI(tp);
}

/* Whether this thread is inside a runtime-critical section: the progress of the
 * communication engine, or the management of a device. Such a thread serves
 * everybody else, and it must not run what it does not know the length of, nor
 * what may wait for the very thing it is supposed to progress. */
static inline int parsec_thread_is_runtime_critical(void)
{
    const parsec_execution_stream_t *es = parsec_my_execution_stream();
    return (NULL != es) && (es->runtime_critical > 0);
}

void parsec_taskpool_termination_detected(parsec_taskpool_t *tp)
{
    /* A stream that still holds decrements for tp, and publishes them later,
     * would do it into a taskpool that has ended, and may be freed. This is
     * what a thread that returns to its caller without publishing causes. */
    assert( 0 == parsec_taskpool_nb_tasks_streams_holding(tp->context, tp) );
    if( (NULL != tp->on_complete) && (0 == (tp->on_complete_flags & PARSEC_TASKPOOL_CB_NONBLOCKING)) &&
        parsec_thread_is_runtime_critical() ) {
        /* The callback is the user's: it may take as long as it wants, block, or wait
         * for another taskpool, which needs this very thread to make progress. Leave it
         * to a compute stream, and keep the taskpool, and the context, from ending
         * meanwhile: the termination detector may release its own reference as soon as
         * we return, and publish the taskpool as terminated. */
        parsec_context_t *context = tp->context;
        PARSEC_OBJ_RETAIN(tp);
        (void)parsec_atomic_fetch_inc_int32(&tp->completion_pending);
        parsec_atomic_lock(&context->deferred_completions.lock);
        tp->deferred_completion_next = context->deferred_completions.lifo_head;
        context->deferred_completions.lifo_head = tp;
        (void)parsec_atomic_fetch_inc_int32(&context->deferred_completions.count);
        parsec_atomic_unlock(&context->deferred_completions.lock);
        return;
    }
    parsec_taskpool_complete_now(tp);
}

int parsec_context_complete_deferred(parsec_execution_stream_t *es)
{
    parsec_context_t *context = es->virtual_process->parsec_context;
    parsec_taskpool_t *tp;
    int nb_completed = 0;

    if( es->runtime_critical > 0 )
        return 0;
    /* One at a time: a callback may wait for another taskpool, whose own callback
     * is among the ones left here, and a thread that takes them all away would
     * leave it nothing to wait for. */
    while( 0 != context->deferred_completions.count ) {
        parsec_atomic_lock(&context->deferred_completions.lock);
        tp = context->deferred_completions.lifo_head;
        if( NULL != tp ) {
            context->deferred_completions.lifo_head = tp->deferred_completion_next;
            tp->deferred_completion_next = NULL;
            (void)parsec_atomic_fetch_dec_int32(&context->deferred_completions.count);
        }
        parsec_atomic_unlock(&context->deferred_completions.lock);
        if( NULL == tp ) break;

        parsec_taskpool_complete_now(tp);
        /* Whoever waits for the taskpool may go on from here; our reference keeps it alive */
        parsec_atomic_wmb();
        (void)parsec_atomic_fetch_dec_int32(&tp->completion_pending);
        PARSEC_OBJ_RELEASE(tp);
        nb_completed++;
    }
    return nb_completed;
}

/* A taskpool is over when its termination detector says so, and the callback that
 * was handed to a compute stream (if any) has been called. The state comes first:
 * the callback is handed over before it is published. */
static inline int parsec_taskpool_is_over(parsec_taskpool_t *tp)
{
    if( tp->tdm.module->taskpool_state(tp) != PARSEC_TERM_TP_TERMINATED )
        return 0;
    parsec_atomic_rmb();
    return 0 == tp->completion_pending;
}

parsec_sched_module_t *parsec_current_scheduler           = NULL;
static parsec_sched_base_component_t *scheduler_component = NULL;

void parsec_remove_scheduler( parsec_context_t *parsec )
{
    if( NULL != parsec_current_scheduler ) {
        parsec_current_scheduler->module.remove( parsec );
        assert( NULL != scheduler_component );
        mca_component_close( (mca_base_component_t*)scheduler_component );
        parsec_current_scheduler = NULL;
        scheduler_component = NULL;
    }
}

int parsec_set_scheduler( parsec_context_t *parsec )
{
    mca_base_component_t **scheds;
    mca_base_module_t    *new_scheduler = NULL;
    mca_base_component_t *new_component = NULL;

    assert(NULL == parsec_current_scheduler);
    scheds = mca_components_open_bytype_in( parsec->overlay, "sched" );
    mca_components_query(scheds,
                         &new_scheduler,
                         &new_component);
    mca_components_close(scheds);

    if( NULL == new_scheduler ) {
        return PARSEC_ERROR;
    }

    parsec_remove_scheduler( parsec );
    parsec_current_scheduler   = (parsec_sched_module_t*)new_scheduler;
    scheduler_component = (parsec_sched_base_component_t*)new_component;

    parsec_debug_verbose(4, parsec_debug_output, " Installing scheduler %s", parsec_current_scheduler->component->base_version.mca_component_name);
    PROFILING_SAVE_sINFO("sched", (char *)parsec_current_scheduler->component->base_version.mca_component_name);

    parsec_current_scheduler->module.install( parsec );
    return PARSEC_SUCCESS;
}

/*
 * Dispatch a ring of tasks to the requested execution stream, using the provided
 * distance. This function provides little benefit by itself, but it allows to
 * have a common place where tasks can be seen before being delivered to the
 * scheduler.
 *
 * In general, this is where we end up after the release_dep_fct is called and
 * generates a readylist.
 */
inline int
__parsec_schedule(parsec_execution_stream_t* es,
                  parsec_task_t* tasks_ring,
                  int32_t distance)
{
    int ret;
#ifdef PARSEC_PROF_PINS
    parsec_execution_stream_t* local_es = parsec_my_execution_stream();
#endif  /* PARSEC_PROF_PINS */

    /* We should be careful which es we put the PINS event into, as the profiling streams
     * are not thread-safe. Here we really want the profiling to be generated into the
     * local stream and not into the stream where we try to enqueue the task into (operation
     * which is thread safe)*/
    PARSEC_PINS(local_es, SCHEDULE_BEGIN, tasks_ring);

#if defined(PARSEC_DEBUG_PARANOID) || defined(PARSEC_DEBUG_NOISIER)
    {
        parsec_task_t* task = tasks_ring;
        char task_string[MAX_TASK_STRLEN];

        do {
            (void)parsec_task_snprintf(task_string, MAX_TASK_STRLEN, task);
#if defined(PARSEC_DEBUG_PARANOID)
            const struct parsec_flow_s* flow;
            for( int i = 0; NULL != (flow = task->task_class->in[i]); i++ ) {
                if( PARSEC_FLOW_ACCESS_NONE == (flow->flow_flags & PARSEC_FLOW_ACCESS_MASK) ) continue;
                if( NULL != task->data[flow->flow_index].source_repo_entry ) {
                    if( NULL == task->data[flow->flow_index].data_in ) {
                        PARSEC_DEBUG_VERBOSE(10, parsec_debug_output, "Task %s has flow %s data_repo != NULL but a data == NULL (%s:%d)",
                                             task_string,
                                             flow->name, __FILE__, __LINE__);
                    }
                }
            }
#endif  /* defined(PARSEC_DEBUG_PARANOID) */
            PARSEC_DEBUG_VERBOSE(10, parsec_debug_output,  "thread %d of VP %d Schedules %s (distance %d)",
                                 es->th_id, es->virtual_process->vp_id,
                                 task_string, distance );
            task = (parsec_task_t*)task->super.list_next;
        } while ( task != tasks_ring );
    }
#endif  /* defined(PARSEC_DEBUG_PARANOID) || defined(PARSEC_DEBUG_NOISIER) */

#if defined(PARSEC_PAPI_SDE)
    {
        int len = 0;
        parsec_task_t *task = tasks_ring;
        _LIST_ITEM_ITERATOR(task, &task->super, item, {len++; });
        PARSEC_PAPI_SDE_COUNTER_ADD(PARSEC_PAPI_SDE_TASKS_ENABLED, len);
    }
#endif  /* defined(PARSEC_PAPI_SDE) */

    ret = parsec_current_scheduler->module.schedule(es, tasks_ring, distance);

    PARSEC_PINS(local_es, SCHEDULE_END, tasks_ring);

    return ret;
}

/*
 * Schedule an array of rings of tasks with one entry per virtual process.
 * If an execution stream is provided, this function removes the highest
 * priority task (assuming the ring is ordered, or the first task otherwise)
 * from the local VP ring and stores it in submission_es->next_task. This
 * one-element private queue is consumed before the scheduler is queried, so
 * the task stays local and avoids a scheduler round trip. It is also invisible
 * to every other execution stream until submission_es consumes or explicitly
 * flushes it. Once code commits the stream to blocking or long-lived progress
 * work, such as GPU management, it must flush this private slot to avoid
 * delaying ready work. A path that hands work to an existing manager and
 * returns to normal selection should retain the private task.
 * Everything else gets pushed into the execution stream 0 of the corresponding
 * virtual process.
 * If the provided execution stream is NULL, all tasks are delivered to their
 * respective vp.
 *
 * Beware, as the manipulation of next_task is not protected, an execution
 * stream should never be used concurrently in two call to this function (or
 * a thread should never `borrow` an execution stream for this call).
 */
int __parsec_schedule_vp(parsec_execution_stream_t* submission_es,
                         parsec_task_t** task_rings,
                         int32_t distance)
{
    parsec_execution_stream_t *target_es,
                              *es = (NULL == submission_es ? parsec_my_execution_stream() : submission_es);
    int ret = 0;

    if( NULL == submission_es || !parsec_runtime_keep_highest_priority_task ||
        distance || NULL == submission_es->scheduler_object /* not the communication thread */ ) {
        parsec_context_t* context = es->virtual_process->parsec_context;
        for(int vp = 0; vp < context->nb_vp; vp++ ) {
            parsec_task_t* ring = task_rings[vp];
            if( NULL == ring ) continue;

            target_es = context->virtual_processes[vp]->execution_streams[0];

            ret = __parsec_schedule(target_es, ring, distance);
            if( 0 != ret )
                return ret;

            task_rings[vp] = NULL;  /* remove the tasks already scheduled */
        }
        return ret;
    }
#if  defined(PARSEC_DEBUG_PARANOID)
    /* As the setting of the next_task is not protected no thread should call
     * this function with a stream other than its own (with a distance 0). */
    assert( (parsec_my_execution_stream() == submission_es) );
#endif  /* defined(PARSEC_DEBUG_PARANOID) */

    parsec_context_t* context = submission_es->virtual_process->parsec_context;
    for(int vp = 0; vp < context->nb_vp; vp++ ) {
        parsec_task_t* ring = task_rings[vp];
        if( NULL == ring ) continue;

        target_es = context->virtual_processes[vp]->execution_streams[0];

        if( vp == submission_es->virtual_process->vp_id ) {
            if( NULL == submission_es->next_task ) {
                /* Reserve one local ready task outside the scheduler. The
                 * execution stream will consume it before scheduler selection,
                 * or expose it with __parsec_schedule_flush_private() before
                 * entering work that delays normal task selection.
                 */
                submission_es->next_task = ring;
                ring = (parsec_task_t*)parsec_list_item_ring_chop(&ring->super);
                /* next_task may be flushed through __parsec_schedule(), which
                 * requires even a single task to be a valid ring.
                 */
                PARSEC_LIST_ITEM_SINGLETON(submission_es->next_task);
                if( NULL == ring ) {
                    task_rings[vp] = NULL;  /* remove the tasks already scheduled */
                    continue;
                }
            }
            /* Beware we are changing the submission execution stream for the local vp */
            target_es = submission_es;
        }
        ret = __parsec_schedule(target_es, ring, distance);
        if( 0 != ret )
            return ret;

        task_rings[vp] = NULL;  /* remove the tasks already scheduled */
    }
    return ret;
}

/* Move the task reserved in es->next_task back to the scheduler. The slot is
 * private to es, and __parsec_schedule_vp() keeps its task as a singleton ring
 * so it can be passed directly to __parsec_schedule(). A stream without a
 * scheduler (the communication thread) never keeps a task: its slot holds no
 * valid pointer.
 */
int __parsec_schedule_flush_private( parsec_execution_stream_t* es )
{
    parsec_task_t* task = es->next_task;
    if( (NULL != es->scheduler_object) && (NULL != task) ) {
        es->next_task = NULL;
        return __parsec_schedule(es, task, 0);
    }
    return PARSEC_SUCCESS;
}

/**
 * @brief Reschedule a task on some resource.
 *
 * @details The function reschedules a task, by trying to locate it as closer
 *          as possible to the current execution unit. If no available
 *          execution unit was found, the task is rescheduled on the same
 *          execution unit. To find the most appropriate execution unit
 *          we start from the next execution unit after the current one, and
 *          iterate over all existing execution units (in the current VP,
 *          then on the next VP and so on).
 *
 * @param [IN] es, the start execution_stream (normal it is the current one).
 * @param [IN] task, the task to be rescheduled, alone: whatever list it is
 *             still linked to is ignored.
 *
 * @return parsec scheduling return code
 */
int __parsec_reschedule(parsec_execution_stream_t* es, parsec_task_t* task)
{
    parsec_context_t* context = es->virtual_process->parsec_context;
    parsec_vp_t* vp_context = es->virtual_process;

    int vp, start_vp = vp_context->vp_id;
    int start_eu = (es->th_id + 1) % context->virtual_processes[start_vp]->nb_cores;

    /* __parsec_schedule() takes a ring, and a task coming back from a device or
     * from an earlier trip through a scheduler queue still has the links it had
     * there. */
    PARSEC_LIST_ITEM_SINGLETON(task);
    vp = start_vp;
    do {
        if( 1 != context->virtual_processes[vp]->nb_cores ) {
            return __parsec_schedule(context->virtual_processes[vp]->execution_streams[start_eu], task, 0);
        }
        else if ( context->virtual_processes[vp]->vp_id != vp_context->vp_id ) {
            /* VP contains only one EU, and it's not my VP, so not me */
            return __parsec_schedule(context->virtual_processes[vp]->execution_streams[0], task, 0);
        }
        start_eu = 0;  /* with the exception of the first es, we always iterate from 0 */
        vp = (vp + 1) % context->nb_vp;
    } while( vp != start_vp );
    /* no luck so far, let's reschedule the task on the same execution unit */
    return __parsec_schedule(es, task, 0);
}

int __parsec_complete_execution( parsec_execution_stream_t *es,
                                 parsec_task_t *task )
{
    int rc = 0;
    const bool resuming = PARSEC_TASK_STATUS_WRITEBACK_DONE == task->status;
    uint32_t held_mask;
    parsec_data_copy_t *held_outputs[MAX_PARAM_COUNT];

    /* complete execution PINS event includes the preparation of the
     * output and the and the call to complete_execution.
     */
    if( !resuming ) {
        PARSEC_PINS(es, COMPLETE_EXEC_BEGIN, task);
    }

    if( !resuming && task->selected_device /* not set for startup tasks */
     && PARSEC_DEV_IS_GPU(task->selected_device->type) /* load not counted on CPU devices, see the task_load add comment */ ) {
        parsec_atomic_fetch_add_int64(&task->selected_device->device_load, -task->load);
        assert(task->selected_device->device_load >= 0);
    }

    /* The outputs a device kept alive for this completion: the successors have
     * their own reference once it has run. The copies are taken now, as the
     * preparation of the outputs, and then the completion, may replace the ones
     * the task has with others (the host copy, for a flow that leaves the
     * device), which are not the ones held. */
    held_mask = task->held_output_mask;
    if( 0 != held_mask ) {
        task->held_output_mask = 0;
        for( int i = 0; held_mask >> i; i++ ) {
            if( (1U << i) & held_mask ) held_outputs[i] = task->data[i].data_out;
        }
    }

    if( !resuming && NULL != task->task_class->prepare_output ) {
        task->task_class->prepare_output( es, task );
    }

    /* Where a body that returned ASYNC is finally done with its inputs. This
     * has to happen before the completion: releasing the dependencies hands
     * every input back, and the last reference to a copy may be dropped there
     * by a successor or by the communication engine, leaving nothing to unpin.
     */
    parsec_task_unpin_inputs(task);

    /* A merged taskpool releases the tiles of the task once its successors
     * are given theirs, and before release_task can terminate the taskpool. */
    if( PARSEC_TASKPOOL_IS_MERGED(task->taskpool) )
        rc = parsec_merge_complete_execution( es, task );
    else if( NULL != task->task_class->complete_execution )
        rc = task->task_class->complete_execution( es, task );

    /* A PTG completion with pending final writes has not released its
     * successors. The last write schedules the task for retirement; only
     * the references saved by this invocation are still ours to drop. */
    if( PARSEC_HOOK_RETURN_ASYNC == rc ) goto release_held_outputs;

    PARSEC_PAPI_SDE_COUNTER_ADD(PARSEC_PAPI_SDE_TASKS_RETIRED, 1);
    PARSEC_AYU_TASK_COMPLETE(task);

    /* Successful execution. The context is ready to be released, all
     * dependencies have been marked as completed.
     */
    DEBUG_MARK_EXE( es->th_id, es->virtual_process->vp_id, task );

    /* Release the execution context */
    (void)task->task_class->release_task( es, task );

release_held_outputs:
    /* The successors or the deferred completion have their own references. */
    for( int i = 0; held_mask >> i; i++ ) {
        if( (1U << i) & held_mask ) PARSEC_DATA_COPY_RELEASE(held_outputs[i]);
    }

    if( !resuming ) {
        PARSEC_PINS(es, COMPLETE_EXEC_END, task);
    }

    return rc;
}

static int __parsec_task_progress_inner( parsec_execution_stream_t* es,
                                         parsec_task_t* task,
                                         int distance)
{
    int rc = PARSEC_HOOK_RETURN_DONE;

    if(task->status <= PARSEC_TASK_STATUS_PREPARE_INPUT) {
        /* Before its inputs are looked up, and before any device is chosen: a
         * task of a merged taskpool may have to wait for earlier taskpools to
         * be done with the tiles it reads or writes. The gate parks it and
         * schedules it again when they are. */
        if( PARSEC_TASKPOOL_IS_MERGED(task->taskpool) && !parsec_merge_task_gate(es, task) ) {
            return PARSEC_HOOK_RETURN_ASYNC;
        }
        PARSEC_PINS(es, PREPARE_INPUT_BEGIN, task);
        rc = task->task_class->prepare_input(es, task);
        PARSEC_PINS(es, PREPARE_INPUT_END, task);
    }
    switch(rc) {
    case PARSEC_HOOK_RETURN_DONE: {
        if(task->status <= PARSEC_TASK_STATUS_HOOK) {
            if( PARSEC_TASKPOOL_IS_MERGED(task->taskpool) )
                rc = parsec_merge_execute( es, task );
            else
                rc = __parsec_execute( es, task );
        }
        /* We're good to go ... */
        switch(rc) {
        case PARSEC_HOOK_RETURN_DONE:    /* This execution succeeded */
            __parsec_complete_execution( es, task );
            break;
        case PARSEC_HOOK_RETURN_AGAIN:   /* Reschedule later */
            task->status = PARSEC_TASK_STATUS_HOOK;
            if(0 == task->priority) {
                SET_LOWEST_PRIORITY(task, parsec_execution_context_priority_comparator);
            } else
                task->priority /= 10;  /* demote the task */
            PARSEC_LIST_ITEM_SINGLETON(task);
            __parsec_schedule(es, task, distance + 1);
            break;
        case PARSEC_HOOK_RETURN_ASYNC:   /* The task is outside our reach we should not
                                          * even try to change it's state, the completion
                                          * will be triggered asynchronously. */
            break;
        case PARSEC_HOOK_RETURN_NEXT:    /* Try next variant [if any] */
        case PARSEC_HOOK_RETURN_DISABLE: /* Disable the device, something went wrong */
        case PARSEC_HOOK_RETURN_ERROR:   /* Some other major error happened */
        default:
            parsec_fatal("Executing task of class %s failed with parsec_hook_return_t error %d", task->task_class->name, rc);
            /* we should not call fatal here, but the caller code
             * is not ready to handle error cases yet */
            return rc;
        }
        break;
    }
    case PARSEC_HOOK_RETURN_ASYNC:   /* The task is outside our reach we should not
                                      * even try to change it's state, the completion
                                      * will be triggered asynchronously. */
        break;
    case PARSEC_HOOK_RETURN_AGAIN:   /* Reschedule later */
        if(0 == task->priority) {
            SET_LOWEST_PRIORITY(task, parsec_execution_context_priority_comparator);
        } else
            task->priority /= 10;  /* demote the task */
        PARSEC_LIST_ITEM_SINGLETON(task);
        __parsec_schedule(es, task, distance + 1);
        break;
    default:
        assert( 0 ); /* Internal error: invalid return value for data_lookup function */
    }

    return rc;
}

/**
 * Run one step of a task the caller has selected. Every scheduling loop goes
 * through here, which is where a stream decides whether it may keep task-count
 * decrements (see parsec_taskpool_nb_tasks_done() in scheduling.h):
 *  - it may only while it runs a task, so that every other path that completes
 *    a task, a task that returned PARSEC_HOOK_RETURN_ASYNC for instance,
 *    publishes at once: nothing would publish a decrement kept there;
 *  - it must publish what it holds before it runs a task of another taskpool.
 *    Publishing may end a taskpool and run its completion callback right here,
 *    and the callback may wait for work (a nested wait), possibly for the task
 *    we hold. So the task is parked in es->next_task first, where the nested
 *    wait exposes it to the other streams (__parsec_taskpool_wait() gives
 *    es->next_task back to the scheduler before it works), and what the stream
 *    runs next is whatever es->next_task holds afterwards: our task, another
 *    one, or nothing if a nested loop ran it already.
 * The permission is restored when the call returns, so calls nest safely.
 *
 * @return the return code of the task's hooks.
 */
int __parsec_task_progress( parsec_execution_stream_t* es,
                            parsec_task_t* task,
                            int distance)
{
    int32_t outer = es->nb_tasks_defer_ok;
    int rc;

    while( NULL != es->nb_tasks_deferred_tp && task->taskpool != es->nb_tasks_deferred_tp ) {
        /* A selected task is never left in es->next_task (the selection takes
         * it first), but a task parked there must not be overwritten. */
        (void)__parsec_schedule_flush_private(es);
        PARSEC_LIST_ITEM_SINGLETON(task);
        es->next_task = task;
        parsec_taskpool_nb_tasks_flush(es);
        task = es->next_task;
        es->next_task = NULL;
        if( NULL == task ) return PARSEC_HOOK_RETURN_DONE;  /* a nested loop ran it */
    }

    es->nb_tasks_defer_ok = 1;
    rc = __parsec_task_progress_inner(es, task, distance);
    es->nb_tasks_defer_ok = outer;
    return rc;
}

/**
 * Take the task the stream kept for itself (es->next_task), or else ask the
 * scheduler. Update the distance accordingly.
 *
 * @return either a valid task or NULL if no ready tasks exists.
 */
static inline parsec_task_t*
__parsec_select_task( parsec_execution_stream_t *es,
                      int* distance )
{
    parsec_task_t* task;

    if( NULL == (task = es->next_task) ) {
        task = parsec_current_scheduler->module.select(es, distance);
    } else {
        es->next_task = NULL;
        *distance = 1;
    }
    return task;
}

/**
 * Get the next task to execute, either from local storage or from the scheduler.
 * Update the distance accordingly. A stream that finds no task has nothing to
 * hide behind: it publishes the task-count decrements it holds, which may be
 * all that stands between a taskpool and its termination.
 *
 * @return either a valid task or NULL if no ready tasks exists.
 */
parsec_task_t*
__parsec_get_next_task( parsec_execution_stream_t *es,
                        int* distance )
{
    parsec_task_t* task = __parsec_select_task(es, distance);
    if( NULL == task ) parsec_taskpool_nb_tasks_flush(es);
    return task;
}

static int __parsec_taskpool_test( parsec_taskpool_t* tp, parsec_execution_stream_t *es )
{
    parsec_context_t* parsec_context = es->virtual_process->parsec_context;
    parsec_task_t* task;
    int nbiterations = 0, distance, rc;

    /* Any thread may get here: a task is allowed to submit a nested taskpool
     * and poll it, in which case a worker drives this. Only the master owes the
     * context its communication progress, though. */
    int progress_comms = PARSEC_THREAD_IS_MASTER(es);

    /* first select begin, right before the wait_for_the... goto label */
    PARSEC_PINS(es, SELECT_BEGIN, NULL);

    if( NULL == parsec_current_scheduler ) {
        parsec_fatal("Main thread entered parsec_taskpool_test, while a scheduler is not selected yet!");
        return -1;
    }

    if( !parsec_taskpool_is_over(tp) ) {
        (void)parsec_context_complete_deferred(es);
#if defined(DISTRIBUTED)
        progress_comms = progress_comms && (1 == parsec_communication_engine_up) &&
                         (parsec_context->nb_nodes == 1);
        if( progress_comms ) {
            /* check for remote deps completion */
            while(parsec_remote_dep_progress(es) > 0) /* nothing */;
        }
#else
        (void)progress_comms; (void)parsec_context;
#endif /* defined(DISTRIBUTED) */

        task = __parsec_get_next_task(es, &distance);
        if( NULL != task ) {
            rc = __parsec_task_progress(es, task, distance);
            (void)rc;  /* for now ignore the return value */

            nbiterations++;
        }
    }
    /* The caller goes back to its own code, not to a scheduling loop: publish
     * what this stream holds, a thread waiting for that taskpool to end would
     * otherwise wait for a decrement nothing is going to publish. */
    parsec_taskpool_nb_tasks_flush(es);

    PARSEC_PINS(es, SELECT_END, NULL);

    return nbiterations;
}

static int __parsec_taskpool_wait( parsec_taskpool_t* tp, parsec_execution_stream_t *es )
{
    uint64_t misses_in_a_row;
    parsec_task_t* task;
    int nbiterations = 0, distance, rc;
    struct timespec rqtp;

    rqtp.tv_sec = 0;
    misses_in_a_row = 1;

    /* Any thread may get here: a task is allowed to submit a nested taskpool
     * and wait for it, in which case a worker drives this loop. Only the master
     * owes the context its communication progress, though. */
    int progress_comms = PARSEC_THREAD_IS_MASTER(es);

    /* first select begin, right before the wait_for_the... goto label */
    PARSEC_PINS(es, SELECT_BEGIN, NULL);

    if( NULL == parsec_current_scheduler ) {
        parsec_fatal("Main thread entered parsec_taskpool_wait, while a scheduler is not selected yet!");
        return -1;
    }

    /* A task may wait here for a nested taskpool, on a stream that parked a task
     * of its own in es->next_task, where no other stream sees it. Give it to the
     * scheduler before this stream works, or blocks, on something that task
     * may be needed for. */
    (void)__parsec_schedule_flush_private(es);

#if defined(DISTRIBUTED)
    /* In a single process run the main thread progresses the communication
     * engine, which parsec_remote_dep_on() got ready when the context started. */
    progress_comms = progress_comms && (1 == parsec_communication_engine_up) &&
                     (es->virtual_process[0].parsec_context->nb_nodes == 1);
#else
    (void)progress_comms;
#endif /* defined(DISTRIBUTED) */

    if( NULL != tp->on_enter_wait ) tp->on_enter_wait(tp, tp->on_enter_wait_data);

    while( !parsec_taskpool_is_over(tp) ) {

        /* The completion callbacks the critical threads left for us, ours or not */
        if( parsec_context_complete_deferred(es) > 0 ) misses_in_a_row = 0;

#if defined(DISTRIBUTED)
        if( progress_comms ) {
            /* check for remote deps completion */
            while(parsec_remote_dep_progress(es) > 0)  {
                misses_in_a_row = 0;
            }
        }
#endif /* defined(DISTRIBUTED) */

        if( misses_in_a_row > 1 ) {
            rqtp.tv_nsec = parsec_exponential_backoff(es, misses_in_a_row);
            nanosleep(&rqtp, NULL);
        }
        misses_in_a_row++;  /* assume we fail to extract a task */

        task = __parsec_get_next_task(es, &distance);
        if( NULL != task ) {
            misses_in_a_row = 0;  /* reset the misses counter */

            rc = __parsec_task_progress(es, task, distance);
            (void)rc;  /* for now ignore the return value */

            nbiterations++;
        }
    }
    /* tp ended, but this stream may still hold decrements of another taskpool.
     * The caller goes back to its own code, not to a scheduling loop: publish
     * them, or a thread waiting for that taskpool could wait forever. */
    parsec_taskpool_nb_tasks_flush(es);

    if( NULL != tp->on_leave_wait ) tp->on_leave_wait(tp, tp->on_leave_wait_data);

    PARSEC_PINS(es, SELECT_END, NULL);

    return nbiterations;
}

static void parsec_context_enter_wait(parsec_context_t *parsec)
{
    parsec_list_lock(parsec->taskpool_list);
    for(parsec_list_item_t *tp_it = PARSEC_LIST_ITERATOR_FIRST(parsec->taskpool_list);
        tp_it != PARSEC_LIST_ITERATOR_END(parsec->taskpool_list);
        tp_it =  PARSEC_LIST_ITERATOR_NEXT(tp_it)) {
            parsec_taskpool_t *tp = (parsec_taskpool_t*)tp_it;
            if(NULL != tp->on_enter_wait) tp->on_enter_wait(tp, tp->on_enter_wait_data);
        }
    parsec->flags |= PARSEC_CONTEXT_FLAG_WAITING;
    parsec_list_unlock(parsec->taskpool_list);
}

static void parsec_context_leave_wait(parsec_context_t *parsec)
{
    parsec_list_lock(parsec->taskpool_list);
    for(parsec_list_item_t *tp_it = PARSEC_LIST_ITERATOR_FIRST(parsec->taskpool_list);
        tp_it != PARSEC_LIST_ITERATOR_END(parsec->taskpool_list);
        tp_it =  PARSEC_LIST_ITERATOR_NEXT(tp_it)) {
            parsec_taskpool_t *tp = (parsec_taskpool_t*)tp_it;
            if(NULL != tp->on_leave_wait) tp->on_leave_wait(tp, tp->on_leave_wait_data);
        }
    parsec->flags &= ~PARSEC_CONTEXT_FLAG_WAITING;
    parsec_list_unlock(parsec->taskpool_list);
}

int __parsec_context_wait( parsec_execution_stream_t* es )
{
    uint64_t misses_in_a_row;
    parsec_context_t* parsec_context = es->virtual_process->parsec_context;
    int32_t my_barrier_counter = parsec_context->__parsec_internal_finalization_counter;
    parsec_task_t* task;
    int nbiterations = 0, distance, rc;
    struct timespec rqtp;

    rqtp.tv_sec = 0;
    misses_in_a_row = 1;

    if( !PARSEC_THREAD_IS_MASTER(es) ) {
        /* Wait until all threads are done binding themselves
         * (see parsec_init) */
        parsec_barrier_wait( &(parsec_context->barrier) );
        my_barrier_counter = 1;
    } else {
        parsec_context_enter_wait(parsec_context);
        /* The master thread might not have to trigger the barrier if the other
         * threads have been activated by a previous start.
         */
        if( PARSEC_CONTEXT_FLAG_CONTEXT_ACTIVE & parsec_context->flags ) {
            goto skip_first_barrier;
        }
        parsec_context->flags |= PARSEC_CONTEXT_FLAG_CONTEXT_ACTIVE;
    }

    parsec_rusage_per_es(es, false);

    /* first select begin, right before the wait_for_the... goto label */
    PARSEC_PINS(es, SELECT_BEGIN, NULL);

    /* The main loop where all the threads will spend their time */
  wait_for_the_next_round:
    /* Wait until all threads are here and the main thread signal the beginning of the work */
    parsec_barrier_wait( &(parsec_context->barrier) );

    if( parsec_context->__parsec_internal_finalization_in_progress ) {
        my_barrier_counter++;
        for(; my_barrier_counter <= parsec_context->__parsec_internal_finalization_counter; my_barrier_counter++ ) {
            parsec_barrier_wait( &(parsec_context->barrier) );
        }
        goto finalize_progress;
    }

    if( NULL == parsec_current_scheduler ) {
        parsec_fatal("Main thread entered parsec_context_wait, while a scheduler is not selected yet!");
        return -1;
    }
  skip_first_barrier:
    while( !all_tasks_done(parsec_context) ) {
        /* The completion callbacks the critical threads left for us */
        if( parsec_context_complete_deferred(es) > 0 ) misses_in_a_row = 0;
#if defined(DISTRIBUTED)
        if( (1 == parsec_communication_engine_up) &&
            (es->virtual_process[0].parsec_context->nb_nodes == 1) &&
            PARSEC_THREAD_IS_MASTER(es) ) {
            /* check for remote deps completion */
            while(parsec_remote_dep_progress(es) > 0)  {
                misses_in_a_row = 0;
            }
        }
#endif /* defined(DISTRIBUTED) */

        if( misses_in_a_row > 1 ) {
            rqtp.tv_nsec = parsec_exponential_backoff(es, misses_in_a_row);
            nanosleep(&rqtp, NULL);
        }
        misses_in_a_row++;  /* assume we fail to extract a task */

        task = __parsec_get_next_task(es, &distance);
        if( NULL != task ) {
            misses_in_a_row = 0;  /* reset the misses counter */

            PARSEC_PINS(es, SELECT_END, task);
            rc = __parsec_task_progress(es, task, distance);
            PARSEC_PINS(es, SELECT_BEGIN, task);
            (void)rc;  /* for now ignore the return value */

            nbiterations++;
        }
    }
    /* The round ends when every taskpool is done, which no stream does while it
     * holds decrements for one. */
    assert( NULL == es->nb_tasks_deferred_tp );

    parsec_rusage_per_es(es, true);

    /* We're all done ? */
    parsec_barrier_wait( &(parsec_context->barrier) );

#if defined(PARSEC_SIM)
    if( PARSEC_THREAD_IS_MASTER(es) ) {
        parsec_vp_t *vp;
        int32_t my_vpid, my_idx;
        int largest_date = 0;
        for(my_vpid = 0; my_vpid < parsec_context->nb_vp; my_vpid++) {
            vp = parsec_context->virtual_processes[my_vpid];
            for(my_idx = 0; my_idx < vp->nb_cores; my_idx++) {
                if( vp->execution_streams[my_idx]->largest_simulation_date > largest_date )
                    largest_date = vp->execution_streams[my_idx]->largest_simulation_date;
            }
        }
        parsec_context->largest_simulation_date = largest_date;
    }
    parsec_barrier_wait( &(parsec_context->barrier) );
    es->largest_simulation_date = 0;
#endif

    if( !PARSEC_THREAD_IS_MASTER(es) ) {
        my_barrier_counter++;
        goto wait_for_the_next_round;
    }

 finalize_progress:
    // final select end - can we mark this as special somehow?
    // actually, it will already be obviously special, since it will be the only select
    // that has no context
    PARSEC_PINS(es, SELECT_END, NULL);

    if( parsec_context->__parsec_internal_finalization_in_progress ) {
        PARSEC_PINS_THREAD_FINI(es);
    }

    if( PARSEC_THREAD_IS_MASTER(es) ) {
        parsec_context_leave_wait(parsec_context);
    }

    return nbiterations;
}

int parsec_context_add_taskpool( parsec_context_t* context, parsec_taskpool_t* tp )
{
    if( NULL == parsec_current_scheduler) {
        parsec_set_scheduler( context );
    }

    tp->context = context;  /* save the context */
    /* From here on the taskpool is started: on_enqueue and the startup hook below create its
     * state and its tasks. Close for good what can only be chosen before. */
    tp->flags |= PARSEC_TASKPOOL_FLAG_STARTED;
    parsec_taskpool_resolve_config(tp, context);  /* what its keys, and the ones of the context, give */

    PARSEC_PINS_TASKPOOL_INIT(tp);  /* PINS taskpool initialization */

    /* If the DSL did not install a termination detection module,
     * assume that the old behavior (local detection when local
     * number of tasks is 0) is expected: install the local termination
     * detection module, and declare the taskpool as ready */
    if( tp->tdm.module == NULL ) {
        parsec_termdet_open_module(tp, "local");
        assert( NULL != tp->tdm.module );
        tp->tdm.module->monitor_taskpool(tp, parsec_taskpool_termination_detected);
        tp->tdm.module->taskpool_ready(tp);
    }

    /* Update the number of pending taskpools */
    (void)parsec_atomic_fetch_inc_int32( &context->active_taskpools );

    /* If necessary trigger the on_enqueue callback */
    if( NULL != tp->on_enqueue ) {
        tp->on_enqueue(tp, tp->on_enqueue_data);
    }

    /* Save the taskpool in the context's list, and if necessary trigger the on enter callback */
    parsec_list_lock(context->taskpool_list);
    parsec_list_nolock_push_back(context->taskpool_list, &tp->super);
    if( context->flags & PARSEC_CONTEXT_FLAG_WAITING ) {
        /* TODO: Why is this called here ? According to the callback name
         * it should be called upon entry in the taskpool_wait, which is
         * which is clearly not what is happening here.
         */
        if(NULL != tp->on_enter_wait)
            tp->on_enter_wait(tp, tp->on_enter_wait_data);
    }
    parsec_list_unlock(context->taskpool_list);

#if defined(PARSEC_PROF_TRACE)
    if( parsec_profile_enabled )
        parsec_profiling_add_taskpool_properties(tp);
#endif

    /* Count what the taskpool will touch and queue it behind the taskpools
     * added before, while none of its tasks exists yet. */
    (void)parsec_merge_taskpool_register(context, tp);
    /* Read now: once its startup tasks are scheduled, tp may end, and be freed */
    const int merged = (NULL != tp->merge);

    if( NULL != tp->startup_hook ) {
        parsec_execution_stream_t *es = parsec_my_execution_stream();
        parsec_task_t **startup_list;
        int vpid;

        /* These pointers need to be initialized to NULL */
        startup_list = (parsec_task_t**)alloca( context->nb_vp * sizeof(parsec_task_t*) );
        for(vpid = 0; vpid < context->nb_vp; startup_list[vpid++] = NULL);

        tp->startup_hook(context, tp, startup_list);

        __parsec_schedule_vp(es, startup_list, 0);
        /* The calling thread may keep the startup task of tp for itself, and go
         * back to its caller for as long as the caller wants. If tp is merged,
         * the taskpools given to the context after it wait for its tasks: let
         * another thread start it. */
        if( merged ) (void)__parsec_schedule_flush_private(es);
    }

    return PARSEC_SUCCESS;
}

int parsec_context_remove_taskpool( parsec_taskpool_t* tp )
{
    if(NULL == tp->context ) {
        return PARSEC_ERR_NOT_FOUND;
    }
    parsec_list_lock(tp->context->taskpool_list);
    for(parsec_list_item_t *tp_it = PARSEC_LIST_ITERATOR_FIRST(tp->context->taskpool_list);
        tp_it != PARSEC_LIST_ITERATOR_END(tp->context->taskpool_list);
        tp_it =  PARSEC_LIST_ITERATOR_NEXT(tp_it)) {
        if(tp_it == &tp->super) {
            parsec_list_nolock_remove(tp->context->taskpool_list, tp_it);
            break;
        }
    }
    parsec_list_unlock(tp->context->taskpool_list);
    return PARSEC_SUCCESS;
}

static inline int
__parsec_context_cas_or_flag(parsec_context_t* context,
                            uint32_t flags)
{
    uint32_t current_flags = context->flags;
    /* if the flags are already set don't reset them */
    if( flags == (current_flags & flags) ) return 0;
    return parsec_atomic_cas_int32(&context->flags,
                                   current_flags,
                                   current_flags | flags);
}

/*
 * If there are enqueued taskpools waiting to be executed launch the other threads
 * and then return. Mark the internal structures in such a way that we can't
 * start the context multiple times without completions.
 *
 * @returns: 0 if the other threads in this context have been started, 1 if the
 * context was already active, 2 if there was nothing to do and no threads have
 * been activated.
 */
int parsec_context_start( parsec_context_t* context )
{
    /* Context already active */
    if( PARSEC_CONTEXT_FLAG_CONTEXT_ACTIVE & context->flags )
        return 1;
    /* Start up the context */
    if( __parsec_context_cas_or_flag(context, PARSEC_CONTEXT_FLAG_COMM_ACTIVE) ) {
        (void)parsec_remote_dep_on(context);
        /* Mark the context so that we will skip the initial barrier during the _wait */
        context->flags |= PARSEC_CONTEXT_FLAG_CONTEXT_ACTIVE;
        /* we keep one extra reference on the context to make sure we only match this with an
         * explicit call to parsec_context_wait. It must be accounted for before the other
         * threads are released: a thread that evaluates all_tasks_done() in between reads 0
         * and leaves the scheduling loop for good.
         */
        (void)parsec_atomic_fetch_inc_int32( &context->active_taskpools );
        /* Wake up the other threads */
        parsec_barrier_wait( &(context->barrier) );
        return 0;
    }
    return 1;  /* Someone else start it up */
}

int parsec_context_test( parsec_context_t* context )
{
    return all_tasks_done(context);
}

int parsec_context_wait( parsec_context_t* context )
{
    int ret = 0;

    if( !(PARSEC_CONTEXT_FLAG_CONTEXT_ACTIVE & context->flags) ) {
        parsec_warning("parsec_context_wait detected on a non started context\n");
        return PARSEC_ERR_NOT_SUPPORTED;
    }

    if( __parsec_context_cas_or_flag(context,
                                    PARSEC_CONTEXT_FLAG_COMM_ACTIVE) ) {
        (void)parsec_remote_dep_on(context);
    }
    /* Remove the additional active_taskpool to signal the runtime that we
     * are ready to complete a scheduling epoch.
     */
    int active = parsec_atomic_fetch_dec_int32( &context->active_taskpools ) - 1;
    if( active < 0 ) {
        parsec_warning("parsec_context_wait detected on a non-started context\n");
        /* put the context back on it's original state */
        (void)parsec_atomic_fetch_inc_int32( &context->active_taskpools );
        return PARSEC_ERR_NOT_SUPPORTED;
    }

    ret = __parsec_context_wait( parsec_my_execution_stream() );

    context->__parsec_internal_finalization_counter++;
    (void)parsec_remote_dep_off(context);
    assert(context->flags & PARSEC_CONTEXT_FLAG_COMM_ACTIVE);
    assert(context->flags & PARSEC_CONTEXT_FLAG_CONTEXT_ACTIVE);
    context->flags ^= (PARSEC_CONTEXT_FLAG_COMM_ACTIVE | PARSEC_CONTEXT_FLAG_CONTEXT_ACTIVE);
    return (ret >= 0)? PARSEC_SUCCESS: ret;
}

int parsec_taskpool_wait( parsec_taskpool_t* tp )
{
    int ret = 0;
    parsec_context_t *context = tp->context;

    if( NULL == context ) {
        parsec_warning("taskpool is not registered with any context in parsec_taskpool_wait\n");
        return -1;
    }

    if( !(PARSEC_CONTEXT_FLAG_CONTEXT_ACTIVE & context->flags) ) {
        parsec_warning("taskpool is registered to non-started context in parsec_taskpool_wait\n");
        return -1;
    }

    if( __parsec_context_cas_or_flag(context,
                                     PARSEC_CONTEXT_FLAG_COMM_ACTIVE) ) {
        (void)parsec_remote_dep_on(context);
    }

    ret = __parsec_taskpool_wait( tp, parsec_my_execution_stream() );

    return ret;
}

int parsec_taskpool_test( parsec_taskpool_t* tp )
{
    int ret = 0;
    parsec_context_t *context = tp->context;

    if( NULL == context ) {
        parsec_warning("taskpool is not registered with any context in parsec_taskpool_wait\n");
        return -1;
    }

    if( !(PARSEC_CONTEXT_FLAG_CONTEXT_ACTIVE & context->flags) ) {
        parsec_warning("taskpool is registered to non-started context in parsec_taskpool_wait\n");
        return -1;
    }

    if( __parsec_context_cas_or_flag(context,
                                     PARSEC_CONTEXT_FLAG_COMM_ACTIVE) ) {
        (void)parsec_remote_dep_on(context);
    }

    ret = __parsec_taskpool_test( tp, parsec_my_execution_stream() );

    return ret;
}
