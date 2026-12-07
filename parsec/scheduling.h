/*
 * Copyright (c) 2009-2022 The University of Tennessee and The University
 *                         of Tennessee Research Foundation.  All rights
 *                         reserved.
 */

#ifndef PARSEC_SCHEDULING_H_HAS_BEEN_INCLUDED
#define PARSEC_SCHEDULING_H_HAS_BEEN_INCLUDED

/** 
 *  @addtogroup parsec_internal_scheduling
 *  @{
 */


#include "parsec/runtime.h"
#include "parsec/parsec_internal.h"
#include "parsec/execution_stream.h"

BEGIN_C_DECLS

/**
 * Mark tasks (ring) as being ready to be scheduled, i.e. all input
 * dependencies are resolved. These tasks can be progressed immediately
 * or delayed until resources become available.
 *
 * @param[in] es The execution stream where the task is to be proposed
 *             for scheduling. This is a hint, as the scheduling engine
 *             is free to push the task where it decides.
 * @param[in] task_ring A ring of tasks to be executed. The next step in each
 *            task execution will depend on the DSL engine.
 * @param[in] distance Suggested distance to the current state where the tasks
 *             are to be pushed. The larger the value (in absolute) the
 *             further away the tasks will be pushed. This is a hint
 *             that the schedulers are free to ignore.
 *
 * @return PARSEC_SUCCESS    If the execution was successful and all output
 *                           dependencies have been correctly marked.
 * @return less than PARSEC_SUCCESS  If something went wrong.
 */
int __parsec_schedule( parsec_execution_stream_t*,
                       parsec_task_t*,
                       int32_t distance);

/**
 * Schedule an array of rings of tasks with one entry per virtual
 * process. Each entry contains a ring of tasks similar to __parsec_schedule.
 * By default this version will save the highest priority task
 * (assuming the ring is ordered or the first task in the ring otherwise)
 * on the current execution stream virtual process as the next task to be
 * executed on the current execution stream. Everything else gets pushed
 * into the execution stream 0 of the corresponding virtual process.
 *
 * @param[in] es The execution stream where the tasks were discovered, or
 *             generated.
 * @param[in] tasks_ring An array of rings of tasks to be executed. The next
 *            step in each task execution will depend on the DSL engine, but
 *            the step will be executed on the virtual process corresponding
 *            to the location in the array of rings.
 * @param[in] distance Suggested distance to the current state where the tasks
 *             are to be pushed. The larger the value (in absolute) the
 *             further away the tasks will be pushed. This is a hint
 *             that the schedulers are free to ignore.
 *
 * @return PARSEC_SUCCESS    If the execution was successful and all output
 *                           dependencies have been correctly marked.
 * @return less than PARSEC_SUCCESS  If something went wrong.
 */
int __parsec_schedule_vp( parsec_execution_stream_t*,
                          parsec_task_t**,
                          int32_t distance);

/**
 * Some runtime systems (e.g. MADNESS) that use PaRSEC as a task scheduler may detect
 * late that a task that already scheduled new work may block on the
 * completion of that work (too late to mark the new task as a potential
 * blocker). That new task, however, may have been stored in the private
 * queue of this execution stream, and since it's not going to be scheduled
 * until the current task is completed, the system is unable to progress.
 *
 * This function tells the scheduler that any enabled tasks that were reserved
 * for private execution must be scheduled by another thread.
 *
 * @param[in] es The execution stream whose private queue must be flushed.
 * @return the same return codes as __parsec_schedule (PARSEC_SUCCESS in
 *    case of success)
 */
int __parsec_schedule_flush_private( parsec_execution_stream_t* es );

/**
 * @brief Reschedule a task on the most appropriate resource.
 *
 * @details The function reschedules a task, by trying to locate it as closer
 *          as possible to the current execution unit. If not available
 *          execution unit was found, the task is rescheduled on the same
 *          execution unit. To find the most appropriate execution unit
 *          we start from the next execution unit after the current one, and
 *          iterate over all existing execution units (in the current VP,
 *          then on the next VP and so on).
 *
 * @param [IN] es, the start execution_stream (normally it is the current one).
 * @param [IN] task, the task to be rescheduled.
 *
 * @return PARSEC_SUCCESS    If the execution was successful and all output
 *                           dependencies have been correctly marked.
 * @return less than PARSEC_SUCCESS  If something went wrong.
 */
int __parsec_reschedule(parsec_execution_stream_t* es,
                        parsec_task_t* task);

/**
 * @brief Enter the progress engine for this execution unit
 *
 * @details The function enters the progress engine for eu.
 *          If eu is a master execution unit, the function returns once
 *          all parsec handles scheduled on that node have been completed
 *          If eu is not a master execution unit, the function returns
 *          once the master execution unit has stopped the execution
 *          by calling parsec_fini.
 *
 * @param[in] eu_context the execution_unit that should start progressing.
 *
 * @return parsec scheduling return code
 */
int __parsec_context_wait(parsec_execution_stream_t* es);

/**
 * Execute the body of the task associated to the context.
 *
 * @return PARSEC_HOOK_RETURN_DONE  Task completed.
 * @return PARSEC_HOOK_RETURN_NEXT  Task not executed, try the next variant (if any).
 * @return PARSEC_HOOK_RETURN_ASYNC Task is not yet completed, it will be completed asynchronously later.
 * @return PARSEC_HOOK_RETURN_ERROR If something went wrong.
 */
int __parsec_execute( parsec_execution_stream_t*, parsec_task_t*);

/**
 * Signal the termination of the execution context to all dependencies of
 * its dependencies.
 *
 * @param[in]  eu_context The execution context of the finished task.
 * @param[in]  exec_context The task to be completed
 *
 * @return PARSEC_SUCCESS   If the dependencies have successfully been signaled.
 * @return less than PARSEC_SUCCESS If something went wrong.
 */
int __parsec_complete_execution( parsec_execution_stream_t *es,
                                 parsec_task_t *task);

/**
 * Signal the handle that a certain number of runtime bound activities have been
 * completed. Such activities includes network communications, other local data
 * transfers, and more generally any activity generated by the runtime itself
 * that is related to the handle. In addition, we assume that one extra activity
 * is to the capability of the upper level to generate tasks, activity that has
 * it's own counter, handled via parsec_taskpool_update_nbtask. Thus, once the
 * upper level knows no local tasks will be further generate it is it's
 * responsibility to update the runtime counter accordingly.
 *
 * @return 0 if the handle has not been completed.
 * @return 1 if the handle has been completed and it has been marked for release.
 */
int parsec_taskpool_update_runtime_nbtask(parsec_taskpool_t *tp, int32_t nb_tasks);

/**
 * @brief Scheduling-level termination detection callback
 *
 * @details This function must be called when a taskpool is complete.
 * This is usually done through a callback into the termination
 * detection object, but DSLs may want to do additional operations,
 * so they can call this function from their own callback.
 */
void parsec_taskpool_termination_detected(parsec_taskpool_t *tp);

/**
 * Loads the scheduler as selected using the MCA logic
 * You better not call this while computations are in progress,
 *  i.e. it should be safe to call this when the main thread is
 *  not yet inside parsec_progress, but *before* any call to
 *  parsec_progress...
 *
 *  @return 1 if the new scheduler was successfully installed
 *          0 if it failed. In this case, the previous scheduler
 *            is kept.
 */
int parsec_set_scheduler( parsec_context_t *parsec );

/**
 *  Removes the current scheduler (cleanup)
 */
void parsec_remove_scheduler( parsec_context_t *parsec );

struct parsec_sched_module_s;
extern struct parsec_sched_module_s *parsec_current_scheduler;


/**
 * Batched task-count decrements.
 *
 * Every task completion subtracts one from its taskpool's task count, an
 * atomic operation on one cache line shared by all workers. Instead, a stream
 * that runs a scheduling loop keeps its decrements (es->nb_tasks_deferred <= 0)
 * and publishes them when it selects a task of another taskpool or finds none,
 * when it leaves a scheduling loop, and every PARSEC_NB_TASKS_DEFER_MAX
 * completions. A task that the same stream adds to the same taskpool cancels a
 * kept decrement instead of publishing +1.
 *
 * A stream keeps decrements only while it runs a scheduling loop
 * (es->nb_tasks_defer_ok, from the loop's first selection until it ends:
 * parsec_taskpool_nb_tasks_loop_begin() and _loop_end()). Outside every loop
 * the stream may still complete tasks, a task that returned
 * PARSEC_HOOK_RETURN_ASYNC for instance, and nothing would then publish a
 * decrement it kept: those completions publish at once.
 *
 * Increments are never kept, so the published count never drops below the
 * number of live tasks: termination can be detected late, never early. This
 * holds only for a taskpool whose termination waits for its count to reach
 * zero (tdm.module->nb_tasks_ends_taskpool); the others publish every
 * decrement at once, so that no stream ever holds decrements for a taskpool
 * that may already have ended and been freed.
 *
 * Publishing may end a taskpool and run its completion callback on this
 * stream. The callback may wait for other work (a nested wait), so it must
 * never run while this stream hides a task it has selected: a stream that
 * holds decrements and selects a task of another taskpool gives that task back
 * to the scheduler before publishing (parsec_taskpool_nb_tasks_selected()).
 *
 * A stream that manages a device completes tasks without going back to its
 * scheduling loop, possibly for as long as the device has work, so it does not
 * hold decrements while it does (parsec_taskpool_nb_tasks_stop_deferring()).
 */
#define PARSEC_NB_TASKS_DEFER_MAX 64

/* parsec_taskpool_nb_tasks_selected() when the stream holds decrements and
 * selected a task of another taskpool (in scheduling.c). */
parsec_task_t *__parsec_taskpool_nb_tasks_handback(parsec_execution_stream_t *es,
                                                   parsec_task_t *task, int *distance);

/* Publish every decrement the stream holds. Publishing may end the taskpool and
 * run its completion callback here, and the callback may complete a task of
 * another taskpool, whose decrement the stream then holds (a recursive
 * taskpool completes the task that started it, parsec/recursive.h): publish
 * until the stream holds none, so that a caller never goes on holding a
 * decrement it did not see. */
static inline void parsec_taskpool_nb_tasks_flush(parsec_execution_stream_t *es)
{
    parsec_taskpool_t *tp;

    while( NULL != (tp = es->nb_tasks_deferred_tp) ) {
        int32_t d = es->nb_tasks_deferred;
        /* reset first: publishing the last decrement may terminate and free tp */
        es->nb_tasks_deferred_tp = NULL;
        es->nb_tasks_deferred = 0;
        if( 0 != d ) tp->tdm.module->taskpool_addto_nb_tasks(tp, d);
    }
}

static inline void parsec_taskpool_nb_tasks_done(parsec_execution_stream_t *es, parsec_taskpool_t *tp)
{
    if( NULL == es || !es->nb_tasks_defer_ok || !tp->tdm.module->nb_tasks_ends_taskpool ) {
        tp->tdm.module->taskpool_addto_nb_tasks(tp, -1);
        return;
    }
    if( es->nb_tasks_deferred_tp != tp ) {
        parsec_taskpool_nb_tasks_flush(es);
        es->nb_tasks_deferred_tp = tp;
    }
    if( --es->nb_tasks_deferred <= -PARSEC_NB_TASKS_DEFER_MAX )
        parsec_taskpool_nb_tasks_flush(es);
}

static inline void parsec_taskpool_nb_tasks_added(parsec_execution_stream_t *es, parsec_taskpool_t *tp)
{
    if( NULL != es && es->nb_tasks_deferred_tp == tp && es->nb_tasks_deferred < 0 ) {
        es->nb_tasks_deferred++;
        return;
    }
    tp->tdm.module->taskpool_addto_nb_tasks(tp, 1);
}

/* Called by a scheduling loop right after it selected task (NULL if none);
 * returns the task the loop must run (NULL if none). From now on, until the
 * loop ends (parsec_taskpool_nb_tasks_loop_end()), the stream may keep
 * decrements, and it publishes those it holds before it idles or works for
 * another taskpool. In the latter case it first gives the selected task back to
 * the scheduler, so that the completion callback publishing may run never waits
 * for a task only this stream can see, then selects again. */
static inline parsec_task_t *
parsec_taskpool_nb_tasks_selected(parsec_execution_stream_t *es, parsec_task_t *task, int *distance)
{
    es->nb_tasks_defer_ok = 1;
    if( NULL == es->nb_tasks_deferred_tp ||
        (NULL != task && task->taskpool == es->nb_tasks_deferred_tp) )
        return task;
    if( NULL == task ) {
        parsec_taskpool_nb_tasks_flush(es);
        return NULL;
    }
    return __parsec_taskpool_nb_tasks_handback(es, task, distance);
}

/* Called by a scheduling loop before its first selection. Returns what the
 * loop gives back to parsec_taskpool_nb_tasks_loop_end(): whether the stream
 * could keep decrements already, that is whether this loop runs inside another
 * one (a task that waits for a nested taskpool, or that inserts DTD tasks). */
static inline int32_t parsec_taskpool_nb_tasks_loop_begin(const parsec_execution_stream_t *es)
{
    return es->nb_tasks_defer_ok;
}

/* Called by a scheduling loop when it ends, on every path that follows a
 * selection: publish what the stream holds, and let it keep decrements again
 * only if the loop ran inside another one (outer, from
 * parsec_taskpool_nb_tasks_loop_begin()). Completions while publishing, which
 * a completion callback may cause, publish at once. */
static inline void parsec_taskpool_nb_tasks_loop_end(parsec_execution_stream_t *es, int32_t outer)
{
    es->nb_tasks_defer_ok = 0;
    parsec_taskpool_nb_tasks_flush(es);
    es->nb_tasks_defer_ok = outer;
}

/* Called by a stream that is about to complete tasks outside its scheduling
 * loop for an unbounded time (a device manager): publish what it holds, and
 * hold nothing more until it selects a task again. */
static inline void parsec_taskpool_nb_tasks_stop_deferring(parsec_execution_stream_t *es)
{
    es->nb_tasks_defer_ok = 0;
    parsec_taskpool_nb_tasks_flush(es);
}

/* The task count of tp as this stream knows it: the published count minus the
 * decrements this stream still holds for tp. Other streams' kept decrements are
 * not included, so this is still never below the number of live tasks. */
static inline int32_t parsec_taskpool_nb_tasks_seen(const parsec_execution_stream_t *es, const parsec_taskpool_t *tp)
{
    int32_t n = tp->nb_tasks;
    if( NULL != es && es->nb_tasks_deferred_tp == tp ) n += es->nb_tasks_deferred;
    return n;
}

END_C_DECLS

/** @} */

#endif  /* PARSEC_SCHEDULING_H_HAS_BEEN_INCLUDED */
