/*
 * Copyright (c) 2021-2026 The University of Tennessee and The University
 *                         of Tennessee Research Foundation.  All rights
 *                         reserved.
 * Copyright (c) 2024-2026 NVIDIA Corporation.  All rights reserved.
 * Copyright (c) 2026      Stony Brook University. All rights reserved.
 */

#include "parsec/parsec_config.h"
#include "parsec/mca/device/device.h"
#include "parsec/mca/device/device_gpu.h"
#include "parsec/utils/zone_malloc.h"
#include "parsec/constants.h"
#include "parsec/utils/debug.h"
#include "parsec/execution_stream.h"
#include "parsec/utils/argv.h"
#include "parsec/parsec_internal.h"
#include "parsec/remote_dep.h"
#include "parsec/scheduling.h"

#include <inttypes.h>
#include <limits.h>
#include <stdlib.h>
#include <string.h>
#include <time.h>

/* The push stage found no room on the device for what a task needs. Unlike a
 * reschedule, no event will ever make that task runnable: the memory has to be
 * taken back from someone else first. The task is therefore parked on the
 * device's starved_tasks list, where it stays counted against the manager,
 * and a write-back is started on its behalf. This status travels only between
 * the reservation, the push stage and parsec_device_progress_stream(), which
 * turns it back into an uneventful tour, so it never reaches a caller and does
 * not belong in parsec_hook_return_t.
 */
#define PARSEC_DEVICE_TASK_STARVED (-16)

#if defined(PARSEC_PROF_TRACE)
static int parsec_gpu_movein_key_start;
static int parsec_gpu_movein_key_end;
static int parsec_gpu_moveout_key_start;
static int parsec_gpu_moveout_key_end;
static int parsec_gpu_own_GPU_key_start;
static int parsec_gpu_own_GPU_key_end;
static int parsec_gpu_allocate_memory_key;
static int parsec_gpu_free_memory_key;
static int parsec_gpu_use_memory_key_start;
static int parsec_gpu_use_memory_key_end;
static int parsec_gpu_prefetch_key_start;
static int parsec_gpu_prefetch_key_end;
static int parsec_gpu_profiling_initiated = 0;
#endif  /* defined(PROFILING) */
int parsec_gpu_output_stream = -1;
int parsec_gpu_verbosity;
int32_t parsec_gpu_exec_delay_batch = 1;
int32_t parsec_gpu_again_warn_threshold = 1000;
int32_t parsec_gpu_again_disable_threshold = 100000;
int32_t parsec_gpu_stall_warn_time = 60;
int32_t parsec_gpu_stall_abort_time = 0;

typedef struct parsec_gpu_host_mirror_lookup_s {
    const parsec_flow_t            *producer_flow;
    parsec_dep_data_description_t   datatype;
    size_t                          span;  /* bytes held by the GPU copy */
    int                             found;
} parsec_gpu_host_mirror_lookup_t;

static parsec_ontask_iterate_t
parsec_device_gpu_retrieve_host_mirror_datatype(parsec_execution_stream_t *es,
                                                const parsec_task_t *newcontext,
                                                const parsec_task_t *oldcontext,
                                                const parsec_dep_t *dep,
                                                parsec_dep_data_description_t *data,
                                                int rank_src, int rank_dst, int vpid_dst,
                                                data_repo_t *successor_repo, parsec_key_t successor_repo_key,
                                                void *param)
{
    parsec_gpu_host_mirror_lookup_t *lookup = (parsec_gpu_host_mirror_lookup_t*)param;
    uint32_t flow_mask;
    int rc;

    (void)data; (void)rank_src; (void)rank_dst; (void)vpid_dst;
    (void)successor_repo; (void)successor_repo_key;

    if( dep->belongs_to->flow_index != lookup->producer_flow->flow_index ) {
        return PARSEC_ITERATE_CONTINUE;
    }

    /* This mirrors the receive side of the communication engine: ask the
     * successor task which datatype it expects on the input flow that receives
     * this producer output, then use the returned remote descriptor as the
     * layout for the temporary host copy.
     */
    flow_mask = (1U << dep->flow->flow_index) | 0x80000000U;
    /* What the successor would receive is what the GPU copy holds: that is
     * the size its properties see (dep_ctx->incoming_bytes). */
    lookup->datatype.incoming_bytes = lookup->span;
    rc = newcontext->task_class->get_datatype(es, newcontext, oldcontext,
                                              &flow_mask, &lookup->datatype);
    if( PARSEC_HOOK_RETURN_NEXT != rc ) {
        return PARSEC_ITERATE_CONTINUE;
    }

    lookup->found = 1;
    return PARSEC_ITERATE_STOP;
}

/**
 * Make the host copy of @p original that the device copy of it can be written
 * back into, from the layout the DSL gives to a flow that receives the value.
 * @p span is the number of bytes the device copy holds. The copy is left
 * invalid, as it holds nothing until the transfer is over. The caller holds the
 * lock of @p original, and has checked that the data has no host copy.
 */
parsec_data_copy_t *
parsec_device_gpu_create_host_mirror(parsec_data_t *original,
                                     size_t span,
                                     const parsec_dep_data_description_t *layout)
{
    parsec_data_copy_t *cpu_copy;
    int rc;

    cpu_copy = parsec_data_copy_new(original, 0, layout->wire.layout.datatype,
                                    PARSEC_DATA_FLAG_PARSEC_OWNED |
                                    PARSEC_DATA_FLAG_PARSEC_MANAGED |
                                    PARSEC_DATA_FLAG_ARENA);
    if( NULL == cpu_copy ) {
        return NULL;
    }
    rc = parsec_arena_allocate_device_private(cpu_copy, layout->wire.arena,
                                              parsec_dep_type_arena_count(layout->wire.arena, &layout->wire.layout), 0,
                                              layout->wire.layout.datatype);
    if( PARSEC_SUCCESS != rc ) {
        PARSEC_DATA_COPY_RELEASE(cpu_copy);
        return NULL;
    }
    /* The allocation has just set the span of the data, which sizes the stage
     * out, to what the mirror holds. The GPU copy may hold less: the transfer
     * must not read past it. A span of 0 says nothing about what the GPU copy
     * holds: the mirror's size stands then. */
    if( (span > 0) && (original->span > span) ) {
        original->span = span;
    }
    /* The buffer is empty until the stage out the caller is about to enqueue
     * completes, so it is left announcing no version at all. Invalid is what
     * says it holds nothing, and it is what every reader of a copy has to
     * consult before the version means anything. */
    cpu_copy->coherency_state = PARSEC_DATA_COHERENCY_INVALID;
    return cpu_copy;
}

static parsec_data_copy_t *
parsec_device_gpu_ensure_host_mirror(parsec_execution_stream_t *es,
                                     const parsec_task_t *producer,
                                     const parsec_flow_t *producer_flow,
                                     parsec_data_copy_t *gpu_copy)
{
    parsec_data_t *original = gpu_copy->original;
    parsec_data_copy_t *cpu_copy = original->device_copies[0];
    parsec_gpu_host_mirror_lookup_t lookup;
    uint32_t action_mask = 0;

    if( NULL != cpu_copy ) {
        return cpu_copy;
    }

    /* A self-contained NEW data item can start on the CPU, move to the GPU,
     * and then legitimately lose its CPU copy once the CPU-side reference
     * count reaches zero. If a later GPU task must push that data to a CPU
     * successor, or to a communication backend that cannot send directly from
     * device memory, the GPU copy is still the authoritative copy but there is
     * no host mirror left to receive the D2H transfer.
     *
     * Recreate the missing host copy as if this data had just arrived from a
     * remote dependency: find the successor flow that receives this producer
     * flow, call that task class get_datatype() hook, and allocate the CPU
     * buffer from the returned arena. This preserves the DSL-selected arena,
     * count, and datatype instead of inventing an anonymous host allocation.
     *
     * The caller holds original->lock while installing the mirror.
     */
    memset(&lookup, 0, sizeof(lookup));
    lookup.producer_flow = producer_flow;
    lookup.span = original->span;

    if( PARSEC_TASKPOOL_TYPE_DTD == producer->taskpool->taskpool_type ) {
        action_mask = 1U << producer_flow->flow_index;
    } else {
        for( int j = 0; (j < MAX_DEP_OUT_COUNT) && (NULL != producer_flow->dep_out[j]); j++ ) {
            action_mask |= 1U << producer_flow->dep_out[j]->dep_index;
        }
    }
    producer->task_class->iterate_successors(es, producer,
                                             action_mask,
                                             parsec_device_gpu_retrieve_host_mirror_datatype,
                                             &lookup);
    if( !lookup.found ) {
        return NULL;
    }

    return parsec_device_gpu_create_host_mirror(original, lookup.span, &lookup.datatype);
}

/* The return value of these functions is either a parsec_hook_return_t for <= 0 values,
 * or a positive number which represents that something has been scheduled on the gpu_stream
 */
typedef int(*parsec_gpu_step_function_t)(parsec_device_gpu_module_t  *gpu_device,
                                         parsec_execution_stream_t    *es,
                                         parsec_gpu_task_t           *gpu_task,
                                         parsec_gpu_exec_stream_t    *gpu_stream);
/* Tasks that write the same data without being ordered by the runtime (PARSEC_FLOW_CONCURRENT_WRITE)
 * share one device copy, which goes back to the lists when the last of them is done: they are counted.
 * Exclusive writers are not. */
static inline void
parsec_gpu_register_writer(parsec_gpu_task_t *gpu_task, uint32_t flow_index)
{
    parsec_data_copy_t *copy = gpu_task->ec->data[flow_index].data_out;

    assert(0 == (gpu_task->data_out_writers & (1U << flow_index)));
    gpu_task->data_out_writers |= (1U << flow_index);
    (void)parsec_atomic_fetch_inc_int32(&copy->writers);
}

/* True if no other task writes the copy anymore, which includes a flow that was not counted. */
static inline int
parsec_gpu_unregister_writer(parsec_gpu_task_t *gpu_task, uint32_t flow_index, parsec_gpu_data_copy_t *copy)
{
    if( 0 == (gpu_task->data_out_writers & (1U << flow_index)) ) return 1;
    gpu_task->data_out_writers &= ~(1U << flow_index);
    return 1 == parsec_atomic_fetch_dec_int32(&copy->writers);
}

/* Keep the copy bound to a flow alive until the task is completed. Taking it
 * twice is a no-op, so that a pop that is retried does not count twice. */
static inline void
parsec_device_flow_hold_data_out(parsec_gpu_task_t *gpu_task, uint32_t flow_index)
{
    parsec_data_copy_t *copy = gpu_task->ec->data[flow_index].data_out;

    if( (NULL == copy) || (0 != (gpu_task->data_out_held & (1U << flow_index))) )
        return;
    gpu_task->data_out_held |= (1U << flow_index);
    gpu_task->flow_info[flow_index].held_out = copy;
    PARSEC_DATA_COPY_RETAIN(copy);
}

/* Let go of everything the task was holding. */
static inline void
parsec_device_task_drop_held_data_out(parsec_gpu_task_t *gpu_task)
{
    while( 0 != gpu_task->data_out_held ) {
        uint32_t flow_index = (uint32_t)__builtin_ctz(gpu_task->data_out_held);
        parsec_data_copy_t *copy = gpu_task->flow_info[flow_index].held_out;

        gpu_task->data_out_held &= ~(1U << flow_index);
        gpu_task->flow_info[flow_index].held_out = NULL;
        PARSEC_DATA_COPY_RELEASE(copy);
    }
}

/* The completion of the task is run by another thread, once the device is done
 * with the wrapper: the copies the device holds for it are to be let go of by
 * that completion, which hands them to the successors, not by the wrapper.
 * They stay with the task (held_output_mask), and are the copies the task has as
 * outputs. A task whose output is not the copy held for it (the output was
 * replaced by the host copy) cannot be handed over: it is left as it is, and
 * the caller completes it. */
static inline int
parsec_device_task_hand_over_held_data_out(parsec_gpu_task_t *gpu_task)
{
    parsec_task_t *task = gpu_task->ec;
    uint32_t held = gpu_task->data_out_held;

    for( uint32_t flow_index = 0; held >> flow_index; flow_index++ ) {
        if( !((1U << flow_index) & held) ) continue;
        if( gpu_task->flow_info[flow_index].held_out != task->data[flow_index].data_out )
            return 0;
    }
    assert( 0 == task->held_output_mask );
    task->held_output_mask = held;
    gpu_task->data_out_held = 0;
    for( uint32_t flow_index = 0; held >> flow_index; flow_index++ ) {
        if( (1U << flow_index) & held ) gpu_task->flow_info[flow_index].held_out = NULL;
    }
    return 1;
}

static void parsec_device_task_t_destructor(parsec_gpu_task_t *gpu_task)
{
    if( (0 != gpu_task->data_out_held) && (NULL != gpu_task->flow_info) )
        parsec_device_task_drop_held_data_out(gpu_task);
}

static void parsec_device_task_t_constructor(parsec_gpu_task_t *gpu_task)
{
    gpu_task->task_type = PARSEC_GPU_TASK_TYPE_INVALID; /* need to be set later */
    gpu_task->pushout = 0;
    gpu_task->data_out_readers = 0;
    gpu_task->data_out_held = 0;
    gpu_task->data_out_writers = 0;
    gpu_task->last_status = 0;
    gpu_task->submit = NULL;
    gpu_task->complete_stage = NULL;
    gpu_task->stage_in = NULL;
    gpu_task->stage_out = NULL;
#if defined(PARSEC_PROF_TRACE)
    gpu_task->prof_event_id = 0;
    gpu_task->prof_stage_key_end = -1;
    gpu_task->prof_stage_object_id = 0;
    gpu_task->prof_exec_state = PARSEC_GPU_TASK_PROF_EXEC_PENDING;
#endif
    gpu_task->again_count = 0;
    gpu_task->starve_tours = 0;
    gpu_task->ec = NULL;
    gpu_task->last_data_check_epoch = UINT64_MAX; /* force at least one validation for the task */
    gpu_task->nb_flows = 0;
    gpu_task->flow_info = NULL;
    gpu_task->priority = -1; // priority is inherited from the task
}
PARSEC_OBJ_CLASS_INSTANCE(parsec_gpu_task_t, parsec_list_item_t,
                          parsec_device_task_t_constructor, parsec_device_task_t_destructor);

static void parsec_device_dsl_task_t_constructor(parsec_gpu_dsl_task_t *gpu_dsl_task)
{
    memset(gpu_dsl_task->flows, 0, sizeof(gpu_dsl_task->flows));
    gpu_dsl_task->super.flow_info = gpu_dsl_task->flows;
}

PARSEC_OBJ_CLASS_INSTANCE(parsec_gpu_dsl_task_t, parsec_gpu_task_t,
                          parsec_device_dsl_task_t_constructor, NULL);

typedef struct parsec_gpu_pushout_plan_s {
    parsec_gpu_task_t *gpu_task;
    uint32_t remaining_flows;
    int      send_from_gpu_denied;  /**< the engine cannot send from accelerator memory */
    int      peers_incomplete;      /**< some accelerator cannot read another one */
} parsec_gpu_pushout_plan_t;

void parsec_device_gpu_discover_peer_mesh(void)
{
    int incomplete = 0;

    /* Peer access is not required to be symmetric, and it is the consumer that
     * decides whether it can read another device, so every device is asked
     * about all the others. */
    for( uint32_t consumer = 0; (consumer < parsec_nb_devices) && !incomplete; consumer++ ) {
        parsec_device_module_t *reader = parsec_mca_device_get(consumer);
        if( (NULL == reader) || !PARSEC_DEV_IS_GPU(reader->type) ) continue;
        for( uint32_t producer = 0; producer < parsec_nb_devices; producer++ ) {
            parsec_device_module_t *holder = parsec_mca_device_get(producer);
            if( (NULL == holder) || (consumer == producer) ) continue;
            if( !PARSEC_DEV_IS_GPU(holder->type) ) continue;
            if( !(((parsec_device_gpu_module_t*)reader)->peer_access_mask & (1 << producer)) ) {
                incomplete = 1;
                break;
            }
        }
    }
    parsec_device_peer_mesh_incomplete = incomplete;
}

static parsec_ontask_iterate_t
parsec_gpu_pushout_successor(parsec_execution_stream_t *es,
                             const parsec_task_t *newcontext,
                             const parsec_task_t *oldcontext,
                             const parsec_dep_t *dep,
                             parsec_dep_data_description_t *data,
                             int rank_src, int rank_dst, int vpid_dst,
                             data_repo_t *successor_repo, parsec_key_t successor_repo_key,
                             void *param)
{
    parsec_gpu_pushout_plan_t *plan = (parsec_gpu_pushout_plan_t*)param;
    uint32_t flow_bit;
    int needs_host_copy;

    (void)es; (void)newcontext; (void)oldcontext; (void)data; (void)vpid_dst;
    (void)successor_repo; (void)successor_repo_key;

    if( (NULL == dep) || (NULL == dep->belongs_to) ) {
        return PARSEC_ITERATE_CONTINUE;
    }
    flow_bit = (1U << dep->belongs_to->flow_index);
    if( 0 == (plan->remaining_flows & flow_bit) ) {
        return (0 == plan->remaining_flows) ? PARSEC_ITERATE_STOP : PARSEC_ITERATE_CONTINUE;
    }
    if( rank_src != rank_dst ) {
        /* The communication engine is not allowed to send from accelerator
         * memory, so a remote successor must observe the CPU copy.
         */
        needs_host_copy = plan->send_from_gpu_denied;
    } else if( !PARSEC_DEV_IS_GPU(parsec_task_class_device_types(newcontext->task_class)) ) {
        /* A successor with no accelerator incarnation runs on the host wherever
         * it is scheduled, and reads this flow from the host copy.
         */
        needs_host_copy = 1;
    } else {
        /* Where a local successor will be scheduled is not known here, so any
         * accelerator is a possible destination. When one of them cannot read
         * the memory this flow is being written to, the host copy is the only
         * medium that reaches it.
         */
        needs_host_copy = plan->peers_incomplete;
    }
    if( needs_host_copy ) {
        plan->gpu_task->pushout |= flow_bit;
        plan->remaining_flows &= ~flow_bit;
    }
    return (0 == plan->remaining_flows) ? PARSEC_ITERATE_STOP : PARSEC_ITERATE_CONTINUE;
}

static void
parsec_gpu_task_update_pushout(parsec_execution_stream_t *es,
                               parsec_device_gpu_module_t *gpu_device,
                               parsec_gpu_task_t *gpu_task)
{
    const parsec_task_t *this_task = gpu_task->ec;
    const parsec_task_class_t *tc = this_task->task_class;
    parsec_gpu_pushout_plan_t plan;
    uint32_t action_mask = 0;
    int i, j;

    if( NULL == tc->iterate_successors ) {
        return;
    }
    /* The successors of a task are looked up here through its own iterator,
     * which has to ask without doing: no data handed over, no reference taken
     * or given back, no successor activated. DTD's does so when it is not
     * given an action to carry out. It then sees the successors inserted so
     * far, and says nothing of the ones that come later.
     */
    const int dtd_successors = (PARSEC_TASKPOOL_TYPE_DTD == this_task->taskpool->taskpool_type);

#if defined(DISTRIBUTED)
    /* The bytes this task wrote are on this device. A remote successor can be
     * handed that pointer only when the engine accepts this device's type. */
    plan.send_from_gpu_denied =
        (0 == (parsec_comm_buffer_device_types & gpu_device->super.type));
#else
    (void)gpu_device;
    plan.send_from_gpu_denied = 0;  /* there are no remote successors to begin with */
#endif  /* defined(DISTRIBUTED) */
    plan.peers_incomplete = parsec_device_peer_mesh_incomplete;

    plan.gpu_task = gpu_task;
    plan.remaining_flows = 0;
    /* Keep pushout bits already set by upper layers, notably final writes back
     * to data collections. This pass only discovers task successors that cannot
     * consume an accelerator pointer.
     */
    for( i = 0; i < tc->nb_flows; i++ ) {
        const parsec_flow_t *flow = gpu_task->flow_info[i].flow;
        if( NULL == flow ) {
            continue;
        }
        if( !(flow->flow_flags & PARSEC_FLOW_ACCESS_WRITE) ) {
            continue;
        }
        if( gpu_task->pushout & (1U << flow->flow_index) ) {
            continue;
        }
        plan.remaining_flows |= (1U << flow->flow_index);
        if( dtd_successors ) {
            /* DTD has no dependencies to name: it takes the flows. */
            action_mask |= (1U << flow->flow_index);
            continue;
        }
        for( j = 0; (j < MAX_DEP_OUT_COUNT) && (NULL != flow->dep_out[j]); j++ ) {
            action_mask |= (1U << flow->dep_out[j]->dep_index);
        }
    }

    if( (0 == action_mask) || (0 == plan.remaining_flows) ) {
        return;
    }
    tc->iterate_successors(es, this_task, action_mask,
                           parsec_gpu_pushout_successor, &plan);
}

static inline int
parsec_gpu_has_protected_cpu_mirror(parsec_data_t *data)
{
    parsec_data_copy_t *cpu_copy;

    if( (NULL == data) || (NULL != data->dc) ) {
        return 0;
    }
    cpu_copy = data->device_copies[0];
    return (NULL != cpu_copy) &&
           (0 != (cpu_copy->flags & PARSEC_DATA_FLAG_CPU_MIRROR_PROTECTED));
}

static inline int
parsec_device_check_space_needed(parsec_device_gpu_module_t *gpu_device,
                                 parsec_gpu_task_t *gpu_task)
{
    int space_needed = 0;
    parsec_task_t *this_task = gpu_task->ec;
    parsec_data_t *original;
    parsec_data_copy_t *data;
    const parsec_flow_t *flow;

    /* would have been this_task->task_class->nb_flows for classical DSL */
    for( uint32_t i = 0; i < gpu_task->nb_flows; i++ ) {
        /* Make sure data_in is not NULL */
        if( NULL == this_task->data[i].data_in ) continue;

        flow = gpu_task->flow_info[i].flow;
        if(PARSEC_FLOW_ACCESS_NONE == (PARSEC_FLOW_ACCESS_MASK & flow->flow_flags)) continue;

        data = this_task->data[i].data_in;
        if (data == NULL) continue;

        original = data->original;
        if( NULL != PARSEC_DATA_GET_COPY(original, gpu_device->super.device_index) ) {
            continue;
        }
        if(flow->flow_flags & PARSEC_FLOW_ACCESS_READ)
            space_needed++;
    }
    return space_needed;
}

#if defined(PARSEC_PROF_TRACE)
void parsec_device_init_profiling(void)
{
    if(parsec_gpu_profiling_initiated == 0) {
        parsec_profiling_add_dictionary_keyword("gpu", "fill:#66ff66",
                                                0, NULL,
                                                &parsec_gpu_own_GPU_key_start, &parsec_gpu_own_GPU_key_end);
        parsec_profiling_add_dictionary_keyword("movein", "fill:#33FF33",
                                                sizeof(parsec_profile_data_collection_info_t),
                                                PARSEC_PROFILE_DATA_COLLECTION_INFO_CONVERTOR,
                                                &parsec_gpu_movein_key_start, &parsec_gpu_movein_key_end);
        parsec_profiling_add_dictionary_keyword("moveout", "fill:#ffff66",
                                                sizeof(parsec_profile_data_collection_info_t),
                                                PARSEC_PROFILE_DATA_COLLECTION_INFO_CONVERTOR,
                                                &parsec_gpu_moveout_key_start, &parsec_gpu_moveout_key_end);
        parsec_profiling_add_dictionary_keyword("prefetch", "fill:#66ff66",
                                                sizeof(parsec_profile_data_collection_info_t),
                                                PARSEC_PROFILE_DATA_COLLECTION_INFO_CONVERTOR,
                                                &parsec_gpu_prefetch_key_start, &parsec_gpu_prefetch_key_end);
        parsec_profiling_add_dictionary_keyword("gpu_mem_alloc", "fill:#FF66FF",
#if (PARSEC_SIZEOF_SIZE_T == 4)
                                                sizeof(uint32_t), "size{uint32_t}",
#elif (PARSEC_SIZEOF_SIZE_T == 8)
                                                sizeof(uint64_t), "size{uint64_t}",
#else
#error "Unsupported case: sizeof(size_t) is neither 8 nor 4"
#endif // PARSEC_SIZEOF_SIZE_T
                                                &parsec_gpu_allocate_memory_key, &parsec_gpu_free_memory_key);
        parsec_profiling_add_dictionary_keyword("gpu_mem_use", "fill:#FF66FF",
                                                sizeof(parsec_device_gpu_memory_prof_info_t),
                                                PARSEC_DEVICE_GPU_MEMORY_PROF_INFO_CONVERTER,
                                                &parsec_gpu_use_memory_key_start, &parsec_gpu_use_memory_key_end);
        parsec_gpu_profiling_initiated = 1;
    }
}
#endif

void parsec_device_enable_debug(void)
{
    if(parsec_gpu_output_stream == -1) {
        parsec_gpu_output_stream = parsec_device_output;
        if( parsec_gpu_verbosity >= 0 ) {
            parsec_gpu_output_stream = parsec_output_open(NULL);
            parsec_output_set_verbosity(parsec_gpu_output_stream, parsec_gpu_verbosity);
        }
    }
}


void* parsec_device_pop_workspace(parsec_device_gpu_module_t* gpu_device,
                                  parsec_gpu_exec_stream_t* gpu_stream, size_t size)
{
    (void)gpu_device; (void)gpu_stream; (void)size;
    void *work = NULL;

#if !defined(PARSEC_GPU_ALLOC_PER_TILE)
    if (gpu_stream->workspace == NULL) {
        gpu_stream->workspace = (parsec_gpu_workspace_t *)malloc(sizeof(parsec_gpu_workspace_t));
        gpu_stream->workspace->total_workspace = PARSEC_GPU_MAX_WORKSPACE;
        gpu_stream->workspace->stack_head = PARSEC_GPU_MAX_WORKSPACE - 1;

        for( int i = 0; i < PARSEC_GPU_MAX_WORKSPACE; i++ ) {
            gpu_stream->workspace->workspace[i] = zone_malloc( gpu_device->memory, size);
            PARSEC_DEBUG_VERBOSE(30, parsec_gpu_output_stream,
                                 "GPU[%d:%s] Succeeded Allocating workspace %d (device_ptr %p)",
                                 gpu_device->super.device_index, gpu_device->super.name,
                                 i, gpu_stream->workspace->workspace[i]);
#if defined(PARSEC_PROF_TRACE)
            if((gpu_device->trackable_events & PARSEC_PROFILE_GPU_TRACK_MEM_USE) &&
               (gpu_device->exec_stream[0]->prof_event_track_enable ||
                gpu_device->exec_stream[1]->prof_event_track_enable)) {
                parsec_profiling_trace_flags(gpu_stream->profiling,
                                             parsec_gpu_allocate_memory_key, (int64_t)
                                             gpu_stream->workspace->workspace[i], gpu_device->super.device_index,
                                             &size, PARSEC_PROFILING_EVENT_COUNTER|PARSEC_PROFILING_EVENT_HAS_INFO);
            }
#endif
        }
    }
    if (gpu_stream->workspace->stack_head < 0) {
        parsec_fatal("parsec_device_pop_workspace: user requested more than %d GPU workspaces which is the current hard-coded limit per GPU stream\n", PARSEC_GPU_MAX_WORKSPACE);
        return NULL;
    }
    work = gpu_stream->workspace->workspace[gpu_stream->workspace->stack_head];
    gpu_stream->workspace->stack_head --;
#endif /* !defined(PARSEC_GPU_ALLOC_PER_TILE) */
    return work;
}

int parsec_device_push_workspace(parsec_device_gpu_module_t* gpu_device, parsec_gpu_exec_stream_t* gpu_stream)
{
    (void)gpu_device; (void)gpu_stream;
#if !defined(PARSEC_GPU_ALLOC_PER_TILE)
    gpu_stream->workspace->stack_head ++;
    assert (gpu_stream->workspace->stack_head < PARSEC_GPU_MAX_WORKSPACE);
#endif /* !defined(PARSEC_GPU_ALLOC_PER_TILE) */
    return 0;
}

int parsec_device_free_workspace(parsec_device_gpu_module_t * gpu_device)
{
    (void)gpu_device;
#if !defined(PARSEC_GPU_ALLOC_PER_TILE)
    int i, j;
    for( i = 0; i < gpu_device->num_exec_streams; i++ ) {
        parsec_gpu_exec_stream_t *gpu_stream = gpu_device->exec_stream[i];
        if (gpu_stream->workspace != NULL) {
            for (j = 0; j < gpu_stream->workspace->total_workspace; j++) {
#if defined(PARSEC_PROF_TRACE)
                if((gpu_device->trackable_events & PARSEC_PROFILE_GPU_TRACK_MEM_USE) &&
                   (gpu_device->exec_stream[0]->prof_event_track_enable ||
                    gpu_device->exec_stream[1]->prof_event_track_enable)) {
                    parsec_profiling_trace_flags(gpu_stream->profiling,
                                                 parsec_gpu_allocate_memory_key, (int64_t)
                                                 gpu_stream->workspace->workspace[i], gpu_device->super.device_index,
                                                 NULL, PARSEC_PROFILING_EVENT_COUNTER);
                }
#endif
                PARSEC_DEBUG_VERBOSE(30, parsec_gpu_output_stream,
                                     "GPU[%d:%s] Release workspace %d (device_ptr %p)",
                                     gpu_device->super.device_index, gpu_device->super.name,
                                     j, gpu_stream->workspace->workspace[j]);
                zone_free( gpu_device->memory, gpu_stream->workspace->workspace[j] );
            }
            free(gpu_stream->workspace);
            gpu_stream->workspace = NULL;
        }
    }
#endif /* !defined(PARSEC_GPU_ALLOC_PER_TILE) */
    return 0;
}

#if defined(PARSEC_DEBUG_NOISIER)
char *parsec_device_describe_gpu_task( char *tmp, size_t len, parsec_gpu_task_t *gpu_task )
{
    char buffer[64];
    parsec_data_t *data;
    switch( gpu_task->task_type ) {
        case PARSEC_GPU_TASK_TYPE_KERNEL:
            return parsec_task_snprintf(tmp, len, gpu_task->ec);
        case PARSEC_GPU_TASK_TYPE_PREFETCH:
            assert(NULL != gpu_task->ec);
            assert(NULL != gpu_task->ec->data[0].data_in );
            data = gpu_task->ec->data[0].data_in->original;
            if( NULL == data || NULL == data->dc )
                snprintf(tmp, len, "PREFETCH for unbound data %p", data);
            else {
                data->dc->key_to_string(data->dc, data->key, buffer, 64);
                snprintf(tmp, len, "PREFETCH for %s (data %p)", buffer, data);
            }
            return tmp;
        case PARSEC_GPU_TASK_TYPE_WARMUP:
            assert(NULL != gpu_task->copy->original && NULL != gpu_task->copy->original->dc);
            gpu_task->copy->original->dc->key_to_string(gpu_task->copy->original->dc, gpu_task->copy->original->key, buffer, 64);
            snprintf(tmp, len, "WARMUP %s on device %d",
                     buffer, gpu_task->copy->device_index);
            return tmp;
        case PARSEC_GPU_TASK_TYPE_D2HTRANSFER:
            snprintf(tmp, len, "Device to Host Transfer");
            return tmp;
        case PARSEC_GPU_TASK_TYPE_WRITEBACK:
            snprintf(tmp, len, "Request to write data copy %p back to the host", gpu_task->ec->data[0].data_in);
            return tmp;
        case PARSEC_GPU_TASK_TYPE_D2D_COMPLETE:
            snprintf(tmp, len, "D2D Transfer Complete for data copy %p [ref_count %d]",
                     gpu_task->ec->data[0].data_out, gpu_task->ec->data[0].data_out->super.super.obj_reference_count);
            return tmp;
        default:
            snprintf(tmp, len, "*** Internal Error: unknown gpu task type %d ***", gpu_task->task_type);
            return tmp;
    }
}
#endif

void parsec_device_dump_exec_stream(parsec_gpu_exec_stream_t* exec_stream)
{
    char task_str[128];
    int i;

    parsec_debug_verbose(0, parsec_gpu_output_stream,
                         "Dev: GPU stream %s{%p} [events = %d, start = %d, end = %d, executed = %d]",
                         exec_stream->name, exec_stream, exec_stream->max_events, exec_stream->start, exec_stream->end,
                         exec_stream->executed);
    for( i = 0; i < exec_stream->max_events; i++ ) {
        if( NULL == exec_stream->tasks[i] ) continue;
        parsec_debug_verbose(0, parsec_gpu_output_stream,
                             "    %d: %s", i, parsec_task_snprintf(task_str, 128, exec_stream->tasks[i]->ec));
    }
    /* Don't yet dump the fifo_pending queue */
}

/* Nothing calls this: it is here to be called from a debugger. It reads the
 * device lists like everybody else does, without a lock, so a dump taken while
 * the device has a manager may show a list in the middle of being changed.
 */
void parsec_device_dump_gpu_state(parsec_device_gpu_module_t* gpu_device)
{
    int i;
    uint64_t data_in_host, data_in_dev = 0;

    data_in_host = gpu_device->super.data_in_from_device[0];
    for(int i = 1; i < gpu_device->super.data_in_array_size; i++) {
        data_in_dev += gpu_device->super.data_in_from_device[i];
    }

    parsec_output(parsec_gpu_output_stream,
                  "\n\nDevice %s:%d (%p) epoch %zu\n"
                  "\tpeer mask %x executed tasks %llu streams %d\n"
                  "\tstats transferred [in: %llu from host %llu from other device out: %llu] required [in: %llu out: %llu]\n",
                  gpu_device->super.name, gpu_device->super.device_index, gpu_device, gpu_device->data_avail_epoch,
                  gpu_device->peer_access_mask, (unsigned long long)gpu_device->super.executed_tasks, gpu_device->num_exec_streams,
                  (unsigned long long)data_in_host, (unsigned long long)data_in_dev,
                  (unsigned long long)gpu_device->super.data_out_to_host,
                  (unsigned long long)gpu_device->super.required_data_in, (unsigned long long)gpu_device->super.required_data_out);
    for( i = 0; i < gpu_device->num_exec_streams; i++ ) {
        parsec_device_dump_exec_stream(gpu_device->exec_stream[i]);
    }
    if( !parsec_list_nolock_is_empty(&gpu_device->gpu_mem_lru) ) {
        parsec_output(parsec_gpu_output_stream, "#\n# LRU list\n#\n");
        i = 0;
        PARSEC_LIST_NOLOCK_ITERATOR(&gpu_device->gpu_mem_lru, item,
                             {
                                 parsec_gpu_data_copy_t* gpu_copy = (parsec_gpu_data_copy_t*)item;
                                 parsec_output(parsec_gpu_output_stream, "  %d. elem %p flags 0x%x GPU mem %p\n",
                                               i, gpu_copy, gpu_copy->flags, gpu_copy->device_private);
                                 parsec_data_copy_dump(gpu_copy);
                                 i++;
                             });
    }
    if( !parsec_list_nolock_is_empty(&gpu_device->gpu_mem_owned_lru) ) {
        parsec_output(parsec_gpu_output_stream, "#\n# Owned LRU list\n#\n");
        i = 0;
        PARSEC_LIST_NOLOCK_ITERATOR(&gpu_device->gpu_mem_owned_lru, item,
                             {
                                 parsec_gpu_data_copy_t* gpu_copy = (parsec_gpu_data_copy_t*)item;
                                 parsec_output(parsec_gpu_output_stream, "  %d. elem %p flags 0x%x GPU mem %p\n",
                                               i, gpu_copy, gpu_copy->flags, gpu_copy->device_private);
                                 parsec_data_copy_dump(gpu_copy);
                                 i++;
                             });
    }
    parsec_output(parsec_gpu_output_stream, "\n\n");
}


static parsec_flow_t parsec_device_data_prefetch_flow = {
    .name = "PREFETCH FLOW",
    .flow_flags = PARSEC_FLOW_ACCESS_READ,
    .flow_index = 0,
};

static parsec_task_class_t parsec_device_data_prefetch_tc = {
    .name = "DEVICE PREFETCH",
    .flags = 0,
    .task_class_id = 0,
    .nb_flows = 1,
    .nb_parameters = 0,
    .nb_locals = 0,
    .dependencies_goal = 0,
    .params = { NULL, },
    .in = { &parsec_device_data_prefetch_flow, NULL },
    .out = { NULL, },
    .priority = NULL,
    .properties = NULL,
    .initial_data = NULL,
    .final_data = NULL,
    .data_affinity = NULL,
    .key_functions = NULL,
    .make_key = NULL,
    .get_datatype = NULL,
    .prepare_input = NULL,
    .incarnations = NULL,
    .prepare_output = NULL,
    .find_deps = NULL,
    .iterate_successors = NULL,
    .iterate_predecessors = NULL,
    .release_deps = NULL,
    .complete_execution = NULL,
    .new_task = NULL,
    .release_task = NULL,
    .fini = NULL
};

static int
parsec_device_release_resources_prefetch_task(parsec_device_gpu_module_t* gpu_device,
                        parsec_gpu_task_t** out_task)
{
#if defined(PARSEC_DEBUG_NOISIER)
    char tmp[MAX_TASK_STRLEN];
#endif
    parsec_gpu_task_t *gpu_task = *out_task;
    (void)gpu_device;
    PARSEC_DEBUG_VERBOSE(10, parsec_gpu_output_stream,  "GPU[%d:%s]: Releasing resources for task %s (%p with ec %p)",
                         gpu_device->super.device_index, gpu_device->super.name, parsec_device_describe_gpu_task(tmp, MAX_TASK_STRLEN, gpu_task),
                         gpu_task, gpu_task->ec);
    assert( PARSEC_GPU_TASK_TYPE_PREFETCH == gpu_task->task_type );
    PARSEC_DATA_COPY_RELEASE( gpu_task->ec->data[0].data_in);
    free( gpu_task->ec );
    gpu_task->ec = NULL;
    return 0;
}

#if defined(PARSEC_DEBUG_NOISIER)
static char *parsec_device_debug_advice_to_string(int advice)
{
    switch(advice) {
    case PARSEC_DEV_DATA_ADVICE_PREFETCH:
        return "Prefetch";
    case PARSEC_DEV_DATA_ADVICE_PREFERRED_DEVICE:
        return "Set Preferred Device";
    case PARSEC_DEV_DATA_ADVICE_WARMUP:
        return "Mark data as recently used";
    default:
        assert(0);
        return "Undefined advice";
    }
}
#endif

int
parsec_device_data_advise(parsec_device_module_t *dev, parsec_data_t *data, int advice)
{
    parsec_device_gpu_module_t* gpu_device = (parsec_device_gpu_module_t*)dev;
#if defined(PARSEC_DEBUG_NOISIER)
    char buffer[64];
    if(NULL != data->dc) {
        data->dc->key_to_string(data->dc, data->key, buffer, 64);
    } else {
        snprintf(buffer, 64, "unbound data");
    }
#endif

    PARSEC_DEBUG_VERBOSE(10, parsec_gpu_output_stream,  "GPU[%d:%s]: User provides advice %s of %s (%p)",
                         gpu_device->super.device_index, gpu_device->super.name,
                         parsec_device_debug_advice_to_string(advice),
                         buffer,
                         data);

    switch(advice) {
    case PARSEC_DEV_DATA_ADVICE_PREFERRED_DEVICE:
        data->preferred_device = dev->device_index;
        break;
    case PARSEC_DEV_DATA_ADVICE_PREFETCH:
        {
            if( parsec_type_contiguous(data->device_copies[ data->owner_device ]->dtt) != PARSEC_SUCCESS){
                parsec_warning( "GPU[%d:%s]: PARSEC_DEV_DATA_ADVICE_PREFETCH cannot be applied to non contiguous types @%s:%d",
                                gpu_device->super.device_index, gpu_device->super.name, __func__, __LINE__);
                return PARSEC_ERROR;
            }
            parsec_gpu_task_t* gpu_task = (parsec_gpu_task_t*)PARSEC_OBJ_NEW(parsec_gpu_dsl_task_t);
            gpu_task->task_type = PARSEC_GPU_TASK_TYPE_PREFETCH;
            /* A prefetch is advice, and the device may have no manager to hand it
             * to: it is left in the pending queue without a slot in
             * gpu_device->mutex, and the manager takes the slot when it takes
             * the prefetch from the queue (see parsec_gpu_prepare_incoming_tasks()).
             * Taking one here would make a device without manager look managed.
             * One that no manager took by the time the device is finalized is
             * dropped when the device is torn down (parsec_device_memory_release()). */
            gpu_task->ec = calloc(1, sizeof(parsec_task_t));
            PARSEC_OBJ_CONSTRUCT(gpu_task->ec, parsec_task_t);
            gpu_task->ec->task_class = &parsec_device_data_prefetch_tc;
            /* The pending heap compares gpu_task->priority, not gpu_task->ec->priority:
             * priority inheritance from ec normally happens in
             * parsec_device_kernel_scheduler(), which this direct-enqueue path bypasses.
             * Without this, gpu_task->priority keeps its constructor default of -1 and
             * this prefetch task is treated as lower priority than any normal task,
             * even ones with the same (default 0) ec->priority. */
            gpu_task->priority = gpu_task->ec->priority;
            gpu_task->nb_flows = 1;
            gpu_task->flow_info[0].flow = &parsec_device_data_prefetch_flow;
            gpu_task->flow_info[0].flow_span = data->device_copies[ data->owner_device ]->original->span;
            gpu_task->flow_info[0].source = NULL;
            gpu_task->stage_in  = parsec_default_gpu_stage_in;
            gpu_task->stage_out = parsec_default_gpu_stage_out;
            PARSEC_DEBUG_VERBOSE(20, parsec_debug_output, "Retain data copy %p [ref_count %d]",
                                 data->device_copies[ data->owner_device ],
                                 data->device_copies[ data->owner_device ]->super.super.obj_reference_count);
            PARSEC_DATA_COPY_RETAIN(data->device_copies[ data->owner_device ]);
            gpu_task->ec->data[0].data_in = data->device_copies[ data->owner_device ];
            gpu_task->ec->data[0].data_out = NULL;
            gpu_task->ec->data[0].source_repo_entry = NULL;
            gpu_task->ec->data[0].source_repo = NULL;
            PARSEC_DEBUG_VERBOSE(10, parsec_gpu_output_stream,
                                 "GPU[%d:%s]: data copy %p [ref_count %d] linked to prefetch gpu task %p on GPU copy %p",
                                 gpu_device->super.device_index, gpu_device->super.name, gpu_task->ec->data[0].data_in, gpu_task->ec->data[0].data_in->super.super.obj_reference_count,
                                 gpu_task, gpu_task->ec->data[0].data_out);
            parsec_lifo_push( &(gpu_device->pending), (parsec_list_item_t*)gpu_task );
            return PARSEC_SUCCESS;
        }
        break;
    case PARSEC_DEV_DATA_ADVICE_WARMUP:
        return PARSEC_ERR_NOT_IMPLEMENTED;
        break;
    default:
        assert(0);
        return PARSEC_ERR_NOT_FOUND;
    }
    return PARSEC_SUCCESS;
}

/**
 * Register a taskpool with a device by checking that the device
 * supports the dynamic function required by the different incarnations.
 * If multiple devices of the same type exists we assume that all have
 * the same capabilities.
 */
int
parsec_device_taskpool_register(parsec_device_module_t* device,
                                parsec_taskpool_t* tp)
{
    parsec_device_gpu_module_t* gpu_device = (parsec_device_gpu_module_t*)device;
    int32_t rc = PARSEC_ERR_NOT_FOUND;
    uint32_t i, j;

    /**
     * Detect if a particular chore has a dynamic load dependency and if yes
     * load the corresponding module and find the function.
     */
    assert(PARSEC_DEV_IS_GPU(device->type));
    assert(tp->devices_index_mask & (1 << device->device_index));

    for( i = 0; i < tp->nb_task_classes; i++ ) {
        const parsec_task_class_t* tc = tp->task_classes_array[i];
        __parsec_chore_t* chores = (__parsec_chore_t*)tc->incarnations;
        for( j = 0; NULL != chores[j].hook; j++ ) {
            if( !(chores[j].type & device->type) )
                continue;
            if( NULL != chores[j].dyld_fn ) {
                /* the function has been set for another device of the same type */
                return PARSEC_SUCCESS;
            }
            if ( NULL == chores[j].dyld ) {
                chores[j].dyld_fn = NULL;  /* No dynamic support required for this kernel */
                rc = PARSEC_SUCCESS;
            } else {
                void* devf = gpu_device->find_incarnation(gpu_device, chores[j].dyld);
                if( NULL != devf ) {
                    chores[j].dyld_fn = devf;
                    rc = PARSEC_SUCCESS;
                }
            }
        }
    }
    if( PARSEC_SUCCESS != rc ) {
        tp->devices_index_mask &= ~(1 << device->device_index);  /* drop support for this device */
        parsec_debug_verbose(10, parsec_gpu_output_stream,
                             "Device %d:%s disabled for taskpool %d:%s (%p)", device->device_index, device->name,
                             tp->taskpool_id, tp->taskpool_name, tp);
    }
    return rc;
}

int
parsec_device_taskpool_unregister(parsec_device_module_t* device, parsec_taskpool_t* tp)
{
    (void)device; (void)tp;
    return PARSEC_SUCCESS;
}

/**
 * Attach a device to a PaRSEC context. A device can only be attached to
 * a single context at the time.
 */
int
parsec_device_attach( parsec_device_module_t* device, parsec_context_t* context )
{
    return parsec_mca_device_add(context, device);
}

/**
 * Detach a device from a context. Both the context and the device remain
 * valid, they are simply disconnected.
 * This function should only be called once all tasks and all data related to the
 * context has been removed from the device.
 */
int
parsec_device_detach( parsec_device_module_t* device, parsec_context_t* context )
{
    (void)context;
    return parsec_mca_device_remove(device);
}

/**
 * This function reserve the memory_percentage of the total device memory for PaRSEC.
 * This memory will be managed in chunks of size eltsize. However, multiple chunks
 * can be reserved in a single allocation.
 */
int
parsec_device_memory_reserve( parsec_device_gpu_module_t* gpu_device,
                              int           memory_percentage,
                              int           number_blocks,
                              size_t        eltsize )
{
    int rc;

    size_t alloc_size;
    size_t total_mem, initial_free_mem;
    size_t mem_elem_per_gpu = 0;

    rc = gpu_device->set_device(gpu_device);
    if(PARSEC_SUCCESS != rc)
        return rc;

    /* Determine how much memory we can allocate */
    rc = gpu_device->memory_info( gpu_device, &initial_free_mem, &total_mem );
    if(PARSEC_SUCCESS != rc)
        return rc;

    if( number_blocks != -1 ) {
        if( number_blocks == 0 ) {
            parsec_warning("GPU[%d:%s] Invalid argument: requesting 0 bytes of memory",
                           gpu_device->super.device_index, gpu_device->super.name);
            return PARSEC_ERROR;
        }
        alloc_size = number_blocks * eltsize;
    } else {
        /* number_blocks == -1 means memory_percentage is used */
        alloc_size = (memory_percentage * initial_free_mem) / 100;
        /* round-up in eltsize */
        alloc_size = eltsize * ((alloc_size + eltsize - 1 ) / eltsize);
    }
    if( alloc_size >= initial_free_mem ) {
        /* Mapping more than 100% of GPU memory is obviously wrong
         * Mapping exactly 100% of the GPU memory ends up producing errors about __global__ function call is not configured
         * Mapping 95% works with low-end GPUs like 1060, how much to let available for gpu runtime, I don't know how to calculate */
        parsec_warning("GPU[%d:%s] Requested %zd bytes on GPU device, but only %zd bytes are available -- reducing allocation to 95%% of max available",
                       gpu_device->super.device_index, gpu_device->super.name, alloc_size, initial_free_mem);
        alloc_size = (95 * initial_free_mem) / 100;
        /* round-up in eltsize */
        alloc_size = eltsize * ((alloc_size + eltsize - 1 ) / eltsize);
    }
    if( alloc_size < eltsize ) {
        /* Handle another kind of jokers entirely, and cases of
         * not enough memory on the device */
        parsec_warning("GPU[%d:%s] Cannot allocate at least one element",
                       gpu_device->super.device_index, gpu_device->super.name);
        return PARSEC_ERROR;
    }

    /* the data copies describing the device memory are recycled through a device-local free-list */
    if( NULL == gpu_device->data_copy_freelist.lifo ) {
        rc = PARSEC_OBJ_FREELIST_CONSTRUCT(&gpu_device->data_copy_freelist, parsec_data_copy_t);
        if(PARSEC_SUCCESS != rc) {
            parsec_warning("GPU[%d:%s] Cannot allocate the free-list of data copies",
                           gpu_device->super.device_index, gpu_device->super.name);
            return rc;
        }
    }

#if defined(PARSEC_GPU_ALLOC_PER_TILE)
    size_t free_mem = initial_free_mem;
    /*
     * We allocate a bunch of tiles that will be used
     * during the computations
     */
    while( (free_mem > eltsize )
           && ((total_mem - free_mem) < alloc_size) ) {
        parsec_gpu_data_copy_t* gpu_elem;
        void *device_ptr;

        rc = gpu_device->memory_allocate(gpu_device, eltsize, &device_ptr);
        if(PARSEC_SUCCESS != rc) {
            size_t _free_mem, _total_mem;
            gpu_device->memory_info(gpu_device, &_free_mem, &_total_mem );
            parsec_inform("GPU[%d:%s] Per context: free mem %zu total mem %zu (allocated tiles %zu)",
                          gpu_device->super.device_index, gpu_device->super.name,_free_mem, _total_mem, mem_elem_per_gpu);
            break;
        }
        gpu_elem = PARSEC_OBJ_NEW(parsec_data_copy_t, &gpu_device->data_copy_freelist.super);
        PARSEC_DEBUG_VERBOSE(20, parsec_gpu_output_stream,
                            "GPU[%d:%s] Allocate GPU copy %p [ref_count %d] for data [%p]",
                            gpu_device->super.device_index, gpu_device->super.name,gpu_elem, gpu_elem->super.obj_reference_count, NULL);
        gpu_elem->device_private = (void*)(long)device_ptr;
        gpu_elem->flags |= PARSEC_DATA_FLAG_PARSEC_OWNED;
        gpu_elem->device_index = gpu_device->super.device_index;
        mem_elem_per_gpu++;
        PARSEC_DEBUG_VERBOSE(20, parsec_gpu_output_stream,
                            "GPU[%d:%s] Insert GPU copy %p [ref_count %d] in LRU",
                            gpu_device->super.device_index, gpu_device->super.name, gpu_elem, gpu_elem->super.obj_reference_count);
        parsec_list_nolock_push_back( &gpu_device->gpu_mem_lru, (parsec_list_item_t*)gpu_elem );
        gpu_device->memory_info( gpu_device, &free_mem, &total_mem );
    }
    if( 0 == mem_elem_per_gpu && parsec_list_nolock_is_empty( &gpu_device->gpu_mem_lru ) ) {
        parsec_warning("GPU[%d:%s] Cannot allocate memory on GPU %s. Skip it!", gpu_device->super.device_index, gpu_device->super.name, gpu_device->super.name);
    }
    else {
        PARSEC_DEBUG_VERBOSE(20, parsec_gpu_output_stream,
                             "GPU[%d:%s] Allocate %zu tiles on the GPU memory",
                             gpu_device->super.device_index, gpu_device->super.name, mem_elem_per_gpu );
    }
    PARSEC_DEBUG_VERBOSE(20, parsec_gpu_output_stream,
                         "GPU[%d:%s] Allocate %zu tiles on the GPU memory", gpu_device->super.device_index, gpu_device->super.name, mem_elem_per_gpu);
#else
    if( NULL == gpu_device->memory ) {
        void* base_ptr;

        rc = gpu_device->memory_allocate(gpu_device, alloc_size, &base_ptr);
        if(PARSEC_SUCCESS != rc) {
            parsec_warning("GPU[%d:%s] Allocating %zu bytes of memory on the GPU device failed (initial_free_mem was %zu)",
                           gpu_device->super.device_index, gpu_device->super.name, alloc_size, initial_free_mem);
            gpu_device->memory = NULL;
            parsec_obj_freelist_destruct(&gpu_device->data_copy_freelist);
            return PARSEC_ERROR;
        }

        assert(alloc_size % eltsize == 0); /* we rounded up earlier... */
        mem_elem_per_gpu = alloc_size / eltsize;
        gpu_device->memory = zone_malloc_init( base_ptr, mem_elem_per_gpu, eltsize );
        if( gpu_device->memory == NULL ) {
            parsec_warning("GPU[%d:%s] Failed trying to allocate %zu bytes. We tried to do so based on an initial_free_mem of %zu bytes and elt_size of %zu bytes",
                           gpu_device->super.device_index, gpu_device->super.name, alloc_size, initial_free_mem, eltsize);
            parsec_obj_freelist_destruct(&gpu_device->data_copy_freelist);
            return PARSEC_ERROR;
        }

        PARSEC_DEBUG_VERBOSE(20, parsec_gpu_output_stream,
                            "GPU[%d:%s] Allocate %zu segments of size %zu on the GPU memory",
                            gpu_device->super.device_index, gpu_device->super.name, mem_elem_per_gpu, eltsize );
    }
#endif
    gpu_device->mem_block_size = eltsize;
    gpu_device->mem_nb_blocks = mem_elem_per_gpu;
    gpu_device->mem_evict_threshold = parsec_gpu_mem_evict_upper;
    gpu_device->mem_evict_barren_epoch = UINT64_MAX;

    return PARSEC_SUCCESS;
}

static void parsec_device_memory_release_list(parsec_device_gpu_module_t* gpu_device,
                                              parsec_list_t* list)
{
    parsec_list_item_t* item;

    while(NULL != (item = parsec_list_nolock_pop_front(list)) ) {
        parsec_gpu_data_copy_t* gpu_copy = (parsec_gpu_data_copy_t*)item;
        parsec_data_t* original = gpu_copy->original;

        PARSEC_DEBUG_VERBOSE(35, parsec_gpu_output_stream,
                            "GPU[%d:%s] Release GPU copy %p (device_ptr %p) [ref_count %d: must be 1], attached to %p, in map %p",
                            gpu_device->super.device_index, gpu_device->super.name, gpu_copy, gpu_copy->device_private, gpu_copy->super.super.obj_reference_count,
                             original, (NULL != original ? original->dc : NULL));
        assert( gpu_copy->device_index == gpu_device->super.device_index );
        if( NULL == gpu_copy->device_private ) {
            PARSEC_DEBUG_VERBOSE(35, parsec_gpu_output_stream,
                                 "GPU[%d:%s] copy %p is dangling without private data. This is OK.",
                                 gpu_device->super.device_index, gpu_device->super.name, (void*)gpu_copy);
            goto release_and_continue;
        }
        if( NULL == gpu_copy->original ) {
            PARSEC_DEBUG_VERBOSE(35, parsec_gpu_output_stream,
                                 "GPU[%d:%s] copy %p detached from a data but not yet reclaimed!",
                                 gpu_device->super.device_index, gpu_device->super.name, (void*)gpu_copy);
        }
        if (PARSEC_DATA_COHERENCY_OWNED == gpu_copy->coherency_state &&
            NULL != original) {
            parsec_warning("GPU[%d:%s] still OWNS the master memory copy for data %d (%p) and it is discarding it!",
                           gpu_device->super.device_index, gpu_device->super.name, original->key, (void*)gpu_copy->device_private);
        }
        assert(0 != (gpu_copy->flags & PARSEC_DATA_FLAG_PARSEC_OWNED));

#if defined(PARSEC_GPU_ALLOC_PER_TILE)
        gpu_device->memory_free( gpu_device, gpu_copy->device_private );
#else

#if defined(PARSEC_PROF_TRACE)
        if((gpu_device->trackable_events & PARSEC_PROFILE_GPU_TRACK_MEM_USE) &&
           (gpu_device->exec_stream[0]->prof_event_track_enable ||
            gpu_device->exec_stream[1]->prof_event_track_enable)) {
            parsec_profiling_trace_flags(gpu_device->exec_stream[0]->profiling,
                                         parsec_gpu_free_memory_key, (int64_t)gpu_copy->device_private,
                                         gpu_device->super.device_index,
                                         NULL, PARSEC_PROFILING_EVENT_COUNTER);
            parsec_profiling_trace_flags(gpu_device->exec_stream[0]->profiling,
                                         parsec_gpu_use_memory_key_end,
                                         (uint64_t)gpu_copy->device_private,
                                         gpu_device->super.device_index, NULL, 0);
        }
#endif
        zone_free( gpu_device->memory, (void*)gpu_copy->device_private );
#endif
        gpu_copy->device_private = NULL;

      release_and_continue:
        /* At this point the data copies should have no attachment to a data_t. Thus,
         * before we get here (aka below parsec_fini), the destructor of the data
         * collection must have been called, releasing all the copies.
         */
        PARSEC_DATA_COPY_RELEASE(gpu_copy); assert(NULL == gpu_copy);
    }
}

/**
 * This function only flushes the data copies pending in LRU, and checks
 * (in debug mode) that the entire allocated memory is free to use.
 *
 * The copies go back to zone_malloc, so nothing may be using them. Anybody may
 * reach this through parsec_devices_release_memory(), which is why the device
 * is taken exclusively: a device that still has a manager is a device whose
 * copies are still in play, and then the memory is left alone.
 */
int
parsec_device_flush_lru( parsec_device_module_t *device )
{
    size_t in_use;
    parsec_device_gpu_module_t *gpu_device = (parsec_device_gpu_module_t*)device;

    if( !parsec_device_acquire_owner_token(gpu_device) ) {
        /* Acquiring reserved a work slot on the manager we found, and we have no
         * command to hand it. Give it back: a count that no task will ever
         * release keeps the manager, and everyone queuing behind it, spinning.
         */
        (void)parsec_atomic_fetch_sub_int32(&gpu_device->mutex, 1);
        parsec_warning("GPU[%d:%s] asked to release its memory while it is still being managed."
                       " The copies may be in use, so nothing is flushed.",
                       device->device_index, device->name);
        return PARSEC_ERR_DEVICE;
    }

    /* Free all memory on GPU */
    parsec_device_memory_release_list(gpu_device, &gpu_device->gpu_mem_lru);
    parsec_device_memory_release_list(gpu_device, &gpu_device->gpu_mem_owned_lru);
    parsec_device_free_workspace(gpu_device);
#if !defined(PARSEC_GPU_ALLOC_PER_TILE) && !defined(_NDEBUG)
    if( (in_use = zone_in_use(gpu_device->memory)) != 0 ) {
        parsec_warning("GPU[%d:%s] memory leak detected: %lu bytes still allocated on GPU",
                       device->device_index, device->name, in_use);
        zone_debug(gpu_device->memory, 0, parsec_gpu_output_stream, "flush_lru: ");
        assert(!in_use);
    }
#endif
    parsec_device_release_owner_token(gpu_device);
    return PARSEC_SUCCESS;
}

/* The prefetch requests still queued when the device is torn down: the ones
 * advised while the device had no manager and that no manager has taken since.
 * They hold a copy of their data, and are the only kind of task left.
 *
 * This is done device by device. A prefetch retains the copy of the device that
 * owns the data, which may not be the device it is queued on: if it is still
 * pending on one GPU when another GPU, owner of the copy, is finalized first,
 * that one reports the copy as still in use. Finalizing with advice still
 * pending on a device for data last written on another one is not handled.
 *
 * Anything else found in the queues is a bug: every other command is counted in
 * gpu_device->mutex, which keeps a manager until it has seen it. All of them are
 * reported before giving up, so that the report names every one, and they are
 * not released, as nobody knows what they hold.
 */
static void
parsec_device_gpu_drop_pending(parsec_device_gpu_module_t *gpu_device)
{
    parsec_gpu_task_t *gpu_task;
    int nb_unexpected = 0;

    /* No manager runs on a device that is finalized: nobody else touches the queues. */
    for( int from_heap = 0; from_heap < 2; from_heap++ ) {
        while( NULL != (gpu_task = from_heap ? (parsec_gpu_task_t *)parsec_heap_pop(&gpu_device->pending_heap)
                                             : (parsec_gpu_task_t *)parsec_lifo_pop(&gpu_device->pending)) ) {
            if( PARSEC_GPU_TASK_TYPE_PREFETCH == gpu_task->task_type ) {
                (void)parsec_device_release_resources_prefetch_task(gpu_device, &gpu_task);
                PARSEC_OBJ_RELEASE(gpu_task);
                continue;
            }
            nb_unexpected++;
            parsec_warning("GPU[%d:%s]: a command of type %d (%p, execution context %p) is still in the %s queue at finalization",
                           gpu_device->super.device_index, gpu_device->super.name,
                           (int)gpu_task->task_type, (void *)gpu_task, (void *)gpu_task->ec,
                           from_heap ? "pending heap" : "pending");
        }
    }
    assert( 0 == nb_unexpected );
    (void)nb_unexpected;
}

/**
 * This function release the GPU memory reserved for this device.
 *
 * One has to notice that all the data available on the GPU is stored in one of
 * the two used to keep track of the allocated data, either the gpu_mem_lru or
 * the gpu_mem_owner_lru. Thus, going over all the elements in these two lists
 * should be enough to enforce a clean release.
 */
int
parsec_device_memory_release( parsec_device_gpu_module_t* gpu_device )
{
    int rc;

    rc = gpu_device->set_device(gpu_device);
    if(PARSEC_SUCCESS != rc)
        return rc;

    /* Whatever advice is left in the queues holds copies of data: give them
     * back before the memory is released, whichever module tears the device
     * down. It has to be done before the copies are flushed, which cannot let
     * go of one that is still held, and it cannot wait for the check below: that
     * check is the flush itself. A device that is still managed is not touched,
     * its manager owns the queues, and the flush reports it. */
    if( 0 == gpu_device->mutex ) {
        parsec_device_gpu_drop_pending(gpu_device);
    }

    /* Nobody may be managing a device that is being torn down: the copies it
     * still holds are about to lose the memory they point at, and the manager
     * would go on using them. There is no recovering from that here, and the
     * caller is already committed to destroying the streams next.
     */
    if( PARSEC_SUCCESS != parsec_device_flush_lru(&gpu_device->super) ) {
        parsec_fatal("GPU[%d:%s]: device torn down while it is still being managed.",
                     gpu_device->super.device_index, gpu_device->super.name);
    }

    if( NULL != gpu_device->data_copy_freelist.lifo ) {
        /* All data copies allocated by the device must have been released by
         * now: they keep the free-list as their allocator, and releasing one
         * once it is gone would fail far from the actual mistake. */
        int32_t nb_in_use = parsec_obj_freelist_destruct(&gpu_device->data_copy_freelist);
        if( 0 != nb_in_use ) {
            parsec_fatal("GPU[%d:%s]: %d data copies allocated by the device are still in use",
                         gpu_device->super.device_index, gpu_device->super.name, nb_in_use);
        }
    }

#if !defined(PARSEC_GPU_ALLOC_PER_TILE)
    assert( NULL != gpu_device->memory );
    void* ptr = zone_malloc_fini(&gpu_device->memory);
    rc = gpu_device->memory_free(gpu_device, ptr);
    if(PARSEC_SUCCESS != rc) {
        parsec_warning("GPU[%d:%s]: Failed to free the GPU backend memory.",
                       gpu_device->super.device_index, gpu_device->super.name);
        return rc;
    }
#endif

    return PARSEC_SUCCESS;
}


/** Outcomes of examining a copy the eviction would like to take the memory of. */
#define PARSEC_GPU_COPY_KEEP        0  /**< it cannot be given up at all       */
#define PARSEC_GPU_COPY_RECOVERABLE 1  /**< the host mirror can bring it back  */
#define PARSEC_GPU_COPY_NEEDS_W2R   2  /**< this device holds the only value   */

/**
 * Can this accelerator copy be emptied, and what does that take?
 *
 * Taking the memory of a copy somebody still points at is only admissible when
 * the value it holds can be brought back afterwards. A shared copy whose host
 * mirror carries the same version can: the mirror stands in for it until a
 * later stage in refills it.
 *
 * A copy the device owns, or one that is shared but ahead of the mirror, holds
 * the only current value and cannot simply be dropped. It is not lost to us
 * though: written back, it hands the value and the version to the host and
 * becomes shared at that same version, which is exactly the state that makes it
 * recoverable. So we ask for a write-back rather than refusing, and the copy
 * comes back around as an ordinary candidate once the transfer has landed.
 *
 * In every case the mirror has to still own its memory, since a mirror created
 * for a stage out is released again once the value returns to the device,
 * leaving a copy that agrees on the version but has nothing behind it.
 */
static int parsec_gpu_copy_recoverability(parsec_data_copy_t *copy)
{
    parsec_data_copy_t *host_copy;

    if( NULL == copy->original ) { return PARSEC_GPU_COPY_KEEP; }

    /* A copy that holds no value costs nothing to empty, and there is no host
     * mirror to ask anything of. This is what a reservation that had to be
     * given up leaves behind, so refusing these would let a task that rolled
     * back keep the memory it never used. Whoever else points at one is either
     * going to fill it, and will find it emptied and ask for it again, or has
     * abandoned it. A transfer already on its way into the copy is the one
     * exception, the memory being its destination. The one holder that could
     * not ask again is the network, which reads the memory from its own thread;
     * it counts itself among the readers, which are consulted before this.
     */
    if( PARSEC_DATA_COHERENCY_INVALID == copy->coherency_state ) {
        if( PARSEC_DATA_STATUS_UNDER_TRANSFER == copy->data_transfer_status ) {
            return PARSEC_GPU_COPY_KEEP;
        }
        return PARSEC_GPU_COPY_RECOVERABLE;
    }

    host_copy = copy->original->device_copies[0];
    if( NULL == host_copy ) { return PARSEC_GPU_COPY_KEEP; }
    if( NULL == host_copy->device_private ) { return PARSEC_GPU_COPY_KEEP; }
    if( PARSEC_DATA_COHERENCY_INVALID == host_copy->coherency_state ) { return PARSEC_GPU_COPY_KEEP; }

    if( PARSEC_DATA_COHERENCY_OWNED == copy->coherency_state ) {
        return PARSEC_GPU_COPY_NEEDS_W2R;
    }
    if( PARSEC_DATA_COHERENCY_SHARED != copy->coherency_state ) { return PARSEC_GPU_COPY_KEEP; }
    /* Only a copy that is ahead of the host holds a value the host lacks. One
     * that is behind has been superseded by a write on the host: its value is
     * dead, and writing it back would put it over the newer one. */
    if( copy->version > host_copy->version ) {
        return PARSEC_GPU_COPY_NEEDS_W2R;
    }
    return PARSEC_GPU_COPY_RECOVERABLE;
}

static inline int
parsec_gpu_data_copy_release_reader(parsec_device_gpu_module_t *gpu_device,
                                    parsec_data_copy_t *copy,
                                    int make_available);

/**
 * @brief Count a task among the readers of the copy handed to one of its flows.
 *
 * A copy bound to a flow is reachable from its data like any other one, and
 * nothing else says that a task is about to use it: it can be evicted, or
 * released together with a data that looks unused, between the moment the
 * reservation picks it and the moment the transfer into it starts. The reader
 * closes that window. Taking it twice is a no-op, which is what a push retried
 * after a partial reservation needs.
 */
static inline void
parsec_device_flow_acquire_data_out(parsec_gpu_task_t *gpu_task, uint32_t flow_index)
{
    parsec_data_copy_t *copy = gpu_task->ec->data[flow_index].data_out;

    if( (NULL == copy) || (0 != (gpu_task->data_out_readers & (1U << flow_index))) )
        return;
    gpu_task->data_out_readers |= (1U << flow_index);
    (void)parsec_atomic_fetch_inc_int32(&copy->readers);
}

/**
 * @brief Give back the reader the reservation took for that flow.
 *
 * @return the number of readers left on the copy, or -1 if this task was not
 *         holding one for that flow.
 */
static inline int
parsec_device_flow_release_data_out(parsec_device_gpu_module_t *gpu_device,
                                    parsec_gpu_task_t *gpu_task, uint32_t flow_index,
                                    int make_available)
{
    parsec_data_copy_t *copy = gpu_task->ec->data[flow_index].data_out;

    if( 0 == (gpu_task->data_out_readers & (1U << flow_index)) )
        return -1;
    gpu_task->data_out_readers &= ~(1U << flow_index);
    return parsec_gpu_data_copy_release_reader(gpu_device, copy, make_available);
}

#if !defined(PARSEC_GPU_ALLOC_PER_TILE)
/**
 * Does @p gpu_copy belong to one of the data @p gpu_task is about to use?
 */
static inline int
parsec_device_copy_used_by_task( const parsec_gpu_data_copy_t *gpu_copy,
                                 const parsec_gpu_task_t *gpu_task )
{
    const parsec_task_t *this_task = gpu_task->ec;

    for( uint32_t flow_index = 0; flow_index < gpu_task->nb_flows; flow_index++ ) {
        const parsec_data_copy_t *data_in = this_task->data[flow_index].data_in;
        if( NULL == data_in ) continue;
        if( (data_in == gpu_copy) || ((NULL != gpu_copy->original) && (data_in->original == gpu_copy->original)) )
            return 1;
    }
    return 0;
}

/**
 * Try to evict one entry from the clean LRU (gpu_mem_lru): detach it from its data
 * and give its memory back to the zone allocator. This is what the reservation does
 * when it runs out of memory, restricted to the copies that cost nothing to lose: it
 * never takes the memory of a copy somebody still points at, or one that is being
 * filled, and it never leaves a placeholder behind. What it frees is therefore
 * never needed back later, other than as an ordinary miss.
 *
 * Only the manager of the device may call it, as it works on the lists of the device.
 *
 * @param[in]  gpu_device       the GPU device whose clean LRU is targeted
 * @param[in]  gpu_task         the task the memory is being reserved for: the copies
 *                              of its input data are not candidates
 * @param[in,out] cycling_sentinel  cycle-detector: the caller initializes it to NULL;
 *               it is set to the first entry that could not be evicted. Meeting that
 *               entry again means we have looked at the whole LRU without finding a
 *               copy that can be evicted.
 *
 * @return 1 if a zone block was freed, 0 if the LRU is empty or we went around it.
 */
static int
parsec_device_try_evict_lru_one( parsec_device_gpu_module_t  *gpu_device,
                                 const parsec_gpu_task_t     *gpu_task,
                                 parsec_gpu_data_copy_t     **cycling_sentinel )
{
    parsec_gpu_data_copy_t *lru_gpu_elem;
    parsec_data_t *oldmaster;

  retry:
    lru_gpu_elem = (parsec_gpu_data_copy_t*)parsec_list_nolock_pop_front(&gpu_device->gpu_mem_lru);
    if( NULL == lru_gpu_elem )
        return 0;
    PARSEC_LIST_ITEM_SINGLETON(lru_gpu_elem);

    if( *cycling_sentinel == lru_gpu_elem ) {
        parsec_list_nolock_push_front(&gpu_device->gpu_mem_lru, (parsec_list_item_t*)lru_gpu_elem);
        return 0;
    }

    /* Somebody reads it: it is not tracked by the LRU until the last reader is done
     * with it, and gets filed again then. Somebody else who has claimed it (see below)
     * is not a reader, and does not file it again: it stays where it is. */
    if( lru_gpu_elem->readers > 0 )
        goto retry;

    /* Make the copy ours before looking at what it belongs to. Whoever releases a
     * self-contained data claims every copy of it this way before detaching them
     * and letting the data go, and a copy we have claimed is one nobody can detach:
     * what it points at stays put for as long as we hold it. Another accelerator
     * that uses it as the source of a d2d transfer marks it by atomically
     * increasing the readers too, so the claim also keeps us from altering the copy
     * while it does. */
    if( !parsec_atomic_cas_int32(&lru_gpu_elem->readers, 0, -PARSEC_DEVICE_DATA_COPY_ATOMIC_SENTINEL) )
        goto push_back_and_retry;

    /* Somebody outside this device points at the copy: it has to survive, and this
     * eviction never leaves a placeholder behind, so it stays. If this device holds the
     * only current value of the data, though, the copy does not belong to the clean list:
     * it goes where the write-back finds it, as the reservation does, and comes back
     * here shared once the value has reached the host. The memory may also be the
     * destination of a transfer, or the copy one of the inputs of the task we are
     * reserving for. Whatever the reason, keep it, and remember where we started. */
    int keep = (lru_gpu_elem->super.super.obj_reference_count > 1);
    if( keep && (PARSEC_GPU_COPY_NEEDS_W2R == parsec_gpu_copy_recoverability(lru_gpu_elem)) ) {
        (void)parsec_atomic_fetch_add_int32(&lru_gpu_elem->readers, PARSEC_DEVICE_DATA_COPY_ATOMIC_SENTINEL);
        parsec_list_nolock_push_back(&gpu_device->gpu_mem_owned_lru, &lru_gpu_elem->super);
        goto retry;
    }
    if( keep ||
        (PARSEC_DATA_STATUS_UNDER_TRANSFER == lru_gpu_elem->data_transfer_status) ||
        parsec_device_copy_used_by_task(lru_gpu_elem, gpu_task) ) {
        (void)parsec_atomic_fetch_add_int32(&lru_gpu_elem->readers, PARSEC_DEVICE_DATA_COPY_ATOMIC_SENTINEL);
      push_back_and_retry:
        parsec_list_nolock_push_back(&gpu_device->gpu_mem_lru, &lru_gpu_elem->super);
        if( NULL == *cycling_sentinel ) *cycling_sentinel = lru_gpu_elem;
        goto retry;
    }

    oldmaster = lru_gpu_elem->original;
    if( NULL != oldmaster ) {
        if( !parsec_atomic_trylock(&oldmaster->lock) ) {
            (void)parsec_atomic_fetch_add_int32(&lru_gpu_elem->readers, PARSEC_DEVICE_DATA_COPY_ATOMIC_SENTINEL);
            goto push_back_and_retry;
        }
        /* The references were counted before the data was locked, and a successor
         * inserted late (DTD) takes one under that lock: look again, now that
         * nobody can. */
        if( lru_gpu_elem->super.super.obj_reference_count > 1 ) {
            parsec_atomic_unlock(&oldmaster->lock);
            (void)parsec_atomic_fetch_add_int32(&lru_gpu_elem->readers, PARSEC_DEVICE_DATA_COPY_ATOMIC_SENTINEL);
            goto push_back_and_retry;
        }
        /* The detach gives up the reference the copy holds on the data, and the data waits
         * for its lock before it goes (see parsec_data_destruct), which we hold. The copy
         * may be the last reference by then even if it was not when we looked: somebody
         * else lets go of theirs without taking that lock. So do not look: keep the data
         * alive past the detach, let go of the lock, and only then give up our reference. */
        int release_protected_cpu_mirror = parsec_gpu_has_protected_cpu_mirror(oldmaster);
        PARSEC_OBJ_RETAIN(oldmaster);
        parsec_data_copy_detach(oldmaster, lru_gpu_elem, gpu_device->super.device_index);
        parsec_atomic_wmb();
        parsec_atomic_unlock(&oldmaster->lock);
        PARSEC_OBJ_RELEASE(oldmaster);
        if( release_protected_cpu_mirror )
            parsec_data_release_self_contained_data(oldmaster);
    }

#if defined(PARSEC_PROF_TRACE)
    if( (gpu_device->trackable_events & PARSEC_PROFILE_GPU_TRACK_MEM_USE) &&
        (gpu_device->exec_stream[0]->prof_event_track_enable ||
         gpu_device->exec_stream[1]->prof_event_track_enable) ) {
        parsec_profiling_trace_flags(gpu_device->exec_stream[0]->profiling,
                                     parsec_gpu_free_memory_key,
                                     (int64_t)lru_gpu_elem->device_private,
                                     gpu_device->super.device_index,
                                     NULL, PARSEC_PROFILING_EVENT_COUNTER);
        parsec_profiling_trace_flags(gpu_device->exec_stream[0]->profiling,
                                     parsec_gpu_use_memory_key_end,
                                     (uint64_t)lru_gpu_elem->device_private,
                                     gpu_device->super.device_index, NULL, 0);
    }
#endif
    PARSEC_DEBUG_VERBOSE(20, parsec_gpu_output_stream,
                         "GPU[%d:%s]: Proactively release GPU copy %p (device_ptr %p) [ref_count %d: must be 1], attached to %p",
                         gpu_device->super.device_index, gpu_device->super.name,
                         lru_gpu_elem, lru_gpu_elem->device_private,
                         lru_gpu_elem->super.super.obj_reference_count, oldmaster);
    assert( 0 != (lru_gpu_elem->flags & PARSEC_DATA_FLAG_PARSEC_OWNED) );
    zone_free(gpu_device->memory, (void*)lru_gpu_elem->device_private);
    lru_gpu_elem->device_private = NULL;
    gpu_device->super.nb_proactive_evictions++;  /* not in nb_evictions: nobody was waiting for this memory */
    PARSEC_DATA_COPY_RELEASE(lru_gpu_elem);
    assert( NULL == lru_gpu_elem );
    return 1;
}
#endif  /* !defined(PARSEC_GPU_ALLOC_PER_TILE) */

/**
 * Tier-1 of the proactive eviction: free clean LRU entries while the zone is used
 * above gpu_device->mem_evict_threshold percent of its capacity, so that the tasks
 * that follow find room without searching for it. The threshold starts at
 * parsec_gpu_mem_evict_upper (default 95%) and is lowered in 5-point steps (floor:
 * parsec_gpu_mem_evict_lower, default 80%) whenever tasks went without memory and
 * dirty data had to be written back (see the scheduler).
 *
 * What a sweep finds depends on nothing but the state of the copies, which only
 * changes along with data_avail_epoch. A sweep that comes up empty is remembered
 * with the epoch it was done at, and the following ones are skipped until the epoch
 * moves. All the evictions of one call are announced to the starved tasks with a
 * single bump of the epoch, instead of one per copy.
 *
 * Only the manager of the device may call it.
 *
 * @return the number of copies evicted
 */
static int
parsec_device_evict_above_threshold( parsec_device_gpu_module_t *gpu_device,
                                     const parsec_gpu_task_t *gpu_task )
{
    const size_t total_capacity = (size_t)gpu_device->mem_nb_blocks * gpu_device->mem_block_size;
    parsec_gpu_data_copy_t *cycling = NULL;
    int nb_evicted = 0, nothing_left = 0;

    if( !PARSEC_GPU_MEM_EVICT_ENABLED() ||
        (gpu_device->mem_evict_barren_epoch == gpu_device->data_avail_epoch) )
        return 0;

    while( zone_in_use(gpu_device->memory) * 100 > (size_t)gpu_device->mem_evict_threshold * total_capacity ) {
        if( !parsec_device_try_evict_lru_one(gpu_device, gpu_task, &cycling) ) {
            nothing_left = 1;
            break;
        }
        nb_evicted++;
    }
    if( nb_evicted > 0 )
        gpu_device->data_avail_epoch++;  /* what was freed is there to be taken by the starved tasks */
    if( nothing_left )  /* after the bump above, which the sweep itself caused */
        gpu_device->mem_evict_barren_epoch = gpu_device->data_avail_epoch;
    return nb_evicted;
}

/**
 * Try to find memory space to move all data on the GPU. We attach a device_elem to
 * a memory_elem as soon as a device_elem is available. If we fail to find enough
 * available elements, we push all the elements handled during this allocation
 * back into the pool of available device_elem, to be picked up by another call
 * (this call will remove them from the current task).
 * Returns:
 *   PARSEC_HOOK_RETURN_DONE:  All gpu_mem/mem_elem have been initialized
 *   PARSEC_HOOK_RETURN_NEXT:  The task needs to rescheduled
 */
static inline int
parsec_device_data_reserve_space( parsec_device_gpu_module_t* gpu_device,
                                  parsec_gpu_task_t *gpu_task )
{
    parsec_task_t *this_task = gpu_task->ec;
    parsec_gpu_data_copy_t* temp_loc[MAX_PARAM_COUNT] = { NULL }, *gpu_elem, *lru_gpu_elem;
    parsec_data_t* master, *oldmaster;
    const parsec_flow_t *flow;
    int data_avail_epoch = 0, copy_readers_update = 0;
    /* Reclaiming the memory of a copy somebody else still points at costs a
     * transfer later, when that holder needs the value back. So we only start
     * doing it once a full sweep of the LRU has shown there is no copy left
     * that this device owns outright. Per-tile mode never gets there: it hands
     * a copy its memory for as long as the copy exists, so emptying one means
     * giving the copy up, which is precisely what a holder forbids.
     */
#if defined(PARSEC_GPU_ALLOC_PER_TILE)
    int allow_placeholders = -1;  /* never */
#else
    int allow_placeholders = 0;   /* not before a first sweep comes up empty */
#endif
    int keep_as_placeholder = 0;
    /* Set while the flow under consideration is giving memory back to a copy this
     * device had emptied. Such a copy is already attached to its data and is owned
     * by it, so this pass must neither attach it again nor release it.
     */
    int refilling_placeholder = 0;
    /* A writable flow may already have the right GPU copy selected while that
     * copy is still being filled by the input stream. In that case all data
     * dependencies are located, but the task must not execute until stream
     * ordering makes the transfer complete. Track this separately from memory
     * allocation failures so we can preserve existing bindings and only undo
     * temporary reservations made during this reserve_space() pass.
     */
    int pending_write_transfer = 0;
    parsec_gpu_data_copy_t *gpu_mem_lru_cycling = NULL;
    uint32_t i, j;

#if defined(PARSEC_DEBUG_NOISIER)
    char task_name[MAX_TASK_STRLEN];
    parsec_task_snprintf(task_name, MAX_TASK_STRLEN, this_task);
#endif  /* defined(PARSEC_DEBUG_NOISIER) */

    (void)copy_readers_update; // potentially unused

#if !defined(PARSEC_GPU_ALLOC_PER_TILE)
    parsec_device_evict_above_threshold(gpu_device, gpu_task);
#endif  /* !defined(PARSEC_GPU_ALLOC_PER_TILE) */

    /**
     * Parse all the input and output flows of data and ensure all have
     * corresponding data on the GPU available.
     */
    for (i = 0; i < gpu_task->nb_flows /* not this_task->task_class->nb_flows */; i++) {
        flow = gpu_task->flow_info[i].flow;
        assert( flow && (flow->flow_index == i) );

        /* Skip CTL flows only */
        if(PARSEC_FLOW_ACCESS_NONE == (PARSEC_FLOW_ACCESS_MASK & flow->flow_flags)) {
            gpu_task->flow_info[i].flow_span = 0;  /* assume there is nothing to transfer to the GPU */
            continue;
        }

        PARSEC_DEBUG_VERBOSE(20, parsec_gpu_output_stream,
                             "GPU[%d:%s]:%s: Investigating flow %s:%d",
                             gpu_device->super.device_index, gpu_device->super.name, task_name, flow->name, i);
        temp_loc[i] = NULL;
        refilling_placeholder = 0;
        if (this_task->data[i].data_in == NULL)
            continue;
        /* if the input data is already on this device there is nothing else to do,
         * unless this device has reclaimed its memory since. Such a copy is not a
         * usable input, but it is not a lost one either: it stays attached to its
         * data and it is invalid, so giving it memory again below is enough for
         * the stage in to refill it from the host mirror.
         */
        if( (gpu_device->super.device_index == this_task->data[i].data_in->device_index) &&
            !parsec_data_copy_is_placeholder(this_task->data[i].data_in) ) {
            parsec_data_copy_t *input_copy = this_task->data[i].data_in;
            PARSEC_DEBUG_VERBOSE(20, parsec_gpu_output_stream,
                                 "GPU[%d:%s]:%s: Flow %s:%i was already on the device %p%s",
                                 gpu_device->super.device_index, gpu_device->super.name, task_name,
                                 flow->name, i, input_copy,
                                 input_copy->data_transfer_status == PARSEC_DATA_STATUS_UNDER_TRANSFER ? " [in transfer]" : "");
            this_task->data[i].data_out = input_copy;
            parsec_device_flow_acquire_data_out(gpu_task, i);
            if( (PARSEC_DATA_STATUS_UNDER_TRANSFER == input_copy->data_transfer_status) &&
                (0 != (PARSEC_FLOW_ACCESS_WRITE & flow->flow_flags)) ) {
                /* The selected input/output copy is already the device-local
                 * one. Keep it attached to the task, but postpone execution
                 * until the input stream records completion and the next
                 * reserve attempt can transfer write ownership safely.
                 */
                pending_write_transfer = 1;
                PARSEC_DEBUG_VERBOSE(20, parsec_gpu_output_stream,
                                     "GPU[%d:%s]:%s:\tLocal write flow under transfer for copy %p; deferring task readiness",
                                     gpu_device->super.device_index, gpu_device->super.name, task_name,
                                     input_copy);
            }
            continue;
        }
        master   = this_task->data[i].data_in->original;
        parsec_atomic_lock(&master->lock);
        gpu_elem = PARSEC_DATA_GET_COPY(master, gpu_device->super.device_index);
        this_task->data[i].data_out = gpu_elem;
        parsec_device_flow_acquire_data_out(gpu_task, i);

#if !defined(PARSEC_GPU_ALLOC_PER_TILE)
        if( (NULL != gpu_elem) && parsec_data_copy_is_placeholder(gpu_elem) ) {
            /* This device emptied its copy of that data to make room for another
             * one. Give it memory back and let the stage in refill it: it is
             * already attached and already invalid, so memory is all it misses.
             * It keeps the version it was holding, which is what lets the stage
             * in recognise the host mirror as a source for it.
             */
            PARSEC_DEBUG_VERBOSE(10, parsec_gpu_output_stream,
                                 "GPU[%d:%s]:%s: Flow %s:%i refills the placeholder %p of data %p",
                                 gpu_device->super.device_index, gpu_device->super.name, task_name,
                                 flow->name, i, gpu_elem, master);
            refilling_placeholder = 1;
            goto malloc_data;
        }
#endif  /* !defined(PARSEC_GPU_ALLOC_PER_TILE) */

        /* There is already a copy on the device */
        if( NULL != gpu_elem ) {
            PARSEC_DEBUG_VERBOSE(20, parsec_gpu_output_stream,
                                 "GPU[%d:%s]:%s: Flow %s:%i has a copy on the device %p%s",
                                 gpu_device->super.device_index, gpu_device->super.name, task_name,
                                 flow->name, i, gpu_elem,
                                 gpu_elem->data_transfer_status == PARSEC_DATA_STATUS_UNDER_TRANSFER ? " [in transfer]" : "");
            if ( gpu_elem->data_transfer_status == PARSEC_DATA_STATUS_UNDER_TRANSFER ) {
                /* The data is under transfer, which is fine for RO data: the
                 * stage-in path reports the already-queued transfer as work so
                 * the input stream event is still recorded. For WRITE flows,
                 * the copy already satisfies the placement requirement but
                 * cannot be written yet. Keep data_out set to the selected GPU
                 * copy and retry later instead of forgetting the binding; the
                 * completion callback bumps data_avail_epoch so the task will
                 * re-enter reserve_space() after the stream-ordered transfer
                 * is visible.
                 */
                if (0 != (PARSEC_FLOW_ACCESS_WRITE & flow->flow_flags)) {
                    pending_write_transfer = 1;
                    PARSEC_DEBUG_VERBOSE(20, parsec_gpu_output_stream,
                                         "GPU[%d:%s]:%s:\tWrite flow under transfer for copy %p; deferring task readiness",
                                         gpu_device->super.device_index, gpu_device->super.name, task_name,
                                         gpu_elem);
                }

            }
            parsec_atomic_unlock(&master->lock);
            continue;
        }

#if !defined(PARSEC_GPU_ALLOC_PER_TILE)
        gpu_elem = PARSEC_OBJ_NEW(parsec_data_copy_t, &gpu_device->data_copy_freelist.super);
        PARSEC_DEBUG_VERBOSE(20, parsec_gpu_output_stream,
                             "GPU[%d:%s]:%s: Allocate GPU copy %p sz %zu [ref_count %d] for data %p",
                             gpu_device->super.device_index, gpu_device->super.name, task_name,
                             gpu_elem, gpu_task->flow_info[i].flow_span, gpu_elem->super.super.obj_reference_count, master);
        gpu_elem->flags = PARSEC_DATA_FLAG_PARSEC_OWNED | PARSEC_DATA_FLAG_PARSEC_MANAGED;
    malloc_data:
        copy_readers_update = 0;
        assert(0 != (gpu_elem->flags & PARSEC_DATA_FLAG_PARSEC_OWNED) );
        gpu_elem->device_private = zone_malloc(gpu_device->memory, gpu_task->flow_info[i].flow_span);
        gpu_elem->arena_chunk = (parsec_arena_chunk_t *)gpu_device->memory;
        if( NULL == gpu_elem->device_private ) {
#endif

        find_another_data:
            temp_loc[i] = NULL;
            /* Look for a data_copy to free */
            lru_gpu_elem = (parsec_gpu_data_copy_t*)parsec_list_nolock_pop_front(&gpu_device->gpu_mem_lru);
            if( NULL == lru_gpu_elem ) {
                /* We can't find enough room on the GPU. Insert the tiles in the beginning of
                 * the LRU (in order to be reused asap) and return with error.
                 */
            release_temp_and_return:
#if defined(PARSEC_DEBUG_NOISIER)
                PARSEC_DEBUG_VERBOSE(2, parsec_gpu_output_stream,
                                     "GPU[%d:%s]:%s:\tRequest space on GPU failed for flow %s index %d/%d for task %s",
                                     gpu_device->super.device_index, gpu_device->super.name, task_name,
                                     flow->name, i, gpu_task->nb_flows, task_name );
#endif  /* defined(PARSEC_DEBUG_NOISIER) */
                /* Everything this pass reserved goes back, so the task stops
                 * being a user of all of it. It counts itself in again when it
                 * gets another chance to reserve.
                 *
                 * A copy this pass took out of a list is filed again by hand
                 * just below, and must not be filed twice. One that was already
                 * attached when the pass found it is the opposite case: the
                 * search may have pulled it off the LRU and dropped it for
                 * carrying a reader, and that reader was ours, so unless this
                 * release files it nothing will, and it sits on no list with
                 * nobody reading it while other tasks starve for its memory.
                 */
                for( j = 0; j < gpu_task->nb_flows; j++ ) {
                    (void)parsec_device_flow_release_data_out(gpu_device, gpu_task, j,
                                                              NULL == temp_loc[j]);
                }
                for( j = 0; j <= i; j++ ) {
                    /* This flow could be a control flow */
                    if( NULL == temp_loc[j] ) continue;
                    this_task->data[j].data_out = NULL;  /* reset the data out */
                    /* This flow could be non-parsec-owned, in which case we can't reclaim it */
                    if( 0 == (temp_loc[j]->flags & PARSEC_DATA_FLAG_PARSEC_OWNED) ) continue;
                    PARSEC_DEBUG_VERBOSE(20, parsec_gpu_output_stream,
                                         "GPU[%d:%s]:%s:\tAdd copy %p [ref_count %d] back to the LRU list",
                                         gpu_device->super.device_index, gpu_device->super.name, task_name,
                                         temp_loc[j], temp_loc[j]->super.super.obj_reference_count);
                    /* push them at the head to reach them again at the next iteration */
                    parsec_list_nolock_push_front(&gpu_device->gpu_mem_lru, (parsec_list_item_t*)temp_loc[j]);
                }
#if !defined(PARSEC_GPU_ALLOC_PER_TILE)
                /* A placeholder we failed to refill belongs to its data, not to
                 * this pass, so it stays exactly as we found it. */
                if( !refilling_placeholder ) {
                    PARSEC_DATA_COPY_RELEASE(gpu_elem);
                }
#endif
                parsec_atomic_unlock(&master->lock);
                if( data_avail_epoch ) {  /* update the memory epoch */
                    gpu_device->data_avail_epoch++;
                }
                return PARSEC_DEVICE_TASK_STARVED;
            }

            PARSEC_LIST_ITEM_SINGLETON(lru_gpu_elem);
            PARSEC_DEBUG_VERBOSE(20, parsec_gpu_output_stream,
                                 "GPU[%d:%s]:%s: Evaluate LRU-retrieved GPU copy %p [ref_count %d] original %p",
                                 gpu_device->super.device_index, gpu_device->super.name, task_name,
                                 lru_gpu_elem, lru_gpu_elem->super.super.obj_reference_count,
                                 lru_gpu_elem->original);

            if( gpu_mem_lru_cycling == lru_gpu_elem ) {
                if( 0 == allow_placeholders ) {
                    /* We have seen the whole list, and every copy in it is still
                     * pointed at from outside this device. Go around once more,
                     * this time taking their memory and leaving placeholders
                     * behind, so that the holders can recover the value later
                     * from the host mirror.
                     */
                    PARSEC_DEBUG_VERBOSE(2, parsec_gpu_output_stream,
                                         "GPU[%d:%s]: No unreferenced copy left for %s, reclaiming referenced ones",
                                         gpu_device->super.device_index, gpu_device->super.name, task_name);
                    allow_placeholders = 1;
                    gpu_mem_lru_cycling = NULL;  /* re-arm for the second sweep */
                } else {
                    PARSEC_DEBUG_VERBOSE(2, parsec_gpu_output_stream,
                                         "GPU[%d:%s]: Cycle detected on allocating memory for %s",
                                         gpu_device->super.device_index, gpu_device->super.name, task_name);
                    if( lru_gpu_elem->readers > 0 ) {
                        /* A task is using this copy, possibly the one we are
                         * reserving for, which gave it a reader when it found the
                         * copy already on the device. Giving the reader back files
                         * the copy again once it is the last: it is not ours to
                         * push back as well, or it would be on the list twice. */
                        goto find_another_data;
                    }
                    temp_loc[i] = lru_gpu_elem;  /* save it such that it gets pushed back into the LRU */
                    goto release_temp_and_return;
                }
            }

            /* If there are pending readers, let the gpu_elem loose. This is a weak coordination
             * protocol between here and the parsec_device_data_stage_in, where the readers don't necessarily
             * always remove the data from the LRU.
             */
            if( lru_gpu_elem->readers < 0 ) {
                /* Somebody who is not a reader has claimed the copy, as the one that
                 * destroys the data it belongs to does for the time it takes to detach it.
                 * Nobody files it again afterwards, so it stays where it is, and we will
                 * find it detached next time around. */
                parsec_list_nolock_push_back(&gpu_device->gpu_mem_lru, &lru_gpu_elem->super);
                gpu_mem_lru_cycling = (NULL == gpu_mem_lru_cycling) ? lru_gpu_elem : gpu_mem_lru_cycling;  /* update the cycle detector */
                goto find_another_data;
            }
            if( 0 != lru_gpu_elem->readers ) {
                PARSEC_DEBUG_VERBOSE(20, parsec_gpu_output_stream,
                                     "GPU[%d:%s]:%s: Drop LRU-retrieved GPU copy %p [readers %d, ref_count %d] original %p",
                                     gpu_device->super.device_index, gpu_device->super.name, task_name,
                                     lru_gpu_elem, lru_gpu_elem->readers, lru_gpu_elem->super.super.obj_reference_count, lru_gpu_elem->original);
                /* We do not add the copy back into the LRU. This means that for now this copy is not
                 * tracked via the LRU (despite being only used in read mode) and instead is dangling
                 * on other tasks. Thus, it will eventually need to be added back into the LRU when
                 * current task using it completes.
                 */
                goto find_another_data;
            }
            /* A copy being filled counts as used, whatever its readers and its
             * references say: the transfer lands in that memory, and only the
             * task that started it may say when it is done. Keep it listed, as
             * nobody else would file it once the transfer completes.
             */
            if( PARSEC_DATA_STATUS_UNDER_TRANSFER == lru_gpu_elem->data_transfer_status ) {
                PARSEC_DEBUG_VERBOSE(20, parsec_gpu_output_stream,
                                     "GPU[%d:%s]:%s: Push back LRU-retrieved GPU copy %p [ref_count %d] original %p : Under transfer",
                                     gpu_device->super.device_index, gpu_device->super.name, task_name,
                                     lru_gpu_elem, lru_gpu_elem->super.super.obj_reference_count,
                                     lru_gpu_elem->original);
                parsec_list_nolock_push_back(&gpu_device->gpu_mem_lru, &lru_gpu_elem->super);
                gpu_mem_lru_cycling = (NULL == gpu_mem_lru_cycling) ? lru_gpu_elem : gpu_mem_lru_cycling;
                goto find_another_data;
            }
            /* A reference count above one means somebody outside this device still
             * points at the copy: a task whose completion did not execute yet, a
             * reshape promise parked in a data repository, or an outbound message.
             * None of them is reading the memory right now, which is what readers
             * tracks, but all of them need the copy object to survive. Prefer a
             * copy nobody else claims, and only reclaim these once there is none.
             */
            keep_as_placeholder = 0;
            if( lru_gpu_elem->super.super.obj_reference_count > 1 ) {
                int recoverability = (allow_placeholders > 0)
                                   ? parsec_gpu_copy_recoverability(lru_gpu_elem)
                                   : PARSEC_GPU_COPY_KEEP;

                if( PARSEC_GPU_COPY_RECOVERABLE == recoverability ) {
                    keep_as_placeholder = 1;
                } else {
                    PARSEC_DEBUG_VERBOSE(20, parsec_gpu_output_stream,
                                         "GPU[%d:%s]:%s: Push back LRU-retrieved GPU copy %p [readers %d, ref_count %d] original %p",
                                         gpu_device->super.device_index, gpu_device->super.name, task_name,
                                         lru_gpu_elem, lru_gpu_elem->readers, lru_gpu_elem->super.super.obj_reference_count, lru_gpu_elem->original);
                    assert(0 != (lru_gpu_elem->flags & PARSEC_DATA_FLAG_PARSEC_OWNED) );
                    if( PARSEC_GPU_COPY_NEEDS_W2R == recoverability ) {
                        /* This copy is the only place its value lives, so it is
                         * of no use to the clean list it was sitting in. Move it
                         * to the owned one, where the write-back picks it up and
                         * gives the value and the version to the host; it comes
                         * back here shared and reclaimable.
                         */
                        parsec_list_nolock_push_back(&gpu_device->gpu_mem_owned_lru, &lru_gpu_elem->super);
                    } else {
                        parsec_list_nolock_push_back(&gpu_device->gpu_mem_lru, &lru_gpu_elem->super);
                        gpu_mem_lru_cycling = (NULL == gpu_mem_lru_cycling) ? lru_gpu_elem : gpu_mem_lru_cycling;  /* update the cycle detector */
                    }
                    goto find_another_data;
                }
            }

            /* Make sure the new GPU element is clean and ready to be used */
            assert( master != lru_gpu_elem->original );
            if ( NULL != lru_gpu_elem->original ) {
                /* Let's check we're not trying to steal one of our own data */
                oldmaster = lru_gpu_elem->original;
                if( !parsec_atomic_trylock( &oldmaster->lock ) ) {
                    /* Somebody is holding the data this copy belongs to, and we
                     * are not going to wait for it. Give the copy back and look
                     * for another one. */
                    assert(0 != (lru_gpu_elem->flags & PARSEC_DATA_FLAG_PARSEC_OWNED) );
                    parsec_list_nolock_push_back(&gpu_device->gpu_mem_lru, &lru_gpu_elem->super);
                    gpu_mem_lru_cycling = (NULL == gpu_mem_lru_cycling) ? lru_gpu_elem : gpu_mem_lru_cycling;  /* update the cycle detector */
                    goto find_another_data;
                }
                /* The references were counted before the data was locked, and a
                 * successor inserted late (DTD) takes one under that lock: look
                 * again, now that nobody can. Freeing a copy just handed over
                 * would leave it without memory or data. A placeholder is meant
                 * to be referenced, and is left alone. */
                if( !keep_as_placeholder && (lru_gpu_elem->super.super.obj_reference_count > 1) ) {
                    assert(0 != (lru_gpu_elem->flags & PARSEC_DATA_FLAG_PARSEC_OWNED) );
                    parsec_list_nolock_push_back(&gpu_device->gpu_mem_lru, &lru_gpu_elem->super);
                    gpu_mem_lru_cycling = (NULL == gpu_mem_lru_cycling) ? lru_gpu_elem : gpu_mem_lru_cycling;  /* update the cycle detector */
                    parsec_atomic_unlock( &oldmaster->lock );
                    goto find_another_data;
                }
                for( j = 0; j < i; j++ ) {
                    if( NULL == this_task->data[j].data_in ) continue;
                    if( this_task->data[j].data_in->original == oldmaster ) {
                        PARSEC_DEBUG_VERBOSE(20, parsec_gpu_output_stream,
                                             "GPU[%d:%s]:%s: Drop LRU-retrieved GPU copy %p [ref_count %d] already in use by same task %d:%d original %p",
                                             gpu_device->super.device_index, gpu_device->super.name, task_name,
                                             lru_gpu_elem, lru_gpu_elem->super.super.obj_reference_count, i, j, lru_gpu_elem->original);
                        /* If we are the owner of this tile we need to make sure it remains available for
                         * other tasks or we run in deadlock situations.
                         */
                        parsec_atomic_unlock( &oldmaster->lock );
                        goto find_another_data;
                    }
                }
                /* There is still one last thing to ensure: if another accelerator uses this copy as a source
                 * for a d2d transfer it will mark it by atomically increasing the readers. So, we need to
                 * avoid altering the copy while they are using it, by protecting the access to the readers
                 * with a cas.
                 */
                if( !parsec_atomic_cas_int32(&lru_gpu_elem->readers, 0, -PARSEC_DEVICE_DATA_COPY_ATOMIC_SENTINEL) ) {
                    assert(lru_gpu_elem->readers > 0);
                    /* we can't use this copy, push it back */
                    parsec_list_nolock_push_back(&gpu_device->gpu_mem_lru, &lru_gpu_elem->super);
                    gpu_mem_lru_cycling = (NULL == gpu_mem_lru_cycling) ? lru_gpu_elem : gpu_mem_lru_cycling;  /* update the cycle detector */
                    PARSEC_DEBUG_VERBOSE(20, parsec_gpu_output_stream,
                                         "GPU[%d:%s]:%s: Push back LRU-retrieved GPU copy %p [readers %d, ref_count %d] original %p : Concurrent accesses",
                                         gpu_device->super.device_index, gpu_device->super.name, task_name,
                                         lru_gpu_elem, lru_gpu_elem->readers, lru_gpu_elem->super.super.obj_reference_count,
                                         lru_gpu_elem->original);
                    parsec_atomic_unlock( &oldmaster->lock );
                    goto find_another_data;
                }
                copy_readers_update = PARSEC_DEVICE_DATA_COPY_ATOMIC_SENTINEL;
                if( keep_as_placeholder ) {
                    /* The copy object has to outlive its memory, so it stays
                     * attached to its data. Mark it INVALID, which is what tells
                     * every consumer not to read it, and keep the version it was
                     * holding, so that whoever refills it can check that the host
                     * mirror still agrees.
                     */
                    assert(PARSEC_DATA_COHERENCY_OWNED != lru_gpu_elem->coherency_state);
                    lru_gpu_elem->coherency_state = PARSEC_DATA_COHERENCY_INVALID;
                    /* Invalid and with nothing in flight is what tells a later
                     * stage in that this copy holds no value and has to be
                     * filled before it can be read, even though it sits on the
                     * device the task is running on.
                     */
                    lru_gpu_elem->data_transfer_status = PARSEC_DATA_STATUS_NOT_TRANSFER;
                    /* Hand the ownership of the value to the host, which is the
                     * only place it lives from now on. Leaving the data naming
                     * this device as the owner would make the next transfer into
                     * this copy look unnecessary, and the copy would be handed to
                     * a task with nothing in it.
                     */
                    if( gpu_device->super.device_index == oldmaster->owner_device ) {
                        oldmaster->owner_device = 0;
                    }
                    parsec_atomic_wmb();
                    parsec_atomic_unlock( &oldmaster->lock );
                } else {
                    /* Check if this copy is the last dangling reference to the oldmaster. This is safe to do as we own one of the data refcounts. */
                    int release_protected_cpu_mirror = parsec_gpu_has_protected_cpu_mirror(oldmaster);
                    /* The detach gives up the reference the copy holds on the data, and the data waits for
                     * its lock before it goes (see parsec_data_destruct), which we hold. The copy may be the
                     * last reference by then even if it was not when we looked: somebody else lets go of
                     * theirs without taking that lock. So do not look: keep the data alive past the detach,
                     * let go of the lock, and only then give up our reference. */
                    PARSEC_OBJ_RETAIN(oldmaster);
                    parsec_data_copy_detach(oldmaster, lru_gpu_elem, gpu_device->super.device_index);
                    parsec_atomic_wmb();
                    parsec_atomic_unlock( &oldmaster->lock );
                    PARSEC_OBJ_RELEASE(oldmaster);
                    if( release_protected_cpu_mirror ) {
                        parsec_data_release_self_contained_data(oldmaster);
                    }
                }

                /* The data is not used, it's not one of ours, and it has been detached from the device
                 * so no other device can use it as a source for their copy : we can free it or reuse it */
                PARSEC_DEBUG_VERBOSE(20, parsec_gpu_output_stream,
                                     "GPU[%d:%s]:%s:\ttask %s:%d repurpose copy %p [ref_count %d] to data %p instead of %p",
                                     gpu_device->super.device_index, gpu_device->super.name, task_name, this_task->task_class->name, i, lru_gpu_elem,
                                     lru_gpu_elem->super.super.obj_reference_count, master, oldmaster);
            }
            else {
                PARSEC_DEBUG_VERBOSE(20, parsec_gpu_output_stream,
                                     "GPU[%d:%s]:%s:\ttask %s:%d found detached memory from previously destructed data %p",
                                     gpu_device->super.device_index, gpu_device->super.name, task_name, this_task->task_class->name, i, lru_gpu_elem);
                oldmaster = NULL;
            }
            gpu_device->super.nb_evictions++;
#if !defined(PARSEC_GPU_ALLOC_PER_TILE)
            /* Let's free this space, and try again to malloc some space */
            PARSEC_DEBUG_VERBOSE(20, parsec_gpu_output_stream,
                                 "GPU[%d:%s] Release GPU copy %p (device_ptr %p) [ref_count %d: must be 1], attached to %p",
                                 gpu_device->super.device_index, gpu_device->super.name,
                                 lru_gpu_elem, lru_gpu_elem->device_private, lru_gpu_elem->super.super.obj_reference_count,
                                 oldmaster);
#if defined(PARSEC_PROF_TRACE)
            if((gpu_device->trackable_events & PARSEC_PROFILE_GPU_TRACK_MEM_USE) &&
               (gpu_device->exec_stream[0]->prof_event_track_enable ||
                gpu_device->exec_stream[1]->prof_event_track_enable)) {
                parsec_profiling_trace_flags(gpu_device->exec_stream[0]->profiling,
                                             parsec_gpu_free_memory_key, (int64_t)lru_gpu_elem->device_private,
                                             gpu_device->super.device_index,
                                             NULL, PARSEC_PROFILING_EVENT_COUNTER);
                parsec_profiling_trace_flags(gpu_device->exec_stream[0]->profiling,
                                             parsec_gpu_use_memory_key_end,
                                             (uint64_t)lru_gpu_elem->device_private,
                                             gpu_device->super.device_index, NULL, 0);
            }
#endif
            assert( 0 != (lru_gpu_elem->flags & PARSEC_DATA_FLAG_PARSEC_OWNED) );
            zone_free( gpu_device->memory, (void*)(lru_gpu_elem->device_private) );
            lru_gpu_elem->device_private = NULL;
            data_avail_epoch++;
            if( keep_as_placeholder ) {
                /* Hand the readers back: we took the sentinel to keep other
                 * devices from sourcing a transfer out of this copy while we
                 * emptied it, but the copy itself lives on.
                 */
                parsec_atomic_fetch_add_int32(&lru_gpu_elem->readers, PARSEC_DEVICE_DATA_COPY_ATOMIC_SENTINEL);
                copy_readers_update = 0;
                PARSEC_DEBUG_VERBOSE(20, parsec_gpu_output_stream,
                                     "GPU[%d:%s]:%s: LRU-retrieved GPU copy %p [ref_count %d] left as a placeholder for data %p at version %u",
                                     gpu_device->super.device_index, gpu_device->super.name, task_name,
                                     lru_gpu_elem, lru_gpu_elem->super.super.obj_reference_count,
                                     lru_gpu_elem->original, lru_gpu_elem->version);
                assert(parsec_data_copy_is_placeholder(lru_gpu_elem));
                /* Only the memory goes. The copy keeps our reference, its only
                 * one, as a data points at its copies without counting them.
                 * Out of our lists it is out of reach of our teardown, so its
                 * data releases it instead.
                 */
                goto malloc_data;
            }
            PARSEC_DEBUG_VERBOSE(30, parsec_gpu_output_stream,
                                 "GPU[%d:%s]:%s: Release LRU-retrieved GPU copy %p [ref_count %d: must be 1]",
                                 gpu_device->super.device_index, gpu_device->super.name, task_name,
                                 lru_gpu_elem, lru_gpu_elem->super.super.obj_reference_count);
            PARSEC_DATA_COPY_RELEASE(lru_gpu_elem);
            assert( NULL == lru_gpu_elem );
            goto malloc_data;
        }
        PARSEC_DEBUG_VERBOSE(30, parsec_gpu_output_stream,
                             "GPU[%d:%s] Succeeded Allocating GPU copy %p at real address %p [ref_count %d] for data %p",
                             gpu_device->super.device_index, gpu_device->super.name,
                             gpu_elem, gpu_elem->device_private, gpu_elem->super.super.obj_reference_count, master);
#if defined(PARSEC_PROF_TRACE)
        if((gpu_device->trackable_events & PARSEC_PROFILE_GPU_TRACK_MEM_USE) &&
                        (gpu_device->exec_stream[0]->prof_event_track_enable ||
                         gpu_device->exec_stream[1]->prof_event_track_enable)) {
            parsec_profiling_trace_flags(gpu_device->exec_stream[0]->profiling,
                                         parsec_gpu_allocate_memory_key, (int64_t)gpu_elem->device_private,
                                         gpu_device->super.device_index,
                                         &gpu_task->flow_info[i].flow_span, PARSEC_PROFILING_EVENT_COUNTER|PARSEC_PROFILING_EVENT_HAS_INFO);
        }
#endif
#else
        gpu_elem = lru_gpu_elem;
        /* The readers must be manipulated via atomic operations to avoid race conditions
         * with threads that would use them as candidate for updating their own copies.
         */
        if (copy_readers_update != 0) {
            parsec_atomic_fetch_add_int32(&gpu_elem->readers, copy_readers_update);
        }
#endif

        /* Do not push it back into the LRU for now to prevent others from discovering
         * this copy and trying to acquire it. If we fail to find all the copies we need
         * we will push it back in the release_temp_and_return, otherwise they will become
         * available once properly updated.
         */
        gpu_elem->coherency_state = PARSEC_DATA_COHERENCY_INVALID;
        /* A copy we just gave memory back to keeps the version it was holding
         * when we took it, so that the stage in can tell which value it owes.
         */
        if( !refilling_placeholder ) {
            gpu_elem->version = UINT_MAX;  /* scrap value for now */
        }
        PARSEC_DEBUG_VERBOSE(10, parsec_gpu_output_stream,
                             "GPU[%d:%s]: GPU copy %p [ref_count %d] gets created with version 0",
                             gpu_device->super.device_index, gpu_device->super.name,
                             gpu_elem, gpu_elem->super.super.obj_reference_count);
        if( !refilling_placeholder ) {
            parsec_data_copy_attach(master, gpu_elem, gpu_device->super.device_index);
        }
        this_task->data[i].data_out = gpu_elem;
        parsec_device_flow_acquire_data_out(gpu_task, i);
        /* set the new datacopy type to the correct one */
        this_task->data[i].data_out->dtt = this_task->data[i].data_in->dtt;
        temp_loc[i] = gpu_elem;
        PARSEC_DEBUG_VERBOSE(20, parsec_gpu_output_stream,
                             "GPU[%d:%s]:%s: Retain and insert GPU copy %p [ref_count %d] in LRU",
                             gpu_device->super.device_index, gpu_device->super.name, task_name,
                             gpu_elem, gpu_elem->super.super.obj_reference_count);
        assert(0 != (gpu_elem->flags & PARSEC_DATA_FLAG_PARSEC_OWNED) );
        parsec_atomic_unlock(&master->lock);
    }
    if( pending_write_transfer ) {
        /* Existing GPU copies can remain attached to the task while it waits
         * for a writable input transfer to complete. Copies created
         * speculatively during this pass are tracked in temp_loc[] and must be
         * returned to the GPU LRU exactly like an ordinary reservation retry.
         * The task is not using any of them until a pass of this succeeds, so
         * it also stops counting itself among their readers. A copy tracked in
         * temp_loc[] is filed again by hand below; for any other, this release
         * is the only thing that can put it back on a list it was dropped from
         * for carrying this very reader.
         */
        for( j = 0; j < gpu_task->nb_flows; j++ ) {
            (void)parsec_device_flow_release_data_out(gpu_device, gpu_task, j,
                                                      NULL == temp_loc[j]);
            /* This flow could be a control flow or an existing GPU copy. */
            if( NULL == temp_loc[j] ) continue;
            this_task->data[j].data_out = NULL;  /* reset the data out */
            /* This flow could be non-parsec-owned, in which case we can't reclaim it */
            if( 0 == (temp_loc[j]->flags & PARSEC_DATA_FLAG_PARSEC_OWNED) ) continue;
            PARSEC_DEBUG_VERBOSE(20, parsec_gpu_output_stream,
                                 "GPU[%d:%s]:%s:\tAdd copy %p [ref_count %d] back to the LRU list",
                                 gpu_device->super.device_index, gpu_device->super.name, task_name,
                                 temp_loc[j], temp_loc[j]->super.super.obj_reference_count);
            /* push them at the head to reach them again at the next iteration */
            parsec_list_nolock_push_front(&gpu_device->gpu_mem_lru, (parsec_list_item_t*)temp_loc[j]);
        }
        /* The task's GPU dependencies are located, but at least one writable
         * copy is still being filled on the input stream. Keep pre-existing
         * data_in/data_out bindings in place and retry after the transfer
         * completion bumps data_avail_epoch. If this pass also freed GPU
         * memory while searching for reservations, bump the epoch before
         * returning so other delayed tasks are not stuck behind the old view of
         * available data/memory.
         */
        if( data_avail_epoch ) {
            gpu_device->data_avail_epoch++;
        }
        return PARSEC_HOOK_RETURN_AGAIN;
    }
    if( data_avail_epoch ) {
        gpu_device->data_avail_epoch++;
    }
    return PARSEC_HOOK_RETURN_DONE;
}

/**
 * @brief Generic fallback for parsec_device_memcpy_multi_async_fn_t: issues @p nb_items
 *    individual gpu->memcpy_async() calls. Stops at the first failure instead of
 *    submitting the remaining items: items already issued before the failure are
 *    genuinely queued on the stream (the caller must still account for them, e.g.
 *    by recording an event), so continuing past a failure would only grow that set
 *    without changing the overall (still-failing) outcome.
 *    Used by backends that do not (yet) provide a native batched copy primitive.
 */
int
parsec_device_generic_memcpy_multi_async(parsec_device_gpu_module_t *gpu, parsec_gpu_exec_stream_t *gpu_stream,
                                         void **dsts, void **srcs, size_t *sizes,
                                         parsec_device_transfer_direction_t *directions, int nb_items)
{
    int ret;

    for(int i = 0; i < nb_items; i++) {
        ret = gpu->memcpy_async(gpu, gpu_stream, dsts[i], srcs[i], sizes[i], directions[i]);
        if( PARSEC_SUCCESS != ret )
            return ret;
    }
    return PARSEC_SUCCESS;
}

/* Append the copies staging in every flow set in flow_mask of gtask to the
 * parallel arrays dsts/srcs/sizes/directions, starting at index *nb_items. The
 * arrays must have room for MAX_PARAM_COUNT more entries. Upon return *nb_items
 * accounts for the new entries and, if any was added, *dev is the device that
 * must issue them.
 */
static void
parsec_default_gpu_stage_in_collect(parsec_gpu_task_t                  *gtask,
                                    uint32_t                            flow_mask,
                                    void                              **dsts,
                                    void                              **srcs,
                                    size_t                             *sizes,
                                    parsec_device_transfer_direction_t *directions,
                                    int                                *nb_items,
                                    parsec_device_gpu_module_t        **dev)
{
    parsec_data_copy_t * src_copy;
    parsec_data_copy_t * dst_copy;
    parsec_device_gpu_module_t *src_dev;
    parsec_device_gpu_module_t *dst_dev;
    parsec_task_t *task = gtask->ec;
    size_t count;
    parsec_device_transfer_direction_t dir;
    int n = *nb_items;

    for(uint32_t i = 0; i < gtask->nb_flows  /* not task->task_class->nb_flows */; i++) {
        if( !(flow_mask & (1U << i)) ) continue;
        src_copy = gtask->flow_info[i].source;
        dst_copy = task->data[i].data_out;
        src_dev = (parsec_device_gpu_module_t *)parsec_mca_device_get(src_copy->device_index);
        dst_dev = (parsec_device_gpu_module_t *)parsec_mca_device_get(dst_copy->device_index);
        /* All flows are batched into a single transfer issued on *dev, so they must
         * all target the same device (data_out is the copy reserved on the pushing device). */
        assert((NULL == *dev) || (*dev == dst_dev));
        *dev = dst_dev;

        count = (src_copy->original->span <= dst_copy->original->span) ? src_copy->original->span : dst_copy->original->span;
        /* An empty flow has no byte to move, and the batched copy of a backend refuses
         * an item of size 0. The transfer still completes for it with the others. */
        if( 0 == count ) continue;
        assert(src_copy->device_private != NULL);

        if((src_dev->super.type & PARSEC_DEV_ANY_TYPE) == (dst_dev->super.type & PARSEC_DEV_ANY_TYPE)) {
            assert( src_dev->peer_access_mask & (1 << dst_dev->super.device_index) );
            dir = parsec_device_gpu_transfer_direction_d2d;
        } else {
            dir = parsec_device_gpu_transfer_direction_h2d;
        }

        dsts[n]       = dst_copy->device_private;
        srcs[n]       = src_copy->device_private;
        sizes[n]      = count;
        directions[n] = dir;
        n++;
    }
    *nb_items = n;
}

/* Default stage_in function to transfer data to the GPU device.
 * Transfer the <count> contiguous bytes for every flow set in flow_mask from
 * task->data[i].data_in to task->data[i].data_out, as a single multi-item transfer.
 *
 * @param[in] task parsec_task_t containing task->data[i].data_in, task->data[i].data_out.
 * @param[in] flow_mask indicating task flows for which to transfer.
 * @param[in] gpu_stream parsec_gpu_exec_stream_t used for the transfer.
 *
 */
int
parsec_default_gpu_stage_in(parsec_gpu_task_t        *gtask,
                            uint32_t                  flow_mask,
                            parsec_gpu_exec_stream_t *gpu_stream)
{
    int ret, nb_items = 0;
    parsec_device_gpu_module_t *dst_dev = NULL;
    void *dsts[MAX_PARAM_COUNT];
    void *srcs[MAX_PARAM_COUNT];
    size_t sizes[MAX_PARAM_COUNT];
    parsec_device_transfer_direction_t directions[MAX_PARAM_COUNT];

    parsec_default_gpu_stage_in_collect(gtask, flow_mask, dsts, srcs, sizes, directions,
                                        &nb_items, &dst_dev);
    if( 0 == nb_items )
        return PARSEC_HOOK_RETURN_DONE;
    ret = dst_dev->memcpy_multi_async( dst_dev, gpu_stream, dsts, srcs, sizes, directions, nb_items );
    if(PARSEC_SUCCESS != ret)
        return PARSEC_HOOK_RETURN_ERROR;
    return PARSEC_HOOK_RETURN_DONE;
}

/* Append the copies staging out every flow set in flow_mask of gtask to the
 * parallel arrays dsts/srcs/sizes/directions, starting at index *nb_items. The
 * arrays must have room for MAX_PARAM_COUNT more entries. Upon return *nb_items
 * accounts for the new entries and, if any was added, *dev is the device that
 * must issue them.
 * Returns PARSEC_HOOK_RETURN_DONE, or PARSEC_HOOK_RETURN_ERROR if a flow has no
 * host buffer to receive its data, in which case the entries collected for the
 * flows before it are kept.
 */
static int
parsec_default_gpu_stage_out_collect(parsec_gpu_task_t                  *gtask,
                                     uint32_t                            flow_mask,
                                     void                              **dsts,
                                     void                              **srcs,
                                     size_t                             *sizes,
                                     parsec_device_transfer_direction_t *directions,
                                     int                                *nb_items,
                                     parsec_device_gpu_module_t        **dev)
{
    parsec_data_copy_t * src_copy;
    parsec_data_copy_t * dst_copy;
    parsec_device_gpu_module_t *dst_dev, *src_dev;
    parsec_task_t *task = gtask->ec;
    size_t count;
    parsec_device_transfer_direction_t dir;
    int n = *nb_items;

    for(uint32_t i = 0; i < gtask->nb_flows  /* not task->task_class->nb_flows */; i++){
        if(flow_mask & (1U << i)){
            src_copy = task->data[i].data_out;
            dst_copy = src_copy->original->device_copies[0];
            if( NULL == dst_copy ) {
                /* Kernel-pop normally materializes a host mirror before
                 * calling the default stage-out path. Keep this guard here for
                 * direct/custom callers so a missing CPU target fails cleanly
                 * instead of dereferencing a NULL device_copies[0].
                 */
                *nb_items = n;
                return PARSEC_HOOK_RETURN_ERROR;
            }
            dst_dev = (parsec_device_gpu_module_t*)parsec_mca_device_get(dst_copy->device_index);
            src_dev = (parsec_device_gpu_module_t*)parsec_mca_device_get(src_copy->device_index);
            /* All flows are batched into a single transfer issued on *dev, so they must
             * all originate from the same device (data_out is the copy on the popping device). */
            assert((NULL == *dev) || (*dev == src_dev));
            *dev = src_dev;
            count = (src_copy->original->span <= dst_copy->original->span) ? src_copy->original->span : dst_copy->original->span;
            /* An empty flow has no byte to move, so it does not need a host buffer either. */
            if( 0 == count ) continue;
            if( (src_dev->super.type & PARSEC_DEV_ANY_TYPE) == (dst_dev->super.type & PARSEC_DEV_ANY_TYPE) ) {
                assert( src_dev->peer_access_mask & (1 << dst_dev->super.device_index) );
                dir = parsec_device_gpu_transfer_direction_d2d;
            } else {
                dir = parsec_device_gpu_transfer_direction_d2h;
                if (dst_copy->device_private == NULL && dst_copy->alloc_cb != NULL) {
                    dst_copy->alloc_cb(dst_copy, 0); // allocate on host
                }
                if (dst_copy->device_private == NULL) {
                    *nb_items = n;
                    return PARSEC_HOOK_RETURN_ERROR;
                }
            }
            dsts[n]       = dst_copy->device_private;
            srcs[n]       = src_copy->device_private;
            sizes[n]      = count;
            directions[n] = dir;
            n++;
        }
    }
    *nb_items = n;
    return PARSEC_HOOK_RETURN_DONE;
}

/* Default stage_out function to transfer data from the GPU device.
 * Transfer the <count> contiguous bytes for every flow set in flow_mask from
 * task->data[i].data_in to task->data[i].data_out, as a single multi-item transfer.
 *
 * @param[in] task parsec_task_t containing task->data[i].data_in, task->data[i].data_out.
 * @param[in] flow_mask indicating task flows for which to transfer.
 * @param[in] gpu_stream parsec_gpu_exec_stream_t used for the transfer.
 *
 */
int
parsec_default_gpu_stage_out(parsec_gpu_task_t        *gtask,
                             uint32_t                  flow_mask,
                             parsec_gpu_exec_stream_t *gpu_stream)
{
    int ret, nb_items = 0;
    parsec_device_gpu_module_t *src_dev = NULL;
    void *dsts[MAX_PARAM_COUNT];
    void *srcs[MAX_PARAM_COUNT];
    size_t sizes[MAX_PARAM_COUNT];
    parsec_device_transfer_direction_t directions[MAX_PARAM_COUNT];

    ret = parsec_default_gpu_stage_out_collect(gtask, flow_mask, dsts, srcs, sizes, directions,
                                               &nb_items, &src_dev);
    if( PARSEC_HOOK_RETURN_DONE != ret )
        return ret;
    if( 0 == nb_items )
        return PARSEC_HOOK_RETURN_DONE;
    ret = src_dev->memcpy_multi_async( src_dev, gpu_stream, dsts, srcs, sizes, directions, nb_items );
    if(PARSEC_SUCCESS != ret) {
        return PARSEC_HOOK_RETURN_ERROR;
    }
    return PARSEC_HOOK_RETURN_DONE;
}

static inline int
parsec_gpu_data_copy_acquire_reader(parsec_data_copy_t *copy,
                                    parsec_data_t *expected_original,
                                    uint32_t expected_version)
{
    parsec_device_module_t *device = parsec_mca_device_get(copy->device_index);
    if( (NULL == device) || !PARSEC_DEV_IS_GPU(device->type) ) {
        return 1;
    }

    int readers = parsec_atomic_fetch_inc_int32(&copy->readers);
    if( readers >= 0 ) {
        parsec_atomic_rmb();
        if( (copy->original == expected_original) &&
            (copy->version == expected_version) ) {
            return 1;
        }
    }

    parsec_atomic_fetch_add_int32(&copy->readers, -1);
    return 0;
}

static void
parsec_device_send_transfercomplete_cmd_to_device(parsec_data_copy_t *copy,
                                                  parsec_device_module_t *current_dev,
                                                  parsec_device_module_t *dst_dev);

/**
 * Take the right to act on a device that the calling thread does not manage.
 *
 * @return 1 when the device had no manager and the caller now holds it
 *         exclusively, in which case parsec_device_release_owner_token() must be
 *         called once done; 0 when a manager exists and a slot has been reserved
 *         for it, in which case the caller must hand the work over as a command.
 */
int
parsec_device_acquire_owner_token(parsec_device_gpu_module_t *owner)
{
    int om;

    while(1) {
        /* There are two ways out:
         *   either we exit with om = 0, and then nobody was managing owner,
         *   and nobody can start managing owner until we make it change from -1 to 0
         *   (but anybody who has work to do will wait until that happens), or
         *   we exit with om > 0, then there is a manager for that thread, and we have
         *   increased mutex to warn the manager that there is another task for it to do.
         */
        om = owner->mutex;
        if(om == 0) {
            /* Nobody at the door, let's try to lock the door */
            if( parsec_atomic_cas_int32(&owner->mutex, 0, -1) )
                return 1;
            continue;
        }
        if(om < 0 ) {
            /* Damn, another thread is also trying to do an atomic operation on owner,
             * we give it some time and try again */
            struct timespec delay;
            delay.tv_nsec = 100;
            delay.tv_sec = 0;
            nanosleep(&delay, NULL);
            continue;
        }
        /* There is a manager, let's try to reserve another task to do.
         * If that fails, the manager may have left, try again. */
        if( parsec_atomic_cas_int32(&owner->mutex, om, om+1) )
            return 0;
    }
}

void
parsec_device_release_owner_token(parsec_device_gpu_module_t *owner)
{
    /* Notify any waiting thread that we're done messing with that device structure */
    int rc = parsec_atomic_cas_int32(&owner->mutex, -1, 0); (void)rc;
    assert(rc);
}

static inline int
parsec_gpu_data_copy_release_reader(parsec_device_gpu_module_t *gpu_device,
                                    parsec_data_copy_t *copy,
                                    int make_available)
{
    parsec_device_gpu_module_t *owner = NULL;
    int readers, owner_token = 0;

    /* Only PaRSEC-owned copies can be reclaimed through the device LRU.
     * D2D readers do not change ownership, so dirty GPU-only data must
     * also stay off the clean LRU until the W2R backup path sees it.
     */
    if( 0 != (copy->flags & PARSEC_DATA_FLAG_PARSEC_OWNED) ) {
        parsec_device_module_t *copy_device = parsec_mca_device_get(copy->device_index);
        assert(NULL != copy_device);
        assert(PARSEC_DEV_IS_GPU(copy_device->type));
        owner = (parsec_device_gpu_module_t*)copy_device;
    }

    if( (NULL != owner) && (owner != gpu_device) ) {
        /* The lists of a device may only be touched by the thread holding that
         * device's manager token, so acquire it before going any further.
         */
        if( !parsec_device_acquire_owner_token(owner) ) {
            /* The owner has a manager, and it is the one that will release this
             * reader. Our own reader is still counted until it does, so the copy
             * cannot become available here: report a non-zero count so that the
             * caller stops short of moving the copy into a list.
             */
            readers = copy->readers;
            assert(readers > 0);
            PARSEC_DEBUG_VERBOSE(20, parsec_gpu_output_stream,
                                 "GPU[%d:%s]:\tSending D2D transfer complete command to %s for copy %p "
                                 "[ref_count %d] -- readers is still %d",
                                 gpu_device->super.device_index, gpu_device->super.name,
                                 owner->super.name, copy,
                                 copy->super.super.obj_reference_count, readers);
            parsec_device_send_transfercomplete_cmd_to_device(copy,
                                                              (parsec_device_module_t*)gpu_device,
                                                              (parsec_device_module_t*)owner);
            return readers;
        }
        /* Nobody was at the door, we hold the owner exclusively and do the
         * release ourselves. */
        owner_token = 1;
    }

    readers = parsec_atomic_fetch_sub_int32(&copy->readers, 1) - 1;
    /* Both lists hold memory to be reclaimed. A copy the device already
     * emptied has none, and an eviction popping it would free a pointer that
     * is not there. */
    if( (0 == readers) && make_available && (NULL != owner)
     && !parsec_data_copy_is_placeholder(copy) ) {
        parsec_list_item_ring_chop((parsec_list_item_t*)copy);
        PARSEC_LIST_ITEM_SINGLETON(copy);
        /* D2D source copies can still own the latest version after the
         * transfer completes. Keep dirty copies out of the clean LRU so
         * they are not reclaimed as reusable read-cache memory.
         */
        if( PARSEC_DATA_COHERENCY_OWNED == copy->coherency_state ) {
            parsec_list_nolock_push_back(&owner->gpu_mem_owned_lru,
                                         (parsec_list_item_t*)copy);
        } else {
            parsec_list_nolock_push_back(&owner->gpu_mem_lru,
                                         (parsec_list_item_t*)copy);
        }
        if( owner_token ) {
            PARSEC_DEBUG_VERBOSE(20, parsec_gpu_output_stream,
                                 "GPU[%d:%s]:\tMake read-only copy %p [ref_count %d] available on %s",
                                 gpu_device->super.device_index, gpu_device->super.name, copy,
                                 copy->super.super.obj_reference_count, owner->super.name);
            owner->data_avail_epoch++;
        }
    }
    if( owner_token )
        parsec_device_release_owner_token(owner);
    return readers;
}

/**
 * @brief Pin the memory of a copy for a reader that is not a task.
 *
 * A task announces that it is reading a copy by counting itself among its
 * readers, which is what keeps the device from reclaiming the memory under it.
 * Anything else that reads a copy directly owes the same announcement, for as
 * long as it reads. Holding a reference to the copy is not enough: that keeps
 * the object alive, and the device remains free to take the memory away and
 * leave the object behind with nothing in it.
 *
 * @return 1 if the copy may be read, and must later be handed back with
 *         parsec_device_data_copy_unpin_reader(). 0 if it may not, either
 *         because the device is reclaiming the copy or because it already has.
 */
int parsec_device_data_copy_try_pin_reader(parsec_data_copy_t *copy)
{
    parsec_device_module_t *device;

    if( NULL == copy ) return 1;
    device = parsec_mca_device_get(copy->device_index);
    if( (NULL == device) || !PARSEC_DEV_IS_GPU(device->type) )
        return parsec_device_host_copy_take_reader(copy);
    return parsec_device_data_copy_pin_reader(copy);
}

int parsec_device_data_copy_pin_reader(parsec_data_copy_t *copy)
{
    parsec_device_module_t *device;

    if( NULL == copy ) return 1;
    device = parsec_mca_device_get(copy->device_index);
    if( (NULL == device) || !PARSEC_DEV_IS_GPU(device->type) ) {
        /* There is a single host copy per data, and a write-back coming down
         * from an accelerator overwrites the very bytes this reader is about
         * to use, so the reader has to be counted for as long as it reads.
         *
         * A write-back already underway holds the copy, and holds it for one
         * transfer, which the accelerator running it finishes on its own. Wait
         * that out rather than refuse: whoever asks for a host copy asks for
         * the value in it, and the value is what the transfer is putting
         * there. Only a thread managing an accelerator may not wait here, and
         * that one asks through try_pin_reader().
         */
        while( !parsec_device_host_copy_take_reader(copy) ) {
            struct timespec delay = { .tv_sec = 0, .tv_nsec = 100 };
            nanosleep(&delay, NULL);
        }
        return 1;
    }
    if( !parsec_gpu_data_copy_acquire_reader(copy, copy->original, copy->version) ) {
        return 0;
    }
    if( (0 != copy->device_index) && (NULL == copy->device_private) ) {
        /* The device had already emptied this copy before we asked for it, so
         * there is nothing to read. Hand the pin back directly rather than
         * through the release, which would file an empty copy among the copies
         * that can be reclaimed.
         */
        parsec_atomic_fetch_add_int32(&copy->readers, -1);
        return 0;
    }
    return 1;
}

/**
 * @brief Pin the value a copy holds, wherever it can still be read.
 *
 * A device gives a copy up only once the value it held can be read somewhere
 * else: it writes it down before claiming the memory, and keeps the version so
 * that the copies holding it can be told from the ones that moved on. A reader
 * that wants the value rather than that particular copy of it therefore loses
 * nothing by reading another copy of the same data, which is what a task body
 * does when it is handed a copy its device has emptied.
 *
 * The caller reads a copy it did not ask for, so it must also describe the
 * transfer against that one: see parsec_dep_description_retarget().
 *
 * @return the copy that was pinned, to be read from and later handed back to
 *         parsec_device_data_copy_unpin_reader(), or NULL when the value is
 *         nowhere to be read, in which case nothing was pinned.
 */
parsec_data_copy_t *parsec_device_data_copy_pin_value(parsec_data_copy_t *copy)
{
    parsec_data_t *original = copy->original;
    uint32_t wanted = copy->version;

    /* Whoever asks here reads through the communication engine, which reaches
     * the memory of a device only when it has been told it may. The host
     * mirror is always a candidate, and is the copy a device writes back to,
     * so it comes first for being both the likeliest and the cheapest to read.
     */
#if defined(DISTRIBUTED)
    uint8_t readable_types = parsec_comm_buffer_device_types;
#else
    uint8_t readable_types = PARSEC_DEV_ANY_TYPE;
#endif  /* defined(DISTRIBUTED) */

    /* A removed device leaves a NULL slot, and get() returns NULL for it. */
    parsec_device_module_t *copy_device = parsec_mca_device_get(copy->device_index);
    if( (NULL != copy_device) &&
        (0 != (readable_types & copy_device->type)) &&
        parsec_device_data_copy_pin_reader(copy) ) return copy;
    if( NULL == original ) return NULL;

    for( uint32_t i = 0; i < parsec_nb_devices; i++ ) {
        parsec_data_copy_t *candidate = original->device_copies[i];
        parsec_device_module_t *candidate_device = parsec_mca_device_get(i);

        if( (NULL == candidate) || (candidate == copy) ) continue;
        if( (NULL == candidate_device) ||
            (0 == (readable_types & candidate_device->type)) ) continue;
        /* A copy speaks for this one only while it holds what this one held. */
        if( candidate->version != wanted ) continue;
        if( !parsec_device_data_copy_pin_reader(candidate) ) continue;
        /* Taking a copy can mean waiting out a transfer into it, and what that
         * one leaves behind is a later value than the one we were asked for. */
        if( candidate->version == wanted ) return candidate;
        parsec_device_data_copy_unpin_reader(candidate);
    }
    return NULL;
}

/**
 * @brief Hand back a pin taken by parsec_device_data_copy_pin_reader().
 */
void parsec_device_data_copy_unpin_reader(parsec_data_copy_t *copy)
{
    parsec_device_module_t *device;
    parsec_device_gpu_module_t *owner;

    if( NULL == copy ) return;
    device = parsec_mca_device_get(copy->device_index);
    if( (NULL == device) || !PARSEC_DEV_IS_GPU(device->type) ) {
        /* Judge the count this release left, not the one a later look finds:
         * the moment it reaches zero a writeback may take the mirror, which
         * sets it far below. */
        int32_t previous_readers = parsec_atomic_fetch_dec_int32(&copy->readers);
        assert(previous_readers >= 1); (void)previous_readers;
        return;
    }
    /* Whoever reaches here manages no device: a task body and the
     * communication engine both read a copy without managing the accelerator
     * it lives on. The lists of a device may only be touched by the thread
     * holding its manager token, so there is no version of this that names a
     * device of our own and skips the handshake.
     */
    owner = (parsec_device_gpu_module_t*)device;
    if( !parsec_device_acquire_owner_token(owner) ) {
        /* The owner has a manager, and a slot for us. Our reader stays counted
         * until it acts on the command, which is what stops the copy from
         * being moved into a list by anyone but its owner. */
        parsec_device_send_transfercomplete_cmd_to_device(copy, NULL, device);
        return;
    }
    if( 0 == parsec_gpu_data_copy_release_reader(owner, copy, 1) ) {
        /* The release only announces memory it made available when it took the
         * token itself. We took it, so the announcement is ours to make. */
        owner->data_avail_epoch++;
    }
    parsec_device_release_owner_token(owner);
}

/**
 * @brief Give back the reader a push took on what it read from.
 *
 * A source on an accelerator is counted through the device protocol, which may
 * have to hand the copy back to the device that owns it; a source on the host
 * is counted on the copy itself. Both are sources of a transfer and both are
 * given back here, so that the two ways of counting cannot drift apart.
 *
 * The lock of the data the source belongs to must be held.
 */
static inline void
parsec_device_release_transfer_source(parsec_device_gpu_module_t *gpu_device,
                                      parsec_data_copy_t *source)
{
    parsec_device_module_t *source_device = parsec_mca_device_get(source->device_index);

    if( PARSEC_DEV_IS_GPU(source_device->type) ) {
        int readers = parsec_gpu_data_copy_release_reader(gpu_device, source, 1);
        assert(readers >= 0);
        (void)readers;
    } else {
        parsec_device_data_copy_unpin_reader(source);
    }
}

#if defined(PARSEC_DEBUG_NOISIER)
/**
 * State of all the copies of a data, captured before the runtime starts
 * mutating coherency states for a staging decision.
 */
typedef struct parsec_device_gpu_copy_snapshot_s {
    char     table[1024];  /**< one entry per existing copy */
    uint32_t newest_version;
    int      newest_device;  /**< -1 when no copy is readable */
    int      owner_device;
} parsec_device_gpu_copy_snapshot_t;

/** Caller must hold original->lock, or accept a best-effort read. */
static void
parsec_device_gpu_snapshot_copies(parsec_data_t *original,
                                  parsec_device_gpu_copy_snapshot_t *snapshot)
{
    int offset = 0;

    snapshot->newest_version = 0;
    snapshot->newest_device = -1;
    snapshot->owner_device = original->owner_device;

    for( uint32_t i = 0; i < parsec_nb_devices; i++ ) {
        parsec_data_copy_t *copy = original->device_copies[i];
        if( NULL == copy ) continue;
        if( (PARSEC_DATA_COHERENCY_INVALID != copy->coherency_state) &&
            (PARSEC_DATA_STATUS_UNDER_TRANSFER != copy->data_transfer_status) &&
            ((-1 == snapshot->newest_device) || (copy->version > snapshot->newest_version)) ) {
            snapshot->newest_version = copy->version;
            snapshot->newest_device = (int)i;
        }
        if( offset < (int)sizeof(snapshot->table) ) {
            offset += snprintf(snapshot->table + offset, sizeof(snapshot->table) - offset,
                               " %u:(v%u coh%d xfer%d rd%d)",
                               i, copy->version, copy->coherency_state,
                               copy->data_transfer_status, copy->readers);
        }
    }
}

/**
 * Report which copy ends up feeding an input flow, and in which state every
 * copy of the data was when the decision was taken. The source is reported as
 * stale when another copy that was neither invalid nor under transfer carried
 * a more recent version, which is the situation where the task is about to
 * read data that has already been superseded on another device.
 */
static void
parsec_device_gpu_audit_source(parsec_device_gpu_module_t *gpu_device,
                               const parsec_flow_t *flow,
                               parsec_gpu_task_t *gpu_task,
                               parsec_data_t *original,
                               const parsec_device_gpu_copy_snapshot_t *snapshot,
                               parsec_data_copy_t *data_in,
                               parsec_data_copy_t *effective_source,
                               const char *decision)
{
    char task_name[MAX_TASK_STRLEN];
    int stale = (-1 != snapshot->newest_device) &&
                (effective_source->version < snapshot->newest_version);

    if( !stale && (parsec_device_audit_stage_in > 1) ) return;

    if( NULL != gpu_task->ec ) {
        parsec_task_snprintf(task_name, MAX_TASK_STRLEN, gpu_task->ec);
    } else {
        snprintf(task_name, MAX_TASK_STRLEN, "<gpu task type %d>", gpu_task->task_type);
    }

    parsec_inform("STAGEIN%s GPU[%d:%s] %s flow %s access %s key %x: %s from dev %d v%u,"
                  " data_in dev %d v%u, newest dev %d v%u, owner %d, copies:%s",
                  stale ? "-STALE" : "",
                  gpu_device->super.device_index, gpu_device->super.name,
                  task_name, flow->name,
                  (PARSEC_FLOW_ACCESS_WRITE & flow->flow_flags)
                      ? ((PARSEC_FLOW_ACCESS_READ & flow->flow_flags) ? "RW" : "W") : "R",
                  original->key, decision,
                  effective_source->device_index, effective_source->version,
                  data_in->device_index, data_in->version,
                  snapshot->newest_device, snapshot->newest_version,
                  snapshot->owner_device, snapshot->table);
}
#endif  /* defined(PARSEC_DEBUG_NOISIER) */

/**
 * Whether the input of a flow is data the runtime has just created (a NEW) and
 * nobody has touched yet: it has no data collection behind it, was not produced
 * by a task, and holds no value at all. There is nothing to transfer for it, and
 * no other copy to look for.
 *
 * Having no data collection and a version of 0 does not on its own mean the
 * source is empty: data received from a remote peer also satisfies both, and
 * its content lives only in the host copy until it is staged in.
 */
static inline int
parsec_device_data_is_untouched_new( const parsec_data_pair_t* task_data )
{
    return (NULL == task_data->source_repo_entry) &&
           (NULL == task_data->data_in->original->dc) &&
           (0 == task_data->data_in->version) &&
           (PARSEC_DATA_COHERENCY_INVALID == task_data->data_in->coherency_state);
}

/**
 * Whether a transfer is filling @p copy: it is marked under transfer and holds no
 * value yet (parsec_data_start_transfer_ownership_to_copy() invalidates the
 * destination). A copy that is marked while it holds its value is the source
 * of a write-back to the host: it can be read meanwhile, and is no reason to
 * wait for the input stream.
 */
static inline int
parsec_device_copy_is_being_filled(const parsec_data_copy_t *copy)
{
    return (PARSEC_DATA_STATUS_UNDER_TRANSFER == copy->data_transfer_status) &&
           (PARSEC_DATA_COHERENCY_INVALID == copy->coherency_state);
}

/**
 * If the most current version of the data is not yet available on the GPU memory
 * decide whether a transfer is needed, and if so mark this flow's bit in
 * *transfer_mask. The caller is responsible for issuing the actual gpu_task->stage_in
 * call (once, covering every flow whose bit got set) after all flows have been decided.
 * Returns hook special return codes or a positive number:
 *    HOOK_DONE: The most recent version of the data is already available on the GPU
 *    1: A transfer is needed (bit set in *transfer_mask) or already scheduled/pending
 *   HOOK_AGAIN / HOOK_NEXT: Retry this flow later, no ownership/coherency state changed
 */
static inline int
parsec_device_data_stage_in( parsec_device_gpu_module_t* gpu_device,
                             const parsec_flow_t *flow,
                             parsec_data_pair_t* task_data,
                             parsec_gpu_task_t *gpu_task,
                             parsec_gpu_exec_stream_t *gpu_stream,
                             uint32_t *transfer_mask )
{
    int32_t type = flow->flow_flags;
    parsec_data_copy_t *candidate = task_data->data_in;  /* best candidate for now */
    parsec_data_t* original = candidate->original;
    parsec_gpu_data_copy_t* gpu_elem = task_data->data_out;
    size_t span = gpu_task->flow_info[flow->flow_index].flow_span;
    int transfer_from = -1;
    /* True once a GPU source copy has a readers reference held for this transfer. */
    int source_acquired = 0;
    /* True when the destination is a copy this device had emptied and the
     * reservation has just given memory back to. */
    int refilled_copy = 0;

    if( gpu_task->task_type == PARSEC_GPU_TASK_TYPE_PREFETCH ) {
        PARSEC_DEBUG_VERBOSE(5, parsec_gpu_output_stream,
                             "GPU[%d:%s]: Prefetch task %p is staging in",
                             gpu_device->super.device_index, gpu_device->super.name, gpu_task);
    }
    if( gpu_elem == candidate ) {  /* data already located in the right place */
        if( candidate->device_index == gpu_device->super.device_index ) {
            int wait_on_input_stream = parsec_device_copy_is_being_filled(candidate);

            /* Being on the right device is not enough when the copy holds no
             * value: this device took its memory away at some point and the
             * reservation only just gave it back. Nothing is in flight into it
             * either, so this stage owes it a transfer from the host mirror,
             * which is where its value went. Fall through to the ordinary
             * host to device path, with the mirror as the source.
             */
            if( (PARSEC_DATA_COHERENCY_INVALID == candidate->coherency_state) &&
                (PARSEC_DATA_STATUS_NOT_TRANSFER == candidate->data_transfer_status) ) {
                refilled_copy = 1;
                candidate = original->device_copies[0];
                PARSEC_DEBUG_VERBOSE(10, parsec_gpu_output_stream,
                                     "GPU[%d:%s]:\t\tCopy %p of flow %s was emptied and refilled; staging v%u back in from the host copy %p",
                                     gpu_device->super.device_index, gpu_device->super.name,
                                     gpu_elem, flow->name, gpu_elem->version, candidate);
                goto stage_from_host;
            }
            /* Nothing is transferred into this copy, so it stands as its own
             * source. That is what tells the push completion that this flow has
             * no transfer of its own to close out: whatever is in flight into
             * the copy belongs to the task that started it, and so does the
             * completion.
             */
            gpu_task->flow_info[flow->flow_index].source = candidate;
            /* The candidate is already located on the GPU. If it is still being
             * filled by earlier work on the input stream, there is no extra copy
             * to schedule here, but this stage must still record an input event.
             * The event preserves stream ordering and prevents execution before
             * the queued transfer has completed.
             */
            if( wait_on_input_stream ) {
                PARSEC_DEBUG_VERBOSE(20, parsec_gpu_output_stream,
                                     "GPU[%d:%s]:\t\tInput data copy %p for flow %s is still under transfer; recording input stream event",
                                     gpu_device->super.device_index, gpu_device->super.name,
                                     candidate, flow->name);
            }
            if( (PARSEC_FLOW_ACCESS_WRITE & type) && (gpu_task->task_type != PARSEC_GPU_TASK_TYPE_PREFETCH) ) {
                /* The copy this task is handed need not be the one that is
                 * owned: whoever produced it may have had it pushed out to the
                 * host since, which leaves it shared. Writing it makes it the
                 * owned one again. */
                parsec_atomic_lock( &original->lock );
                candidate->version++;
                if( PARSEC_DATA_STATUS_UNDER_TRANSFER != candidate->data_transfer_status ) {
                    (void)parsec_data_start_transfer_ownership_to_copy(original, gpu_device->super.device_index, (uint8_t)type);
                    parsec_data_end_transfer_ownership_to_copy(original, gpu_device->super.device_index, (uint8_t)type);
                }
                parsec_atomic_unlock( &original->lock );
                parsec_list_item_ring_chop((parsec_list_item_t *)candidate);
                PARSEC_LIST_ITEM_SINGLETON(candidate);
            }
#if defined(PARSEC_DEBUG_NOISIER)
            if( parsec_device_audit_stage_in ) {
                parsec_device_gpu_copy_snapshot_t snapshot;
                parsec_atomic_lock( &original->lock );
                parsec_device_gpu_snapshot_copies(original, &snapshot);
                parsec_atomic_unlock( &original->lock );
                parsec_device_gpu_audit_source(gpu_device, flow, gpu_task, original, &snapshot,
                                               task_data->data_in, candidate, "INPLACE");
            }
#endif  /* defined(PARSEC_DEBUG_NOISIER) */
            return wait_on_input_stream ? 1 : PARSEC_HOOK_RETURN_DONE;
        }
        parsec_warning("GPU[%d:%s]:\t device_data_stage_in without a proper data_out on the device "
                       "and with a data_in (%p) located on another device %d",
                       gpu_device->super.device_index, gpu_device->super.name,
                       candidate, candidate->device_index);
    }
 stage_from_host:
    parsec_atomic_lock( &original->lock );

    /* The copy this flow was handed as its input may have been emptied since,
     * by the device it lives on, to make room for somebody else. It remains the
     * input of the flow, and the completion still accounts for it, but it can no
     * longer serve as the source of a transfer. Its value went to the host
     * mirror, so read it from there. A read-only flow may still find a better
     * source below; a flow that also writes has no other choice, and would
     * otherwise be handed a source with nothing behind it.
     */
    if( NULL == candidate->device_private ) {
        candidate = original->device_copies[0];
        if( (NULL == candidate) || (NULL == candidate->device_private) ) {
            /* Nowhere to read this value from at the moment. */
            parsec_atomic_unlock( &original->lock );
            return PARSEC_HOOK_RETURN_AGAIN;
        }
    } else if( parsec_mca_device_is_gpu(candidate->device_index) &&
               (candidate->device_index != gpu_device->super.device_index) &&
               !(gpu_device->peer_access_mask & (1 << candidate->device_index)) ) {
        /* The input lives on an accelerator this device cannot read. The device
         * that holds it was asked to write it back before this task was handed
         * over, so the host holds the same version now: that is where it comes
         * from, as for a flow that reads the value from the host. */
        parsec_data_copy_t *host_copy = original->device_copies[0];
        if( (NULL == host_copy) || (NULL == host_copy->device_private) ||
            (PARSEC_DATA_COHERENCY_INVALID == host_copy->coherency_state) ||
            (PARSEC_DATA_STATUS_UNDER_TRANSFER == host_copy->data_transfer_status) ) {
            parsec_atomic_unlock( &original->lock );
            return PARSEC_HOOK_RETURN_AGAIN;
        }
        candidate = host_copy;
    }

    /**
     * If the data will be accessed in write mode, remove it from any GPU data management
     * lists until the task is completed.
     */
    if( PARSEC_FLOW_ACCESS_WRITE & type ) {
        /* The reservation counted this task among the readers of the copy it
         * handed to this flow, whichever way the flow accesses it. That one is
         * ours and says nothing; anybody else reading what we are about to
         * overwrite is what this warns about.
         */
        int other_readers = gpu_elem->readers -
            ((0 != (gpu_task->data_out_readers & (1U << flow->flow_index))) ? 1 : 0);
        /* Concurrent writers hold a reader from their reservation: not what this warns about. */
        other_readers -= gpu_elem->writers;
        if( other_readers > 0 ) {
            parsec_warning("GPU[%d:%s]:\tWrite access to data copy %p [ref_count %d] with existing readers [%d]\n"
                           "\tPossible anti-dependency, or concurrent accesses: please prevent that with CTL dependencies\n",
                           gpu_device->super.device_index, gpu_device->super.name, gpu_elem, gpu_elem->super.super.obj_reference_count, other_readers);
        }
        PARSEC_DEBUG_VERBOSE(20, parsec_gpu_output_stream,
                             "GPU[%d:%s]:\tDetach writable GPU copy %p [ref_count %d] from any lists",
                             gpu_device->super.device_index, gpu_device->super.name, gpu_elem, gpu_elem->super.super.obj_reference_count);
        /* make sure the element is not in any tracking lists */
        parsec_list_item_ring_chop((parsec_list_item_t*)gpu_elem);
        PARSEC_LIST_ITEM_SINGLETON(gpu_elem);
    }

    /* If it is already under transfer, don't schedule the transfer again.
     * This happens if the task refers twice (or more) to the same input flow.
     * This is the only path that intentionally calls start_transfer_ownership
     * before selecting/acquiring a source: no new transfer will be issued here.
     * The task already counts itself among the readers of this copy, from the
     * reservation that handed it over, until it pops. No source is recorded,
     * which is what tells the completion it holds nothing for this flow.
     */
    if( (PARSEC_FLOW_ACCESS_READ & type) &&
        (gpu_elem->data_transfer_status == PARSEC_DATA_STATUS_UNDER_TRANSFER) ) {
        transfer_from = parsec_data_start_transfer_ownership_to_copy(original, gpu_device->super.device_index, (uint8_t)type);
        gpu_device->super.required_data_in += original->span;
        PARSEC_DEBUG_VERBOSE(10, parsec_gpu_output_stream,
                             "GPU[%d:%s]:\t\tMove data copy %p [ref_count %d, key %x] of %zu bytes: data copy is already under transfer, ignoring double request",
                             gpu_device->super.device_index, gpu_device->super.name,
                             gpu_elem, gpu_elem->super.super.obj_reference_count, original->key, span);
        parsec_atomic_unlock( &original->lock );
        return 1;  /* positive returns have special meaning and are used for optimizations */
    }

    /* Try to find an alternate source, to avoid always transferring from the host to the device.
     * Any flow that reads is concerned, whether it writes afterwards or not: the source is
     * only read, and a flow that writes needs one that holds its input as much as the others.
     * The exception is data that has just been created: no copy of it holds a value, so
     * there is nothing to look for, and the shortcut below applies. */
    parsec_device_gpu_module_t *candidate_dev = (parsec_device_gpu_module_t*)parsec_mca_device_get( candidate->device_index );
    if( (PARSEC_FLOW_ACCESS_READ & type) && !refilled_copy &&
        !parsec_device_data_is_untouched_new(task_data) ) {
        int potential_alt_src = 0;
        PARSEC_DEBUG_VERBOSE(30, parsec_gpu_output_stream,
                             "GPU[%d:%s]:\tSelecting candidate data copy %p [ref_count %d] on data %p",
                             gpu_device->super.device_index, gpu_device->super.name, task_data->data_in, task_data->data_in->super.super.obj_reference_count, original);
        if( (gpu_device->super.type & PARSEC_DEV_ANY_TYPE) == (candidate_dev->super.type & PARSEC_DEV_ANY_TYPE) ) {
            if( gpu_device->peer_access_mask & (1 << candidate_dev->super.device_index) ) {
                /* The fast path bypasses the full source scan below, so it must
                 * enforce the same readiness checks before acquiring a reader. */
                if( (PARSEC_DATA_COHERENCY_INVALID != candidate->coherency_state) &&
                    (NULL != candidate->device_private) &&
                    (PARSEC_DATA_STATUS_UNDER_TRANSFER != candidate->data_transfer_status) ) {
                    if( parsec_gpu_data_copy_acquire_reader(candidate, original, task_data->data_in->version) ) {
                        source_acquired = 1;
                        /* We can directly do D2D, so let's skip the selection */
                        PARSEC_DEBUG_VERBOSE(30, parsec_gpu_output_stream,
                                             "GPU[%d:%s]:\tskipping candidate lookup: data_in copy %p on %s has PEER ACCESS",
                                             gpu_device->super.device_index, gpu_device->super.name, task_data->data_in, candidate_dev->super.name);
                        goto src_selected;
                    }
                    PARSEC_DEBUG_VERBOSE(30, parsec_gpu_output_stream,
                                         "GPU[%d:%s]:\tdata_in copy %p on %s has PEER ACCESS but is being repurposed; looking for another source",
                                         gpu_device->super.device_index, gpu_device->super.name, task_data->data_in, candidate_dev->super.name);
                } else {
                    PARSEC_DEBUG_VERBOSE(30, parsec_gpu_output_stream,
                                         "GPU[%d:%s]:\tdata_in copy %p on %s has PEER ACCESS but is not ready; looking for another source",
                                         gpu_device->super.device_index, gpu_device->super.name, task_data->data_in, candidate_dev->super.name);
                }
            }
        }

        for(int t = 1; t < (int)parsec_nb_devices; t++) {
            parsec_device_gpu_module_t *target = (parsec_device_gpu_module_t*)parsec_mca_device_get(t);
            /* Ownership has not been transferred yet, so the destination copy
             * may still look valid. Do not pick ourselves as a D2D source.
             */
            if( target == gpu_device ) {
                continue;
            }
            if( !(gpu_device->peer_access_mask & (1 << target->super.device_index)) ) {
                PARSEC_DEBUG_VERBOSE(30, parsec_gpu_output_stream,
                                     "GPU[%d:%s]:\tskipping device: %s has NO PEER ACCESS",
                                     gpu_device->super.device_index, gpu_device->super.name, target->super.name);
                continue;
            }
            assert( PARSEC_DEV_IS_GPU(target->super.type) );

            candidate = original->device_copies[t];
            /* A copy the device it lives on has emptied cannot serve a transfer,
             * whatever it claims to hold. */
            if( (NULL != candidate) && (NULL == candidate->device_private) ) {
                continue;
            }
            if( (NULL == candidate) || (candidate->version != task_data->data_in->version) ) {
                PARSEC_DEBUG_VERBOSE(30, parsec_gpu_output_stream,
                                     "GPU[%d:%s]:\tcopy %p:%d cannot be a candidate VERSION MISMATCH with %p:%d",
                                     gpu_device->super.device_index, gpu_device->super.name,
                                     candidate, candidate?(int)candidate->version:-1, task_data->data_in, task_data->data_in->version);
                continue;
            }

            PARSEC_DEBUG_VERBOSE(10, parsec_gpu_output_stream,
                                 "GPU[%d:%s]:\tData copy %p [ref_count %d] on GPU device %d is a potential alternative source for data_in %p on data %p",
                                 gpu_device->super.device_index, gpu_device->super.name, candidate, candidate->super.super.obj_reference_count, target->super.device_index, task_data->data_in, original);
            if(PARSEC_DATA_COHERENCY_INVALID == candidate->coherency_state) {
                /* If there is another candidate that already has it, we'll use
                 * that one; otherwise, we'll fall back on the CPU version.
                 *
                 * Whether it is worth coming back for this one depends on why it
                 * is invalid. A copy that is being pulled into right now will
                 * hold the value shortly. A copy its device emptied to make room
                 * holds nothing and has nothing on its way in either, so waiting
                 * on it would be waiting for an event that never happens; ignore
                 * it and let the host mirror, which is where its value went,
                 * serve this transfer.
                 */
                if( PARSEC_DATA_STATUS_UNDER_TRANSFER == candidate->data_transfer_status ) {
                    potential_alt_src = 1;
                }
                PARSEC_DEBUG_VERBOSE(10, parsec_gpu_output_stream,
                                     "GPU[%d:%s]:\tData copy %p [ref_count %d] on GPU device %d is invalid%s, continuing to look for alternatives",
                                     gpu_device->super.device_index, gpu_device->super.name, candidate, candidate->super.super.obj_reference_count, target->super.device_index,
                                     (PARSEC_DATA_STATUS_UNDER_TRANSFER == candidate->data_transfer_status) ? " and under transfer" : " and empty");
                continue;
            }
            /* We have a candidate for the d2d transfer. */
            if( parsec_gpu_data_copy_acquire_reader(candidate, original, task_data->data_in->version) ) {
                PARSEC_DEBUG_VERBOSE(10, parsec_gpu_output_stream,
                                     "GPU[%d:%s]:\tData copy %p [ref_count %d] on PaRSEC device %s is the best candidate to do Device to Device copy, increasing its readers to %d",
                                     gpu_device->super.device_index, gpu_device->super.name, candidate, candidate->super.super.obj_reference_count, target->super.name, candidate->readers);
                candidate_dev = target;
                source_acquired = 1;
                goto src_selected;
            }
            /* Its device has claimed it, which it does to empty it, after having made sure the
             * value can be read somewhere else, but also for a moment to look at a copy it may
             * write back. The host copy may not hold the value yet, so do not conclude that nothing does. */
            potential_alt_src = 1;
            PARSEC_DEBUG_VERBOSE(10, parsec_gpu_output_stream,
                                 "GPU[%d:%s]:\tCandidate %p [ref_count %d] on PaRSEC device %s is being repurposed by owner device. Looking for another candidate",
                                 gpu_device->super.device_index, gpu_device->super.name, candidate, candidate->super.super.obj_reference_count, target->super.name);
        }
        /* We fall back on the CPU copy, which is only a source at all if it
         * holds the version this task expects and is not itself in flight. */
        parsec_data_copy_t *cpu_copy = original->device_copies[0];
        if( (NULL == cpu_copy) ||
            (NULL == cpu_copy->device_private) ||
            (cpu_copy->version != task_data->data_in->version) ||
            (PARSEC_DATA_COHERENCY_INVALID == cpu_copy->coherency_state) ||
            (PARSEC_DATA_STATUS_UNDER_TRANSFER == cpu_copy->data_transfer_status) ) {
            /* A host mirror receiving a write-back is unreadable for as long as
             * that transfer lasts and no longer, exactly like a peer being
             * filled. Whatever it ends up holding, it is not holding it yet,
             * so come back rather than conclude the value is unreachable.
             */
            if( (NULL != cpu_copy) &&
                (PARSEC_DATA_STATUS_UNDER_TRANSFER == cpu_copy->data_transfer_status) ) {
                potential_alt_src = 1;
            }
            if( potential_alt_src ) {
                /* An accelerator does hold this version and is only momentarily
                 * unable to serve it, so waiting is enough. No ownership or
                 * coherency state has been changed yet, so deferring is safe. */
                PARSEC_DEBUG_VERBOSE(10, parsec_gpu_output_stream,
                                     "GPU[%d:%s]:\tThere is a potential alternative source for data_in %p [ref_count %d] in original %p to go in copy %p [ref_count %d], but neither the GPU nor the CPU copy is ready; retry later",
                                     gpu_device->super.device_index, gpu_device->super.name, task_data->data_in, task_data->data_in->super.super.obj_reference_count, original, gpu_elem, gpu_elem->super.super.obj_reference_count);
                parsec_atomic_unlock( &original->lock );
                return PARSEC_HOOK_RETURN_AGAIN;
            }
            /* Nothing holds this version where it can be reached: no peer was
             * even a candidate, and the host copy is not it either. Waiting
             * would wait forever and reading it would compute on the wrong
             * bytes, so say so instead of doing either silently. */
            char task_name[MAX_TASK_STRLEN];
            parsec_fatal("GPU[%d:%s]: no source for v%d of data %p [key %x] on flow %s of %s:"
                         " the host copy is v%d, coherency %d, transfer status %d, %s"
                         " -- the value is only on an accelerator this device cannot read",
                         gpu_device->super.device_index, gpu_device->super.name,
                         task_data->data_in->version, original, original->key,
                         flow->name, parsec_task_snprintf(task_name, MAX_TASK_STRLEN, gpu_task->ec),
                         (NULL == cpu_copy) ? -1 : (int)cpu_copy->version,
                         (NULL == cpu_copy) ? -1 : (int)cpu_copy->coherency_state,
                         (NULL == cpu_copy) ? -1 : (int)cpu_copy->data_transfer_status,
                         (NULL == cpu_copy) ? "absent" :
                             ((NULL == cpu_copy->device_private) ? "unallocated" : "allocated"));
        }

        /** TODO: when considering RW accesses, don't forget to chop gpu_elem
         *        from its queue... */
        candidate = cpu_copy;
        candidate_dev = (parsec_device_gpu_module_t*)parsec_mca_device_get( candidate->device_index );
    }

 src_selected:
    /* Acquire the source before changing ownership/coherency on the
     * destination, so that any retry or deferral happens before those states
     * move. Whoever holds the value the task is about to read has to know that
     * it is being read, on the host as much as on an accelerator: the host
     * mirror cannot be reclaimed behind our back, but it can be overwritten by
     * a write-back coming down while the transfer is in flight.
     */
    if( !source_acquired && (PARSEC_FLOW_ACCESS_READ & type) ) {
        if( PARSEC_DEV_IS_GPU(candidate_dev->super.type) ) {
            if( !parsec_gpu_data_copy_acquire_reader(candidate, original, task_data->data_in->version) ) {
                PARSEC_DEBUG_VERBOSE(10, parsec_gpu_output_stream,
                                     "GPU[%d:%s]:\tCould not acquire GPU source copy %p [ref_count %d, key %x] on device %d; retry later",
                                     gpu_device->super.device_index, gpu_device->super.name,
                                     candidate, candidate->super.super.obj_reference_count,
                                     original->key, candidate_dev->super.device_index);
                parsec_atomic_unlock( &original->lock );
                return PARSEC_HOOK_RETURN_NEXT;
            }
        } else {
            /* Taken the same way it is given back, through the host side of
             * the pin, so the two stay a pair. This thread manages the device
             * and is the one that ends the write-backs it runs, so it asks
             * without waiting and comes back later instead: waiting here, on
             * a mirror a write-back of ours is overwriting, holding the lock
             * of the data it belongs to, would wait on itself.
             */
            if( !parsec_device_data_copy_try_pin_reader(candidate) ) {
                PARSEC_DEBUG_VERBOSE(10, parsec_gpu_output_stream,
                                     "GPU[%d:%s]:\tHost copy %p [ref_count %d, key %x] is being written back; retry later",
                                     gpu_device->super.device_index, gpu_device->super.name,
                                     candidate, candidate->super.super.obj_reference_count, original->key);
                parsec_atomic_unlock( &original->lock );
                return PARSEC_HOOK_RETURN_NEXT;
            }
        }
        source_acquired = 1;
    }

#if defined(PARSEC_DEBUG_NOISIER)
    parsec_device_gpu_copy_snapshot_t snapshot;
    int new_data_shortcut = 0;
    if( parsec_device_audit_stage_in ) {
        parsec_device_gpu_snapshot_copies(original, &snapshot);
    }
#endif  /* defined(PARSEC_DEBUG_NOISIER) */

    transfer_from = parsec_data_start_transfer_ownership_to_copy(original, gpu_device->super.device_index, (uint8_t)type);

    /* If data is from NEW (it doesn't have a source_repo_entry and is not a direct data collection reference),
     * and nobody has touched it yet, then we don't need to pull it in, we have created it already, that's enough.
     * Skip the transfer only when the source holds no value at all, see
     * parsec_device_data_is_untouched_new(). */
    if( !refilled_copy && parsec_device_data_is_untouched_new(task_data) ) {
        transfer_from = -1;
#if defined(PARSEC_DEBUG_NOISIER)
        new_data_shortcut = 1;
#endif  /* defined(PARSEC_DEBUG_NOISIER) */
    }

    /* Update the transferred required_data_in size */
    gpu_device->super.required_data_in += original->span;

    if( -1 == transfer_from ) {  /* Do not need to be transferred */
        /* No transfer completion callback will run on the source in this path,
         * so release the temporary source reader immediately.
         */
        if( source_acquired ) {
            parsec_device_release_transfer_source(gpu_device, candidate);
        }
        gpu_elem->data_transfer_status = PARSEC_DATA_STATUS_COMPLETE_TRANSFER;

        parsec_data_end_transfer_ownership_to_copy(original, gpu_device->super.device_index, (uint8_t)type);

        if( (PARSEC_FLOW_ACCESS_WRITE & type) && (gpu_task->task_type != PARSEC_GPU_TASK_TYPE_PREFETCH) ) {
            gpu_elem->version = candidate->version + 1;
        }

        PARSEC_DEBUG_VERBOSE(10, parsec_gpu_output_stream,
                             "GPU[%d:%s]:\t\tNO Move for data copy %p v%d [ref_count %d, key %x]",
                             gpu_device->super.device_index, gpu_device->super.name,
                             gpu_elem, gpu_elem->version, gpu_elem->super.super.obj_reference_count, original->key);
#if defined(PARSEC_DEBUG_NOISIER)
        if( parsec_device_audit_stage_in ) {
            /* Nothing moves, so what the task reads is the copy already sitting
             * on this device, not the source that was selected above. */
            parsec_device_gpu_audit_source(gpu_device, flow, gpu_task, original, &snapshot,
                                           task_data->data_in, gpu_elem,
                                           new_data_shortcut ? "NOMOVE-NEW" : "NOMOVE");
        }
#endif  /* defined(PARSEC_DEBUG_NOISIER) */
        parsec_atomic_unlock( &original->lock );
        /* TODO: data keeps the same coherence flags as before */
        return PARSEC_HOOK_RETURN_DONE;
    }

    PARSEC_DEBUG_VERBOSE(10, parsec_gpu_output_stream,
                         "GPU[%d:%s]:\t\tMove %s data copy %p [ref_count %d, key %x] of %zu bytes\t(src dev: %d, v:%d, ptr:%p, copy:%p [ref_count %d, under_transfer: %d, coherency_state: %d] / dst dev: %d, v:%d, ptr:%p)",
                         gpu_device->super.device_index, gpu_device->super.name,
                         PARSEC_DEV_IS_GPU(candidate_dev->super.type) ? "D2D": "H2D",
                         gpu_elem, gpu_elem->super.super.obj_reference_count, original->key, span,
                         candidate_dev->super.device_index, candidate->version, (void*)candidate->device_private,
                         candidate, candidate->super.super.obj_reference_count, candidate->data_transfer_status, candidate->coherency_state,
                         gpu_device->super.device_index, gpu_elem->version, (void*)gpu_elem->device_private);

#if defined(PARSEC_PROF_TRACE)
    if( gpu_stream->prof_event_track_enable  ) {
        parsec_profile_data_collection_info_t info;

        if( NULL != original->dc ) {
            info.desc    = original->dc;
            info.data_id = original->key;
        } else {
            assert( PARSEC_GPU_TASK_TYPE_PREFETCH != gpu_task->task_type );
            info.desc    = (parsec_dc_t*)original;
            info.data_id = -1;
        }
        gpu_task->prof_stage_key_end = -1;

        if( PARSEC_GPU_TASK_TYPE_PREFETCH == gpu_task->task_type && (gpu_device->trackable_events & PARSEC_PROFILE_GPU_TRACK_PREFETCH) ) {
            gpu_task->prof_stage_key_end = parsec_gpu_prefetch_key_end;
            gpu_task->prof_event_id = (int64_t)gpu_elem->device_private;
            gpu_task->prof_stage_object_id = gpu_device->super.device_index;
            PARSEC_PROFILING_TRACE(gpu_stream->profiling,
                                   parsec_gpu_prefetch_key_start,
                                   gpu_task->prof_event_id,
                                   gpu_task->prof_stage_object_id,
                                   &info);
        }
        if(PARSEC_GPU_TASK_TYPE_PREFETCH != gpu_task->task_type && (gpu_device->trackable_events & PARSEC_PROFILE_GPU_TRACK_DATA_IN) ) {
            PARSEC_PROFILING_TRACE(gpu_stream->profiling,
                                   parsec_gpu_movein_key_start,
                                   (int64_t)gpu_elem->device_private,
                                   gpu_device->super.device_index,
                                   &info);
        }
        if(gpu_device->trackable_events & PARSEC_PROFILE_GPU_TRACK_MEM_USE) {
            parsec_device_gpu_memory_prof_info_t _info;
            _info.size = (uint64_t)span;
            _info.data_key = gpu_elem->original->key;
            _info.dc_id = (uint64_t)(gpu_elem->original->dc);
            parsec_profiling_trace_flags(gpu_stream->profiling,
                                         parsec_gpu_use_memory_key_start, (uint64_t)
                                         gpu_elem->device_private,
                                         gpu_device->super.device_index, &_info,
                                         PARSEC_PROFILING_EVENT_HAS_INFO);
        }
    }
#endif
    gpu_task->flow_info[flow->flow_index].source = candidate;  /* save the candidate for release on transfer completion */
    /* Mark this flow as needing a transfer from the source device; the caller issues
     * the actual gpu_task->stage_in call once, covering every flow marked this way.
     * If that combined call ultimately fails, the caller is responsible for giving
     * back whatever was taken on the source above (source_acquired) -- see
     * parsec_device_kernel_push_release_readers_on_failure().
     */
    assert(flow->flow_index < (sizeof(*transfer_mask)*8));
    *transfer_mask |= (1U << flow->flow_index);
    assert(candidate_dev->super.device_index < gpu_device->super.data_in_array_size);
    gpu_device->super.data_in_from_device[candidate_dev->super.device_index] += span;
    if( PARSEC_GPU_TASK_TYPE_KERNEL == gpu_task->task_type )
        gpu_device->super.nb_data_faults += span;

    /* We assign the version of the data preemptively (i.e. before the task is executing)
     * For read-only data, the GPU copy will get the same version as the source
     * For write-only or read-write data, we increment the version number.
     * The copy is still invalid & marked to be under transfer until the transfer_ownership is ended */
    assert((gpu_elem->version != candidate->version) || (gpu_elem->data_transfer_status == PARSEC_DATA_STATUS_NOT_TRANSFER));
    if( (PARSEC_FLOW_ACCESS_WRITE & type) && (gpu_task->task_type != PARSEC_GPU_TASK_TYPE_PREFETCH) )
        gpu_elem->version = candidate->version + 1;
    else
        gpu_elem->version = candidate->version;
    gpu_elem->data_transfer_status = PARSEC_DATA_STATUS_UNDER_TRANSFER;
#if defined(PARSEC_DEBUG_NOISIER)
    if( parsec_device_audit_stage_in ) {
        parsec_device_gpu_audit_source(gpu_device, flow, gpu_task, original, &snapshot,
                                       task_data->data_in, candidate,
                                       PARSEC_DEV_IS_GPU(candidate_dev->super.type) ? "D2D" : "H2D");
    }
#endif  /* defined(PARSEC_DEBUG_NOISIER) */
    PARSEC_DEBUG_VERBOSE(10, parsec_gpu_output_stream,
                         "GPU[%d:%s]: GPU copy %p [ref_count %d] gets the version %d from copy %p version %d [ref_count %d]",
                         gpu_device->super.device_index, gpu_device->super.name,
                         gpu_elem, gpu_elem->super.super.obj_reference_count, gpu_elem->version, candidate, candidate->version, candidate->super.super.obj_reference_count);

    parsec_atomic_unlock( &original->lock );
    return 1;  /* positive returns have special meaning and are used for optimizations */
}

static inline int
parsec_gpu_task_is_singleton(parsec_gpu_task_t *task)
{
    parsec_list_item_t *item = &task->list_item;

#if defined(PARSEC_DEBUG_PARANOID)
    if( ((parsec_list_item_t *)(void *)0xdeadbeefL == item->list_next) ||
        ((parsec_list_item_t *)(void *)0xdeadbeefL == item->list_prev) ) {
        return 0;
    }
#endif
    return (item->list_next == item) && (item->list_prev == item);
}

/* Merge a singleton or task ring into one of the pending queues of a stream
 * using the stream's ordering policy. The generic list sorter needs an integer
 * embedded in every list item, so refresh the wrapper priority snapshots before
 * the merge instead of incorrectly applying parsec_task_t's priority offset to
 * parsec_gpu_task_t.
 */
static inline void
parsec_gpu_queue_chain_pending(parsec_list_t *queue,
                               parsec_list_item_t *ring)
{
#if PARSEC_GPU_USE_PRIORITIES
    parsec_gpu_task_t *task = (parsec_gpu_task_t *)ring;
    parsec_gpu_task_t *current = task;

    do {
        assert(NULL != current->ec);
        current->priority = current->ec->priority;
        current = (parsec_gpu_task_t *)current->list_item.list_next;
    } while( current != task );

    parsec_list_nolock_chain_sorted(queue, ring,
                                    offsetof(parsec_gpu_task_t, priority));
#else
    parsec_list_nolock_chain_back(queue, ring);
#endif
}

static inline int
parsec_gpu_task_selected_chore_allows_batch(parsec_task_t *task,
                                            parsec_device_module_t *device);

/* Returns 1 if the selected incarnation of @p task can be batched on the device
 * the task was scheduled on.
 */
static inline int
parsec_gpu_task_is_batchable(parsec_gpu_task_t *task)
{
    parsec_task_t *ec = task->ec;

    return (NULL != ec) && (NULL != ec->selected_device) &&
           parsec_mca_device_type_supports_batch(ec->selected_device->type) &&
           parsec_gpu_task_selected_chore_allows_batch(ec, ec->selected_device);
}

/* Merge a singleton or task ring into a stream using the stream's ordering
 * policy. Execution streams keep their batchable tasks in fifo_batch, apart
 * from the other tasks (see parsec_gpu_stream_grab()).
 */
static inline void
parsec_gpu_stream_chain_pending(parsec_gpu_exec_stream_t *stream,
                                parsec_list_item_t *ring)
{
    parsec_list_item_t *batchable = NULL, *others = NULL, *item, *next;

    if( NULL == stream->fifo_batch ) {
        parsec_gpu_queue_chain_pending(stream->fifo_pending, ring);
        return;
    }
    for( item = ring; NULL != item; item = next ) {
        next = parsec_list_item_ring_chop(item);
        PARSEC_LIST_ITEM_SINGLETON(item);
        if( parsec_gpu_task_is_batchable((parsec_gpu_task_t *)item) ) {
            batchable = (NULL == batchable) ? item : parsec_list_item_ring_push(batchable, item);
        } else {
            others = (NULL == others) ? item : parsec_list_item_ring_push(others, item);
        }
    }
    if( NULL != batchable ) {
        parsec_gpu_queue_chain_pending(stream->fifo_batch, batchable);
    }
    if( NULL != others ) {
        parsec_gpu_queue_chain_pending(stream->fifo_pending, others);
    }
}

/* Returns true if the batchable tasks pending on the execution stream @p stream
 * are held back because the stream still has work in flight. They could not
 * start before that work completed anyway, and delaying their submission lets
 * the submit function batch them with the tasks arriving in the meantime.
 * A ring parked behind its event with AGAIN does not count: it records a new
 * event every time it is continued, so it would hold the delay for as long as
 * its hook keeps returning AGAIN, and that hook may well be waiting for one of
 * the tasks the delay holds back.
 */
static inline int
parsec_gpu_stream_delays_batch(parsec_gpu_exec_stream_t *stream)
{
    if( !parsec_gpu_exec_delay_batch ) {
        return 0;
    }
    for( int32_t i = 0, slot = stream->end; i < stream->max_events; i++ ) {
        parsec_gpu_task_t *task = stream->tasks[slot];
        if( NULL == task ) {
            break;
        }
        if( PARSEC_HOOK_RETURN_AGAIN != task->last_status ) {
            return 1;
        }
        slot = (slot + 1) % stream->max_events;
    }
    return 0;
}

/* Extract the next task to submit from the pending queues of @p stream. On an
 * execution stream, the task with the highest priority (the oldest one in case
 * of a tie) of the tasks at the front of the two queues is selected. Unless
 * PARSEC_GPU_USE_PRIORITIES is set, the queues are FIFOs and their fronts are
 * their oldest tasks: the priorities only arbitrate between the two queues,
 * which mostly receive tasks in the priority order the device queue hands them
 * out in. If the selected task is batchable but
 * batchable tasks are delayed (see parsec_gpu_stream_delays_batch()), nothing is
 * submitted: tasks with a lower priority wait as well, otherwise they would
 * keep the stream busy and delay the batch further.
 */
static inline parsec_gpu_task_t *
parsec_gpu_stream_grab(parsec_gpu_exec_stream_t *stream)
{
    parsec_list_t *queue = stream->fifo_pending;
    parsec_gpu_task_t *task = NULL, *batch_task;

    if( (NULL != stream->fifo_batch) && !parsec_list_nolock_is_empty(stream->fifo_batch) ) {
        batch_task = (parsec_gpu_task_t *)PARSEC_LIST_ITERATOR_FIRST(stream->fifo_batch);
        if( !parsec_list_nolock_is_empty(stream->fifo_pending) ) {
            task = (parsec_gpu_task_t *)PARSEC_LIST_ITERATOR_FIRST(stream->fifo_pending);
        }
        if( (NULL == task) ||
            (batch_task->priority > task->priority) ||
            ((batch_task->priority == task->priority) && (batch_task->heap_seq < task->heap_seq)) ) {
            if( parsec_gpu_stream_delays_batch(stream) ) {
                return NULL;
            }
            queue = stream->fifo_batch;
        }
    }
    return (parsec_gpu_task_t *)parsec_list_nolock_pop_front(queue);
}

/* If the execution stream @p stream is idle and has nothing pending, take over
 * a batchable task delayed on another execution stream, so that it does not
 * wait for that stream to drain. Once submitted, the task can collect the other
 * delayed tasks into its batch (see parsec_gpu_task_collect_batch()).
 *
 * The two streams are busy in different senses. The requester must have no
 * ring at all in flight, AGAIN continuations included, so that the task finds
 * a free event slot and is submitted on this visit. A victim is only relieved
 * if parsec_gpu_stream_delays_batch() holds its batchable tasks back: a stream
 * whose rings in flight are all AGAIN continuations does not delay, and submits
 * its batchable tasks itself on its next visit.
 */
static void
parsec_gpu_stream_take_delayed(parsec_device_gpu_module_t *gpu_device,
                               parsec_gpu_exec_stream_t *stream)
{
    parsec_gpu_exec_stream_t *other;
    parsec_list_item_t *item;

    if( !parsec_gpu_exec_delay_batch || (NULL == stream->fifo_batch) ||
        (NULL != stream->tasks[stream->end]) ||
        !parsec_list_nolock_is_empty(stream->fifo_pending) ||
        !parsec_list_nolock_is_empty(stream->fifo_batch) ) {
        return;
    }
    for( int i = 2; i < gpu_device->num_exec_streams; i++ ) {
        other = gpu_device->exec_stream[i];
        if( (other == stream) || (NULL == other->fifo_batch) ||
            !parsec_gpu_stream_delays_batch(other) ||
            parsec_list_nolock_is_empty(other->fifo_batch) ) {
            continue;
        }
        item = parsec_list_nolock_pop_front(other->fifo_batch);
        PARSEC_LIST_ITEM_SINGLETON(item);
        parsec_list_nolock_push_back(stream->fifo_batch, item);
        return;
    }
}

static inline void
parsec_gpu_stream_push_pending(parsec_gpu_exec_stream_t *stream,
                               parsec_gpu_task_t *task)
{
    /* Singleton and batched tasks must obey the same stream policy; otherwise
     * appending a successful batch can invalidate a priority-sorted FIFO.
     */
    parsec_gpu_stream_chain_pending(stream, &task->list_item);
}

/* NEXT applies to the selected head rather than its tentatively collected
 * followers. Merge those followers back under one lock using the stream's
 * insertion policy, then leave the head as a singleton for normal NEXT handling.
 */
static inline void
parsec_gpu_stream_rollback_batch(parsec_gpu_exec_stream_t *stream,
                                 parsec_gpu_task_t *batch_head)
{
    parsec_list_item_t *ring;

    ring = parsec_list_item_ring_chop(&batch_head->list_item);
    PARSEC_LIST_ITEM_SINGLETON(&batch_head->list_item);
    if( NULL != ring ) {
        parsec_gpu_stream_chain_pending(stream, ring);
    }
}

#if defined(PARSEC_PROF_TRACE)
/* Return whether any member owns an open logical GPU execution interval. The
 * state lives on each wrapper so it follows followers that are manually
 * detached and returned to runtime scheduling.
 */
static inline int
parsec_gpu_profile_exec_ring_is_open(parsec_gpu_task_t *ring)
{
    _LIST_ITEM_ITERATOR(&ring->list_item, &ring->list_item, item, {
        parsec_gpu_task_t *task = (parsec_gpu_task_t *)item;

        if( PARSEC_GPU_TASK_PROF_EXEC_OPEN == task->prof_exec_state ) {
            return 1;
        }
    });
    return 0;
}

/* Start each logical task at its first committed GPU submission. The user hook
 * has returned at this point, so the runtime can see the complete finalized
 * ring. Members already opened by an earlier AGAIN continuation are skipped.
 */
static inline void
parsec_gpu_profile_exec_ring_start(parsec_gpu_exec_stream_t *stream,
                                   parsec_gpu_task_t *ring)
{
    parsec_gpu_task_t *task;
    parsec_task_t *ec;
    const parsec_task_class_t *tc;
    int key_start, key_end;

    if( !stream->prof_event_track_enable || !parsec_profile_enabled ) {
        return;
    }
    _LIST_ITEM_ITERATOR(&ring->list_item, &ring->list_item, item, {
        task = (parsec_gpu_task_t *)item;
        ec = task->ec;
        tc = ec->task_class;

        if( (PARSEC_GPU_TASK_PROF_EXEC_PENDING == task->prof_exec_state) &&
            (NULL != ec->taskpool->profiling_array) ) {
            key_start = PARSEC_PROF_FUNC_KEY_START(ec->taskpool, tc->task_class_id);
            key_end = PARSEC_PROF_FUNC_KEY_END(ec->taskpool, tc->task_class_id);
            if( (key_start >= 2) && (key_end >= 2) ) {
                task->prof_event_id = tc->key_functions->key_hash(
                    tc->make_key(ec->taskpool, ec->locals), NULL);
                PARSEC_PROFILING_TRACE_INFO_FN(stream->profiling, key_start,
                                               task->prof_event_id,
                                               ec->taskpool->taskpool_id,
                                               tc->profile_info, (void *)ec);
                task->prof_exec_state = PARSEC_GPU_TASK_PROF_EXEC_OPEN;
            }
        }
    });
}

/* Close every open logical execution interval in a ring exactly once. This is
 * called only for final completion or a terminal ownership transfer, never for
 * an intermediate AGAIN event.
 */
static inline int
parsec_gpu_profile_exec_ring_end(parsec_gpu_exec_stream_t *stream,
                                 parsec_gpu_task_t *ring)
{
    parsec_gpu_task_t *task = ring;
    parsec_task_t *ec;
    const parsec_task_class_t *tc;
    int key_end;
    int found = 0;

    do {
        if( PARSEC_GPU_TASK_PROF_EXEC_OPEN == task->prof_exec_state ) {
            found = 1;
            if( stream->prof_event_track_enable ) {
                ec = task->ec;
                tc = ec->task_class;
                key_end = PARSEC_PROF_FUNC_KEY_END(ec->taskpool,
                                                   tc->task_class_id);
                PARSEC_PROFILING_TRACE(stream->profiling, key_end,
                                       task->prof_event_id,
                                       ec->taskpool->taskpool_id, NULL);
            }
            task->prof_exec_state = PARSEC_GPU_TASK_PROF_EXEC_PENDING;
        }
        task = (parsec_gpu_task_t *)task->list_item.list_next;
    } while( task != ring );
    return found;
}

/* Complete the profiling interval associated with one recorded stream event.
 * Transfer stages use the legacy head-only key. Execution batches instead
 * close every logical member, except when AGAIN retains the interval.
 */
static inline void
parsec_gpu_profile_event_complete(parsec_gpu_exec_stream_t *stream,
                                  parsec_gpu_task_t *ring,
                                  int keep_exec_open)
{
    if( keep_exec_open && parsec_gpu_profile_exec_ring_is_open(ring) ) {
        return;
    }
    if( !keep_exec_open &&
        parsec_gpu_profile_exec_ring_end(stream, ring) ) {
        return;
    }
    if( stream->prof_event_track_enable &&
        (ring->prof_stage_key_end != -1) ) {
        PARSEC_PROFILING_TRACE(stream->profiling, ring->prof_stage_key_end,
                               ring->prof_event_id,
                               ring->prof_stage_object_id, NULL);
    }
}
#endif /* defined(PARSEC_PROF_TRACE) */

/* Release every wrapper in a task ring and return the number released. ASYNC
 * transfers ownership of each underlying execution context to the submit hook,
 * but the GPU engine remains responsible for returning all device wrappers to
 * their allocator and removing each one from the manager's outstanding count.
 */
static int
parsec_gpu_task_ring_release(parsec_gpu_task_t *ring)
{
    int count = 0;

    while( NULL != ring ) {
        parsec_gpu_task_t *task = ring;

        ring = (parsec_gpu_task_t *)parsec_list_item_ring_chop(&task->list_item);
        PARSEC_LIST_ITEM_SINGLETON(&task->list_item);
        /* the allocator of the wrapper decides how it is disposed of */
        PARSEC_OBJ_RELEASE(task);
        count++;
    }
    return count;
}

/* Record an event on a stream and wait for everything already queued on it to
 * finish. Waiting here makes the manager wait for every unrelated transfer
 * queued ahead of the one it cares about, so it belongs only where there is no
 * pipeline left to keep busy: a device on its way out. The runtime currently
 * treats that as fatal; draining the rest of the device is a separate recovery
 * problem.
 *
 * Returns PARSEC_SUCCESS once the stream has drained. Otherwise the event
 * could not be recorded or queried, nothing is known about the work still
 * queued on the stream, and PARSEC_HOOK_RETURN_ERROR is returned.
 */
static int
parsec_gpu_stream_quiesce_after_failure(parsec_device_gpu_module_t *gpu_device,
                            parsec_gpu_exec_stream_t *stream)
{
    struct timespec delay = { .tv_sec = 0, .tv_nsec = 100 };
    int rc;

    rc = gpu_device->event_record(gpu_device, stream, stream->start);
    if( PARSEC_SUCCESS != rc ) {
        return PARSEC_HOOK_RETURN_ERROR;
    }

    do {
        rc = gpu_device->event_query(gpu_device, stream, stream->start);
        if( 0 == rc ) {
            nanosleep(&delay, NULL);
        }
    } while( 0 == rc );

    return (1 == rc) ? PARSEC_SUCCESS : PARSEC_HOOK_RETURN_ERROR;
}

static inline int
parsec_gpu_task_selected_chore_allows_batch(parsec_task_t *task,
                                            parsec_device_module_t *device)
{
    const __parsec_chore_t *chore;

    if( (NULL == task) ||
        (NULL == task->task_class) ||
        (NULL == device) ||
        (task->selected_device != device) ||
        (task->selected_chore < 0) ) {
        return 0;
    }

    chore = &task->task_class->incarnations[task->selected_chore];
    return (PARSEC_DEV_NONE != (chore->type & PARSEC_DEV_ANY_TYPE)) &&
           (0 != (chore->type & device->type)) &&
           (0 != (chore->type & PARSEC_DEV_CHORE_ALLOW_BATCH));
}

/* Move the tasks of @p queue accepted by @p callback into the ring of
 * @p batch_head, and account for them in *nb_tasks. Returns 0 once the queue has
 * been scanned, 1 if the callback stopped the collection, and
 * PARSEC_HOOK_RETURN_ERROR if the callback returned an invalid action, in which
 * case *nb_tasks still accounts for the tasks accepted before.
 */
static int
parsec_gpu_task_collect_batch_from(parsec_list_t *queue,
                                   parsec_device_module_t *device,
                                   parsec_gpu_task_t *batch_head,
                                   parsec_gpu_task_batch_cb_t callback,
                                   void *callback_data,
                                   int *nb_tasks)
{
    parsec_list_item_t *item, *next;
    int rc;

    /* The collector deliberately has no scan bound. Submit-hook policy decides
     * when enough work has been considered and returns STOP at that candidate.
     */
    for(item = (parsec_list_item_t *)queue->ghost_element.list_next;
        item != &queue->ghost_element;
        item = next) {
        parsec_gpu_task_t *candidate = (parsec_gpu_task_t *)item;
        parsec_task_t *candidate_task = candidate->ec;

        next = (parsec_list_item_t *)item->list_next;
        if( !parsec_gpu_task_selected_chore_allows_batch(candidate_task, device) ) {
            continue;
        }
        rc = callback(candidate, batch_head, callback_data);
        if( PARSEC_GPU_TASK_BATCH_STOP == rc ) {
            return 1;
        }
        if( PARSEC_GPU_TASK_BATCH_ACCEPT == rc ) {
            (void)parsec_list_nolock_remove(queue, item);
            (void)parsec_list_item_ring_push(&batch_head->list_item, item);
            (*nb_tasks)++;
            continue;
        }
        if( PARSEC_GPU_TASK_BATCH_REJECT != rc ) {
            return PARSEC_HOOK_RETURN_ERROR;
        }
    }
    return 0;
}

int
parsec_gpu_task_collect_batch(parsec_gpu_exec_stream_t *gpu_stream,
                              parsec_gpu_task_t *batch_head,
                              parsec_gpu_task_batch_cb_t callback,
                              void *callback_data)
{
    parsec_device_gpu_module_t *gpu_device;
    parsec_task_t *head_task;
    parsec_device_module_t *device;
    int i, first = -1, nb_exec_streams, nb_tasks = 0;
    int rc;

    assert(NULL != gpu_stream);
    assert(NULL != batch_head);
    assert(NULL != callback);

    /* A batched AGAIN continuation already owns a committed ring. Let hooks
     * call the collector on every coroutine resume without detaching followers
     * or collecting unrelated pending tasks into the in-flight batch.
     */
    if( !parsec_gpu_task_is_singleton(batch_head) ) {
        parsec_gpu_task_t *current =
            (parsec_gpu_task_t *)batch_head->list_item.list_next;

        while( current != batch_head ) {
            nb_tasks++;
            current = (parsec_gpu_task_t *)current->list_item.list_next;
        }
        return nb_tasks;
    }

    parsec_list_item_singleton(&batch_head->list_item);

    head_task = batch_head->ec;
    if( (NULL == head_task) || (NULL == head_task->selected_device) ) {
        return nb_tasks;
    }
    device = head_task->selected_device;
    if( !parsec_mca_device_type_supports_batch(device->type) ||
        !parsec_gpu_task_selected_chore_allows_batch(head_task, device) ) {
        return nb_tasks;
    }

    assert(NULL != gpu_stream->fifo_pending);

    /* Start with the tasks pending on the calling stream. Execution streams keep
     * their batchable tasks in fifo_batch, the other streams in fifo_pending.
     */
    if( NULL != gpu_stream->fifo_batch ) {
        rc = parsec_gpu_task_collect_batch_from(gpu_stream->fifo_batch, device, batch_head,
                                                callback, callback_data, &nb_tasks);
        if( 0 != rc ) {
            return (rc < 0) ? rc : nb_tasks;
        }
    }
    rc = parsec_gpu_task_collect_batch_from(gpu_stream->fifo_pending, device, batch_head,
                                            callback, callback_data, &nb_tasks);
    if( 0 != rc ) {
        return (rc < 0) ? rc : nb_tasks;
    }

    /* Then take the batchable tasks of the other execution streams of the device:
     * tasks pending on an execution stream are done with the stage in, so they can
     * execute on any of them. The pending queues of all streams are only accessed
     * by the thread managing the device.
     */
    gpu_device = (parsec_device_gpu_module_t *)device;
    nb_exec_streams = gpu_device->num_exec_streams - 2;
    for( i = 0; i < nb_exec_streams; i++ ) {
        if( gpu_device->exec_stream[2 + i] == gpu_stream ) {
            first = i;
            break;
        }
    }
    if( first < 0 ) {
        return nb_tasks;  /* not called from an execution stream */
    }
    for( i = 1; i < nb_exec_streams; i++ ) {
        parsec_gpu_exec_stream_t *stream = gpu_device->exec_stream[2 + (first + i) % nb_exec_streams];
        if( NULL == stream->fifo_batch ) continue;
        rc = parsec_gpu_task_collect_batch_from(stream->fifo_batch, device, batch_head,
                                                callback, callback_data, &nb_tasks);
        if( 0 != rc ) {
            return (rc < 0) ? rc : nb_tasks;
        }
    }

    return nb_tasks;
}

int
parsec_gpu_task_split_batch(parsec_gpu_exec_stream_t *gpu_stream,
                            parsec_gpu_task_t *batch_head,
                            parsec_gpu_task_split_cb_t callback,
                            void *callback_data)
{
    parsec_gpu_task_t *member, *next;
    parsec_list_item_t *returned = NULL;
    int nb_tasks = 0;
    int rc = PARSEC_GPU_TASK_SPLIT_KEEP;

    assert(NULL != gpu_stream);
    assert(NULL != batch_head);
    assert(NULL != callback);

    if( parsec_gpu_task_is_singleton(batch_head) ) {
        return nb_tasks;
    }

    member = (parsec_gpu_task_t *)batch_head->list_item.list_next;
    while( member != batch_head ) {
        /* Detaching rewrites the member's own links, so read the successor
         * while the ring is still intact.
         */
        next = (parsec_gpu_task_t *)member->list_item.list_next;

        rc = callback(member, batch_head, callback_data);
        if( PARSEC_GPU_TASK_SPLIT_STOP == rc ) {
            break;
        }
        if( PARSEC_GPU_TASK_SPLIT_RETURN == rc ) {
            (void)parsec_list_item_ring_chop(&member->list_item);
            PARSEC_LIST_ITEM_SINGLETON(&member->list_item);
            if( NULL == returned ) {
                returned = &member->list_item;
            } else {
                (void)parsec_list_item_ring_push(returned, &member->list_item);
            }
            nb_tasks++;
        } else if( PARSEC_GPU_TASK_SPLIT_KEEP != rc ) {
            break;
        }
        member = next;
    }

    /* Merge once, after the walk: a priority-sorted FIFO costs a scan per
     * insertion, and the members are not reachable from anywhere until this
     * runs. That also covers the malformed-result exit below, so a buggy
     * callback cannot strand the members it already declined.
     */
    if( NULL != returned ) {
        parsec_gpu_stream_chain_pending(gpu_stream, returned);
    }

    if( (PARSEC_GPU_TASK_SPLIT_KEEP != rc) &&
        (PARSEC_GPU_TASK_SPLIT_RETURN != rc) &&
        (PARSEC_GPU_TASK_SPLIT_STOP != rc) ) {
        return PARSEC_HOOK_RETURN_ERROR;
    }
    return nb_tasks;
}

static parsec_flow_t parsec_device_d2d_complete_flow = {
    .name = "D2D FLOW",
    .flow_flags = PARSEC_FLOW_ACCESS_READ,
    .flow_index = 0,
};

static parsec_task_class_t parsec_device_d2d_complete_tc = {
    .name = "D2D TRANSFER COMPLETE",
    .flags = 0,
    .task_class_id = 0,
    .nb_flows = 1,
    .nb_parameters = 0,
    .nb_locals = 0,
    .dependencies_goal = 0,
    .params = { NULL, },
    .in = { &parsec_device_d2d_complete_flow, NULL },
    .out = { NULL, },
    .priority = NULL,
    .properties = NULL,
    .initial_data = NULL,
    .final_data = NULL,
    .data_affinity = NULL,
    .key_functions = NULL,
    .make_key = NULL,
    .get_datatype = NULL,
    .prepare_input = NULL,
    .incarnations = NULL,
    .prepare_output = NULL,
    .find_deps = NULL,
    .iterate_successors = NULL,
    .iterate_predecessors = NULL,
    .release_deps = NULL,
    .complete_execution = NULL,
    .new_task = NULL,
    .release_task = NULL,
    .fini = NULL
};

static void
parsec_device_send_transfercomplete_cmd_to_device(parsec_data_copy_t *copy,
                                                  parsec_device_module_t *current_dev,
                                                  parsec_device_module_t *dst_dev)
{
    parsec_gpu_task_t *gpu_task = (parsec_gpu_task_t *)PARSEC_OBJ_NEW(parsec_gpu_dsl_task_t);
    gpu_task->task_type = PARSEC_GPU_TASK_TYPE_D2D_COMPLETE;
    gpu_task->ec = calloc(1, sizeof(parsec_task_t));
    PARSEC_OBJ_CONSTRUCT(gpu_task->ec, parsec_task_t);
    gpu_task->ec->task_class = &parsec_device_d2d_complete_tc;
    gpu_task->ec->priority = INT32_MAX; /* This task should be executed as soon as possible */
    /* The pending heap compares gpu_task->priority, not gpu_task->ec->priority: priority
     * inheritance from ec normally happens in parsec_device_kernel_scheduler(), which this
     * direct-enqueue path bypasses. Set it explicitly so this command is not starved behind
     * normal work. */
    gpu_task->priority = INT32_MAX;
    gpu_task->nb_flows = 1;
    gpu_task->flow_info[0].flow = &parsec_device_d2d_complete_flow;
    /* The sender holds a reader of the copy, and parsec_data_release_copies()
     * does not detach a copy on an accelerator that is read, so the copy is
     * still attached to its data. A copy that never was has no span to report. */
    parsec_data_t *original = copy->original;
    gpu_task->flow_info[0].flow_span = (NULL != original) ? original->span : 0;
    gpu_task->flow_info[0].source = NULL;
    gpu_task->stage_in  = parsec_default_gpu_stage_in;
    gpu_task->stage_out = parsec_default_gpu_stage_out;
    /* The sender holds a reader of the copy, so the copy is still attached to its
     * data and the data is in use. Once the sender is done it may be the last user:
     * the DSL can destroy the data, which detaches its copies, before the manager
     * gets to this command. Keep the data until then. */
    gpu_task->kept_data = copy->original;
    if( NULL != gpu_task->kept_data ) PARSEC_OBJ_RETAIN(gpu_task->kept_data);
    gpu_task->ec->data[0].data_in = copy;  /* We need to set not-null in data_in, so that the fake flow is
                                            * not ignored when popping the data from the fake task */
    gpu_task->ec->data[0].data_out = copy; /* We "free" data[i].data_out if its readers reaches 0 */
    /* This command exists to hand a reader back, so it carries one: the sender
     * keeps the copy counted until the owner acts on the command, and the pop
     * that acts on it gives that same reader back. */
    gpu_task->data_out_readers = 1;
    /* A reader asks for the memory, not for the copy that holds it. The sender
     * lets go of the copy as soon as this is queued, and on a copy the device
     * does not own that is the last reference, so hold one of our own until the
     * manager has acted. */
    PARSEC_DATA_COPY_RETAIN(copy);
    gpu_task->ec->data[0].source_repo_entry = NULL;
    gpu_task->ec->data[0].source_repo = NULL;
#if defined(PARSEC_PROF_TRACE)
    gpu_task->prof_stage_key_end = -1; /* D2D complete tasks are pure internal management, we do not trace them */
#endif
    (void)current_dev;
    /* Whoever hands a copy over does not have to manage a device: a task body
     * and the communication engine both read a copy without managing one. */
    PARSEC_DEBUG_VERBOSE(3, parsec_gpu_output_stream,
                         "%s: data copy %p [ref_count %d] D2D transfer is complete, sending order to count it "
                         "to GPU Device %d:%s",
                         (NULL == current_dev) ? "No device" : current_dev->name,
                         gpu_task->ec->data[0].data_out,
                         gpu_task->ec->data[0].data_out->super.super.obj_reference_count,
                         dst_dev->device_index, dst_dev->name);
    parsec_lifo_push( &(((parsec_device_gpu_module_t*)dst_dev)->pending), (parsec_list_item_t*)gpu_task );
}

void
parsec_device_send_release_copy_cmd_to_device(parsec_data_copy_t *copy,
                                              parsec_device_gpu_module_t *owner)
{
    parsec_gpu_task_t *gpu_task = (parsec_gpu_task_t *)PARSEC_OBJ_NEW(parsec_gpu_dsl_task_t);
    gpu_task->task_type = PARSEC_GPU_TASK_TYPE_RELEASE_COPY;
    gpu_task->ec = calloc(1, sizeof(parsec_task_t));
    PARSEC_OBJ_CONSTRUCT(gpu_task->ec, parsec_task_t);
    gpu_task->ec->task_class = &parsec_device_d2d_complete_tc;
    gpu_task->ec->priority = INT32_MAX;
    /* The pending heap orders on gpu_task->priority, which this direct-enqueue
     * path does not inherit from ec. */
    gpu_task->priority = INT32_MAX;
    gpu_task->nb_flows = 0;
    gpu_task->ec->data[0].data_in  = copy;
    gpu_task->ec->data[0].data_out = copy;
#if defined(PARSEC_PROF_TRACE)
    gpu_task->prof_stage_key_end = -1;  /* pure internal management, we do not trace it */
#endif
    PARSEC_DEBUG_VERBOSE(3, parsec_gpu_output_stream,
                         "GPU[%d:%s]: handing data copy %p [ref_count %d] over to its owner for disposal",
                         owner->super.device_index, owner->super.name, copy,
                         copy->super.super.obj_reference_count);
    parsec_lifo_push( &(owner->pending), (parsec_list_item_t*)gpu_task );
}

int
parsec_device_copy_needs_writeback( const parsec_device_module_t *reader, const parsec_data_copy_t *copy )
{
    if( (NULL == copy->original) || !parsec_mca_device_is_gpu(copy->device_index) ) return 0;
    if( reader->device_index == copy->device_index ) return 0;
    if( PARSEC_DEV_IS_GPU(reader->type) &&
        (((const parsec_device_gpu_module_t*)reader)->peer_access_mask & (1 << copy->device_index)) ) {
        /* An accelerator that can read the memory of the one that has the
         * value takes it from there. */
        return 0;
    }
    /* A copy the device does not manage has no way to be taken back. */
    if( 0 == (copy->flags & PARSEC_DATA_FLAG_PARSEC_OWNED) ) return 0;
    if( parsec_data_copy_is_placeholder(copy) ) return 0;
    /* A data without a host copy gets one when the value is written back. */
    return PARSEC_DATA_COHERENCY_OWNED == copy->coherency_state;
}

/* Distance from @p reader to @p copy for reading @p version: lower is closer,
 * negative (no device has a negative id) if it cannot serve it. The lock of the
 * data must be held. */
static int
parsec_device_copy_distance( const parsec_device_module_t *reader, const parsec_data_copy_t *copy, uint32_t version )
{
    if( (NULL == copy) || (NULL == copy->device_private) || (copy->version != version) ||
        (PARSEC_DATA_COHERENCY_INVALID == copy->coherency_state) ||
        (PARSEC_DATA_STATUS_UNDER_TRANSFER == copy->data_transfer_status) ) {
        return -1;
    }
    if( copy->device_index == reader->device_index ) return 0;
    if( !PARSEC_DEV_IS_GPU(reader->type) ) {
        return (0 == copy->device_index) ? 0 : -1;
    }
    if( 0 == copy->device_index ) return 2;  /* host to device */
    if( (reader->type == parsec_mca_device_get(copy->device_index)->type) &&
        (((const parsec_device_gpu_module_t*)reader)->peer_access_mask & (1 << copy->device_index)) ) {
        return 1;  /* device to device */
    }
    return -1;
}

parsec_data_copy_t *
parsec_device_closest_copy( const parsec_device_module_t *reader, parsec_data_copy_t *copy )
{
    parsec_data_t *original = copy->original;
    parsec_data_copy_t *closest = NULL;
    int closest_distance;

    if( (NULL == original) || ((uint32_t)copy->device_index >= parsec_nb_devices) ) return NULL;

    parsec_atomic_lock(&original->lock);
    /* Only a copy its data knows has siblings */
    if( original->device_copies[copy->device_index] == copy ) {
        closest_distance = parsec_device_copy_distance(reader, copy, copy->version);
        for( uint32_t device = 0; (0 != closest_distance) && (device < parsec_nb_devices); device++ ) {
            parsec_data_copy_t *candidate = original->device_copies[device];
            int distance;
            if( (candidate == copy) || (NULL == candidate) || (NULL == parsec_mca_device_get(device)) ) continue;
            distance = parsec_device_copy_distance(reader, candidate, copy->version);
            if( (distance >= 0) && ((closest_distance < 0) || (distance < closest_distance)) ) {
                closest_distance = distance;
                closest = candidate;
            }
        }
        if( NULL != closest ) PARSEC_DATA_COPY_RETAIN(closest);
    }
    parsec_atomic_unlock(&original->lock);
    return closest;
}

static parsec_task_class_t parsec_device_writeback_request_tc = {
    .name = "WRITEBACK REQUEST",
    .nb_flows = 0,
    .in = { NULL, },
    .out = { NULL, },
};

/* What a request for a write-back is made of. The task comes first, because it
 * is what the command carries around and what is freed with the command. */
typedef struct {
    parsec_task_t                 task;
    parsec_taskpool_t            *asker_taskpool;   /* of the running task that asked; the request has none */
    int                           has_host_layout;  /* @p host_layout tells how to make the host copy */
    parsec_dep_data_description_t host_layout;
} parsec_device_writeback_request_t;

/* Ask the reader of a value how it expects to find it on the host. Only a DSL
 * that tells it from the task alone can, and DTD is the one that has readers
 * the producer did not know about. */
static int
parsec_device_writeback_host_layout( parsec_execution_stream_t *es,
                                     const parsec_task_t *reader, int reader_flow,
                                     const parsec_data_t *original,
                                     parsec_dep_data_description_t *layout )
{
    uint32_t flow_mask = (1U << reader_flow) | 0x80000000U;

    if( (NULL == reader) || (PARSEC_TASKPOOL_TYPE_DTD != reader->taskpool->taskpool_type) ) return 0;
    memset(layout, 0, sizeof(*layout));
    layout->incoming_bytes = original->span;
    return PARSEC_HOOK_RETURN_NEXT == reader->task_class->get_datatype(es, reader, NULL, &flow_mask, layout);
}

int
parsec_device_request_writeback( parsec_execution_stream_t *es, parsec_data_copy_t *copy,
                                 const parsec_task_t *reader, int reader_flow )
{
    parsec_device_gpu_module_t *owner =
        (parsec_device_gpu_module_t*)parsec_mca_device_get(copy->device_index);
    parsec_device_writeback_request_t *request;
    parsec_gpu_task_t *gpu_task;
    parsec_hook_return_t rc;
    parsec_dep_data_description_t host_layout;
    int has_host_layout = 0;

    /* Whoever asks has just seen the copy hold the only current value. Another
     * request may have had it written back since. */
    if( (PARSEC_DATA_COHERENCY_OWNED != copy->coherency_state) ||
        parsec_data_copy_is_placeholder(copy) ) return PARSEC_SUCCESS;

    /* A data that never had a host copy gets one from the layout the reader
     * expects. When nobody can tell what it is, the value cannot be brought
     * back, and that is for the caller to deal with. */
    if( NULL == copy->original->device_copies[0] ) {
        has_host_layout = parsec_device_writeback_host_layout(es, reader, reader_flow,
                                                              copy->original, &host_layout);
        if( !has_host_layout ) return PARSEC_ERR_NOT_SUPPORTED;
    }

    /* One request per copy at a time: whoever is waiting for the value asks
     * again every time it is tried, and each of those would otherwise be one
     * more request for the same transfer. */
    parsec_atomic_lock(&copy->original->lock);
    if( copy->flags & PARSEC_DATA_FLAG_WRITEBACK_REQUESTED ) {
        parsec_atomic_unlock(&copy->original->lock);
        return PARSEC_SUCCESS;
    }
    copy->flags |= PARSEC_DATA_FLAG_WRITEBACK_REQUESTED;
    parsec_atomic_unlock(&copy->original->lock);

    gpu_task = (parsec_gpu_task_t *)PARSEC_OBJ_NEW(parsec_gpu_dsl_task_t);
    gpu_task->task_type = PARSEC_GPU_TASK_TYPE_WRITEBACK;
    request = (parsec_device_writeback_request_t*)calloc(1, sizeof(parsec_device_writeback_request_t));
    gpu_task->ec = &request->task;
    PARSEC_OBJ_CONSTRUCT(gpu_task->ec, parsec_task_t);
    gpu_task->ec->task_class = &parsec_device_writeback_request_tc;
    gpu_task->ec->priority = INT32_MAX;
    gpu_task->priority = INT32_MAX;
    gpu_task->nb_flows = 0;
    request->asker_taskpool = (NULL != reader) ? reader->taskpool : NULL;
    request->has_host_layout = has_host_layout;
    if( has_host_layout ) request->host_layout = host_layout;
    /* The request names the copy, and holds it until the manager is done. */
    PARSEC_DATA_COPY_RETAIN(copy);
    gpu_task->ec->data[0].data_in = copy;
#if defined(PARSEC_PROF_TRACE)
    gpu_task->prof_stage_key_end = -1;  /* pure internal management, we do not trace it */
#endif
    PARSEC_DEBUG_VERBOSE(10, parsec_gpu_output_stream,
                         "GPU[%d:%s]: asking for data copy %p [%p] to be written back to the host",
                         owner->super.device_index, owner->super.name, copy, copy->original);
    /* The scheduler either hands the request to the manager of the device, or
     * makes this thread the manager for as long as the device has work. */
    rc = parsec_device_kernel_scheduler(&owner->super, es, gpu_task);
    return (PARSEC_HOOK_RETURN_ASYNC == rc) ? PARSEC_SUCCESS : rc;
}

/* Who waits for a write-back to be done. There are few of them and they wait
 * briefly: a list under one lock does. */
typedef struct parsec_device_writeback_waiter_s {
    struct parsec_device_writeback_waiter_s *next;
    parsec_data_copy_t                      *copy;      /* held while waiting */
    parsec_device_writeback_callback_t      *callback;
    void                                    *cookie;
} parsec_device_writeback_waiter_t;

static parsec_device_writeback_waiter_t *parsec_device_writeback_waiters = NULL;
static parsec_atomic_lock_t parsec_device_writeback_waiters_lock = PARSEC_ATOMIC_UNLOCKED;

int
parsec_device_copy_out_of_reach_of_comm( const parsec_data_copy_t *copy )
{
#if defined(DISTRIBUTED)
    parsec_device_module_t *copy_device, *host_device;

    if( (NULL == copy->original) || !parsec_mca_device_is_gpu(copy->device_index) ) return 0;
    copy_device = parsec_mca_device_get(copy->device_index);
    if( (NULL == copy_device) || (0 != (parsec_comm_buffer_device_types & copy_device->type)) ) return 0;
    host_device = parsec_mca_device_get(0);
    return parsec_device_copy_needs_writeback(host_device, copy);
#else
    (void)copy;
    return 0;
#endif  /* defined(DISTRIBUTED) */
}

int
parsec_device_request_writeback_notify( parsec_execution_stream_t *es, parsec_data_copy_t *copy,
                                        const parsec_task_t *reader, int reader_flow,
                                        parsec_device_writeback_callback_t *callback, void *cookie )
{
    parsec_device_writeback_waiter_t *waiter, **link;
    int rc;

    if( !parsec_device_copy_out_of_reach_of_comm(copy) ) return 1;

    waiter = (parsec_device_writeback_waiter_t*)malloc(sizeof(*waiter));
    waiter->copy     = copy;
    waiter->callback = callback;
    waiter->cookie   = cookie;
    PARSEC_DATA_COPY_RETAIN(copy);

    /* Looked at again with the lock held: a write-back that ends between the
     * look and the wait would tell nobody that this one is waiting. The
     * completion changes the state of the copy before it looks for waiters. */
    parsec_atomic_lock(&parsec_device_writeback_waiters_lock);
    if( !parsec_device_copy_out_of_reach_of_comm(copy) ) {
        parsec_atomic_unlock(&parsec_device_writeback_waiters_lock);
        PARSEC_DATA_COPY_RELEASE(copy);
        free(waiter);
        return 1;
    }
    waiter->next = parsec_device_writeback_waiters;
    parsec_device_writeback_waiters = waiter;
    parsec_atomic_unlock(&parsec_device_writeback_waiters_lock);

    rc = parsec_device_request_writeback(es, copy, reader, reader_flow);
    if( PARSEC_SUCCESS == rc ) return 0;

    /* Nothing is coming, unless the completion has taken this waiter already */
    parsec_atomic_lock(&parsec_device_writeback_waiters_lock);
    for( link = &parsec_device_writeback_waiters; NULL != *link; link = &(*link)->next ) {
        if( *link == waiter ) {
            *link = waiter->next;
            parsec_atomic_unlock(&parsec_device_writeback_waiters_lock);
            PARSEC_DATA_COPY_RELEASE(copy);
            free(waiter);
            return rc;
        }
    }
    parsec_atomic_unlock(&parsec_device_writeback_waiters_lock);
    return 0;
}

void
parsec_device_writeback_done( parsec_data_copy_t *copy )
{
    parsec_device_writeback_waiter_t *ready = NULL, *waiter, **link;

    /* Still the only current value: this write-back was not the one that was
     * waited for, and the waiters stay. */
    if( PARSEC_DATA_COHERENCY_OWNED == copy->coherency_state ) return;

    parsec_atomic_lock(&parsec_device_writeback_waiters_lock);
    link = &parsec_device_writeback_waiters;
    while( NULL != *link ) {
        if( (*link)->copy == copy ) {
            waiter = *link;
            *link = waiter->next;
            waiter->next = ready;
            ready = waiter;
        } else {
            link = &(*link)->next;
        }
    }
    parsec_atomic_unlock(&parsec_device_writeback_waiters_lock);

    while( NULL != ready ) {
        parsec_data_copy_t *host_copy = (NULL != copy->original) ? copy->original->device_copies[0] : NULL;
        waiter = ready;
        ready = waiter->next;
        /* What waits reads the host copy next: keep it from being rewritten. */
        if( (NULL != host_copy) && !parsec_device_data_copy_pin_reader(host_copy) ) host_copy = NULL;
        waiter->callback(waiter->cookie, host_copy);
        PARSEC_DATA_COPY_RELEASE(waiter->copy);
        free(waiter);
    }
}

/**
 * Dispose of a copy handed over by parsec_device_send_release_copy_cmd_to_device.
 * This runs on the manager, so touching the device lists is safe here.
 */
static void
parsec_device_release_copy_now(parsec_device_gpu_module_t *gpu_device, parsec_data_copy_t *copy)
{
    parsec_list_item_ring_chop((parsec_list_item_t*)copy);
    PARSEC_LIST_ITEM_SINGLETON(copy);
    if( NULL != copy->device_private ) {
        zone_free( (zone_malloc_t*)copy->arena_chunk, copy->device_private );
        copy->device_private = NULL;
    }
    copy->arena_chunk = NULL;
    gpu_device->data_avail_epoch++;
    PARSEC_DEBUG_VERBOSE(10, parsec_gpu_output_stream,
                         "GPU[%d:%s]: disposed of handed over data copy %p",
                         gpu_device->super.device_index, gpu_device->super.name, copy);
    /* Already detached from its data, there is nothing to look for in it */
    PARSEC_DATA_COPY_RELEASE_NOCHECK(copy);
}

static int
parsec_device_callback_complete_push(parsec_device_gpu_module_t   *gpu_device,
                                     parsec_gpu_task_t           **gpu_task,
                                     parsec_gpu_exec_stream_t     *gpu_stream)
{
    (void)gpu_stream;

    parsec_gpu_task_t *gtask = *gpu_task;
    parsec_task_t *task;
    uint32_t i;
#if defined(PARSEC_DEBUG_NOISIER)
    char task_str[MAX_TASK_STRLEN];
#endif
    const parsec_flow_t        *flow;
    /**
     * Even though gpu event return success, the PUSH may not be
     * completed if no PUSH is required by this task and the PUSH is
     * actually done by another task, so we need to check if the data is
     * actually ready to use
     */
    assert(gpu_stream == gpu_device->exec_stream[0]);
    task = gtask->ec;
    PARSEC_DEBUG_VERBOSE(19, parsec_gpu_output_stream,
                         "GPU[%d:%s]: parsec_device_callback_complete_push, PUSH of %s",
                         gpu_device->super.device_index, gpu_device->super.name, parsec_task_snprintf(task_str, MAX_TASK_STRLEN, task));

    for (i = 0; i < gtask->nb_flows /* not task->task_class->nb_flows */; i++){
        /* Make sure data_in is not NULL */
        if( NULL == task->data[i].data_in ) continue;
        /* We also don't push back non-parsec-owned copies */
        if(NULL != task->data[i].data_out &&
           0 == (task->data[i].data_out->flags & PARSEC_DATA_FLAG_PARSEC_OWNED)) continue;
        /* A flow whose input already sits on this device has nothing to complete
         * here, since no transfer was needed to bring it in. A copy this device
         * had emptied is the exception: it is both the input and the output of
         * the flow, and this push did fill it, from the host mirror recorded as
         * its source. Skipping it would leave it under transfer for good, and a
         * copy under transfer is one the eviction will never take back.
         *
         * A source is only recorded by the push that acquires the flow, so no
         * source means the copy is being filled by somebody else, who will
         * complete it, and the rest of this body has nothing valid to read nor
         * anything to hand back. That holds wherever the input lives.
         */
        if( NULL == gtask->flow_info[i].source ) continue;
        if( (gpu_device->super.device_index == task->data[i].data_in->device_index) &&
            (gtask->flow_info[i].source == task->data[i].data_in) ) continue;

        flow = gtask->flow_info[i].flow;
        assert( flow );
        assert( flow->flow_index == i );
        if(PARSEC_FLOW_ACCESS_NONE == (PARSEC_FLOW_ACCESS_MASK & flow->flow_flags)) continue;
        if(PARSEC_DATA_STATUS_UNDER_TRANSFER == task->data[i].data_out->data_transfer_status ) {
            /* only the task who did the PUSH can modify the status */
            parsec_atomic_lock(&task->data[i].data_out->original->lock);
            task->data[i].data_out->data_transfer_status = PARSEC_DATA_STATUS_COMPLETE_TRANSFER;
            /* A completed input transfer makes this device copy usable even if
             * no GPU memory was freed. Wake tasks that previously backed off on
             * UNDER_TRANSFER and cached the old data availability epoch; they
             * must re-enter reserve_space() to revalidate the preserved
             * data_out binding.
             */
            gpu_device->data_avail_epoch++;
            parsec_data_end_transfer_ownership_to_copy(task->data[i].data_out->original,
                                                       gpu_device->super.device_index,
                                                       flow->flow_flags);

            parsec_data_copy_t* source = gtask->flow_info[i].source;
            if (task->data[i].data_in->flags & PARSEC_DATA_FLAG_EVICTED) {
                /**
                 * The device copy had been evicted to the host and brought back in.
                 * If this is the only device on which that data is used we can release
                 * the host memory back to the application. If there are other devices
                 * we cannot release the host memory because the data may actually be used
                 * by a host task (e.g., after being sent there from a different device)
                 * or be used as input to the other device.
                 */
                parsec_data_copy_t *cpu_copy = task->data[i].data_out->original->device_copies[0];
                parsec_data_copy_t *gpu_copy = task->data[i].data_out;
                parsec_data_t *original = task->data[i].data_out->original;
                /* release host memory if requested */
                if (cpu_copy->device_private != NULL &&
                    cpu_copy->release_cb != NULL) {
                    /* The devices are not the only ones that can be holding this
                     * mirror. A host task that took it as an input, or a message
                     * the communication engine has not sent yet, owns a reference
                     * to it and will read the buffer we are about to hand back.
                     * Both of them count themselves among its readers now, but a
                     * reference outlives a reader here: it is held from the
                     * moment the copy is handed over until the last user is done
                     * with it, which is exactly what this has to wait for.
                     */
                    bool may_release = 1 == cpu_copy->super.super.obj_reference_count;
                    /* check if there are any other device copies */
                    for (uint32_t i = 1; may_release && (i < parsec_nb_devices); ++i) {
                        parsec_data_copy_t *copy = original->device_copies[i];
                        if (NULL != copy && copy != gpu_copy) {
                            may_release = false;
                            break;
                        }
                    }
                    if (may_release) {
                        PARSEC_DEBUG_VERBOSE(10, parsec_gpu_output_stream,
                                            "GPU[%d:%s]: CPU copy %p [ref_count %d] memory %p eager release",
                                            gpu_device->super.device_index, gpu_device->super.name,
                                            cpu_copy, cpu_copy->super.super.obj_reference_count, cpu_copy->device_private);
                        cpu_copy->release_cb(cpu_copy, 0);
                        cpu_copy->device_private = NULL;
                    }
                }
                task->data[i].data_in->flags ^= PARSEC_DATA_FLAG_EVICTED;
            }

            parsec_atomic_unlock(&task->data[i].data_out->original->lock);

#if defined(PARSEC_PROF_TRACE)
            if(gpu_device->trackable_events & PARSEC_PROFILE_GPU_TRACK_DATA_IN) {
                PARSEC_PROFILING_TRACE(gpu_stream->profiling,
                                       parsec_gpu_movein_key_end,
                                       (int64_t)(int64_t)task->data[i].data_out->device_private,
                                       gpu_device->super.device_index,
                                       NULL);
            }
#endif
            /* A reader is held on whatever the push read from, and the host
             * mirror is counted among those, so it has one to give back too.
             * On the device side the value has arrived, so what the task reads
             * from here on is the device copy it already holds a reader on.
             */
            parsec_atomic_lock( &source->original->lock );
            parsec_device_release_transfer_source(gpu_device, source);
            parsec_atomic_unlock( &source->original->lock );
            continue;
        }
        PARSEC_DEBUG_VERBOSE(20, parsec_gpu_output_stream,
                             "GPU[%d:%s]:\tparsec_device_callback_complete_push, PUSH of %s: task->data[%d].data_out = %p [ref_count = %d], and %s because transfer_status is %d",
                             gpu_device->super.device_index, gpu_device->super.name, parsec_task_snprintf(task_str, MAX_TASK_STRLEN, task),
                             i, task->data[i].data_out, task->data[i].data_out->super.super.obj_reference_count,
                             (task->data[i].data_out->data_transfer_status != PARSEC_DATA_STATUS_UNDER_TRANSFER) ? "all is good" : "Assertion",
                             task->data[i].data_out->data_transfer_status);
        if( task->data[i].data_out->data_transfer_status == PARSEC_DATA_STATUS_UNDER_TRANSFER ) {  /* data is not ready */
            /**
             * As long as we have only one stream to push the data on the GPU we should never
             * end up in this case. Remove previous assert if changed.
             */
            return PARSEC_HOOK_RETURN_ERROR;
        }
    }
    gtask->complete_stage = NULL;

    if( PARSEC_GPU_TASK_TYPE_PREFETCH == gtask->task_type ) {
#if defined(PARSEC_DEBUG_NOISIER)
        parsec_data_copy_t *gpu_copy = task->data[0].data_out;
        char tmp[MAX_TASK_STRLEN];
        assert(NULL != gpu_copy);
        if( NULL != gpu_copy->original->dc )
            gpu_copy->original->dc->key_to_string(gpu_copy->original->dc, gpu_copy->original->key, tmp, MAX_TASK_STRLEN);
        else
            snprintf(tmp, MAX_TASK_STRLEN, "unbound data");
#endif
        PARSEC_DEBUG_VERBOSE(3, parsec_gpu_output_stream,
                             "GPU[%d:%s]:\tPrefetch for data copy %p [ref_count %d] (%s) done. readers = %d, device_index = %d, version = %d, flags = %d, state = %d, data_transfer_status = %d",
                             gpu_device->super.device_index, gpu_device->super.name, gpu_copy, gpu_copy->super.super.obj_reference_count,
                             tmp,
                             gpu_copy->readers, gpu_copy->device_index, gpu_copy->version,
                             gpu_copy->flags, gpu_copy->coherency_state, gpu_copy->data_transfer_status);
        /* A prefetch never pops, so this is where it stops using the copy it
         * was given. */
        int readers = parsec_device_flow_release_data_out(gpu_device, gtask, 0, 1);
        assert(readers >= 0);
        if( 0 == readers ) {
            PARSEC_DEBUG_VERBOSE(3, parsec_gpu_output_stream,
                                 "GPU[%d:%s]:\tMake copy %p [ref_count %d] available after prefetch from gpu_task %p, ec %p",
                                 gpu_device->super.device_index, gpu_device->super.name, gpu_copy, gpu_copy->super.super.obj_reference_count, gtask, gtask->ec);
        }
        (void)parsec_device_release_resources_prefetch_task(gpu_device, gpu_task);
        return PARSEC_HOOK_RETURN_ASYNC;
    }

    return PARSEC_HOOK_RETURN_DONE;
}

static int parsec_device_kernel_ring_can_retry_elsewhere(parsec_gpu_task_t *ring);

/* Count one more AGAIN continuation of the ring @p ring on an execution stream,
 * and return true if its incarnation must be retired for the tasks of the ring.
 * Deciding when a batch is good enough is left to the hook, but a hook that
 * returns AGAIN to wait for tasks to join its batch may wait for a task that
 * no thread is left to produce (see task-batching.md). The manager only
 * protects itself from such a hook: it warns once, and if the hook still does
 * not converge it retires the incarnation for the tasks of the ring, provided
 * they all have another one to fall back on. A task with no other incarnation
 * keeps spinning: retiring the incarnation would disable the device.
 */
static int
parsec_gpu_task_again_exceeded(parsec_device_gpu_module_t *gpu_device,
                               parsec_gpu_task_t *ring)
{
    static int32_t warned = 0, stuck_warned = 0;
    parsec_task_t *ec = ring->ec;
    const __parsec_chore_t *chore;
    char tmp[MAX_TASK_STRLEN];

    ring->again_count++;
    if( (PARSEC_GPU_TASK_TYPE_KERNEL != ring->task_type) || (NULL == ec) ) {
        return 0;
    }
    chore = &ec->task_class->incarnations[ec->selected_chore];
    if( (parsec_gpu_again_warn_threshold > 0) &&
        (ring->again_count == parsec_gpu_again_warn_threshold) &&
        parsec_atomic_cas_int32(&warned, 0, 1) ) {
        parsec_warning("GPU[%d:%s]: the hook %p (%s) of task class %s returned AGAIN %d times in a row for %s. "
                       "A hook must not return AGAIN to wait for tasks to join its batch, it must bound its wait.",
                       gpu_device->super.device_index, gpu_device->super.name,
                       (void*)chore->hook, (NULL != chore->dyld) ? chore->dyld : "no symbol",
                       ec->task_class->name, ring->again_count,
                       parsec_task_snprintf(tmp, MAX_TASK_STRLEN, ec));
    }
    if( (parsec_gpu_again_disable_threshold <= 0) ||
        (ring->again_count < parsec_gpu_again_disable_threshold) ) {
        return 0;
    }
    if( parsec_device_kernel_ring_can_retry_elsewhere(ring) ) {
        parsec_warning("GPU[%d:%s]: %s returned AGAIN %d times in a row; retiring its incarnation for the tasks of its batch.",
                       gpu_device->super.device_index, gpu_device->super.name,
                       parsec_task_snprintf(tmp, MAX_TASK_STRLEN, ec), ring->again_count);
        return 1;
    }
    if( (ring->again_count == parsec_gpu_again_disable_threshold) &&
        parsec_atomic_cas_int32(&stuck_warned, 0, 1) ) {
        parsec_warning("GPU[%d:%s]: %s returned AGAIN %d times in a row but its batch has no other incarnation to fall back on; it is left spinning.",
                       gpu_device->super.device_index, gpu_device->super.name,
                       parsec_task_snprintf(tmp, MAX_TASK_STRLEN, ec), ring->again_count);
    }
    return 0;
}

/**
 * This function tries to progress a stream, by picking up a ready task
 * and applying the progress function. The task to be progresses is
 * always the highest priority in the waiting queue, even when a task
 * has been specified as an input argument.
 * The progress function is either specified by the caller via the
 * upstream_progress_fct input argument or by the next task to be progresses
 * via the submit function associated with the task. In any case, this
 * function progresses a task. If a batched submit function returns a task
 * ring, the ring is returned as the out_task parameter and chained into the
 * next stream by the caller's next invocation of this helper.
 *
 * Beware: apart from a failed event query (PARSEC_HOOK_RETURN_ERROR with a
 * NULL out_task) or event record (PARSEC_HOOK_RETURN_ERROR with the task in
 * out_task), this function does not generate errors by itself, instead it
 * propagates upward the return code of the progress function. However, by
 * convention the error code follows the parsec_hook_return_e enum.
 */
static inline int
parsec_device_progress_stream( parsec_device_gpu_module_t* gpu_device,
                               parsec_execution_stream_t* es,
                               parsec_gpu_exec_stream_t* stream,
                               parsec_gpu_step_function_t progress_fct,
                               parsec_gpu_task_t* task,
                               parsec_gpu_task_t** out_task )
{
    int rc;
#if defined(PARSEC_DEBUG_NOISIER)
    char task_str[MAX_TASK_STRLEN];
#endif

    /* We always handle the tasks in order. Thus if we got a new task, add it to the
     * local list (possibly by reordering the list). Also, as we can return a single
     * task first try to see if anything completed. */
    if( NULL != task ) {
        parsec_gpu_stream_push_pending(stream, task);
        task = NULL;
    }
    *out_task = NULL;

    if( NULL != stream->tasks[stream->end] ) {
        rc = gpu_device->event_query(gpu_device, stream, stream->end);
        if( 1 == rc ) {
            /* Save the task for the next step */
            task = *out_task = stream->tasks[stream->end];
            PARSEC_DEBUG_VERBOSE(19, parsec_gpu_output_stream,
                                 "GPU[%d:%s]: Completed %s on stream %s{%p}",
                                 gpu_device->super.device_index, gpu_device->super.name,
                                 parsec_task_snprintf(task_str, MAX_TASK_STRLEN, task->ec),
                                 stream->name, (void*)stream);
            stream->tasks[stream->end]    = NULL;
            stream->end = (stream->end + 1) % stream->max_events;

#if defined(PARSEC_PROF_TRACE)
            parsec_gpu_profile_event_complete(
                stream, task, PARSEC_HOOK_RETURN_AGAIN == task->last_status);
#endif /* (PARSEC_PROF_TRACE) */
            if( PARSEC_HOOK_RETURN_AGAIN == task->last_status ) {
                /* AGAIN means the submit hook made progress on this exact task
                 * or batch. Keep the complete ring as continuation state and
                 * re-enter the same stage only after its event has completed.
                 */
                PARSEC_DEBUG_VERBOSE(2, parsec_gpu_output_stream,
                                     "GPU[%d:%s]: GPU task ring %p[%p] is ready to continue on the same GPU device and same stream",
                                     gpu_device->super.device_index, gpu_device->super.name, (void*)task, (void*)task->ec);
                *out_task = NULL;
                if( parsec_gpu_task_again_exceeded(gpu_device, task) ) {
                    /* Its own work has completed with the event, so the ring
                     * can be retired as if its hook had declined the device.
                     */
#if defined(PARSEC_PROF_TRACE)
                    parsec_gpu_profile_exec_ring_end(stream, task);
#endif
                    task->last_status = PARSEC_HOOK_RETURN_DISABLE;
                    *out_task = task;
                    return PARSEC_HOOK_RETURN_DISABLE;
                }
                goto schedule_task;
            }
            assert( PARSEC_HOOK_RETURN_ASYNC != task->last_status );
            rc = PARSEC_HOOK_RETURN_DONE;
            if (task->complete_stage)
                rc = task->complete_stage(gpu_device, out_task, stream);
            /* the task can be withdrawn by the system */
            return rc;
        }
        if( 0 > rc ) {
            /* A backend event error is fatal for this device (for example,
             * CUDA reports an asynchronous illegal-memory-access here).
             * Retrying the same event forever only floods the log and cannot
             * make it valid. PARSEC_ERROR and PARSEC_HOOK_RETURN_AGAIN share
             * the same value, so remap the error at this boundary. */
            return PARSEC_HOOK_RETURN_ERROR;
        }
        /* The oldest event is not ready yet. Fall through so that the
         * remaining event slots of this stream can still be filled. */
    }

  grab_a_task:
    assert(NULL == task);
    if( NULL == stream->tasks[stream->start] ) {  /* there is room on the stream */
        task = parsec_gpu_stream_grab(stream);  /* get the next task */
    }
    if( NULL == task ) {  /* No tasks, we're done */
        return PARSEC_HOOK_RETURN_DONE;
    }
    PARSEC_LIST_ITEM_SINGLETON((parsec_list_item_t *)task);

    assert( NULL == stream->tasks[stream->start] );

  schedule_task:
    /* New queue entries are singletons. An AGAIN continuation deliberately
     * keeps the complete submitted ring together across event completions.
     */
    assert(parsec_gpu_task_is_singleton(task) ||
           (PARSEC_HOOK_RETURN_AGAIN == task->last_status));
    rc = progress_fct( gpu_device, es, task, stream );
    if( PARSEC_HOOK_RETURN_AGAIN != rc ) {
        task->again_count = 0;
    }
    if( 0 == rc && parsec_device_skip_empty_events ) {
#if defined(PARSEC_PROF_TRACE)
        parsec_gpu_profile_event_complete(stream, task, 0);
#endif
        /* If progress_fct added nothing on that stream, skip the GPU event.
         * Input stages with copies already queued on the input stream return a
         * positive value, so they still record an event and preserve ordering.
         */
        if( task->complete_stage )
            rc = task->complete_stage(gpu_device, &task, stream);
        *out_task = task;
        return rc;
    }
    if( 0 > rc ) {
        if( PARSEC_HOOK_RETURN_AGAIN != rc ) {
            if( PARSEC_HOOK_RETURN_NEXT == rc ) {
                /* NEXT applies only to the selected head. Restore tentative
                 * followers, then use the unchanged singleton NEXT path.
                 */
                parsec_gpu_stream_rollback_batch(stream, task);
                /* Don't reorder the push_back, we are running into physical constraints and need to delay
                 * the resubmission of this task as much as possible, but without losing track of it
                 * (aka. returning it to the upper level).
                 */
                parsec_gpu_stream_push_pending(stream, task);
            } else if( PARSEC_DEVICE_TASK_STARVED == rc ) {
                /* The head found no room on the device. It queued nothing and
                 * has no event to wait for, so it must not hold an event slot:
                 * the event would complete at once and hand back a task that
                 * cannot have made progress. Restore the tentative followers,
                 * then hold the head on the device until a write-back gives it
                 * a chance. Left in the rotation it would keep evicting the
                 * blocks the other starving tasks just gave back, which is how
                 * a device whose memory is all dirty spends its time going
                 * nowhere.
                 */
                parsec_gpu_stream_rollback_batch(stream, task);
                parsec_list_nolock_push_back(&gpu_device->starved_tasks,
                                             (parsec_list_item_t*)task);
                rc = PARSEC_HOOK_RETURN_DONE;
            } else if( PARSEC_HOOK_RETURN_ASYNC == rc ) {
                /* A batch-aware hook transfers every execution context in the
                 * ring. The manager will release all device wrappers.
                 */
#if defined(PARSEC_PROF_TRACE)
                parsec_gpu_profile_exec_ring_end(stream, task);
#endif
                *out_task = task;
            } else {
                /* Hand the complete ring back with its failure. DISABLE is not
                 * terminal on its own: the manager may still have an incarnation
                 * to fall back on, and it is the one that decides whether the
                 * stream has to be drained. Unknown negative values are
                 * normalized to ERROR at this boundary.
                 */
                rc = (PARSEC_HOOK_RETURN_DISABLE == rc) ?
                     PARSEC_HOOK_RETURN_DISABLE : PARSEC_HOOK_RETURN_ERROR;
                task->last_status = rc;
#if defined(PARSEC_PROF_TRACE)
                parsec_gpu_profile_exec_ring_end(stream, task);
#endif
                *out_task = task;
            }
            return rc;
        }

        *out_task = NULL;
        /**
         * The task requested to be rescheduled but it might have added kernels on the
         * stream and we need to wait for their completion. Thus, treat the task as usual,
         * create and event and upon completion of this event add the task back into the
         * execution stream pending list (to be executed again).
         */
        PARSEC_DEBUG_VERBOSE(10, parsec_gpu_output_stream,
                             "GPU[%d:%s]: GPU task ring %p returned AGAIN; continue it after the event completes",
                             gpu_device->super.device_index, gpu_device->super.name, (void*)task);
    }
    task->last_status = rc;
    /* Keep the progress result with the task while it is parked behind the
     * event. In particular, AGAIN is not an error: it means the event
     * completion path must retry this same stage instead of advancing the task.
     */
    rc = gpu_device->event_record(gpu_device, stream, stream->start);
    if( PARSEC_SUCCESS != rc ) {
        /* Without its event, the completion of the work just queued cannot be
         * tracked: the slot would still hold the event of an older submission,
         * and hand the task back before its work is done. Fail the task as if
         * its hook had failed after queueing work: hand it back with ERROR.
         * On its way to disabling the device the manager tries to drain the
         * stream, which needs one more event. If that fails too, it cannot
         * know that the work queued here has stopped, so it leaves the
         * device copies of the task in place rather than clean them out.
         */
        rc = task->last_status = PARSEC_HOOK_RETURN_ERROR;
#if defined(PARSEC_PROF_TRACE)
        parsec_gpu_profile_exec_ring_end(stream, task);
#endif
        *out_task = task;
        return rc;
    }
    stream->tasks[stream->start] = task;
    stream->start = (stream->start + 1) % stream->max_events;
    PARSEC_DEBUG_VERBOSE(20, parsec_gpu_output_stream,
                         "GPU[%d:%s]: Submitted %s(task %p) on stream %s{%p}",
                         gpu_device->super.device_index, gpu_device->super.name,
                         task->ec->task_class->name, (void*)task->ec,
                         stream->name, (void*)stream);

    task = NULL;
    goto grab_a_task;
}

/**
 * Returns 1 if the two tasks selected the same incarnation hook. This is what
 * matters for batching: DSLs such as TTG create a task class per task, so the
 * task classes of compatible tasks may differ.
 */
static inline int
parsec_gpu_task_same_chore(parsec_gpu_task_t *task1, parsec_gpu_task_t *task2)
{
    parsec_task_t *t1 = task1->ec;
    parsec_task_t *t2 = task2->ec;

    if( (NULL == t1) ||
        (NULL == t1->task_class) ||
        (NULL == t2) ||
        (NULL == t2->task_class) ||
        (t1->selected_chore < 0) ||
        (t1->selected_chore != t2->selected_chore) ||
        (t1->selected_device != t2->selected_device) ||
        (t1->task_class->incarnations[t1->selected_chore].hook !=
         t2->task_class->incarnations[t2->selected_chore].hook) ) {
        return 0;
    }
    return 1;
}

/* Append @p task (a single task or a task ring) at the end of @p *ring. */
static inline void
parsec_gpu_task_ring_append(parsec_gpu_task_t **ring,
                            parsec_gpu_task_t *task)
{
    if( NULL == *ring ) {
        *ring = task;
    } else {
        parsec_list_item_ring_merge(&(*ring)->list_item, &task->list_item);
    }
}

/* Detach the first task of @p ring and return the rest of the ring, or NULL if
 * the task was alone.
 */
static inline parsec_gpu_task_t *
parsec_gpu_task_ring_pop(parsec_gpu_task_t *ring)
{
    parsec_gpu_task_t *next;

    next = (parsec_gpu_task_t *)parsec_list_item_ring_chop(&ring->list_item);
    PARSEC_LIST_ITEM_SINGLETON(&ring->list_item);
    return next;
}

/**
 * Extract the next ring of tasks to progress from the pending queue of @p stream.
 * The ring gathers up to PARSEC_DEVICE_MAX_BATCH_SIZE pending tasks whose selected
 * incarnation allows batching on @p gpu_device and that share the incarnation of
 * the first pending task. Pending tasks that do not match are left in the queue,
 * in order, for the following rings. A task that cannot be batched always forms
 * a ring of its own.
 */
static inline parsec_gpu_task_t *
parsec_gpu_stream_grab_ring(parsec_device_gpu_module_t *gpu_device,
                            parsec_gpu_exec_stream_t *stream)
{
    parsec_list_t *fifo_pending = stream->fifo_pending;
    parsec_list_item_t *item, *next;
    parsec_gpu_task_t *ring, *task;
    int nb_tasks = 1;

    ring = (parsec_gpu_task_t *)parsec_list_nolock_pop_front(fifo_pending);
    if( NULL == ring ) {
        return NULL;
    }
    PARSEC_LIST_ITEM_SINGLETON(&ring->list_item);

    /* Only kernel tasks are batched, as when they enter the device (see
     * parsec_device_kernel_scheduler()) */
    if( (PARSEC_GPU_TASK_TYPE_KERNEL != ring->task_type) ||
        !parsec_mca_device_type_supports_batch(gpu_device->super.type) ||
        !parsec_gpu_task_selected_chore_allows_batch(ring->ec, &gpu_device->super) ) {
        return ring;
    }

    for( item = (parsec_list_item_t *)fifo_pending->ghost_element.list_next;
         (item != &fifo_pending->ghost_element) && (nb_tasks < PARSEC_DEVICE_MAX_BATCH_SIZE);
         item = next ) {
        next = (parsec_list_item_t *)item->list_next;
        task = (parsec_gpu_task_t *)item;
        if( (PARSEC_GPU_TASK_TYPE_KERNEL != task->task_type) ||
            !parsec_gpu_task_selected_chore_allows_batch(task->ec, &gpu_device->super) ||
            !parsec_gpu_task_same_chore(task, ring) ) {
            continue;  /* leave it for a following ring */
        }
        (void)parsec_list_nolock_remove(fifo_pending, item);
        PARSEC_LIST_ITEM_SINGLETON(item);
        (void)parsec_list_item_ring_push(&ring->list_item, item);
        nb_tasks++;
    }
    return ring;
}

/* Sort a task into the ring matching the return code @p rc of one of its stage
 * functions: the tasks that completed the stage go into @p done_ring, the tasks
 * withdrawn from the device (PARSEC_HOOK_RETURN_ASYNC) into @p async_ring, and
 * the tasks that failed into @p error_ring, in which case *error_rc keeps the
 * first error.
 */
static inline void
parsec_gpu_stage_result_sort(int rc,
                             parsec_gpu_task_t *task,
                             parsec_gpu_task_t **done_ring,
                             parsec_gpu_task_t **async_ring,
                             parsec_gpu_task_t **error_ring,
                             int *error_rc)
{
    if( PARSEC_HOOK_RETURN_DONE == rc ) {
        parsec_gpu_task_ring_append(done_ring, task);
    } else if( PARSEC_HOOK_RETURN_ASYNC == rc ) {
        parsec_gpu_task_ring_append(async_ring, task);
    } else {
        if( NULL == *error_ring ) {
            /* Unknown negative values are normalized to ERROR at this boundary */
            *error_rc = (PARSEC_HOOK_RETURN_DISABLE == rc) ?
                        PARSEC_HOOK_RETURN_DISABLE : PARSEC_HOOK_RETURN_ERROR;
        }
        task->last_status = *error_rc;
        parsec_gpu_task_ring_append(error_ring, task);
    }
}

/* Release the wrappers of the tasks in @p ring, and take them off the
 * manager's outstanding count, when a data movement stage does not hand them
 * to the manager: the tasks it withdrew from the device, and, when the stage
 * also returns failed tasks, the ones that completed it, which go no further
 * because the device is about to be disabled. Other tasks the stage returns
 * keep this thread managing the device, so the outstanding count cannot drop
 * to zero here.
 */
static void
parsec_gpu_release_withdrawn_tasks(parsec_device_gpu_module_t *gpu_device,
                                   parsec_gpu_task_t *ring)
{
    int released_tasks = parsec_gpu_task_ring_release(ring);
    int rc = parsec_atomic_fetch_sub_int32(&(gpu_device->mutex), released_tasks);
    assert(rc >= released_tasks); (void)rc;
}

/**
 * Progress one of the data movement streams (stage in or stage out). Unlike
 * parsec_device_progress_stream(), which hands the tasks one at a time to the
 * submit function of the execution streams, tasks are handed to
 * @p progress_fct by rings of compatible tasks (see parsec_gpu_stream_grab_ring()),
 * so that the transfers of all tasks of a ring can be merged into batched copies.
 * @p task, if not NULL, is a task or a ring of tasks to be added to the pending
 * queue of @p stream.
 *
 * @p progress_fct stores the outcome of each task of the ring in its last_status,
 * following the parsec_gpu_step_function_t convention: a positive value if work
 * was queued on the stream, 0 if nothing was queued, or a negative
 * parsec_hook_return_t. All tasks of a ring that queued work, or asked to retry
 * once that work completed (PARSEC_HOOK_RETURN_AGAIN), share a single event.
 *
 * Every call either completes the oldest event of the stream, or submits a
 * single ring, so that the caller progresses all stages evenly.
 *
 * Beware: apart from a failed event query or event record, this function does
 * not generate errors by itself, instead it propagates upward the return codes
 * of the progress function.
 *
 * @returns
 *   PARSEC_HOOK_RETURN_DONE: *out_task is the ring of tasks that completed the
 *                            stage, or NULL.
 *   PARSEC_HOOK_RETURN_ASYNC: *out_task is the ring of tasks withdrawn from the
 *                             device, and no task completed the stage.
 *   PARSEC_HOOK_RETURN_NEXT: tasks were delayed because of physical constraints,
 *                            and no task completed the stage. *out_task is NULL.
 *   PARSEC_HOOK_RETURN_ERROR or PARSEC_HOOK_RETURN_DISABLE: *out_task is the
 *                             ring of tasks that failed, or NULL if the stream
 *                             could not be queried (always ERROR).
 */
static int
parsec_device_progress_stream_batch( parsec_device_gpu_module_t* gpu_device,
                                     parsec_execution_stream_t* es,
                                     parsec_gpu_exec_stream_t* stream,
                                     parsec_gpu_step_function_t progress_fct,
                                     parsec_gpu_task_t* task,
                                     parsec_gpu_task_t** out_task )
{
    parsec_gpu_task_t *done_ring = NULL;   /* tasks that completed the stage */
    parsec_gpu_task_t *async_ring = NULL;  /* tasks withdrawn from the device */
    parsec_gpu_task_t *next_ring = NULL;   /* tasks delayed by physical constraints */
    parsec_gpu_task_t *again_ring = NULL;  /* tasks to retry on this stream */
    parsec_gpu_task_t *error_ring = NULL;  /* tasks that failed */
    parsec_gpu_task_t *ring, *event_ring = NULL, *iter, *next;
    int rc, error_rc = PARSEC_HOOK_RETURN_DONE;
#if defined(PARSEC_DEBUG_NOISIER)
    char task_str[MAX_TASK_STRLEN];
#endif

    if( NULL != task ) {
        parsec_gpu_stream_push_pending(stream, task);
    }
    *out_task = NULL;

    if( NULL != stream->tasks[stream->end] ) {
        rc = gpu_device->event_query(gpu_device, stream, stream->end);
        if( 1 == rc ) {
            ring = stream->tasks[stream->end];
            PARSEC_DEBUG_VERBOSE(19, parsec_gpu_output_stream,
                                 "GPU[%d:%s]: Completed %s on stream %s{%p}",
                                 gpu_device->super.device_index, gpu_device->super.name,
                                 parsec_task_snprintf(task_str, MAX_TASK_STRLEN, ring->ec),
                                 stream->name, (void*)stream);
            stream->tasks[stream->end] = NULL;
            stream->end = (stream->end + 1) % stream->max_events;

            /* Complete the stage for all the tasks sharing the event, in submission order */
            for( iter = ring; NULL != iter; iter = next ) {
                next = parsec_gpu_task_ring_pop(iter);
#if defined(PARSEC_PROF_TRACE)
                parsec_gpu_profile_event_complete(
                    stream, iter, PARSEC_HOOK_RETURN_AGAIN == iter->last_status);
#endif /* (PARSEC_PROF_TRACE) */
                if( PARSEC_HOOK_RETURN_AGAIN == iter->last_status ) {
                    /* The stage made progress on this task: retry it now that
                     * the work it queued completed. */
                    parsec_gpu_task_ring_append(&again_ring, iter);
                    continue;
                }
                assert( PARSEC_HOOK_RETURN_ASYNC != iter->last_status );
                rc = PARSEC_HOOK_RETURN_DONE;
                if( iter->complete_stage )
                    rc = iter->complete_stage(gpu_device, &iter, stream);
                /* the task can be withdrawn by the system */
                if( NULL != iter )
                    parsec_gpu_stage_result_sort(rc, iter, &done_ring, &async_ring,
                                                 &error_ring, &error_rc);
            }
            if( (NULL != done_ring) || (NULL != async_ring) || (NULL != error_ring) ) {
                /* Hand the tasks that completed to the upper level right away,
                 * and keep the ones to retry at the front of the queue. */
                if( NULL != again_ring ) {
                    parsec_list_nolock_chain_front(stream->fifo_pending, &again_ring->list_item);
                }
                goto complete;
            }
        } else if( 0 > rc ) {
            /* As in parsec_device_progress_stream(): a backend event error is
             * fatal for this device, and PARSEC_ERROR must not reach the
             * caller as PARSEC_HOOK_RETURN_AGAIN, which has the same value. */
            return PARSEC_HOOK_RETURN_ERROR;
        }
        /* Otherwise the oldest event is not ready yet: fall through to fill
         * the remaining event slots of this stream. */
    }

    if( NULL != stream->tasks[stream->start] ) {  /* no room on the stream */
        assert(NULL == again_ring);  /* a slot was just released for them */
        return PARSEC_HOOK_RETURN_DONE;
    }
    /* Tasks to retry come first, they were submitted before the pending ones */
    ring = (NULL != again_ring) ? again_ring : parsec_gpu_stream_grab_ring(gpu_device, stream);
    if( NULL == ring ) {  /* No tasks, we're done */
        return PARSEC_HOOK_RETURN_DONE;
    }

    (void)progress_fct( gpu_device, es, ring, stream );

    for( iter = ring; NULL != iter; iter = next ) {
        next = parsec_gpu_task_ring_pop(iter);
        rc = iter->last_status;
        if( (rc > 0) || (PARSEC_HOOK_RETURN_AGAIN == rc) ||
            ((0 == rc) && !parsec_device_skip_empty_events) ) {
            /* Do not skip the event: some inputs might still be on their way to
             * the device, and activating the task too early would let it execute
             * on data not yet available. AGAIN is not an error: the event
             * completion retries the stage instead of advancing the task. */
            parsec_gpu_task_ring_append(&event_ring, iter);
        } else if( 0 == rc ) {
            /* Nothing was queued on the stream for this task, skip the event */
#if defined(PARSEC_PROF_TRACE)
            parsec_gpu_profile_event_complete(stream, iter, 0);
#endif
            rc = PARSEC_HOOK_RETURN_DONE;
            if( iter->complete_stage )
                rc = iter->complete_stage(gpu_device, &iter, stream);
            if( NULL != iter )
                parsec_gpu_stage_result_sort(rc, iter, &done_ring, &async_ring,
                                             &error_ring, &error_rc);
        } else if( PARSEC_HOOK_RETURN_NEXT == rc ) {
            /* We are running into physical constraints, delay the resubmission
             * of this task as much as possible without losing track of it. */
            parsec_gpu_task_ring_append(&next_ring, iter);
        } else if( PARSEC_DEVICE_TASK_STARVED == rc ) {
            /* The task found no room on the device and queued nothing, so it has
             * no event to wait for. Hold it on the device until a write-back gives
             * it a chance, see parsec_device_progress_stream(). */
            parsec_list_nolock_push_back(&gpu_device->starved_tasks,
                                         (parsec_list_item_t*)iter);
        } else {
            /* Withdrawn from the device, or failed: return it to the upper
             * level for a final decision on its fate. */
            parsec_gpu_stage_result_sort(rc, iter, &done_ring, &async_ring,
                                         &error_ring, &error_rc);
        }
    }
    if( (NULL != event_ring) &&
        (PARSEC_SUCCESS != gpu_device->event_record(gpu_device, stream, stream->start)) ) {
        /* Without their event, the completion of the work the tasks queued
         * cannot be tracked, see parsec_device_progress_stream(). Fail them all
         * with ERROR: the manager cleans them out only if it can drain the
         * stream, and otherwise leaves their device copies in place. This
         * is a device failure, so it overrides a DISABLE seen earlier.
         */
        error_rc = PARSEC_HOOK_RETURN_ERROR;
        for( iter = event_ring; NULL != iter; iter = next ) {
            next = parsec_gpu_task_ring_pop(iter);
            parsec_gpu_stage_result_sort(PARSEC_HOOK_RETURN_ERROR, iter, &done_ring,
                                         &async_ring, &error_ring, &error_rc);
        }
        event_ring = NULL;
    }
    if( NULL != event_ring ) {
        stream->tasks[stream->start] = event_ring;
        stream->start = (stream->start + 1) % stream->max_events;
        PARSEC_DEBUG_VERBOSE(20, parsec_gpu_output_stream,
                             "GPU[%d:%s]: Submitted %s(task %p) on stream %s{%p}",
                             gpu_device->super.device_index, gpu_device->super.name,
                             event_ring->ec->task_class->name, (void*)event_ring->ec,
                             stream->name, (void*)stream);
    }

  complete:
    for( iter = next_ring; NULL != iter; iter = next ) {
        /* Don't reorder the push_back, see above */
        next = parsec_gpu_task_ring_pop(iter);
        parsec_gpu_stream_push_pending(stream, iter);
    }
    if( NULL != error_ring ) {
        /* Only the failed tasks go back, and the manager disables the device
         * and settles nothing but that ring. So give back here the wrappers
         * of the tasks that completed the stage or were withdrawn along with
         * them, and take them off the outstanding count, which the failed ring
         * keeps above zero. The tasks that completed go no further: the
         * scheduler treats the failure of a device as fatal.
         */
        if( NULL != async_ring ) {
            parsec_gpu_release_withdrawn_tasks(gpu_device, async_ring);
        }
        if( NULL != done_ring ) {
            parsec_gpu_release_withdrawn_tasks(gpu_device, done_ring);
        }
        /* Hand the failed tasks back. Whether this is terminal is the manager's
         * call, and so is draining the stream: a DISABLE the manager can retry
         * elsewhere must not cost the device a full stop. */
        *out_task = error_ring;
        return error_rc;
    }
    if( NULL != async_ring ) {
        if( NULL == done_ring ) {
            *out_task = async_ring;
            return PARSEC_HOOK_RETURN_ASYNC;
        }
        parsec_gpu_release_withdrawn_tasks(gpu_device, async_ring);
    }
    if( NULL != done_ring ) {
        *out_task = done_ring;
        return PARSEC_HOOK_RETURN_DONE;
    }
    return (NULL != next_ring) ? PARSEC_HOOK_RETURN_NEXT : PARSEC_HOOK_RETURN_DONE;
}

/**
 * @brief Give back whatever parsec_device_data_stage_in() took on the source of
 *    each flow marked in @p transfer_mask. Called when the combined
 *    gpu_task->stage_in call covering those flows ultimately fails: no completion
 *    event will ever fire for them, so the normal (transfer-completion) release
 *    path will never run.
 *    Something was taken for flow i iff the flow has READ access and a source was
 *    resolved for it -- this is externally derivable from
 *    gpu_task->flow_info[i].source/.flow without needing extra per-flow state.
 *    A source on an accelerator was counted as a reader and one on the host as a
 *    pin; parsec_device_release_transfer_source() gives back either, under the
 *    lock of the data it belongs to. The lock is what keeps the release from
 *    relinking the copy into the source device's LRU concurrently with that
 *    device's own manager thread.
 */
static inline void
parsec_device_kernel_push_release_readers_on_failure(parsec_device_gpu_module_t *gpu_device,
                                                     parsec_gpu_task_t *gpu_task, uint32_t transfer_mask)
{
    for(uint32_t i = 0; i < gpu_task->nb_flows; i++) {
        if( !(transfer_mask & (1U << i)) ) continue;
        parsec_data_copy_t *src = gpu_task->flow_info[i].source;
        const parsec_flow_t *flow = gpu_task->flow_info[i].flow;
        if( (NULL == src) || (NULL == flow) ) continue;
        if( !(flow->flow_flags & PARSEC_FLOW_ACCESS_READ) ) continue;
        parsec_atomic_lock( &src->original->lock );
        parsec_device_release_transfer_source(gpu_device, src);
        parsec_atomic_unlock( &src->original->lock );
        gpu_task->flow_info[i].source = NULL;  /* handed back */
    }
}

/* Capacity of the copy descriptor arrays merging the default stage_in/stage_out
 * transfers of the tasks of a ring into batched copies. The arrays are flushed
 * whenever the next task might not fit anymore.
 */
#define PARSEC_DEVICE_MAX_BATCH_COPIES (4 * MAX_PARAM_COUNT)

typedef struct parsec_device_copy_batch_s {
    int                                nb_items;
    int                                nb_tasks;
    parsec_gpu_task_t                 *tasks[PARSEC_DEVICE_MAX_BATCH_SIZE];  /**< tasks with copies in the batch */
    uint32_t                           masks[PARSEC_DEVICE_MAX_BATCH_SIZE];  /**< the flows they transfer */
    void                              *dsts[PARSEC_DEVICE_MAX_BATCH_COPIES];
    void                              *srcs[PARSEC_DEVICE_MAX_BATCH_COPIES];
    size_t                             sizes[PARSEC_DEVICE_MAX_BATCH_COPIES];
    parsec_device_transfer_direction_t directions[PARSEC_DEVICE_MAX_BATCH_COPIES];
} parsec_device_copy_batch_t;

/* A transfer decided by the push stage could not be issued: no completion event
 * will release what the stage in acquired for it, so do it here, and fail the task.
 * parsec_device_data_stage_in() gave each destination copy the version it was to
 * receive before any byte moved, with UNDER_TRANSFER as the only guard, and nothing
 * tells which of the copies the device carried out: a failing batched copy may have
 * moved some, all or none of them, for this task and for the others in the batch.
 * Declare every destination copy indeterminate instead, so that no one waits for a
 * transfer that will never complete or trusts a version the copy may not hold.
 */
static void
parsec_device_stage_in_failed(parsec_device_gpu_module_t *gpu_device,
                              parsec_gpu_task_t *gpu_task, uint32_t transfer_mask)
{
    parsec_task_t *this_task = gpu_task->ec;

    /* Takes the lock of each source original, which is also the destination's */
    parsec_device_kernel_push_release_readers_on_failure(gpu_device, gpu_task, transfer_mask);
    for( uint32_t i = 0; i < gpu_task->nb_flows; i++ ) {
        if( !(transfer_mask & (1U << i)) ) continue;
        parsec_data_copy_t *gpu_elem = this_task->data[i].data_out;
        parsec_data_t *original = gpu_elem->original;
        parsec_atomic_lock(&original->lock);
        gpu_elem->coherency_state = PARSEC_DATA_COHERENCY_INVALID;
        gpu_elem->version = UINT_MAX;  /* scrap value */
        gpu_elem->data_transfer_status = PARSEC_DATA_STATUS_NOT_TRANSFER;
        parsec_atomic_unlock(&original->lock);
    }
    gpu_task->last_status = PARSEC_HOOK_RETURN_ERROR;
}

/* Issue the copies collected in @p batch as a single batched copy on @p gpu_stream.
 * If that fails, every task that contributed copies to the batch fails, with
 * @p error_rc for the stage out.
 */
static void
parsec_device_copy_batch_flush(parsec_device_gpu_module_t *gpu_device,
                               parsec_device_copy_batch_t *batch,
                               parsec_gpu_exec_stream_t   *gpu_stream,
                               bool                        stage_in,
                               int                         error_rc)
{
    int rc;

    if( 0 != batch->nb_items ) {
        rc = gpu_device->memcpy_multi_async(gpu_device, gpu_stream, batch->dsts, batch->srcs,
                                            batch->sizes, batch->directions, batch->nb_items);
        if( PARSEC_SUCCESS != rc ) {
            parsec_warning("GPU[%d:%s]: batched copy of %d items for %d tasks failed rc=%d @%s:%d",
                           gpu_device->super.device_index, gpu_device->super.name,
                           batch->nb_items, batch->nb_tasks, rc, __func__, __LINE__);
            for( int i = 0; i < batch->nb_tasks; i++ ) {
                if( stage_in ) {
                    parsec_device_stage_in_failed(gpu_device, batch->tasks[i], batch->masks[i]);
                } else {
                    batch->tasks[i]->last_status = error_rc;
                }
            }
        }
    }
    batch->nb_items = 0;
    batch->nb_tasks = 0;
}

/**
 * Issue the transfers decided for the @p nb_tasks tasks in @p tasks, as recorded in
 * the flow masks @p masks, on @p gpu_stream. The transfers of all tasks relying on
 * the default stage function are merged into batched copies, the other tasks issue
 * their transfers through their own stage function. Tasks whose transfers could not
 * be issued fail: with PARSEC_HOOK_RETURN_ERROR for the stage in, and with
 * @p error_rc for the stage out.
 */
static void
parsec_device_issue_transfers(parsec_device_gpu_module_t  *gpu_device,
                              parsec_gpu_exec_stream_t    *gpu_stream,
                              parsec_gpu_task_t          **tasks,
                              uint32_t                    *masks,
                              int                          nb_tasks,
                              bool                         stage_in,
                              int                          error_rc)
{
    parsec_device_copy_batch_t batch;
    parsec_device_gpu_module_t *dev = gpu_device;
    parsec_stage_in_function_t *stage_fct;
    int rc, nb_items;

    batch.nb_items = 0;
    batch.nb_tasks = 0;
    for( int t = 0; t < nb_tasks; t++ ) {
        parsec_gpu_task_t *gpu_task = tasks[t];
        if( 0 == masks[t] ) continue;

        stage_fct = stage_in ? gpu_task->stage_in : gpu_task->stage_out;
        if( stage_fct == (stage_in ? parsec_default_gpu_stage_in : parsec_default_gpu_stage_out) ) {
            if( batch.nb_items + MAX_PARAM_COUNT > PARSEC_DEVICE_MAX_BATCH_COPIES ) {
                parsec_device_copy_batch_flush(gpu_device, &batch, gpu_stream, stage_in, error_rc);
            }
            nb_items = batch.nb_items;
            if( stage_in ) {
                parsec_default_gpu_stage_in_collect(gpu_task, masks[t], batch.dsts, batch.srcs,
                                                    batch.sizes, batch.directions, &batch.nb_items, &dev);
                rc = PARSEC_HOOK_RETURN_DONE;
            } else {
                rc = parsec_default_gpu_stage_out_collect(gpu_task, masks[t], batch.dsts, batch.srcs,
                                                          batch.sizes, batch.directions, &batch.nb_items, &dev);
            }
            /* all copies are issued by the device managing the tasks */
            assert(dev == gpu_device);
            if( PARSEC_HOOK_RETURN_DONE != rc ) {
                /* don't copy anything for a task that fails */
                batch.nb_items = nb_items;
                parsec_warning("GPU[%d:%s]: no host memory to stage out data of task %s transfer_mask=0x%x @%s:%d",
                               gpu_device->super.device_index, gpu_device->super.name,
                               gpu_task->ec->task_class->name, masks[t], __func__, __LINE__);
                gpu_task->last_status = error_rc;
                continue;
            }
            assert(batch.nb_tasks < PARSEC_DEVICE_MAX_BATCH_SIZE);
            batch.tasks[batch.nb_tasks] = gpu_task;
            batch.masks[batch.nb_tasks] = masks[t];
            batch.nb_tasks++;
        } else {
            rc = (NULL != stage_fct) ? stage_fct(gpu_task, masks[t], gpu_stream) : PARSEC_SUCCESS;
            if( PARSEC_SUCCESS != rc ) {
                parsec_warning( "GPU[%d:%s]: gpu_task->%s rc=%d @%s:%d for task %s transfer_mask=0x%x",
                                gpu_device->super.device_index, gpu_device->super.name,
                                stage_in ? "stage_in to device" : "stage_out from device", rc, __func__, __LINE__,
                                gpu_task->ec->task_class->name, masks[t]);
                if( stage_in ) {
                    parsec_device_stage_in_failed(gpu_device, gpu_task, masks[t]);
                } else {
                    gpu_task->last_status = error_rc;
                }
            }
        }
    }
    parsec_device_copy_batch_flush(gpu_device, &batch, gpu_stream, stage_in, error_rc);
    (void)dev;
}

static void
parsec_device_task_leaves_device( parsec_device_gpu_module_t *gpu_device,
                                  parsec_task_t              *this_task );

/* Does the task have an incarnation left, other than the one this device is
 * running? Only a task a DSL hands to the device to run has any. */
static inline int
parsec_device_task_has_other_incarnation(const parsec_gpu_task_t *gpu_task)
{
    const parsec_task_t *this_task = gpu_task->ec;

    return (PARSEC_GPU_TASK_TYPE_KERNEL == gpu_task->task_type) && (NULL != this_task) &&
           (this_task->selected_chore >= 0) &&
           (0 != (this_task->chore_mask & ~(1 << this_task->selected_chore)));
}

#if !defined(PARSEC_GPU_ALLOC_PER_TILE)
/**
 * @brief Tell whether a task needs more device memory than the device has.
 *
 * What a task needs is the pool memory of the copies PaRSEC owns on this device,
 * the ones already resident as well as the ones the reservation would allocate:
 * they all have to sit in the pool at once for the task to run, so no eviction
 * or write-back can ever make a task that needs more than the pool fit. A copy
 * the user provided on the device does not come from the pool, and is not
 * counted. The same data used by several flows is counted once.
 *
 * This is a statement about the capacity of the pool, not about what is free in
 * it now. Fragmentation, or copies pinned by others, are not foreseen: a task
 * that needs less than the pool can still starve, and if nothing is left to
 * give it room, it waits forever.
 *
 * The common case must cost nothing: the sum of the spans of the flows is an
 * upper bound of what is needed, and when even that fits there is no need to
 * look at the copies, and take the lock of their data.
 */
static int
parsec_device_task_exceeds_pool(parsec_device_gpu_module_t *gpu_device,
                                parsec_gpu_task_t *gpu_task)
{
    const zone_malloc_t *pool = gpu_device->memory;
    const size_t capacity = (size_t)pool->max_segment;
    parsec_task_t *this_task = gpu_task->ec;
    parsec_data_t *masters[MAX_PARAM_COUNT];
    size_t nb_units = 0;
    uint32_t i, j, nb_masters = 0;

    for( i = 0; i < gpu_task->nb_flows; i++ ) {
        if( (NULL == gpu_task->flow_info[i].flow) || (NULL == this_task->data[i].data_in) ||
            (PARSEC_FLOW_ACCESS_NONE == (PARSEC_FLOW_ACCESS_MASK & gpu_task->flow_info[i].flow->flow_flags)) )
            continue;
        nb_units += (gpu_task->flow_info[i].flow_span + pool->unit_size - 1) / pool->unit_size;
    }
    if( nb_units <= capacity )
        return 0;

    nb_units = 0;
    for( i = 0; i < gpu_task->nb_flows; i++ ) {
        parsec_data_copy_t *device_copy;
        parsec_data_t *master;

        if( (NULL == gpu_task->flow_info[i].flow) || (NULL == this_task->data[i].data_in) ||
            (PARSEC_FLOW_ACCESS_NONE == (PARSEC_FLOW_ACCESS_MASK & gpu_task->flow_info[i].flow->flow_flags)) )
            continue;
        master = this_task->data[i].data_in->original;
        for( j = 0; j < nb_masters; j++ )
            if( masters[j] == master ) break;
        if( j < nb_masters )
            continue;
        masters[nb_masters++] = master;

        parsec_atomic_lock(&master->lock);
        device_copy = PARSEC_DATA_GET_COPY(master, gpu_device->super.device_index);
        if( (NULL == device_copy) || (0 != (device_copy->flags & PARSEC_DATA_FLAG_PARSEC_OWNED)) )
            nb_units += (gpu_task->flow_info[i].flow_span + pool->unit_size - 1) / pool->unit_size;
        parsec_atomic_unlock(&master->lock);
    }
    return nb_units > capacity;
}
#else
#define parsec_device_task_exceeds_pool(gpu_device, gpu_task) 0
#endif  /* !defined(PARSEC_GPU_ALLOC_PER_TILE) */

/**
 *  @brief This function prepare memory on the target device for all the inputs and output
 *  of the task, and then decides which copies are needed from the best location of the input
 *  data. The best location is defined as any other accelerator that has the same version
 *  of the data (taking advantage of faster accelerator-to-accelerator connectors, such as
 *  NVLink), or from the CPU memory if no other candidate is found.
 *  The copies are not issued here: the flows to transfer are marked in @p transfer_mask,
 *  and the caller must issue their transfers, even if an error is returned (see
 *  parsec_device_kernel_push()).
 *
 *  @returns
 *     a positive number: the number of data to be moved.
 *     0: all data is already available on the device.
 *     a negative parsec_hook_return_t (or PARSEC_DEVICE_TASK_STARVED) if the task
 *     cannot be pushed now.
 */
static int
parsec_device_kernel_push_task( parsec_device_gpu_module_t      *gpu_device,
                                parsec_execution_stream_t       *es,
                                parsec_gpu_task_t               *gpu_task,
                                parsec_gpu_exec_stream_t        *gpu_stream,
                                uint32_t                        *transfer_mask )
{
    parsec_task_t *this_task = gpu_task->ec;
    const parsec_flow_t *flow;
    int ret = 0, input_stream_work = 0;
#if defined(PARSEC_DEBUG_NOISIER)
    char tmp[MAX_TASK_STRLEN];
#endif

    /* If no changes were made to the available memory/data state, avoid
     * immediately rewalking the same reservation path. This shortcut is safe
     * only if every state change that can make a previous reservation failure
     * succeed bumps data_avail_epoch. In particular, transfer completion must
     * bump the epoch, otherwise a task that deferred readiness after seeing
     * UNDER_TRANSFER can livelock here without re-entering reserve_space().
     */
    if( gpu_task->last_data_check_epoch == gpu_device->data_avail_epoch )
        return PARSEC_HOOK_RETURN_AGAIN;
    PARSEC_DEBUG_VERBOSE(10, parsec_gpu_output_stream,
                         "GPU[%d:%s]: Try to Push %s",
                         gpu_device->super.device_index, gpu_device->super.name,
                         parsec_device_describe_gpu_task(tmp, MAX_TASK_STRLEN, gpu_task) );

    if( PARSEC_GPU_TASK_TYPE_PREFETCH == gpu_task->task_type ) {
        if( NULL == gpu_task->ec->data[0].data_in->original ) {
            /* The PREFETCH order comes after the copy was detached and released, ignore it */
            PARSEC_DEBUG_VERBOSE(3, parsec_gpu_output_stream,
                                 "GPU[%d:%s]: %s has been released already, destroying prefetch request",
                                 gpu_device->super.device_index, gpu_device->super.name,
                                 parsec_device_describe_gpu_task(tmp, MAX_TASK_STRLEN, gpu_task));
            parsec_device_release_resources_prefetch_task(gpu_device, &gpu_task);
            return PARSEC_HOOK_RETURN_ASYNC;
        }
        if( NULL != gpu_task->ec->data[0].data_in->original->device_copies[gpu_device->super.device_index] &&
            gpu_task->ec->data[0].data_in->original->owner_device == gpu_device->super.device_index ) {
            /* There is already a copy of this data in the GPU */
            PARSEC_DEBUG_VERBOSE(3, parsec_gpu_output_stream,
                                 "GPU[%d:%s]: %s data_copy at index %d is %p, destroying prefetch request",
                                 gpu_device->super.device_index, gpu_device->super.name,
                                 parsec_device_describe_gpu_task(tmp, MAX_TASK_STRLEN, gpu_task),
                                 gpu_device->super.device_index,
                                 gpu_task->ec->data[0].data_in->original->device_copies[gpu_device->super.device_index]);
            parsec_device_release_resources_prefetch_task(gpu_device, &gpu_task);
            return PARSEC_HOOK_RETURN_ASYNC;
        }
    }

    /* A task that needs more memory than the device has can never be satisfied, however
     * much is evicted or written back: parking it would only keep the manager busy
     * forever. A prefetch is advice, and is dropped. A task that has to run is declined
     * like a body that refuses the device: it goes on with another incarnation, and only
     * a task with none left has nowhere to go.
     *
     * Nothing was reserved for it yet, so there is nothing to give back: the load it
     * was charged and the choice of the device are all it holds here. */
    if( parsec_device_task_exceeds_pool(gpu_device, gpu_task) ) {
        char task_name[MAX_TASK_STRLEN];

        if( PARSEC_GPU_TASK_TYPE_PREFETCH == gpu_task->task_type ) {
            PARSEC_DEBUG_VERBOSE(3, parsec_gpu_output_stream,
                                 "GPU[%d:%s]: %s needs more memory than the device has, destroying prefetch request",
                                 gpu_device->super.device_index, gpu_device->super.name,
                                 parsec_device_describe_gpu_task(tmp, MAX_TASK_STRLEN, gpu_task));
            parsec_device_release_resources_prefetch_task(gpu_device, &gpu_task);
            return PARSEC_HOOK_RETURN_ASYNC;
        }
        parsec_task_snprintf(task_name, MAX_TASK_STRLEN, this_task);
        if( parsec_device_task_has_other_incarnation(gpu_task) ) {
            parsec_warning("GPU[%d:%s]: %s needs more memory than the device has "
                           "(the copies not owned by PaRSEC are not counted), falling back to another incarnation",
                           gpu_device->super.device_index, gpu_device->super.name, task_name);
            this_task->chore_mask &= ~(1 << this_task->selected_chore);
            parsec_device_task_leaves_device(gpu_device, this_task);
            /* The task is on its way to another incarnation, and no longer ours to touch */
            __parsec_reschedule(es, this_task);
            return PARSEC_HOOK_RETURN_ASYNC;
        }
        /* Report it here, where the task is known: what the manager returns goes to the
         * thread that happened to become the manager, which may be running another task. */
        parsec_fatal("GPU[%d:%s]: %s needs more memory than the device has "
                     "(the copies not owned by PaRSEC are not counted), and has no other incarnation to run on",
                     gpu_device->super.device_index, gpu_device->super.name, task_name);
        return PARSEC_HOOK_RETURN_ERROR;
    }

    /* Do we have enough available memory on the GPU to hold the input and output data ? */
    ret = parsec_device_data_reserve_space( gpu_device, gpu_task );
    if( ret < 0 ) {
        gpu_task->last_data_check_epoch = gpu_device->data_avail_epoch;
        return ret;
    }
    /* Two passes over the flows, the concurrent writes go last. Their data stays on the device between
     * the tasks sharing it, so only the other flows can make a push fail and be retried. Staged last,
     * the concurrent flows are counted as writers once, however many attempts the push took. */
    const uint32_t nb_flows = gpu_task->nb_flows;  /* not this_task->task_class->nb_flows */
    uint32_t concurrent_writes = 0;
    for( uint32_t step = 0; step < 2 * nb_flows; step++ ) {
        const uint32_t i = step % nb_flows;
        const int concurrent_pass = (step >= nb_flows);

        flow = gpu_task->flow_info[i].flow;
        /* First pass: the other flows, second pass: the concurrent writes */
        if( (0 != (PARSEC_FLOW_CONCURRENT_WRITE & flow->flow_flags)) != concurrent_pass ) continue;
        /* Skip CTL flows */
        if(PARSEC_FLOW_ACCESS_NONE == (PARSEC_FLOW_ACCESS_MASK & flow->flow_flags)) continue;

        /* Make sure data_in is not NULL */
        if( NULL == this_task->data[i].data_in ) continue;

        /* If there is already a GPU data copy (set by reserve_device_space), and this copy
         * is not parsec-owned, don't stage in. The reservation already counted this
         * task among its readers, exactly as for a copy of our own, and the pop
         * gives that reader back without handing the copy to PaRSEC's LRU.
         */
        if( NULL != this_task->data[i].data_out &&
            (0 == (this_task->data[i].data_out->flags & PARSEC_DATA_FLAG_PARSEC_OWNED) ) ) {
            if( PARSEC_DATA_STATUS_UNDER_TRANSFER == this_task->data[i].data_out->data_transfer_status ) {
                /* Non-owned copies are not staged by PaRSEC, but an existing
                 * under-transfer marker still means the input stream has work
                 * ordered before this task. Record the event and let stream
                 * ordering protect the access.
                 */
                input_stream_work++;
            }
            continue;
        }

        /* An empty input is not a reason to stop here: the device it lives on
         * may have emptied it to make room, in which case its value is on the
         * host mirror and the stage in reads it from there, or defers.
         */
        PARSEC_DEBUG_VERBOSE(20, parsec_gpu_output_stream,
                             "GPU[%d:%s]:\t\tIN  Data of %s <%x> on GPU",
                             gpu_device->super.device_index, gpu_device->super.name, flow->name,
                             this_task->data[i].data_out->original->key);
        ret = parsec_device_data_stage_in( gpu_device, flow,
                                           &(this_task->data[i]), gpu_task, gpu_stream, transfer_mask );
        if( ret < 0 ) {
            /* Transfers already decided for earlier flows are left in *transfer_mask:
             * those flows are already marked UNDER_TRANSFER, and the caller must issue
             * a matching physical copy for them before propagating this error/retry.
             *
             * On a retry (AGAIN/NEXT) nothing releases that state here: complete_stage
             * is only set once the whole push succeeds, so parsec_device_callback_complete_push
             * does not run for this attempt. The destination copies stay UNDER_TRANSFER and
             * the source readers stay held until the task is pushed again. On that push the
             * flows take the already-under-transfer branch of parsec_device_data_stage_in
             * without re-issuing a copy, and the completion callback of the successful push
             * clears the state. With AGAIN the flushed copies are covered by the event
             * progress_stream records for this attempt; with NEXT no event is recorded, so
             * this is only safe because the input stream is in-order and the event recorded
             * by the later successful push covers the copies issued here. */
            return ret;
        }
        /* A positive return means either a transfer was submitted, or an
         * already-submitted transfer for this input is still ordered before us
         * on the input stream. In both cases the push stage must record an
         * event before the task can advance to execution.
         */
        input_stream_work += ret;
        if( concurrent_pass ) concurrent_writes |= (1U << i);
    }
    for( uint32_t i = 0; i < nb_flows; i++ ) {
        if( concurrent_writes & (1U << i) ) {
            parsec_gpu_register_writer(gpu_task, i);
        }
    }
    PARSEC_DEBUG_VERBOSE(10, parsec_gpu_output_stream,
                         "GPU[%d:%s]: Push task %s DONE",
                         gpu_device->super.device_index, gpu_device->super.name,
                         parsec_task_snprintf(tmp, MAX_TASK_STRLEN, this_task));
    gpu_task->complete_stage = parsec_device_callback_complete_push;
#if defined(PARSEC_PROF_TRACE)
    gpu_task->prof_stage_key_end = -1; /* We do not log that event as the completion of this task */
#endif
    return input_stream_work;
}

/* Gather the tasks of @p ring into @p tasks, which has room for
 * PARSEC_DEVICE_MAX_BATCH_SIZE tasks, and return how many there are. The stage
 * functions may release tasks, so the ring cannot be walked afterwards. The
 * rings reaching the data movement stages are formed under the same bound, which
 * also bounds the tasks of the copy batches built from them.
 */
static inline int
parsec_gpu_task_ring_to_array(parsec_gpu_task_t *ring,
                              parsec_gpu_task_t **tasks)
{
    parsec_gpu_task_t *iter = ring;
    int nb_tasks = 0;

    do {
        if( nb_tasks >= PARSEC_DEVICE_MAX_BATCH_SIZE ) {
            parsec_fatal("ring of GPU task %p holds more than %d tasks",
                         (void*)ring, PARSEC_DEVICE_MAX_BATCH_SIZE);
        }
        tasks[nb_tasks++] = iter;
        iter = (parsec_gpu_task_t*)iter->list_item.list_next;
    } while( iter != ring );
    return nb_tasks;
}

/**
 *  @brief Stage in the data of a ring of tasks. Each task of the ring is handled
 *  by parsec_device_kernel_push_task(), and its outcome stored in its last_status.
 *  The transfers of all tasks are then issued together, merging the copies of the
 *  tasks relying on the default stage_in function into batched copies.
 *
 *  @returns PARSEC_HOOK_RETURN_DONE, the outcome of each task is in its last_status.
 */
static int
parsec_device_kernel_push( parsec_device_gpu_module_t      *gpu_device,
                           parsec_execution_stream_t       *es,
                           parsec_gpu_task_t               *gpu_tasks,
                           parsec_gpu_exec_stream_t        *gpu_stream)
{
    parsec_gpu_task_t *tasks[PARSEC_DEVICE_MAX_BATCH_SIZE];
    uint32_t masks[PARSEC_DEVICE_MAX_BATCH_SIZE];
    int nb_tasks;
    bool starved = false;

    nb_tasks = parsec_gpu_task_ring_to_array(gpu_tasks, tasks);
    for( int t = 0; t < nb_tasks; t++ ) {
        masks[t] = 0;
        if( starved ) {
            /* The tasks of a ring share their incarnation: once one of them found no
             * room on the device, the following ones would most likely starve too.
             * Don't scan the LRU for them before the device state changed, park them
             * with the starved task instead. Going through the early exit of
             * parsec_device_kernel_push_task() would return AGAIN, and if nothing was
             * queued they would come straight back here.
             */
            tasks[t]->last_status = PARSEC_DEVICE_TASK_STARVED;
            continue;
        }
        tasks[t]->last_status = parsec_device_kernel_push_task(gpu_device, es, tasks[t], gpu_stream, &masks[t]);
        starved = starved || (PARSEC_DEVICE_TASK_STARVED == tasks[t]->last_status);
    }
    parsec_device_issue_transfers(gpu_device, gpu_stream, tasks, masks, nb_tasks,
                                  true, PARSEC_HOOK_RETURN_ERROR);
    return PARSEC_HOOK_RETURN_DONE;
}

/**
 * @brief Prepare a task for execution on the GPU. Invoke the task submission
 * body, then start execution profiling for every member of the finalized ring.
 * Upon return from the body, handle the task state machine, including AGAIN
 * continuations and ASYNC ownership transfer.
 * @returns An error if anything unexpected came out of the task submission body, otherwise
 */
static int
parsec_device_kernel_exec( parsec_device_gpu_module_t      *gpu_device,
                           parsec_execution_stream_t       *es,
                           parsec_gpu_task_t               *gpu_task,
                           parsec_gpu_exec_stream_t        *gpu_stream)
{
    parsec_advance_task_function_t progress_fct = gpu_task->submit;
    parsec_task_t* this_task = gpu_task->ec;
    int rc;
#if defined(PARSEC_PROF_TRACE)
    int continuing_batch;
#endif

#if defined(PARSEC_DEBUG) || defined(PARSEC_DEBUG_NOISIER)
    if( 0 != parsec_device_inject_disable ) {
        static int32_t nb_submitted = 0;
        if( parsec_atomic_fetch_inc_int32(&nb_submitted) + 1 == parsec_device_inject_disable ) {
            /* Decline the device exactly once, as an unsupported kernel would, so
             * the fallback onto another incarnation is exercised on hardware that
             * otherwise runs every kernel successfully. */
            return PARSEC_HOOK_RETURN_DISABLE;
        }
    }
#endif  /* defined(PARSEC_DEBUG) || defined(PARSEC_DEBUG_NOISIER) */

#if defined(PARSEC_DEBUG_NOISIER)
    char tmp[MAX_TASK_STRLEN];
    PARSEC_DEBUG_VERBOSE(10, parsec_gpu_output_stream, "GPU[%d:%s]:\tEnqueue on device %s stream %s"     ,
                         gpu_device->super.device_index, gpu_device->super.name, parsec_task_snprintf(tmp, MAX_TASK_STRLEN,
                         (parsec_task_t *) this_task), gpu_stream->name);
#endif /* defined(PARSEC_DEBUG_NOISIER) */
    (void)es;
#if defined(PARSEC_DEBUG_PARANOID)
    const parsec_flow_t *flow;
    for( uint i = 0; i < gpu_task->nb_flows  /* this_task->task_class->nb_flows */; i++ ) {
        /* Make sure data_in is not NULL */
        if( NULL == this_task->data[i].data_in ) continue;

        flow = gpu_task->flow_info[i].flow;
        if(PARSEC_FLOW_ACCESS_NONE == (PARSEC_FLOW_ACCESS_MASK & flow->flow_flags)) continue;
        if( 0 == (this_task->data[i].data_out->flags & PARSEC_DATA_FLAG_PARSEC_OWNED) ) continue;
        /* An input still being filled is invalid until the transfer ends, and
         * no kernel may run on it. A valid copy that is under transfer is being
         * read out by a write-back, which does not get in the way of a body that
         * only reads it. */
        assert( (this_task->data[i].data_out->data_transfer_status != PARSEC_DATA_STATUS_UNDER_TRANSFER) ||
                ((0 == (PARSEC_FLOW_ACCESS_WRITE & flow->flow_flags)) &&
                 (PARSEC_DATA_COHERENCY_INVALID != this_task->data[i].data_out->coherency_state)) );
    }
#endif /* defined(PARSEC_DEBUG_PARANOID) */

    /* New submissions start from a clean singleton so stale release-mode list
     * links cannot be mistaken for a batch. AGAIN is different: its ring is
     * the submit hook's continuation state and must be passed back intact.
     */
#if defined(PARSEC_PROF_TRACE)
    /* A committed non-singleton AGAIN ring was fully accounted when it first
     * yielded. Avoid rescanning every member on each coroutine progress step.
     */
    continuing_batch = (PARSEC_HOOK_RETURN_AGAIN == gpu_task->last_status) &&
                       !parsec_gpu_task_is_singleton(gpu_task);
#endif
    if( PARSEC_HOOK_RETURN_AGAIN != gpu_task->last_status ) {
        PARSEC_LIST_ITEM_SINGLETON(&gpu_task->list_item);
    }

    (void)this_task;
    rc = progress_fct( gpu_device, gpu_task, gpu_stream );
#if defined(PARSEC_PROF_TRACE)
    if( !continuing_batch &&
        ((rc >= 0) || (PARSEC_HOOK_RETURN_AGAIN == rc)) ) {
        /* The hook has finalized the submitted ring. Start every new logical
         * member here so generated and user-defined hooks share one policy.
         */
        parsec_gpu_profile_exec_ring_start(gpu_stream, gpu_task);
    }
#endif
    gpu_task->last_status = rc;
    /* Empty-stage event skipping is only valid for input/output streams.
     * A non-negative kernel submit result means the execution stream needs an
     * event, even when the submit hook itself returned HOOK_DONE.
     */
    if( rc < 0 )
        return rc;
    return 1;
}

/**
 * @brief Does this flow write the host mirror back when the task pops?
 *
 * The mirror is taken in the pop and handed back in the epilog, so both have
 * to agree on which flows have one to take.
 */
static inline int
parsec_device_flow_pushes_out(const parsec_gpu_task_t *gpu_task, uint32_t i)
{
    const parsec_task_t *this_task = gpu_task->ec;

    if( 0 == (gpu_task->pushout & (1 << i)) ) return 0;
    if( NULL == this_task->data[i].data_in ) return 0;
    if( NULL == this_task->data[i].data_out ) return 0;
    if( !(gpu_task->flow_info[i].flow->flow_flags & PARSEC_FLOW_ACCESS_WRITE) ) return 0;
    return 0 != (this_task->data[i].data_out->flags & PARSEC_DATA_FLAG_PARSEC_OWNED);
}

/**
 * @brief Hand back the host mirrors a pop had taken, for the flows in @p mask.
 */
static void
parsec_device_pushout_release_mirrors(const parsec_gpu_task_t *gpu_task, uint32_t mask)
{
    for( uint32_t i = 0; i < gpu_task->nb_flows; i++ ) {
        if( 0 == (mask & (1U << i)) ) continue;
        (void)parsec_atomic_fetch_add_int32(
                  &gpu_task->ec->data[i].data_out->original->device_copies[0]->readers,
                  PARSEC_DEVICE_DATA_COPY_ATOMIC_SENTINEL);
    }
}

/**
 *  This function schedule the move of all the modified data for a
 *  specific task from the GPU memory into the main memory.
 *  The copies are not issued here: the flows to transfer are marked in
 *  @p transfer_mask, and the caller must issue their transfers.
 *
 *  Returns: HOOK_DISABLE if any error occurred.
 *           positive: the number of data to be moved.
 */
static int
parsec_device_kernel_pop_task( parsec_device_gpu_module_t   *gpu_device,
                               parsec_execution_stream_t    *es,
                               parsec_gpu_task_t            *gpu_task,
                               parsec_gpu_exec_stream_t     *gpu_stream,
                               uint32_t                     *transfer_mask )
{
    parsec_task_t *this_task = gpu_task->ec;
    parsec_gpu_data_copy_t     *gpu_copy;
    parsec_data_t              *original;
    size_t                      span;
    const parsec_flow_t        *flow;
    int return_code = 0, how_many = 0, update_data_epoch = 0;
    uint32_t claimed_mirrors = 0;  /* the host mirrors this pop took for its pushouts */
#if defined(PARSEC_DEBUG_NOISIER)
    char tmp[MAX_TASK_STRLEN];
#endif

    (void)gpu_stream;  /* only used for tracing */

    if (gpu_task->task_type == PARSEC_GPU_TASK_TYPE_D2HTRANSFER) {
        for( int i = 0; i < this_task->locals[0].value; i++ ) {
            gpu_copy = this_task->data[i].data_out;
            /* If the gpu copy is not owned by parsec, we don't manage it at all */
            if( 0 == (gpu_copy->flags & PARSEC_DATA_FLAG_PARSEC_OWNED) ) continue;
            original = gpu_copy->original;
            parsec_atomic_lock(&original->lock);
            /* Background D2H cleanup has no successor flow to query for an
             * arena/datatype, so it can only use an already-existing host
             * mirror. Task pushout below can materialize a missing mirror from
             * the receiving flow metadata.
             */
            parsec_data_copy_t *cpu_copy = original->device_copies[0];
            if( NULL == cpu_copy ) {
                parsec_atomic_unlock(&original->lock);
                parsec_warning("GPU[%d:%s]: unable to find host mirror for D2H transfer of copy %p\n",
                               gpu_device->super.device_index, gpu_device->super.name, gpu_copy);
                return_code = PARSEC_HOOK_RETURN_DISABLE;
                goto release_and_return_error;
            }
            assert(cpu_copy->data_transfer_status != PARSEC_DATA_STATUS_UNDER_TRANSFER);
            cpu_copy->data_transfer_status = PARSEC_DATA_STATUS_UNDER_TRANSFER;
            parsec_atomic_unlock(&original->lock);
            assert(i < MAX_PARAM_COUNT);
            /* Sanity check: MAX_PARAM_COUNT may be increased to accommodate more parameters,
             * but the transfer_mask must still be able to represent all of them.
             */
            assert(i < (sizeof(*transfer_mask)*8));
            *transfer_mask |= (1U << i);
            how_many++;
        }
        return how_many;
    }

    if (gpu_task->task_type == PARSEC_GPU_TASK_TYPE_EVACUATE) {
        /* The cleanout already picked the flows, made their mirrors and took
         * them; all that is left is to have the transfers issued. */
        *transfer_mask = gpu_task->pushout;
        for( uint32_t i = 0; i < gpu_task->nb_flows; i++ ) {
            if( gpu_task->pushout & (1U << i) ) how_many++;
        }
        return how_many;
    }

    if (gpu_task->task_type == PARSEC_GPU_TASK_TYPE_D2D_COMPLETE) {
        /* Hand back the reader the sender left on the copy. The copy may have
         * been detached from its data since the command was queued, which is why
         * the data comes from the command and not from the copy. */
        parsec_data_t *kept_data = gpu_task->kept_data;
        int current_readers;

        gpu_copy = this_task->data[0].data_out;
        gpu_task->kept_data = NULL;
        /* A copy with no data was detached before the command was made, and
         * nothing is left to protect it from. */
        if( NULL != kept_data ) parsec_atomic_lock(&kept_data->lock);
        current_readers = parsec_device_flow_release_data_out(gpu_device, gpu_task, 0, 1);
        assert(current_readers >= 0);
        if( (current_readers < 0) || (0 != current_readers) ||
            (0 == (gpu_copy->flags & PARSEC_DATA_FLAG_PARSEC_OWNED)) ) {
            if( NULL != kept_data ) {
                parsec_atomic_unlock(&kept_data->lock);
                PARSEC_OBJ_RELEASE(kept_data);
            }
            return 0;
        }
        gpu_device->data_avail_epoch++;
        if( NULL != kept_data ) {
            parsec_atomic_unlock(&kept_data->lock);
            /* Losing its last reader is the moment a self-contained input can be
             * seen to have run out of uses (see below). The command's reference
             * is the one the call needs, and gives back. */
            parsec_data_release_self_contained_data_ext(kept_data, 1);
        }
        return 0;
    }

    PARSEC_DEBUG_VERBOSE(10, parsec_gpu_output_stream,
                        "GPU[%d:%s]: Try to Pop %s",
                        gpu_device->super.device_index, gpu_device->super.name,
                        parsec_task_snprintf(tmp, MAX_TASK_STRLEN, this_task) );

    size_t pending_bytes = 0;

    /* A pushout overwrites the host mirror, and there is only one of those per
     * data, so a reader holding the value it currently carries would see its
     * bytes change underneath. Take every mirror this task is about to write
     * before staging any of them out, rather than only looking: readers are
     * counted without the data lock, so looking would leave room for one to
     * arrive between the look and the transfer. Once a transfer is enqueued it
     * cannot be taken back, so a mirror we cannot take sends the whole pop
     * back for a later round, before anything here has changed.
     */
    for( uint32_t i = 0; i < gpu_task->nb_flows; i++ ) {
        parsec_data_copy_t *busy_cpu_copy;

        if( !parsec_device_flow_pushes_out(gpu_task, i) ) continue;
        busy_cpu_copy = this_task->data[i].data_out->original->device_copies[0];
        /* A mirror this pop has yet to create is out of everybody's reach, so
         * it is taken where it is made instead. */
        if( NULL == busy_cpu_copy ) continue;
        if( parsec_atomic_cas_int32(&busy_cpu_copy->readers, 0,
                                    -PARSEC_DEVICE_DATA_COPY_ATOMIC_SENTINEL) ) {
            claimed_mirrors |= (1U << i);
            continue;
        }
        PARSEC_DEBUG_VERBOSE(10, parsec_gpu_output_stream,
                             "GPU[%d:%s]:\tDelay the pop of %s: host copy %p of flow %d has %d reader(s)",
                             gpu_device->super.device_index, gpu_device->super.name,
                             parsec_task_snprintf(tmp, MAX_TASK_STRLEN, this_task),
                             busy_cpu_copy, i, busy_cpu_copy->readers);
        parsec_device_pushout_release_mirrors(gpu_task, claimed_mirrors);
        return PARSEC_HOOK_RETURN_NEXT;
    }

    for( uint32_t i = 0; i < gpu_task->nb_flows  /* not this_task->task_class->nb_flows */; i++ ) {
        /* We need to manage all data that has been used as input, even if they were read only */

        /* Make sure data_in is not NULL */
        if( NULL == this_task->data[i].data_in ) continue;

        flow = gpu_task->flow_info[i].flow;
        if( PARSEC_FLOW_ACCESS_NONE == (PARSEC_FLOW_ACCESS_MASK & flow->flow_flags) )  continue;  /* control flow */

        gpu_copy = this_task->data[i].data_out;

        original = gpu_copy->original;
        span = gpu_task->flow_info[i].flow_span;

        assert( this_task->data[i].data_in == NULL || original == this_task->data[i].data_in->original );

        parsec_atomic_lock(&original->lock);
        /* The reader goes back here, and with it the device is free to reclaim
         * the copy, but the task is not completed yet: its successors are handed
         * the copy only when it is. Keep it alive until then. */
        parsec_device_flow_hold_data_out(gpu_task, i);
        /* The task stops using this copy here, whichever way it was accessing
         * it. A copy it only wrote to is nobody's to take back before this
         * point either. */
        int current_readers = parsec_device_flow_release_data_out(gpu_device, gpu_task, i,
                                                                  !(flow->flow_flags & PARSEC_FLOW_ACCESS_WRITE));
        if( current_readers < 0 ) {
            /* Every task that got this far was handed this copy by a
             * reservation, which is where it started counting as a reader. */
            PARSEC_DEBUG_VERBOSE(10, parsec_gpu_output_stream,
                                 "GPU[%d:%s]: While trying to Pop %s, gpu_copy %p [ref_count %d] on flow %d with original %p was not counted as a reader",
                                 gpu_device->super.device_index, gpu_device->super.name,
                                 parsec_task_snprintf(tmp, MAX_TASK_STRLEN, this_task),
                                 gpu_copy, gpu_copy->super.super.obj_reference_count,
                                 i, original);
            assert(0);
        }
        if( flow->flow_flags & PARSEC_FLOW_ACCESS_READ ) {
            /* Non-owned copies may be used as GPU inputs, but their lifetime is
             * not managed through PaRSEC's device LRUs. After balancing readers,
             * leave ownership, availability, and reclamation to the external owner.
             */
            if( 0 == (gpu_copy->flags & PARSEC_DATA_FLAG_PARSEC_OWNED) ) {
                parsec_atomic_unlock(&original->lock);
                continue;
            }
            if( (0 == current_readers) && !(flow->flow_flags & PARSEC_FLOW_ACCESS_WRITE) ) {
                PARSEC_DEBUG_VERBOSE(20, parsec_gpu_output_stream,
                                     "GPU[%d:%s]:\tMake read-only copy %p [ref_count %d] available on flow %s",
                                     gpu_device->super.device_index, gpu_device->super.name, gpu_copy, gpu_copy->super.super.obj_reference_count, flow->name);
                update_data_epoch = 1;
                parsec_atomic_unlock(&original->lock);
                /* Losing its last reader is the only moment a self-contained
                 * input can be seen to have run out of uses: it has no data
                 * collection to be reached from, so a copy left on a device LRU
                 * keeps its memory until the process ends. Offer the data for
                 * release, which is a no-op unless nothing but its own copies
                 * still reference it.
                 */
                parsec_data_release_self_contained_data(original);
                continue;  /* done with this element, go for the next one */
            }
            PARSEC_DEBUG_VERBOSE(20, parsec_gpu_output_stream,
                                 "GPU[%d:%s]:\tread copy %p [ref_count %d] on flow %s has readers (%i)",
                                 gpu_device->super.device_index, gpu_device->super.name, gpu_copy, gpu_copy->super.super.obj_reference_count, flow->name, current_readers);
        }
        /* Non-owned copies may be used as GPU inputs, but their lifetime is not
         * managed through PaRSEC's device LRUs. Write-only users did not acquire
         * a reader above, so leave ownership, write-back, and reclamation to the
         * external owner.
         */
        if( 0 == (gpu_copy->flags & PARSEC_DATA_FLAG_PARSEC_OWNED) ) {
            parsec_atomic_unlock(&original->lock);
            continue;
        }
        if( flow->flow_flags & PARSEC_FLOW_ACCESS_WRITE ) {
            assert( gpu_copy == parsec_data_get_copy(gpu_copy->original, gpu_device->super.device_index) );

            PARSEC_DEBUG_VERBOSE(20, parsec_gpu_output_stream,
                                "GPU[%d:%s]:\tOUT Data copy %p [ref_count %d] for flow %s",
                                gpu_device->super.device_index, gpu_device->super.name, gpu_copy, gpu_copy->super.super.obj_reference_count, flow->name);

            /* Stage the transfer of the data back to main memory */
            gpu_device->super.required_data_out += span;
            assert( ((parsec_list_item_t*)gpu_copy)->list_next == (parsec_list_item_t*)gpu_copy );
            assert( ((parsec_list_item_t*)gpu_copy)->list_prev == (parsec_list_item_t*)gpu_copy );

            assert( PARSEC_DATA_COHERENCY_OWNED == gpu_copy->coherency_state );
            if( gpu_task->pushout & (1 << i) ) {
                parsec_data_copy_t *cpu_copy;
                original = gpu_copy->original;
                /* Pushout means the runtime needs a host-visible copy after
                 * this GPU task. For self-contained temporaries, the original
                 * CPU copy may have been released earlier when it no longer
                 * had local successors. Materialize the mirror lazily instead
                 * of assuming device_copies[0] survived the GPU propagation.
                 */
                cpu_copy = parsec_device_gpu_ensure_host_mirror(es, this_task, flow, gpu_copy);
                if( NULL == cpu_copy ) {
                    parsec_warning("GPU[%d:%s]: unable to create host mirror for data <%s:%x> copy %p\n",
                                   gpu_device->super.device_index, gpu_device->super.name,
                                   flow->name, original->key, gpu_copy);
                    return_code = PARSEC_HOOK_RETURN_DISABLE;
                    parsec_atomic_unlock(&original->lock);
                    goto release_and_return_error;
                }
                if( 0 == (claimed_mirrors & (1U << i)) ) {
                    /* There was no mirror to take when this pop started, so the
                     * one we just made is still out of everybody's reach. */
                    int taken = parsec_atomic_cas_int32(&cpu_copy->readers, 0,
                                                        -PARSEC_DEVICE_DATA_COPY_ATOMIC_SENTINEL);
                    assert(taken); (void)taken;
                    claimed_mirrors |= (1U << i);
                }
                PARSEC_DEBUG_VERBOSE(10, parsec_gpu_output_stream,
                                    "GPU[%d:%s]:\tMove D2H data <%s:%x> copy %p [ref_count %d] -- D:%p -> H:%p requested",
                                    gpu_device->super.device_index, gpu_device->super.name, flow->name, original->key, gpu_copy, gpu_copy->super.super.obj_reference_count,
                                     (void*)gpu_copy->device_private, cpu_copy->device_private);
#if defined(PARSEC_PROF_TRACE)
                if( gpu_stream->prof_event_track_enable ) {
                    if(gpu_device->trackable_events & PARSEC_PROFILE_GPU_TRACK_DATA_OUT) {
                        parsec_profile_data_collection_info_t info;
                        if( NULL != original->dc ) {
                            info.desc    = original->dc;
                            info.data_id = original->key;
                        } else {
                            info.desc    = (parsec_dc_t*)original;
                            info.data_id = -1;
                        }
                        gpu_task->prof_stage_key_end = parsec_gpu_moveout_key_end;
                        gpu_task->prof_stage_object_id = this_task->taskpool->taskpool_id;
                        gpu_task->prof_event_id = this_task->task_class->key_functions->key_hash(this_task->task_class->make_key(this_task->taskpool, this_task->locals), NULL);
                        PARSEC_PROFILING_TRACE(gpu_stream->profiling,
                                               parsec_gpu_moveout_key_start,
                                               gpu_task->prof_event_id,
                                               gpu_task->prof_stage_object_id,
                                               &info);
                    } else {
                        gpu_task->prof_stage_key_end = -1;
                    }
                }
#endif
                /* Defer the actual transfer: accumulate this flow into transfer_mask,
                 * the caller issues the transfers of all flows (and tasks) at once. The
                 * cpu_copy is marked as under transfer here, while we still hold this
                 * flow's original->lock. */
                assert(cpu_copy->data_transfer_status != PARSEC_DATA_STATUS_UNDER_TRANSFER);
                assert(flow->flow_index < MAX_PARAM_COUNT);
                assert(flow->flow_index < (sizeof(*transfer_mask)*8));
                *transfer_mask |= (1U << flow->flow_index);
                cpu_copy->data_transfer_status = PARSEC_DATA_STATUS_UNDER_TRANSFER;
                pending_bytes += span; /* TODO: not hardcoded, use datatype size */
                how_many++;
            } else {
                /* Concurrent writers share this copy, and each of the others still holds the reader its reservation took */
                assert( (0 != (PARSEC_FLOW_CONCURRENT_WRITE & flow->flow_flags)) || (0 == gpu_copy->readers) );
            }
        }
        parsec_atomic_unlock(&original->lock);
    }

    if( *transfer_mask != 0 ) {
        gpu_device->super.data_out_to_host += pending_bytes;
    }

  release_and_return_error:
    if( return_code < 0 ) {
        /* The epilog that would hand these back is never reached on this way
         * out, and a mirror nobody gives back is one nobody can ever read. */
        parsec_device_pushout_release_mirrors(gpu_task, claimed_mirrors);
    }
    if( update_data_epoch ) {
        gpu_device->data_avail_epoch++;
    }
    PARSEC_DEBUG_VERBOSE(10, parsec_gpu_output_stream,
                         "GPU[%d:%s]: Pop %s DONE (return %d data epoch %"PRIu64")",
                         gpu_device->super.device_index, gpu_device->super.name,
                         parsec_task_snprintf(tmp, MAX_TASK_STRLEN, this_task), return_code < 0 ? return_code: how_many, gpu_device->data_avail_epoch );

    return (return_code < 0 ? return_code : how_many);
}

/**
 *  @brief Stage out the data of a ring of tasks. Each task of the ring is handled
 *  by parsec_device_kernel_pop_task(), and its outcome stored in its last_status.
 *  The transfers of all tasks are then issued together, merging the copies of the
 *  tasks relying on the default stage_out function into batched copies.
 *
 *  @returns PARSEC_HOOK_RETURN_DONE, the outcome of each task is in its last_status.
 */
static int
parsec_device_kernel_pop( parsec_device_gpu_module_t   *gpu_device,
                          parsec_execution_stream_t    *es,
                          parsec_gpu_task_t            *gpu_tasks,
                          parsec_gpu_exec_stream_t     *gpu_stream)
{
    parsec_gpu_task_t *tasks[PARSEC_DEVICE_MAX_BATCH_SIZE];
    uint32_t masks[PARSEC_DEVICE_MAX_BATCH_SIZE];
    int nb_tasks;

    nb_tasks = parsec_gpu_task_ring_to_array(gpu_tasks, tasks);
    for( int t = 0; t < nb_tasks; t++ ) {
        masks[t] = 0;
        tasks[t]->last_status = parsec_device_kernel_pop_task(gpu_device, es, tasks[t], gpu_stream, &masks[t]);
        if( tasks[t]->last_status < 0 ) {
            masks[t] = 0;  /* nothing is moved out for a task that failed */
        }
    }
    parsec_device_issue_transfers(gpu_device, gpu_stream, tasks, masks, nb_tasks,
                                  false, PARSEC_HOOK_RETURN_DISABLE);
    return PARSEC_HOOK_RETURN_DONE;
}

/**
 * Make sure all data on the device is correctly put back into the queues.
 */
static int
parsec_device_kernel_epilog( parsec_device_gpu_module_t *gpu_device,
                             parsec_gpu_task_t          *gpu_task )
{
    parsec_task_t *this_task = gpu_task->ec;
    parsec_gpu_data_copy_t     *gpu_copy;

#if defined(PARSEC_DEBUG_NOISIER)
    char task_str[MAX_TASK_STRLEN];
    (void)parsec_task_snprintf(task_str, MAX_TASK_STRLEN, this_task);
    PARSEC_DEBUG_VERBOSE(10, parsec_gpu_output_stream,
                         "GPU[%d:%s]: Epilog of %s",
                         gpu_device->super.device_index, gpu_device->super.name, task_str);
#endif

    for( uint32_t i = 0; i < gpu_task->nb_flows  /* not this_task->task_class->nb_flows */; i++ ) {
        /* Make sure data_in is not NULL */
        if( NULL == this_task->data[i].data_in ) continue;

        /* Don't bother if there is no real data (aka. CTL or no output) */
        if(NULL == this_task->data[i].data_out) continue;


        if( !(gpu_task->flow_info[i].flow->flow_flags & PARSEC_FLOW_ACCESS_WRITE) ) {
            /* A read-only flow leaves nothing behind for us to put back */
            continue;
        }

        gpu_copy = this_task->data[i].data_out;

        /* If it is a copy managed by the user, don't bother either */
        if( 0 == (gpu_copy->flags & PARSEC_DATA_FLAG_PARSEC_OWNED) ) continue;
        assert(0 <= gpu_copy->readers);

        /* Other tasks are still writing this copy: the last of them puts it back */
        if( !parsec_gpu_unregister_writer(gpu_task, i, gpu_copy) ) continue;

        if( gpu_task->pushout & (1 << i) ) {
            parsec_data_t *original = gpu_copy->original;
            parsec_gpu_data_copy_t *cpu_copy = original->device_copies[0];
            /* Update the CPU copy to reflect the current status. A mirror that
             * was created for this stage out holds nothing and announces no
             * version, so it is only the copies that do carry a value that are
             * expected to be behind the one they are about to adopt. */
            assert((PARSEC_DATA_COHERENCY_INVALID == cpu_copy->coherency_state) ||
                   (cpu_copy->version < gpu_copy->version));
            cpu_copy->version = gpu_copy->version;
            cpu_copy->coherency_state = PARSEC_DATA_COHERENCY_SHARED;
            gpu_copy->coherency_state = PARSEC_DATA_COHERENCY_SHARED;
            assert(PARSEC_DATA_STATUS_UNDER_TRANSFER == cpu_copy->data_transfer_status);
            cpu_copy->data_transfer_status = PARSEC_DATA_STATUS_COMPLETE_TRANSFER;
            /* The host bytes are final, so the mirror the pop had taken goes
             * back to the readers it was keeping out. */
            assert(-PARSEC_DEVICE_DATA_COPY_ATOMIC_SENTINEL == cpu_copy->readers);
            (void)parsec_atomic_fetch_add_int32(&cpu_copy->readers,
                                                PARSEC_DEVICE_DATA_COPY_ATOMIC_SENTINEL);
            /* The task keeps reporting the GPU copy, which the successors on a
             * device read from directly. The pushout only makes the host copy
             * current for the ones that need it: a task on the host reverts to
             * it in __parsec_execute, and the communication engine reads it in
             * place of a copy it cannot reach (parsec_device_data_copy_pin_value).
             * Self-contained temporaries need their CPU mirror for as long as
             * the GPU copy is propagated.
             */
            parsec_data_protect_cpu_mirror(original);
            PARSEC_DEBUG_VERBOSE(20, parsec_gpu_output_stream,
                                 "GPU[%d:%s]: %s: GPU copy %p [ref_count %d] moved to the read LRU in %s",
                                 gpu_device->super.device_index, gpu_device->super.name, task_str,
                                 gpu_copy, gpu_copy->super.super.obj_reference_count, __func__);
            parsec_list_item_ring_chop((parsec_list_item_t*)gpu_copy);
            PARSEC_LIST_ITEM_SINGLETON(gpu_copy);
            parsec_list_nolock_push_back(&gpu_device->gpu_mem_lru, (parsec_list_item_t*)gpu_copy);
        } else {
            /* No need to detach the GPU copy it does not belong to any lists because it was owned by the task */
            PARSEC_DEBUG_VERBOSE(20, parsec_gpu_output_stream,
                                 "GPU[%d:%s]: %s: GPU copy %p [ref_count %d] moved to the owned LRU in %s",
                                 gpu_device->super.device_index, gpu_device->super.name, task_str,
                                 gpu_copy, gpu_copy->super.super.obj_reference_count, __func__);
            parsec_list_nolock_push_back(&gpu_device->gpu_mem_owned_lru, (parsec_list_item_t*)gpu_copy);
        }
    }
    return 0;
}

/* Give back what the task was charged on the way in and forget the choice.
 * parsec_select_best_device() hands a task that still names a device straight
 * back to it without ever reading chore_mask, which would return a declined
 * incarnation to the device that just declined it.
 */
static void
parsec_device_task_leaves_device( parsec_device_gpu_module_t *gpu_device,
                                  parsec_task_t              *this_task )
{
    if( &gpu_device->super != this_task->selected_device )
        return;
    gpu_device->super.nb_rejected_tasks++;
    parsec_atomic_fetch_add_int64(&gpu_device->super.device_load, -this_task->load);
    assert(gpu_device->super.device_load >= 0);
    this_task->selected_device = NULL;
    this_task->selected_chore = -1;
}

/* Build the write-back of the flows of @p gpu_task marked in @p evacuate_mask.
 * The wrapper borrows the declined execution context, whose data_out still
 * names the device copies to read, and carries a copy of the flow descriptions
 * because the declined wrapper is released as soon as the manager returns.
 */
static parsec_gpu_task_t *
parsec_device_create_evacuate_task( parsec_gpu_task_t *gpu_task,
                                    uint32_t           evacuate_mask )
{
    parsec_gpu_dsl_task_t *dsl_task = PARSEC_OBJ_NEW(parsec_gpu_dsl_task_t);
    parsec_gpu_task_t *evacuate_task = &dsl_task->super;

    for( uint32_t i = 0; i < gpu_task->nb_flows; i++ ) {
        dsl_task->flows[i] = gpu_task->flow_info[i];
    }
    evacuate_task->ec         = gpu_task->ec;
    evacuate_task->task_type  = PARSEC_GPU_TASK_TYPE_EVACUATE;
    evacuate_task->nb_flows   = gpu_task->nb_flows;
    evacuate_task->pushout    = evacuate_mask;
    evacuate_task->stage_out  = &parsec_default_gpu_stage_out;
    /* This one does not enter through parsec_device_kernel_scheduler(), so it
     * never gets the priority its execution context would have lent it. */
    evacuate_task->priority   = gpu_task->priority;
    return evacuate_task;
}

/* The write-back landed: finish what the cleanout left undone for the flows it
 * could not settle on the spot, then hand the task back to the scheduler.
 */
static void
parsec_device_complete_evacuate_task( parsec_device_gpu_module_t *gpu_device,
                                      parsec_execution_stream_t  *es,
                                      parsec_gpu_task_t          *evacuate_task )
{
    parsec_task_t *this_task = evacuate_task->ec;

    for( uint32_t i = 0; i < evacuate_task->nb_flows; i++ ) {
        parsec_data_copy_t *gpu_copy, *cpu_copy;
        parsec_data_t *original;

        if( !(evacuate_task->pushout & (1U << i)) ) continue;

        gpu_copy = this_task->data[i].data_out;
        original = gpu_copy->original;
        parsec_atomic_lock(&original->lock);
        cpu_copy = original->device_copies[0];
        (void)parsec_atomic_fetch_dec_int32(&gpu_copy->readers);
        cpu_copy->version = gpu_copy->version;
        cpu_copy->coherency_state = PARSEC_DATA_COHERENCY_SHARED;
        gpu_copy->coherency_state = PARSEC_DATA_COHERENCY_SHARED;
        cpu_copy->data_transfer_status = PARSEC_DATA_STATUS_COMPLETE_TRANSFER;
        /* The host bytes are final, so the mirror this transfer had taken goes
         * back to the readers that were kept out of it. */
        (void)parsec_atomic_fetch_add_int32(&cpu_copy->readers,
                                            PARSEC_DEVICE_DATA_COPY_ATOMIC_SENTINEL);

        if( 0 != (evacuate_task->flow_info[i].flow->flow_flags & PARSEC_FLOW_ACCESS_WRITE) ) {
            /* Issue #134 */
            parsec_data_copy_detach(original, gpu_copy, gpu_device->super.device_index);
            /* Lie to the engine: the working version of this data is on the CPU */
            this_task->data[i].data_out = cpu_copy;
            /* An in-place RW flow inputs the copy just detached, and the retry
             * reads data_in: move it, and the task's reference, to the mirror. */
            if( gpu_copy == this_task->data[i].data_in ) {
                PARSEC_DATA_COPY_RETAIN(cpu_copy);
                this_task->data[i].data_in = cpu_copy;
                PARSEC_DATA_COPY_RELEASE(gpu_copy);
            }
            if( 0 != (gpu_copy->flags & PARSEC_DATA_FLAG_PARSEC_OWNED) ) {
                parsec_list_nolock_push_back(&gpu_device->gpu_mem_lru, (parsec_list_item_t*)gpu_copy);
            }
        }
        parsec_atomic_unlock(&original->lock);
    }
    gpu_device->data_avail_epoch++;
    parsec_device_task_leaves_device(gpu_device, this_task);
    PARSEC_OBJ_RELEASE(evacuate_task);
    __parsec_reschedule(es, this_task);
}

/** @brief Release the GPU copies of the data used in WRITE mode.
 *
 * @details This function can be used when the GPU task didn't run
 *          to completion on the device (either due to an error, or
 *          simply because the body requested a reexecution on a
 *          different location). It releases the GPU copies of the
 *          output data, allowing them to be reused by the runtime.
 *          This function has the drawback of kicking in too late,
 *          after all data transfers have been completed toward the
 *          device.
 *
 * @param [IN] gpu_device, the GPU device the the task has been
 *             supposed to execute.
 * @param [IN] gpu_task, the task that has been cancelled, and which
 *             needs it's data returned to the runtime.
 * @param [OUT] evacuation, the write-back of the flows whose value this
 *             device alone holds, or NULL when the caller is tearing the
 *             device down and nothing is worth moving.
 * @return 1 if an evacuation was built, in which case the task stays on this
 *             device until it lands, 0 if the task is free to go.
 */
static int
parsec_device_kernel_cleanout( parsec_device_gpu_module_t *gpu_device,
                               parsec_execution_stream_t  *es,
                               parsec_gpu_task_t          *gpu_task,
                               parsec_gpu_task_t         **evacuation )
{
    parsec_task_t *this_task = gpu_task->ec;
    parsec_gpu_data_copy_t     *gpu_copy, *cpu_copy;
    parsec_data_t              *original;
    uint32_t evacuate_mask = 0;
    int data_avail_epoch = 0;

#if defined(PARSEC_DEBUG_NOISIER)
    char tmp[MAX_TASK_STRLEN];
    PARSEC_DEBUG_VERBOSE(10, parsec_gpu_output_stream,
                         "GPU[%d:%s]: Cleanup of %s",
                         gpu_device->super.device_index, gpu_device->super.name,
                         parsec_task_snprintf(tmp, MAX_TASK_STRLEN, this_task) );
#endif

    for( uint32_t i = 0; i < gpu_task->nb_flows  /* not this_task->task_class->nb_flows */; i++ ) {
        const parsec_flow_t *flow = gpu_task->flow_info[i].flow;
        int is_write = (NULL != flow) && (0 != (flow->flow_flags & PARSEC_FLOW_ACCESS_WRITE));

        /* Don't bother if there is no real data (aka. CTL or no output) */
        if(NULL == this_task->data[i].data_out) continue;

        gpu_copy = this_task->data[i].data_out;
        original = gpu_copy->original;
        const int last_writer = parsec_gpu_unregister_writer(gpu_task, i, gpu_copy);
        parsec_atomic_lock(&original->lock);
        /* Last chance to give back what the reservation took: the wrapper is
         * released right after, and its data_out_readers bits with it. */
        (void)parsec_device_flow_release_data_out(gpu_device, gpu_task, i, !is_write);

        if( !last_writer ) {
            /* Other tasks still write this copy: the last one puts it back */
            this_task->data[i].data_out = original->device_copies[0];
            parsec_atomic_unlock(&original->lock);
            continue;
        }

        /* Nothing was staged into this output, so whatever the reservation
         * allocated holds no value, and the kernel never gave it one. Say so
         * before letting go: a copy left announcing a version is one the next
         * task looking for this data on this device will read.
         */
        if( NULL == this_task->data[i].data_in ) {
            if( 0 != (gpu_copy->flags & PARSEC_DATA_FLAG_PARSEC_OWNED) ) {
                gpu_copy->coherency_state = PARSEC_DATA_COHERENCY_INVALID;
                gpu_copy->version = UINT_MAX;
            }
            this_task->data[i].data_out = NULL;
            parsec_atomic_unlock(&original->lock);
            continue;
        }

        /* This flow has an input, so the copy holds a value the retry needs,
         * and wherever the retry lands it reads the flow through the host. A
         * temporary born on the device may have no mirror at all: make one and
         * leave the flow to the write-back, which carries it to the host on the
         * out stream like any other transfer. Nothing else about this flow can
         * be settled until the bytes are there.
         */
        cpu_copy = original->device_copies[0];
        if( NULL == cpu_copy ) {
            int taken;

            if( NULL == evacuation ) {
                /* The device is being disabled and this task will never run
                 * again, so there is nobody left to read what we would move. */
                parsec_atomic_unlock(&original->lock);
                continue;
            }
            cpu_copy = parsec_device_gpu_ensure_host_mirror(es, this_task, flow, gpu_copy);
            if( NULL == cpu_copy ) {
                parsec_fatal("GPU[%d:%s]: cannot bring flow %s of data %p back to the host for a task "
                             "this device declined; the value exists nowhere else.",
                             gpu_device->super.device_index, gpu_device->super.name,
                             (NULL == flow) ? "(none)" : flow->name, original);
            }
            /* The mirror was just made, so it is still out of everybody's
             * reach; take it for the duration of the transfer. */
            taken = parsec_atomic_cas_int32(&cpu_copy->readers, 0,
                                            -PARSEC_DEVICE_DATA_COPY_ATOMIC_SENTINEL);
            assert(taken); (void)taken;
            cpu_copy->data_transfer_status = PARSEC_DATA_STATUS_UNDER_TRANSFER;
            /* The reservation's reader is gone, so count the transfer as one:
             * the copy must survive, and stay off the eviction lists, until it
             * has been read. */
            (void)parsec_atomic_fetch_inc_int32(&gpu_copy->readers);
            evacuate_mask |= (1U << i);
            parsec_atomic_unlock(&original->lock);
            continue;
        }

        if( !is_write ) {
            /* A read-only flow leaves nothing behind for us to put back, but
             * it must not leave the device copy behind as the task's output
             * either. The task is going to complete somewhere else, and its
             * successors are handed whatever data_out names, without the task
             * holding a reference on it: the device copy went back to the LRU
             * above, where it is reclaimed, or superseded by a write on the
             * host, long before they get to it. Hand them the host copy, as
             * for a flow that is written. */
            this_task->data[i].data_out = cpu_copy;
            parsec_atomic_unlock(&original->lock);
            continue;
        }

        /* Issue #134 */
        parsec_data_copy_detach(original, gpu_copy, gpu_device->super.device_index);
        gpu_copy->coherency_state = PARSEC_DATA_COHERENCY_SHARED;

        /**
         * Let's lie to the engine by reporting that working version of this
         * data (aka. the one that GEMM worked on) is now on the CPU.
         */
        this_task->data[i].data_out = cpu_copy;
        /* An in-place RW flow inputs the copy just detached, and the retry
         * reads data_in: move it, and the task's reference, to the mirror. */
        if( gpu_copy == this_task->data[i].data_in ) {
            /* The device's own reference must outlive the task's */
            assert(gpu_copy->super.super.obj_reference_count > 1);
            PARSEC_DATA_COPY_RETAIN(cpu_copy);
            this_task->data[i].data_in = cpu_copy;
            PARSEC_DATA_COPY_RELEASE(gpu_copy);
        }
        if( 0 != (gpu_copy->flags & PARSEC_DATA_FLAG_PARSEC_OWNED) ) {
            parsec_list_nolock_push_back(&gpu_device->gpu_mem_lru, (parsec_list_item_t*)gpu_copy);
        }
        parsec_atomic_unlock(&original->lock);
        data_avail_epoch++;
        PARSEC_DEBUG_VERBOSE(20, parsec_gpu_output_stream,
                             "GPU copy %p [ref_count %d] moved to the read LRU in %s\n",
                             gpu_copy, gpu_copy->super.super.obj_reference_count, __func__);
    }
    if( data_avail_epoch )  /* Update data availability epoch */
        gpu_device->data_avail_epoch++;

    if( 0 != evacuate_mask ) {
        /* The task still has a foot on this device: it keeps its load and its
         * copies until the write-back lands, and only then is it handed back. */
        *evacuation = parsec_device_create_evacuate_task(gpu_task, evacuate_mask);
        return 1;
    }
    parsec_device_task_leaves_device(gpu_device, this_task);
    return 0;
}

/* Reverse in place the chain detached from the pending queue, which comes newest
 * first, so that parsec_heap_push_chain() stamps the FIFO tie-break in arrival
 * order. Take the slot of each prefetch on the way: it came without one (see
 * parsec_device_data_advise()), and the queue is the only place it passes once. */
static parsec_list_item_t *
parsec_gpu_prepare_incoming_tasks(parsec_device_gpu_module_t *gpu_device,
                                  parsec_list_item_t *chain)
{
    parsec_list_item_t *prev = NULL;
    int32_t nb_prefetch = 0;

    while (NULL != chain) {
        parsec_list_item_t *next = (parsec_list_item_t *)chain->list_next;
        if( PARSEC_GPU_TASK_TYPE_PREFETCH == ((parsec_gpu_task_t *)chain)->task_type )
            nb_prefetch++;
        chain->list_next = prev;
        prev = chain;
        chain = next;
    }
    if( 0 != nb_prefetch )
        (void)parsec_atomic_fetch_add_int32(&gpu_device->mutex, nb_prefetch);
    return prev;
}

/* Clean every kernel task in a terminally failed submit batch after its
 * execution stream has been quiesced. Device-wide queue recovery is
 * intentionally left to the failure path rather than hidden here.
 */
static void
parsec_device_kernel_cleanout_ring(parsec_device_gpu_module_t *gpu_device,
                                   parsec_execution_stream_t *es,
                                   parsec_gpu_task_t *ring)
{
    parsec_gpu_task_t *task = ring;

    do {
        if( PARSEC_GPU_TASK_TYPE_KERNEL == task->task_type ) {
            /* No evacuation: the device is going down with its tasks */
            (void)parsec_device_kernel_cleanout(gpu_device, es, task, NULL);
        }
        task = (parsec_gpu_task_t *)task->list_item.list_next;
    } while( task != ring );
}

/* Report whether every member of a declined ring still has an incarnation to
 * fall back on. Retiring a chore mutates the task, so the ring has to be probed
 * before any member is modified: retiring part of a batch and then discovering
 * that another member is stuck would leave the batch half-retired with no way
 * back.
 */
static int
parsec_device_kernel_ring_can_retry_elsewhere(parsec_gpu_task_t *ring)
{
    parsec_gpu_task_t *task = ring;

    do {
        parsec_task_t *ec = task->ec;

        if( (PARSEC_GPU_TASK_TYPE_KERNEL != task->task_type) || (NULL == ec) )
            return 0;
        if( 0 == (ec->chore_mask & ~(1 << ec->selected_chore)) )
            return 0;
        task = (parsec_gpu_task_t *)task->list_item.list_next;
    } while( task != ring );
    return 1;
}

/* Retire the declined incarnation for every member of the ring and hand each
 * execution context back to the scheduler. Only call this once
 * parsec_device_kernel_ring_can_retry_elsewhere() has agreed that no member
 * would be left without an incarnation.
 *
 * A member whose values exist nowhere but on this device is not rescheduled
 * here: it is handed to the write-back collected in @p evacuation, which gives
 * it back once they have reached the host. Returns how many members went that
 * way, which is also the length of the evacuation ring.
 */
static int
parsec_device_kernel_retire_incarnation_ring(parsec_device_gpu_module_t *gpu_device,
                                             parsec_execution_stream_t *es,
                                             parsec_gpu_task_t *ring,
                                             parsec_gpu_task_t **evacuation)
{
    parsec_gpu_task_t *task = ring;
    int nb_evacuations = 0;

    *evacuation = NULL;
    do {
        parsec_task_t *ec = task->ec;
        parsec_gpu_task_t *evacuate_task = NULL;
        char decl[MAX_TASK_STRLEN];

        ec->chore_mask &= ~(1 << ec->selected_chore);
        assert(0 != ec->chore_mask);
        parsec_warning("GPU[%d:%s]: %s cannot run on this device, falling back to another incarnation",
                       gpu_device->super.device_index, gpu_device->super.name,
                       parsec_task_snprintf(decl, MAX_TASK_STRLEN, ec));
        parsec_device_kernel_cleanout(gpu_device, es, task, &evacuate_task);
        /* Advance before rescheduling: ec re-enters the scheduler immediately
         * and must no longer be reachable through this walk.
         */
        task = (parsec_gpu_task_t *)task->list_item.list_next;
        if( NULL != evacuate_task ) {
            parsec_gpu_task_ring_append(evacuation, evacuate_task);
            nb_evacuations++;
        } else {
            __parsec_reschedule(es, ec);
        }
    } while( task != ring );
    return nb_evacuations;
}

/**
 * Give back to the manager tasks that had run out of device memory, now that a
 * write-back has turned dirty blocks into blocks the reservation can evict.
 *
 * At most as many tasks are woken as there are blocks that became reclaimable:
 * waking the whole list on the strength of one write-back only puts the device
 * back to evicting what the others need. A task that starves again is parked
 * again, behind those still waiting.
 */
static void parsec_device_wake_starved_tasks(parsec_device_gpu_module_t *gpu_device,
                                             int nb_reclaimable)
{
    for( int i = 0; i < nb_reclaimable; i++ ) {
        parsec_gpu_task_t *starved =
            (parsec_gpu_task_t*)parsec_list_nolock_pop_front(&gpu_device->starved_tasks);
        if( NULL == starved )
            break;
        PARSEC_LIST_ITEM_SINGLETON(starved);
        parsec_heap_push_chain(&gpu_device->pending_heap, (parsec_list_item_t*)starved);
    }
}

/**
 * Wake the tasks parked in starved_tasks once the device has nothing left to run,
 * and drop the prefetches that had their chance.
 *
 * A prefetch is advice. One that fits the pool but starves is parked like any
 * task, and is woken when a write-back reclaims memory, but if nothing can ever
 * give it room, it keeps the manager alive for ever: it is counted, and the
 * manager only leaves when everything it owes is gone. The device owes nothing
 * else when its outstanding count is exactly the tasks parked here, and they are
 * all prefetches. They then get one more tour through the push stage, and a
 * prefetch that is back here after it is dropped. As long as anything else is
 * owed (a task running, a write-back on its way), the prefetches wait for it like
 * the other parked tasks.
 *
 * @returns the ring of the wrappers of the dropped prefetches, whose resources are
 *          released, and which the manager still has to give back and take off
 *          its outstanding count, or NULL.
 */
static parsec_gpu_task_t *
parsec_device_starved_prefetch_tour(parsec_device_gpu_module_t *gpu_device)
{
    parsec_gpu_task_t *dropped = NULL;
    int32_t nb_starved = 0;
    int only_prefetch = 1;

    PARSEC_LIST_NOLOCK_ITERATOR(&gpu_device->starved_tasks, item, {
        nb_starved++;
        only_prefetch = only_prefetch &&
            (PARSEC_GPU_TASK_TYPE_PREFETCH == ((parsec_gpu_task_t *)item)->task_type);
    });

    if( !only_prefetch || (0 == nb_starved) || (gpu_device->mutex != nb_starved) ) {
        parsec_device_wake_starved_tasks(gpu_device, INT_MAX);
        return NULL;
    }
    for( int32_t i = 0; i < nb_starved; i++ ) {
        parsec_gpu_task_t *prefetch =
            (parsec_gpu_task_t*)parsec_list_nolock_pop_front(&gpu_device->starved_tasks);
        PARSEC_LIST_ITEM_SINGLETON(prefetch);
        if( prefetch->starve_tours >= 1 ) {
            PARSEC_DEBUG_VERBOSE(3, parsec_gpu_output_stream,
                                 "GPU[%d:%s]: prefetch %p found no room on the device and the device has nothing else to do, destroying it",
                                 gpu_device->super.device_index, gpu_device->super.name, (void *)prefetch);
            (void)parsec_device_release_resources_prefetch_task(gpu_device, &prefetch);
            parsec_gpu_task_ring_append(&dropped, prefetch);
        } else {
            prefetch->starve_tours++;
            parsec_heap_push_chain(&gpu_device->pending_heap, (parsec_list_item_t*)prefetch);
        }
    }
    return dropped;
}

/**
 * Memory, in blocks, that the flows of @p gpu_task span: what the task asks the
 * device for, whatever is already resident.
 */
static int64_t
parsec_device_task_span_blocks( const parsec_device_gpu_module_t *gpu_device,
                                const parsec_gpu_task_t *gpu_task )
{
    int64_t nb_blocks = 0;

    for( uint32_t flow_index = 0; flow_index < gpu_task->nb_flows; flow_index++ ) {
        const parsec_flow_t *flow = gpu_task->flow_info[flow_index].flow;

        if( (NULL == flow) || (PARSEC_FLOW_ACCESS_NONE == (PARSEC_FLOW_ACCESS_MASK & flow->flow_flags)) )
            continue;
        nb_blocks += (int64_t)((gpu_task->flow_info[flow_index].flow_span + gpu_device->mem_block_size - 1) /
                               gpu_device->mem_block_size);
    }
    return nb_blocks;
}

/**
 * Memory, in blocks, that a device copy holds.
 */
static int64_t
parsec_device_copy_blocks( const parsec_device_gpu_module_t *gpu_device,
                           const parsec_gpu_data_copy_t *copy )
{
    if( (NULL == copy->device_private) || (NULL == copy->original) )
        return 0;
    return (int64_t)((copy->original->span + gpu_device->mem_block_size - 1) / gpu_device->mem_block_size);
}

/**
 * Account for the memory of the device: how many blocks are in use, how many
 * of them are on the lists the reservation can reclaim from, and which tasks
 * hold the rest. Blocks that are in use but neither listed nor held by a task
 * in the device are leaked.
 *
 * Only the manager of the device may call this, as it reads the lists and the
 * streams without a lock.
 */
static void
parsec_device_memory_audit( parsec_device_gpu_module_t *gpu_device )
{
#if defined(PARSEC_GPU_ALLOC_PER_TILE)
    parsec_warning("GPU[%d:%s]: no memory accounting when the device allocates per tile",
                   gpu_device->super.device_index, gpu_device->super.name);
#else
    char task_name[MAX_TASK_STRLEN];
    const int64_t in_use = (int64_t)(zone_in_use(gpu_device->memory) / gpu_device->mem_block_size);
    int64_t clean_blocks = 0, owned_blocks = 0;
    int nb_clean = 0, nb_owned = 0, nb_with_readers = 0, nb_referenced = 0, nb_in_transfer = 0;
    int nb_starved = 0, nb_in_flight = 0;
    int nb_owned_with_readers = 0, nb_owned_no_mirror = 0, nb_owned_mirror_busy = 0;

    PARSEC_LIST_NOLOCK_ITERATOR(&gpu_device->gpu_mem_lru, item, {
        const parsec_gpu_data_copy_t *copy = (const parsec_gpu_data_copy_t*)item;
        nb_clean++;
        clean_blocks += parsec_device_copy_blocks(gpu_device, copy);
        nb_with_readers += (0 != copy->readers);
        nb_referenced += (copy->super.super.obj_reference_count > 1);
        nb_in_transfer += (PARSEC_DATA_STATUS_UNDER_TRANSFER == copy->data_transfer_status);
    });
    PARSEC_LIST_NOLOCK_ITERATOR(&gpu_device->gpu_mem_owned_lru, item, {
        const parsec_gpu_data_copy_t *copy = (const parsec_gpu_data_copy_t*)item;
        const parsec_data_copy_t *host_mirror = (NULL != copy->original) ? copy->original->device_copies[0] : NULL;
        nb_owned++;
        owned_blocks += parsec_device_copy_blocks(gpu_device, copy);
        /* what keeps the write-back from taking it */
        nb_owned_with_readers += (0 != copy->readers);
        nb_owned_no_mirror += (NULL == host_mirror);
        nb_owned_mirror_busy += ((NULL != host_mirror) && (0 != host_mirror->readers));
        if( nb_owned <= 4 ) {
            parsec_warning("GPU[%d:%s]:   owned copy %p of data %p: version %u, readers %d, transfer status %d; "
                           "host mirror %p: version %u, readers %d, transfer status %d",
                           gpu_device->super.device_index, gpu_device->super.name, (const void*)copy, (const void*)copy->original,
                           copy->version, copy->readers, copy->data_transfer_status, (const void*)host_mirror,
                           (NULL != host_mirror) ? host_mirror->version : 0, (NULL != host_mirror) ? host_mirror->readers : 0,
                           (NULL != host_mirror) ? host_mirror->data_transfer_status : 0);
        }
    });
    parsec_warning("GPU[%d:%s]: memory is %"PRId64" blocks of %zu bytes, %"PRId64" in use; "
                   "%"PRId64" on the clean list (%d copies: %d with readers, %d referenced outside the device, %d being filled), "
                   "%"PRId64" on the owned list (%d copies: %d with readers, %d without host mirror, %d with a host mirror that has readers); %"PRId64" held by neither (tasks in the device, or leaked); "
                   "%"PRIu64" tasks executed, epoch %"PRIu64,
                   gpu_device->super.device_index, gpu_device->super.name,
                   gpu_device->mem_nb_blocks, gpu_device->mem_block_size, in_use,
                   clean_blocks, nb_clean, nb_with_readers, nb_referenced, nb_in_transfer,
                   owned_blocks, nb_owned, nb_owned_with_readers, nb_owned_no_mirror, nb_owned_mirror_busy, in_use - clean_blocks - owned_blocks,
                   (uint64_t)gpu_device->super.executed_tasks, gpu_device->data_avail_epoch);

    PARSEC_LIST_NOLOCK_ITERATOR(&gpu_device->starved_tasks, item, {
        const parsec_gpu_task_t *task = (const parsec_gpu_task_t*)item;
        nb_starved++;
        if( nb_starved <= 8 ) {
            parsec_warning("GPU[%d:%s]:   starved: %s needs %"PRId64" blocks",
                           gpu_device->super.device_index, gpu_device->super.name,
                           (NULL != task->ec) ? parsec_task_snprintf(task_name, MAX_TASK_STRLEN, task->ec) : "(no task)",
                           (NULL != task->ec) ? parsec_device_task_span_blocks(gpu_device, task) : 0);
        }
    });
    for( int stream_index = 0; stream_index < gpu_device->num_exec_streams; stream_index++ ) {
        const parsec_gpu_exec_stream_t *stream = gpu_device->exec_stream[stream_index];
        int nb_pending = 0;

        for( int event = 0; event < stream->max_events; event++ ) {
            const parsec_gpu_task_t *ring = stream->tasks[event], *task = ring;
            if( NULL == ring ) continue;
            do {
                nb_in_flight++;
                if( nb_in_flight <= 8 ) {
                    parsec_warning("GPU[%d:%s]:   in flight on %s: %s",
                                   gpu_device->super.device_index, gpu_device->super.name, stream->name,
                                   (NULL != task->ec) ? parsec_task_snprintf(task_name, MAX_TASK_STRLEN, task->ec) : "(no task)");
                }
                task = (const parsec_gpu_task_t*)task->list_item.list_next;
            } while( task != ring );
        }
        PARSEC_LIST_NOLOCK_ITERATOR(stream->fifo_pending, item, { (void)item; nb_pending++; });
        if( 0 != nb_pending ) {
            parsec_warning("GPU[%d:%s]:   %d tasks waiting for %s",
                           gpu_device->super.device_index, gpu_device->super.name, nb_pending, stream->name);
        }
    }
    parsec_warning("GPU[%d:%s]:   %d starved tasks, %d tasks in flight on the streams",
                   gpu_device->super.device_index, gpu_device->super.name, nb_starved, nb_in_flight);
#endif  /* defined(PARSEC_GPU_ALLOC_PER_TILE) */
}

/**
 * Called by the manager at every turn of its loop. A device that has tasks to
 * run and completes none for a long time is stuck, and nothing says so: report
 * what holds its memory once, and stop the run if the owner asked for it.
 * Stopping is opt in, as a task may legitimately run for a long time.
 */
static void
parsec_device_watch_stall( parsec_device_gpu_module_t *gpu_device )
{
    struct timespec now_spec;
    int64_t now, stalled_for;

    if( (parsec_gpu_stall_warn_time <= 0) && (parsec_gpu_stall_abort_time <= 0) )
        return;
    if( 0 != (++gpu_device->stall_ticks & 0x3FF) )  /* the clock is for every 1024th turn only */
        return;
    clock_gettime(CLOCK_MONOTONIC, &now_spec);
    now = (int64_t)now_spec.tv_sec;
    if( (0 == gpu_device->stall_since) || (gpu_device->stall_executed != gpu_device->super.executed_tasks) ) {
        gpu_device->stall_since = now;
        gpu_device->stall_executed = gpu_device->super.executed_tasks;
        gpu_device->stall_reported = 0;
        return;
    }
    stalled_for = now - gpu_device->stall_since;
    if( (parsec_gpu_stall_warn_time > 0) && (stalled_for >= parsec_gpu_stall_warn_time) &&
        !gpu_device->stall_reported ) {
        parsec_warning("GPU[%d:%s]: no task completed on this device for %"PRId64" seconds, while it has tasks to run. "
                       "State of its memory:",
                       gpu_device->super.device_index, gpu_device->super.name, stalled_for);
        parsec_device_memory_audit(gpu_device);
        gpu_device->stall_reported = 1;
    }
    if( (parsec_gpu_stall_abort_time > 0) && (stalled_for >= parsec_gpu_stall_abort_time) ) {
        if( !gpu_device->stall_reported ) {
            parsec_device_memory_audit(gpu_device);
        }
        parsec_fatal("GPU[%d:%s]: no task completed on this device for %"PRId64" seconds, while it has tasks to run: "
                     "giving up (device_cuda_stall_abort_time)",
                     gpu_device->super.device_index, gpu_device->super.name, stalled_for);
    }
}

/**
 * The completion of the task is to be run by a worker thread, not by the
 * manager of the device: the DSL asked for it in the incarnation the task runs
 * (PARSEC_CHORE_FLAG_SHIFT_COMPLETION), or the user for every task
 * (the device_shift_completion MCA parameter). A task that cannot be handed over
 * (see parsec_device_task_hand_over_held_data_out()) completes here, as any
 * other.
 */
static bool shift_completed_task(parsec_gpu_task_t* gpu_task)
{
    parsec_task_t* this_task = gpu_task->ec;
    const __parsec_chore_t *chore = &this_task->task_class->incarnations[this_task->selected_chore];

    return (bool)((chore->flags | parsec_device_default_chore_flags) & PARSEC_CHORE_FLAG_SHIFT_COMPLETION) &&
           parsec_device_task_hand_over_held_data_out(gpu_task);
}

/** How far the eviction threshold moves each time it is lowered, in percent of the zone capacity. */
#define PARSEC_GPU_MEM_EVICT_STEP 5

/**
 * Lower the percentage of the device memory above which the proactive eviction
 * starts, so that it acts earlier next time. It never goes below
 * parsec_gpu_mem_evict_lower.
 */
static inline void
parsec_device_lower_evict_threshold( parsec_device_gpu_module_t *gpu_device )
{
    int32_t lowered = gpu_device->mem_evict_threshold - PARSEC_GPU_MEM_EVICT_STEP;

    if( !PARSEC_GPU_MEM_EVICT_ENABLED() )
        return;
    gpu_device->mem_evict_threshold = (lowered > parsec_gpu_mem_evict_lower) ? lowered : parsec_gpu_mem_evict_lower;
}

/**
 * Tier-2 of the proactive eviction. When the clean copies are all gone, the
 * memory that can be handed to a task only comes from writing dirty copies back,
 * and a task that needs room has to wait for the whole transfer. Start it before
 * it is needed, on the stream that moves data out, so that it overlaps with the
 * transfers in and the kernels that follow: once the device uses more than
 * mem_evict_threshold percent of its memory, write back enough dirty copies to
 * bring it under, counting what is already on its way.
 *
 * In PARSEC_GPU_ALLOC_PER_TILE there is no zone allocator to ask about the
 * pressure: write back whenever nothing is in flight and no clean copy is left.
 *
 * Only the manager of the device may call it. The transfers it queues are
 * counted among the work of the device, like those of the reactive path, so
 * the manager does not leave while they are on the stream.
 */
static void
parsec_device_proactive_writeback( parsec_device_gpu_module_t *gpu_device,
                                   parsec_execution_stream_t *es )
{
    size_t still_needed;

    if( !PARSEC_GPU_MEM_EVICT_ENABLED() ||
        parsec_list_nolock_is_empty(&gpu_device->gpu_mem_owned_lru) ||
        !parsec_list_nolock_is_empty(&gpu_device->gpu_mem_lru) )
        return;

#if !defined(PARSEC_GPU_ALLOC_PER_TILE)
    {
        size_t total_capacity  = (size_t)gpu_device->mem_nb_blocks * gpu_device->mem_block_size;
        size_t in_use          = zone_in_use(gpu_device->memory);
        size_t threshold_bytes = ((size_t)gpu_device->mem_evict_threshold * total_capacity) / 100;

        if( in_use <= threshold_bytes )
            return;
        still_needed = in_use - threshold_bytes;
        if( still_needed <= gpu_device->mem_evict_in_flight )
            return;
        still_needed -= gpu_device->mem_evict_in_flight;
    }
#else
    if( 0 != gpu_device->mem_evict_in_flight )
        return;
    still_needed = SIZE_MAX;
#endif  /* !defined(PARSEC_GPU_ALLOC_PER_TILE) */

    while( still_needed > 0 ) {
        size_t selected = 0;
        parsec_gpu_task_t *w2r_task = parsec_gpu_create_w2r_task(gpu_device, es, still_needed, INT_MAX, &selected);

        if( NULL == w2r_task )
            break;
        /* Its completion, on the manager, hands back the host mirrors it claimed: the
         * manager must not leave before. */
        (void)parsec_atomic_fetch_inc_int32(&gpu_device->mutex);
        PARSEC_DEBUG_VERBOSE(10, parsec_gpu_output_stream,
                             "GPU[%d:%s]: Proactive D2H writeback: no clean copy left, memory above %d%% of the zone; "
                             "%zu bytes needed, %zu selected",
                             gpu_device->super.device_index, gpu_device->super.name,
                             gpu_device->mem_evict_threshold, still_needed, selected);
        parsec_gpu_stream_push_pending(gpu_device->exec_stream[1], w2r_task);
        gpu_device->super.proactive_data_out += selected;
        still_needed = (still_needed > selected) ? (still_needed - selected) : 0;
    }
}

/**
 * This version is based on 4 streams: one for transfers from the memory to
 * the GPU, 2 for kernel executions and one for transfers from the GPU into
 * the main memory. The synchronization on each stream is based on GPU events,
 * such an event indicate that a specific epoch of the lifetime of a task has
 * been completed. Each type of stream (in, exec and out) has a pending FIFO,
 * where tasks ready to jump to the respective step are waiting.
 */
parsec_hook_return_t
parsec_device_kernel_scheduler( parsec_device_module_t *module,
                                parsec_execution_stream_t *es,
                                void *_gpu_task )
{
    parsec_device_gpu_module_t* gpu_device = (parsec_device_gpu_module_t *)module;
    int rc, exec_stream = 0, released_tasks;
    parsec_gpu_task_t *progress_task = NULL;
    parsec_gpu_task_t *gpu_task = (parsec_gpu_task_t*)_gpu_task;
    parsec_gpu_task_t *failed_batch = NULL;
    parsec_gpu_task_t *evacuation = NULL;
    parsec_gpu_task_t *release_ring, *iter, *ring_next;
    /* The stream the terminal failure came from, and the only one this manager
     * ever waits on: the copies of a device being taken apart must not still be
     * written into. */
    parsec_gpu_exec_stream_t *failed_stream = NULL;
    int completed_transfers = 0;  /* transfers completed here, each counted at creation */
    int nb_evacuations = 0;
    int failed_batch_staged = 1;
    int failed_stream_drained = 1;  /* the work queued on failed_stream is known to have stopped */
    parsec_hook_return_t failure_status = PARSEC_HOOK_RETURN_DISABLE;
#if defined(PARSEC_DEBUG_NOISIER)
    char tmp[MAX_TASK_STRLEN];
#endif
    int pop_null = 0;

#if defined(PARSEC_PROF_TRACE)
    /* A request for a write-back is not a task of any DSL: it has no task class to profile. */
    if( PARSEC_GPU_TASK_TYPE_WRITEBACK != gpu_task->task_type )
    PARSEC_PROFILING_TRACE_FLAGS( es->es_profile,
                                  PARSEC_PROF_FUNC_KEY_END(gpu_task->ec->taskpool,
                                                           gpu_task->ec->task_class->task_class_id),
                                  gpu_task->ec->task_class->key_functions->key_hash(gpu_task->ec->task_class->make_key(gpu_task->ec->taskpool, gpu_task->ec->locals), NULL),
                                  gpu_task->ec->taskpool->taskpool_id, NULL,
                                  PARSEC_PROFILING_EVENT_RESCHEDULED );
#endif /* defined(PARSEC_PROF_TRACE) */

    if (gpu_task != NULL && gpu_task->priority < 0) {
        gpu_task->priority = (gpu_task->ec != NULL) ? gpu_task->ec->priority : 0;
    }

    /* A source is held only between the push that acquires a flow and the
     * completion that hands it back, both of them here in the driver. A task
     * arriving from a DSL holds none, and saying so is the driver's business:
     * a builder that did not know to say it would otherwise leave a stale
     * pointer for the completion to hand back, on a copy it never took.
     */
    if( NULL != gpu_task ) {
        for( uint32_t i = 0; i < gpu_task->nb_flows; i++ )
            gpu_task->flow_info[i].source = NULL;
    }

    /* Check the GPU status -- three kinds of values for rc:
     *   - rc < 0: somebody owns an exclusive no-manager transition, so wait.
     *   - rc == 0: there is no manager, and at the exit of the while this
     *             worker changed the mutex from 0 to 1 and became the manager.
     *   - rc > 0: there is a manager, and at the exit of the while, this thread has
     *             committed new work that the manager will need to do, but the work is
     *             not in the queue yet.
     */
    while(1) {
        rc = gpu_device->mutex;
        struct timespec delay;
        if( rc >= 0 ) {
            if( parsec_atomic_cas_int32( &gpu_device->mutex, rc, rc+1 ) ) {
                break;
            }
        } else {
            delay.tv_nsec = 100;
            delay.tv_sec = 0;
            nanosleep(&delay, NULL);
        }
    }
    if( 0 < rc ) {
        parsec_lifo_push( &(gpu_device->pending), (parsec_list_item_t*)gpu_task );
        return PARSEC_HOOK_RETURN_ASYNC;
    }

    /* A new manager starts counting the time without a completion from now: the
     * device may have been idle for as long as it likes. This is for the manager
     * alone, the other submitters have returned above: the watchdog state is
     * private to the manager, and a submission must not restart the clock. */
    gpu_device->stall_since = 0;
    gpu_device->stall_ticks = 0;

    /* Only the worker that changed mutex from 0 to 1 becomes the long-lived
     * manager. Expose its private ready task before entering GPU progress;
     * workers that merely enqueue behind this manager retain next_task. Other
     * submitters may enqueue during the flush, but this manager has not started
     * consuming the device queues yet.
     */
    rc = __parsec_schedule_flush_private(es);
    if( PARSEC_SUCCESS != rc ) {
        return PARSEC_HOOK_RETURN_ERROR;
    }
    /* The manager completes tasks without going back to its scheduling loop,
     * possibly for as long as the device has work: it must not hold task-count
     * decrements meanwhile (see scheduling.h). What it holds can only belong to
     * the taskpool of the task in hand, which that live task keeps from ending,
     * so publishing here runs no completion callback.
     *
     * The task in hand is a DSL task, or the running task that asked for a
     * write-back (the request carries its taskpool). The commands the device queues for itself (prefetch, D2D
     * transfer complete, release of a copy) never enter here, go straight to
     * the pending queue, and are not counted by the termination detector, as
     * they hold data copies and not a taskpool. The manager completes none of
     * them through __parsec_complete_execution(), so none makes a decrement. */
    assert( NULL == es->nb_tasks_deferred_tp ||
            (NULL != gpu_task && NULL != gpu_task->ec &&
             (((PARSEC_GPU_TASK_TYPE_WRITEBACK == gpu_task->task_type)
               ? ((parsec_device_writeback_request_t*)gpu_task->ec)->asker_taskpool
               : gpu_task->ec->taskpool) == es->nb_tasks_deferred_tp)) );
    parsec_taskpool_nb_tasks_stop_deferring(es);

    PARSEC_DEBUG_VERBOSE(5, parsec_gpu_output_stream, "GPU[%d:%s]: Entering GPU management",
                         gpu_device->super.device_index, gpu_device->super.name);

#if defined(PARSEC_PROF_TRACE)
    if( gpu_device->trackable_events & PARSEC_PROFILE_GPU_TRACK_OWN )
        PARSEC_PROFILING_TRACE( es->es_profile, parsec_gpu_own_GPU_key_start,
                                (unsigned long)es, PROFILE_OBJECT_ID_NULL, NULL );
#endif  /* defined(PARSEC_PROF_TRACE) */

    rc = gpu_device->set_device(gpu_device);
    if(PARSEC_SUCCESS != rc) {
        /* This thread is already the manager and has already opened its own-GPU
         * interval, so it cannot just return: take the common exit so the
         * wrapper, the outstanding count and the profiling interval are all
         * settled. Nothing has been staged for this task yet, which is why the
         * cleanout is suppressed below.
         */
        failed_batch = gpu_task;
        failed_batch_staged = 0;
        gpu_task = NULL;
        goto disable_gpu;
    }

    if( PARSEC_GPU_TASK_TYPE_WRITEBACK == gpu_task->task_type ) {
        /* This thread became the manager to carry out a request, not to run a task. */
        goto serve_writeback_request;
    }

 check_in_deps:
    parsec_device_watch_stall(gpu_device);
    if( NULL != gpu_task ) {
        PARSEC_DEBUG_VERBOSE(10, parsec_gpu_output_stream,
                             "GPU[%d:%s]:\tUpload data (if any) for %s",
                             gpu_device->super.device_index, gpu_device->super.name,
                             parsec_device_describe_gpu_task(tmp, MAX_TASK_STRLEN, gpu_task));
    }
    /* Give back dirty data ahead of the need, when the clean copies are all gone and
     * the device is filling up: see parsec_device_proactive_writeback(). */
    parsec_device_proactive_writeback(gpu_device, es);
    rc = parsec_device_progress_stream_batch( gpu_device,
                                              es,
                                              gpu_device->exec_stream[0],
                                              parsec_device_kernel_push,
                                              gpu_task, &progress_task );
    if( rc < 0 ) {  /* In case of error progress_task is the ring of tasks that raised it */
        if( PARSEC_HOOK_RETURN_ERROR == rc ) {
            failure_status = PARSEC_HOOK_RETURN_ERROR;
            failed_batch = progress_task;
            failed_stream = gpu_device->exec_stream[0];
            progress_task = NULL;
            goto disable_gpu;
        }
        /* We are in the early stages, and if there no room on the GPU for a task we need to
         * delay all retries for the same task for a little while. Meanwhile, put the task back
         * trigger a device flush, and keep executing tasks that have their data on the device.
         */
        if( PARSEC_HOOK_RETURN_ASYNC == rc ) {
            gpu_task = progress_task;
            progress_task = NULL;
            goto remove_gpu_task;
        }
        assert(NULL == progress_task);
    }
    /* Nothing came out of the push stage, either because it made no progress
     * or because it has just parked a task for lack of device memory. Send
     * dirty blocks back to the host: that is the only thing that turns memory
     * the reservation cannot touch into memory it can evict.
     */
    if( (NULL == progress_task) &&
        ((rc < 0) || !parsec_list_nolock_is_empty(&gpu_device->starved_tasks)) ) {
        /* With the proactive eviction on, do not pile transfers on the ones already
         * carrying data to the host, whoever asked for them: when they land they wake the
         * starved tasks, and if that is not enough we are back here. The write-backs on
         * their way count against parsec_gpu_d2h_max_flows, so the batch is what is left
         * of it, smaller than usual and yet never none until they have landed. At
         * device_mem_evict_upper=100 there is no such limit: a write-back is started
         * every time. */
        int max_copies = INT_MAX;
        if( PARSEC_GPU_MEM_EVICT_ENABLED() ) {
            max_copies = parsec_gpu_d2h_max_flows - gpu_device->mem_evict_in_flight_copies;
        }
        gpu_task = NULL;
        if( max_copies > 0 ) {
            size_t selected = 0;
            gpu_task = parsec_gpu_create_w2r_task(gpu_device, es, SIZE_MAX, max_copies, &selected);
        }
        if( NULL != gpu_task ) {
            /* Tasks went without memory and dirty data had to be written back, only then
             * was the threshold too high: have the proactive eviction act earlier. */
            parsec_device_lower_evict_threshold(gpu_device);
            /* A write-back claims the host mirror of every copy it carries, and
             * only its completion, here on the manager, hands those back. Count
             * it among the work this device owes, or the manager may leave with
             * the transfer still on the stream and the mirrors held for good:
             * whoever waits for one then waits for a thread that is gone.
             */
            (void)parsec_atomic_fetch_inc_int32(&gpu_device->mutex);
            goto get_data_out_of_device;
        }
    }
    gpu_task = progress_task;

    /* Stage-in completed for this task: it is ready to be executed */
    exec_stream = (exec_stream + 1) % (gpu_device->num_exec_streams - 2);  /* Choose an exec_stream */
    if( NULL != gpu_task ) {
        PARSEC_DEBUG_VERBOSE(10, parsec_gpu_output_stream,  "GPU[%d:%s]:\tExecute %s", gpu_device->super.device_index, gpu_device->super.name,
                             parsec_task_snprintf(tmp, MAX_TASK_STRLEN, gpu_task->ec));
    }
    parsec_gpu_stream_take_delayed(gpu_device, gpu_device->exec_stream[2+exec_stream]);
    rc = parsec_device_progress_stream( gpu_device,
                                        es,
                                        gpu_device->exec_stream[2+exec_stream],
                                        parsec_device_kernel_exec,
                                        gpu_task, &progress_task );
    if( rc < 0 ) {
        if( PARSEC_HOOK_RETURN_ERROR == rc ) {
            failure_status = rc;
            failed_batch = progress_task;
            failed_stream = gpu_device->exec_stream[2+exec_stream];
            progress_task = NULL;
            goto disable_gpu;
        }
        if( PARSEC_HOOK_RETURN_DISABLE == rc ) {
            /* The body declined this device. That is a statement about this
             * incarnation, not a reason to abort the execution, so retire the
             * incarnation and let another one take over. progress_stream hands
             * back the task, or the complete batch, that raised the error.
             *
             * A declined batch is retired as a unit, so that no follower is
             * stranded by rescheduling the head alone. The ring is probed for a
             * surviving incarnation before any member is modified.
             */
            if( (NULL != progress_task) &&
                parsec_device_kernel_ring_can_retry_elsewhere(progress_task) ) {
                nb_evacuations = parsec_device_kernel_retire_incarnation_ring(gpu_device, es,
                                                                              progress_task, &evacuation);
                gpu_task = progress_task;
                progress_task = NULL;
                goto evacuate_and_remove_gpu_task;
            }
            failure_status = rc;
            failed_batch = progress_task;
            failed_stream = gpu_device->exec_stream[2+exec_stream];
            progress_task = NULL;
            goto disable_gpu;  /* no incarnation left to fall back on */
        }
        if( PARSEC_HOOK_RETURN_ASYNC != rc ) {
            /* Reschedule the task. As the chore_id has been modified,
               another incarnation of the task will be executed. */
            if( NULL != progress_task ) {
                assert(PARSEC_HOOK_RETURN_NEXT == rc);
                nb_evacuations = parsec_device_kernel_cleanout(gpu_device, es, progress_task,
                                                               &evacuation);
                if( 0 == nb_evacuations )
                    __parsec_reschedule(es, progress_task->ec);
                gpu_task = progress_task;
                progress_task = NULL;
                goto evacuate_and_remove_gpu_task;
            }
            gpu_task = NULL;
            goto fetch_task_from_shared_queue;
        }
        gpu_task = progress_task;
        progress_task = NULL;
        goto remove_gpu_task;
    }
    gpu_task = progress_task;

  get_data_out_of_device:
    if( NULL != gpu_task ) {
        /* A batched submit function returns all the tasks of its batch */
        _LIST_ITEM_ITERATOR(&gpu_task->list_item, &gpu_task->list_item, item, {
            parsec_gpu_task_t *member = (parsec_gpu_task_t *)item;
            if( PARSEC_GPU_TASK_TYPE_KERNEL == member->task_type ) {
                parsec_gpu_task_update_pushout(es, gpu_device, member);
            }
        });
    }
    if( NULL != gpu_task ) {  /* This task has completed its execution */
        PARSEC_DEBUG_VERBOSE(10, parsec_gpu_output_stream,  "GPU[%d:%s]:\tRetrieve data (if any) for %s", gpu_device->super.device_index, gpu_device->super.name,
                            parsec_task_snprintf(tmp, MAX_TASK_STRLEN, gpu_task->ec));
    }
    /* Task is ready to move the data back to main memory */
    rc = parsec_device_progress_stream_batch( gpu_device,
                                              es,
                                              gpu_device->exec_stream[1],
                                              parsec_device_kernel_pop,
                                              gpu_task, &progress_task );
    if( rc < 0 ) {
        if( (PARSEC_HOOK_RETURN_ERROR == rc) || (PARSEC_HOOK_RETURN_DISABLE == rc) ) {
            failure_status = rc;
            failed_batch = progress_task;
            failed_stream = gpu_device->exec_stream[1];
            progress_task = NULL;
            goto disable_gpu;
        }
    }
    if( NULL != progress_task ) {
        /* We have successfully completed tasks. However, they are not gpu_task, as
         * it was just submitted into the data retrieval system. Instead, the ring of
         * tasks ready to move into the next level is the progress_task.
         */
        gpu_task = progress_task;
        progress_task = NULL;
        goto complete_task;
    }
    gpu_task = progress_task;

 fetch_task_from_shared_queue:
    assert( NULL == gpu_task );
    {
        parsec_list_item_t *chain = parsec_lifo_detach_chain(&gpu_device->pending);
        if (NULL != chain) {
            chain = parsec_gpu_prepare_incoming_tasks(gpu_device, chain);
            parsec_heap_push_chain(&gpu_device->pending_heap, chain);
        }
    }
    gpu_task = (parsec_gpu_task_t*)parsec_heap_pop(&gpu_device->pending_heap);
    if( NULL != gpu_task ) {
        pop_null = 0;
        /* parsec_heap_pop() singletonizes the returned item before returning it. */
        gpu_task->last_data_check_epoch = gpu_device->data_avail_epoch - 1;  /* force at least one tour */
        PARSEC_DEBUG_VERBOSE(10, parsec_gpu_output_stream,  "GPU[%d:%s]:\tGet from shared queue %s", gpu_device->super.device_index, gpu_device->super.name,
                             parsec_device_describe_gpu_task(tmp, MAX_TASK_STRLEN, gpu_task));
        if( PARSEC_GPU_TASK_TYPE_D2D_COMPLETE == gpu_task->task_type ) {
            goto get_data_out_of_device;
        }
        if( PARSEC_GPU_TASK_TYPE_RELEASE_COPY == gpu_task->task_type ) {
            /* Nothing to run: the copy is ours to dispose of, right here. */
            parsec_device_release_copy_now(gpu_device, gpu_task->ec->data[0].data_out);
            free( gpu_task->ec );
            gpu_task->ec = NULL;
            goto remove_gpu_task;
        }
        if( PARSEC_GPU_TASK_TYPE_WRITEBACK == gpu_task->task_type ) {
            goto serve_writeback_request;
        }
        /* Move the following tasks sharing the batchable incarnation of gpu_task
         * into the device with it, so that the data movement stages can handle
         * them together. Stop at the first task that differs, so that tasks keep
         * entering the device in priority order.
         */
        if( parsec_mca_device_type_supports_batch(gpu_device->super.type) &&
            parsec_gpu_task_selected_chore_allows_batch(gpu_task->ec, &gpu_device->super) ) {
            for( int nb_tasks = 1; nb_tasks < PARSEC_DEVICE_MAX_BATCH_SIZE; nb_tasks++ ) {
                parsec_gpu_task_t *candidate = (parsec_gpu_task_t*)parsec_heap_peek(&gpu_device->pending_heap);
                if( (NULL == candidate) ||
                    (PARSEC_GPU_TASK_TYPE_KERNEL != candidate->task_type) ||
                    !parsec_gpu_task_selected_chore_allows_batch(candidate->ec, &gpu_device->super) ||
                    !parsec_gpu_task_same_chore(gpu_task, candidate) ) {
                    break;
                }
                (void)parsec_heap_pop(&gpu_device->pending_heap);
                candidate->last_data_check_epoch = gpu_device->data_avail_epoch - 1;  /* force at least one tour */
                (void)parsec_list_item_ring_push(&gpu_task->list_item, &candidate->list_item);
            }
        }
    } else {
        pop_null++;
        /* There is nothing left to run, so whatever memory this device is ever
         * going to hand back has been handed back. Tasks still waiting for it
         * cannot be woken by anyone else, and a write-back has had its chance
         * on every tour through the push stage, so let them try again rather
         * than hold them for a release that is not coming.
         */
        gpu_task = parsec_device_starved_prefetch_tour(gpu_device);
        if( NULL != gpu_task ) {
            /* Prefetches dropped: give their wrappers back, which may be all the
             * device owed. */
            goto remove_gpu_task;
        }
        if( pop_null % 1024 == 1023 ) {
            PARSEC_DEBUG_VERBOSE(30, parsec_gpu_output_stream,  "GPU[%d:%s]:\tStill waiting for %d tasks to execute, but popped NULL the last %d times I tried to pop something...",
                                 gpu_device->super.device_index, gpu_device->super.name, gpu_device->mutex, pop_null);
        }
    }
    goto check_in_deps;

 serve_writeback_request:
    /* Somebody wants the value of a copy this device owns on the host. The
     * lists of the device are ours to touch, so the copy can be taken off the
     * owned LRU and its transfer built right here, which is what nobody else
     * could do.
     */
    {
        parsec_data_copy_t *requested_copy = gpu_task->ec->data[0].data_in;
        parsec_gpu_task_t *writeback_task;
        int retry = 0;

        assert( PARSEC_GPU_TASK_TYPE_WRITEBACK == gpu_task->task_type );
        parsec_device_writeback_request_t *request = (parsec_device_writeback_request_t*)gpu_task->ec;
        writeback_task = parsec_gpu_create_w2r_task_for_copy(gpu_device, es, requested_copy,
                                                             request->has_host_layout ? &request->host_layout : NULL,
                                                             &retry);
        if( NULL != writeback_task ) {
            /* The transfer is work this device owes, and it is counted before
             * the request stops being, or the manager could leave in between. */
            (void)parsec_atomic_fetch_inc_int32(&gpu_device->mutex);
            PARSEC_DATA_COPY_RELEASE(requested_copy);
            free( gpu_task->ec );
            gpu_task->ec = NULL;
            released_tasks = parsec_gpu_task_ring_release(gpu_task);
            rc = parsec_atomic_fetch_sub_int32(&gpu_device->mutex, released_tasks);
            assert(rc > released_tasks); (void)rc;
            gpu_task = writeback_task;
            goto get_data_out_of_device;
        }
        if( retry ) {
            /* The copy is in use, or on its way out: look again on a later tour,
             * behind the work that is already waiting. The request keeps its
             * place among the work this device owes, so the manager stays until
             * it is served. The device cannot park it with the tasks waiting for
             * memory, which would have it send other data back to the host. */
            gpu_task->priority = 0;
            PARSEC_LIST_ITEM_SINGLETON(&gpu_task->list_item);
            parsec_heap_push_chain(&gpu_device->pending_heap, &gpu_task->list_item);
            gpu_task = NULL;
            goto fetch_task_from_shared_queue;
        }
        /* The host has the value already, or the device no longer does. */
        parsec_atomic_lock(&requested_copy->original->lock);
        requested_copy->flags &= ~PARSEC_DATA_FLAG_WRITEBACK_REQUESTED;
        parsec_atomic_unlock(&requested_copy->original->lock);
        PARSEC_DATA_COPY_RELEASE(requested_copy);
        free( gpu_task->ec );
        gpu_task->ec = NULL;
        goto remove_gpu_task;
    }

 complete_task:
    assert( NULL != gpu_task );
    /* Everything went fine so far, the results are correct and back in the main memory */
    release_ring = NULL;
    completed_transfers = 0;
    for( iter = gpu_task; NULL != iter; iter = ring_next ) {
        ring_next = parsec_gpu_task_ring_pop(iter);
        PARSEC_DEBUG_VERBOSE(10, parsec_gpu_output_stream,  "GPU[%d:%s]:\tComplete %s",
                             gpu_device->super.device_index, gpu_device->super.name,
                             parsec_task_snprintf(tmp, MAX_TASK_STRLEN, iter->ec));
        if (iter->task_type == PARSEC_GPU_TASK_TYPE_D2HTRANSFER) {
            parsec_device_wake_starved_tasks(gpu_device,
                                             parsec_gpu_complete_w2r_task(gpu_device, iter, es));
            /* The mirrors are back, so the count this transfer took goes back too.
             * It is not part of the release ring: its completion is handled here. */
            completed_transfers++;
            continue;
        }
        if (iter->task_type == PARSEC_GPU_TASK_TYPE_EVACUATE) {
            /* The declined task's values are home: give it back to the scheduler. */
            parsec_device_complete_evacuate_task(gpu_device, es, iter);
            completed_transfers++;
            continue;
        }
        if (iter->task_type == PARSEC_GPU_TASK_TYPE_D2D_COMPLETE) {
            /* We have acted on the command, so the copy it named is no longer ours. */
            PARSEC_DATA_COPY_RELEASE(iter->ec->data[0].data_out);
            free( iter->ec );
            iter->ec = NULL;
        } else {
            parsec_device_kernel_epilog( gpu_device, iter );
            if( shift_completed_task(iter) ) {
                /* The completion discovers the successors, and can reach the network:
                 * a worker thread runs it, the manager goes on with the device. Each
                 * task of the ring is shifted on its own, after its own epilog. The
                 * outputs held for it are handed over with it. */
                parsec_task_t *shifted = iter->ec;

                PARSEC_DEBUG_VERBOSE(10, parsec_gpu_output_stream,  "GPU[%d:%s]:\tCompletion of %s shifted to a worker thread",
                                     gpu_device->super.device_index, gpu_device->super.name,
                                     parsec_task_snprintf(tmp, MAX_TASK_STRLEN, shifted));
                iter->ec = NULL;  /* the task is not ours once it is scheduled */
                shifted->status = PARSEC_TASK_STATUS_COMPLETE;
                PARSEC_LIST_ITEM_SINGLETON(shifted);
                __parsec_schedule(es, shifted, 1);
                /* The task may be reserved in the private next_task slot of this
                 * manager, which does not return to normal task selection while GPU
                 * work remains: make it stealable. */
                rc = __parsec_schedule_flush_private(es);
                assert(PARSEC_SUCCESS == rc);
            } else {
                __parsec_complete_execution( es, iter->ec );
                /* The successors have their own reference by now. */
                parsec_device_task_drop_held_data_out(iter);
                /* A completion callback may have run a nested scheduling loop,
                 * which lets the stream hold decrements again. */
                parsec_taskpool_nb_tasks_stop_deferring(es);
                /* Completing a GPU task can reserve one newly enabled successor in this
                 * manager's private next_task slot. The manager does not return to normal
                 * task selection while GPU work remains, so make that successor stealable.
                 */
                rc = __parsec_schedule_flush_private(es);
                assert(PARSEC_SUCCESS == rc);
            }
            gpu_device->super.executed_tasks++;
        }
        parsec_gpu_task_ring_append(&release_ring, iter);
    }
    gpu_task = release_ring;
    if( NULL == gpu_task ) {
        if( 0 != completed_transfers ) {
            released_tasks = completed_transfers;
            completed_transfers = 0;  /* consumed: later paths must not count it again */
            goto release_device_slots;
        }
        gpu_task = progress_task;
        goto fetch_task_from_shared_queue;
    }
    goto remove_gpu_task;

  evacuate_and_remove_gpu_task:
    /* The declined kernels are done with the device, but some of them left a
     * value that exists nowhere else and has to reach the host before they can
     * be tried again. Those write-backs ride the out stream like any other
     * work, and hand their tasks back when they land.
     */
    if( 0 != nb_evacuations ) {
        /* Count them before giving back the kernel wrappers: a manager whose
         * outstanding count reaches zero leaves, and these transfers still owe
         * their tasks a reschedule. */
        (void)parsec_atomic_fetch_add_int32(&gpu_device->mutex, nb_evacuations);
        nb_evacuations = 0;
        released_tasks = parsec_gpu_task_ring_release(gpu_task);
        rc = parsec_atomic_fetch_sub_int32(&(gpu_device->mutex), released_tasks);
        assert(rc > released_tasks); (void)rc;
        gpu_task = evacuation;
        evacuation = NULL;
        goto get_data_out_of_device;
    }

  remove_gpu_task:
    PARSEC_DEBUG_VERBOSE(10, parsec_gpu_output_stream, "GPU[%d:%s]: gpu_task %p freed",
                         gpu_device->super.device_index, gpu_device->super.name,
                         gpu_task);
    /* Release the GPU task */
    released_tasks = parsec_gpu_task_ring_release(gpu_task);
    assert(released_tasks > 0);
    released_tasks += completed_transfers;
    completed_transfers = 0;  /* consumed: later paths must not count it again */

  release_device_slots:
    rc = parsec_atomic_fetch_sub_int32(&(gpu_device->mutex), released_tasks);
    assert(rc >= released_tasks);
    if( released_tasks == rc ) {  /* I released the last outstanding task(s) */
#if defined(PARSEC_PROF_TRACE)
        if( gpu_device->trackable_events & PARSEC_PROFILE_GPU_TRACK_OWN )
            PARSEC_PROFILING_TRACE( es->es_profile, parsec_gpu_own_GPU_key_end,
                                    (unsigned long)es, PROFILE_OBJECT_ID_NULL, NULL );
#endif  /* defined(PARSEC_PROF_TRACE) */
        PARSEC_DEBUG_VERBOSE(5, parsec_gpu_output_stream, "GPU[%d:%s]: Leaving GPU management",
                             gpu_device->super.device_index, gpu_device->super.name);
        /* inform the upper layer not to use the task argument, it has been long gone */
        return PARSEC_HOOK_RETURN_ASYNC;
    }
    gpu_task = progress_task;
    goto fetch_task_from_shared_queue;

 disable_gpu:
    /* The scheduler currently treats device failure as fatal. Clean the batch
     * that observed the failure, if its stream can be drained, and release it
     * before propagating its terminal status.
     */
    if( NULL != failed_stream ) {
        /* The hook that failed may have queued work before it did, and the
         * cleanup below takes apart the copies that work writes into. This is
         * the one place the manager owes a full stop: the device is going away,
         * so there is no pipeline left for it to keep busy.
         */
        failed_stream_drained =
            (PARSEC_SUCCESS == parsec_gpu_stream_quiesce_after_failure(gpu_device, failed_stream));
    }
    if( NULL != failed_batch ) {
        /* Only a batch that reached the device pipeline owns device copies.
         * parsec_device_kernel_cleanout() reads data[i].data_out expecting the
         * device copy installed by stage-in; on a task that never got that far
         * it is still the host copy, and detaching that from this device index
         * would corrupt the original.
         *
         * Nor can the copies be cleaned out while the stream may still write
         * into them. When the stream could not be drained, typically because
         * recording an event fails on this device, leave them as they are:
         * still held by the failed tasks, so the device never hands them out
         * again. This leaks them, which is the only safe choice on a path the
         * scheduler treats as fatal.
         */
        if( failed_batch_staged && failed_stream_drained ) {
            parsec_device_kernel_cleanout_ring(gpu_device, es, failed_batch);
        } else if( failed_batch_staged ) {
            parsec_warning("GPU[%d:%s]: stream %s could not be drained after the failure; "
                           "the device copies of the failed tasks are left in place",
                           gpu_device->super.device_index, gpu_device->super.name,
                           failed_stream->name);
        }
        released_tasks = parsec_gpu_task_ring_release(failed_batch);
        /* The wrappers are gone, so they must also leave the manager's
         * outstanding count. Skipping this pins the count above zero forever:
         * every later caller would then observe a live manager, hand its task
         * to gpu_device->pending and return ASYNC, and that task would never be
         * picked up again because no thread can win the election.
         */
        rc = parsec_atomic_fetch_sub_int32(&(gpu_device->mutex), released_tasks);
        assert(rc >= released_tasks); (void)rc;
    }
    /* TODO: Recover the tasks in every pending FIFO, recorded event slot, and
     * gpu_device->pending before making DISABLE recoverable. The upper scheduler
     * currently treats this return as fatal, so only the failed batch is
     * quiesced and cleaned here.
     */
#if defined(PARSEC_PROF_TRACE)
    /* This thread is the manager and is leaving for good, so the interval it
     * opened on election has to be closed here as well as on the normal exit.
     */
    if( gpu_device->trackable_events & PARSEC_PROFILE_GPU_TRACK_OWN )
        PARSEC_PROFILING_TRACE( es->es_profile, parsec_gpu_own_GPU_key_end,
                                (unsigned long)es, PROFILE_OBJECT_ID_NULL, NULL );
#endif  /* defined(PARSEC_PROF_TRACE) */
    parsec_warning("GPU[%d:%s]: Critical issue related to the GPU discovered. Giving up",
                   gpu_device->super.device_index, gpu_device->super.name);
    return failure_status;
}
