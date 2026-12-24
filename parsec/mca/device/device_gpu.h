/*
 * Copyright (c) 2021-2025 The University of Tennessee and The University
 *                         of Tennessee Research Foundation.  All rights
 *                         reserved.
 * Copyright (c) 2024-2026 NVIDIA Corporation.  All rights reserved.
 * Copyright (c) 2026      Stony Brook University. All rights reserved.
 */

#ifndef PARSEC_DEVICE_GPU_H
#define PARSEC_DEVICE_GPU_H

#include "parsec/parsec_internal.h"
#include "parsec/class/parsec_object.h"
#include "parsec/mca/device/device.h"

#include "parsec/class/list_item.h"
#include "parsec/class/list.h"
#include "parsec/class/lifo.h"
#include "parsec/class/parsec_heap.h"
#include "parsec/class/parsec_obj_freelist.h"

BEGIN_C_DECLS

#define PARSEC_GPU_MAX_STREAMS        6
#define PARSEC_MAX_EVENTS_PER_STREAM  4
#define PARSEC_GPU_MAX_WORKSPACE      2

/**
 * Maximum number of tasks moved together from the shared queue into the
 * device, and handed together to the data movement stages. Ideally the task
 * class would express its preferred batch size instead.
 */
#define PARSEC_DEVICE_MAX_BATCH_SIZE  64

/**
 * Claiming a copy exclusively is done by driving its readers this far below
 * zero. Whoever wants to read it counts itself in and then looks at what it
 * got: a negative count means somebody is emptying or disposing of the copy,
 * and the reader steps back out.
 */
#define PARSEC_DEVICE_DATA_COPY_ATOMIC_SENTINEL 1024
struct parsec_gpu_task_s;
typedef struct parsec_gpu_task_s parsec_gpu_task_t;

struct parsec_gpu_exec_stream_s;
typedef struct parsec_gpu_exec_stream_s parsec_gpu_exec_stream_t;

struct parsec_device_gpu_module_s;
typedef struct parsec_device_gpu_module_s parsec_device_gpu_module_t;

struct parsec_gpu_workspace_s;
typedef struct parsec_gpu_workspace_s parsec_gpu_workspace_t;

/**
 * Callback from the engine upon GPU event completion for each stage of a task.
 * The same prototype is used for calling the user provided submission function.
 */
typedef int (*parsec_complete_stage_function_t)(parsec_device_gpu_module_t  *gpu_device,
                                                parsec_gpu_task_t           **gpu_task,
                                                parsec_gpu_exec_stream_t     *gpu_stream);

/**
 *
 */
typedef int (*parsec_advance_task_function_t)(parsec_device_gpu_module_t  *gpu_device,
                                              parsec_gpu_task_t           *gpu_task,
                                              parsec_gpu_exec_stream_t    *gpu_stream);

/* Actions returned by a GPU batch collector callback. Keep the callback's int
 * return type and the existing ACCEPT/REJECT values, but reject values outside
 * this enum so hook results and private sentinels cannot be mistaken for
 * batching policy.
 */
typedef enum parsec_gpu_task_batch_action_e {
    PARSEC_GPU_TASK_BATCH_ACCEPT = 0,
    PARSEC_GPU_TASK_BATCH_REJECT = 1,
    PARSEC_GPU_TASK_BATCH_STOP = 2
} parsec_gpu_task_batch_action_t;

/* Callback used by parsec_gpu_task_collect_batch() to decide whether a
 * pending task can be appended to the current batched task ring. It executes
 * inside the collector's traversal of the pending queues of the device streams,
 * which are private to the GPU manager thread and therefore walked without
 * locking. The callback must be short and nonblocking, and must not modify
 * these queues, call the collector recursively, or otherwise reenter
 * pending-task operations on the device streams.
 *
 * Return PARSEC_GPU_TASK_BATCH_ACCEPT to append the candidate,
 * PARSEC_GPU_TASK_BATCH_REJECT to leave it pending and continue, or
 * PARSEC_GPU_TASK_BATCH_STOP to end collection successfully. STOP leaves the
 * current and all unvisited candidates pending.
 */
typedef int (*parsec_gpu_task_batch_cb_t)(parsec_gpu_task_t *candidate,
                                          parsec_gpu_task_t *batch_head,
                                          void *callback_data);

/* Actions returned by a GPU batch split callback. Distinct from the collector
 * actions so the two directions cannot be confused at a call site.
 */
typedef enum parsec_gpu_task_split_action_e {
    PARSEC_GPU_TASK_SPLIT_KEEP = 0,
    PARSEC_GPU_TASK_SPLIT_RETURN = 1,
    PARSEC_GPU_TASK_SPLIT_STOP = 2
} parsec_gpu_task_split_action_t;

/* Callback used by parsec_gpu_task_split_batch() to decide whether a member
 * stays in the batch. It observes the same restrictions as the collector
 * callback: short, nonblocking, and no reentrant pending-task operations on
 * this stream.
 *
 * Return PARSEC_GPU_TASK_SPLIT_KEEP to leave the member attached to
 * batch_head, PARSEC_GPU_TASK_SPLIT_RETURN to hand it back to the stream, or
 * PARSEC_GPU_TASK_SPLIT_STOP to end the walk. STOP keeps the current and all
 * unvisited members attached.
 */
typedef int (*parsec_gpu_task_split_cb_t)(parsec_gpu_task_t *member,
                                          parsec_gpu_task_t *batch_head,
                                          void *callback_data);

/* Function type to transfer data to the GPU device.
 * Transfer transfer the <count> contiguous bytes from
 * task->data[i].data_in to task->data[i].data_out.
 *
 * @param[in] task parsec_task_t containing task->data[i].data_in, task->data[i].data_out.
 * @param[in] flow_mask indicating task flows for which to transfer.
 * @param[in] gpu_stream parsec_gpu_exec_stream_t used for the transfer.
 *
 */
typedef int (parsec_stage_in_function_t)(parsec_gpu_task_t        *gtask,
                                         uint32_t                  flow_mask,
                                         parsec_gpu_exec_stream_t *gpu_stream);


/* Function type to transfer data from the GPU device.
 * Transfer transfer the <count> contiguous bytes from
 * task->data[i].data_out to the copy on device 0.
 *
 * @param[in] task parsec_task_t containing task->data[i].data_in, task->data[i].data_out.
 * @param[in] flow_mask indicating task flows for which to transfer.
 * @param[in] gpu_stream parsec_gpu_exec_stream_t used for the transfer.
 *
 */
typedef int (parsec_stage_out_function_t)(parsec_gpu_task_t        *gtask,
                                          uint32_t                  flow_mask,
                                          parsec_gpu_exec_stream_t *gpu_stream);

typedef struct parsec_gpu_flow_info_s {
    const parsec_flow_t      *flow;         /* Some DSL might not have a task_class, but they still need to provide a flow. */
    size_t                    flow_span;    /* the span of the data on the device. For contiguous layout this is equal to the
                                             * size of the data, for all the other copies this should be the amount of memory
                                             * needed on the device.
                                             */
    parsec_data_collection_t *flow_dc; /* the data collection from which the data originates. When the data copy is local, the data
                                        * collection can be accessed via the data_t, but for all copies coming from the network there
                                        * is no known data collection. Thus, for such cases the DSL need to provide a reference to the
                                        * local data collection to be used for all transfers. This data collection is needed to get
                                        * access to the mtype, to get the memory layout of the copy.
                                        */
    /* The is private to the device code and should not be used outside the device driver */
    parsec_data_copy_t       *source; /* If the driver decides to acquire the data from a different
                                        * source, it will temporary store the best candidate here.
                                        * Only the push that acquires the flow records one, so NULL
                                        * means this task brought nothing in for that flow, either
                                        * because the data was already here or because another task
                                        * is transferring it. A task builder has nothing to say
                                        * here: the driver clears this when it takes the task, so
                                        * that no DSL has to know the rule for the completion to be
                                        * safe.
                                        */
    parsec_data_copy_t       *held_out;   /* The copy this task keeps alive between its pop and its completion,
                                        * see data_out_held in the task. Private to the driver. */

} parsec_gpu_flow_info_t;

#if defined(PARSEC_PROF_TRACE)
typedef enum parsec_gpu_task_prof_exec_state_e {
    PARSEC_GPU_TASK_PROF_EXEC_DISABLED = 0,
    PARSEC_GPU_TASK_PROF_EXEC_PENDING,
    PARSEC_GPU_TASK_PROF_EXEC_OPEN
} parsec_gpu_task_prof_exec_state_t;
#endif

/* Device task wrapper. The DSL allocates it, and the device engine releases it
 * with PARSEC_OBJ_RELEASE once done with it: a DSL that needs to control the
 * disposal of its wrappers creates them with a custom allocator
 * (passed to PARSEC_OBJ_NEW or PARSEC_OBJ_CONSTRUCT).
 */
struct parsec_gpu_task_s {
    parsec_list_item_t                     list_item;
    /* The pending heap and the stream queues both order wrappers directly and
     * therefore cannot follow ec to read parsec_task_t::priority. Inherited
     * from ec when negative on entry into parsec_device_kernel_scheduler(),
     * and refreshed before each stream insertion.
     */
    int32_t                                priority;
    uint64_t                               heap_seq; /**< FIFO tie-break stamp, set by parsec_heap_push(); see pending_heap */
    uint16_t                               task_type;
    uint32_t                               pushout;
    /* One bit per flow, set while this task counts itself among the readers of
     * the copy it was handed as data_out. The reservation takes the reader and
     * the pop gives it back, but a push can be retried in between, so the bit
     * is what keeps the two from happening twice.
     */
    uint32_t                               data_out_readers;
    /* One bit per flow, set while this task holds a reference on the copy it
     * was handed as data_out, which is recorded in the flow info. The pop gives
     * the reader back, after which the device may reclaim the copy, but the
     * DSL only hands the task's output to its successors when the task is
     * completed, later on. The reference is what keeps the copy there until it
     * has, or until the DSL gets its own.
     */
    uint32_t                               data_out_held;
    /* One bit per PARSEC_FLOW_CONCURRENT_WRITE flow counted in the writers of its data_out copy.
     * Set once by the push, cleared by the epilog or the cleanup. */
    uint32_t                               data_out_writers;
    int32_t                                last_status;
    /* Number of consecutive AGAIN continuations of the ring this task heads on
     * an execution stream; see parsec_gpu_again_warn_threshold. */
    int32_t                                again_count;
    /* Number of times the manager woke this task from starved_tasks because the
     * device owed nothing else; see parsec_device_starved_prefetch_tour(). */
    int32_t                                starve_tours;
    parsec_advance_task_function_t         submit;
    parsec_complete_stage_function_t       complete_stage;
    parsec_stage_in_function_t            *stage_in;
    parsec_stage_out_function_t           *stage_out;
#if defined(PARSEC_PROF_TRACE)
    /* The event ID is shared by logical execution and deferred stage events.
     * Keep this 64-bit member before the two 32-bit stage fields.
     */
    uint64_t                               prof_event_id;
    /* Key and object ID saved for a deferred stage end. Prefetch events use the
     * GPU device index, while move-out events use the taskpool ID. Logical
     * execution derives both values directly from ec instead.
     */
    int                                    prof_stage_key_end;
    uint32_t                               prof_stage_object_id;
    /* Combine the body policy with whether an execution interval remains open
     * across an AGAIN continuation.
     */
    parsec_gpu_task_prof_exec_state_t      prof_exec_state;
#endif
    union {
        struct {
            parsec_task_t                 *ec;
            uint64_t                       last_data_check_epoch;
            uint32_t                       nb_flows;
            parsec_gpu_flow_info_t        *flow_info;
            /* The data a command keeps alive until the manager has acted on it
             * (PARSEC_GPU_TASK_TYPE_D2D_COMPLETE). The copy the command names can
             * be detached from its data in the meantime, when the DSL is done with
             * the data, and the command has to find its way back to it. */
            parsec_data_t                 *kept_data;
        };
        struct {
            parsec_data_copy_t            *copy;
        };
    };
};

PARSEC_DECLSPEC PARSEC_OBJ_CLASS_DECLARATION(parsec_gpu_task_t);

/**
 * Specialized GPU tasks for the PTG and DTD DSL. The maximum number of flows being MAX_PARAM_COUNT we
 * can make the gpu_flow_info array part of the struct, to allocate the gpu_task as a single,
 * contiguous block of memory.
 */
typedef struct parsec_gpu_dsl_task_s {
    parsec_gpu_task_t                      super;
    parsec_gpu_flow_info_t                 flows[MAX_PARAM_COUNT];  /* All the flow info necessary for the PTG and DTD DSL */
} parsec_gpu_dsl_task_t;

PARSEC_DECLSPEC PARSEC_OBJ_CLASS_DECLARATION(parsec_gpu_dsl_task_t);

typedef enum parsec_device_transfer_direction_e {
    parsec_device_gpu_transfer_direction_h2d,
    parsec_device_gpu_transfer_direction_d2h,
    parsec_device_gpu_transfer_direction_d2d
} parsec_device_transfer_direction_t;

/**
 * @brief Schedules the copy of a data between its host copy and a copy on
 *    @p gpu_device, on @p gpu_stream, in place of the default copy of span
 *    contiguous bytes.
 *
 * @details Provided by whoever knows the layout of the host copies of the data,
 *    for instance a data collection whose tiles are not contiguous in memory.
 *    The runtime calls it from the default stage in and stage out of the
 *    device, for the transfers in @p direction parsec_device_gpu_transfer_direction_h2d
 *    (@p src is the host copy) and parsec_device_gpu_transfer_direction_d2h
 *    (@p dst is the host copy). The device copy holds span bytes. The function
 *    must only enqueue work on @p gpu_stream, on the device current for the
 *    calling thread: the runtime considers the copy complete once the work
 *    queued on the stream after it is.
 *
 * @return PARSEC_SUCCESS once the copy is enqueued, PARSEC_ERR_NOT_IMPLEMENTED
 *    to let the runtime use its default copy, or another PARSEC error.
 */
typedef int (parsec_data_copy_transfer_function_t)(parsec_device_gpu_module_t        *gpu_device,
                                                   parsec_gpu_exec_stream_t          *gpu_stream,
                                                   parsec_data_copy_t                *dst,
                                                   parsec_data_copy_t                *src,
                                                   parsec_device_transfer_direction_t direction);

/**
 * @brief Returns the datatype of the copies of @p data allocated by the runtime
 *    on the devices, when it differs from the datatype of its host copy.
 */
typedef parsec_datatype_t (parsec_data_copy_device_datatype_function_t)(const parsec_data_t *data);

/**
 * @brief How the devices move the data of a collection, see
 *    parsec_data_collection_t::copy_ops. A NULL function selects the default
 *    behavior of the runtime.
 */
struct parsec_data_copy_ops_s {
    parsec_data_copy_transfer_function_t        *transfer;
    parsec_data_copy_device_datatype_function_t *device_datatype;
};
typedef struct parsec_data_copy_ops_s parsec_data_copy_ops_t;

/**
 * @brief Set the device for the calling thread.
 *
 * @details typically maps to cudaSetDevice or equivalent
 *
 * @return PARSEC_SUCCESS or a PARSEC error
 */
typedef int (*parsec_device_set_device_fn_t)(struct parsec_device_gpu_module_s *gpu);

/**
 * @brief Schedules the asynchronous copy of @p bytes bytes from @p source onto @p dest
 *    on the GPU stream of @p gpu_stream. @p direction must reflect the memory space of
 *    @p source and @p dest.
 *
 * @details typically maps to cudaMemcpyAsync or equivalent
 *
 * @return PARSEC_SUCCESS or a PARSEC error
 */
typedef int (*parsec_device_memcpy_async_fn_t)(struct parsec_device_gpu_module_s *gpu, struct parsec_gpu_exec_stream_s *gpu_stream,
                                                   void *dest, void *source, size_t bytes, parsec_device_transfer_direction_t direction);

/**
 * @brief Schedules the asynchronous copy of @p nb_items entries onto the GPU stream
 *    of @p gpu_stream, as a single (ideally batched) operation. @p dsts, @p srcs,
 *    @p sizes, and @p directions are parallel arrays of length @p nb_items:
 *    entry i copies @p sizes[i] bytes from @p srcs[i] to @p dsts[i], transferring
 *    across the memory spaces described by @p directions[i].
 *
 *    The array shape deliberately mirrors native batched copy primitives (e.g.
 *    cudaMemcpyBatchAsync's dsts/srcs/sizes/count parameters) so that a backend
 *    with a native batched primitive can forward these arrays directly, without
 *    repacking them into some other layout first. @p directions is not needed by
 *    such primitives (the copy kind is inferred from the pointers), but is kept
 *    so that parsec_device_generic_memcpy_multi_async() -- the fallback used by
 *    backends without a native batched primitive -- can still issue the correct
 *    per-item memcpy_async() call.
 *
 *    The four arrays are scratch space for the implementation: it may reorder,
 *    overwrite or drop their entries (e.g. to pack the items it does not move
 *    by other means in front of them), and their content is undefined upon
 *    return, whatever the outcome. The caller must not rely on it after the
 *    call, and cannot pass arrays it shares with anything else. The order in
 *    which the items are moved is unspecified, and items may complete before
 *    the call returns: the caller can only rely on all of them being complete
 *    once the work queued on @p gpu_stream after this call is.
 *
 * @details typically maps to a batched copy primitive (e.g. cudaMemcpyBatchAsync)
 *    if the backend has one, or falls back to issuing @p nb_items individual
 *    memcpy_async calls (see parsec_device_generic_memcpy_multi_async()).
 *
 * @return PARSEC_SUCCESS or a PARSEC error. On error, any subset of the items
 *    may have been moved.
 */
typedef int (*parsec_device_memcpy_multi_async_fn_t)(struct parsec_device_gpu_module_s *gpu, struct parsec_gpu_exec_stream_s *gpu_stream,
                                                      void **dsts, void **srcs, size_t *sizes,
                                                      parsec_device_transfer_direction_t *directions, int nb_items);

/**
 * @brief Record an event on the GPU @p gpu_stream of GPU @p gpu, with index @p idx.
 *
 * @details typically maps to cudaRecordEvent or equivalent. The GPU device must have allocated
 *    @p gpu_stream->super.max_events previously (@p 0 <= event_idx < gpu_stream->super.max_events).
 *
 * @return PARSEC_SUCCESS or a PARSEC error
 */
typedef int (*parsec_device_event_record_fn_t)(struct parsec_device_gpu_module_s *gpu, struct parsec_gpu_exec_stream_s *gpu_stream, int32_t event_idx);

/**
 * @brief Record an event on the GPU @p gpu_stream of GPU @p gpu, with index @p idx.
 *
 * @details typically maps to cudaRecordEvent or equivalent. The GPU device must have allocated
 *    @p gpu_stream->super.max_events previously (@p 0 <= event_idx < gpu_stream->super.max_events).
 *
 * @return 0 if the event recorded at @p event_idx in @p gpu_stream is not ready yet
 *         1 if the event recorded at @p event_idx in @p gpu_stream is ready/completed
 *         a negative value which is a PARSEC error otherwise
 */
typedef int (*parsec_device_event_query_fn_t)(struct parsec_device_gpu_module_s *gpu, struct parsec_gpu_exec_stream_s *gpu_stream, int32_t event_idx);

/**
 * @brief Computes how much memory is available on the GPU. Returns two values:
 *   @p free_mem is the amount of memory available for this process
 *   @p total_mem is the amount of memory on the device (including memory allocated by other processes)
 *
 * @details typically maps to cudaMemGetInfo or equivalent.
 *
 * @return PARSEC_SUCCESS if successful, a PARSEC error otherwise (in which case the parameters are undefined)
 */
typedef int (*parsec_device_memory_info_fn_t)(struct parsec_device_gpu_module_s *gpu, size_t *free_mem, size_t *total_mem);

/**
 * @brief Allocates @p bytes bytes on GPU @p gpu, and returns the address of the allocated memory in @p addr.
 *
 * @details typically maps to cudaMalloc or equivalent.
 *
 * @return PARSEC_SUCCESS if successful, a PARSEC error otherwise (in which case @p addr is undefined)
 */
typedef int (*parsec_device_memory_allocate_fn_t)(struct parsec_device_gpu_module_s *gpu, size_t bytes, void **addr);

/**
 * @brief Frees memory @p addr allocated by @fn parsec_device_memory_allocate_fn_t on the same GPU @p gpu.
 *
 * @details typically maps to cudaFree or equivalent.
 *
 * @return PARSEC_SUCCESS if successful, a PARSEC error otherwise
 */
typedef int (*parsec_device_memory_free_fn_t)(struct parsec_device_gpu_module_s *gpu, void *addr);

/**
 * @brief Find a function incarnation for the given function name
 *
 * @param gpu_device the target GPU
 * @param fname the function name to look for
 * @return address of the symbol that implements this function
 */
typedef void* (*parsec_device_find_incarnation_fn_t)(parsec_device_gpu_module_t* gpu_device, const char* fname);

struct parsec_device_gpu_module_s {
    parsec_device_module_t     super;

    /* This set of base functions is used by the GPU devices to implement their Device Management Functions */
    parsec_device_set_device_fn_t       set_device;
    parsec_device_memcpy_async_fn_t     memcpy_async;
    parsec_device_memcpy_multi_async_fn_t memcpy_multi_async;
    parsec_device_event_query_fn_t      event_query;
    parsec_device_event_record_fn_t     event_record;
    parsec_device_memory_info_fn_t      memory_info;
    parsec_device_memory_allocate_fn_t  memory_allocate;
    parsec_device_memory_free_fn_t      memory_free;
    parsec_device_find_incarnation_fn_t find_incarnation;

    uint8_t                    max_exec_streams;
    uint8_t                    num_exec_streams;
    int16_t                    peer_access_mask;  /**< A bit set to 1 represent the capability of
                                                   *   the device to access directly the memory of
                                                   *   the index of the set bit device.
                                                   */
    volatile int32_t           mutex;
    uint64_t                   data_avail_epoch;  /**< Identifies the epoch of the data status on the device. It
                                                   *   is increased every time a new data is made available, so
                                                   *   that we know which tasks can be evaluated for submission.
                                                   */
    /* The three lists below are reached only by the thread that manages this
     * device, or by one holding its owner token (see
     * parsec_device_acquire_owner_token()), and mutex makes those two states
     * exclusive of each other. Only ever one thread at a time touches them, so
     * they are used through the parsec_list_nolock_* accessors.
     */
    parsec_list_t              gpu_mem_lru;   /* Read-only blocks, and fresh blocks */
    parsec_list_t              gpu_mem_owned_lru;  /* Dirty blocks */
    parsec_list_t              starved_tasks; /**< Tasks that could not reserve the device memory
                                                 *   they need. They remain counted in mutex, and
                                                 *   only a write-back that turns dirty blocks into
                                                 *   reclaimable ones hands them back to the manager.
                                                 */
    parsec_lifo_t              pending;       /**< lock-free LIFO: CPU threads push here */
    parsec_binheap_t           pending_heap;  /**< manager-private max-heap for priority ordering */
    struct zone_malloc_s      *memory;
    parsec_obj_freelist_t      data_copy_freelist;  /**< data copies allocated by the device for its memory */
    parsec_gpu_exec_stream_t **exec_stream;
    size_t                     mem_block_size;
    int64_t                    mem_nb_blocks;
    /* Private to the manager: how long it went without a task completing, see
     * parsec_device_watch_stall(). */
    uint64_t                   stall_executed;  /**< executed_tasks when the manager last saw one complete */
    int64_t                    stall_since;     /**< when that was, in seconds, 0 when not started */
    uint32_t                   stall_ticks;     /**< turns of the manager loop, to look at the clock rarely */
    int                        stall_reported;
#if defined(PARSEC_PROF_TRACE)
    int                        trackable_events;
#endif /* PARSEC_PROF_TRACE */
};

struct parsec_gpu_exec_stream_s {
    struct parsec_gpu_task_s        **tasks;
    char                             *name;
    int32_t                           max_events;  /* number of potential events, and tasks */
    int32_t                           executed;    /* number of executed tasks */
    int32_t                           start;  /* circular buffer management start and end positions */
    int32_t                           end;
    parsec_list_t                    *fifo_pending;
    parsec_list_t                    *fifo_batch;  /* batchable tasks pending on an execution stream,
                                                    * NULL on the data movement streams */
    parsec_gpu_workspace_t           *workspace;
    parsec_info_object_array_t        infos; /**< Per-stream info objects are stored here */

#if defined(PARSEC_PROF_TRACE)
    parsec_profiling_stream_t        *profiling;
    int                               prof_event_track_enable;
#endif  /* defined(PROFILING) */
};

typedef struct parsec_gpu_workspace_s {
    void* workspace[PARSEC_GPU_MAX_WORKSPACE];
    int stack_head;
    int total_workspace;
} parsec_gpu_workspace_t;

/****************************************************
 ** GPU-DATA Specific Starts Here **
 ****************************************************/
PARSEC_DECLSPEC extern int parsec_gpu_output_stream;
PARSEC_DECLSPEC extern int parsec_gpu_verbosity;
PARSEC_DECLSPEC extern int32_t parsec_gpu_d2h_max_flows;
/* Delay the submission of batchable tasks on an execution stream until the work
 * in flight on that stream completed, so they can be batched with later tasks. */
PARSEC_DECLSPEC extern int32_t parsec_gpu_exec_delay_batch;
/* Number of consecutive AGAIN continuations of a ring on an execution stream
 * after which the GPU manager warns that its hook may be waiting for tasks to
 * join its batch, and after which it retires the incarnation for the tasks of
 * the ring if they all have another one to fall back on. 0 disables either. */
PARSEC_DECLSPEC extern int32_t parsec_gpu_again_warn_threshold;
PARSEC_DECLSPEC extern int32_t parsec_gpu_again_disable_threshold;
/* Seconds a device manager may go with tasks to run and none completing before it
 * reports the state of the device memory (warn), and before it stops the run (abort).
 * 0 disables either. */
PARSEC_DECLSPEC extern int32_t parsec_gpu_stall_warn_time;
PARSEC_DECLSPEC extern int32_t parsec_gpu_stall_abort_time;

/**
 * Debugging functions.
 */
void parsec_device_dump_exec_stream(parsec_gpu_exec_stream_t* exec_stream);
void parsec_device_dump_gpu_state(parsec_device_gpu_module_t* gpu_device);

/****************************************************
 ** GPU-DATA Specific Starts Here **
 ****************************************************/

/**
 * Overload the default data_copy_t with a GPU specialized type
 */
typedef parsec_data_copy_t parsec_gpu_data_copy_t;

#include "parsec/data_distribution.h"

/* GPU workspace  ONLY works when PARSEC_ALLOC_GPU_PER_TILE is OFF */
int parsec_device_push_workspace(parsec_device_gpu_module_t* gpu_device, parsec_gpu_exec_stream_t* gpu_stream);
void* parsec_device_pop_workspace(parsec_device_gpu_module_t* gpu_device, parsec_gpu_exec_stream_t* gpu_stream, size_t size);
int parsec_device_free_workspace(parsec_device_gpu_module_t * gpu_device);

parsec_gpu_task_t* parsec_gpu_create_w2r_task(parsec_device_gpu_module_t *gpu_device, parsec_execution_stream_t *es);
/**
 * Build the write-back of one copy that @p gpu_device holds as owner, because
 * somebody asked to see its value on the host. Only the manager of the device
 * may call it. Returns NULL when there is nothing to build, and then
 * @p *retry says whether the copy may still need writing back (it is in use, or
 * on its way out already) or not (the host already has the value).
 * Completed by parsec_gpu_complete_w2r_task() like any other write-back.
 */
#define PARSEC_GPU_W2R_REQUESTED 0x1  /* gpu_task->pushout of a write-back that was asked for */
parsec_gpu_task_t* parsec_gpu_create_w2r_task_for_copy(parsec_device_gpu_module_t *gpu_device,
                                                       parsec_execution_stream_t *es,
                                                       parsec_gpu_data_copy_t *gpu_copy,
                                                       const parsec_dep_data_description_t *host_layout,
                                                       int *retry);
/**
 * Make the host copy a device copy is written back into when its data has none,
 * from the layout the DSL gives to a flow that receives the value. @p span is
 * the number of bytes the device copy holds. The caller holds the lock of
 * @p original. Returns NULL when the copy could not be made.
 */
parsec_data_copy_t* parsec_device_gpu_create_host_mirror(parsec_data_t *original, size_t span,
                                                         const parsec_dep_data_description_t *layout);
/* Returns the number of copies that were written back, and are therefore no
 * longer dirty and can now be evicted by a reservation. */
int parsec_gpu_complete_w2r_task(parsec_device_gpu_module_t *gpu_device, parsec_gpu_task_t *w2r_task, parsec_execution_stream_t *es);

/** Tell whoever asked to be told when the host holds what @p copy held (see parsec_device_request_writeback_notify()). */
void parsec_device_writeback_done(parsec_data_copy_t *copy);

/**
 * Iterate over the tasks pending on gpu_stream and append accepted tasks to
 * batch_head. The pending queues of gpu_stream (fifo_batch, then fifo_pending)
 * are scanned first. When gpu_stream is an execution stream, the batchable
 * tasks pending on the other execution streams of the device (their fifo_batch)
 * are scanned next: they are done with the stage in, so they can execute on any
 * execution stream. The callback receives each pending candidate, the task
 * passed to the submit function, and user data. The scan is intentionally
 * unbounded: the callback is responsible for returning
 * PARSEC_GPU_TASK_BATCH_STOP when its policy has accepted enough work. STOP
 * ends collection successfully and leaves the current and all unvisited
 * candidates pending.
 *
 * The callback executes inside the collector's traversal of the pending
 * queues, which are private to the GPU manager thread and therefore walked
 * without locking. It must be short and nonblocking, and must not modify these
 * queues, call this collector recursively, or otherwise reenter pending-task
 * operations on the device streams.
 * If batching is disabled, unsupported by the head task's selected device, or
 * not enabled on batch_head's selected incarnation, no iteration is performed
 * and batch_head remains a singleton. Pending tasks whose selected incarnation
 * does not support batching on that same selected device are skipped without
 * calling the callback.
 *
 * Returns the number of additional tasks appended to batch_head's ring on
 * success. Any callback result other than PARSEC_GPU_TASK_BATCH_ACCEPT,
 * PARSEC_GPU_TASK_BATCH_REJECT, or PARSEC_GPU_TASK_BATCH_STOP is normalized to
 * PARSEC_HOOK_RETURN_ERROR. If an error is returned, tasks already accepted
 * remain attached to batch_head and the remaining candidates stay pending.
 *
 * On an initial singleton submission, the collector scans the pending queues
 * and builds a tentative ring. On a batched PARSEC_HOOK_RETURN_AGAIN
 * continuation, batch_head already owns the committed ring; the collector
 * leaves it intact, does not scan the pending queues, and returns its existing
 * follower count.
 *
 * A submit result applies to the complete ring. AGAIN records an event and
 * re-enters the submit hook with the same ring after the event completes; it
 * therefore means progress was submitted for every member. NEXT restores the
 * followers before applying the normal singleton NEXT handling to the head.
 * ASYNC transfers every execution context in the ring to the submit hook; the
 * hook must eventually complete or reschedule each one, while the GPU engine
 * releases their device wrappers. ERROR and DISABLE quiesce the affected
 * execution stream and clean the complete batch before the terminal status is
 * propagated. Device-wide recovery after DISABLE is not currently supported.
 *
 * The runtime does not disband an AGAIN ring on its own. Use
 * parsec_gpu_task_split_batch() to give members back to the stream; returning
 * AGAIN retains only what remains attached to batch_head.
 */
int parsec_gpu_task_collect_batch(parsec_gpu_exec_stream_t *gpu_stream,
                                  parsec_gpu_task_t *batch_head,
                                  parsec_gpu_task_batch_cb_t callback,
                                  void *callback_data);

/**
 * Walk the members attached to batch_head and give back the ones the callback
 * declines to keep. This is the inverse of parsec_gpu_task_collect_batch():
 * returned members are removed from the ring and merged into the pending
 * queues of gpu_stream under the ordering policy of the stream, so a hook never
 * has to manipulate the ring or the queues directly. As the collector also takes
 * tasks pending on the other execution streams, this is not necessarily the
 * stream a returned member was taken from: declining a member moves it to
 * gpu_stream.
 *
 * batch_head itself is never visited and always stays attached. It is the task
 * the submit hook was called with and the one the runtime applies the hook
 * result to, so a split always leaves at least a valid singleton to return
 * AGAIN, NEXT, or DONE with.
 *
 * Call this from the submit hook after the collector returns, never from the
 * collector callback while the pending FIFO is being traversed.
 *
 * Returned members stay in the device's care, so the manager's outstanding
 * task count is unchanged. Each one also keeps its open execution-profiling
 * state, and because it goes back on the normal GPU path that interval is
 * closed exactly once at final completion.
 *
 * Returns the number of members handed back to the stream, 0 if batch_head is
 * a singleton. Any callback result other than PARSEC_GPU_TASK_SPLIT_KEEP,
 * PARSEC_GPU_TASK_SPLIT_RETURN, or PARSEC_GPU_TASK_SPLIT_STOP is normalized to
 * PARSEC_HOOK_RETURN_ERROR; members already declined are still returned to the
 * stream before the error propagates, so none are lost.
 */
int parsec_gpu_task_split_batch(parsec_gpu_exec_stream_t *gpu_stream,
                                parsec_gpu_task_t *batch_head,
                                parsec_gpu_task_split_cb_t callback,
                                void *callback_data);

void parsec_device_enable_debug(void);

#if defined(PARSEC_DEBUG_VERBOSE)
char *parsec_device_describe_gpu_task( char *tmp, size_t len, parsec_gpu_task_t *gpu_task );
#endif

#define PARSEC_GPU_TASK_TYPE_KERNEL       0x0000
#define PARSEC_GPU_TASK_TYPE_D2HTRANSFER  0x1000
#define PARSEC_GPU_TASK_TYPE_PREFETCH     0x2000
#define PARSEC_GPU_TASK_TYPE_WARMUP       0x4000
#define PARSEC_GPU_TASK_TYPE_D2D_COMPLETE 0x8000
#define PARSEC_GPU_TASK_TYPE_RELEASE_COPY 0x0800
#define PARSEC_GPU_TASK_TYPE_EVACUATE     0x0400
#define PARSEC_GPU_TASK_TYPE_WRITEBACK    0x0200  /* request, to the manager, for the write-back of one copy */
#define PARSEC_GPU_TASK_TYPE_INVALID      0xf000

#if defined(PARSEC_PROF_TRACE)
#define PARSEC_PROFILE_GPU_TRACK_DATA_IN  0x0001
#define PARSEC_PROFILE_GPU_TRACK_DATA_OUT 0x0002
#define PARSEC_PROFILE_GPU_TRACK_OWN      0x0004
#define PARSEC_PROFILE_GPU_TRACK_EXEC     0x0008
#define PARSEC_PROFILE_GPU_TRACK_MEM_USE  0x0010
#define PARSEC_PROFILE_GPU_TRACK_PREFETCH 0x0020

extern int parsec_device_gpu_one_profiling_stream_per_gpu_stream;

void parsec_device_init_profiling(void);

typedef struct {
    uint64_t size;
    uint64_t data_key;
    uint64_t dc_id;
} parsec_device_gpu_memory_prof_info_t;
#define PARSEC_DEVICE_GPU_MEMORY_PROF_INFO_CONVERTER "size{int64_t};data_key{uint64_t};dc_id{uint64_t}"

#endif  /* defined(PROFILING) */

int parsec_device_memory_reserve( parsec_device_gpu_module_t* gpu_device,
                                      int           memory_percentage,
                                      int           number_blocks,
                                      size_t        eltsize );
int parsec_device_attach( parsec_device_module_t* device, parsec_context_t* context );
int parsec_device_detach( parsec_device_module_t* device, parsec_context_t* context );
int parsec_device_taskpool_register(parsec_device_module_t* device, parsec_taskpool_t* tp);
int parsec_device_taskpool_unregister(parsec_device_module_t* device, parsec_taskpool_t* tp);
int parsec_device_data_advise(parsec_device_module_t *dev, parsec_data_t *data, int advice);
int parsec_device_flush_lru( parsec_device_module_t *device );
void parsec_device_gpu_release_infos( parsec_device_gpu_module_t* gpu_device );
int parsec_device_memory_release( parsec_device_gpu_module_t* gpu_device );

/**
 * Take the right to act on a device that the calling thread does not manage.
 *
 * @return 1 when the device had no manager and the caller now holds it
 *         exclusively, in which case parsec_device_release_owner_token() must be
 *         called once done; 0 when a manager exists and a slot has been reserved
 *         for it, in which case the caller must hand the work over as a command.
 */
int  parsec_device_acquire_owner_token(parsec_device_gpu_module_t *owner);
void parsec_device_release_owner_token(parsec_device_gpu_module_t *owner);

/**
 * Hand a copy over to its owning device for disposal. The copy must already be
 * detached from its data and hold the only reference to itself: from the
 * caller's point of view it is gone once this returns, and the owner's manager
 * takes it off its LRU and returns its device memory when it gets to it.
 */
void parsec_device_send_release_copy_cmd_to_device(parsec_data_copy_t *copy,
                                                   parsec_device_gpu_module_t *owner);

/**
 * Derive parsec_device_peer_mesh_incomplete from the peer access masks of all
 * the accelerators. To be called by each backend once it has established the
 * mask of a device, so that the last device to be attached leaves behind the
 * answer for the complete set.
 */
void parsec_device_gpu_discover_peer_mesh(void);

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
                                void *gpu_task );

/**
 * @brief Generic fallback for parsec_device_memcpy_multi_async_fn_t: issues @p nb_items
 *    individual gpu->memcpy_async() calls. Stops at the first failure instead of
 *    submitting the remaining items: items already issued before the failure are
 *    genuinely queued on the stream (the caller must still account for them, e.g.
 *    by recording an event), so continuing past a failure would only grow that set
 *    without changing the overall (still-failing) outcome.
 *    Used by backends that do not (yet) provide a native batched copy primitive.
 *
 * @return PARSEC_SUCCESS or the PARSEC error encountered
 */
int
parsec_device_generic_memcpy_multi_async(parsec_device_gpu_module_t *gpu, parsec_gpu_exec_stream_t *gpu_stream,
                                         void **dsts, void **srcs, size_t *sizes,
                                         parsec_device_transfer_direction_t *directions, int nb_items);

/* Default stage_in function to transfer data to the GPU device.
 * Transfer transfer the <count> contiguous bytes from
 * task->data[i].data_in to task->data[i].data_out.
 *
 * @param[in] task parsec_task_t containing task->data[i].data_in, task->data[i].data_out.
 * @param[in] flow_mask indicating task flows for which to transfer.
 * @param[in] gpu_stream parsec_gpu_exec_stream_t used for the transfer.
 *
 */
int
parsec_default_gpu_stage_in(parsec_gpu_task_t        *gtask,
                            uint32_t                  flow_mask,
                            parsec_gpu_exec_stream_t *gpu_stream);

/* Default stage_out function to transfer data from the GPU device.
 * Transfer transfer the <count> contiguous bytes from
 * task->data[i].data_in to task->data[i].data_out.
 *
 * @param[in] task parsec_task_t containing task->data[i].data_in, task->data[i].data_out.
 * @param[in] flow_mask indicating task flows for which to transfer.
 * @param[in] gpu_stream parsec_gpu_exec_stream_t used for the transfer.
 *
 */
int
parsec_default_gpu_stage_out(parsec_gpu_task_t        *gtask,
                             uint32_t                  flow_mask,
                             parsec_gpu_exec_stream_t *gpu_stream);

/**
 * The hook of the incarnations given at runtime for an accelerator (see
 * parsec_taskpool_add_incarnation): describe the flows of the task to the
 * device, which calls the body once the data is in place.
 *
 * A written flow is pushed out to the host when one of the successors it
 * goes to for this task is the memory, or a task class without an
 * incarnation for this type of device.
 */
parsec_hook_return_t
parsec_generic_gpu_hook(parsec_execution_stream_t *es, parsec_task_t *task);

/**
 * The GPU submission an execution stream runs the body of. The device code
 * records it on the execution stream for the duration of the call.
 */
typedef struct parsec_gpu_submission_s {
    parsec_device_gpu_module_t *gpu_device;
    parsec_gpu_task_t          *gpu_task;
    parsec_gpu_exec_stream_t   *gpu_stream;
} parsec_gpu_submission_t;

/**
 * The device stream a body called by the device code submits its work to.
 * Only valid during that call.
 */
parsec_gpu_exec_stream_t *parsec_gpu_current_stream(const parsec_execution_stream_t *es);

/**
 * Decide whether a pending task joins the batch of head, with the same return
 * values and restrictions as a parsec_gpu_task_batch_cb_t.
 */
typedef int (*parsec_gpu_batch_match_t)(const parsec_task_t *candidate,
                                        const parsec_task_t *head,
                                        void *data);

/**
 * Batch other pending tasks with the task a body called by the device code is
 * running, for an incarnation given with PARSEC_DEV_CHORE_ALLOW_BATCH. The
 * body then computes all of them, and the runtime completes each one.
 *
 * Collection stops at PARSEC_DEVICE_MAX_BATCH_SIZE tasks. A body that returns
 * AGAIN gets the same batch back when it is called again, without collecting.
 *
 * @param[in] es
 *          The execution stream the body was called with.
 *
 * @param[in] head
 *          The task the body was called with.
 *
 * @param[in] match
 *          Decides which pending tasks join, see parsec_gpu_batch_match_t.
 *
 * @param[in] data
 *          Given to match.
 *
 * @param[out] tasks
 *          The tasks of the batch, head first.
 *
 * @return The number of tasks in tasks, or a negative PARSEC_HOOK_RETURN_*
 *         if match returned an invalid action.
 */
int parsec_gpu_batch(parsec_execution_stream_t *es, parsec_task_t *head,
                     parsec_gpu_batch_match_t match, void *data,
                     parsec_task_t *tasks[PARSEC_DEVICE_MAX_BATCH_SIZE]);

END_C_DECLS

#endif //PARSEC_DEVICE_GPU_H
