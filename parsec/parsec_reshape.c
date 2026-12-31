/**
 * Copyright (c) 2009-2023 The University of Tennessee and The University
 *                         of Tennessee Research Foundation.  All rights
 *                         reserved.
 * Copyright (c) 2023-2026 NVIDIA Corporation.  All rights reserved.
 */

#include "parsec/parsec_config.h"
#include "parsec/parsec_internal.h"

#include "parsec/utils/output.h"
#include "parsec/data_internal.h"
#include "parsec/arena.h"
#include "parsec/class/list.h"
#include "parsec/remote_dep.h"
#include "parsec/datarepo.h"
#include "parsec/utils/debug.h"
#include "parsec/execution_stream.h"
#include "parsec/data_distribution.h"
#include "parsec/mca/device/device.h"
#include "parsec/parsec_comm_engine.h"

#define PARSEC_UNFULFILLED_RESHAPE_PROMISE 0
#define PARSEC_FULFILLED_RESHAPE_PROMISE   1

/**
 * Describe a transfer against the copy that stands in for the one it was
 * described for (see parsec_device_data_copy_pin_value()).
 */
void parsec_dep_description_retarget(parsec_dep_layout_t *layout,
                                     const parsec_data_copy_t *from,
                                     const parsec_data_copy_t *to)
{
    /* Two copies of the same data hold the same value, which is what makes one
     * readable in place of the other, but the DSL is free to give them
     * different shapes. What to send was described against the copy we asked
     * for, so it only carries over to the one we got while the two agree on a
     * layout; otherwise the substitute has to be described by its own. */
    if( PARSEC_SUCCESS == parsec_type_match(from->layout.datatype, to->layout.datatype) ) return;
    layout->datatype = to->layout.datatype;
    layout->count    = 1;
    layout->displ    = 0;
}

/* Does the layout into hold more bytes than the layout from */
static bool layout_outgrows(const parsec_dep_layout_t *into, const parsec_dep_layout_t *from)
{
    int into_size, from_size;
    return PARSEC_SUCCESS == parsec_type_size(into->datatype, &into_size) &&
           PARSEC_SUCCESS == parsec_type_size(from->datatype, &from_size) &&
           (uint64_t)into_size * into->count > (uint64_t)from_size * from->count;
}

/**
 * Copy the data of @p src into @p dst (a host copy) through the layouts of
 * @p layout, with the communication engine.
 *
 * The engine copies between memory it can reach, and does not reach the memory
 * of every device. The source is therefore read from the first copy of its data
 * that holds its value and that the engine can read: the copy itself, or the
 * host mirror.
 *
 * @return false when the value is only held where the engine cannot read it,
 *         by a device that can write it back. Nothing was copied.
 */
static bool copy_layouts(parsec_execution_stream_t *es,
                         parsec_data_copy_t *dst,
                         parsec_data_copy_t *src,
                         const parsec_dep_type_description_t *layout)
{
    parsec_dep_type_description_t described = *layout;
    parsec_data_copy_t *source = parsec_device_data_copy_pin_value(src);
    int rc;

    if( NULL == source ) {
        if( !parsec_device_copy_needs_writeback(parsec_mca_device_get(0), src) ) {
            parsec_fatal("Version %u of data %p is on device %d (copy %p) only, which cannot write it back, "
                         "and the communication engine cannot read it there",
                         src->version, (void*)src->original, (int)src->device_index, (void*)src);
        }
        return false;
    }
    if( source != src ) {
        parsec_dep_description_retarget(&described.from, src, source);
    }
    if( PARSEC_UNLIKELY(source->original->short_columns) &&
        layout_outgrows(&described.to, &described.from) ) {
        parsec_fatal("Data %p is a tile with fewer rows than a full one (the last tile row of a LAPACK "
                     "storage): moving it into a larger layout would put its columns at the wrong place. "
                     "Give the dependency the datatype of the tile.", (void*)source->original);
    }
    rc = parsec_ce.reshape(&parsec_ce, es,
                           dst, described.to.displ, described.to.datatype, described.to.count,
                           source, described.from.displ, described.from.datatype, described.from.count);
    parsec_device_data_copy_unpin_reader(source);
    if( 0 != rc ) {
        parsec_fatal("Moving data through a datatype failed: the source and destination layouts do not hold the same data");
    }
    return true;
}

/* Compare packed bytes without overflowing count * element_size. */
static bool layout_has_bytes(const parsec_dep_layout_t *layout, size_t bytes)
{
    int size;
    return PARSEC_SUCCESS == parsec_type_size(layout->datatype, &size) && size > 0 &&
           0 == bytes % size && bytes / size == layout->count;
}

/* A matching extent alone says nothing about holes, and a short source
 * can leave a suffix untouched. Only skip the refresh for [0, span). */
static bool writeback_covers_tile(const parsec_dep_type_description_t *layout, size_t span)
{
    const parsec_dep_layout_t *to = &layout->to;
    ptrdiff_t lower_bound, extent;
    if( 0 != to->displ || 0 == span || !layout_has_bytes(to, span) ||
        !layout_has_bytes(&layout->from, span) ||
        PARSEC_SUCCESS != parsec_type_contiguous_in_order(to->datatype) ) return false;
    return 1 == to->count ||
           (PARSEC_SUCCESS == parsec_type_extent(to->datatype, &lower_bound, &extent) &&
            extent > 0 && (size_t)extent == span / to->count);
}

/* Retain the device copy only while it owns a value missing from the host.
 * After a pushout the device can still be named as owner, with nothing the
 * host lacks, and a later write on the host supersedes what a device holds. */
static parsec_data_copy_t *retain_newer_owner(parsec_data_copy_t *host)
{
    parsec_data_t *tile = host->original;
    if( NULL == tile || 1 == parsec_nb_devices ) return NULL;

    parsec_atomic_lock(&tile->lock);
    parsec_data_copy_t *owner = tile->owner_device > 0 ? tile->device_copies[tile->owner_device] : NULL;
    if( NULL != owner && tile->device_copies[0] == host && parsec_data_copy_owns_value(owner) &&
        (!host->valid || host->version < owner->version) ) {
        PARSEC_DATA_COPY_RETAIN(owner);
    } else {
        owner = NULL;
    }
    parsec_atomic_unlock(&tile->lock);
    return owner;
}

/* One reference for the producer while it submits its outputs, plus one
 * per asynchronous write. A fast completion cannot wake the producer
 * before it has finished describing all of its writes. */
struct parsec_ptg_writebacks_s {
    parsec_task_t *producer;
    int32_t pending;
};

static void ptg_writeback_done(parsec_execution_stream_t *es, parsec_ptg_writebacks_t *writes)
{
    if( 1 != parsec_atomic_fetch_dec_int32(&writes->pending) ) return;
    parsec_task_t *producer = writes->producer;
    free(writes);
    producer->status = PARSEC_TASK_STATUS_WRITEBACK_DONE;
    PARSEC_LIST_ITEM_SINGLETON(producer);
    __parsec_schedule(es->virtual_process->execution_streams[0], producer, 0);
}

void parsec_ptg_writebacks_submitted(parsec_execution_stream_t *es, parsec_ptg_writebacks_t *writes)
{
    parsec_task_t *producer = writes->producer;
    /* The GPU wrapper (or shifted completion) drops its references when
     * this hook returns. Keep the outputs for the later dependency release. */
    if( NULL != producer->selected_device && PARSEC_DEV_IS_GPU(producer->selected_device->type) ) {
        for( int i = 0; i < producer->task_class->nb_flows; ++i ) {
            const parsec_flow_t *flow = producer->task_class->out[i];
            if( NULL == flow || PARSEC_FLOW_ACCESS_NONE == (flow->flow_flags & PARSEC_FLOW_ACCESS_MASK) )
                continue;
            parsec_data_copy_t *copy = producer->data[flow->flow_index].data_out;
            if( NULL == copy ) continue;
            PARSEC_DATA_COPY_RETAIN(copy);
            producer->held_output_mask |= 1U << flow->flow_index;
        }
    }
    ptg_writeback_done(es, writes);
}

/* A host pin excludes a GPU pushout, but does not make the host current.
 * When the move needs a value only a GPU has, either to merge into the
 * destination or because the source cannot be read, return the retained GPU
 * copy to the caller and drop the pin before requesting the transfer. */
static int try_move(parsec_execution_stream_t *es, const parsec_data_move_t *move,
                    parsec_data_copy_t **refresh)
{
    parsec_data_copy_t *host = move->destination;
    if( !parsec_device_data_copy_try_pin_reader(host) ) return PARSEC_HOOK_RETURN_AGAIN;

    *refresh = retain_newer_owner(host);
    if( NULL != *refresh ) {
        if( !writeback_covers_tile(&move->layout, host->original->span) ) {
            parsec_device_data_copy_unpin_reader(host);
            return PARSEC_HOOK_RETURN_AGAIN;
        }
        PARSEC_DATA_COPY_RELEASE(*refresh);
        *refresh = NULL;
    }
    if( !copy_layouts(es, host, move->source, &move->layout) ) {
        parsec_device_data_copy_unpin_reader(host);
        PARSEC_DATA_COPY_RETAIN(move->source);
        *refresh = move->source;
        return PARSEC_HOOK_RETURN_AGAIN;
    }
    if( NULL != move->future ) {
        /* A new copy of the value of the source in another layout: the same
         * version of it. It lives in a data of its own, so its version is only
         * ever compared with the other copies of that data. */
        parsec_data_copy_take_version(host, move->source, 0);
        /* Nobody else sees the new data yet */
        host->original->short_columns = move->source->original->short_columns;
        parsec_device_data_copy_unpin_reader(host);
        parsec_future_set(move->future, host);
    } else {
        parsec_data_mark_written_back(host, move->minimum_version);
        parsec_device_data_copy_unpin_reader(host);
    }
    if( NULL != move->ptg_writes ) ptg_writeback_done(es, move->ptg_writes);
    return PARSEC_HOOK_RETURN_DONE;
}

typedef struct {
    parsec_task_t super;
    parsec_data_move_t move;
    parsec_data_copy_t *refresh;
    int on_device;  /* try to make the move where the source is */
} deferred_move_t;

/* Only a worker may start a GPU manager. Retry without waiting for a
 * transfer that the submitting thread may itself have to complete. */
static int deferred_move_hook(parsec_execution_stream_t *es, parsec_task_t *task)
{
    deferred_move_t *deferred = (deferred_move_t *)task;
    if( deferred->on_device ) {
        deferred->on_device = 0;
        if( PARSEC_SUCCESS == parsec_device_reshape(es, &deferred->move) )
            return PARSEC_HOOK_RETURN_DONE;
    }
    if( NULL != deferred->refresh ) {
        if( parsec_device_copy_needs_writeback(task->selected_device, deferred->refresh) ) {
            if( PARSEC_SUCCESS != parsec_device_request_writeback(es, deferred->refresh, task, 0) )
                parsec_fatal("Cannot bring the value of copy %p back to the host", (void*)deferred->refresh);
            return PARSEC_HOOK_RETURN_AGAIN;
        }
        PARSEC_DATA_COPY_RELEASE(deferred->refresh);
        deferred->refresh = NULL;
    }
#if defined(DISTRIBUTED)
    /* Leave serialized MPI and DTD continuations to the communication
     * thread. Do not send a busy tile back and forth while a pushout runs. */
    if( !(parsec_ce.parsec_context->flags & PARSEC_CONTEXT_FLAG_COMM_MT) ||
        NULL != deferred->move.resume ) {
        if( parsec_atomic_fetch_add_int32(&deferred->move.destination->readers, 0) < 0 )
            return PARSEC_HOOK_RETURN_AGAIN;
        parsec_remote_dep_enqueue_move(&deferred->move);
        return PARSEC_HOOK_RETURN_DONE;
    }
#endif
    return try_move(es, &deferred->move, &deferred->refresh);
}

static parsec_hook_return_t deferred_move_release(parsec_execution_stream_t *es, parsec_task_t *task)
{
    deferred_move_t *deferred = (deferred_move_t *)task;
    parsec_taskpool_t *taskpool = task->taskpool;
    (void)es;
    PARSEC_DATA_COPY_RELEASE(deferred->move.source);
    free(deferred);
    parsec_taskpool_update_runtime_nbtask(taskpool, -1);
    return PARSEC_HOOK_RETURN_DONE;
}

static const __parsec_chore_t deferred_move_chores[] = {
    { .type = PARSEC_DEV_CPU, .hook = deferred_move_hook },
    { .type = PARSEC_DEV_NONE }
};

/* Not a class of the taskpool: it has no profiling keys and no key functions,
 * and an out-of-range id keeps the task profiler from looking for them. */
static const parsec_task_class_t deferred_move_class = {
    .name = "Deferred data move",
    .task_class_id = UINT8_MAX,
    .incarnations = deferred_move_chores,
    .release_task = deferred_move_release
};

static void defer_move(parsec_execution_stream_t *es, const parsec_data_move_t *move,
                       parsec_data_copy_t *refresh, int on_device)
{
    deferred_move_t *deferred = calloc(1, sizeof(*deferred));
    PARSEC_OBJ_CONSTRUCT(&deferred->super, parsec_task_t);
    deferred->super.task_class = &deferred_move_class;
    deferred->super.taskpool = move->taskpool;
    deferred->super.chore_mask = 1;
    deferred->super.status = PARSEC_TASK_STATUS_HOOK;
    deferred->move = *move;
    deferred->refresh = refresh;
    deferred->on_device = on_device;
    PARSEC_DATA_COPY_RETAIN(move->source);
    parsec_taskpool_update_runtime_nbtask(move->taskpool, 1);
    __parsec_schedule(es->virtual_process->execution_streams[0], &deferred->super, 0);
}

int parsec_data_move(parsec_execution_stream_t *es, const parsec_data_move_t *move)
{
    parsec_data_copy_t *refresh = NULL;
    if( PARSEC_HOOK_RETURN_DONE == try_move(es, move, &refresh) )
        return PARSEC_HOOK_RETURN_DONE;
    defer_move(es, move, refresh, 0);
    return PARSEC_HOOK_RETURN_ASYNC;
}

/* Deferred even from a worker: a reshape is triggered under the lock of its
 * future, and submitting to a device may make this thread its manager. */
int parsec_reshape_defer_to_device(parsec_execution_stream_t *es, const parsec_data_move_t *move)
{
    if( NULL == move->source->original || !parsec_mca_device_is_gpu(move->source->device_index) ) return 0;
    /* Leave the move the host path refuses to it */
    if( move->source->original->short_columns &&
        layout_outgrows(&move->layout.to, &move->layout.from) ) return 0;
    defer_move(es, move, NULL, 1);
    return 1;
}

/* PTG successors may overwrite src in place. Join only writes that leave
 * the submitting thread, counting each once across any number of retries. */
void parsec_ptg_writeback(parsec_execution_stream_t *es, parsec_task_t *producer,
                          parsec_data_copy_t *dst, parsec_data_copy_t *src,
                          const parsec_dep_type_description_t *layout,
                          parsec_ptg_writebacks_t **pending)
{
    parsec_data_move_t move = { .taskpool = producer->taskpool, .source = src, .destination = dst,
                                .layout = *layout, .minimum_version = 1 };
    parsec_data_copy_t *refresh = NULL;
#if defined(DISTRIBUTED)
    const bool can_inline = 0 != (parsec_ce.parsec_context->flags & PARSEC_CONTEXT_FLAG_COMM_MT);
#else
    const bool can_inline = true;
#endif
    if( can_inline && PARSEC_HOOK_RETURN_DONE == try_move(es, &move, &refresh) ) return;

    if( NULL == *pending ) {
        *pending = malloc(sizeof(**pending));
        (*pending)->producer = producer;
        (*pending)->pending = 1;  /* submission is still in progress */
    }
    move.ptg_writes = *pending;
    (void)parsec_atomic_fetch_inc_int32(&move.ptg_writes->pending);
#if defined(DISTRIBUTED)
    if( !can_inline ) {
        parsec_remote_dep_enqueue_move(&move);
        return;
    }
#endif
    defer_move(es, &move, refresh, 0);
}

#if !defined(DISTRIBUTED)
/**
 * Fulfill a reshape promise in a build without remote dependencies.
 *
 * With no communication thread to hand the work to, the calling thread
 * allocates the copy the successors will read and starts the move from the
 * source layout to the destination one. The engine of a process on its own is
 * safe to call from any thread.
 */
void parsec_local_reshape_cb(parsec_base_future_t *future, ... )
{
    void **in_data;
    parsec_execution_stream_t *es;
    parsec_task_t *task;
    va_list ap;

    va_start(ap, future);
    in_data = va_arg(ap, void**);
    es = va_arg(ap, parsec_execution_stream_t*);
    task = va_arg(ap, parsec_task_t*);
    va_end(ap);

    parsec_reshape_promise_description_t *dt = (parsec_reshape_promise_description_t*)*in_data;
    parsec_dep_type_description_t *local = dt->local;
    parsec_data_copy_t *reshape_data;

    if( NULL == local->arena ) {
        parsec_fatal("Data reshaping requires an arena to allocate the reshaped copy from");
    }
    /* The shape sets the arena, the datatype, the count and the displacement of
     * the destination independently, so its count is not a number of arena
     * elements: size the copy the way the receive of a remote reshaped copy is. */
    reshape_data = parsec_arena_get_new_copy(local->arena, parsec_dep_type_arena_count(local->arena, &local->to),
                                             0 /* default device */, local->to.datatype);
    if( NULL == reshape_data ) {
        parsec_fatal("Unable to allocate the copy that receives the reshaped data");
    }
    /* The copy is written where it was allocated, on the host. Mark it as the
     * valid one right away: nothing reads it before the future publishes it,
     * and a consumer that runs on an accelerator stages it in from there. */
    parsec_data_transfer_ownership_to_copy(reshape_data->original, 0, PARSEC_FLOW_ACCESS_WRITE);

    const parsec_data_move_t move = { .taskpool = (NULL == task) ? NULL : task->taskpool,
                                      .source = dt->data, .destination = reshape_data,
                                      .layout = *local, .future = (parsec_datacopy_future_t*)future };
    if( NULL != task && parsec_reshape_defer_to_device(es, &move) ) return;
    (void)parsec_data_move(es, &move);
}

void parsec_remote_dep_memcpy(parsec_execution_stream_t* es,
                              parsec_taskpool_t* tp,
                              parsec_data_copy_t *dst,
                              parsec_data_copy_t *src,
                              parsec_dep_data_description_t* data)
{
    assert( dst );
    /* A PTG assignment advances only the destination's version. */
    const parsec_data_move_t move = { .taskpool = tp, .source = src, .destination = dst,
                                      .layout = data->local, .minimum_version = 1 };
    (void)parsec_data_move(es, &move);
}
#endif  /* !defined(DISTRIBUTED) */

/* A reshape promise's description, its local type description and the two
 * datatypes it matches share one allocation: parsec_new_reshape_promise()
 * makes it, parsec_cleanup_reshape_promise() frees it. */
typedef struct parsec_reshape_promise_storage_s {
    /* desc must be the first member of the struct: cb_fulfill_data_in points
     * to it, and parsec_cleanup_reshape_promise() frees the whole allocation
     * through that pointer. */
    parsec_reshape_promise_description_t desc;
    parsec_dep_type_description_t        local;
    parsec_datatype_t                    match[2];
} parsec_reshape_promise_storage_t;

/**
 *
 * Callback routine to clean up a reshape promise.
 *
 * @param[in] future  datacopy future.
 */
void parsec_cleanup_reshape_promise(parsec_base_future_t *future)
{
    parsec_datacopy_future_t* d_fut = (parsec_datacopy_future_t*)future;
    if(d_fut->cb_fulfill_data_in != NULL){
        parsec_reshape_promise_description_t *future_in_data =
                ((parsec_reshape_promise_description_t *)d_fut->cb_fulfill_data_in);
        /* Release the input datacopy for the reshape, it will only be release
         * once all successors have consumed the future, in case it is needed
         * as an input for nested futures.
         * A fulfilled promise tracks the very copy it retained, and releases
         * it below as its tracked data. A promise that was never triggered
         * tracks nothing and still holds the retain taken when it was created.
         */
        assert( (d_fut->super.status & PARSEC_DATA_FUTURE_STATUS_TRIGGERED) ||
                (NULL == d_fut->super.tracked_data) ||
                (d_fut->super.tracked_data == (void*)future_in_data->data) );
        if( (d_fut->super.status & PARSEC_DATA_FUTURE_STATUS_TRIGGERED) ||
            (NULL == d_fut->super.tracked_data) ){
            PARSEC_DATA_COPY_RELEASE(future_in_data->data);
        }
        /* also frees the local type description and cb_match_data_in */
        free((parsec_reshape_promise_storage_t*)future_in_data);
    }
    if(d_fut->super.tracked_data != NULL){
        parsec_data_copy_t * copy = (parsec_data_copy_t*) d_fut->super.tracked_data;
        PARSEC_DATA_COPY_RELEASE(copy);
    }
}

/**
 *
 * Callback routine to check if the data tracked by the future matches the
 * the JDF requested shape.
 *
 * @param[in] future datacopy future.
 * @param[in] t1 matching data set up when initializing the future. In this case,
 * parsec_datatype_t [2] of the tracked datacopy.
 * @param[in] t2 parsec_dep_data_description_t passed during get_or_trigger
 * invocation.
 * @return 1 if the tracked data matches the requested shape.
 */
int
parsec_reshape_check_match_datatypes(parsec_base_future_t* future, ...)
{
    va_list ap;
    va_start(ap, future);
    parsec_datatype_t *tracked_data_match = va_arg(ap, parsec_datatype_t*);
    parsec_dep_data_description_t *target = va_arg(ap, parsec_dep_data_description_t *);
    va_end(ap);

    return ( (( parsec_type_match(tracked_data_match[0], target->local.from.datatype) == PARSEC_SUCCESS ) /*Same reshaping*/
               && ( parsec_type_match(tracked_data_match[1], target->local.to.datatype) == PARSEC_SUCCESS ))
           || ((PARSEC_DATATYPE_NULL == target->local.from.datatype) /*Default tracked data*/
               && (PARSEC_DATATYPE_NULL == target->local.to.datatype)) );
}

/**
 *
 * Auxiliary routine to create a reshape promise with the given specifications.
 *
 * @param[in] data parsec_dep_data_description_t containing the input datacopy and
 * the reshaping datatypes.
 * @param[in] type indicating PARSEC_UNFULFILLED_RESHAPE_PROMISE or
 * PARSEC_FULFILLED_RESHAPE_PROMISE.
 * @param[in] pred_repo predecessor repo from which consume when the reshape has
 * been fulfilled.
 * @param[in] pred_repo_key on the predecessor repo that is consume when the
 * reshape promise has been fulfilled.
 * @return  parsec_datacopy_future_t* new datacopy_future.
 */
static parsec_datacopy_future_t *
parsec_new_reshape_promise(parsec_dep_data_description_t* data,
                           int type)
{
    parsec_reshape_promise_description_t *future_in_data;
    parsec_datacopy_future_t *data_future;

    data_future = PARSEC_OBJ_NEW(parsec_datacopy_future_t);
    parsec_reshape_promise_storage_t *storage =
        (parsec_reshape_promise_storage_t*)malloc(sizeof(parsec_reshape_promise_storage_t));
    future_in_data = &storage->desc;
    parsec_datatype_t * match_data = storage->match;

    future_in_data->data = data->data;
    future_in_data->local = &storage->local;
    future_in_data->local->arena        = data->local.arena;
    future_in_data->local->from.datatype = data->local.from.datatype;
    future_in_data->local->from.count    = data->local.from.count;
    future_in_data->local->from.displ    = data->local.from.displ;
    future_in_data->local->to.datatype = data->local.to.datatype;
    future_in_data->local->to.count    = data->local.to.count;
    future_in_data->local->to.displ    = data->local.to.displ;
    if(type == PARSEC_UNFULFILLED_RESHAPE_PROMISE) {
        match_data[0]                       = data->local.from.datatype;
        match_data[1]                       = data->local.to.datatype;
    } else {
        match_data[0] = match_data[1]       = future_in_data->data->layout.datatype;
        /* JDF generated code set up src & dst to PARSEC_DATATYPE_NULL
         * to indicate no type on dependency. Correct for possible nested reshapes. */
        future_in_data->local->from.datatype = future_in_data->local->to.datatype = future_in_data->data->layout.datatype;
    }

    future_in_data->remote_recv_guard            = 0;

    parsec_future_init(data_future, parsec_local_reshape_cb, future_in_data,
                       parsec_reshape_check_match_datatypes, match_data,
                       parsec_cleanup_reshape_promise);
    /* We have to retain the data to count the first successor who is
     * going to consume the original data->data in order to reshape it, and
     * all other successors will use directly the reshaped data instead.
     */
    PARSEC_DATA_COPY_RETAIN( future_in_data->data );

    return data_future;
}

/**
 *
 * Callback routine to set up a nested reshape future.
 *
 * @param[inout] future nested datacopy_future that is being created new future
 * will reshape from old_future.from.datatype to cb_data_in.to.datatype.
 * @param[in]    old future from which derive.
 * @param[in]    cb_data_in pointer to the data parsec_dep_data_description_t that
 * used to get_or_trigger the future. Contains the specifications of the reshaping.
 */
void parsec_setup_nested_future(parsec_datacopy_future_t** future, ...)
{
    va_list ap;
    va_start(ap, future);
    parsec_datacopy_future_t* parent_future = va_arg(ap, parsec_datacopy_future_t*);
    parsec_dep_data_description_t *data = va_arg(ap, parsec_dep_data_description_t *);
    va_end(ap);

    parsec_reshape_promise_description_t *old_cb_data_in = (parsec_reshape_promise_description_t *)parent_future->cb_fulfill_data_in;
    parsec_data_copy_t *data_src = old_cb_data_in->data;// = (parsec_data_copy_t *)parent_future->super.tracked_data;
    parsec_data_copy_t *tmp = data->data;
    data->data = data_src; /* set the input datacopy for the reshape */

    /* Save specs from JDF to update matched data */
    parsec_datatype_t match_d0 = data->local.from.datatype;
    parsec_datatype_t match_d1 = data->local.to.datatype;

    /* Update src type with the one from the previous output dep */
    data->local.from.datatype = old_cb_data_in->local->from.datatype;
    data->local.from.count    = old_cb_data_in->local->from.count;
    data->local.from.displ    = old_cb_data_in->local->from.displ;
    *future = parsec_new_reshape_promise(data, PARSEC_UNFULFILLED_RESHAPE_PROMISE);

    /*However the match data has to match the one pass as arg */
    ((parsec_datatype_t*)(*future)->cb_match_data_in)[0] = match_d0;
    ((parsec_datatype_t*)(*future)->cb_match_data_in)[1] = match_d1;

    data->data = tmp; /* restore the contents of the dep_data_description */

#if defined(PARSEC_DEBUG_NOISIER) || defined(PARSEC_DEBUG_PARANOID)
    char type_string[MAX_TASK_STRLEN]="UNFULFILLED";
    char orig_string[MAX_TASK_STRLEN]="NESTED";
    char type_name_src[MAX_TASK_STRLEN] = "NULL";
    char type_name_dst[MAX_TASK_STRLEN] = "NULL";
    if(data->local.from.datatype != PARSEC_DATATYPE_NULL)
        parsec_type_get_name(data->local.from.datatype, type_name_src, MAX_TASK_STRLEN);
    if(data->local.to.datatype != PARSEC_DATATYPE_NULL)
        parsec_type_get_name(data->local.to.datatype, type_name_dst, MAX_TASK_STRLEN);
    PARSEC_DEBUG_VERBOSE(12, parsec_debug_output,
                         "RESHAPE_PROMISE CREATE %s %s [%p:..:%p -> ..:%p] fut %p dtt %s -> %s",
                         type_string, orig_string, data_src, data_src->layout.datatype,
                         data->local.to.datatype,
                         *future, type_name_src, type_name_dst);
#endif  /* defined(PARSEC_DEBUG_NOISIER) || defined(PARSEC_DEBUG_PARANOID) */
}


/**
 * Hand the copy itself to a successor that will read it as it is: the slot of
 * the predecessor's entry holds it, or the successor's entry when the
 * predecessor's slot is taken by something else.
 */
static void
parsec_hand_over_copy(parsec_execution_stream_t *es,
                      parsec_data_copy_t *copy,
                      parsec_release_dep_fct_arg_t *arg,
                      uint8_t predecessor_dep_flow_index,
                      uint8_t successor_dep_flow_index,
                      data_repo_t *successor_repo,
                      parsec_key_t successor_repo_key)
{
    data_repo_entry_t *entry = arg->output_entry;

    if( NULL == entry->data[predecessor_dep_flow_index] ) {
        entry->data[predecessor_dep_flow_index] = copy;
    }
    if( entry->data[predecessor_dep_flow_index] == copy ) {
        /* Count now, take the references once for all the successors */
        if( arg->handed_copy != copy ) {
            parsec_release_dep_fct_take_refs(arg);
            arg->handed_copy = copy;
        }
        arg->handed_refs++;
        arg->output_usage++;
        return;
    }
    entry = data_repo_lookup_entry_and_create(es, successor_repo, successor_repo_key);
    entry->data[successor_dep_flow_index] = copy;
    PARSEC_DATA_COPY_RETAIN(copy);
    parsec_repo_entry_refs_handed(entry, 1);
    data_repo_entry_addto_usage_limit(successor_repo, successor_repo_key, 1);
}

/**
 *
 * Auxiliary routine to create a fulfilled/unfulfilled reshape promise if one was not
 * already created for this data description.
 * The reshape promised can be set up:
 * - on the predecessor repo: in case it is empty
 * - on the successor repo: once the predecessor repo is full.
 * NOTE: flow dependencies are ordered by type & type_remote and
 * type=UNDEFINED (no reshape, fulfilled promise) are place as the first dependency.
 * If there was no fulfilled promise set up on the predecessor before this
 * unfulfilled one, there won't be one.
 *
 * @param[in] es parsec_execution_stream_t.
 * @param[inout] data contains the description of the reshape and holds the
 * new future that is created on the first invocation (when data.data_future==NULL).
 * @param[in] predecessor_dep_flow_index predecessor repo info.
 * @param[inout] predecessor_repo predecessor repo info.
 * @param[in] predecessor_repo_entry predecessor repo info.
 *
 * @param[in] successor_dep_flow_index successor repo info.
 * @param[inout] successor_repo successor repo info.
 * @param[in] successor_repo_key successor repo info.
 *
 * @param[out] setup_repo repo on which the reshape has been set up.
 * @param[out] setup_repo_key key on repo on which the reshape has been set up.
 * @param[inout] output_usage counter for the predecessor repo usage.
 *
 * @param[in] promise_type fulfilled or unfulfilled reshape promise.
 */
static void
parsec_create_reshape_promise(parsec_execution_stream_t *es,
                              parsec_dep_data_description_t *data,
                              uint8_t predecessor_dep_flow_index,
                              data_repo_t *predecessor_repo,
                              data_repo_entry_t *predecessor_repo_entry,
                              uint8_t successor_dep_flow_index,
                              data_repo_t *successor_repo,
                              parsec_key_t successor_repo_key,
                              data_repo_t **setup_repo,
                              parsec_key_t *setup_repo_key,
                              uint32_t *output_usage,
                              int promise_type)
{
    parsec_reshape_promise_description_t *future_in_data;
    uint8_t setup_flow_index;
    data_repo_entry_t *setup_repo_entry = NULL;
    int new_future = 0;
    (void)future_in_data;

    /* This routine relies on iterate_succcessors running on outputs ordered by
     * reshape type:
     * - first, the dependencies with an undefined reshape type.
     * - subsequent dependencies will be in order of reshape type.
     * This enables the usage of data->data_future to pass along the reshape promise
     * shared among output dependencies with the same reshape type.
     * When the reshape type changes, data->data_future must be set to NULL.
     */

    assert( predecessor_repo_entry != NULL ); /* pred_entry is now created at the beginning of release_deps_of */
    *setup_repo = predecessor_repo;
    *setup_repo_key = predecessor_repo_entry->ht_item.key;
    setup_flow_index = predecessor_dep_flow_index;
    setup_repo_entry = predecessor_repo_entry;

    if ( predecessor_repo_entry->data[predecessor_dep_flow_index] != NULL ) {
        if(promise_type == PARSEC_UNFULFILLED_RESHAPE_PROMISE) {
            /* New unfulfilled reshape promises are set up on the successor repo
             * in case the predecessor repo is already occupied. */
            *setup_repo = successor_repo;
            *setup_repo_key = successor_repo_key;
            setup_flow_index = successor_dep_flow_index;
            setup_repo_entry = data_repo_lookup_entry_and_create(es, successor_repo,
                                                               successor_repo_key);
        } else {
            /* A copy handed over as it is leaves no promise to share */
            const parsec_data_copy_t *slot = predecessor_repo_entry->data[predecessor_dep_flow_index];
            data->data_future = parsec_repo_slot_is_promise(slot) ? parsec_repo_slot_promise(slot) : NULL;
            /* New fulfilled promises are set up on the successor repo in case
             * they track a data different to the one tracked by the predecessor repo.
             * The predecessor repo may hold an unfulfilled promise instead: after a
             * reception, one payload of this flow may have been received packed and
             * another one with the datatype of its successor. The unfulfilled promise
             * does not track this data either, and must not be triggered from here,
             * with no execution stream and no task to run the reshape for. */
            if( (NULL == data->data_future) ||
                !(data->data_future->super.status & PARSEC_DATA_FUTURE_STATUS_COMPLETED) ||
                (data->data != parsec_future_get_or_trigger(data->data_future, NULL, NULL, NULL, NULL)) ) {
                /* This case happens when a predecessor sends multiple copies with
                 * different shapes (type_remote) on the same output flow to a set
                 * of successors on the same remote destination node.
                 * Release_deps is invoked with the correct copy and by setting it up
                 * on the successors repo, we work around having only one pred_entry on
                 * a flow generating multiple remote outputs.
                 * (only case a fulfilled reshape promised is set up on the successors
                 * repo; no reshaping deps are the first ones on the dependency list
                 * and they fill the pred repo if they exist).
                 */
                *setup_repo = successor_repo;
                *setup_repo_key = successor_repo_key;
                setup_flow_index = successor_dep_flow_index;
                setup_repo_entry = data_repo_lookup_entry_and_create(es, successor_repo,
                                                                     successor_repo_key);
                data->data_future = NULL; /* Force the generation of a new reshape. */
            }
        }
    }


    if ( data->data_future == NULL ) {
        /* Create a new future in case one is not already available. */
        data->data_future = parsec_new_reshape_promise(data, promise_type);
        new_future = 1;

        if(promise_type == PARSEC_FULFILLED_RESHAPE_PROMISE) {
            parsec_future_set(data->data_future, data->data);
        }
    }

    future_in_data = ((parsec_reshape_promise_description_t *)data->data_future->cb_fulfill_data_in);
    assert( data->data == future_in_data->data );

    /* retain the future if it's being reused. */
    if ( !new_future ) PARSEC_OBJ_RETAIN(data->data_future);

    /* Set up the reshape promise. */
    setup_repo_entry->data[setup_flow_index] = parsec_repo_slot_of_promise(data->data_future);
    /* Increase the usage count of the repo where the reshape has been set up. */
    if ( (*setup_repo == successor_repo) && (( *setup_repo_key == successor_repo_key )) ) {
        /* If the reshape promise is set up on the successor repo, usage limit
         * is increase now. */
        data_repo_entry_addto_usage_limit(*setup_repo, *setup_repo_key, 1);
    } else {
        /* If the reshape promise is set up on the predecessor repo, output_usage
         * is increase now to track the usage, and the limit is set on release_deps
         * later on.
         * Note, when creating inline reshape promise reading from desc, output_usage
         * will be null.
         */
        if( NULL != output_usage ) (*output_usage)++;
    }
}

/* Size of count elements of dtt once packed. The packed size is a property
 * of the transport: fall back on the raw type size when no backend is up to
 * answer. */
static int
parsec_reshape_packed_size(uint64_t count, parsec_datatype_t dtt)
{
    int dsize = 0;
    if( (NULL == parsec_ce.pack_size) ||
        (PARSEC_SUCCESS != parsec_ce.pack_size(&parsec_ce, count, dtt, &dsize)) ) {
        if( PARSEC_SUCCESS != parsec_type_size(dtt, &dsize) ) {
            dsize = 0;
        }
        dsize *= (int)count;
    }
    return dsize;
}

/**
 *
 * Routine to set up a reshape promise invoke during the first call of
 * iterate_successors_of on release_deps_of (also includes running
 * release_deps_of after receiving data from a remote predecessor).
 *
 * Setting up reshape promises shared among local or remote successors.
 * Two scenarios:
 * - No reshaping needed: fulfilled promise set up on predecessor repo.
 * - Reshaping needed: unfulfilled promise set up on the predecessor if
 * the repo is free, otherwise on the successors repo.
 *
 * * (data->local.*_count == 0) corresponds to CTL flow.
 * * (data->local.*_datatype == PARSEC_DATATYPE_NULL) corresponds with no reshaping type.
 *
 * During release_deps_of a fake remote predecessor (from which this node has
 * received data) this routine detects PARSEC_DATATYPE_PACKED and generates
 * the appropriate reshape promises for the successors reception datatypes.
 *
 * NOTE: flow dependencies are ordered by type & type_remote and
 * type=UNDEFINED (no reshape, fulfilled promise) are placed as the first
 * dependencies.
 *
 * @param[in] es parsec_execution_stream_t.
 * @param[in] newcontext successor parsec_task_t.
 * @param[in] oldcontext current parsec_task_t.
 * @param[in] dep parsec_dep_t.
 * @param[inout] data contains the description of the reshape and holds the
 * future that is created on the first invocation. This enables passing the future
 * along the different successors on the same dependency.
 * @param[in] src_rank source rank.
 * @param[in] dst_rank destination rank.
 * @param[in] dst_vpid
 * @param[in] successor_repo successor repo for unfulfilled reshape promises.
 * @param[in] successor_repo_key key on successor repo for the successor task.
 * @param[in] param parsec_release_dep_fct_arg_t
 * @return PARSEC_ITERATE_CONTINUE to iterate over all successors.
 */

parsec_ontask_iterate_t
parsec_set_up_reshape_promise(parsec_execution_stream_t *es,
                              const parsec_task_t *newcontext,
                              const parsec_task_t *oldcontext,
                              const parsec_dep_t* dep,
                              parsec_dep_data_description_t* data,
                              int src_rank, int dst_rank, int dst_vpid,
                              data_repo_t *successor_repo, parsec_key_t successor_repo_key,
                              void *param)
{

    (void)dst_vpid;(void)oldcontext;
    data_repo_t *setup_repo;
    parsec_key_t setup_repo_key;
    int promise_type;
    int copy_needed = 0;

    parsec_release_dep_fct_arg_t *arg = (parsec_release_dep_fct_arg_t *)param;

    if( (data->data == NULL) /* NULL data, can this happened apart from the tests?*/
       || (data->local.from.count == 0) /* CTL FLOW*/){
        return PARSEC_ITERATE_CONTINUE;
    }

    /* Check we have a correct type on the data. Otherwise no reshaping is requested.
     * (Don't force user to defined a datatype if no distributed run.
     *  e.g. tests/interfaces/ptg/compiler_checks/write_check ) */
    assert( (data->data->layout.datatype != PARSEC_DATATYPE_NULL)
            || ((data->local.to.datatype == data->data->layout.datatype)
               && (data->local.from.datatype == data->data->layout.datatype)));

    if (dst_rank != es->virtual_process->parsec_context->my_rank){
        /* avoid setting up reshape for remotes */
        return PARSEC_ITERATE_CONTINUE;
    }

    if(arg->action_mask & PARSEC_ACTION_RESHAPE_REMOTE_ON_RELEASE){
        /* Faking predecessor to release local dependencies. */
        if (dst_rank != es->virtual_process->parsec_context->my_rank){
            /* if this dep is not for this rank we don't care */
            return PARSEC_ITERATE_CONTINUE;
        }
        const size_t mixed_bytes = data->data->original->mixed_receive_bytes;
        const int packed =
            PARSEC_SUCCESS == parsec_type_match(data->data->layout.datatype, PARSEC_DATATYPE_PACKED);
        if( !packed && (0 == mixed_bytes) ) {
            /* Data has been received with the expected remote type of the
             * successor contained on data->data->layout.datatype. */
            data->local.to.datatype = data->local.from.datatype = data->data->layout.datatype;
        } else {
            /* The successors declare the payload differently: it was received
             * as bytes, or with the description of one of them. */
            const parsec_task_class_t* fct = newcontext->task_class;
            uint32_t flow_mask = (1U << dep->flow->flow_index) | 0x80000000;  /* in flow */
            int dsize;
            parsec_dep_data_description_t aux_data;

            memset(&aux_data, 0, sizeof(aux_data));
            /* The size of the payload, which the properties of the dependency
             * see. A packed copy spans exactly it (remote_dep_copy_allocate). */
            const size_t held = packed ? data->data->original->span : mixed_bytes;
            aux_data.incoming_bytes = held;
            if ( PARSEC_HOOK_RETURN_DONE == fct->get_datatype(es, newcontext, oldcontext, &flow_mask, &aux_data)){
                parsec_fatal("Unable to find unpacking datatype.");
            }
            dsize = parsec_reshape_packed_size(aux_data.wire.layout.count, aux_data.wire.layout.datatype);
            /* A successor shares the buffer when it declares what the payload
             * was received with, and does not write: the other successors
             * convert from these bytes whenever they run. */
            if( !packed &&
                (aux_data.wire.layout.datatype == data->data->layout.datatype) &&
                ((PARSEC_ARENA_AUTO == aux_data.wire.arena) ==
                 (PARSEC_ARENA_AUTO == data->data->arena_chunk->origin)) &&
                ((size_t)dsize <= held) &&
                !(dep->flow->flow_flags & PARSEC_FLOW_ACCESS_WRITE) ) {
                data->local.to.datatype = data->local.from.datatype = data->data->layout.datatype;
            } else {
                copy_needed = 1;
                data->local.arena = aux_data.wire.arena;
                data->local.to    = aux_data.wire.layout;
                data->local.from  = aux_data.wire.forward;
                data->local.from.datatype = PARSEC_DATATYPE_PACKED;
                /* Packed bytes start the copy (remote_dep_wire_pack); otherwise
                 * they were received at the displacement every successor gives. */
                if( packed ) data->local.from.displ = 0;
                /* A successor may declare more than the producer sent (a padded
                 * receive). Its buffer keeps the declared size, but only what was
                 * received can be unpacked into it: all the bytes held, which
                 * fill the first bytes of the receive whether or not they end on
                 * an element boundary. */
                if( (dsize > 0) && ((size_t)dsize > held) ) {
                    dsize = (int)held;
                }
                data->local.from.count = dsize;
            }

            /* Check if the previous future set up on iterate successor is tracking the same
             * data with the same reshaping. This can not be the case when after a reception,
             * as we may generate different reshaping from PACKED to successors remote_type.
             * (data->data_future is only clean up during iterate_successors when the predecessor
             * remote type changes, there's no info about the successor remote type).
             * The datatypes are not enough: the copy the reshape makes is sized
             * by the successor's arena and count, which may differ (a padded
             * receive and an AUTO one of the same layout).
             */
            if(data->data_future != NULL) {
                const parsec_reshape_promise_description_t *prev =
                    (const parsec_reshape_promise_description_t*)data->data_future->cb_fulfill_data_in;
                if( (0 == parsec_reshape_check_match_datatypes((parsec_base_future_t*)data->data_future,
                                                               data->data_future->cb_match_data_in, data)) ||
                    (NULL == prev) || (NULL == prev->local) ||
                    (prev->local->arena != data->local.arena) ||
                    (prev->local->to.count != data->local.to.count) ||
                    (prev->local->to.displ != data->local.to.displ) ) {
                    data->data_future = NULL;
                }
            }
        }
    }


    if( !copy_needed &&
        (  ( parsec_type_match(data->local.to.datatype, PARSEC_DATATYPE_NULL) == PARSEC_SUCCESS) /* No reshape dtt on dep: fulfilled reshape promise */
        || ( parsec_type_match(data->local.to.datatype, data->data->layout.datatype) == PARSEC_SUCCESS) ) )   /* Same dtt: fulfilled reshape promise*/
    {
        promise_type = PARSEC_FULFILLED_RESHAPE_PROMISE;
    }else{
        promise_type = PARSEC_UNFULFILLED_RESHAPE_PROMISE;
    }
    if( (PARSEC_FULFILLED_RESHAPE_PROMISE == promise_type) &&
        (dep->belongs_to->flow_flags & PARSEC_FLOW_HANDS_OVER_COPY) ) {
        parsec_hand_over_copy(es, data->data, arg,
                              dep->belongs_to->flow_index, dep->flow->flow_index,
                              successor_repo, successor_repo_key);
        return PARSEC_ITERATE_CONTINUE;
    }

    parsec_create_reshape_promise(es,
                                  data,
                                  dep->belongs_to->flow_index, arg->output_repo, arg->output_entry,  /*Current task*/
                                  dep->flow->flow_index, successor_repo, successor_repo_key, /* Successor task */
                                  &setup_repo,
                                  &setup_repo_key,
                                  &arg->output_usage,
                                  promise_type);

    if(arg->action_mask & PARSEC_ACTION_RESHAPE_REMOTE_ON_RELEASE){
        /* Mark this future as originated after a reception
         * to be able to avoid re-reshaping on input during data_lookup.
         */
        parsec_reshape_promise_description_t* data_in =
                (parsec_reshape_promise_description_t*)data->data_future->cb_fulfill_data_in;
        data_in->remote_recv_guard = PARSEC_AVOID_RESHAPE_AFTER_RECEPTION;
    }

#if defined(PARSEC_DEBUG_NOISIER) || defined(PARSEC_DEBUG_PARANOID)
    char tmpo[MAX_TASK_STRLEN], tmpt[MAX_TASK_STRLEN];
    char type_string[MAX_TASK_STRLEN]="UNFULFILLED";
    parsec_task_snprintf(tmpo, MAX_TASK_STRLEN, oldcontext);
    parsec_task_snprintf(tmpt, MAX_TASK_STRLEN, newcontext);
    if( promise_type == PARSEC_FULFILLED_RESHAPE_PROMISE){
        type_string[0]=type_string[1]='*';
    }
    char orig_string[MAX_TASK_STRLEN]="REMOTE";
    if( dst_rank == src_rank ) {
        sprintf(orig_string, "LOCAL");
    }
    char side_string[MAX_TASK_STRLEN]="TO";
    if(arg->action_mask & PARSEC_ACTION_RESHAPE_REMOTE_ON_RELEASE){
        sprintf(side_string, "FOR");
    }

    char type_name_src[MAX_TASK_STRLEN] = "NULL";
    char type_name_dst[MAX_TASK_STRLEN] = "NULL";
    char type_name_data[MAX_TASK_STRLEN] = "NULL";
    if(data->local.from.datatype!=PARSEC_DATATYPE_NULL) parsec_type_get_name(data->local.from.datatype, type_name_src, MAX_TASK_STRLEN);
    if(data->local.to.datatype!=PARSEC_DATATYPE_NULL) parsec_type_get_name(data->local.to.datatype, type_name_dst, MAX_TASK_STRLEN);
    if(data->data->layout.datatype!=PARSEC_DATATYPE_NULL) parsec_type_get_name(data->data->layout.datatype, type_name_data, MAX_TASK_STRLEN);

    PARSEC_DEBUG_VERBOSE(12, parsec_debug_output,
                         "th%d RESHAPE_PROMISE CREATE %s %s %s [%p:%s:%p -> %s:%p] flow_idx %u fut %p on %s(%p) k%d dtt %s -> %s [data %s]",
                         es->th_id, type_string, side_string, orig_string, data->data, tmpo, data->data->layout.datatype,
                         tmpt, data->local.to.datatype,
                         dep->belongs_to->flow_index,
                         data->data_future,
                         (setup_repo == successor_repo)? "SUCC_REPO" : "PRED_REPO", setup_repo, setup_repo_key, type_name_src, type_name_dst, type_name_data);

#endif
    assert(data->data_future != NULL);

    return PARSEC_ITERATE_CONTINUE;
}

/**
 *
 * Auxiliary routine to create an inline reshape promise, i.e., creating and
 * fulfilling a local future promise (only the current task instance is involved).
 * Each thread accessing the same original tile on the matrix will
 * create a new reshaped copy.
 * The reshape promise is stored on the task instance repo entry
 * (for reshape promises) while it's been triggered and completed.
 *
 * @param[in] es parsec_execution_stream_t.
 * @param[in] tp parsec_taskpool_t.
 * @param[in] task current parsec_task_t.
 * @param[in] dep_flow_index index of the flow in the task
 * @param[in] reshape_repo repo for unfulfilled reshape promises.
 * @param[in] reshape_entry_key key on repo for unfulfilled reshape promises.
 * @param[in] data contains the description of the reshape.
 * @param[out] reshape the new reshape datacopy.
 * @return PARSEC_HOOK_RETURN_AGAIN when the reshaping has been trigger and
 * will be performed by the communication thread; PARSEC_HOOK_RETURN_RESHAPE_DONE
 * once the reshape has been completed and datacopy set up on reshape.
 */
static int
parsec_get_copy_reshape_inline(parsec_execution_stream_t *es,
                               parsec_taskpool_t* tp,
                               parsec_task_t *task,
                               uint8_t dep_flow_index,
                               data_repo_t *reshape_repo,
                               parsec_key_t reshape_entry_key,
                               parsec_dep_data_description_t *data,
                               parsec_data_copy_t**reshape)
{
    (void) tp;
    data_repo_entry_t *reshape_repo_entry = NULL;
    data_repo_t *setup_repo;
    parsec_key_t setup_repo_key;

    /* Set up the reshaping promise */
    reshape_repo_entry = data_repo_lookup_entry(reshape_repo, reshape_entry_key);
    assert( reshape_repo_entry != NULL ); /* repo has been created at the beginning of data_lookup*/
    if (reshape_repo_entry != NULL){ /* reshape promise already set up on the repo */
        /* The input was read from memory: only this routine fills the slot */
        const parsec_data_copy_t *slot = reshape_repo_entry->data[dep_flow_index];
        data->data_future = (NULL != slot) ? parsec_repo_slot_promise(slot) : NULL;
    }

    if(data->data_future == NULL) {
        parsec_create_reshape_promise(es,
                                      data,
                                      dep_flow_index, reshape_repo, reshape_repo_entry, /* Current task */
                                      0xFF, NULL, -1, /* Successor task */
                                      &setup_repo,
                                      &setup_repo_key,
                                      NULL,
                                      PARSEC_UNFULFILLED_RESHAPE_PROMISE);


#if defined(PARSEC_DEBUG_NOISIER) || defined(PARSEC_DEBUG_PARANOID)
        char task_name[MAX_TASK_STRLEN];
        parsec_task_snprintf(task_name, MAX_TASK_STRLEN, task);

        char type_name_src[MAX_TASK_STRLEN] = "NULL";
        char type_name_dst[MAX_TASK_STRLEN] = "NULL";
        char type_name_data[MAX_TASK_STRLEN] = "NULL";
        if(data->local.from.datatype!=PARSEC_DATATYPE_NULL) parsec_type_get_name(data->local.from.datatype, type_name_src, MAX_TASK_STRLEN);
        if(data->local.to.datatype!=PARSEC_DATATYPE_NULL) parsec_type_get_name(data->local.to.datatype, type_name_dst, MAX_TASK_STRLEN);
        if(data->data->layout.datatype!=PARSEC_DATATYPE_NULL) parsec_type_get_name(data->data->layout.datatype, type_name_data, MAX_TASK_STRLEN);

        PARSEC_DEBUG_VERBOSE(12, parsec_debug_output,
                             "th%d RESHAPE_PROMISE CREATE %s %s [%s:%p:%p -> %p] flow_idx %u fut %p on %s(%p) k%d dtt %s -> %s [data %s]",
                             es->th_id, "UNFULFILLED", "LOCAL INLINE", task_name, data->data, data->data->layout.datatype,
                             data->local.to.datatype,
                             dep_flow_index,
                             data->data_future,
                             "CURR_REPO", setup_repo, setup_repo_key, type_name_src, type_name_dst, type_name_data);
#endif
    }

    /* Trigger and obtain reshape data */
    assert(data->data_future!= NULL);
    *reshape = parsec_future_get_or_trigger(data->data_future, NULL, NULL, es, task);
    if(*reshape == NULL){
        return PARSEC_HOOK_RETURN_AGAIN;
    }

    PARSEC_DEBUG_VERBOSE(12, parsec_debug_output,
                         "th%d RESHAPE_PROMISE OBTAINED [%p:%p] fut %p",
                         es->th_id, *reshape, (*reshape)->layout.datatype, data->data_future);

    /* reshape completed */
    PARSEC_DATA_COPY_RETAIN(*reshape);
    PARSEC_OBJ_RELEASE(data->data_future);
    /* Clean up the old stuff on the repo used temporarily to hold
     * the inline reshape promise.
     */
    reshape_repo_entry->data[dep_flow_index] = NULL;

    return PARSEC_HOOK_RETURN_RESHAPE_DONE;
}

/**
 *
 * Routine to obtain a reshaped copy matching the specifications when reading
 * a tile from the data collection.
 * If a reshape needs to be performed, it is done using an inline reshape
 * promise, i.e., creating and fulfilling a local future promise (only
 * the current task instance is involved). Each thread accessing the same
 * original tile on the matrix will create a new reshaped copy.
 * Used in data_lookup_of for the second-level reshaping (the local one, not
 * set up by predecessors)
 * The reshape promise is stored on the task instance repo entry
 * while it's been trigger and completed.
 *
 * @param[in] es parsec_execution_stream_t.
 * @param[in] tp parsec_taskpool_t.
 * @param[in] task current parsec_task_t.
 * @param[in] dep_flow_index index of the flow in the task.
 * @param[in] reshape_repo repo to hold the reshape promise.
 * @param[in] reshape_entry_key key on the repo to hold the reshape promise.
 * @param[in] data contains the description of the reshape.
 * @param[out] reshape the new reshape datacopy.
 * @return PARSEC_HOOK_RETURN_AGAIN when the reshaping has been trigger and
 * will be performed by the communication thread; PARSEC_HOOK_RETURN_RESHAPE_DONE
 * once the reshape has been completed and datacopy set up on reshape.
 */
int
parsec_get_copy_reshape_from_desc(parsec_execution_stream_t *es,
                                  parsec_taskpool_t* tp,
                                  parsec_task_t *task,
                                  uint8_t dep_flow_index,
                                  data_repo_t *reshape_repo,
                                  parsec_key_t reshape_entry_key,
                                  parsec_dep_data_description_t *data,
                                  parsec_data_copy_t**reshape)
{
    /* In this case, we have read from a local descA and we need to reshape
     * it to the correct type.
     * Data is always fill with correct information.
     */
    int ret;
    if(data->data == NULL) /* NULL data, can this happen apart from the tests?*/
    {
        return PARSEC_HOOK_RETURN_DONE_NO_RESHAPE;
    }

    int needs_reshape = NULL != data->local.arena &&
                        PARSEC_SUCCESS != parsec_type_match(data->local.to.datatype, data->data->layout.datatype);
    /* A direct collection input starts at the host, but an application may
     * have published a newer value in its permanent accelerator buffer. The
     * scheduler can consume that copy directly or request a write-back. A
     * reshape, however, needs the host layout before scheduling the body. */
    parsec_data_t *original = data->data->original;
    if( NULL != original && original->has_user_device_copy ) {
        parsec_data_copy_t *source = NULL;
        parsec_atomic_lock(&original->lock);
        if( original->owner_device > 0 ) {
            parsec_data_copy_t *owner = original->device_copies[original->owner_device];
            if( NULL != owner && !(owner->flags & PARSEC_DATA_FLAG_PARSEC_OWNED) &&
                parsec_data_copy_owns_value(owner) &&
                owner->version > data->data->version ) source = owner;
        }
        parsec_atomic_unlock(&original->lock);
        if( NULL != source ) {
            if( !needs_reshape ) {
                *reshape = source;
                return PARSEC_HOOK_RETURN_DONE_NO_RESHAPE;
            }
            if( PARSEC_SUCCESS != parsec_device_request_writeback(es, source, task, dep_flow_index) )
                parsec_fatal("Cannot bring application copy %p to the host for reshape", source);
            return PARSEC_HOOK_RETURN_AGAIN;
        }
    }
    if( !needs_reshape ) return PARSEC_HOOK_RETURN_DONE_NO_RESHAPE;
    assert(data->data->layout.datatype != PARSEC_DATATYPE_NULL); /* If this happens probably the datacollection has not a default dtt */

    ret = parsec_get_copy_reshape_inline(es, tp, task,
                                             dep_flow_index,
                                             reshape_repo, reshape_entry_key,
                                             data, reshape);

    return ret;
}


/**
 *
 * Routine to obtain a reshaped copy matching the specifications on an input
 * dependency from a predecessor.
 * The reshape promise set up by the predecessor (fulfilled or unfulfilled) is
 * passed on the parsec_dep_data_description_t data_future.
 * If the input dependency hasn't a reshape type, the based copy tracked by the
 * future will be returned, otherwise, if a different type from the based
 * data tracked by the future is requested, a new nested future will be set up internally
 * by the future.
 *
 * @param[in] es parsec_execution_stream_t.
 * @param[in] tp parsec_taskpool_t.
 * @param[in] task current parsec_task_t.
 * @param[in] dep_flow_index index of the flow in the task.
 * @param[in] reshape_repo repo to hold the reshape promise. Not used.
 * @param[in] reshape_entry_key key on the repo to hold the reshape promise. Not used.
 * @param[in] data contains the description of the reshape.
 * @param[out] reshape the new reshape datacopy.
 * @return PARSEC_HOOK_RETURN_AGAIN when the reshaping has been trigger and
 * will be performed by the communication thread; PARSEC_HOOK_RETURN_RESHAPE_DONE
 * once the reshape has been completed and datacopy set up on reshape.
 */
int
parsec_get_copy_reshape_from_dep(parsec_execution_stream_t *es,
                                 parsec_taskpool_t* tp,
                                 parsec_task_t *task,
                                 uint8_t dep_flow_index,
                                 data_repo_t *reshape_repo,
                                 parsec_key_t reshape_entry_key,
                                 parsec_dep_data_description_t *data,
                                 parsec_data_copy_t**reshape)
{
    (void)dep_flow_index;
    (void)reshape_repo; (void)reshape_entry_key;
    (void)tp;
#if defined(PARSEC_DEBUG) || defined(PARSEC_DEBUG_NOISIER)
    char task_string[MAX_TASK_STRLEN];
    (void)parsec_task_snprintf(task_string, MAX_TASK_STRLEN, task);
#endif

    /* There's always a reshape promise as input, whether from:
     * - Predecessor repo
     * - Current task promises repo
     * We need to get the base reshaped copy or trigger a new nested reshape.
     */

    assert(data->data_future != NULL);

    parsec_reshape_promise_description_t* data_in =
            (parsec_reshape_promise_description_t*)data->data_future->cb_fulfill_data_in;

    if(data_in->remote_recv_guard & PARSEC_AVOID_RESHAPE_AFTER_RECEPTION){
        /* avoid re-reshaping with this data is originated after the reception
         * from a remote.
         */
        *reshape = parsec_future_get_or_trigger(data->data_future, NULL, NULL, es, task);
    }else{
        *reshape = parsec_future_get_or_trigger(data->data_future,
                                parsec_setup_nested_future, data, es, task);
    }
    if(*reshape == NULL){
        return PARSEC_HOOK_RETURN_AGAIN;
    }

    PARSEC_DEBUG_VERBOSE(12, parsec_debug_output,
                         "th%d RESHAPE_PROMISE OBTAINED [%p:%p] for %s fut %p",
                         es->th_id, *reshape, (*reshape)->layout.datatype, task_string, data->data_future);

    PARSEC_DATA_COPY_RETAIN(*reshape);
    PARSEC_OBJ_RELEASE(data->data_future);

    return PARSEC_HOOK_RETURN_RESHAPE_DONE;
}
