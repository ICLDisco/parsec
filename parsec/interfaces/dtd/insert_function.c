/**
 * Copyright (c) 2013-2024 The University of Tennessee and The University
 *                         of Tennessee Research Foundation.  All rights
 *                         reserved.
 * Copyright (c) 2023-2026 NVIDIA Corporation.  All rights reserved.
 */

/* **************************************************************************** */
/**
 * @file insert_function.c
 *
 */

/* Define a group for Doxygen documentation */
/**
 * @defgroup DTD_INTERFACE Dynamic Task Discovery interface for PaRSEC
 * @ingroup parsec_public
 *
 * These functions are available from the PaRSEC library for the
 * scheduling of kernel routines.
 */

/* Define a group for Doxygen documentation */
/**
 * @defgroup DTD_INTERFACE_INTERNAL Dynamic Task Discovery functions for PaRSEC
 * @ingroup parsec_internal
 *
 * These functions are not available from the PaRSEC library for the
 * scheduling of kernel routines.
 */

#include "parsec/parsec_config.h"

#include <limits.h>
#include <stdlib.h>
#include <sys/time.h>

#include "parsec/parsec_internal.h"
#include "parsec/scheduling.h"
#include "parsec/remote_dep.h"
#include "parsec/parsec_comm_engine.h"
#include "parsec/runtime.h"
#include "parsec/mca/device/device.h"

#if defined(PARSEC_HAVE_DEV_CUDA_SUPPORT)
#include "parsec/mca/device/cuda/device_cuda.h"
#endif  /* defined(PARSEC_HAVE_DEV_CUDA_SUPPORT) */

#include "parsec/mca/mca_repository.h"
#include "parsec/constants.h"
#include "parsec/vpmap.h"
#include "parsec/utils/mca_param.h"
#include "parsec/mca/sched/sched.h"
#include "parsec/interfaces/interface.h"
#include "parsec/interfaces/dtd/insert_function.h"
#include "parsec/interfaces/dtd/insert_function_internal.h"
#include "parsec/parsec_binary_profile.h"
#include "parsec/utils/colors.h"
#include "parsec/mca/pins/pins.h"
#include "parsec/utils/debug.h"
#include "parsec/utils/mca_overlay.h"
#include "parsec/data_distribution.h"
#include "parsec/utils/backoff.h"

/* This file defines the real symbol; keep the public convenience macro out. */
#undef parsec_dtd_unpack_args

/* This allows DTD to have a separate stream for debug verbose output */
int parsec_dtd_debug_output;
static int parsec_dtd_debug_verbose = -1;

static int parsec_dtd_profile_verbose = 0;
/* Whether the owner of a tile receives a new version straight into the memory
 * of the matrix (see parsec_dtd_recv_inplace_target) */
static int parsec_dtd_recv_inplace = 1;

/* Taskpools can be created by several threads at once (e.g. from a task) */
static volatile int64_t parsec_dtd_dc_id = 0;
int32_t __parsec_dtd_is_initialized = 0; /**< Indicates init of dtd environment is completed */

int parsec_dtd_window_size             = 8000;   /**< Default window size */
int parsec_dtd_threshold_size          = 4000;   /**< Default threshold size of tasks for master thread to wait on */
static int parsec_dtd_task_hash_table_size = 1<<16; /**< Default task hash table size */
static int parsec_dtd_tile_hash_table_size = 1<<16; /**< Default tile hash table size */
static void dtd_data_collection_init(parsec_data_collection_t *dc, int tile_hash_size);

int parsec_dtd_dump_traversal_info = 60; /**< Level for printing traversal info */
int insert_task_trace_keyin = -1;
int insert_task_trace_keyout = -1;
int hashtable_trace_keyin = -1;
int hashtable_trace_keyout = -1;

extern parsec_sched_module_t *parsec_current_scheduler;

/* Global mempool for all tiles */
parsec_mempool_t *parsec_dtd_tile_mempool = NULL;

static parsec_hook_return_t parsec_dtd_cpu_task_submit(parsec_execution_stream_t *es, parsec_task_t *this_task);

static parsec_data_key_t parsec_dtd_tile_new_dc_data_key(parsec_data_collection_t *d, ...)
{
    va_list ap;
    uint64_t key;
    va_start(ap, d);
    key = va_arg(ap, uint64_t);
    va_end(ap);
    return (parsec_data_key_t)key;
}

static uint32_t parsec_dtd_tile_new_dc_rank_of_key(parsec_data_collection_t *d, parsec_data_key_t key)
{
    parsec_dtd_tile_t *tile;
    tile = parsec_hash_table_find(d->tile_h_table, key);
    if(NULL == tile) {
        assert(0);
        return (uint32_t)-1;
    }
    return tile->rank;
}

static uint32_t parsec_dtd_tile_new_dc_rank_of(parsec_data_collection_t *d, ...)
{
    va_list ap;
    uint64_t key;
    va_start(ap, d);
    key = va_arg(ap, uint64_t);
    va_end(ap);
    return parsec_dtd_tile_new_dc_rank_of_key(d, key);
}

static parsec_data_t* parsec_dtd_tile_new_dc_data_of_key(parsec_data_collection_t *d, parsec_data_key_t key)
{
    parsec_dtd_tile_t *tile;
    tile = parsec_hash_table_find(d->tile_h_table, key);
    if(NULL == tile) {
        assert(0);
        return NULL;
    }
    if(NULL == tile->data_copy) {
        parsec_data_t *data = NULL;
        data = parsec_data_create(&data, d, key, PARSEC_DATA_CREATE_ON_DEMAND, 0, PARSEC_DATA_FLAG_PARSEC_MANAGED);
        if( !parsec_atomic_cas_ptr(&tile->data_copy, NULL, data->device_copies[0] ) ) {
            assert(NULL != tile->data_copy);
            parsec_data_destroy(data);
        }
    }
    return tile->data_copy->original;
}

static parsec_data_t* parsec_dtd_tile_new_dc_data_of(parsec_data_collection_t *d, ...)
{
    va_list ap;
    uint64_t key;
    va_start(ap, d);
    key = va_arg(ap, uint64_t);
    va_end(ap);
    return parsec_dtd_tile_new_dc_data_of_key(d, key);
}

static int32_t  parsec_dtd_tile_new_dc_vpid_of(parsec_data_collection_t *d, ...)
{
    (void)d;
    return 0;
}

static int32_t  parsec_dtd_tile_new_dc_vpid_of_key(parsec_data_collection_t *d, parsec_data_key_t key)
{
    (void)d;
    (void)key;
    return 0;
}

static int parsec_dtd_tile_new_dc_key_to_string(parsec_data_collection_t *d, parsec_data_key_t key, char * buffer,
                                                uint32_t buffer_size)
{
    return snprintf(buffer, buffer_size, "%s(%"PRIu64")", NULL == d->key_dim ? "" : d->key_dim, key);
}
/**
 * All the static functions should be declared before being defined.
 */
static void
parsec_dtd_iterate_successors(parsec_execution_stream_t *es,
                              const parsec_task_t *this_task,
                              uint32_t action_mask,
                              parsec_ontask_function_t *ontask,
                              void *ontask_arg);

static int
parsec_dtd_release_deps(parsec_execution_stream_t *,
                        parsec_task_t *,
                        uint32_t, parsec_remote_deps_t *);


static int
parsec_dtd_release_deps_handing(parsec_execution_stream_t *,
                                parsec_task_t *,
                                uint32_t, parsec_remote_deps_t *,
                                parsec_data_copy_t *);

static parsec_hook_return_t
complete_hook_of_dtd(parsec_execution_stream_t *,
                     parsec_task_t *);

/** What a completed task does for the successors of a flow, done now for one inserted after it. */
#define PARSEC_DTD_ACTIONS_OF_COMPLETED_PARENT  (PARSEC_ACTION_SEND_REMOTE_DEPS      | \
                                                 PARSEC_ACTION_SEND_INIT_REMOTE_DEPS | \
                                                 PARSEC_ACTION_RELEASE_REMOTE_DEPS   | \
                                                 PARSEC_ACTION_COMPLETE_LOCAL_TASK   | \
                                                 PARSEC_ACTION_RELEASE_LOCAL_DEPS)

/**
 * Activate the successors of a completed @p parent on @p flow_mask, handing
 * them @p handed, or the data_out of the parent if NULL.
 */
static void
parsec_dtd_activate_successor_of_completed(parsec_execution_stream_t *es,
                                           parsec_dtd_task_t *parent,
                                           uint32_t flow_mask,
                                           parsec_data_copy_t *handed)
{
    parsec_dtd_release_deps_handing(es, (parsec_task_t *)parent,
                                    flow_mask | PARSEC_DTD_ACTIONS_OF_COMPLETED_PARENT,
                                    NULL, handed);
}

/** Whether a copy holds a value that can be read now: not emptied by its device, not being written into. */
static inline int
parsec_dtd_copy_is_readable(const parsec_data_copy_t *copy)
{
    return (NULL != copy) &&
           (PARSEC_DATA_COHERENCY_INVALID != copy->coherency_state) &&
           (PARSEC_DATA_STATUS_UNDER_TRANSFER != copy->data_transfer_status);
}

/**
 * The copy of @p data that holds its latest version, with a reference taken
 * for the caller, or NULL if none can be read: the highest readable version,
 * on the lowest device (the host, if it holds it). See
 * parsec_dtd_tile_retain_latest_copy() for what the reference protects.
 */
static parsec_data_copy_t *
parsec_dtd_data_retain_latest_copy(parsec_data_t *data)
{
    parsec_data_copy_t *latest = NULL;

    parsec_atomic_lock(&data->lock);
    for( uint32_t device = 0; device < parsec_nb_devices; device++ ) {
        parsec_data_copy_t *copy = data->device_copies[device];
        if( !parsec_dtd_copy_is_readable(copy) ) continue;
        if( (NULL == latest) || (copy->version > latest->version) ) {
            latest = copy;
        }
    }
    if( NULL != latest ) {
        parsec_dtd_retain_data_copy(latest);
    }
    parsec_atomic_unlock(&data->lock);
    return latest;
}

/**
 * The copy that holds the latest version of the data of @p tile, with a
 * reference taken for the caller.
 *
 * A successor inserted after its parent completed cannot be handed what the
 * parent left behind (a device may have taken it back): the value is read from
 * the data. Which copy does not matter here, only that it is the latest: the
 * highest readable version, on the lowest device (the host, if it holds it).
 * __parsec_execute() hands the task a closer copy once it has a device.
 *
 * Nobody else writes the data meanwhile: two tasks changing the same data
 * concurrently are illegal, and the parent is the last writer.
 *
 * The reference protects the copy from the eviction in
 * parsec_device_data_reserve_space(), which checks it under the lock of the
 * data held here. Other detach sites need no check: no writer runs while the
 * successor counts as a reader of the tile. The memory is not kept: a
 * placeholder is refilled by its consumers, or replaced by the host mirror.
 *
 * The parent may not have worked on the data of the tile at all: a task whose
 * input was received from another rank works in place on the copy the engine
 * created for it, or on a device copy of it, which belongs to no data of the
 * tile. That copy holds the latest version, and what the data of the tile holds
 * is older. The parent still holds the copy it was handed (@p parent_in), so it
 * is the data of that copy that is read: the data of the tile in the usual case,
 * the data the engine received into otherwise. A rank that does not own the tile
 * has no data_copy on it (parsec_dtd_tile_of leaves it NULL), so the handed copy
 * is the only way to name the data there.
 *
 * @return the copy, to be given back with parsec_dtd_release_data_copy(); NULL
 *         if there is none to read, and the callers fall back on the parent's
 *         data_out, which nobody has kept.
 */
static parsec_data_copy_t *
parsec_dtd_tile_retain_latest_copy(parsec_dtd_tile_t *tile, const parsec_data_copy_t *parent_in)
{
    parsec_data_t *data = NULL;
    parsec_data_copy_t *latest;

    /* The output of the parent is not looked at: a device copy it wrote is not held, and may have
     * been emptied, or be the memory of another data by now. The copy it was handed is, and tells
     * which data the latest version is the one of. Consult it before giving up on a tile with no
     * data_copy, which is every tile on a rank other than its owner. */
    if( (NULL != parent_in) && (NULL != parent_in->original) ) {
        data = parent_in->original;
    } else if( (NULL != tile) && (NULL != tile->data_copy) ) {
        data = tile->data_copy->original;
    }
    if( NULL == data ) return NULL;

    latest = parsec_dtd_data_retain_latest_copy(data);
    if( NULL == latest ) {
        /* Not expected: the callers fall back on a copy that may be gone. */
        static volatile int32_t reported = 0;
        if( parsec_atomic_cas_int32(&reported, 0, 1) ) {
            parsec_warning("DTD: no readable copy for data %p of tile %p, a late successor "
                           "falls back on the output of the task it follows\n",
                           (void*)data, (void*)tile);
        }
    }
    return latest;
}

static parsec_key_fn_t DTD_key_fns = {
        .key_equal = parsec_hash_table_generic_64bits_key_equal,
        .key_print = parsec_hash_table_generic_64bits_key_print,
        .key_hash  = parsec_hash_table_generic_64bits_key_hash
};

void
parsec_dtd_insert_task_class(parsec_dtd_taskpool_t *tp,
                             parsec_dtd_task_class_t *value);

static void
parsec_dtd_insert_task_class_nolock(parsec_dtd_taskpool_t *tp,
                                    parsec_dtd_task_class_t *tc);

#if defined(DISTRIBUTED)
/**
 * The activation of a successor on another rank that has to wait for the value
 * to be written back to the host.
 *
 * A producer plans the pushout of its output from the successors it knows. A
 * successor inserted after the producer completed was not part of that plan: if
 * the value lives on an accelerator whose memory the communication engine is
 * not handed, and the host copy is older, there is nothing to send until the
 * owner of the copy has written it back. The thread that inserts, which may as
 * well be the one that talks to the network, has no business waiting for that.
 * The activation becomes a task of its own: it asks for the write-back and
 * leaves the scheduler, and the manager of the device brings it back once the
 * host has the value.
 */
typedef struct {
    parsec_task_t       super;
    parsec_dtd_task_t  *parent;           /* the completed producer; held until the activation is done */
    parsec_data_copy_t *copy;             /* what the reader is handed, until activated; NULL: the producer's output */
    parsec_dtd_task_t  *reader;           /* the successor that will read it, on another rank */
    int                 parent_flow_index;
    int                 reader_flow_index;
    uint32_t            action_mask;
    parsec_data_copy_t *host_copy;        /* read by the activation, set by the manager when it wakes us */
    volatile int32_t    arrivals;         /* the task that asked, and the manager that answered: the second one goes on */
} parsec_dtd_deferred_activation_t;

static void
parsec_dtd_deferred_activate(parsec_execution_stream_t *es, parsec_dtd_deferred_activation_t *deferred)
{
    parsec_dtd_activate_successor_of_completed(es, deferred->parent, deferred->action_mask, deferred->copy);
    parsec_dtd_release_local_task(deferred->parent);
    if( NULL != deferred->copy ) {
        parsec_dtd_release_data_copy(deferred->copy);
        deferred->copy = NULL;
    }
    /* The message took its own reader on whatever it reads */
    parsec_device_data_copy_unpin_reader(deferred->host_copy);
    deferred->host_copy = NULL;
}

/* The host has the value (or will never have it). Runs on the manager of the device. */
static void
parsec_dtd_deferred_activation_woken(void *cookie, parsec_data_copy_t *host_copy)
{
    parsec_dtd_deferred_activation_t *deferred = (parsec_dtd_deferred_activation_t *)cookie;

    deferred->host_copy = host_copy;
    /* The task that asked may not have left yet: it goes on by itself then */
    if( 1 == parsec_atomic_fetch_inc_int32(&deferred->arrivals) ) {
        parsec_execution_stream_t *es = parsec_my_execution_stream();
        deferred->super.status = PARSEC_TASK_STATUS_HOOK;  /* nothing to prepare again */
        PARSEC_LIST_ITEM_SINGLETON(&deferred->super);
        __parsec_schedule(es, &deferred->super, 0);
    }
}

static int
parsec_dtd_deferred_activation_hook(parsec_execution_stream_t *es, parsec_task_t *task)
{
    parsec_dtd_deferred_activation_t *deferred = (parsec_dtd_deferred_activation_t *)task;

    if( 0 == deferred->arrivals ) {
        parsec_data_copy_t *copy = (NULL != deferred->copy) ? deferred->copy
                                 : deferred->parent->super.data[deferred->parent_flow_index].data_out;
        int rc = parsec_device_request_writeback_notify(es, copy, &deferred->reader->super,
                                                        deferred->reader_flow_index,
                                                        parsec_dtd_deferred_activation_woken, deferred);
        if( 0 == rc ) {
            /* Gone from the active tasks until the host has the value. The answer
             * may have come while we were asking: then it did not wake us, and
             * there is nothing to wait for. */
            if( 0 == parsec_atomic_fetch_inc_int32(&deferred->arrivals) )
                return PARSEC_HOOK_RETURN_ASYNC;
        }
        /* The value can be read already, or cannot be brought back, which the
         * activation reports where it finds nothing to send. */
    }
    parsec_dtd_deferred_activate(es, deferred);
    return PARSEC_HOOK_RETURN_DONE;
}

static int
parsec_dtd_deferred_activation_prepare(parsec_execution_stream_t *es, parsec_task_t *task)
{
    (void)es; (void)task;
    return PARSEC_HOOK_RETURN_DONE;
}

static parsec_hook_return_t
parsec_dtd_deferred_activation_release(parsec_execution_stream_t *es, parsec_task_t *task)
{
    parsec_taskpool_t *tp = task->taskpool;
    (void)es;
    free(task);
    parsec_taskpool_update_runtime_nbtask(tp, -1);
    return PARSEC_HOOK_RETURN_DONE;
}

static char *
parsec_dtd_deferred_activation_snprintf(char *buffer, size_t size, const parsec_task_t *task)
{
    snprintf(buffer, size, "DTD deferred activation %p", (const void *)task);
    return buffer;
}

static const __parsec_chore_t parsec_dtd_deferred_activation_chores[] = {
    { .type = PARSEC_DEV_CPU, .flags = PARSEC_CHORE_FLAG_NONE, .evaluate = NULL, .hook = parsec_dtd_deferred_activation_hook },
    { .type = PARSEC_DEV_NONE, .flags = PARSEC_CHORE_FLAG_NONE, .evaluate = NULL, .hook = NULL },
};

static const parsec_task_class_t parsec_dtd_deferred_activation_tc = {
    .name = "DTD deferred activation",
    .flags = 0,
    .task_class_id = 0,
    .nb_flows = 0,
    .in = { NULL, },
    .out = { NULL, },
    .task_snprintf = parsec_dtd_deferred_activation_snprintf,
    .prepare_input = parsec_dtd_deferred_activation_prepare,
    .incarnations = parsec_dtd_deferred_activation_chores,
    .release_task = parsec_dtd_deferred_activation_release,
};

/**
 * Activate the successor @p reader, on another rank, from @p parent, which has
 * completed: now if the communication engine can read the value, and from a
 * task of its own once the value has been written back to the host if not.
 */
static void
parsec_dtd_activate_remote_successor(parsec_execution_stream_t *es,
                                     parsec_dtd_task_t *parent_task, int parent_flow_index,
                                     parsec_dtd_task_t *reader, int reader_flow_index,
                                     uint32_t action_mask)
{
    parsec_dtd_deferred_activation_t *deferred;
    /* The producer completed: read the value from the data. The host copy goes
     * first, as the communication engine reads it without a write-back. */
    parsec_data_copy_t *latest = parsec_dtd_tile_retain_latest_copy(FLOW_OF(parent_task, parent_flow_index)->tile,
                                                                    parent_task->super.data[parent_flow_index].data_in);
    parsec_data_copy_t *copy = (NULL != latest) ? latest : parent_task->super.data[parent_flow_index].data_out;

    /* To make sure we do not release any remote data held by this task */
    parsec_dtd_remote_task_retain(parent_task);

    if( (NULL != es) && (NULL != copy) &&
        parsec_device_copy_out_of_reach_of_comm(copy) ) {
        deferred = (parsec_dtd_deferred_activation_t *)calloc(1, sizeof(*deferred));
        PARSEC_OBJ_CONSTRUCT(&deferred->super, parsec_task_t);
        deferred->super.task_class = &parsec_dtd_deferred_activation_tc;
        deferred->super.taskpool   = parent_task->super.taskpool;
        deferred->super.chore_mask = 1;
        deferred->super.status     = PARSEC_TASK_STATUS_NONE;
        deferred->super.priority   = INT32_MAX;
        deferred->parent            = parent_task;
        deferred->copy              = latest;  /* given back by the activation */
        deferred->reader            = reader;
        deferred->parent_flow_index = parent_flow_index;
        deferred->reader_flow_index = reader_flow_index;
        deferred->action_mask       = action_mask;
        /* The taskpool is not done while the activation is */
        parsec_taskpool_update_runtime_nbtask(deferred->super.taskpool, 1);
        __parsec_schedule(es, &deferred->super, 0);
        return;
    }

    parsec_dtd_activate_successor_of_completed(es, parent_task, action_mask, latest);
    parsec_dtd_release_local_task(parent_task);
    if( NULL != latest ) {
        parsec_dtd_release_data_copy(latest);
    }
}
#endif  /* defined(DISTRIBUTED) */

/**
 * Activate @p successor, inserted after its parent @p parent_task completed, on
 * flow @p successor_flow_index, from the flow @p parent_flow_index of the parent.
 *
 * What the parent left in its data_out is not safe to hand over: a device may
 * have taken it back since the parent completed. The value is read from the data
 * the parent was handed, which is the data of @p tile when the parent worked on
 * it. A parent on another rank is the exception: its data is what the
 * communication engine received. At least one of the parent and the successor
 * has to be local.
 */
void
parsec_dtd_activate_successor_of_completed_writer(parsec_execution_stream_t *es,
                                                  parsec_dtd_tile_t *tile,
                                                  parsec_dtd_task_t *parent_task, int parent_flow_index,
                                                  parsec_dtd_task_t *successor, int successor_flow_index)
{
    uint32_t action_mask = 1U << parent_flow_index;

#if defined(DISTRIBUTED)
    if( parsec_dtd_task_is_local(parent_task) && parsec_dtd_task_is_remote(successor) ) {
        parsec_dtd_activate_remote_successor(es, parent_task, parent_flow_index,
                                             successor, successor_flow_index, action_mask);
        return;
    }
#endif  /* defined(DISTRIBUTED) */
    (void)successor_flow_index;
    {
        parsec_data_copy_t *latest = NULL;
        if( parsec_dtd_task_is_local(parent_task) ) {
            latest = parsec_dtd_tile_retain_latest_copy(tile, parent_task->super.data[parent_flow_index].data_in);
        }
        parsec_dtd_activate_successor_of_completed(es, parent_task, action_mask, latest);
        if( NULL != latest ) {
            parsec_dtd_release_data_copy(latest);
        }
    }
}

static void
parsec_dtd_set_flow_in_task_class(parsec_task_class_t *tc,
                                  int tile_op_type,
                                  int flow_index);

inline int parsec_dtd_task_is_local(parsec_dtd_task_t *task)
{
    return task->rank == task->super.taskpool->context->my_rank;
}

inline int parsec_dtd_task_is_remote(parsec_dtd_task_t *task)
{ return !parsec_dtd_task_is_local(task); }

static inline int
parsec_dtd_rank_info_words(int nb_nodes)
{
    assert(nb_nodes > 0);
    return (nb_nodes + PARSEC_DTD_RANK_INFO_BITS - 1) / PARSEC_DTD_RANK_INFO_BITS;
}

static inline size_t
parsec_dtd_align_up_size(size_t size, size_t alignment)
{
    assert(0 == (alignment & (alignment - 1)));
    return (size + alignment - 1) & ~(alignment - 1);
}

/* Each by-value parameter (VALUE, REF, SCRATCH) starts on a sizeof(void *)
 * boundary of the value block, whatever the size of the one before it. The size
 * a parameter declares is therefore its true size, and the padding is a
 * property of the layout rather than of the declaration. */
static inline size_t
parsec_dtd_value_slot_start(size_t offset)
{
    return parsec_dtd_align_up_size(offset, sizeof(void *));
}

/* The same rule applied to the cursor that walks the value block of a task. The
 * block itself starts sizeof(void *)-aligned, so aligning the offset and
 * aligning the address come to the same thing. */
static inline void *
parsec_dtd_value_slot_cursor(void *cursor)
{
    return (void *)(uintptr_t)parsec_dtd_align_up_size((uintptr_t)cursor, sizeof(void *));
}

static inline int
parsec_dtd_task_class_has_mempools(const parsec_dtd_task_class_t *dtd_tc)
{
    /*
     * The local task mempool is constructed last, after the remote mempool, so
     * its thread_mempools pointer is the task-class layout-ready sentinel.
     */
    return NULL != dtd_tc->local_task_mempool.thread_mempools;
}

static void
parsec_dtd_task_class_construct_mempools(parsec_dtd_taskpool_t *dtd_tp,
                                         parsec_dtd_task_class_t *dtd_tc)
{
    parsec_execution_stream_t *es = parsec_my_execution_stream();
    size_t nb_flows, flow_storage_size, rank_sent_to_storage_size;
    size_t local_task_size, remote_task_size;

    assert(NULL != dtd_tp);
    assert(NULL != dtd_tp->super.context);
    assert(NULL != dtd_tc);
    assert(NULL != es);

    nb_flows = (size_t)dtd_tc->super.nb_flows;
    flow_storage_size = nb_flows * sizeof(parsec_dtd_task_flow_t);

    dtd_tc->rank_info_words = parsec_dtd_rank_info_words(dtd_tp->super.context->nb_nodes);
    dtd_tc->rank_sent_to_storage_offset = sizeof(parsec_dtd_task_t) + flow_storage_size;
    rank_sent_to_storage_size = nb_flows * (size_t)dtd_tc->rank_info_words * sizeof(uint32_t);
    dtd_tc->params_offset = parsec_dtd_align_up_size(dtd_tc->rank_sent_to_storage_offset +
                                                     rank_sent_to_storage_size,
                                                     sizeof(void *));
    local_task_size = dtd_tc->params_offset +
            ((size_t)dtd_tc->count_of_params * sizeof(parsec_dtd_task_param_t)) +
            dtd_tc->value_block_size;
    remote_task_size = sizeof(parsec_dtd_task_t) + flow_storage_size;

    parsec_mempool_construct(&dtd_tc->remote_task_mempool,
                             PARSEC_OBJ_CLASS(parsec_dtd_task_t), remote_task_size,
                             offsetof(parsec_dtd_task_t, mempool_owner),
                             es->virtual_process->nb_cores);

    parsec_mempool_construct(&dtd_tc->local_task_mempool,
                             PARSEC_OBJ_CLASS(parsec_dtd_task_t), local_task_size,
                             offsetof(parsec_dtd_task_t, mempool_owner),
                             es->virtual_process->nb_cores);
}

static void
parsec_dtd_task_class_ensure_layout(parsec_dtd_taskpool_t *dtd_tp,
                                    parsec_dtd_task_class_t *dtd_tc)
{
    assert(NULL != dtd_tp);
    assert(NULL != dtd_tp->super.context);
    assert(NULL != dtd_tc);

    if( parsec_dtd_task_class_has_mempools(dtd_tc) ) {
        return;
    }

    /*
     * The per-flow remote-send bitmap is sized from the communicator, while a
     * task class can be described before the taskpool has a context. Construct
     * the mempools exactly once, at the first point where the taskpool context
     * is known, so each local task carries only the rank words it really needs.
     */
    parsec_atomic_lock(&dtd_tp->task_class_lock);
    if( !parsec_dtd_task_class_has_mempools(dtd_tc) ) {
        parsec_dtd_task_class_construct_mempools(dtd_tp, dtd_tc);
    }
    parsec_atomic_unlock(&dtd_tp->task_class_lock);
}



static int parsec_dtd_taskpool_enter_wait(parsec_taskpool_t* tp, void*_)
{
    assert(tp != NULL);
    assert(NULL != tp->tdm.module);
    (void)_;
    tp->tdm.module->taskpool_ready(tp);
    return PARSEC_SUCCESS;
}

static int parsec_dtd_taskpool_leave_wait(parsec_taskpool_t* tp, void*_)
{
    assert(tp != NULL);
    assert(NULL != tp->tdm.module);
    (void)_;

    assert(tp->taskpool_type == PARSEC_TASKPOOL_TYPE_DTD);

    /* Reset termination detector, so we can start adding tasks again */
    tp->tdm.module->unmonitor_taskpool(tp);
    parsec_termdet_open_module(tp, "local");
    tp->tdm.module->monitor_taskpool(tp, parsec_taskpool_termination_detected);
    tp->tdm.module->taskpool_set_nb_tasks(tp, 0);
    tp->tdm.module->taskpool_set_runtime_actions(tp, 0);

    /* We are re-attached to the context */
    parsec_atomic_fetch_inc_int32(&tp->context->active_taskpools);
    return PARSEC_SUCCESS;
}

int parsec_dtd_dequeue_taskpool(parsec_taskpool_t *tp)
{
    return parsec_dtd_taskpool_enter_wait(tp, NULL);
}

/*
 * Give every execution stream of the taskpool's context its own insertion
 * count for the window of this taskpool (parsec_dtd_record_local_task_inserted()).
 * The taskpool is enqueued before any task can be inserted into it.
 */
static void
parsec_dtd_taskpool_alloc_stream_windows(parsec_dtd_taskpool_t *dtd_tp)
{
    parsec_context_t *context = dtd_tp->super.context;
    int32_t stride = 0;
    void *mem;

    if( NULL != dtd_tp->stream_windows ) return;
    for( int vp = 0; vp < context->nb_vp; vp++ ) {
        if( context->virtual_processes[vp]->nb_cores > stride )
            stride = context->virtual_processes[vp]->nb_cores;
    }
    /* + 1: room to align the array on a cache line */
    mem = calloc((size_t)context->nb_vp * (size_t)stride + 1, PARSEC_CACHE_LINE_SIZE);
    if( NULL == mem ) return;  /* every stream then counts in local_task_inserted */
    dtd_tp->stream_windows_alloc = mem;
    dtd_tp->stream_windows_stride = stride;
    dtd_tp->stream_windows_nb_vp = context->nb_vp;
    parsec_atomic_wmb();
    dtd_tp->stream_windows = (parsec_dtd_stream_window_t *)
        (((uintptr_t)mem + PARSEC_CACHE_LINE_SIZE - 1) & ~(uintptr_t)(PARSEC_CACHE_LINE_SIZE - 1));
}

/* enqueue wrapper for dtd */
int
parsec_dtd_enqueue_taskpool(parsec_taskpool_t *tp, void *data)
{
    (void)data;

    parsec_dtd_taskpool_t *dtd_tp = (parsec_dtd_taskpool_t *)tp;
    parsec_dtd_param_t flush_param;

    /* The sizes the keys of the configuration give, before they are used */
    parsec_dtd_taskpool_resolve_config(tp);

    parsec_taskpool_enable(tp, NULL, NULL, NULL,
                           !!(tp->context->nb_nodes > 1));

    parsec_dtd_taskpool_alloc_stream_windows(dtd_tp);

    /* The first taskclass of every taskpool is the flush taskclass */
    parsec_dtd_task_class_t *data_flush_tc;
    flush_param.op = PARSEC_AFFINITY | PARSEC_INOUT;
    flush_param.size = PASSED_BY_REF;
    data_flush_tc = parsec_dtd_create_task_classv("parsec_dtd_data_flush", 1, &flush_param);
    parsec_dtd_task_class_ensure_layout(dtd_tp, data_flush_tc);
    __parsec_chore_t **incarnations = (__parsec_chore_t**)&data_flush_tc->super.incarnations;
    (*incarnations)[0].type = PARSEC_DEV_CPU;
    (*incarnations)[0].flags = PARSEC_CHORE_FLAG_NONE;
    (*incarnations)[0].hook = parsec_dtd_data_flush_sndrcv;
    data_flush_tc->cpu_func_ptr = parsec_dtd_data_flush_sndrcv;
    data_flush_tc->ordering_only = 1;
    (*incarnations)[1].type = PARSEC_DEV_NONE;
    (*incarnations)[1].flags = PARSEC_CHORE_FLAG_NONE;

    parsec_data_collection_init(&dtd_tp->new_tile_dc, dtd_tp->super.context->nb_nodes, dtd_tp->super.context->my_rank);
    dtd_tp->new_tile_dc.data_key = parsec_dtd_tile_new_dc_data_key;
    dtd_tp->new_tile_dc.data_of = parsec_dtd_tile_new_dc_data_of;
    dtd_tp->new_tile_dc.data_of_key = parsec_dtd_tile_new_dc_data_of_key;
    dtd_tp->new_tile_dc.key_to_string = parsec_dtd_tile_new_dc_key_to_string;
    dtd_tp->new_tile_dc.rank_of = parsec_dtd_tile_new_dc_rank_of;
    dtd_tp->new_tile_dc.rank_of_key = parsec_dtd_tile_new_dc_rank_of_key;
    dtd_tp->new_tile_dc.vpid_of = parsec_dtd_tile_new_dc_vpid_of;
    dtd_tp->new_tile_dc.vpid_of_key = parsec_dtd_tile_new_dc_vpid_of_key;
    dtd_data_collection_init(&dtd_tp->new_tile_dc, (0 < dtd_tp->tile_hash_size) ? dtd_tp->tile_hash_size : parsec_dtd_tile_hash_table_size);

    /* Bookkeeping of the task class */
    uint64_t fkey = parsec_dtd_task_class_cache_key((uintptr_t)parsec_dtd_data_flush_sndrcv, 1);
    parsec_dtd_register_task_class(&dtd_tp->super, fkey, (parsec_task_class_t*)data_flush_tc);
    parsec_dtd_insert_task_class(dtd_tp, (parsec_dtd_task_class_t*)data_flush_tc);
    set_deps_for_flush_task(&data_flush_tc->super);
    return PARSEC_SUCCESS;
}

/* To create object of class parsec_dtd_task_t that inherits parsec_task_t
 * class
 */
PARSEC_OBJ_CLASS_INSTANCE(parsec_dtd_task_t, parsec_task_t,
                          NULL, NULL);

/* To create object of class dtd_tile_t that inherits parsec_list_item_t
 * class
 */
PARSEC_OBJ_CLASS_INSTANCE(parsec_dtd_tile_t, parsec_list_item_t,
                          NULL, NULL);

/***************************************************************************//**
 *
 * Constructor of PaRSEC's DTD taskpool.
 *
 * @param[in,out]   tp
 *                      Pointer to taskpool which will be constructed
 *
 * @ingroup         DTD_INTERFACE_INTERNAL
 *
 ******************************************************************************/
/* log2 of the number of buckets of a hash table that should have size entries */
static int dtd_hash_table_bits(int size)
{
    int nb;
    for( nb = 1; nb < 16 && (1 << nb) < size; nb++ ) /* nothing */;
    return nb;
}

static void dtd_task_hash_table_create(parsec_dtd_taskpool_t *tp, int size)
{
    tp->task_hash_size = size;
    tp->task_hash_table = PARSEC_OBJ_NEW(parsec_hash_table_t);
    parsec_hash_table_init(tp->task_hash_table,
                           offsetof(dtd_hash_table_pointer_item_t, ht_item),
                           dtd_hash_table_bits(size),
                           DTD_key_fns,
                           tp->task_hash_table);
}

void parsec_dtd_taskpool_constructor(parsec_dtd_taskpool_t *tp)
{
    int nb;

    parsec_atomic_lock_init(&tp->task_class_lock);

    tp->graph_capture = NULL;
    tp->graphs = NULL;

    dtd_task_hash_table_create(tp, parsec_dtd_task_hash_table_size);

    tp->function_h_table = PARSEC_OBJ_NEW(parsec_hash_table_t);
    for( nb = 1; nb < 16 && (1 << nb) < PARSEC_DTD_NB_TASK_CLASSES; nb++ ) /* nothing */;
    parsec_hash_table_init(tp->function_h_table,
                           offsetof(dtd_hash_table_pointer_item_t, ht_item),
                           nb,
                           DTD_key_fns,
                           tp->function_h_table);

    tp->super.startup_hook = parsec_dtd_startup;
    tp->super.task_classes_array = (const parsec_task_class_t **)malloc(
            PARSEC_DTD_NB_TASK_CLASSES * sizeof(parsec_task_class_t *));

    for( int i = 0; i < PARSEC_DTD_NB_TASK_CLASSES; i++ ) {
        tp->super.task_classes_array[i] = NULL;
    }

    tp->super.dependencies_array = calloc(PARSEC_DTD_NB_TASK_CLASSES, sizeof(parsec_dependencies_t *));

#if defined(PARSEC_PROF_TRACE)
    tp->super.profiling_array = calloc(2 * PARSEC_DTD_NB_TASK_CLASSES, sizeof(int));
#endif /* defined(PARSEC_PROF_TRACE) */

    /* Initializing hash_table_bucket mempool */
    tp->hash_table_bucket_mempool = (parsec_mempool_t *)malloc(sizeof(parsec_mempool_t));
    parsec_mempool_construct(tp->hash_table_bucket_mempool,
                             NULL, sizeof(dtd_hash_table_pointer_item_t),
                             offsetof(dtd_hash_table_pointer_item_t, mempool_owner),
                             1/* no. of threads*/ );
}

/***************************************************************************//**
 *
 * Destructor of PaRSEC's DTD taskpool.
 *
 * @param[in,out]   tp
 *                      Pointer to taskpool which will be destroyed
 *
 * @ingroup         DTD_INTERFACE_INTERNAL
 *
 ******************************************************************************/
void
parsec_dtd_taskpool_destructor(parsec_dtd_taskpool_t *tp)
{
    uint32_t i;

    /* Recorded tasks live in the task-class mempools destroyed below. */
    parsec_dtd_graph_taskpool_fini(tp);

    if(NULL != tp->super.context) { /* Initialized only if taskpool startup hook ran */
        /* The taskpool is just out of a wait and is ready to receive new tasks at this time, so it has a termination detector */
        assert(NULL != tp->super.tdm.module);
        /* The taskpool is NOT READY, because every time we leave wait(), we reinitialize the termination detector.
         * The exception is a taskpool added to a context that was already waiting, and freed before that wait
         * ended: on_enter_wait() made it ready, it terminated at once (it had nothing to do), and nobody
         * re-armed its termination detector yet. The termination callback already accounted for it. */
        parsec_termdet_taskpool_state_t state = tp->super.tdm.module->taskpool_state(&tp->super);
        assert( PARSEC_TERM_TP_NOT_READY == state || PARSEC_TERM_TP_TERMINATED == state );
        /* But there should be 0 event on this taskpool at this time */
        assert( tp->super.nb_pending_actions == 0 && tp->super.nb_tasks == 0);
        /* So, we can safely stop monitoring this taskpool, and trigger taskpool termination detection,
         * unless the termination detector already did it. */
        tp->super.tdm.module->unmonitor_taskpool(&tp->super);
        if( PARSEC_TERM_TP_NOT_READY == state )
            parsec_taskpool_termination_detected(&tp->super);

        parsec_dtd_data_collection_fini(&tp->new_tile_dc);
        parsec_data_collection_destroy(&tp->new_tile_dc);

        parsec_context_remove_taskpool(&tp->super);

        /* Unregister the taskpool from the devices */
        for( i = 0; i < parsec_nb_devices; i++ ) {
            parsec_device_module_t *device = parsec_mca_device_get(i);
            if( !(tp->super.devices_index_mask & (1 << device->device_index)))
                continue;
            tp->super.devices_index_mask &= ~(1 << device->device_index);
            if((NULL == device) || (NULL == device->taskpool_unregister))
                continue;
            (void)device->taskpool_unregister(device, &tp->super);
        }
        assert(0 == tp->super.devices_index_mask);

       /* taskpool_unregister will unmonitor this taskpool */
        parsec_taskpool_unregister( (parsec_taskpool_t*)tp );
    } else {
        /* Never added to a context, but parsec_dtd_taskpool_new() already registered
         * the taskpool and armed its termination detector. No task could be inserted
         * without a context, so the detector is still in its initial state and both
         * can be undone; otherwise the registry keeps pointing at freed memory. */
        assert( NULL != tp->super.tdm.module );
        assert( tp->super.tdm.module->taskpool_state(&tp->super) == PARSEC_TERM_TP_NOT_READY );
        assert( tp->super.nb_pending_actions == 0 && tp->super.nb_tasks == 0 );
        tp->super.tdm.module->unmonitor_taskpool(&tp->super);
        parsec_taskpool_unregister( (parsec_taskpool_t*)tp );
    }

    /* Destroy the data repositories for this object */
    for (i = 0; i < PARSEC_DTD_NB_TASK_CLASSES; i++) {
        parsec_task_class_t *tc = (parsec_task_class_t *) tp->super.task_classes_array[i];
        /* Have we reached the end of known functions for this taskpool? */
        if( NULL == tc ) {
            continue;
        }

        parsec_dtd_task_class_release( (parsec_taskpool_t*)tp, tc );

        parsec_destruct_dependencies(tp->super.dependencies_array[i]);
        tp->super.dependencies_array[i] = NULL;
    }

    /* dtd_taskpool specific */
    parsec_mempool_destruct(tp->hash_table_bucket_mempool);
    free(tp->hash_table_bucket_mempool);
    free(tp->stream_windows_alloc);
    tp->stream_windows_alloc = NULL;
    tp->stream_windows = NULL;

#if defined(PARSEC_PROF_TRACE)
        free((void *)tp->super.profiling_array);
#endif /* defined(PARSEC_PROF_TRACE) */
 
    if( NULL != tp->super.taskpool_name) {
        free(tp->super.taskpool_name);
        tp->super.taskpool_name = NULL;
    }
    free(tp->super.dependencies_array);
    tp->super.dependencies_array = NULL;
    free(tp->super.task_classes_array);

    parsec_hash_table_fini(tp->task_hash_table);
    PARSEC_OBJ_RELEASE(tp->task_hash_table);

    parsec_hash_table_fini(tp->function_h_table);
    PARSEC_OBJ_RELEASE(tp->function_h_table);
}

/* To create object of class parsec_dtd_taskpool_t that inherits parsec_taskpool_t
 * class
 */
PARSEC_OBJ_CLASS_INSTANCE(parsec_dtd_taskpool_t, parsec_taskpool_t,
                          parsec_dtd_taskpool_constructor, parsec_dtd_taskpool_destructor);


/* **************************************************************************** */
/**
 * Init function of Dynamic Task Discovery Interface. This function should never
 * be called directly, it will be automatically called upon creation of the
 * first taskpool. The corresponding finalization function (parsec_dtd_fini)
 * will then be called once all references to the DTD will disappear.
 *
 * Here a global(per node/process) taskpool mempool for PaRSEC's DTD taskpool
 * is constructed. The mca_params passed to the runtime are also scanned
 * and set here.
 * List of mca options available for DTD interface are:
 *  - dtd_traversal_info (default=0 off):   This prints the DAG traversal
 *                                          info for each node in the DAG.
 *  - dtd_function_info (default=0 off):    This prints the DOT compliant
 *                                          output to check the relationship
 *                                          between the master structure,
 *                                          which represent each task class.
 *  - dtd_tile_hash_size (default=104729):  This sets the tile hash table
 *                                          size.
 *  - dtd_task_hash_size (default=11):      This sets the size of task hash
 *                                          table.
 *  - parsec_dtd_window_size (default:2048):       To set the window size for the
 *                                          execution.
 *  - parsec_dtd_threshold_size (default:2048):    This sets the threshold task
 *                                          size up to which the master
 *                                          thread will wait before going
 *                                          back and inserting task into the
 *                                          engine. The count includes the
 *                                          task-count decrements that the
 *                                          other execution streams hold
 *                                          (runtime_nb_tasks_defer_max, up
 *                                          to that value minus one per
 *                                          stream): the master thread may
 *                                          go back to inserting a little
 *                                          later than this size says, never
 *                                          sooner.
 * @ingroup DTD_INTERFACE
 */
void
parsec_dtd_register_mca_params(void)
{
    (void)parsec_mca_param_reg_int_name("dtd", "debug_verbose",
                                        "This param indicates the verbosity level of separate dtd output stream and "
                                        "also determines if we will be using a separate output stream for DTD or not\n"
                                        "Level 50 will print relationship between task class\n"
                                        "Level 60 will print level 50 + traversal of the DAG",
                                        false, false, parsec_dtd_debug_verbose,
                                        &parsec_dtd_debug_verbose);

    /* Registering mca param for tile hash table size */
    (void)parsec_mca_param_reg_int_name("dtd", "tile_hash_size",
                                        "Registers the supplied size overriding the default size of tile hash table",
                                        false, false, parsec_dtd_tile_hash_table_size,
                                        &parsec_dtd_tile_hash_table_size);

    /* Registering mca param for task hash table size */
    (void)parsec_mca_param_reg_int_name("dtd", "task_hash_size",
                                        "Registers the supplied size overriding the default size of task hash table",
                                        false, false, parsec_dtd_task_hash_table_size,
                                        &parsec_dtd_task_hash_table_size);

    /* Registering mca param for window size */
    (void)parsec_mca_param_reg_int_name("dtd", "window_size",
                                        "Registers the supplied size overriding the default size of window size",
                                        false, false, parsec_dtd_window_size, &parsec_dtd_window_size);

    /* Registering mca param for threshold size */
    (void)parsec_mca_param_reg_int_name("dtd", "threshold_size",
                                        "Registers the supplied size overriding the default size of threshold size. "
                                        "The count the inserting thread waits on includes the task-count decrements the "
                                        "other execution streams hold (up to runtime_nb_tasks_defer_max - 1 each): it may "
                                        "resume inserting later than this size says, never sooner. "
                                        "Lower runtime_nb_tasks_defer_max (0 disables) with a small threshold and many workers.",
                                        false, false, parsec_dtd_threshold_size, &parsec_dtd_threshold_size);

    /* Registering mca param for threshold size */
    (void)parsec_mca_param_reg_int_name("dtd", "profile_verbose",
                                        "This param turns events that profiles task insertion and other dtd overheads",
                                        false, false, parsec_dtd_profile_verbose, &parsec_dtd_profile_verbose);

    (void)parsec_mca_param_reg_int_name("dtd", "recv_inplace",
                                        "The owner of a tile receives a new version of it straight into the memory of "
                                        "the data collection when nothing reads that memory, instead of into a new "
                                        "copy (0 disables)",
                                        false, false, parsec_dtd_recv_inplace, &parsec_dtd_recv_inplace);
}

static void
parsec_dtd_lazy_init(void)
{
    /* Already done by parsec_init(); registering again only reads the parameters once more */
    parsec_dtd_register_mca_params();

    /* Register separate dtd_debug_output_stream */
    if( -1 != parsec_dtd_debug_verbose ) {
        /* By default we use parsec_debug_output,
         * if it is indicated otherwise, we use a separate
         * stream to output dtd verbose debug information
         */
        parsec_dtd_debug_output = parsec_output_open(NULL);
        /* We will have only two level of verbosity
         * 1. For traversal info of the DAG - level 49
         * 2. Level 1 + relationship between task classes - level 50
         */
        parsec_output_set_verbosity(parsec_dtd_debug_output, parsec_dtd_debug_verbose);
    } else {
        /* Falling back to default output stream */
        parsec_dtd_debug_output = parsec_debug_output;
    }

    /* Initializing the tile mempool and attaching it to the tp */
    parsec_dtd_tile_mempool = (parsec_mempool_t*) malloc (sizeof(parsec_mempool_t));
    parsec_mempool_construct( parsec_dtd_tile_mempool,
                              PARSEC_OBJ_CLASS(parsec_dtd_tile_t), sizeof(parsec_dtd_tile_t),
                              offsetof(parsec_dtd_tile_t, mempool_owner),
                              1/* no. of threads*/ );
}

/* **************************************************************************** */
/**
 * Fini function of Dynamic Task Discovery Interface.
 *
 * The global mempool of dtd_tp is destroyed here.
 *
 * @ingroup DTD_INTERFACE
 */
void parsec_dtd_fini(void)
{
    parsec_mempool_destruct( parsec_dtd_tile_mempool );
    free( parsec_dtd_tile_mempool );

    if( -1 != parsec_dtd_debug_verbose ) {
        parsec_output_close(parsec_dtd_debug_output);
        parsec_dtd_debug_output = parsec_debug_output;
    }
}

extern int __parsec_task_progress(parsec_execution_stream_t *es,
                                  parsec_task_t *task,
                                  int distance);

/* **************************************************************************** */
/**
 * Master thread calls this to join worker threads in executing tasks.
 *
 * Master thread, at the end of each window, calls this function to
 * join the worker thread(s) in executing tasks and takes a break
 * from inserting tasks. It(master thread) remains in this function
 * till the total number of pending tasks in the engine reaches a
 * threshold (see parsec_dtd_threshold_size). It goes back to inserting task
 * once the number of pending tasks in the engine reaches the
 * threshold size.
 *
 * The count it waits on is the published one, minus the decrements the stream
 * of this thread holds (parsec_taskpool_nb_tasks_seen()). The other streams
 * hold up to runtime_nb_tasks_defer_max - 1 decrements each, which they publish
 * when they run out of tasks, switch taskpool or reach that limit. So the
 * thread may go back to inserting later than the threshold says, by at most
 * that many tasks per busy stream, and never sooner: the window still bounds
 * the number of pending tasks. A small threshold with many workers may want a
 * smaller runtime_nb_tasks_defer_max (0 turns the batching off).
 *
 * A task that inserts tasks also comes here, inside its body, and the tasks it
 * runs here may insert tasks and come here again, lower in the same stack or
 * on other streams. Each task blocked here still counts in tp->nb_tasks, so
 * waiting for the count to reach the threshold would never end once more
 * tasks were blocked here than the threshold. The taskpool counts the frames
 * blocked here (window_frames) and each waits until the count is at most the
 * threshold plus that number: when every task left is blocked here, all of
 * them return, while every frame, nested or not, still throttles.
 *
 * @param[in]   tp
 *                  PaRSEC dtd taskpool
 *
 * @ingroup     DTD_INTERFACE_INTERNAL
 */
void
parsec_execute_and_come_back(parsec_taskpool_t *tp,
                             int task_threshold_count)
{
    parsec_dtd_taskpool_t *dtd_tp = (parsec_dtd_taskpool_t *)tp;
    uint64_t misses_in_a_row;
    parsec_execution_stream_t *es = parsec_my_execution_stream();
    parsec_task_t *task;
    int rc, distance;
    struct timespec rqtp;

    /* A thread that is not an execution stream cannot help run tasks: it goes
     * back to inserting without waiting. */
    if( NULL == es ) return;

    (void)parsec_atomic_fetch_inc_int32(&dtd_tp->window_frames);

    rqtp.tv_sec = 0;
    misses_in_a_row = 1;

    /* Checking if the context has been started or not */
    /* The master thread might not have to trigger the barrier if the other
     * threads have been activated by a previous start.
     */
    if( !(PARSEC_CONTEXT_FLAG_CONTEXT_ACTIVE & tp->context->flags)) {
        (void)parsec_remote_dep_on(tp->context);
        /* Mark the context so that we will skip the initial barrier during the _wait */
        tp->context->flags |= PARSEC_CONTEXT_FLAG_CONTEXT_ACTIVE;
        /* Wake up the other threads */
        parsec_barrier_wait(&(tp->context->barrier));
    }

    /* we wait for all tasks inserted in the taskpool but not for the communication
     * invoked by those tasks. The frames blocked here, this one included, are
     * not counted against the threshold (see above). Count the task-count
     * decrements this stream keeps, or it would run up to
     * runtime_nb_tasks_defer_max tasks past the threshold before going back to
     * inserting.
     */
    while(parsec_taskpool_nb_tasks_seen(es, tp) > task_threshold_count + parsec_atomic_load_int32(&dtd_tp->window_frames)) {
        if( misses_in_a_row > 1 ) {
            rqtp.tv_nsec = parsec_exponential_backoff(es, misses_in_a_row);
            nanosleep(&rqtp, NULL);
        }
        misses_in_a_row++;  /* assume we fail to extract a task */

        task = __parsec_get_next_task(es, &distance);
        if( task != NULL) {
            misses_in_a_row = 0;  /* reset the misses counter */

            rc = __parsec_task_progress(es, task, distance);
            (void)rc;
        }
    }
    /* Back to inserting: publish the decrements this stream holds, nothing else
     * will (and a thread may be waiting for the taskpool they belong to). */
    parsec_taskpool_nb_tasks_flush(es);
    (void)parsec_atomic_fetch_dec_int32(&dtd_tp->window_frames);
}

/* **************************************************************************** */
/**
 * This function unpacks the parameters of a task
 *
 * Unpacks all parameters of a task, the variables (in which the actual
 * values will be copied) are passed from the body (function that does what
 * this_task is supposed to compute) of this task and the parameters of each
 * task is copied back on the passed variables
 *
 * @param[in]   this_task
 *                  The task we are trying to unpack the parameters for
 * @param[out]  ...
 *                  The variables where the parameters will be unpacked
 *
 * @ingroup DTD_INTERFACE
 */
void *
parsec_dtd_task_flow_ptr(const parsec_task_t *this_task, int flow_index)
{
    /* A body must be handed the copy that lives on the device it was
     * scheduled on. The device layer elects that copy into data_out
     * before the body runs, and leaves data_out NULL for a task that
     * stayed on the host, where data_in is the copy to work on.
     */
    parsec_data_copy_t *copy = this_task->data[flow_index].data_out;
    if( NULL == copy ) copy = this_task->data[flow_index].data_in;
    return PARSEC_DATA_COPY_GET_PTR(copy);
}

static void
parsec_dtd_unpack_args_internal(parsec_task_t *this_task, va_list arguments)
{
    parsec_dtd_task_t *current_task = (parsec_dtd_task_t *)this_task;
    parsec_dtd_task_class_t* tc = (parsec_dtd_task_class_t*)current_task->super.task_class;
    parsec_dtd_task_param_t *current_param = GET_HEAD_OF_PARAM_LIST(current_task);
    int i, data_idx = 0;

    for( i = 0; i < tc->count_of_params; i++ ) {
        void *tmp_arg = va_arg(arguments, void *);

        if( NULL == tmp_arg ) {
            break;
        }

        if((current_param->op_type & PARSEC_GET_OP_TYPE) == PARSEC_VALUE ) {
            memcpy(tmp_arg, current_param->pointer_to_tile, current_param->arg_size);
        } else if((current_param->op_type & PARSEC_GET_OP_TYPE) == PARSEC_SCRATCH ||
                  (current_param->op_type & PARSEC_GET_OP_TYPE) == PARSEC_REF ) {
            void **tmp_ref = (void **)tmp_arg;
            *tmp_ref = current_param->pointer_to_tile;
        } else if( parsec_dtd_access_is_flow(current_param->op_type) ) {
            void **tmp_ref = (void **)tmp_arg;
            *tmp_ref = parsec_dtd_task_flow_ptr(this_task, data_idx);
            data_idx++;
        } else {
            parsec_warning("/!\\ Flag is not recognized in parsec_dtd_unpack_args /!\\.\n");
            assert(0);
        }
        current_param = current_param + 1;
    }
}

void
parsec_dtd_unpack_args(parsec_task_t *this_task, ...)
{
    va_list arguments;

    va_start(arguments, this_task);
    parsec_dtd_unpack_args_internal(this_task, arguments);
    va_end(arguments);
}

/* The value block follows the parameter descriptors, so it inherits their
 * alignment: this is what makes the block sizeof(void *)-aligned. */
_Static_assert(0 == (sizeof(parsec_dtd_task_param_t) % sizeof(void *)),
               "the DTD value block would not be aligned on sizeof(void *)");

void *
parsec_dtd_task_values(parsec_task_t *this_task)
{
    parsec_dtd_task_t *task = (parsec_dtd_task_t *)this_task;
    parsec_dtd_task_class_t *tc = (parsec_dtd_task_class_t *)this_task->task_class;

    if( 0 == tc->value_block_size || !parsec_dtd_task_is_local(task) ) {
        return NULL;
    }
    return GET_VALUE_BLOCK(GET_HEAD_OF_PARAM_LIST(task), tc->count_of_params);
}

/* A remote task holds no arguments, and neither does the stand-in the runtime
 * builds out of an activation message, which is not even a DTD task: its status
 * says so, and it has to be looked at before anything past the parsec_task_t.
 * Flush tasks initialize their flow directly, without a parameter list. */
static inline int
parsec_dtd_task_lacks_arguments(const parsec_dtd_task_t *task)
{
    return (PARSEC_TASK_STATUS_PARTIAL == task->super.status) ||
           (PARSEC_DTD_FLUSH_TC_ID == task->super.task_class->task_class_id) ||
           parsec_dtd_task_is_remote((parsec_dtd_task_t *)task);
}

#if defined(PARSEC_PROF_TRACE)
/* **************************************************************************** */
/**
 * This function returns a unique color
 *
 * This function takes a index and a colorspace and queries unique_color()
 * for a hex color code and prepends "fills:" to that color string.
 *
 * @param[in]   index
 * @param[in]   colorspace
 * @return
 *                  String containing "fill:" followed by color code returned
 *                  by unique_color()
 *
 * @ingroup     DTD_INTERFACE_INTERNAL
 */
static inline char *
fill_color(int index, int colorspace)
{
    char *str, *color;
    str = (char *)calloc(12, sizeof(char));
    color = parsec_unique_color(index, colorspace);
    snprintf(str, 12, "fill:%s", color + 1); /* need to remove the prepended '#' */
    free(color);
    return str;
}

/* **************************************************************************** */
/**
 * This function adds info about a task class into a global dictionary
 * used for profiling.
 *
 * @param[in]   __tp
 *                  The pointer to the DTD taskpool
 * @param[in]   task_class_id
 *                  Id of master structure representing a
 *                  task class
 * @param[in]   name
 *                  Name of the task class
 * @param[in]   flow_count
 *                  Total number of flows of the task class
 *
 * @ingroup     DTD_INTERFACE_INTERNAL
 */
void
parsec_dtd_add_profiling_info(parsec_taskpool_t *tp,
                              int task_class_id,
                              const char *name)
{
    char *str = fill_color(task_class_id, PARSEC_DTD_NB_TASK_CLASSES);
    parsec_profiling_add_dictionary_keyword(name, str,
                                            sizeof(parsec_task_prof_info_t), PARSEC_TASK_PROF_INFO_CONVERTOR,
                                            (int *)&tp->profiling_array[START_KEY(task_class_id)]  /* start key */,
                                            (int *)&tp->profiling_array[END_KEY(task_class_id)]  /*  end key */ );
    free(str);
}

void
parsec_dtd_add_profiling_info_generic(parsec_taskpool_t *tp,
                                      const char *name,
                                      int *keyin, int *keyout)
{
    (void)tp;
    char *str = fill_color(*keyin, PARSEC_DTD_NB_TASK_CLASSES);
    parsec_profiling_add_dictionary_keyword(name, str,
                                            sizeof(parsec_task_prof_info_t), PARSEC_TASK_PROF_INFO_CONVERTOR,
                                            keyin,
                                            keyout);
    free(str);
}

void *parsec_dtd_task_profile_info(void *dst, const void *task_, size_t size)
{
    void *ptr;
    const parsec_dtd_task_t *dtd_task = (const parsec_dtd_task_t *)task_;
    const parsec_dtd_task_class_t *tc = (const parsec_dtd_task_class_t*)dtd_task->super.task_class;
    parsec_dtd_task_param_t *param = GET_HEAD_OF_PARAM_LIST(dtd_task);

    assert( dtd_task->super.task_class->task_class_type == PARSEC_TASK_CLASS_TYPE_DTD );

    memcpy(dst, &dtd_task->super.prof_info, sizeof(parsec_task_prof_info_t));
    ptr = dst + sizeof(parsec_task_prof_info_t);

    /* A remote task has no arguments to take the information from */
    if( parsec_dtd_task_lacks_arguments(dtd_task) ) {
        if( size > sizeof(parsec_task_prof_info_t) )
            memset(ptr, 0, size - sizeof(parsec_task_prof_info_t));
        return dst;
    }

    for( int i = 0; i < tc->count_of_params; i++ ) {
        if(param->op_type & PARSEC_PROFILE_INFO) {
            assert( ptr-dst < (intptr_t)size ); (void)size;
            memcpy(ptr, param->pointer_to_tile, param->arg_size);
            ptr += param->arg_size;
        }
        param = param + 1;
    }

    return dst;
}
#endif /* defined(PARSEC_PROF_TRACE) */

/* **************************************************************************** */

static char* parsec_dtd_task_snprintf(char *buffer, size_t buffer_size, const parsec_task_t *task)
{
    const parsec_dtd_task_t* dtd_task = (const parsec_dtd_task_t *)task;
    const parsec_dtd_task_class_t *tc = (const parsec_dtd_task_class_t*)dtd_task->super.task_class;

    char *b = buffer;
    int ret, remaining = buffer_size;

    ret = snprintf(b, remaining, "%s(", tc->super.name);
    if(ret < 0) {
        *b = '\0';
        return buffer;
    }
    if(ret >= remaining)
        return buffer;
    remaining -= ret;
    b += ret;

    /* A remote task, or the stand-in the communication engine builds for one,
     * has no arguments: all there is to tell it by is the id of the task. */
    if( parsec_dtd_task_lacks_arguments(dtd_task) ) {
        ret = snprintf(b, remaining, "%d)", dtd_task->super.locals[0].value);
        if(ret < 0) *b = '\0';
        return buffer;
    }

    parsec_dtd_task_param_t *current_param = GET_HEAD_OF_PARAM_LIST(dtd_task);
    bool first = true;

    for( int i = 0; i < tc->count_of_params; i++ ) {
        if(((current_param->op_type & PARSEC_GET_OP_TYPE) == PARSEC_VALUE) &&
            (current_param->arg_size == sizeof(int))) {
            ret = snprintf(b, remaining, "%s%d", first ? "" : ", ", *(int*)current_param->pointer_to_tile);
        } else {
            ret = snprintf(b, remaining, "%s_", first ? "" : ", ");
        }
        first = false;
        if(ret < 0) {
            *b = '\0';
            return buffer;
        }
        if(ret >= remaining)
            return buffer;
        remaining -= ret;
        b += ret;
        current_param = current_param + 1;
    }
    ret = snprintf(b, remaining, ")");
    if(ret < 0) {
        *b = '\0';
        return buffer;
    }
    if(ret >= remaining)
        return buffer;

    return buffer;
}


void
parsec_dtd_track_task(parsec_dtd_taskpool_t *tp,
                      uint64_t key,
                      void *value)
{
    dtd_hash_table_pointer_item_t *item = (dtd_hash_table_pointer_item_t *)parsec_thread_mempool_allocate(
            tp->hash_table_bucket_mempool->thread_mempools);

    parsec_hash_table_t *hash_table = tp->task_hash_table;

    item->ht_item.key = (parsec_key_t)key;
    item->mempool_owner = tp->hash_table_bucket_mempool->thread_mempools;
    item->value = (void *)value;

    parsec_hash_table_nolock_insert(hash_table, &item->ht_item);
}

void *
parsec_dtd_find_task(parsec_dtd_taskpool_t *tp,
                     uint64_t key)
{
    parsec_hash_table_t *hash_table = tp->task_hash_table;

    dtd_hash_table_pointer_item_t *item = (dtd_hash_table_pointer_item_t *)parsec_hash_table_nolock_find(hash_table,
                                                                                                         (parsec_key_t)key);
    return (NULL == item) ? NULL : item->value;
}

void *
parsec_dtd_untrack_task(parsec_dtd_taskpool_t *tp,
                        uint64_t key)
{
    parsec_hash_table_t *hash_table = tp->task_hash_table;
    void *value;

    dtd_hash_table_pointer_item_t *item = (dtd_hash_table_pointer_item_t *)parsec_hash_table_nolock_find(hash_table,
                                                                                                         (parsec_key_t)key);
    if( NULL == item ) return NULL;

    parsec_hash_table_nolock_remove(hash_table, (parsec_key_t)key);
    value = item->value;
    parsec_mempool_free(tp->hash_table_bucket_mempool, item);
    return value;
}

void
parsec_dtd_track_remote_dep(parsec_dtd_taskpool_t *tp,
                            uint64_t key,
                            void *value)
{
    parsec_dtd_track_task(tp, key, value);
}

void *
parsec_dtd_find_remote_dep(parsec_dtd_taskpool_t *tp,
                           uint64_t key)
{
    return parsec_dtd_find_task(tp, key);
}

void *
parsec_dtd_untrack_remote_dep(parsec_dtd_taskpool_t *tp,
                              uint64_t key)
{
    return parsec_dtd_untrack_task(tp, key);
}

/* **************************************************************************** */
/**
 * This function registers a task class into the taskpool hash table
 *
 * @param[in,out]   tp
 *                      Pointer to DTD taskpool, the hash table
 *                      is attached to the taskpool
 * @param[in]       key
 *                      The key to be used for the registration. A task class should not
 *                      be registered multiple times under different keys.
 * @param[in]       tc
 *                      The pointer to the task class to be registered
 *
 * @ingroup         DTD_INTERFACE_INTERNAL
 */
void
parsec_dtd_register_task_class(parsec_taskpool_t *tp,
                               uint64_t key,
                               parsec_task_class_t *tc)
{
    parsec_dtd_taskpool_t *dtd_tp = (parsec_dtd_taskpool_t *)tp;
    parsec_hash_table_t *hash_table = dtd_tp->function_h_table;
    parsec_key_handle_t kh;

    parsec_hash_table_lock_bucket_handle(hash_table, key, &kh);
    if( parsec_hash_table_nolock_find_handle(hash_table, &kh) != NULL ) {
        parsec_hash_table_unlock_bucket_handle(hash_table, &kh);
        return;
    }

    dtd_hash_table_pointer_item_t *item =(dtd_hash_table_pointer_item_t *)
            parsec_thread_mempool_allocate(dtd_tp->hash_table_bucket_mempool->thread_mempools);

    item->ht_item.key = (parsec_key_t)key;
    item->mempool_owner = dtd_tp->hash_table_bucket_mempool->thread_mempools;
    item->value = (void *)tc;

    parsec_hash_table_nolock_insert_handle(hash_table, &kh, &item->ht_item);
    parsec_hash_table_unlock_bucket_handle(hash_table, &kh);
}

/**
 * This function inserts the task class in the task classes
 * array.
 *
 * @param[in,out]   tp
 *                      Pointer to DTD taskpool, the hash table
 *                      is attached to the taskpool
 * @param[in]       value
 *                      The pointer to the master structure
 *
 * @ingroup         DTD_INTERFACE_INTERNAL
 */
static void
parsec_dtd_insert_task_class_nolock(parsec_dtd_taskpool_t *tp,
                                    parsec_dtd_task_class_t *tc)
{
#if defined(PARSEC_PROF_TRACE)
    char *info_str = NULL;
    int info_size = 0;
#endif

    if(tc->super.task_class_id != UINT8_MAX) {
        parsec_warning("Task class %s (%p) has invalid or already defined task_class_id",
                        (NULL == tc->super.name) ? "<unnamed>" : tc->super.name, (void*)tc);
        return;
    }
    if( tp->super.nb_task_classes >= PARSEC_DTD_NB_TASK_CLASSES ) {
        parsec_fatal("DTD taskpool cannot register task class '%s': max is %d\n",
                     (NULL == tc->super.name) ? "<unnamed>" : tc->super.name,
                     PARSEC_DTD_NB_TASK_CLASSES);
    }
    tc->super.task_class_id = tp->super.nb_task_classes++;
    assert(NULL == tp->super.task_classes_array[tc->super.task_class_id]);
    tp->super.task_classes_array[tc->super.task_class_id] = &tc->super;

#if defined(PARSEC_PROF_TRACE)
    for(int i = 0; i < tc->count_of_params; i++) {
        if( tc->params[i].size != PASSED_BY_REF ) {
            if( tc->params[i].op & PARSEC_PROFILE_INFO ) {
                char typename[64];
                assert(NULL != tc->params[i].profile_info);
                info_size += tc->params[i].size;
                // Unfortunately, we don't have the type... And we can only work with
                // a small subset of types at the conversion level. So we use a very
                // simple heuristic for the most common types (no good solution to
                // define signedness, so we always take the signed version), and fallback
                // to an array of chars in the other cases.
                switch(tc->params[i].size) {
                    case sizeof(int8_t):
                        snprintf(typename, 64, "int8_t");
                        break;
                    case sizeof(int16_t):
                        snprintf(typename, 64, "int16_t");
                        break;
                    case sizeof(int32_t):
                        snprintf(typename, 64, "int32_t");
                        break;
                    case sizeof(int64_t):
                        snprintf(typename, 64, "int64_t");
                        break;
#if defined(PARSEC_HAVE_INT128)
                    case sizeof(__int128_t):
                        snprintf(typename, 64, "int128_t");
                        break;
#endif
                    default:
                        snprintf(typename, 64, "char[%d]", (int)tc->params[i].size);
                }

                if(NULL == info_str) {
                    int rc = asprintf(&info_str, PARSEC_TASK_PROF_INFO_CONVERTOR";%s{%s}", tc->params[i].profile_info, typename);
                    if(-1 == rc) { info_str = ""; break; }
                } else {
                    char *tmp = info_str;
                    int rc = asprintf(&info_str, "%s;%s{%s}", tmp, tc->params[i].profile_info, typename);
                    if(-1 == rc) { info_str = tmp; info_size -= tc->params[i].size; break; }
                    free(tmp);
                }
            }
        }
    }

    if(NULL == info_str) {
        tc->super.profile_info = parsec_task_profile_info;
        parsec_dtd_add_profiling_info(&tp->super, tc->super.task_class_id, tc->super.name);
    } else {
        char *fc = fill_color(tc->super.task_class_id, PARSEC_DTD_NB_TASK_CLASSES);
        parsec_profiling_add_dictionary_keyword(tc->super.name, fc,
                                                sizeof(parsec_task_prof_info_t)+info_size,
                                                info_str,
                                                (int *)&PARSEC_PROF_FUNC_KEY_START(&tp->super, tc->super.task_class_id),
                                                (int *)&PARSEC_PROF_FUNC_KEY_END(&tp->super, tc->super.task_class_id));
        tc->super.profile_info = parsec_dtd_task_profile_info;
        free(fc);
        free(info_str);
    }
#endif /* defined(PARSEC_PROF_TRACE) */
}

void
parsec_dtd_insert_task_class(parsec_dtd_taskpool_t *tp,
                             parsec_dtd_task_class_t *tc)
{
    parsec_atomic_lock(&tp->task_class_lock);
    parsec_dtd_insert_task_class_nolock(tp, tc);
    parsec_atomic_unlock(&tp->task_class_lock);
}

/* **************************************************************************** */
/**
 * This function removes master structure from hash table
 *
 * @param[in,out]   tp
 *                      Pointer to DTD taskpool, the hash table
 *                      is attached to the taskpool
 * @param[in]       key
 *                      The function-pointer to the body of task-class
 *                      is treated as the key
 *
 * @ingroup         DTD_INTERFACE_INTERNAL
 */
void
parsec_dtd_remove_task_class(parsec_dtd_taskpool_t *tp,
                             uint64_t key)
{
    parsec_hash_table_t *hash_table = tp->function_h_table;

    parsec_hash_table_remove(hash_table, (parsec_key_t)key);
}

/* **************************************************************************** */
/**
 * This function searches for master-structure in hash table
 *
 * @param[in,out]   tp
 *                      Pointer to DTD taskpool, the hash table
 *                      is attached to the taskpool
 * @param[in]       key
 *                      The function-pointer to the body of task-class
 *                      is treated as the key
 * @return
 *                  The pointer to the master-structure is returned if found,
 *                  NULL otherwise
 *
 * @ingroup         DTD_INTERFACE_INTERNAL
 */
void *
parsec_dtd_find_task_class_internal(parsec_dtd_taskpool_t *tp,
                                    uint64_t key)
{
    parsec_hash_table_t *hash_table = tp->function_h_table;

    return parsec_hash_table_nolock_find(hash_table, (parsec_key_t)key);
}

/* **************************************************************************** */
/**
 * This function internal API to search for master-structure in hash table
 *
 * @see             parsec_dtd_find_task_class_internal()
 *
 * @param[in,out]   tp
 *                      Pointer to DTD taskpool, the hash table
 *                      is attached to the taskpool
 * @param[in]       key
 *                      The function-pointer to the body of task-class
 *                      is treated as the key
 * @return
 *                  The pointer to the master-structure is returned if found,
 *                  NULL otherwise
 *
 * @ingroup         DTD_INTERFACE_INTERNAL
 */
parsec_dtd_task_class_t *
parsec_dtd_find_task_class(parsec_dtd_taskpool_t *tp,
                           uint64_t key)
{
    dtd_hash_table_pointer_item_t *item = parsec_dtd_find_task_class_internal(tp, key);
    if( item != NULL) {
        return (parsec_dtd_task_class_t *)item->value;
    }
    return NULL;
}

/* **************************************************************************** */
/**
 * This function inserts DTD tile into tile hash table
 *
 * The actual key for each tile is formed by OR'ing the last 32 bits of
 * address of the data descriptor (dc) with the 32 bit key. So, the actual
 * key is of 64 bits,
 * first 32 bits: last 32 bits of dc pointer + last 32 bits: 32 bit key.
 * This is done as PaRSEC key for tiles are unique per dc.
 *
 * @param[in,out]   tp
 *                      Pointer to DTD taskpool, the tile hash table
 *                      is attached to the taskpool
 * @param[in]       key
 *                      The key of the tile
 * @param[in]       tile
 *                      Pointer to the tile structure
 * @param[in]       dc
 *                      Pointer to the dc the tile belongs to
 *
 * @ingroup         DTD_INTERFACE_INTERNAL
 */
void
parsec_dtd_tile_insert(uint64_t key,
                       parsec_dtd_tile_t *tile,
                       parsec_data_collection_t *dc)
{
    parsec_hash_table_t *hash_table = (parsec_hash_table_t *)dc->tile_h_table;

    tile->ht_item.key = (parsec_key_t)key;

    parsec_hash_table_insert(hash_table, &tile->ht_item);
}

/* **************************************************************************** */
/**
 * This function removes DTD tile from tile hash table
 *
 * @param[in,out]   tp
 *                      Pointer to DTD taskpool, the tile hash table
 *                      is attached to this taskpool
 * @param[in]       key
 *                      The key of the tile
 * @param[in]       dc
 *                      Pointer to the dc the tile belongs to
 *
 * @ingroup         DTD_INTERFACE_INTERNAL
 */
void
parsec_dtd_tile_remove(parsec_data_collection_t *dc, uint64_t key)
{
    parsec_hash_table_t *hash_table = (parsec_hash_table_t *)dc->tile_h_table;

    parsec_hash_table_remove(hash_table, (parsec_key_t)key);
}

/* **************************************************************************** */
/**
 * This function searches a DTD tile in the tile hash table
 *
 * @param[in,out]   tp
 *                      Pointer to DTD taskpool, the tile hash table
 *                      is attached to this taskpool
 * @param[in]       key
 *                      The key of the tile
 * @param[in]       dc
 *                      Pointer to the dc the tile belongs to
 *
 * @ingroup         DTD_INTERFACE_INTERNAL
 */
parsec_dtd_tile_t *
parsec_dtd_tile_find(parsec_data_collection_t *dc, uint64_t key)
{
    parsec_hash_table_t *hash_table = (parsec_hash_table_t *)dc->tile_h_table;
    assert(hash_table != NULL);
    parsec_dtd_tile_t *tile = (parsec_dtd_tile_t *)parsec_hash_table_nolock_find(hash_table, (parsec_key_t)key);

    return tile;
}

/* **************************************************************************** */
/**
 * Give back a reference on a tile, and push the tile back in the tile mempool
 * if it was the last one.
 *
 * A tile is referenced by its owner, from its creation to its flush, and by
 * every local task that has it in a flow, from its insertion to the release of
 * the task. The tile is gone when all of them are, whichever comes last, so a
 * task that completes after the tile was flushed still finds it. The
 * reference count of an object that sits in a mempool is 1, hence the last
 * reference is the one that takes it from 2.
 *
 * @param[in]       tile
 *                      Tile to be released
 *
 * @ingroup         DTD_INTERFACE_INTERNAL
 */
void
parsec_dtd_tile_release(parsec_dtd_tile_t *tile)
{
    assert(tile->super.super.obj_reference_count > 1);
    if( parsec_dtd_drop_reference(&tile->super.super) ) {
        assert(tile->flushed == FLUSHED);
        if(tile->dc->data_of_key == parsec_dtd_tile_new_dc_data_of_key) {
            // This is a tile_new, we need to collect everything that it points to.
            // A task that used the tile releases its copy after the flush that
            // led here, and looks at the data the copy is attached to while doing
            // so: the data must not go before the copy does.
            parsec_data_destroy_deferred(tile->data_copy->original);
        }
        parsec_mempool_free(parsec_dtd_tile_mempool, tile);
    }
}

void
parsec_dtd_tile_retain(parsec_dtd_tile_t *tile)
{
    PARSEC_OBJ_RETAIN(tile);
}

/* Sets *value from what the overlay of the taskpool gives to a parameter, if it gives it something
 * and that is an integer of at least minimum; otherwise leaves it, and warns if it was given
 * something. Returns whether it was set. */
static int dtd_overlay_int(const parsec_dtd_taskpool_t *tp, const char *name, int minimum, int *value)
{
    const parsec_mca_overlay_t *overlay = parsec_taskpool_get_overlay(&tp->super);
    int index = parsec_mca_param_find_full_name(name, NULL), candidate;

    if( (index < 0) || !parsec_mca_overlay_is_set(overlay, index) ||
        (PARSEC_SUCCESS != parsec_mca_overlay_lookup_int(overlay, index, &candidate)) ) {
        return 0;
    }
    if( candidate < minimum ) {
        parsec_warning("The `%s` key of the configuration of %s is not an integer of at least %d: ignored.\n",
                       name, tp->super.taskpool_name, minimum);
        return 0;
    }
    *value = candidate;
    return 1;
}

void parsec_dtd_taskpool_resolve_config(parsec_taskpool_t *taskpool)
{
    parsec_dtd_taskpool_t *tp = (parsec_dtd_taskpool_t *)taskpool;
    int task_hash_size = 0;

    (void)dtd_overlay_int(tp, "dtd_window_size", 1, &tp->task_window_max);
    (void)dtd_overlay_int(tp, "dtd_threshold_size", 0, &tp->task_threshold_size);
    (void)dtd_overlay_int(tp, "dtd_tile_hash_size", 1, &tp->tile_hash_size);
    if( dtd_overlay_int(tp, "dtd_task_hash_size", 1, &task_hash_size) && (task_hash_size != tp->task_hash_size) ) {
        /* Nothing was inserted: the taskpool is only being added to its context */
        parsec_hash_table_fini(tp->task_hash_table);
        PARSEC_OBJ_RELEASE(tp->task_hash_table);
        dtd_task_hash_table_create(tp, task_hash_size);
    }
}

static void
dtd_data_collection_init(parsec_data_collection_t *dc, int tile_hash_size)
{
    dc->tile_h_table = PARSEC_OBJ_NEW(parsec_hash_table_t);
    parsec_hash_table_init(dc->tile_h_table,
                           offsetof(parsec_dtd_tile_t, ht_item),
                           dtd_hash_table_bits(tile_hash_size),
                           DTD_key_fns,
                           dc->tile_h_table);
    parsec_dc_register_id(dc, (parsec_dc_key_t)parsec_atomic_fetch_inc_int64(&parsec_dtd_dc_id));
}

void
parsec_dtd_data_collection_init(parsec_data_collection_t *dc)
{
    dtd_data_collection_init(dc, parsec_dtd_tile_hash_table_size);
}

void
parsec_dtd_data_collection_fini(parsec_data_collection_t *dc)
{
    if(NULL != dc->tile_h_table) { /* not initialized before taskpool_start */
        parsec_hash_table_fini(dc->tile_h_table);
        PARSEC_OBJ_RELEASE(dc->tile_h_table);
    }
    parsec_dc_unregister_id(dc->dc_id);
}

/* **************************************************************************** */
/**
 * Function to recover tiles inserted by insert_task()
 *
 * This function search for a tile if already inserted in the system,
 * and if not returns the freshly created tile.
 *
 * @param[in,out]   parsec taskpool
 *                      Pointer to the DTD taskpool
 * @param[in]       dc
 *                      Data descriptor
 * @param[in]       key
 *                      The data key of the tile in the matrix
 * @return
 *                  The tile representing the data in specified coordinate
 *
 * @ingroup         DTD_INTERFACE
 */
parsec_dtd_tile_t *
parsec_dtd_tile_of(parsec_data_collection_t *dc, parsec_data_key_t key)
{
    parsec_dtd_tile_t *tile = parsec_dtd_tile_find(dc, (uint64_t)key);
    if( NULL == tile ) {
        /* Creating Tile object */
        tile = (parsec_dtd_tile_t *)parsec_thread_mempool_allocate(parsec_dtd_tile_mempool->thread_mempools);
        tile->dc = dc;
        tile->arena_index = -1;
        tile->key = (uint64_t)0x00000000 | key;
        tile->rank = dc->rank_of_key(dc, tile->key);
        tile->flushed = NOT_FLUSHED;
        parsec_dtd_tile_atomic_write_init(&tile->atomic_write);
        if( tile->rank == (int)dc->myrank ) {
            tile->data_copy = (dc->data_of_key(dc, tile->key))->device_copies[0];
            assert(NULL != tile->data_copy);
            /* The reader count on this copy is not ours to clear. It used to be
             * meaningless on a host copy, and starting from zero was the only
             * way to make it usable; now the network, the accelerators and the
             * task bodies all keep it, and forgetting one of them is how a
             * write-back gets permission to overwrite a value being read.
             */
        } else {
            tile->data_copy = NULL;
        }

        SET_LAST_ACCESSOR(tile);
        /* The reference of the owner of the tile, given back by the flush (see
         * parsec_dtd_tile_release()) */
        parsec_dtd_tile_retain(tile);
        parsec_dtd_tile_insert(tile->key, tile, dc);
    }
    assert(tile->flushed == NOT_FLUSHED);
#if defined(PARSEC_DEBUG_PARANOID)
    assert(tile->super.super.obj_reference_count > 0);
#endif
    return tile;
}

/**
 * Function to create empty tiles to use with insert_task()
 *
 * This function search for a tile if already inserted in the system,
 * and if not returns the freshly created tile, without a backend
 * data copy. That data copy will be created on demand by the first
 * task that addresses this data (in write mode).
 *
 * @param[in,out]   parsec taskpool
 *                      Pointer to the DTD taskpool
 * @param[in]       dc
 *                      Data descriptor
 * @param[in]       key
 *                      The data key of the tile in the matrix
 * @return
 *                  The tile representing the data in specified coordinate
 *
 * @ingroup         DTD_INTERFACE
 */
parsec_dtd_tile_t *parsec_dtd_tile_new(parsec_taskpool_t *tp, int rank)
{
    parsec_dtd_tile_t *tile;
    parsec_dtd_taskpool_t *dtd_tp = (parsec_dtd_taskpool_t*)tp;

    /* Creating Tile object */
    tile = (parsec_dtd_tile_t *)parsec_thread_mempool_allocate(parsec_dtd_tile_mempool->thread_mempools);
    tile->dc = &dtd_tp->new_tile_dc;
    tile->arena_index = -1;
    tile->key = parsec_atomic_fetch_inc_int64(&dtd_tp->new_tile_keys);
    tile->rank = rank;
    tile->flushed = NOT_FLUSHED;
    parsec_dtd_tile_atomic_write_init(&tile->atomic_write);
    tile->data_copy = NULL;

    /* The reference of the owner of the tile, given back by the flush */
    parsec_dtd_tile_retain(tile);
    parsec_dtd_tile_insert(tile->key, tile, &dtd_tp->new_tile_dc);

    parsec_data_t *data = tile->dc->data_of_key(tile->dc, tile->key);
    tile->data_copy = data->device_copies[0];

    SET_LAST_ACCESSOR(tile);

#if defined(PARSEC_DEBUG_PARANOID)
    assert(tile->super.super.obj_reference_count > 0);
#endif
    return tile;
}

/* for GRAPHER purpose */
static parsec_symbol_t symb_dtd_taskid = {
        .name           = "task_id",
        .context_index  = 0,
        .min            = NULL,
        .max            = NULL,
        .cst_inc        = 1,
        .expr_inc       = NULL,
        .flags          = 0x0
};

/**
 * The task class key generator function. For DTD the key is stored in the
 * first assignment value of the task.
 */
static inline parsec_key_t DTD_make_key_identity(const parsec_taskpool_t *tp, const parsec_assignment_t *t)
{
    (void)tp;
    return (parsec_key_t)(uintptr_t)t[0].value;
}

/* **************************************************************************** */
/**
 * Initializes all the needed members and returns the DTD taskpool
 *
 * For correct profiling the task_class_counter should be correct
 *
 * @param[in]   context
 *                  The PARSEC context
 * @return
 *              The PARSEC DTD taskpool
 *
 * @ingroup     DTD_INTERFACE
 */
parsec_taskpool_t *
parsec_dtd_taskpool_new(void)
{
    if( 0 == parsec_atomic_fetch_inc_int32(&__parsec_dtd_is_initialized)) {
        parsec_dtd_lazy_init();
    }

    parsec_dtd_taskpool_t *__tp;
    int i;

    __tp = PARSEC_OBJ_NEW(parsec_dtd_taskpool_t);

    PARSEC_DEBUG_VERBOSE(parsec_dtd_dump_traversal_info, parsec_dtd_debug_output,
                         "\n\n------ New Taskpool (%p)-----\n\n\n", __tp);

    __tp->super.context            = NULL;
    __tp->super.on_enqueue         = parsec_dtd_enqueue_taskpool;
    __tp->super.on_enqueue_data    = NULL;
    __tp->super.on_complete        = NULL;
    __tp->super.on_complete_data   = NULL;
    __tp->super.on_enter_wait      = parsec_dtd_taskpool_enter_wait;
    __tp->super.on_enter_wait_data = NULL;
    __tp->super.on_leave_wait      = parsec_dtd_taskpool_leave_wait;
    __tp->super.on_leave_wait_data = NULL;
    __tp->super.taskpool_type      = PARSEC_TASKPOOL_TYPE_DTD;  /* Indicating this is a taskpool for dtd tasks */
    __tp->super.nb_task_classes    = 0;
    __tp->super.update_nb_runtime_task = parsec_add_fetch_runtime_task;

    __tp->super.devices_index_mask = 0;
    for( i = 0; i < (int)parsec_nb_devices; i++ ) {
        parsec_device_module_t *device = parsec_mca_device_get(i);
        if( NULL == device ) continue;
        __tp->super.devices_index_mask |= (1 << device->device_index);
    }

    /* Keeping track of total tasks to be executed per taskpool for the window */
    for( i = 0; i < PARSEC_DTD_NB_TASK_CLASSES; i++ ) {
        __tp->super.task_classes_array[i] = NULL;
    }

    __tp->task_id = 0;
    __tp->task_window_size = 1;
    __tp->task_window_max = 0;
    __tp->task_threshold_size = -1;
    __tp->tile_hash_size = 0;
    __tp->local_task_inserted = 0;
    __tp->window_frames = 0;
    __tp->stream_windows_stride = 0;
    __tp->stream_windows_nb_vp = 0;
    __tp->stream_windows = NULL;
    __tp->stream_windows_alloc = NULL;
    __tp->enqueue_flag = 0;
    __tp->new_tile_keys = 0;

    (void)parsec_taskpool_reserve_id((parsec_taskpool_t *)__tp);
    if( 0 > asprintf(&__tp->super.taskpool_name, "DTD Taskpool %d",
                     __tp->super.taskpool_id)) {
        __tp->super.taskpool_name = NULL;
    }

    parsec_termdet_open_module(&__tp->super, "local");
    __tp->super.tdm.module->monitor_taskpool(&__tp->super, parsec_taskpool_termination_detected);
    __tp->super.tdm.module->taskpool_set_nb_tasks(&__tp->super, 0);
    __tp->super.tdm.module->taskpool_set_runtime_actions(&__tp->super, 0);

    (void)parsec_taskpool_enable((parsec_taskpool_t *)__tp, NULL, NULL, NULL,
                                  __tp->super.nb_pending_actions);

#if defined(PARSEC_PROF_TRACE)
    if( parsec_dtd_profile_verbose ) {
        parsec_dtd_add_profiling_info_generic(&__tp->super, "Insert_task",
                                              &insert_task_trace_keyin, &insert_task_trace_keyout);
        parsec_dtd_add_profiling_info_generic(&__tp->super, "Hash_table_duration",
                                              &hashtable_trace_keyin, &hashtable_trace_keyout);
    }
    parsec_profiling_add_dictionary_keyword("dtd_data_flush", "fill:#111111", 0, "",
                                            (int *)&__tp->super.profiling_array[0],
                                            (int *)&__tp->super.profiling_array[1]);
#endif

    return (parsec_taskpool_t *)__tp;
}

/* **************************************************************************** */
/**
 * This function only registers the taskpool with the different devices, and
 * attaches the context to the taskpool. Called internally by PaRSEC.
 * ready tasks are scheduled as they are discovered, during task insertion.
 *
 * @param[in]   context
 *                  PARSEC context
 * @param[in]   tp
 *                  Pointer to DTD taskpool
 * @param[in]   pready_list
 *                  Lists of ready tasks for each core
 *
 * @ingroup     DTD_INTERFACE_INTERNAL
 */
void
parsec_dtd_startup(parsec_context_t *context,
                   parsec_taskpool_t *tp,
                   parsec_task_t **pready_list)
{
    parsec_dtd_taskpool_t *dtd_tp = (parsec_dtd_taskpool_t *)tp;

    /* Create the PINS DATA pointers if PINS is enabled */
#if defined(PARSEC_PROF_PINS)
    dtd_tp->super.context = context;
#endif /* defined(PARSEC_PROF_PINS) */

    /* register the taskpool with all available devices */
    for( uint32_t _i = 0; _i < parsec_nb_devices; _i++ ) {
        parsec_device_module_t *device = parsec_mca_device_get(_i);
        if( NULL == device ) continue;
        if( !(tp->devices_index_mask & (1 << device->device_index))) continue;  /* not supported */
        /* If a GPU is enabled, let the device be activated for this taskpool. */
        if( PARSEC_DEV_IS_GPU(device->type) ) continue;
        if( NULL != device->taskpool_register )
            if( PARSEC_SUCCESS !=
                device->taskpool_register(device, (parsec_taskpool_t *)tp)) {
                tp->devices_index_mask &= ~(1 << device->device_index);  /* can't use this type */
                continue;
            }
    }
    (void)pready_list;
}

/**
 * Whether a datatype is a contiguous run of bytes, and how long.
 */
static int
parsec_dtd_dtt_contiguous_size(parsec_datatype_t dtt, int *size)
{
    ptrdiff_t lb = 0, extent = 0;

    *size = 0;
    if( (PARSEC_DATATYPE_NULL == dtt) || (PARSEC_DATATYPE_PACKED == dtt) ) return 0;
    if( (PARSEC_SUCCESS != parsec_type_extent(dtt, &lb, &extent)) ||
        (PARSEC_SUCCESS != parsec_type_size(dtt, size)) ) {
        *size = 0;
        return 0;
    }
    return (0 == lb) && (*size > 0) && (extent == (ptrdiff_t)*size);
}

/**
 * Where the owner of a tile can receive a new version of it: in the memory of
 * the data collection.
 *
 * The version of a tile that comes back to its owner is received into a copy of
 * its own and, as nothing links that copy to the data collection, the memory of
 * the matrix is only brought up to date at the flush. When nothing reads that
 * memory the version can land in it, which is what this decides.
 *
 * The producer of the version, the task the activation is for, is known here
 * (the receive does not start before it has been inserted), and so is its tile.
 * The matrix memory is used if all of these hold:
 *  - this rank owns the tile and its data has only the host copy, which is not
 *    a copy that is still to be filled on demand;
 *  - the version is newer than what that copy holds, so a late arrival of an
 *    older version cannot overwrite a newer one;
 *  - the receive describes the layout of the copy: the datatype is the one of
 *    the copy, or both are a plain run of bytes of the same size;
 *  - nothing reads the copy: not a task, not a message, nor a reader DTD keeps
 *    for the writer that follows it. The reader taken on the copy for the
 *    receive stays until the message is done, so no other receive, task or
 *    device can take it in the meantime, and gives it back as for any copy
 *    received.
 * Any of them failing makes the caller receive into a new copy, as always.
 *
 * @param[in]  dtd_tp the taskpool the activation is for
 * @param[in]  key the key of the producer: its task id and the bit of the flow
 * @param[in]  flow_index the flow of the producer the activation is for
 * @param[in]  type the receive, as declared by the successors
 * @param[in]  received the receive actually unpacked when it differs from the declared one, or NULL
 * @param[in]  version the version the sender holds, or REMOTE_DEP_VERSION_UNKNOWN
 * @param[out] pinned set to 1 when the copy returned holds the reader taken for the receive
 * @return the copy to receive into, with a reference for the caller, or NULL
 */
parsec_data_copy_t *
parsec_dtd_recv_inplace_target(parsec_dtd_taskpool_t *dtd_tp, uint64_t key, int flow_index,
                               const parsec_dep_wire_description_t *type,
                               const parsec_dep_layout_t *received,
                               uint32_t version, int *pinned)
{
    parsec_dtd_task_t *producer;
    parsec_dtd_tile_t *tile = NULL;
    parsec_data_copy_t *host;
    parsec_data_t *data;
    parsec_key_handle_t kh;
    int recv_size, host_size;

    *pinned = 0;
    if( !parsec_dtd_recv_inplace || (REMOTE_DEP_VERSION_UNKNOWN == version) || (NULL == type) ) return NULL;
    if( (NULL == type->arena) || (1 != type->layout.count) || (0 != type->layout.displ) ) return NULL;
    if( (NULL != received) && ((received->datatype != type->layout.datatype) ||
                               (received->count != type->layout.count) ||
                               (received->displ != type->layout.displ)) ) return NULL;

    parsec_hash_table_lock_bucket_handle(dtd_tp->task_hash_table, (parsec_key_t)key, &kh);
    producer = (parsec_dtd_task_t *)parsec_dtd_find_task(dtd_tp, key);
    if( (NULL != producer) && (flow_index < producer->super.task_class->nb_flows) )
        tile = (FLOW_OF(producer, flow_index))->tile;
    parsec_hash_table_unlock_bucket_handle(dtd_tp->task_hash_table, &kh);

    /* The tile outlives this receive: the producer is only known here because a
     * local task is waiting for its output, and that task holds the tile until it
     * is done, which it cannot be before this data is. A flush that was inserted
     * since only dropped the reference of the owner. */
    if( (NULL == tile) || (tile->rank != (int)dtd_tp->super.context->my_rank) ) return NULL;

    host = tile->data_copy;
    if( (NULL == host) || (PARSEC_DATA_CREATE_ON_DEMAND == host->device_private) ||
        (NULL == host->device_private) || (0 != host->device_index) ) return NULL;
    data = host->original;
    if( (NULL == data) || (data->device_copies[0] != host) || (1 != data->nb_copies) ) return NULL;
    if( version <= host->version ) return NULL;

    /* The layout of the copy: same datatype, or a plain run of the same size */
    if( type->layout.datatype != host->dtt ) {
        if( !parsec_dtd_dtt_contiguous_size(type->layout.datatype, &recv_size) ||
            !parsec_dtd_dtt_contiguous_size(host->dtt, &host_size) ||
            (recv_size != host_size) ) return NULL;
    }

    if( (parsec_dtd_tile_reader_count(tile) > 0) || !parsec_device_host_copy_take_reader(host) ) return NULL;
    if( parsec_dtd_data_copy_reader_count(host) != 1 ) {
        parsec_device_data_copy_unpin_reader(host);
        return NULL;
    }
    /* The reader above is now ours: a task that wants to write the copy waits for it */
    PARSEC_DATA_COPY_RETAIN(host);
    parsec_data_start_transfer_ownership_to_copy(data, 0, PARSEC_FLOW_ACCESS_WRITE);
    *pinned = 1;
    return host;
}

static inline int
parsec_dtd_not_sent_to_rank(parsec_dtd_task_t *this_task, int flow_index, int dst_rank)
{
    parsec_dtd_task_class_t *dtd_tc = (parsec_dtd_task_class_t *)this_task->super.task_class;
    uint32_t *rank_sent_to = RANK_SENT_TO_OF(this_task, flow_index);

    assert(dst_rank >= 0);
    assert(parsec_dtd_task_is_local(this_task));
    int array_index = dst_rank / PARSEC_DTD_RANK_INFO_BITS;
    uint32_t rank_mask = 1U << (dst_rank % PARSEC_DTD_RANK_INFO_BITS);
    if( array_index >= dtd_tc->rank_info_words ) {
        parsec_fatal("DTD remote dependency send tracking was sized for %d ranks, got destination rank %d\n",
                     this_task->super.taskpool->context->nb_nodes, dst_rank);
    }

    /* The completion of a task and the insertion of a successor of a task that
     * is already done can come here at the same time, from different threads: the
     * rank must be claimed atomically, or both of them send the activation. */
    return 0 == (rank_mask & (uint32_t)parsec_atomic_fetch_or_int32((volatile int32_t *)&rank_sent_to[array_index],
                                                                     (int32_t)rank_mask));
}

/* **************************************************************************** */
/**
 * This function checks the readiness of a task and if ready pushes it
 * in a list of ready task
 *
 * This function will have more functionality in the implementation
 * for distributed memory
 *
 * @param[in]   es
 *                  Execution unit
 * @param[in]   newcontext
 *                  Pointer to DTD task we are trying to activate
 * @param[in]   oldcontext
 *                  Pointer to DTD task activating it's successor(newcontext)
 * @param       dep,data,src_rank,dst_rank,dst_vpid
 *                  Parameters we will use in distributed memory implementation
 * @param[out]  param
 *                  Pointer to list in which we will push if the task is ready
 * @return
 *              Instruction on how to iterate over the successors of oldcontext
 *
 * @ingroup     DTD_INTERFACE_INTERNAL
 */
parsec_ontask_iterate_t
dtd_release_dep_fct(parsec_execution_stream_t *es,
                    const parsec_task_t *newcontext,
                    const parsec_task_t *oldcontext,
                    const parsec_dep_t *dep,
                    parsec_dep_data_description_t *data,
                    int src_rank, int dst_rank, int dst_vpid,
                    data_repo_t *successor_repo, parsec_key_t successor_repo_key,
                    void *param)
{
    (void)es;
    (void)data;
    (void)src_rank;
    (void)dst_rank;
    (void)oldcontext;
    (void)successor_repo;
    (void)successor_repo_key;
    parsec_release_dep_fct_arg_t *arg = (parsec_release_dep_fct_arg_t *)param;
    parsec_dtd_task_t *current_task = (parsec_dtd_task_t *)newcontext;
    int32_t not_ready = 1;

#if defined(DISTRIBUTED)
    if( dst_rank != src_rank && src_rank == oldcontext->taskpool->context->my_rank ) {
        assert(0 == (arg->action_mask & PARSEC_ACTION_RECV_INIT_REMOTE_DEPS));

        if( arg->action_mask & PARSEC_ACTION_SEND_INIT_REMOTE_DEPS ) {
            if( parsec_dtd_not_sent_to_rank((parsec_dtd_task_t *)oldcontext,
                                            dep->belongs_to->flow_index, dst_rank)) {
                struct remote_dep_output_param_s *output;
                uint32_t _array_pos, _array_bit, _array_mask;

#if !defined(PARSEC_DIST_COLLECTIVES)
                assert(src_rank == es->virtual_process->parsec_context->my_rank);
#endif
                remote_dep_rank_to_bit(dst_rank, &_array_pos, &_array_bit, src_rank);
                _array_mask = 1 << _array_bit;
                PARSEC_ALLOCATE_REMOTE_DEPS_IF_NULL(arg->remote_deps, oldcontext, MAX_PARAM_COUNT);
                output = &arg->remote_deps->output[dep->dep_datatype_index];
                assert((-1 == arg->remote_deps->root) || (arg->remote_deps->root == src_rank));
                arg->remote_deps->root = src_rank;
                /* both sides care about the dep_datatype_index which is the flow_index for DTD */
                arg->remote_deps->outgoing_mask |= (1 << dep->dep_datatype_index);
                output->data.data_future = NULL;
#ifdef PARSEC_RESHAPE_BEFORE_SEND_TO_REMOTE
                output->data.repo = NULL;
                output->data.repo_key = -1;
#endif
                if( !(output->rank_bits[_array_pos] & _array_mask)) {
                    output->rank_bits[_array_pos] |= _array_mask;
                    /* For DTD this means nothing at this point */
                    output->deps_mask |= (1 << dep->dep_index);
                    if( 0 == output->count_bits ) {
                        output->data = *data;
                    } else {
                        assert(output->data.data == data->data);
                    }
                    output->count_bits++;
                    if( newcontext->priority > output->priority ) {
                        output->priority = newcontext->priority;
                        if( newcontext->priority > arg->remote_deps->max_priority )
                            arg->remote_deps->max_priority = newcontext->priority;
                    }
                }  /* otherwise the bit is already flipped, the peer is already part of the propagation. */
            }
        }
    }
#else
    (void)src_rank;
    (void)data;
#endif

    if( parsec_dtd_task_is_local(current_task)) {
        not_ready = parsec_atomic_fetch_dec_int32(&current_task->flow_count) - 1;

#if defined(PARSEC_PROF_GRAPHER)
        /* Check to not print stuff redundantly */
        parsec_flow_t *origin_flow = (parsec_flow_t*) calloc(1, sizeof(parsec_flow_t));
        parsec_flow_t *dest_flow = (parsec_flow_t*) calloc(1, sizeof(parsec_flow_t));

        origin_flow->name = "A";
        dest_flow->name = "A";
        dest_flow->flow_flags = PARSEC_FLOW_ACCESS_RW;

        parsec_prof_grapher_dep(oldcontext, newcontext, !not_ready, origin_flow, dest_flow);

        free(origin_flow);
        free(dest_flow);
#else
        (void)dep;
#endif
        if( !not_ready ) {
            assert(parsec_dtd_task_is_local(current_task));
#if defined(PARSEC_DEBUG_NOISIER)
            PARSEC_DEBUG_VERBOSE(parsec_dtd_dump_traversal_info, parsec_dtd_debug_output,
                                 "------\ntask Ready: %s \t %" PRIu64 "\nTotal flow: %d  flow_count:"
                                                                      "%d\n-----\n",
                                 current_task->super.task_class->name, current_task->ht_item.key,
                                 current_task->super.task_class->nb_flows, current_task->flow_count);
#endif

            arg->ready_lists[dst_vpid] = (parsec_task_t *)
                    parsec_list_item_ring_push_sorted((parsec_list_item_t *)arg->ready_lists[dst_vpid],
                                                      &current_task->super.super,
                                                      parsec_execution_context_priority_comparator);
            return PARSEC_ITERATE_CONTINUE; /* Returns the status of the task being activated */
        } else {
            return PARSEC_ITERATE_STOP;
        }
    } else {
        return PARSEC_ITERATE_CONTINUE;
    }
}

/* **************************************************************************** */
/**
 * This function iterates over all the successors of a task and
 * activates them and builds a list of the ones that got ready
 * by this activation
 *
 * The actual implementation is done in parsec_dtd_ordering_correctly()
 *
 * @see     parsec_dtd_ordering_correctly()
 *
 * @param   es,this_task,action_mask,ontask,ontask_arg
 *
 * @ingroup DTD_INTERFACE_INTERNAL
 */
static void
parsec_dtd_iterate_successors(parsec_execution_stream_t *es,
                              const parsec_task_t *this_task,
                              uint32_t action_mask,
                              parsec_ontask_function_t *ontask,
                              void *ontask_arg)
{
    parsec_dtd_task_t *this_dtd_task;

    this_dtd_task = (parsec_dtd_task_t *)this_task;

    (void)this_task;
    (void)action_mask;
    (void)ontask;
    (void)ontask_arg;
    parsec_dtd_ordering_correctly(es, (parsec_task_t *)this_dtd_task,
                                  action_mask, ontask, ontask_arg, NULL);
}

/* **************************************************************************** */
/**
 * Release dependencies after a task is done
 *
 * Calls iterate successors function that returns a list of tasks that
 * are ready to go. Those ready tasks are scheduled in here.
 *
 * @param[in]   es
 *                  Execution unit
 * @param[in]   this_task
 *                  Pointer to DTD task we are releasing deps of
 * @param       action_mask,deps
 * @param[in]   handed
 *                  The copy the successors are handed, or NULL for data_out.
 *                  The caller keeps its reference.
 * @return
 *              0
 *
 * @ingroup     DTD_INTERFACE_INTERNAL
 */
static int
parsec_dtd_release_deps_handing(parsec_execution_stream_t *es,
                                parsec_task_t *this_task,
                                uint32_t action_mask,
                                parsec_remote_deps_t *deps,
                                parsec_data_copy_t *handed)
{
    (void)deps;
    parsec_release_dep_fct_arg_t arg;

    assert(NULL != es);

    /* Only the completion of a local task hands over a task of ours: what the communication engine
     * passes for a remote activation is a bare task, with no DTD fields behind it. */
    if( (action_mask & PARSEC_ACTION_COMPLETE_LOCAL_TASK) &&
        NULL != ((parsec_dtd_task_t *)this_task)->graph ) {
        /* A recorded task: the successors come from the graph tables. */
        PARSEC_PINS(es, RELEASE_DEPS_BEGIN, this_task);
        parsec_dtd_graph_release_deps(es, (parsec_dtd_task_t *)this_task);
        PARSEC_PINS(es, RELEASE_DEPS_END, this_task);
        return 0;
    }

    PARSEC_PINS(es, RELEASE_DEPS_BEGIN, this_task);
#if defined(DISTRIBUTED)
    arg.remote_deps = deps;
#endif /* defined(DISTRIBUTED) */

    arg.action_mask = action_mask;
    arg.output_usage = 0;
    arg.output_entry = NULL;
    arg.ready_lists = alloca(sizeof(parsec_task_t *) * es->virtual_process->parsec_context->nb_vp);
    memset(arg.ready_lists, 0, sizeof(parsec_task_t *) * es->virtual_process->parsec_context->nb_vp);

    parsec_dtd_task_t *this_dtd_task = NULL;
    const parsec_task_class_t *tc = this_task->task_class;
    parsec_dtd_taskpool_t *tp = (parsec_dtd_taskpool_t *)this_task->taskpool;

#if defined(DISTRIBUTED)
    if( !(action_mask & PARSEC_ACTION_COMPLETE_LOCAL_TASK) ) {
        /* An activation for a stand-in of a recorded task: the graph owns it, it is not a skeleton
         * of the regular insertion. All the flows of a message belong to the same task. */
        for( int flow_index = 0; flow_index < tc->nb_flows; flow_index++ ) {
            if( !(action_mask & (1U << flow_index)) ) {
                continue;
            }
            const uint64_t key = (((uint64_t)this_task->locals[0].value << 32) | (1U << flow_index));
            parsec_hash_table_lock_bucket(tp->task_hash_table, (parsec_key_t)key);
            parsec_dtd_task_t *found = (parsec_dtd_task_t *)parsec_dtd_find_task(tp, key);
            parsec_hash_table_unlock_bucket(tp->task_hash_table, (parsec_key_t)key);
            if( NULL != found && NULL != found->graph ) {
                parsec_dtd_graph_receive(es, this_task, action_mask);
                PARSEC_PINS(es, RELEASE_DEPS_END, this_task);
                return 0;
            }
            break;
        }
    }
#endif /* defined(DISTRIBUTED) */

    if((action_mask & PARSEC_ACTION_COMPLETE_LOCAL_TASK)) {
        this_dtd_task = (parsec_dtd_task_t *)this_task;
    } else {
        int flow_index, track_flow = 0;
        for( flow_index = 0; flow_index < tc->nb_flows; flow_index++ ) {
            if((action_mask & (1 << flow_index))) {
                if( !(track_flow & (1U << flow_index))) {
                    uint64_t key = (((uint64_t)this_task->locals[0].value << 32) | (1U << flow_index));
                    parsec_hash_table_lock_bucket(tp->task_hash_table, (parsec_key_t)key);
                    this_dtd_task = parsec_dtd_find_task(tp, key);
                    assert(this_dtd_task != NULL);

                    if( this_task->data[flow_index].data_out != NULL) {
                        assert(this_task->data[flow_index].data_out != NULL);
                        this_dtd_task->super.data[flow_index].data_in = this_task->data[flow_index].data_in;
                        this_dtd_task->super.data[flow_index].data_out = this_task->data[flow_index].data_out;
                        parsec_dtd_retain_data_copy(this_task->data[flow_index].data_out);

                    }
                    track_flow |= (1 << flow_index); /* to make sure we are retaining the data only once */
                    parsec_hash_table_unlock_bucket(tp->task_hash_table, (parsec_key_t)key);
                }
            }
        }
    }

    assert(NULL != this_dtd_task);
    parsec_dtd_ordering_correctly(es, (parsec_task_t *)this_dtd_task, action_mask,
                                  dtd_release_dep_fct, &arg, handed);

#if defined(DISTRIBUTED)
    /* We perform this only for remote tasks that are being activated
     * from the comm engine. We remove the task from the hash table
     * for each flow a rank is concerned about.
     */
    if( parsec_dtd_task_is_remote(this_dtd_task) && !(action_mask & PARSEC_ACTION_COMPLETE_LOCAL_TASK)) {
        int flow_index, track_flow = 0;
        for( flow_index = 0; flow_index < tc->nb_flows; flow_index++ ) {
            if((action_mask & (1 << flow_index))) {
                if( !(track_flow & (1U << flow_index))) {
                    uint64_t key = (((uint64_t)this_task->locals[0].value << 32) | (1U << flow_index));
                    parsec_hash_table_lock_bucket(tp->task_hash_table, (parsec_key_t)key);
                    if( NULL != parsec_dtd_untrack_task(tp, key)) {
                        /* also releasing task */
                        parsec_dtd_remote_task_release(this_dtd_task);
                    }
                    track_flow |= (1 << flow_index); /* to make sure we are releasing the data only once */
                    parsec_hash_table_unlock_bucket(tp->task_hash_table, (parsec_key_t)key);
                }
            }
        }
    }
#else
    (void)deps;
#endif

    /* Scheduling tasks */
    if( action_mask & PARSEC_ACTION_RELEASE_LOCAL_DEPS ) {
        __parsec_schedule_vp(es, arg.ready_lists, 0);
    }

    PARSEC_PINS(es, RELEASE_DEPS_END, this_task);
    return 0;
}

/**
 * The release_deps of the DTD task classes: the successors are handed what the
 * task left in data_out. See parsec_dtd_release_deps_handing().
 */
static int
parsec_dtd_release_deps(parsec_execution_stream_t *es,
                        parsec_task_t *this_task,
                        uint32_t action_mask,
                        parsec_remote_deps_t *deps)
{
    return parsec_dtd_release_deps_handing(es, this_task, action_mask, deps, NULL);
}

/* **************************************************************************** */
/**
 * This function is called internally by PaRSEC once a task is done
 *
 * @param[in]   context
 *                  Execution unit
 * @param[in]   this_task
 *                  Pointer to DTD task we just completed
 * @return
 *              0
 *
 * @ingroup     DTD_INTERFACE_INTERNAL
 */
static parsec_hook_return_t
complete_hook_of_dtd(parsec_execution_stream_t *es,
                     parsec_task_t *this_task)
{
    /* Assuming we only call this function for local tasks */
    parsec_dtd_task_t *this_dtd_task = (parsec_dtd_task_t *)this_task;
    int action_mask = 0;
#if defined(PARSEC_DEBUG_NOISIER)
    static int32_t atomic_internal_counter = 0;
#endif  /* defined(PARSEC_DEBUG_NOISIER) */

    PARSEC_DEBUG_VERBOSE(parsec_dtd_dump_traversal_info, parsec_dtd_debug_output,
                         "------------------------------------------------\n"
                         "execution done of task: %s \t %" PRIu64 "\n"
                                                                  "task done %u rank --> %d\n",
                         this_task->task_class->name,
                         this_dtd_task->ht_item.key,
                         parsec_atomic_fetch_inc_int32(&atomic_internal_counter) + 1,
                         this_task->taskpool->context->my_rank);

#if defined(PARSEC_PROF_GRAPHER)
    parsec_prof_grapher_task(this_task, es->th_id, es->virtual_process->vp_id,
                             this_task->task_class->key_functions->key_hash(this_task->task_class->make_key( this_task->taskpool, this_task->locals ), NULL));
#endif /* defined(PARSEC_PROF_GRAPHER) */

    /* constructing action_mask for all flows of local task */
    int current_dep;
    for( current_dep = 0; current_dep < this_dtd_task->super.task_class->nb_flows; current_dep++ ) {
        action_mask |= (1 << current_dep);

    }

    this_task->task_class->release_deps(es, this_task, action_mask |
                                                       PARSEC_ACTION_RELEASE_LOCAL_DEPS |
                                                       PARSEC_ACTION_SEND_REMOTE_DEPS |
                                                       PARSEC_ACTION_SEND_INIT_REMOTE_DEPS |
                                                       PARSEC_ACTION_RELEASE_REMOTE_DEPS |
                                                       PARSEC_ACTION_COMPLETE_LOCAL_TASK,
                                        NULL);

    return PARSEC_HOOK_RETURN_DONE;
}

parsec_hook_return_t
parsec_dtd_release_local_task(parsec_dtd_task_t *this_task)
{
    parsec_object_t *object = (parsec_object_t *)this_task;
    assert(this_task->super.super.super.obj_reference_count > 1);
    if( parsec_dtd_drop_reference(object) ) {
        int current_flow;
        for( current_flow = 0; current_flow < this_task->super.task_class->nb_flows; current_flow++ ) {
            parsec_dtd_tile_t *tile = (FLOW_OF(this_task, current_flow))->tile;
            if( tile == NULL) continue;
            assert(NULL != this_task->super.data[current_flow].data_in);
            if( !((FLOW_OF(this_task, current_flow))->op_type & PARSEC_DONT_TRACK)) {
                if( !((FLOW_OF(this_task, current_flow))->flags & DATA_RELEASED)) {
                    (FLOW_OF(this_task, current_flow))->flags |= DATA_RELEASED;
                    parsec_dtd_release_data_copy(this_task->super.data[current_flow].data_in);
                }
                if( (FLOW_OF(this_task, current_flow))->flags & DATA_OUT_HELD ) {
                    (FLOW_OF(this_task, current_flow))->flags &= ~DATA_OUT_HELD;
                    parsec_dtd_release_data_copy(this_task->super.data[current_flow].data_out);
                }
            }
            /* The task is done with the tile, and with its copy, released above:
             * the copy goes before the tile, which may take the data with it. */
            parsec_dtd_tile_release(tile);
        }
        assert(this_task->super.super.super.obj_reference_count == 1);
        parsec_thread_mempool_free(this_task->mempool_owner, this_task);
    }
    return PARSEC_HOOK_RETURN_DONE;
}

/* Function to push back tasks in their mempool once the execution are done */
parsec_hook_return_t
parsec_release_dtd_task_to_mempool(parsec_execution_stream_t *es,
                                   parsec_task_t *this_task)
{
    parsec_taskpool_t *tp = this_task->taskpool;

    if( NULL != ((parsec_dtd_task_t *)this_task)->graph ) {
        /* A recorded task stays with its graph, ready for the next launch.
         * The graph is told first, so that a waiter released by the
         * termination detector never sees the launch as still running. */
        parsec_dtd_graph_release_data((parsec_dtd_task_t *)this_task);
        parsec_dtd_graph_task_done((parsec_dtd_task_t *)this_task);
        tp->tdm.module->taskpool_addto_nb_tasks(tp, -1);
        return PARSEC_HOOK_RETURN_DONE;
    }

    /*
     * Return the task to its task-class mempool before decrementing the
     * termination detector. Otherwise a waiter can observe the taskpool as
     * terminated and destroy the task-class mempools while this release path is
     * still using them.
     */
    parsec_hook_return_t rc = parsec_dtd_release_local_task( (parsec_dtd_task_t *)this_task );
    parsec_taskpool_nb_tasks_done(es, tp);
    return rc;
}

void
parsec_dtd_remote_task_retain(parsec_dtd_task_t *this_task)
{
    parsec_object_t *object = (parsec_object_t *)this_task;
    int32_t orc = parsec_atomic_fetch_inc_int32(&object->obj_reference_count);
    if(1 == orc)
        parsec_taskpool_update_runtime_nbtask(this_task->super.taskpool, 1);
}

void
parsec_dtd_remote_task_release(parsec_dtd_task_t *this_task)
{
    parsec_object_t *object = (parsec_object_t *)this_task;
    assert(object->obj_reference_count > 1);
    if( parsec_dtd_drop_reference(object) ) {
        int current_flow;
        for( current_flow = 0; current_flow < this_task->super.task_class->nb_flows; current_flow++ ) {
            if( !((FLOW_OF(this_task, current_flow))->op_type & PARSEC_DONT_TRACK)) {
                if( NULL != this_task->super.data[current_flow].data_out ) {
                    parsec_dtd_release_data_copy(this_task->super.data[current_flow].data_out);
                }
            }
        }
        assert(this_task->super.super.super.obj_reference_count == 1);
        parsec_taskpool_t *tp = this_task->super.taskpool;
        parsec_thread_mempool_free(this_task->mempool_owner, this_task);
        parsec_taskpool_update_runtime_nbtask(tp, -1);
    }
    assert(object->obj_reference_count >= 1);
}

/* Prepare_input function */
int
data_lookup_of_dtd_task(parsec_execution_stream_t *es,
                        parsec_task_t *this_task)
{
    (void)es;

    int current_dep, op_type_on_current_flow;
    parsec_dtd_task_t *current_task = (parsec_dtd_task_t *)this_task;

    if( NULL != current_task->graph ) {
        parsec_dtd_graph_task_started(current_task);
    }

    for( current_dep = 0; current_dep < current_task->super.task_class->nb_flows; current_dep++ ) {
        parsec_data_copy_t *copy;
        op_type_on_current_flow = ((FLOW_OF(current_task, current_dep))->op_type & PARSEC_GET_OP_TYPE);

        copy = current_task->super.data[current_dep].data_in;

        if( NULL == copy ) {
            continue;
        }
        if( PARSEC_DATA_CREATE_ON_DEMAND == copy->device_private ) {
            parsec_arena_datatype_t *adt;
            int16_t arena_index = (FLOW_OF(current_task, current_dep))->arena_index;
            adt = parsec_dtd_get_arena_datatype(this_task->taskpool->context, arena_index);
            if( NULL == adt ) {
                parsec_fatal("DTD task input flow %d requires arena datatype id %d for on-demand allocation, "
                             "but this arena datatype is not registered in the context\n",
                             current_dep, arena_index);
            }
            parsec_arena_allocate_device_private(copy, adt->arena, 1, 0, adt->opaque_dtt);
        }

        /* An exclusive writer waits for the readers to be gone. ATOMIC_WRITE runs alongside the
         * other users of the copy, and holds a reader itself: it never waits for an empty count. */
        if( PARSEC_OUTPUT == op_type_on_current_flow ||
            PARSEC_INOUT == op_type_on_current_flow ) {
            /* The readers that precede the writer on this data are counted on the
             * tile, which is DTD's, and not on the copy: a copy changes with the
             * device that last wrote it, and its reader count belongs to whoever
             * manages that device. */
            parsec_dtd_tile_t *tile = (FLOW_OF(current_task, current_dep))->tile;
            if( (NULL != tile) && (parsec_dtd_tile_reader_count(tile) > 0) ) {
                return PARSEC_HOOK_RETURN_AGAIN;
            }
            /* The readers this writer waited for are gone, and some of them may have written: the tasks
             * of a PARSEC_ATOMIC_WRITE run are readers to the dependencies, and a run on the CPU writes
             * the host copy even when it was handed one on a device. The copy this task was handed when
             * it was inserted may then be behind. Copies of the same version are identical, so take the
             * highest version of the data it was handed (not the data of the tile, which a rank that does
             * not own it does not have: a received copy belongs to a data of its own). That is true of any
             * writer, a fence or a flush included. Behind readers that did not write, nothing is newer. */
            if( (NULL == current_task->super.data[current_dep].data_out) && (NULL != copy->original) ) {
                parsec_data_copy_t *latest = parsec_dtd_data_retain_latest_copy(copy->original);
                if( (NULL != latest) && (latest->version > copy->version) ) {
                    current_task->super.data[current_dep].data_in = latest;
                    parsec_dtd_release_data_copy(copy);
                    copy = latest;
                } else if( NULL != latest ) {
                    parsec_dtd_release_data_copy(latest);
                }
            }
            /* Whatever else reads the copy (a message in flight, a task body)
             * also keeps the writer out. That holds for a copy on a device as
             * much as for the host one: the engine pins the copy it sends, and
             * a writer handed that copy would overwrite it under the message.
             * The reader is given back by the device that manages the copy,
             * when it acts on the command the engine queued for it
             * (parsec_device_data_copy_unpin_reader), so this only reads the
             * count, and it drops once the message is done with the memory. */
            if( parsec_dtd_data_copy_reader_count(copy) > 0 ) {
                return PARSEC_HOOK_RETURN_AGAIN;
            }
            /* The engine does not always pin the copy this writer was handed:
             * it reads the value wherever it is readable, and when the device
             * gave up the memory of the copy before the message was activated
             * (an output whose completion runs later than the device's epilog)
             * that is the host mirror, which a writer on the host overwrites in
             * place. Wait for the readers of the mirror as well, or the message
             * is sent with what the writer put there. */
            if( NULL != copy->original ) {
                parsec_data_copy_t *mirror = copy->original->device_copies[0];
                if( (NULL != mirror) && (mirror != copy) &&
                    (parsec_dtd_data_copy_reader_count(mirror) > 0) ) {
                    return PARSEC_HOOK_RETURN_AGAIN;
                }
            }
        }
    }

    return PARSEC_HOOK_RETURN_DONE;
}

/* Prepare_output function */
int
output_data_of_dtd_task(parsec_execution_stream_t *es,
                        parsec_task_t *this_task)
{
    (void)es;

    int current_dep;
    parsec_dtd_task_t *current_task = (parsec_dtd_task_t *)this_task;

    for( current_dep = 0; current_dep < current_task->super.task_class->nb_flows; current_dep++ ) {
        /* The following check makes sure the behavior is correct when NULL is provided as input to a flow.
           Dependency tracking and building is completely ignored in flow = NULL case, and no expectation should exist.
        */
        if( NULL == current_task->super.data[current_dep].data_in &&
            NULL != current_task->super.data[current_dep].data_out ) {
            parsec_fatal("Please make sure you are not assigning data in data_out when data_in is provided as NULL.\n"
                         "No dependency tracking is performed for a flow when NULL is passed as as INPUT for that flow.\n");
        }
        /* A task that ran on a device has left the copy it worked on in
         * data_out, and that is the one its successors have to be handed: it
         * holds the value, and the version, that the task produced. A task that
         * stayed on the host worked on its input. */
        if( (NULL != current_task->super.data[current_dep].data_in) &&
            ((NULL == current_task->super.data[current_dep].data_out) ||
             (PARSEC_INPUT == ((FLOW_OF(current_task, current_dep))->op_type & PARSEC_GET_OP_TYPE))) ) {
            /* A flow only read leaves the data as it came: what the device staged is
             * transient, and the successors of a reader get what the reader got. */
            current_task->super.data[current_dep].data_out = current_task->super.data[current_dep].data_in;
        }
        /* A task that stayed on the host and wrote the data made a new version of
         * it, which is what the next task, here or on another rank, is handed. The
         * ones that ran on a device left the copy they worked on with the version
         * the device gave it. The tasks that only order the others wrote nothing: a
         * new version would have the devices load the same data again. */
        parsec_dtd_flow_info_t *flow = FLOW_OF(current_task, current_dep);
        parsec_data_copy_t *written = current_task->super.data[current_dep].data_out;
        if( (NULL != written) && (written == current_task->super.data[current_dep].data_in) &&
            (0 == written->device_index) &&
            !parsec_dtd_is_ordering_only((const parsec_dtd_task_class_t *)current_task->super.task_class) &&
            ((PARSEC_INOUT == (flow->op_type & PARSEC_GET_OP_TYPE)) ||
             (PARSEC_OUTPUT == (flow->op_type & PARSEC_GET_OP_TYPE))) ) {
            written->version++;
        }
    }

#if defined(PARSEC_HAVE_DEV_CUDA_SUPPORT) || defined(PARSEC_HAVE_DEV_HIP_SUPPORT) || defined(PARSEC_HAVE_DEV_LEVEL_ZERO_SUPPORT)
    if( PARSEC_DTD_FLUSH_TC_ID == this_task->task_class->task_class_id ) {
        parsec_dtd_tile_t *tile = FLOW_OF(current_task, 0)->tile;
        if( tile->rank == current_task->rank && NULL != tile->data_copy &&
            tile->data_copy->original->has_user_device_copy ) {
            parsec_device_flush_user_copies(es, this_task->taskpool, tile->data_copy);
        }
    }
#endif
    return PARSEC_HOOK_RETURN_DONE;
}

static int datatype_lookup_of_dtd_task(parsec_execution_stream_t *es,
                                       const parsec_task_t *this_task,
                                       const parsec_task_t *parent_task,
                                       uint32_t *flow_mask, parsec_dep_data_description_t *data)
{
    parsec_arena_datatype_t *adt;
    (void)es; (void)parent_task;
    data->wire.forward.count = data->wire.layout.count = 1;
    data->wire.forward.displ = data->wire.layout.displ = 0;
    data->data_future = NULL;
    data->local.arena = NULL;
    data->local.from.datatype = data->local.to.datatype = PARSEC_DATATYPE_NULL;
    data->local.from.count = data->local.to.count = data->local.from.displ = data->local.to.displ = 0;

    int i;
    for( i = 0; i < this_task->task_class->nb_flows; i++ ) {
        if((*flow_mask) & (1U << i)) {
            int16_t arena_index = (FLOW_OF(((parsec_dtd_task_t *)this_task), i))->arena_index;
            adt = parsec_dtd_get_arena_datatype(this_task->taskpool->context, arena_index);
            if( NULL == adt ) {
                parsec_fatal("DTD task flow %d requires arena datatype id %d for distributed dependency metadata, "
                             "but this arena datatype is not registered in the context\n",
                             i, arena_index);
            }
            data->wire.arena = adt->arena;
            data->wire.forward.datatype = data->wire.layout.datatype = adt->opaque_dtt;
            (*flow_mask) &= ~(1U << i);
            return PARSEC_HOOK_RETURN_NEXT;
        }
    }

    data->wire.arena = NULL;
    data->data = NULL;
    data->wire.forward.datatype = data->wire.layout.datatype = PARSEC_DATATYPE_NULL;
    data->wire.forward.count = data->wire.layout.count = 0;
    data->wire.forward.displ = data->wire.layout.displ = 0;

    (*flow_mask) = 0;           /* nothing left */

    return PARSEC_HOOK_RETURN_DONE;
}

parsec_dtd_task_class_t *
parsec_dtd_create_task_classv(const char *name,
                              int nb_params,
                              const parsec_dtd_param_t *params)
{
    if( nb_params < 0 || nb_params > PARSEC_DTD_MAX_PARAMS ) {
        parsec_fatal("DTD task class '%s' has invalid parameter count %d: max is %d\n",
                     name, nb_params, PARSEC_DTD_MAX_PARAMS);
    }

    parsec_dtd_task_class_t *dtd_tc = (parsec_dtd_task_class_t *)calloc(1, sizeof(parsec_dtd_task_class_t));
    parsec_task_class_t *tc = (parsec_task_class_t *)dtd_tc;
    size_t total_size_of_param = 0;
    int flow_count = 0;

    dtd_tc->dep_datatype_index = 0;
    dtd_tc->dep_in_index = 0;
    dtd_tc->dep_out_index = 0;
    dtd_tc->count_of_params = nb_params;
    if(nb_params > 0) {
        dtd_tc->params = (parsec_dtd_param_t *)malloc(nb_params * sizeof(parsec_dtd_param_t));
        memcpy(dtd_tc->params, params, nb_params * sizeof(parsec_dtd_param_t));
    } else {
        dtd_tc->params = NULL;
    }
    for(int i = 0; i < nb_params; i++) {
        if( params[i].size == PASSED_BY_REF ) {
            if( !parsec_dtd_access_is_flow(params[i].op) ) {
                parsec_fatal("DTD task class '%s' passes parameter %d by reference with access type 0x%x, which "
                             "does not name a data flow. Use PARSEC_INPUT, PARSEC_OUTPUT, PARSEC_INOUT or "
                             "PARSEC_ATOMIC_WRITE, and give exactly one of them: they are values of a single "
                             "field rather than combinable bits.\n", name, i, params[i].op & PARSEC_GET_OP_TYPE);
            }
            flow_count++;
        } else {
            total_size_of_param = parsec_dtd_value_slot_start(total_size_of_param) + params[i].size;
        }
    }
    total_size_of_param = parsec_dtd_value_slot_start(total_size_of_param);
    int action_mask_flow_bits = 0;
    while( (action_mask_flow_bits < (int)(sizeof(uint32_t) * CHAR_BIT)) &&
           (((uint32_t)1 << action_mask_flow_bits) < PARSEC_ACTION_RELEASE_LOCAL_DEPS) ) {
        action_mask_flow_bits++;
    }
    int max_flows = (MAX_PARAM_COUNT < action_mask_flow_bits) ? MAX_PARAM_COUNT : action_mask_flow_bits;
    if( flow_count > max_flows ) {
        parsec_fatal("DTD task class '%s' has too many data flows: %d, max is %d\n",
                     name, flow_count, max_flows);
    }
    dtd_tc->ref_count = 1;
    dtd_tc->value_block_size = total_size_of_param;

    /*
     To bypass const in function structure.
     Getting address of the const members in local mutable pointers.
     */
    const char **name_not_const = (const char **)&(tc->name);
    parsec_symbol_t **task_params = (parsec_symbol_t **)&tc->params;
    parsec_symbol_t **locals = (parsec_symbol_t **)&tc->locals;
    parsec_expr_t **priority = (parsec_expr_t **)&tc->priority;
    __parsec_chore_t **incarnations = (__parsec_chore_t **)&(tc->incarnations);

    *name_not_const = name;
    tc->task_class_type = PARSEC_TASK_CLASS_TYPE_DTD;
    tc->task_class_id = UINT8_MAX;
    tc->nb_flows = flow_count;
    /* set to one so that prof_grapher prints the task id properly */
    tc->nb_parameters = 1;
    tc->nb_locals = 1;
    task_params[0] = &symb_dtd_taskid;
    locals[0] = &symb_dtd_taskid;
    tc->data_affinity = NULL;
    tc->initial_data = NULL;
    tc->final_data = (parsec_data_ref_fn_t *)NULL;
    *priority = NULL;
    tc->flags = 0x0 | PARSEC_HAS_IN_IN_DEPENDENCIES | PARSEC_USE_DEPS_MASK;
    tc->dependencies_goal = 0;
    tc->make_key = DTD_make_key_identity;
    tc->task_snprintf = parsec_dtd_task_snprintf;
    tc->key_functions = &DTD_key_fns;
    tc->fini = NULL;
    tc->incarnations = *incarnations = (__parsec_chore_t *)calloc(PARSEC_DEV_MAX_NB_TYPE+1, sizeof(__parsec_chore_t));
    (*incarnations)[0].type = PARSEC_DEV_NONE;
    (*incarnations)[0].flags = PARSEC_CHORE_FLAG_NONE;
    tc->find_deps = NULL;
    tc->iterate_successors = parsec_dtd_iterate_successors;
    tc->iterate_predecessors = NULL;
    tc->release_deps = parsec_dtd_release_deps;
    tc->prepare_input = data_lookup_of_dtd_task;
    tc->prepare_output = output_data_of_dtd_task;
    tc->get_datatype = datatype_lookup_of_dtd_task;
    tc->complete_execution = complete_hook_of_dtd;
    tc->release_task = parsec_release_dtd_task_to_mempool;

    int initialized_flows = 0;
    for(int i = 0; i < nb_params; i++) {
        if( params[i].size == PASSED_BY_REF ) {
            parsec_dtd_set_flow_in_task_class(tc, params[i].op, initialized_flows);
            initialized_flows++;
        }
    }
    assert(initialized_flows == flow_count);

    return dtd_tc;
}

/**
 * This function creates and initializes members of master-structure
 * representing each task-class
 *
 * This creates the DTD task-class metadata from the parameters passed to
 * this function. The task mempools are constructed once the taskpool context
 * is known, because the local task layout includes communicator-sized rank
 * tracking bitmaps.
 *
 * @param[in,out]   dtd_tp
 *                      The DTD taskpool
 * @param[in]       name
 *                      The name of the task class the master-structure
 *                      will represent
 * @param[in]       ...
 *                      Variadic argument list ending with PARSEC_DTD_ARG_END,
 *                      arguments before the end marker are read in pairs,
 *                      first element of the pair is the size or PARSEC_PASSED_BY_REF;
 *                      second element of the pair is a mask of type, access type
 *                      and affinity.
 * @return
 *                  The master-structure
 *
 * @ingroup         DTD_INTERFACE_INTERNAL
 */
parsec_task_class_t *
parsec_dtd_create_task_class(parsec_taskpool_t *tp,
                              const char *name,
                              ...)
{
    parsec_dtd_param_t params[PARSEC_DTD_MAX_PARAMS];
    int nb_params = 0;
    parsec_dtd_task_class_t *dtd_tc = NULL;
    va_list args;

    if( PARSEC_TASKPOOL_TYPE_DTD != tp->taskpool_type ) {
        parsec_warning("Calling parsec_dtd_create_task_class on a taskpool that is not DTD\n");
        return NULL;
    }

    /* We parse arguments a first time (mostly skipping the tile),
     * to compute how the task needs to be created */
    int arg_size, tile_op_type;
    va_start(args, name);
    while( PARSEC_DTD_ARG_END != (arg_size = va_arg(args, int))) {
        tile_op_type = va_arg(args, int);
        if( nb_params >= PARSEC_DTD_MAX_PARAMS ) {
            parsec_fatal("DTD task class '%s' has too many parameters: max is %d\n",
                         name, PARSEC_DTD_MAX_PARAMS);
        }
        params[nb_params].profile_info = NULL;
        if( tile_op_type & PARSEC_PROFILE_INFO ) {
            if( PARSEC_VALUE != (tile_op_type & PARSEC_GET_OP_TYPE) ) {
                parsec_fatal("Argument %d of DTD task '%s' is a profile info but not a PARSEC_VALUE. Only PARSEC_VALUEs can be saved as PROFILE INFOs.\n",
                             nb_params+1, name);
            }
            params[nb_params].profile_info = va_arg(args, char *); /* We need to parse it every time to move the va_arg pointer */
        }
        params[nb_params].op = tile_op_type;
        params[nb_params].size = arg_size;
        nb_params++;
    }
    va_end(args);

    dtd_tc = parsec_dtd_create_task_classv(name, nb_params, params);
    if( NULL != tp->context ) {
        parsec_dtd_task_class_ensure_layout((parsec_dtd_taskpool_t *)tp, dtd_tc);
    }

    return &dtd_tc->super;
}

void
parsec_dtd_destroy_template( const parsec_task_class_t *tc )
{
    parsec_dtd_task_class_t *dtd_tc = (parsec_dtd_task_class_t *)tc;
    int j, k;

    /* As we fill the flows and then deps in sequential order, we can bail out at the first NULL */
    for (j = 0; j < tc->nb_flows; j++) {
        if( NULL == tc->in[j] ) break;
        for(k = 0; k < MAX_DEP_IN_COUNT; k++) {
            if ( NULL == tc->in[j]->dep_in[k] ) break;
            free((void*)tc->in[j]->dep_in[k]);
        }
        for(k = 0; k < MAX_DEP_OUT_COUNT; k++) {
            if ( NULL == tc->in[j]->dep_out[k] ) break;
            free((void*)tc->in[j]->dep_out[k]);
        }
        free((void*)tc->in[j]);
    }
    if( parsec_dtd_task_class_has_mempools(dtd_tc) ) {
        parsec_mempool_destruct(&dtd_tc->local_task_mempool);
        parsec_mempool_destruct(&dtd_tc->remote_task_mempool);
    }
    free((void*)tc);
}

static parsec_hook_return_t parsec_dtd_gpu_task_submit(parsec_execution_stream_t *es, parsec_task_t *this_task)
{
    (void) es;

#if defined(PARSEC_HAVE_DEV_CUDA_SUPPORT) || defined(PARSEC_HAVE_DEV_HIP_SUPPORT) || defined(PARSEC_HAVE_DEV_LEVEL_ZERO_SUPPORT)
    parsec_dtd_task_t *dtd_task = (parsec_dtd_task_t *)this_task;
    parsec_dtd_task_class_t *dtd_tc = (parsec_dtd_task_class_t*)this_task->task_class;
    parsec_gpu_task_t *gpu_task = (parsec_gpu_task_t*)PARSEC_OBJ_NEW(parsec_gpu_dsl_task_t);
    gpu_task->ec = (parsec_task_t *) this_task;
    gpu_task->submit = dtd_tc->gpu_func_ptr;
    gpu_task->task_type = PARSEC_GPU_TASK_TYPE_KERNEL;
    gpu_task->pushout = 0;
    gpu_task->nb_flows = dtd_tc->super.nb_flows;  /* inherit the flows from the task class */
    for(int i = 0; i < dtd_tc->super.nb_flows; i++) {
        parsec_dtd_flow_info_t *flow = FLOW_OF(dtd_task, i);
        if(flow->op_type & PARSEC_PUSHOUT)
            gpu_task->pushout |= 1<<i;
        gpu_task->flow_info[i].flow = dtd_tc->super.in[i];
        gpu_task->flow_info[i].flow_span = this_task->data[i].data_in->original->span;
    }

    parsec_device_module_t *device = this_task->selected_device;
    assert(NULL != device);
    /* We already know the device is a GPU device from the test above */
    gpu_task->stage_in  = parsec_default_gpu_stage_in;
    gpu_task->stage_out = parsec_default_gpu_stage_out;
    return device->kernel_scheduler(device, es, gpu_task);
#else
    parsec_warning("DTD: Selected best device is a GPU, but no GPU is supported at compile time. Falling back to CPU");
    (void)this_task;
    return PARSEC_HOOK_RETURN_NEXT;
#endif
}

static parsec_hook_return_t parsec_dtd_cpu_task_submit(parsec_execution_stream_t *es, parsec_task_t *this_task)
{
    parsec_dtd_task_t *dtd_task = (parsec_dtd_task_t *)this_task;
    parsec_dtd_task_class_t *dtd_tc = (parsec_dtd_task_class_t*)this_task->task_class;

    /* The tasks that only order the others touch no data: no version bump, no ownership change */
    if( parsec_dtd_is_ordering_only(dtd_tc) ) {
        return dtd_tc->cpu_func_ptr(es, this_task);
    }

    for(int i = 0; i < dtd_tc->super.nb_flows; i++) {
        if(NULL == this_task->data[i].data_in)
            continue;
        parsec_dtd_flow_info_t *flow = FLOW_OF(dtd_task, i);
        if( PARSEC_ATOMIC_WRITE == (flow->op_type & PARSEC_GET_OP_TYPE) ) {
            parsec_dtd_atomic_write_cpu_update(this_task->data[i].data_in);
            continue;
        }
        if(  PARSEC_INOUT == (flow->op_type & PARSEC_GET_OP_TYPE) ||
             PARSEC_OUTPUT == (flow->op_type & PARSEC_GET_OP_TYPE)) {
            int8_t data_owner_dev = this_task->data[i].data_in->original->owner_device;
            assert(data_owner_dev < parsec_mca_device_enabled());
            if( data_owner_dev >= 0 && parsec_mca_device_is_gpu(data_owner_dev) ) {
                uint8_t access = 0;
                if( PARSEC_INOUT == (flow->op_type & PARSEC_GET_OP_TYPE) )
                    access = PARSEC_FLOW_ACCESS_RW;
                else
                    access = PARSEC_FLOW_ACCESS_WRITE;
                parsec_data_transfer_ownership_to_copy(this_task->data[i].data_in->original, 0, access);
            }
        }
    }
    return dtd_tc->cpu_func_ptr(es, this_task);
}

static inline int
parsec_dtd_concrete_device_type(int device_type)
{
    return device_type & PARSEC_DEV_ANY_TYPE;
}

static inline int
parsec_dtd_is_exact_chore_device_type(int device_type)
{
    int concrete_type = parsec_dtd_concrete_device_type(device_type);

    return (0 != concrete_type) && (0 == (concrete_type & (concrete_type - 1)));
}

int
parsec_dtd_taskpool_supports_device_type(parsec_taskpool_t *tp,
                                         int device_type,
                                         int require_exact)
{
    int concrete_type = parsec_dtd_concrete_device_type(device_type);

    if( (0 == concrete_type) ||
        (require_exact && !parsec_dtd_is_exact_chore_device_type(device_type)) ) {
        return 0;
    }

    for( uint32_t i = 0; i < parsec_nb_devices; i++ ) {
        parsec_device_module_t *device = parsec_mca_device_get(i);

        if( NULL == device ) {
            continue;
        }
        if( !(tp->devices_index_mask & (1 << device->device_index)) ) {
            continue;
        }
        if( device->type & concrete_type ) {
            return 1;
        }
    }
    return 0;
}

int parsec_dtd_task_class_add_chore(parsec_taskpool_t *tp,
                                    parsec_task_class_t *tc,
                                    int device_type,
                                    void *function)
{
    int i;

    if( tc->task_class_type != PARSEC_TASK_CLASS_TYPE_DTD ) {
        parsec_warning("Called parsec_dtd_task_class_add_chore on a non-DTD task class '%s'\n",
                       tc->name);
        return PARSEC_ERR_BAD_PARAM;
    }
    if( !parsec_dtd_is_exact_chore_device_type(device_type) ) {
        parsec_warning("DTD task class '%s' cannot add a chore for device mask %#x; "
                       "chores must use exactly one concrete CPU/GPU device type\n",
                       (NULL == tc->name) ? "<unnamed>" : tc->name, device_type);
        return PARSEC_ERR_BAD_PARAM;
    }
    if( !parsec_dtd_taskpool_supports_device_type(tp, device_type, 1) ) {
        parsec_warning("DTD task class '%s' cannot add a chore for unsupported device type %#x\n",
                       (NULL == tc->name) ? "<unnamed>" : tc->name, device_type);
        return PARSEC_ERR_NOT_SUPPORTED;
    }

    parsec_dtd_taskpool_t *dtd_tp = (parsec_dtd_taskpool_t*)tp;
    parsec_dtd_task_class_t *dtd_tc = (parsec_dtd_task_class_t*)tc;
    if( NULL != tp->context ) {
        parsec_dtd_task_class_ensure_layout(dtd_tp, dtd_tc);
    }

    /* We assume that incarnations is big enough, because it has been pre-allocated
     * with PARSEC_DEV_MAX_NB_TYPE+1 chores, as this is a DTD task class */
    __parsec_chore_t *incarnations = (__parsec_chore_t *)dtd_tc->super.incarnations;
    for(i = 0; i < PARSEC_DEV_MAX_NB_TYPE && incarnations[i].type != PARSEC_DEV_NONE; i++) {
        if( (incarnations[i].type & PARSEC_DEV_ANY_TYPE) & (device_type & PARSEC_DEV_ANY_TYPE) ) {
            parsec_warning("A chore for this device type has already been added to task class '%s'\n",
                           tc->name);
            return PARSEC_ERROR;
        }
    }
    if(i == PARSEC_DEV_MAX_NB_TYPE) {
        parsec_warning("Number of device type exceeded: not enough memory in task class '%s' to add another chore\n",
                       tc->name);
        return PARSEC_ERR_OUT_OF_RESOURCE;
    }

    incarnations[i].type = device_type;
    incarnations[i].flags = PARSEC_CHORE_FLAG_NONE;
    incarnations[i].evaluate = parsec_dtd_atomic_write_evaluate_chore;
    if( PARSEC_DEV_IS_GPU(device_type) ) {
        incarnations[i].hook = parsec_dtd_gpu_task_submit;
        dtd_tc->gpu_func_ptr = (parsec_advance_task_function_t)function;
    }
    else {
        dtd_tc->cpu_func_ptr = function;
        incarnations[i].hook = parsec_dtd_cpu_task_submit;
    }
    if (i + 1 < PARSEC_DEV_MAX_NB_TYPE) {
        incarnations[i+1].type = PARSEC_DEV_NONE;
        incarnations[i+1].flags = PARSEC_CHORE_FLAG_NONE;
        incarnations[i+1].hook = NULL;
    }

    if( dtd_tc->super.task_class_id == UINT8_MAX ) {
        /* If this is the first time we create a chore for this task, we need to insert it, otherwise we shouldn't insert it again */
        parsec_dtd_insert_task_class(dtd_tp, (parsec_dtd_task_class_t*)dtd_tc);
    }

    return PARSEC_SUCCESS;
}

static void
parsec_dtd_remove_task_class_if_cached(parsec_dtd_taskpool_t *dtd_tp,
                                       parsec_task_class_t *tc,
                                       uintptr_t function_key)
{
    uint64_t fkey = parsec_dtd_task_class_cache_key(function_key, tc->nb_flows);
    dtd_hash_table_pointer_item_t *item = parsec_dtd_find_task_class_internal(dtd_tp, fkey);

    if( (NULL != item) && (item->value == tc) ) {
        parsec_dtd_remove_task_class(dtd_tp, fkey);
        parsec_mempool_free(dtd_tp->hash_table_bucket_mempool, item);
    }
}

static void
parsec_dtd_destroy_task_class(parsec_dtd_taskpool_t *dtd_tp, parsec_task_class_t *tc)
{
    parsec_dtd_task_class_t *dtd_tc = (parsec_dtd_task_class_t *)tc;
    int j, k;

    /*
     * Explicit task classes can use the same function pointer and flow count as
     * a cached direct-insert class. Remove a cache entry only when it points back
     * to the task class being destroyed.
     */
    if( NULL != dtd_tc->cpu_func_ptr ) {
        parsec_dtd_remove_task_class_if_cached(dtd_tp, tc, (uintptr_t)dtd_tc->cpu_func_ptr);
    }
    if( NULL != dtd_tc->gpu_func_ptr ) {
        parsec_dtd_remove_task_class_if_cached(dtd_tp, tc, (uintptr_t)dtd_tc->gpu_func_ptr);
    }
    free((void*)tc->incarnations);

    /* As we fill the flows and then deps in sequential order, we can bail out at the first NULL */
    for( j = 0; j < tc->nb_flows; j++ ) {
        if( NULL == tc->in[j] ) break;
        for( k = 0; k < MAX_DEP_IN_COUNT; k++ ) {
            if( NULL == tc->in[j]->dep_in[k] ) break;
            free((void *)tc->in[j]->dep_in[k]);
        }
        for( k = 0; k < MAX_DEP_OUT_COUNT; k++ ) {
            if( NULL == tc->in[j]->dep_out[k] ) break;
            free((void *)tc->in[j]->dep_out[k]);
        }
        free((void *)tc->in[j]);
    }
    free(dtd_tc->params);
    if( parsec_dtd_task_class_has_mempools(dtd_tc) ) {
        parsec_mempool_destruct(&dtd_tc->local_task_mempool);
        parsec_mempool_destruct(&dtd_tc->remote_task_mempool);
    }
    /*
     * A task class is inserted in the taskpool, and gets a task_class_id, only
     * when its first chore is added. A class released before that (no chore
     * added, or the first add_chore failed) still has UINT8_MAX as its id and
     * no slot in task_classes_array to clear.
     */
    if( UINT8_MAX != dtd_tc->super.task_class_id ) {
        assert( &dtd_tc->super == dtd_tp->super.task_classes_array[dtd_tc->super.task_class_id] );
        dtd_tp->super.task_classes_array[dtd_tc->super.task_class_id] = NULL;
    }
    free((void *)tc);
}

void
parsec_dtd_task_class_release(parsec_taskpool_t *tp, parsec_task_class_t *tc)
{
    if( tc->task_class_type != PARSEC_TASK_CLASS_TYPE_DTD ) {
        parsec_warning("Called parsec_dtd_task_class_release on a non-DTD task class '%s'\n",
                       tc->name);
        return;
    }

    parsec_dtd_task_class_t *dtd_tc = (parsec_dtd_task_class_t*)tc;
    parsec_dtd_taskpool_t *dtd_tp = (parsec_dtd_taskpool_t*)tp;
    int32_t remaining = parsec_atomic_fetch_dec_int32(&dtd_tc->ref_count) - 1;
    if( 0 == remaining ) {
        parsec_dtd_destroy_task_class(dtd_tp, tc);
    }
}

/* **************************************************************************** */
/**
 * This function sets the flows in master-structure when the task class is
 * created. DTD supports parallel insertion only after task classes are fully
 * defined, so flow metadata must not be initialized lazily from task insertion.
 *
 * @param[in,out]   tc
 *                      Task class to update
 * @param[in]       tile_op_type
 *                      The operation type of the task on the flow
 *                      we are setting here
 * @param[in]       flow_index
 *                      The index of the flow we are setting
 *
 * @ingroup         DTD_INTERFACE_INTERNAL
 */
static void
parsec_dtd_set_flow_in_task_class(parsec_task_class_t *tc,
                                  int tile_op_type,
                                  int flow_index)
{
    int op_type = tile_op_type & PARSEC_GET_OP_TYPE;

    assert(flow_index >= 0 && flow_index < tc->nb_flows);
    parsec_flow_t *flow = (parsec_flow_t *)calloc(1, sizeof(parsec_flow_t));
    if( NULL == flow ) {
        parsec_fatal("DTD task class '%s' cannot allocate flow metadata\n",
                     (NULL == tc->name) ? "<unnamed>" : tc->name);
    }
    flow->name = "Random";
    flow->flow_index = flow_index;
    /*
     * In the generic PaRSEC model, a flow can encapsulate multiple deps and
     * flow_datatype_mask is the union of their dep_datatype_index bits. DTD
     * currently creates deps dynamically and uses one datatype index per flow:
     * parsec_dtd_ordering_correctly() sets dep_datatype_index to the parent
     * flow index. Pre-seed that DTD-specific one-bit mask here so task
     * insertion does not atomically OR the same stable bit while discovering
     * every edge.
     */
    flow->flow_datatype_mask = (parsec_dependency_t)(1U << flow_index);

    flow->flow_flags = (uint8_t)((op_type >> 18) & PARSEC_FLOW_ACCESS_MASK);
    if( PARSEC_ATOMIC_WRITE == op_type ) {
        /* The tasks of a run update the data in place: they need its previous content, so for the
         * devices it is a read-write access. */
        flow->flow_flags = PARSEC_FLOW_ACCESS_RW | PARSEC_FLOW_CONCURRENT_WRITE;
    }
    assert(0 != flow->flow_flags);

    parsec_flow_t **in = (parsec_flow_t **)&tc->in[flow_index];
    *in = flow;
    parsec_flow_t **out = (parsec_flow_t **)&tc->out[flow_index];
    *out = flow;
}

/* **************************************************************************** */
/**
 * This function sets the parent of a task
 *
 * This function is called by the descendant and the descendant here
 * puts itself as the descendant of the parent.
 *
 * @param[out]  parent_task
 *                  Task we are setting descendant for
 * @param[in]   parent_flow_index
 *                  Flow index of parent for which the
 *                  descendant is being set
 * @param[in]   desc_task
 *                  The descendant
 * @param[in]   desc_flow_index
 *                  Flow index of descendant
 * @ingroup     DTD_INTERFACE_INTERNAL
 */
void
parsec_dtd_set_parent(parsec_dtd_task_t *parent_task, uint8_t parent_flow_index,
                      parsec_dtd_task_t *desc_task, uint8_t desc_flow_index)
{
    parsec_dtd_dep_info_t *parent = PARENT_OF(desc_task, desc_flow_index);
    parent->task = parent_task;
    parent->flow_index = parent_flow_index;
}

/* **************************************************************************** */
/**
 * This function sets the descendant of a task
 *
 * This function is called by the descendant and the descendant here
 * puts itself as the descendant of the parent.
 *
 * @param[out]  parent_task
 *                  Task we are setting descendant for
 * @param[in]   parent_flow_index
 *                  Flow index of parent for which the
 *                  descendant is being set
 * @param[in]   desc_task
 *                  The descendant
 * @param[in]   desc_flow_index
 *                  Flow index of descendant
 * @ingroup     DTD_INTERFACE_INTERNAL
 */
void
parsec_dtd_set_descendant(parsec_dtd_task_t *parent_task, uint8_t parent_flow_index,
                          parsec_dtd_task_t *desc_task, uint8_t desc_flow_index,
                          int last_user_alive)
{
    parsec_dtd_taskpool_t *tp = (parsec_dtd_taskpool_t *)parent_task->super.taskpool;
    parsec_dtd_task_t *real_parent_task = (PARENT_OF(desc_task, desc_flow_index))->task;
    int real_parent_flow_index = (PARENT_OF(desc_task, desc_flow_index))->flow_index;

    parsec_dtd_dep_info_t *desc = DESC_OF(parent_task, parent_flow_index);
    desc->flow_index = desc_flow_index;
    parsec_mfence();
    desc->task = desc_task;

#if defined(DISTRIBUTED)
    /* only do if parent is remote and desc is local and parent has not been activated by remote node */
    if( parsec_dtd_task_is_remote(real_parent_task) && parsec_dtd_task_is_local(desc_task) &&
        last_user_alive == TASK_IS_ALIVE ) {
        parsec_dtd_flow_info_t *flow = FLOW_OF(real_parent_task, real_parent_flow_index);

        /* Marking we need the parent task */
        if( !(flow->flags & TASK_INSERTED)) {
            parsec_dtd_remote_task_retain(real_parent_task);
        }

        uint64_t key = (((uint64_t)real_parent_task->ht_item.key) << 32) | (1U << real_parent_flow_index);
        parsec_hash_table_lock_bucket(tp->task_hash_table, (parsec_key_t)key);
        parsec_remote_deps_t *dep = parsec_dtd_find_remote_dep(tp, key);
        if( NULL == dep ) {
            if( !(flow->flags & TASK_INSERTED)) {
                flow->flags |= TASK_INSERTED;
                parsec_dtd_track_task(tp, key, real_parent_task);
            }
        } else {
            if( !(flow->flags & TASK_INSERTED)) {
                /* dep->from is whoever handed us the data, which is the parent's
                 * rank only when it reached us directly: in a collective (which
                 * carries a destination set) it is the peer that forwarded it
                 * to us. */
                assert(dep->from == real_parent_task->rank || 0 != dep->msg.bcast_mask);
                flow->flags |= TASK_INSERTED;
                parsec_dtd_untrack_remote_dep(tp, key);
#if defined(PARSEC_PROF_TRACE)
                if( parsec_dtd_profile_verbose )
                    parsec_profiling_ts_trace_flags_info_fn(hashtable_trace_keyin, 0, tp->super.taskpool_id, NULL, NULL, 0);
#endif
                parsec_dtd_track_task(tp, key, real_parent_task);
                remote_dep_dequeue_delayed_dep_release(dep);
            }
        }

        parsec_hash_table_unlock_bucket(tp->task_hash_table, (parsec_key_t)key);
    }
#endif
}

/* **************************************************************************** */
/**
 * Create and initialize a dtd task
 *
 */
parsec_dtd_task_t *
parsec_dtd_create_and_initialize_task(parsec_dtd_taskpool_t *dtd_tp,
                                      parsec_task_class_t *tc,
                                      int rank)
{
    return parsec_dtd_create_task_with_id(dtd_tp, tc, rank, parsec_atomic_fetch_inc_int32(&dtd_tp->task_id));
}

parsec_dtd_task_t *
parsec_dtd_create_task_with_id(parsec_dtd_taskpool_t *dtd_tp, parsec_task_class_t *tc,
                               int rank, int32_t task_id)
{
    int i;
    parsec_dtd_task_t *this_task;
    assert(NULL != dtd_tp);
    assert(NULL != tc);

    parsec_mempool_t *dtd_task_mempool;
    /* Creating Task object */
    assert(parsec_dtd_task_class_has_mempools((parsec_dtd_task_class_t *)tc));
    if( dtd_tp->super.context->my_rank == rank ) {
        dtd_task_mempool = &((parsec_dtd_task_class_t *)tc)->local_task_mempool;
    } else {
        dtd_task_mempool = &((parsec_dtd_task_class_t *)tc)->remote_task_mempool;
    }
    parsec_execution_stream_t *es = parsec_my_execution_stream();
    assert(NULL != es);
    assert(es->th_id >= 0 && es->th_id < (int)dtd_task_mempool->nb_thread_mempools);
    /* These task-class mempools are sized by the number of execution streams in
     * the VP. Use the dense VP-local thread id; core_id is a hwloc binding id
     * and can be -1 or non-dense when binding does not mirror the VP layout.
     */
    this_task = (parsec_dtd_task_t *)parsec_thread_mempool_allocate(
            dtd_task_mempool->thread_mempools + es->th_id);

    assert(this_task->super.super.super.obj_reference_count == 1);

    this_task->orig_task = NULL;
    this_task->graph = NULL;
    this_task->graph_index = -1;
    this_task->super.taskpool = (parsec_taskpool_t *)dtd_tp;
    this_task->ht_item.key = (parsec_key_t)(uintptr_t)task_id;
    /* this is needed for grapher to work properly */
    this_task->super.locals[0].value = (int)(uintptr_t)this_task->ht_item.key;
    assert((uintptr_t)this_task->super.locals[0].value == (uintptr_t)this_task->ht_item.key);
    this_task->super.task_class = tc;
    /**
     * +1 to make sure the task cannot be completed by the potential predecessors,
     * before we are completely done with it here. As we have an atomic operation
     * in all cases, increasing the expected flows by one will have no impact on
     * the performance.
     * */
    this_task->flow_count = this_task->super.task_class->nb_flows + 1;
    this_task->rank = rank;
    this_task->atomic_write.run = 0;
    this_task->atomic_write.flow = 0;
    this_task->super.priority = 0;
    this_task->super.chore_mask = PARSEC_DEV_ANY_TYPE;

    int j;
    parsec_dtd_flow_info_t *flow;
    parsec_dtd_dep_info_t *desc;
    parsec_dtd_dep_info_t *parent;
    parsec_dtd_task_flow_t *task_flow;
    uint32_t *rank_sent_to_base = NULL;

    if( parsec_dtd_task_is_local(this_task) ) {
        parsec_dtd_task_class_t *dtd_tc = (parsec_dtd_task_class_t *)tc;
        rank_sent_to_base = (uint32_t *)((char *)this_task + dtd_tc->rank_sent_to_storage_offset);
    }
    for( i = 0; i < tc->nb_flows; i++ ) {
        task_flow = TASK_FLOW_OF(this_task, i);
        if( parsec_dtd_task_is_local(this_task)) {
            uint32_t *rank_sent_to = rank_sent_to_base + ((size_t)i * (size_t)((parsec_dtd_task_class_t *)tc)->rank_info_words);
            task_flow->rank_sent_to = rank_sent_to;
            for( j = 0; j < ((parsec_dtd_task_class_t *)tc)->rank_info_words; j++ ) {
                rank_sent_to[j] = 0;
            }
        } else {
            task_flow->rank_sent_to = NULL;
        }

        parent = &task_flow->parent;
        parent->flow_index = UINT8_MAX;
        parent->task = NULL;

        flow = &task_flow->flow;
        flow->arena_index = -1;
        flow->op_type = 0;
        flow->flags = 0;
        flow->tile = NULL;

        desc = &task_flow->desc;
        desc->flow_index = UINT8_MAX;
        desc->task = NULL;
    }

    return this_task;
}

/* **************************************************************************** */
/**
 * Function to set parameters of a dtd task
 *
 */
void
parsec_dtd_set_params_of_task(parsec_dtd_task_t *this_task, parsec_dtd_tile_t *tile,
                              int tile_op_type, int *flow_index, void **current_val,
                              parsec_dtd_task_param_t *current_param, int arg_size)
{
    if((tile_op_type & PARSEC_GET_OP_TYPE) == PARSEC_INPUT ||
       (tile_op_type & PARSEC_GET_OP_TYPE) == PARSEC_OUTPUT ||
       (tile_op_type & PARSEC_GET_OP_TYPE) == PARSEC_INOUT ||
       (tile_op_type & PARSEC_GET_OP_TYPE) == PARSEC_ATOMIC_WRITE ) {
        assert(PASSED_BY_REF == arg_size);
        this_task->super.data[*flow_index].data_in = NULL;
        this_task->super.data[*flow_index].data_out = NULL;
        this_task->super.data[*flow_index].source_repo_entry = NULL;
        this_task->super.data[*flow_index].source_repo = NULL;

        parsec_dtd_flow_info_t *flow = FLOW_OF(this_task, *flow_index);
        /* Saving tile pointer for each flow in a task. A local task uses the tile until it is
         * released, whatever happens to the tile in the meantime (a flush, which only drops the
         * reference of the owner): it holds it, see parsec_dtd_tile_release(). A remote task is
         * a placeholder that runs nothing here. */
        flow->tile = tile;
        if( (NULL != tile) && parsec_dtd_task_is_local(this_task) ) {
            parsec_dtd_tile_retain(tile);
        }
        flow->flags = 0;
        flow->arena_index = -1;
        flow->op_type = tile_op_type;

        *flow_index += 1;
    } else if((tile_op_type & PARSEC_GET_OP_TYPE) == PARSEC_REF ) {
        assert(NULL != tile);
        assert(0 < arg_size);
        *current_val = parsec_dtd_value_slot_cursor(*current_val);
        current_param->pointer_to_tile = (void *)tile;
        *current_val = ((char *)*current_val) + arg_size;
    } else if((tile_op_type & PARSEC_GET_OP_TYPE) == PARSEC_SCRATCH ) {
        assert(0 < arg_size);
        assert(parsec_dtd_task_is_local(this_task));
        *current_val = parsec_dtd_value_slot_cursor(*current_val);
        if( NULL == tile ) {
            current_param->pointer_to_tile = *current_val;
        } else {
            current_param->pointer_to_tile = (void *)tile;
        }
        *current_val = ((char *)*current_val) + arg_size;
    } else if((tile_op_type & PARSEC_GET_OP_TYPE) == PARSEC_VALUE ) {
        /* Once we get a value, we check the size,
         * and if the size is between 4 to 8 we treat
         * them as constant
         */
        assert(0 != arg_size);
        assert(parsec_dtd_task_is_local(this_task));
        *current_val = parsec_dtd_value_slot_cursor(*current_val);
        memcpy(*current_val, (void *)tile, arg_size);
        current_param->pointer_to_tile = *current_val;
        *current_val = ((char *)*current_val) + arg_size;
    }
}

/* **************************************************************************** */
/**
 * Body of fake task we insert before every INPUT task that reads
 * from memory or remote tasks that reads from local memory
 *
 * @param   context, this_task
 *
 * @ingroup DTD_INTERFACE_INTERNAL
 */
int
fake_first_out_body(parsec_execution_stream_t *es, parsec_task_t *this_task)
{
    (void)es;
    (void)this_task;
    return PARSEC_HOOK_RETURN_DONE;
}

void
parsec_dtd_insert_fake_first_out(parsec_taskpool_t *tp, parsec_dtd_tile_t *tile, int region_info)
{
    parsec_dtd_insert_task(tp, &fake_first_out_body, 0, PARSEC_DEV_CPU, "Fake_FIRST_OUT",
                           PASSED_BY_REF, tile,
                           PARSEC_INOUT | (region_info & PARSEC_GET_REGION_INFO) | PARSEC_AFFINITY,
                           PARSEC_DTD_ARG_END);
}

int
parsec_dtd_schedule_task_if_ready(int satisfied_flow, parsec_dtd_task_t *this_task)
{
    /* Building list of initial ready task */
    if( satisfied_flow == parsec_atomic_fetch_sub_int32(&this_task->flow_count, satisfied_flow)) {
        PARSEC_DEBUG_VERBOSE(parsec_dtd_dump_traversal_info, parsec_dtd_debug_output,
                             "------\ntask Ready: %s \t %lld\nTotal flow: %d  flow_count:"
                             "%d\n-----\n", this_task->super.task_class->name, this_task->ht_item.key,
                             this_task->super.task_class->nb_flows, this_task->flow_count);

        PARSEC_LIST_ITEM_SINGLETON(this_task);
        __parsec_schedule(parsec_my_execution_stream(), (parsec_task_t *)this_task, 0);
        return 1; /* Indicating local task was ready */
    }
    return 0;
}

/*
 * The insertion count of es for the window of dtd_tp, or NULL if es is not
 * one of the execution streams of the taskpool's context (a thread without
 * one, the communication thread, or a stream of another context).
 */
static inline parsec_dtd_stream_window_t *
parsec_dtd_stream_window(parsec_dtd_taskpool_t *dtd_tp, parsec_execution_stream_t *es)
{
    parsec_vp_t *vp;

    if( NULL == es || NULL == dtd_tp->stream_windows ) return NULL;
    vp = es->virtual_process;
    if( NULL == vp || vp->parsec_context != dtd_tp->super.context ||
        vp->vp_id < 0 || vp->vp_id >= dtd_tp->stream_windows_nb_vp ||
        es->th_id < 0 || es->th_id >= vp->nb_cores || es->th_id >= dtd_tp->stream_windows_stride ||
        vp->execution_streams[es->th_id] != es )
        return NULL;
    return &dtd_tp->stream_windows[vp->vp_id * dtd_tp->stream_windows_stride + es->th_id];
}

/*
 * Count a local insertion and say whether the inserting thread should stop
 * inserting and help execute tasks (parsec_execute_and_come_back()).
 *
 * The window starts at one task and doubles at each check until it reaches
 * its maximum (parsec_dtd_window_size, or the dtd_window_size key of the
 * taskpool); from then on every check asks the inserting thread
 * to help. Each execution stream counts its own insertions into a taskpool,
 * whatever it inserts into other taskpools in between, and checks the window
 * of that taskpool when its count is a multiple of task_window_size. Its count
 * lives in the taskpool, one cache line per stream, so that streams inserting
 * into the same taskpool (tasks inserting tasks) do not all write one shared
 * counter. A thread that is not a stream of the taskpool's context counts in
 * the taskpool, with an atomic increment. With one inserting thread the checks
 * come at the same insertions as with the per taskpool count this replaces:
 * 1, 2, 4, ... until the window is full, then once per window. The window is
 * always a power of two, so a count that wraps around moves no check.
 *
 * task_window_size only changes by the compare-and-swap below. A thread that
 * read an older value only checks early or late once; one that loses the
 * race does not double the window, which the next check does.
 */
int
parsec_dtd_record_local_task_inserted(parsec_dtd_taskpool_t *dtd_tp)
{
    parsec_dtd_stream_window_t *sw = parsec_dtd_stream_window(dtd_tp, parsec_my_execution_stream());
    int32_t w = parsec_atomic_load_int32(&dtd_tp->task_window_size);

    if( NULL != sw ) {
        if( 0 != (++sw->inserted % (uint32_t)w) ) return 0;
    } else {
        uint32_t n = (uint32_t)parsec_atomic_fetch_inc_int32(&dtd_tp->local_task_inserted) + 1;
        if( 0 != (n % (uint32_t)w) ) return 0;
    }
    if( w < parsec_dtd_taskpool_window_max(dtd_tp) ) {
        parsec_atomic_cas_int32(&dtd_tp->task_window_size, w, 2 * w);
        return 0;
    }
    return 1;
}

/* **************************************************************************** */
/**
 * Function to insert dtd task in PaRSEC
 *
 * In this function we track all the dependencies and create the DAG
 *
 */
void
parsec_insert_dtd_task(parsec_task_t *__this_task)
{
    if( PARSEC_TASKPOOL_TYPE_DTD != __this_task->taskpool->taskpool_type ) {
        parsec_fatal("Error! Taskpool is of incorrect type\n");
    }

    parsec_dtd_task_t *this_task = (parsec_dtd_task_t *)__this_task;
    const parsec_task_class_t *tc = this_task->super.task_class;
    parsec_dtd_taskpool_t *dtd_tp = (parsec_dtd_taskpool_t *)this_task->super.taskpool;

    int flow_index, satisfied_flow = 0, tile_op_type = 0, put_in_chain = 1;
    int should_block = 0;
    parsec_dtd_tile_t *tile = NULL;
    parsec_dtd_atomic_write_check_task(this_task);

    if( NULL != dtd_tp->graph_capture ) {
        /* Recording: keep the task, resolve nothing, schedule nothing. */
#if defined(PARSEC_PROF_TRACE)
        if( parsec_dtd_profile_verbose )
            parsec_profiling_ts_trace_flags_info_fn(insert_task_trace_keyout, 0, dtd_tp->super.taskpool_id, NULL, NULL, 0);
#endif
        parsec_dtd_graph_capture_task(dtd_tp, this_task);
        return;
    }

    /* Retaining every remote_task */
    if( parsec_dtd_task_is_remote(this_task)) {
        parsec_dtd_remote_task_retain(this_task);
    }

    /* In the next segment we resolve the dependencies of each flow */
    for( flow_index = 0, tile = NULL, tile_op_type = 0; flow_index < tc->nb_flows; flow_index++ ) {
        parsec_dtd_tile_user_t last_user, last_writer;
        tile = (FLOW_OF(this_task, flow_index))->tile;
        tile_op_type = (FLOW_OF(this_task, flow_index))->op_type;
        put_in_chain = 1;

        if( NULL == tile ) {
            satisfied_flow++;
            continue;
        }

        /* User has instructed us not to track this data */
        if( tile_op_type & PARSEC_DONT_TRACK ) {
            this_task->super.data[flow_index].data_in = tile->data_copy;
            satisfied_flow++;
            continue;
        }

        if( tile->arena_index == -1 ) {
            tile->arena_index = (tile_op_type & PARSEC_GET_REGION_INFO);
        }
        (FLOW_OF(this_task, flow_index))->arena_index = (tile_op_type & PARSEC_GET_REGION_INFO);

        /* This access may need an ATOMIC_WRITE fence in front of it */
        parsec_dtd_atomic_write_order(dtd_tp, this_task, tile, tile_op_type);

        /* Locking the last_user of the tile */
        parsec_dtd_last_user_lock(&(tile->last_user));

        READ_FROM_TILE(last_user, tile->last_user);
        READ_FROM_TILE(last_writer, tile->last_writer);

        if( NULL == last_user.task &&
            (this_task->rank != tile->rank ||
             (tile_op_type & PARSEC_GET_OP_TYPE) == PARSEC_INPUT ||
             (tile_op_type & PARSEC_GET_OP_TYPE) == PARSEC_ATOMIC_WRITE)) {
            parsec_dtd_last_user_unlock(&(tile->last_user));

            /* parentless */
            /* Create Fake output_task */
            parsec_dtd_insert_task(this_task->super.taskpool,
                                   &fake_first_out_body, 0, PARSEC_DEV_CPU,"Fake_FIRST_OUT",
                                   PASSED_BY_REF, tile,
                                            PARSEC_INOUT | (tile_op_type & PARSEC_GET_REGION_INFO) | PARSEC_AFFINITY,
                                   PARSEC_DTD_ARG_END);

            parsec_dtd_last_user_lock(&(tile->last_user));

            READ_FROM_TILE(last_user, tile->last_user);
            READ_FROM_TILE(last_writer, tile->last_writer);

            assert((last_user.task == NULL) || ((FLOW_OF(last_writer.task, last_writer.flow_index))->tile == tile));
        }

        /* Every fence is inserted: this access is now the last one on the tile */
        parsec_dtd_atomic_write_track(this_task, flow_index, tile, tile_op_type & PARSEC_GET_OP_TYPE);

        if( PARSEC_INOUT == (tile_op_type & PARSEC_GET_OP_TYPE) ||
            PARSEC_OUTPUT == (tile_op_type & PARSEC_GET_OP_TYPE)) {
#if defined(PARSEC_PROF_TRACE)
            this_task->super.prof_info.desc = NULL;
            this_task->super.prof_info.priority = this_task->super.priority;
            this_task->super.prof_info.data_id = tile->key;
            this_task->super.prof_info.task_class_id = tc->task_class_id;
#endif

            /* Setting the last_user info with info of this_task */
            tile->last_writer.task = this_task;
            tile->last_writer.flow_index = flow_index;
            tile->last_writer.op_type = tile_op_type;
            tile->last_writer.alive = TASK_IS_ALIVE;

            /* retaining every remote_write task */
            if( parsec_dtd_task_is_remote(this_task)) {
                parsec_dtd_remote_task_retain(this_task); /* for every write remote_task */
                if( NULL != last_writer.task ) {
                    if( parsec_dtd_task_is_local(last_writer.task)) {
                        parsec_dtd_remote_task_retain(
                                this_task); /* every time we have a remote_task as descendant of a local task */
                    }
                }
            }
        } else { /* considering everything else in INPUT */
            if( parsec_dtd_task_is_remote(this_task)) {
                if( NULL != last_writer.task ) {
                    if( parsec_dtd_task_is_remote(last_writer.task)) {
                        /* if both last writer and this task(read) is remote
                           we do not put them in the chain
                        */
                        put_in_chain = 0;
                    } else {
                        parsec_dtd_remote_task_retain(this_task);
                    }
                } else {
                    assert(0);
                }
            }
        }

        if( put_in_chain ) {
            /* Setting the last_user info with info of this_task */
            tile->last_user.task = this_task;
            tile->last_user.flow_index = flow_index;
            tile->last_user.op_type = tile_op_type;
            tile->last_user.alive = TASK_IS_ALIVE;
        }

        /* Unlocking the last_user of the tile */
        parsec_dtd_last_user_unlock(&(tile->last_user));

        /* TASK_IS_ALIVE indicates we have a parent */
        if( TASK_IS_ALIVE == last_user.alive ) {
            parsec_dtd_set_parent(last_writer.task, last_writer.flow_index,
                                  this_task, flow_index);

            if( put_in_chain ) {
                assert(NULL != last_user.task);
                parsec_dtd_set_descendant(last_user.task, last_user.flow_index,
                                          this_task, flow_index, last_user.alive);
            }

            /* Are we using the same data multiple times for the same task? */
            if( last_user.task == this_task ) {
                satisfied_flow += 1;
                this_task->super.data[flow_index].data_in = this_task->super.data[last_user.flow_index].data_in;
                /* We retain data for each flow of a task */
                if( this_task->super.data[last_user.flow_index].data_in != NULL) {
                    parsec_dtd_retain_data_copy(this_task->super.data[last_user.flow_index].data_in);
                }

                /* What if we have the same task using the same data in different flows
                 * with the corresponding  operation type on the data : R then W, we are
                 * doomed and this is to not get doomed
                 */
                if( parsec_dtd_task_is_local(this_task)) {
                    /* Checking if a task uses same data on different
                     * flows in the order W, R ...
                     * If yes, we MARK the later flow, as the last flow
                     * needs to release ownership and it is not released
                     * in the case where the last flow is a R.
                     */
                    if(((last_user.op_type & PARSEC_GET_OP_TYPE) == PARSEC_INOUT ||
                        (last_user.op_type & PARSEC_GET_OP_TYPE) == PARSEC_OUTPUT)
                       && ((tile_op_type & PARSEC_GET_OP_TYPE) == PARSEC_INPUT)) {
                        FLOW_OF(this_task, flow_index)->flags |= RELEASE_OWNERSHIP_SPECIAL;
                    } else if((last_user.op_type & PARSEC_GET_OP_TYPE) == PARSEC_INPUT &&
                              (tile_op_type & PARSEC_GET_OP_TYPE) == PARSEC_INPUT ) {
                        /* we unset flag for previous flow and set it for last one */
                        FLOW_OF(last_user.task, last_user.flow_index)->flags &= ~RELEASE_OWNERSHIP_SPECIAL;
                        FLOW_OF(this_task, flow_index)->flags |= RELEASE_OWNERSHIP_SPECIAL;
                    }

                    if(((tile_op_type & PARSEC_GET_OP_TYPE) == PARSEC_OUTPUT ||
                        (tile_op_type & PARSEC_GET_OP_TYPE) == PARSEC_INOUT)
                       && (last_user.op_type & PARSEC_GET_OP_TYPE) == PARSEC_INPUT ) {

                        /* clearing bit set to track special release of ownership */
                        FLOW_OF(last_user.task, last_user.flow_index)->flags &= ~RELEASE_OWNERSHIP_SPECIAL;

                        if( this_task->super.data[flow_index].data_in != NULL) {
/* #if defined(PARSEC_HAVE_DEV_CUDA_SUPPORT) */
/*                            parsec_atomic_lock(&this_task->super.data[flow_index].data_in->original->lock); */
/* #endif */
                            parsec_dtd_tile_reader_release(tile);
/* #if defined(PARSEC_HAVE_DEV_CUDA_SUPPORT) */
/*                            parsec_atomic_unlock(&this_task->super.data[flow_index].data_in->original->lock); */
/* #endif */
                        }
                    }
                }

                /* This will fail if a task has W -> R -> W on the same data */
                if(((last_user.op_type & PARSEC_GET_OP_TYPE) == PARSEC_OUTPUT ||
                    (last_user.op_type & PARSEC_GET_OP_TYPE) == PARSEC_INOUT)) {
                    if( parsec_dtd_task_is_local(this_task)) {
                        parsec_dtd_release_local_task(this_task);
                    }
                }
            }
            assert(NULL != last_user.task);
        } else {  /* Have parent, but parent is not alive
                     We have to call iterate successor on the parent to activate this task
                   */
            if( last_user.task != NULL) {
                parsec_dtd_set_parent(last_writer.task, last_writer.flow_index,
                                      this_task, flow_index);

                /* There might be cases where the parent might have iterated it's successor
                 * while we are forming a task using same data in multiple flows. In those
                 * cases the task we are forming will never be enabled if it has an order of
                 * operation on the data as following: R, .... R, W. This takes care of those
                 * cases.
                 *
                 * The tile keeps pointing at its last user after that user is gone, and
                 * a finished task goes back to the mempool, from where the very next
                 * insertion can get it again. The pointer comparison alone then holds
                 * for a task that has never touched this tile, and the release below
                 * takes a reader away from a copy that never counted it. A task that
                 * really uses the tile in this flow is the only one that may do this.
                 */
                if( last_user.task == this_task &&
                    FLOW_OF(this_task, last_user.flow_index)->tile == tile ) {
                    if((last_user.op_type & PARSEC_GET_OP_TYPE) == PARSEC_INPUT ) {
                        if( this_task->super.data[last_user.flow_index].data_in != NULL) {
/* #if defined(PARSEC_HAVE_DEV_CUDA_SUPPORT) */
/*                            parsec_atomic_lock(&this_task->super.data[last_user.flow_index].data_in->original->lock); */
/* #endif */
                            parsec_dtd_tile_reader_release(tile);
/* #if defined(PARSEC_HAVE_DEV_CUDA_SUPPORT) */
/*                            parsec_atomic_unlock(&this_task->super.data[last_user.flow_index].data_in->original->lock); */
/* #endif */
                        }
                    }

                }

                /* we can avoid all the hash table crap if the last_writer is not alive */
                if( put_in_chain ) {
                    parsec_dtd_set_descendant((PARENT_OF(this_task, flow_index))->task,
                                              (PARENT_OF(this_task, flow_index))->flow_index,
                                              this_task, flow_index, last_user.alive);

                    parsec_dtd_task_t *parent_task = (PARENT_OF(this_task, flow_index))->task;
                    if( parsec_dtd_task_is_local(parent_task) || parsec_dtd_task_is_local(this_task)) {
                        parsec_dtd_activate_successor_of_completed_writer(parsec_my_execution_stream(), tile,
                                                                          parent_task, (PARENT_OF(this_task, flow_index))->flow_index,
                                                                          this_task, flow_index);
                    } else {
                        if( parsec_dtd_access_is_unordered(tile_op_type) ) {
                            parsec_dtd_last_user_lock(&(tile->last_user));
                            tile->last_user.alive = TASK_IS_NOT_ALIVE;
                            parsec_dtd_last_user_unlock(&(tile->last_user));
                        }
                    }
                }
            } else {
                this_task->super.data[flow_index].data_in = tile->data_copy;
                satisfied_flow += 1;
                if( tile->data_copy != NULL) {
                    /* We are using this local data for the first time, let's retain it */
                    parsec_dtd_retain_data_copy(tile->data_copy);
                }
            }
        }

        if( PARSEC_INOUT == (tile_op_type & PARSEC_GET_OP_TYPE) ||
            PARSEC_OUTPUT == (tile_op_type & PARSEC_GET_OP_TYPE)) {
            if( NULL != last_writer.task ) {
                if( parsec_dtd_task_is_remote(last_writer.task)) {
                    /* releasing last writer every time writer is changed */
                    parsec_dtd_remote_task_release(last_writer.task);
                }
            }
        }
    }

    if( parsec_dtd_task_is_local(this_task) ) {/* Task is local */
        parsec_taskpool_nb_tasks_added(parsec_my_execution_stream(), &dtd_tp->super);
        should_block = parsec_dtd_record_local_task_inserted(dtd_tp);
        PARSEC_DEBUG_VERBOSE(parsec_dtd_dump_traversal_info, parsec_dtd_debug_output,
                             "Task generated -> %s %d rank %d\n", this_task->super.task_class->name,
                             this_task->ht_item.key, this_task->rank);
    }

    /* Releasing every remote_task */
    if( parsec_dtd_task_is_remote(this_task)) {
        parsec_dtd_remote_task_release(this_task);
    }

    /* Increase the count of satisfied flows to counter-balance the increase in the
     * number of expected flows done during the task creation.  */
    satisfied_flow++;

#if defined(PARSEC_PROF_TRACE)
    if( parsec_dtd_profile_verbose )
        parsec_profiling_ts_trace_flags_info_fn(insert_task_trace_keyout, 0, dtd_tp->super.taskpool_id, NULL, NULL, 0);
#endif

    if( parsec_dtd_task_is_local(this_task)) {
        parsec_dtd_schedule_task_if_ready(satisfied_flow, this_task);
    }

    if( should_block ) {
        parsec_execute_and_come_back(&dtd_tp->super, parsec_dtd_taskpool_threshold(dtd_tp));
    }
}

static inline parsec_task_t *
__parsec_dtd_taskpool_create_task(parsec_taskpool_t *tp,
                                  void *fpointer, int32_t priority, int32_t device_type,
                                  const char *name_of_kernel, parsec_task_class_t *tc, va_list args)
{
    parsec_dtd_taskpool_t *dtd_tp = (parsec_dtd_taskpool_t *)tp;
    int rank = -1;
    int write_flow_count = 1;
    int atomic_flow_count = 0;
    int flow_count_of_tc = 0;
    int flow_index = 0;
    parsec_dtd_task_class_t *dtd_tc = (parsec_dtd_task_class_t*)tc;
    int nb_params = 0;
    parsec_dtd_param_t params[PARSEC_DTD_MAX_PARAMS];

    if( dtd_tp == NULL) {
        parsec_fatal("You need to pass a correct parsec taskpool in order to insert task. "
                     "Please use \"parsec_dtd_taskpool_new()\" to create new taskpool"
                     "and then try to insert task. Thank you\n");
    }

    if( tp->context == NULL) {
        parsec_fatal("Sorry! You can not insert task without enqueuing the taskpool to parsec_context"
                     " first. Please make sure you call parsec_context_add_taskpool(parsec_context, taskpool) before"
                     " you try inserting task in PaRSEC\n");
    }

    if( NULL != fpointer && !parsec_dtd_is_exact_chore_device_type(device_type) ) {
        parsec_fatal("Direct DTD task creation for '%s' requires exactly one concrete CPU/GPU device type, got %#x\n",
                     name_of_kernel, device_type);
    }
    if( !parsec_dtd_taskpool_supports_device_type(tp, device_type, NULL != fpointer) ) {
        parsec_fatal("Direct DTD task creation for '%s' requested unsupported device type %#x\n",
                     name_of_kernel, device_type);
    }

#if defined(PARSEC_PROF_TRACE)
    if( parsec_dtd_profile_verbose )
        parsec_profiling_ts_trace_flags_info_fn(insert_task_trace_keyin, 0, dtd_tp->super.taskpool_id, NULL, NULL, 0);
#endif

    /* We parse arguments a first time (mostly skipping the tile),
     * to compute how the task needs to be created */
    int first_arg, tile_op_type, arg_size;
    void *tile;
    va_list arg_chk;
    va_copy(arg_chk, args);
    while( PARSEC_DTD_ARG_END != (first_arg = va_arg(arg_chk, int))) {
        tile = va_arg(arg_chk, void *);
        if( nb_params >= PARSEC_DTD_MAX_PARAMS ) {
            parsec_fatal("DTD task '%s' has too many parameters: max is %d\n",
                         name_of_kernel, PARSEC_DTD_MAX_PARAMS);
        }
        if(NULL != fpointer) {
            assert(NULL == tc);
            tile_op_type = va_arg(arg_chk, int);
            arg_size = first_arg;
            if( (NULL == tc) && (tile_op_type & PARSEC_PROFILE_INFO) ) {
                parsec_fatal("Argument %d of DTD task '%s' tries to define a PROFILE_INFO without providing a task class.\n",
                             nb_params+1, name_of_kernel);
            }
        } else {
            assert(NULL != tc);
            if(dtd_tc->count_of_params <= nb_params) {
                parsec_fatal("Task class of '%s' is defined to use %d parameters, yet it is called with %d parameters.\n"
                             "Error in task insertion.\n", tc->name, dtd_tc->count_of_params, nb_params + 1);
            }
            tile_op_type = first_arg | (int)dtd_tc->params[nb_params].op;
            arg_size = (int)dtd_tc->params[nb_params].size;
        }

        /* Access types are values, not bits: a combination would silently be taken for another one */
        if( !parsec_dtd_access_is_valid(tile_op_type) ||
            ((PASSED_BY_REF == arg_size) && !parsec_dtd_access_is_flow(tile_op_type)) ) {
            parsec_fatal("Argument %d of DTD task '%s' has access type 0x%x, which is not valid%s. Use exactly one of "
                         "PARSEC_INPUT, PARSEC_OUTPUT, PARSEC_INOUT, PARSEC_ATOMIC_WRITE, PARSEC_SCRATCH, PARSEC_VALUE "
                         "or PARSEC_REF: they are values of a single field rather than combinable bits.\n",
                         nb_params+1, name_of_kernel, tile_op_type & PARSEC_GET_OP_TYPE,
                         (PASSED_BY_REF == arg_size) ? " for a parameter passed by reference" : "");
        }

        /* Check for affinity to get rank */
        if((tile_op_type & PARSEC_AFFINITY)) {
            if( rank == -1 ) {
                if( parsec_dtd_access_is_flow(tile_op_type) ) {
                    rank = ((parsec_dtd_tile_t *)tile)->rank;
                } else if((tile_op_type & PARSEC_GET_OP_TYPE) == PARSEC_VALUE ) {
                    rank = *(int *)tile;
                    if( rank < 0 || rank >= dtd_tp->super.context->nb_nodes ) {
                        int requested_rank = rank;
                        assert(dtd_tp->super.context->nb_nodes > 0);
                        rank = (rank + dtd_tp->super.context->nb_nodes) % dtd_tp->super.context->nb_nodes;
                        assert(rank >= 0 && rank < dtd_tp->super.context->nb_nodes);
                        parsec_warning("/!\\ Rank information passed to task is invalid (%d),"
                                       " placing task on rank %d modulo communicator size %d /!\\\n",
                                       requested_rank, rank, dtd_tp->super.context->nb_nodes);
                    }
                }
            } else {
                parsec_warning("/!\\ Task is already placed, only the first use of AFFINITY flag is effective, others "
                               "are ignored /!\\\n");
            }
        }

        /* The flows counted here key the task class cache and give nb_flows */
        if( parsec_dtd_access_is_flow(tile_op_type) ) {
            flow_count_of_tc++;
            if( NULL != tile ) {
                if( !(tile_op_type & PARSEC_DONT_TRACK)) {
                    if( PARSEC_INOUT == (tile_op_type & PARSEC_GET_OP_TYPE) ||
                        PARSEC_OUTPUT == (tile_op_type & PARSEC_GET_OP_TYPE) ) {
                        /* Holds a reference on the task until the next owner takes over */
                        write_flow_count++;
                    } else if( PARSEC_ATOMIC_WRITE == (tile_op_type & PARSEC_GET_OP_TYPE) ) {
                        /* Needs the task to be placed, but has no next owner: a member of a chain
                         * of concurrent users, with no extra reference. */
                        atomic_flow_count++;
                    }
                }
            }
        }

        params[nb_params].op = tile_op_type;
        params[nb_params].profile_info = NULL;
        if(NULL != dtd_tc) {
            params[nb_params].op |= dtd_tc->params[nb_params].op;
            params[nb_params].profile_info = dtd_tc->params[nb_params].profile_info;
        }
        params[nb_params].size = arg_size;
        nb_params++;
    }
    va_end(arg_chk);
    if( (NULL == fpointer) && (nb_params != dtd_tc->count_of_params) ) {
        parsec_fatal("Task class of '%s' is defined to use %d parameters, yet it is called with %d parameters.\n"
                     "Error in task insertion.\n", tc->name, dtd_tc->count_of_params, nb_params);
    }

#if defined(DISTRIBUTED)
    /* Safeguard: check that the rank has been set by affinity if it is needed */
    if( tp->context->nb_nodes > 1 ) {
        if((-1 == rank) && (write_flow_count > 1 || atomic_flow_count > 0)) {
            parsec_fatal("You inserted a task without indicating where the task should be executed (using\n"
                         "PARSEC_AFFINITY flag). This will result in executing this task on all nodes and the outcome\n"
                         "might be not be what you want. So we are exiting for now. Please see the usage of\n"
                         "PARSEC_AFFINITY flag.\n");
        } else if( rank == -1 && write_flow_count == 1 && atomic_flow_count == 0 ) {
            /* we have tasks with no real data as parameter so we are safe to execute it in each process */
            rank = tp->context->my_rank;
        }
    } else {
        rank = 0;
    }
#else
    rank = 0;
#endif

    if(NULL != fpointer) {
        uint64_t fkey = parsec_dtd_task_class_cache_key((uintptr_t)fpointer, flow_count_of_tc);
        /* Creating master function structures */
        /* Hash table lookup to check if the function structure exists or not */
        tc = (parsec_task_class_t *)parsec_dtd_find_task_class(dtd_tp, fkey);

        if( NULL == tc ) {
            dtd_tc = parsec_dtd_create_task_classv(name_of_kernel, nb_params, params);
            tc = &dtd_tc->super;

            __parsec_chore_t *incarnations = (__parsec_chore_t *)tc->incarnations;
            incarnations[0].type = device_type;
            incarnations[0].flags = PARSEC_CHORE_FLAG_NONE;
            incarnations[0].evaluate = parsec_dtd_atomic_write_evaluate_chore;
            if( PARSEC_DEV_IS_GPU(device_type) ) {
                /* GPU variants need the DTD-to-device-task submit wrapper. */
                incarnations[0].hook = parsec_dtd_gpu_task_submit;
                dtd_tc->gpu_func_ptr = (parsec_advance_task_function_t)fpointer;
            }
            else if( (parsec_dtd_funcptr_t *)fake_first_out_body == fpointer ) {
                /* A placeholder for what the tile went through before: it takes nothing */
                incarnations[0].hook = fpointer;
                dtd_tc->cpu_func_ptr = fpointer;
                dtd_tc->ordering_only = 1;
            }
            else {
                /* As for a chore added with parsec_dtd_task_class_add_chore(): the
                 * submit takes the ownership of what the task writes back from a
                 * GPU before the user function runs, or the next GPU task keeps
                 * its old copy; it also bumps the version of an ATOMIC_WRITE flow. */
                incarnations[0].hook = parsec_dtd_cpu_task_submit;
                dtd_tc->cpu_func_ptr = fpointer;
            }
            incarnations[1].type = PARSEC_DEV_NONE;
            incarnations[1].flags = PARSEC_CHORE_FLAG_NONE;
            incarnations[1].hook = NULL;

            /* Bookkeeping of the task class */
            parsec_dtd_register_task_class(&dtd_tp->super, fkey, tc);
            parsec_dtd_insert_task_class(dtd_tp, dtd_tc);
        } else if( tc->incarnations[0].type != device_type ) {
            parsec_fatal("Direct DTD task creation for '%s' requested device type %#x, "
                         "but the cached task class uses device type %#x\n",
                         name_of_kernel, device_type, tc->incarnations[0].type);
        }
    }

    dtd_tc = (parsec_dtd_task_class_t*)tc;
    parsec_dtd_task_class_ensure_layout(dtd_tp, dtd_tc);

    parsec_dtd_task_t *this_task = parsec_dtd_create_and_initialize_task(dtd_tp, tc, rank);

    this_task->super.priority = priority;

    if( NULL == fpointer ) {
        int concrete_device_type = parsec_dtd_concrete_device_type(device_type);

        this_task->super.chore_mask = 0;
        /* We take only the chores that are defined and that allowed by the user */
        for( int i = 0; NULL != tc->incarnations[i].hook; i++ ) {
            if( tc->incarnations[i].type & concrete_device_type ) {
                this_task->super.chore_mask |= (1<<i);
            }
        }
        if( 0 == this_task->super.chore_mask ) {
            parsec_fatal("DTD task creation for task class '%s' requested device mask %#x, "
                         "but no chore in the task class matches it\n",
                         tc->name, device_type);
        }
    } else {
        /* the task class has a single incarnation */
        this_task->super.chore_mask = 1;
    }
    assert(0 != this_task->super.chore_mask);

    /* We now re-iterate over the arguments, this time to set them in
     * the newly created task */
    if( parsec_dtd_task_is_local(this_task)) {
        parsec_object_t *object = (parsec_object_t *)this_task;
        /* retaining the local task as many write flows as
         * it has and one to indicate when we have executed the task */
        (void)parsec_atomic_fetch_add_int32(&object->obj_reference_count, write_flow_count);

        parsec_dtd_task_param_t *head_of_param_list = GET_HEAD_OF_PARAM_LIST(this_task);
        parsec_dtd_task_param_t *current_param = head_of_param_list;
        /* Getting the pointer to allocated memory by mempool */
        void *current_val =
                GET_VALUE_BLOCK(head_of_param_list, ((parsec_dtd_task_class_t *)tc)->count_of_params);

        nb_params = 0;
        while( PARSEC_DTD_ARG_END != (first_arg = va_arg(args, int))) {
            tile = va_arg(args, void *);
            if(NULL != fpointer) {
                tile_op_type = va_arg(args, int);
                arg_size = first_arg;
            } else {
                if(dtd_tc->count_of_params <= nb_params) {
                    parsec_fatal("Task class of '%s' is defined to use %d parameters, yet it is called with %d parameters.\n"
                                 "Error in task insertion.\n", tc->name, dtd_tc->count_of_params, nb_params + 1);
                }
                tile_op_type = first_arg | (int)dtd_tc->params[nb_params].op;
                arg_size = (int)dtd_tc->params[nb_params].size;
            }

            parsec_dtd_set_params_of_task(this_task, tile, tile_op_type,
                                          &flow_index, &current_val,
                                          current_param, arg_size);

            current_param->arg_size = arg_size;
            current_param->op_type = (parsec_dtd_op_t)tile_op_type;
            current_param = current_param + 1;

            nb_params++;
        }
    } else {
        nb_params = 0;
        while( PARSEC_DTD_ARG_END != (first_arg = va_arg(args, int))) {
            tile = va_arg(args, void *);
            if( NULL != fpointer ) {
                tile_op_type = va_arg(args, int);
                arg_size = first_arg;
            } else {
                if(dtd_tc->count_of_params <= nb_params) {
                    parsec_fatal("Task class of '%s' is defined to use %d parameters, yet it is called with %d parameters.\n"
                                 "Error in task insertion.\n", tc->name, dtd_tc->count_of_params, nb_params + 1);
                }
                tile_op_type = first_arg | (int)dtd_tc->params[nb_params].op;
                arg_size = (int)dtd_tc->params[nb_params].size;
            }

            /* A remote copy has the same flows in the same order: remote dependencies are keyed on the index */
            if( parsec_dtd_access_is_flow(tile_op_type) ) {
                parsec_dtd_set_params_of_task(this_task, tile, tile_op_type,
                                              &flow_index, NULL,
                                              NULL, arg_size);
            }
            nb_params++;
        }
    }

#if defined(DISTRIBUTED)
    assert(this_task->rank != -1);
#endif

    return (parsec_task_t *)this_task;
}

/* **************************************************************************** */
/**
 * Function to insert task in PaRSEC
 *
 * Each time the user calls it a task is created with the
 * respective parameters the user has passed. For each task
 * class a structure known as "function" is created as well.
 * (e.g. for Cholesky 4 function structures are created for
 * each task class). The flow of data from each task to others
 * and all other dependencies are tracked from this function.
 *
 * @param[in,out]   __tp
 *                      DTD taskpool
 * @param[in]       fpointer
 *                      The pointer to the body of the task
 * @param[in]       priority
 *                      The priority of the task
 * @param[in]       ...
 *                      Variadic parameters of the task
 *
 * @ingroup         DTD_INTERFACE
 */
void
parsec_dtd_insert_task(parsec_taskpool_t *tp,
                       parsec_dtd_funcptr_t *fpointer, int priority,
                       int device_type,
                       const char *name_of_kernel, ...)
{
    va_list args;
    va_start(args, name_of_kernel);

    parsec_task_t *this_task = __parsec_dtd_taskpool_create_task(tp, fpointer, priority, device_type,
                                                                 name_of_kernel, NULL, args);
    va_end(args);

    if( NULL != this_task ) {
        parsec_insert_dtd_task(this_task);
    } else {
        parsec_fatal("Unknown Error! Could not create task\n");
    }
}

void
parsec_dtd_insert_task_with_task_class(parsec_taskpool_t *tp,
                                       parsec_task_class_t *tc, int priority,
                                       int device_type,
                                       ...)
{
    va_list args;
    va_start(args, device_type);

    parsec_task_t *this_task = __parsec_dtd_taskpool_create_task(tp, NULL, priority, device_type,
                                                                 tc->name, tc, args);
    va_end(args);

    if( NULL != this_task ) {
        parsec_insert_dtd_task(this_task);
    } else {
        parsec_fatal("Unknown Error! Could not create task\n");
    }
}

parsec_task_t *
parsec_dtd_create_task(parsec_taskpool_t *tp,
                       parsec_dtd_funcptr_t *fpointer, int priority,
                       int device_type,
                       const char *name_of_kernel, ...)
{
    va_list args;
    va_start(args, name_of_kernel);

    parsec_task_t *this_task = __parsec_dtd_taskpool_create_task(tp, fpointer, priority, device_type,
                                                                 name_of_kernel, NULL, args);
    va_end(args);

    return this_task;
}

parsec_taskpool_t *
parsec_dtd_get_taskpool(parsec_task_t *this_task)
{
    return this_task->taskpool;
}

int parsec_dtd_attach_arena_datatype(parsec_context_t *ctx, parsec_arena_datatype_t *adt, int *id) {
    int my_id = parsec_atomic_fetch_inc_int32(&ctx->dtd_arena_datatypes_next_id);
    if( (my_id & PARSEC_GET_REGION_INFO) != my_id) {
        return PARSEC_ERR_OUT_OF_RESOURCE;
    }
#if defined(PARSEC_DEBUG_PARANOID)
    assert(NULL == parsec_hash_table_nolock_find(&ctx->dtd_arena_datatypes_hash_table, my_id));
#endif
    adt->ht_item.key = *id = my_id;
    parsec_hash_table_nolock_insert(&ctx->dtd_arena_datatypes_hash_table, &adt->ht_item);
    return PARSEC_SUCCESS;
}

parsec_arena_datatype_t *parsec_dtd_detach_arena_datatype(parsec_context_t *ctx, int id) {
    return parsec_hash_table_nolock_remove(&ctx->dtd_arena_datatypes_hash_table, id);
}

parsec_arena_datatype_t *parsec_dtd_get_arena_datatype(parsec_context_t *ctx, int id) {
    return parsec_hash_table_nolock_find(&ctx->dtd_arena_datatypes_hash_table, id);
}

int parsec_dtd_free_arena_datatype(parsec_context_t *ctx, int id) {
    parsec_arena_datatype_t *adt = parsec_dtd_detach_arena_datatype(ctx, id);
    if(NULL == adt) return PARSEC_ERR_VALUE_OUT_OF_BOUNDS;

    if(PARSEC_DATATYPE_NULL != adt->opaque_dtt) parsec_type_free(&adt->opaque_dtt);
    PARSEC_OBJ_RELEASE(adt);
    return PARSEC_SUCCESS;
}


/**
 * Return pointer on the device pointer associated with the i-th flow
 * of `this_task`.
 **/
void *
parsec_dtd_get_dev_ptr(parsec_task_t *this_task, int i)
{

    void *dev_ptr = NULL;
    int nb_flows = this_task->task_class->nb_flows;

    assert(i < nb_flows);
    if( i >= nb_flows ) return NULL;

    dev_ptr = PARSEC_DATA_COPY_GET_PTR(this_task->data[i].data_out);

    return dev_ptr;
}
