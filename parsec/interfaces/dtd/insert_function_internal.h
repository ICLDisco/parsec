/*
 * Copyright (c) 2013-2023 The University of Tennessee and The University
 *                         of Tennessee Research Foundation.  All rights
 *                         reserved.
 * Copyright (c) 2023-2026 NVIDIA Corporation.  All rights reserved.
 */
/**
 *
 * @file insert_function_internal.h
 *
 **/

#ifndef INSERT_FUNCTION_INTERNAL_H_HAS_BEEN_INCLUDED
#define INSERT_FUNCTION_INTERNAL_H_HAS_BEEN_INCLUDED

#include <limits.h>

#include "parsec/parsec_internal.h"
#include "parsec/data.h"
#include "parsec/data_internal.h"
#include "parsec/datarepo.h"
#include "parsec/data_distribution.h"
#include "parsec/interfaces/dtd/insert_function.h"
#include "parsec/execution_stream.h"
#include "parsec/mca/device/device_gpu.h"

#if defined(PARSEC_HAVE_DEV_CUDA_SUPPORT)
#include "parsec/mca/device/cuda/device_cuda.h"
#endif /* PARSEC_HAVE_DEV_CUDA_SUPPORT */

BEGIN_C_DECLS

#define PARSEC_DTD_NB_TASK_CLASSES  25 /*< Max number of task classes allowed */

typedef struct parsec_dtd_task_param_s  parsec_dtd_task_param_t;

extern int32_t __parsec_dtd_is_initialized; /* flag to indicate whether dtd_init() is called or not */
extern int hashtable_trace_keyin;
extern int hashtable_trace_keyout;
extern int insert_task_trace_keyin;
extern int insert_task_trace_keyout;
extern int parsec_dtd_debug_output;
extern int parsec_dtd_dump_traversal_info; /**< For printing traversal info */

#define PARSEC_DTD_FLUSH_TC_ID    ((uint8_t)0x00)

/**
 * The access types are values of the PARSEC_GET_OP_TYPE field, not bits to be
 * combined. These predicates are the single place that says which values name a
 * data flow, so the places that count flows, create the flows or walk them
 * cannot disagree.
 */
static inline int
parsec_dtd_access_is_flow(int op_type)
{
    int access = op_type & PARSEC_GET_OP_TYPE;
    return PARSEC_INPUT == access || PARSEC_OUTPUT == access ||
           PARSEC_INOUT == access || PARSEC_ATOMIC_WRITE == access;
}

/** Any value that is meaningful for a parameter: a data flow, or one of the by-value kinds */
static inline int
parsec_dtd_access_is_valid(int op_type)
{
    int access = op_type & PARSEC_GET_OP_TYPE;
    return parsec_dtd_access_is_flow(op_type) ||
           PARSEC_SCRATCH == access || PARSEC_VALUE == access || PARSEC_REF == access;
}

/** Accesses that are chained as a group of concurrent users, that is that do not own the data exclusively */
static inline int
parsec_dtd_access_is_unordered(int op_type)
{
    int access = op_type & PARSEC_GET_OP_TYPE;
    return PARSEC_INPUT == access || PARSEC_ATOMIC_WRITE == access;
}

/* To flag the task we are trying to complete as a local one */
#define PARSEC_ACTION_COMPLETE_LOCAL_TASK 0x08000000

/* Macros to figure out offset of parameters attached to a task */
#define GET_HEAD_OF_PARAM_LIST(TASK) (parsec_dtd_task_param_t *) ( ((char *)TASK) + ((parsec_dtd_task_class_t*)((TASK)->super.task_class))->params_offset )

#define GET_VALUE_BLOCK(HEAD, PARAM_COUNT) ((char *)HEAD) + PARAM_COUNT * sizeof(parsec_dtd_task_param_t)

#define SET_LAST_ACCESSOR(TILE) TILE->readers               = 0;                        \
                                TILE->last_user.flow_index  = -1;                       \
                                TILE->last_user.op_type     = -1;                       \
                                TILE->last_user.task        = NULL;                     \
                                TILE->last_user.alive       = TASK_IS_NOT_ALIVE;        \
                                parsec_atomic_unlock(&TILE->last_user.atomic_lock);     \
                                                                                        \
                                TILE->last_writer.flow_index  = -1;                     \
                                TILE->last_writer.op_type     = -1;                     \
                                TILE->last_writer.task        = NULL;                   \
                                TILE->last_writer.alive       = TASK_IS_NOT_ALIVE;      \
                                parsec_atomic_unlock(&TILE->last_writer.atomic_lock);   \

#define READ_FROM_TILE(TO, FROM) TO.task       = FROM.task;                             \
                                 TO.flow_index = FROM.flow_index;                       \
                                 TO.op_type    = FROM.op_type;                          \
                                 TO.alive      = FROM.alive;                            \


#define TASK_IS_ALIVE       (uint8_t)1
#define TASK_IS_NOT_ALIVE   (uint8_t)0

#define FLUSHED 1
#define NOT_FLUSHED  0

#define DATA_IS_LOCAL  0
#define DATA_IS_FLOATING  1
#define DATA_IS_BEING_TRACKED  2
#define INVALIDATED  3

#define PARSEC_DTD_RANK_INFO_BITS ((int)(sizeof(uint32_t) * CHAR_BIT))

/* Structure used to pack arguments of insert_task() */
struct parsec_dtd_task_param_s {
    int                      arg_size;
    parsec_dtd_op_t          op_type;
    void                    *pointer_to_tile;
};

typedef void (parsec_taskpool_wait_t)( parsec_taskpool_t *tp );

#define SUCCESSOR_ITERATED (1<<0)
#define TASK_INSERTED (1<<1)
#define DATA_RELEASED (1<<2)
#define RELEASE_REMOTE_DATA (1<<3)
/* This flag is used to mark flow of a task specially. There might be cases,
 * where one task uses same data in multiple flow, in the order W->...->R.
 * In this special case the task does not release the ownership of the data
 * for the "W" flow, but it needs to. We mark the last "R" flow as special
 * and make sure we release the ownership of the data when we are going
 * through the last "R" flow.
 */
#define RELEASE_OWNERSHIP_SPECIAL (1<<4)
/* The task holds a reference on the copy it produced, because it stays the last
 * writer of its tile with nobody to hand the copy to yet. */
#define DATA_OUT_HELD (1<<5)

/*
 * Contains info about each flow of a task
 * We assume each task will have at most MAX_FLOW
 * number of flows.
 */
typedef struct parsec_dtd_flow_info_s {
    int16_t  arena_index;
    int      op_type;  /* Operation type on the data */
    int      flags;
    /*
    0 successor_iterated;
    1 task_inserted;
    2 data_released;
    3 release remote data
    4 release ownership even when the flow is of type R
    */
    parsec_dtd_tile_t *tile;
} parsec_dtd_flow_info_t;

/**
 * @brief Simple pointer + key item fitted for a mempool allocation
 */
typedef struct dtd_hash_table_pointer_item_s {
    parsec_hash_table_item_t ht_item;
    parsec_thread_mempool_t *mempool_owner;
    void                    *value;
} dtd_hash_table_pointer_item_t;

/*
 * A DTD dependency edge only needs to identify the peer task flow. The access
 * mode remains owned by that flow's parsec_dtd_flow_info_t.
 */
typedef struct parsec_dtd_dep_info_s {
    uint8_t            flow_index;
    parsec_dtd_task_t *task;
} parsec_dtd_dep_info_t;

typedef struct parsec_dtd_task_flow_s {
    parsec_dtd_dep_info_t  parent;
    parsec_dtd_dep_info_t  desc;
    parsec_dtd_flow_info_t flow;
    uint32_t              *rank_sent_to;
} parsec_dtd_task_flow_t;

#define TASK_FLOW_OF(TASK, INDEX) (((parsec_dtd_task_flow_t *)(((char *)(TASK)) + sizeof(parsec_dtd_task_t))) + (INDEX))

#define PARENT_OF(TASK, INDEX) (&(TASK_FLOW_OF((TASK), (INDEX))->parent))

#define DESC_OF(TASK, INDEX) (&(TASK_FLOW_OF((TASK), (INDEX))->desc))

#define FLOW_OF(TASK, INDEX) (&(TASK_FLOW_OF((TASK), (INDEX))->flow))

/** The run of PARSEC_ATOMIC_WRITE accesses a local task belongs to (see atomic_write.c) */
typedef struct parsec_dtd_task_atomic_write_s {
    int32_t run;   /**< run of the tile the task is part of, 0 for none */
    int32_t flow;  /**< flow of the task that is part of the run */
} parsec_dtd_task_atomic_write_t;

struct parsec_dtd_task_s {
    parsec_task_t                super;
    parsec_hash_table_item_t     ht_item;
    parsec_thread_mempool_t     *mempool_owner;
    int32_t                      rank;
    int32_t                      flow_count;
    parsec_dtd_task_atomic_write_t atomic_write;
    /* for testing PTG inserting task in DTD */
    parsec_task_t  *orig_task;
    /* Set when the task belongs to a recorded graph (dtd_graph.c). Such a task
     * is owned by the graph, is never returned to its mempool when it
     * completes, and has its dependencies released from the graph's tables. */
    struct parsec_dtd_graph_s   *graph;
    int32_t                      graph_index;
};

/* For creating objects of class parsec_dtd_task_t */
PARSEC_DECLSPEC PARSEC_OBJ_CLASS_DECLARATION(parsec_dtd_task_t);

/** Tile structure **/
typedef struct parsec_dtd_tile_user_s {
    parsec_atomic_lock_t atomic_lock;
    int32_t              op_type;
    int32_t              alive;
    parsec_dtd_task_t   *task;
    uint8_t              flow_index;
}parsec_dtd_tile_user_t;

/**
 * What a tile remembers of the PARSEC_ATOMIC_WRITE accesses inserted on it. Except for the latch it is
 * only touched at insertion, and describes the accesses inserted, not how far the execution went: that
 * is what keeps the decisions taken from it identical on all the ranks.
 */
typedef struct parsec_dtd_tile_atomic_write_s {
    int32_t          last_access;  /**< access type of the last tracked access inserted */
    int32_t          rank;         /**< rank of the open run, -1 if none */
    int32_t          run;          /**< last run started, 0 if none */
    volatile int64_t latch;        /**< device of a run, picked by its first task selected (see atomic_write.c) */
} parsec_dtd_tile_atomic_write_t;

static inline void
parsec_dtd_tile_atomic_write_init(parsec_dtd_tile_atomic_write_t *atomic_write)
{
    atomic_write->last_access = 0;
    atomic_write->rank = -1;
    atomic_write->run = 0;
    atomic_write->latch = 0;
}

struct parsec_dtd_tile_s {
    parsec_list_item_t        super;
    parsec_hash_table_item_t  ht_item;
    parsec_thread_mempool_t  *mempool_owner;
    int16_t                   arena_index;
    int16_t                   flushed;
    int32_t                   rank;
    uint64_t                  key;
    parsec_data_copy_t       *data_copy;
    parsec_data_collection_t *dc;
    parsec_dtd_tile_user_t    last_user;
    parsec_dtd_tile_user_t    last_writer;
    parsec_dtd_tile_atomic_write_t atomic_write;
    /* Readers that precede the next writer of this data, in the order the tasks
     * were inserted. Not to be confused with data_copy->readers, which counts
     * whoever reads a particular copy right now. */
    volatile int32_t          readers;
};
/* For creating objects of class parsec_dtd_tile_t */
PARSEC_DECLSPEC PARSEC_OBJ_CLASS_DECLARATION(parsec_dtd_tile_t);

/* for testing abstraction for PaRsec */
struct hook_info {
    parsec_hook_t *hook;
};

/**
 * Total insertions of one execution stream into one DTD taskpool, alone on its
 * cache line so that streams inserting into the same taskpool share none. The
 * count never restarts: the stream checks the taskpool's insertion window each
 * time it is a multiple of the window size
 * (parsec_dtd_record_local_task_inserted()).
 */
typedef struct parsec_dtd_stream_window_s {
    uint32_t inserted;
    char     pad[PARSEC_CACHE_LINE_SIZE - sizeof(uint32_t)];
} parsec_dtd_stream_window_t;

/**
 * Internal DTD taskpool
 */
struct parsec_dtd_taskpool_s {
    parsec_taskpool_t            super;
    parsec_thread_mempool_t     *mempool_owner;
    int                          enqueue_flag;
    int32_t                      task_id;
    int32_t                      task_window_size;
    /* Set by the configuration; if not, the global parameter (the user can change it any time) */
    int                          task_window_max;    /**< the window grows up to this size; 0: not set */
    int32_t                      task_threshold_size;/**< -1: not set */
    int                          tile_hash_size;     /**< of new_tile_dc; 0: not set */
    int                          task_hash_size;     /**< the size task_hash_table was created with */
    int                          total_tasks_to_be_exec;
    int32_t                      local_task_inserted;  /**< insertions by threads that are not a stream of the context */
    volatile int32_t             window_frames;  /**< frames blocked in parsec_execute_and_come_back() */
    int32_t                      stream_windows_stride;  /**< most streams in one virtual process */
    int32_t                      stream_windows_nb_vp;   /**< virtual processes stream_windows has room for */
    parsec_dtd_stream_window_t  *stream_windows;  /**< one per stream of the context, by vp_id * stride + th_id */
    void                        *stream_windows_alloc;
    parsec_atomic_lock_t         task_class_lock;
    int64_t                      new_tile_keys;
    parsec_data_collection_t     new_tile_dc;
    parsec_mempool_t            *hash_table_bucket_mempool;
    parsec_hash_table_t         *task_hash_table;
    parsec_hash_table_t         *function_h_table;
    /* Record and replay: the graph being captured (NULL when not capturing),
     * and all the live graphs of this taskpool, linked through their next field. */
    struct parsec_dtd_graph_s   *graph_capture;
    struct parsec_dtd_graph_s   *graphs;
    /* from here to end is for the testing interface */
    struct hook_info             actual_hook[PARSEC_DTD_NB_TASK_CLASSES];
};

static inline int
parsec_dtd_taskpool_window_max(const parsec_dtd_taskpool_t *tp)
{
    return (0 < tp->task_window_max) ? tp->task_window_max : parsec_dtd_window_size;
}

static inline int
parsec_dtd_taskpool_threshold(const parsec_dtd_taskpool_t *tp)
{
    return (0 <= tp->task_threshold_size) ? tp->task_threshold_size : parsec_dtd_threshold_size;
}

/*
 * Extension of parsec_task_class_t class
 */
struct parsec_dtd_task_class_s {
    parsec_task_class_t        super;
    parsec_hash_table_item_t   ht_item;
    parsec_thread_mempool_t   *mempool_owner;
    parsec_mempool_t           local_task_mempool;
    parsec_mempool_t           remote_task_mempool;
    size_t                     params_offset;
    size_t                     value_block_size;
    size_t                     rank_sent_to_storage_offset;
    int                        rank_info_words;
    int8_t                     dep_datatype_index;
    int8_t                     dep_out_index;
    int8_t                     dep_in_index;
    int8_t                     count_of_params;
    int                        ref_count;
    parsec_dtd_param_t        *params;
    parsec_hook_t             *cpu_func_ptr;
    parsec_advance_task_function_t gpu_func_ptr;
    int8_t                     atomic_write_fence; /**< prologue or epilogue of an ATOMIC_WRITE run */
    int8_t                     ordering_only;      /**< takes its data INOUT to order the other tasks, see
                                                    *   parsec_dtd_is_ordering_only() */
};

#define RANK_SENT_TO_OF(TASK, INDEX) (TASK_FLOW_OF((TASK), (INDEX))->rank_sent_to)

typedef int (parsec_dtd_arg_cb)(int first_arg, void *second_arg, int third_arg, void *cb_data);

/* Function prototypes */
int
parsec_dtd_enqueue( parsec_taskpool_t *tp, void * );

parsec_dtd_task_t *
parsec_dtd_create_and_initialize_task( parsec_dtd_taskpool_t *dtd_tp,
                                       parsec_task_class_t *tc,
                                       int rank );

parsec_dtd_task_t *
parsec_dtd_create_task_with_id(parsec_dtd_taskpool_t *dtd_tp, parsec_task_class_t *tc,
                               int rank, int32_t task_id);

void
parsec_dtd_set_params_of_task( parsec_dtd_task_t *this_task, parsec_dtd_tile_t *tile,
                               int tile_op_type, int *flow_index, void **current_val,
                               parsec_dtd_task_param_t *current_param, int arg_size );

void
parsec_dtd_startup( parsec_context_t *context,
                    parsec_taskpool_t *tp,
                    parsec_task_t **pready_list );

int
data_lookup_of_dtd_task( parsec_execution_stream_t *,
                         parsec_task_t * );

void
parsec_dtd_ordering_correctly( parsec_execution_stream_t * es,
                               const parsec_task_t * this_task,
                               uint32_t action_mask,
                               parsec_ontask_function_t * ontask,
                               void *ontask_arg,
                               parsec_data_copy_t *handed );

/* Function to remove tile from hash_table
 */
void
parsec_dtd_tile_remove( parsec_data_collection_t *dc, uint64_t key );

/* Function to find tile in hash_table
 */
parsec_dtd_tile_t *
parsec_dtd_tile_find( parsec_data_collection_t *dc, uint64_t key );

void
parsec_dtd_tile_release( parsec_dtd_tile_t *tile );

void
parsec_dtd_tile_insert( uint64_t key,
                        parsec_dtd_tile_t   *tile,
                        parsec_data_collection_t      *dc );

parsec_dtd_task_class_t *
parsec_dtd_find_task_class( parsec_dtd_taskpool_t  *tp,
                            uint64_t key );

void
parsec_dtd_add_profiling_info( parsec_taskpool_t *tp,
                               int task_class_id, const char *name );

void
parsec_dtd_add_profiling_info_generic( parsec_taskpool_t *tp,
                            const char* name,
                            int *keyin, int *keyout);

void
parsec_dtd_task_release( parsec_dtd_taskpool_t  *tp,
                         uint32_t             key );

void
parsec_execute_and_come_back( parsec_taskpool_t  *tp,
                              int task_threshold_count );

parsec_dep_t *
parsec_dtd_find_and_return_dep( parsec_dtd_task_t *parent_task,
                                parsec_dtd_task_t *desc_task,
                                int parent_flow_index,
                                int desc_flow_index );

void
parsec_dtd_track_task( parsec_dtd_taskpool_t *tp,
                       uint64_t               key,
                       void                  *value );

void *
parsec_dtd_find_task( parsec_dtd_taskpool_t *tp,
                      uint64_t               key );

/**
 * Where the owner of a tile can receive a new version of it: the memory of the
 * data collection, if nothing reads it. NULL when it has to be a new copy.
 */
struct parsec_dep_wire_description_s;
struct parsec_dep_layout_s;
parsec_data_copy_t *
parsec_dtd_recv_inplace_target( parsec_dtd_taskpool_t *dtd_tp, uint64_t key, int flow_index,
                                const struct parsec_dep_wire_description_s *type,
                                const struct parsec_dep_layout_s *received,
                                uint32_t version, int *pinned );

void *
parsec_dtd_untrack_task( parsec_dtd_taskpool_t *tp,
                         uint64_t               key );

void
parsec_dtd_track_remote_dep( parsec_dtd_taskpool_t *tp,
                             uint64_t               key,
                             void                  *value );

void *
parsec_dtd_find_remote_dep( parsec_dtd_taskpool_t *tp,
                            uint64_t               key );

void *
parsec_dtd_untrack_remote_dep( parsec_dtd_taskpool_t *tp,
                               uint64_t               key );

int
parsec_dtd_task_is_local( parsec_dtd_task_t *task );

int
parsec_dtd_task_is_remote( parsec_dtd_task_t *task );

void
parsec_dtd_remote_task_release( parsec_dtd_task_t *this_task );

parsec_hook_return_t
parsec_dtd_release_local_task( parsec_dtd_task_t *this_task );

/**
 * Activate a successor inserted after its parent completed, from the data as
 * it stands (see insert_function.c). At least one of them has to be local.
 */
void
parsec_dtd_activate_successor_of_completed_writer(parsec_execution_stream_t *es,
                                                  parsec_dtd_tile_t *tile,
                                                  parsec_dtd_task_t *parent_task, int parent_flow_index,
                                                  parsec_dtd_task_t *successor, int successor_flow_index);

void
parsec_dtd_tile_retain( parsec_dtd_tile_t *tile );

/**
 * Give back one reference on an object that lives in a mempool, where an idle
 * object has a reference count of 1. Returns 1 if it was the last reference
 * somebody holds, and the caller can take the object down.
 *
 * Whoever takes the object down reads what the other holders wrote to it before
 * they let go. The reference counts are relaxed atomics, on the platforms with a
 * weak memory model that is not enough to order the two: publish before giving
 * the reference back, and look after having seen the last one.
 */
static inline int
parsec_dtd_drop_reference( parsec_object_t *object )
{
    parsec_atomic_wmb();
    if( 2 == parsec_atomic_fetch_dec_int32(&object->obj_reference_count) ) {
        parsec_atomic_rmb();
        return 1;
    }
    return 0;
}

/**
 * Register the MCA parameters of the DTD interface (dtd_window_size and the
 * others). parsec_init() does it, so the parameters are known before the first
 * DTD taskpool exists, for instance to the keys of a configuration. It can be
 * called more than once.
 */
void
parsec_dtd_register_mca_params( void );

/**
 * Take from the overlay of a DTD taskpool (its own, then the one of its context) what it gives
 * to dtd_window_size, dtd_threshold_size, dtd_task_hash_size and dtd_tile_hash_size, which
 * the taskpool then uses instead of the MCA parameters. The values that are not integers of
 * at least their minimum are ignored, with a warning. Done when the taskpool is added to its
 * context, so nothing was inserted yet.
 */
void
parsec_dtd_taskpool_resolve_config( parsec_taskpool_t *tp );

void
parsec_dtd_tile_release( parsec_dtd_tile_t *tile );

int
parsec_dtd_data_flush_sndrcv(parsec_execution_stream_t *es,
                             parsec_task_t *this_task);

void
parsec_dtd_remote_task_retain(parsec_dtd_task_t *this_task);

void
parsec_dtd_set_parent(parsec_dtd_task_t *parent_task, uint8_t parent_flow_index,
                      parsec_dtd_task_t *desc_task, uint8_t desc_flow_index);

void
parsec_dtd_set_descendant(parsec_dtd_task_t *parent_task, uint8_t parent_flow_index,
                          parsec_dtd_task_t *desc_task, uint8_t desc_flow_index,
                          int last_user_alive);

int
parsec_dtd_schedule_task_if_ready(int satisfied_flow, parsec_dtd_task_t *this_task);

int
parsec_dtd_record_local_task_inserted(parsec_dtd_taskpool_t *dtd_tp);

int
set_deps_for_flush_task(const parsec_task_class_t *tc);

/* Record and replay (dtd_graph.c). */

/** Record a freshly created task instead of resolving and scheduling it. The
 *  graph takes ownership of the task. */
void
parsec_dtd_graph_capture_task(parsec_dtd_taskpool_t *tp, parsec_dtd_task_t *task);

/** Record the flush of a tile during a capture, as a node ordered after all
 *  the previous users of the tile. Returns 0, and does nothing, if the graph
 *  never touched the tile (the caller then flushes it the regular way). */
int
parsec_dtd_graph_capture_flush(struct parsec_dtd_graph_s *graph, parsec_dtd_tile_t *tile);

/** Release the dependencies of a completed graph task and schedule the
 *  successors that became ready. */
void
parsec_dtd_graph_release_deps(parsec_execution_stream_t *es, parsec_dtd_task_t *task);

/** A graph task is about to run its body: start its clock if the graph is timed. */
void
parsec_dtd_graph_task_started(parsec_dtd_task_t *task);

/** A graph task has completed: give back the data copies it kept alive while it waited and ran. */
void
parsec_dtd_graph_release_data(parsec_dtd_task_t *task);

/** A graph task has completed and is done with the runtime. */
void
parsec_dtd_graph_task_done(parsec_dtd_task_t *task);

/** Destroy every graph still attached to the taskpool. */
void
parsec_dtd_graph_taskpool_fini(parsec_dtd_taskpool_t *tp);

/** Insert the task that gives a tile its first user on the rank that owns it, as a regular
 *  insertion does when the first access is a read or comes from another rank. */
void
parsec_dtd_insert_fake_first_out(parsec_taskpool_t *tp, parsec_dtd_tile_t *tile, int region_info);

/** A data activation has arrived for a stand-in of a recorded task of another rank. @p received is the
 *  bare task of the communication engine, @p flow_mask the flows that arrived. The data is handed to
 *  the local successors, which are released. */
void
parsec_dtd_graph_receive(parsec_execution_stream_t *es, const parsec_task_t *received, uint32_t flow_mask);

/** Iterate the local successors of a stand-in on the flows of @p flow_mask, to let the communication
 *  engine find out which datatype the data is received with. */
void
parsec_dtd_graph_iterate_stand_in(parsec_execution_stream_t *es, parsec_dtd_task_t *stand_in,
                                  uint32_t flow_mask, parsec_ontask_function_t *ontask, void *ontask_arg);

void
parsec_dtd_fini();

/* Is this the class of a task the runtime inserts to order the others: the placeholder for what a tile
 * went through before, the flush, the fences of an ATOMIC_WRITE run? They take their data INOUT to be
 * placed between its users, and their bodies leave the copies they are handed as they are: they make no
 * new version of the data, and the host does not become its owner. */
static inline int
parsec_dtd_is_ordering_only(const parsec_dtd_task_class_t *dtd_tc)
{
    return dtd_tc->ordering_only;
}

/* Support for PARSEC_ATOMIC_WRITE, in atomic_write.c */

/* Bodies of the fences of an ATOMIC_WRITE run */
int
parsec_dtd_atomic_write_prologue_body(parsec_execution_stream_t *es, parsec_task_t *this_task);

int
parsec_dtd_atomic_write_epilogue_body(parsec_execution_stream_t *es, parsec_task_t *this_task);

/* Is this the task class of a prologue or an epilogue? */
static inline int
parsec_dtd_is_atomic_write_fence(const parsec_dtd_task_class_t *dtd_tc)
{
    return dtd_tc->atomic_write_fence;
}

/* Refuse the tasks that cannot be part of a run */
void
parsec_dtd_atomic_write_check_task(const parsec_dtd_task_t *this_task);

/* Insert the fence the access of the task needs in front of it, if any */
void
parsec_dtd_atomic_write_order(parsec_dtd_taskpool_t *dtd_tp, const parsec_dtd_task_t *this_task,
                              parsec_dtd_tile_t *tile, int tile_op_type);

/* The same, for a caller that keeps its own state of the runs of the tile: the recorder of a graph does
 * not touch the one of the tile, which belongs to the regular insertion. */
void
parsec_dtd_atomic_write_order_with(parsec_dtd_taskpool_t *dtd_tp, const parsec_dtd_task_t *this_task,
                                   parsec_dtd_tile_t *tile, int tile_op_type,
                                   const parsec_dtd_tile_atomic_write_t *atomic_write);

/* The same, for a caller that keeps its own state of the runs of the tile (see above). The identifiers
 * of the runs are still taken from the tile. */
void
parsec_dtd_atomic_write_track_with(parsec_dtd_task_t *this_task, int flow_index, parsec_dtd_tile_t *tile,
                                   int access, parsec_dtd_tile_atomic_write_t *atomic_write);

/* Record the access of the task as the last one inserted on the tile */
void
parsec_dtd_atomic_write_track(parsec_dtd_task_t *this_task, int flow_index, parsec_dtd_tile_t *tile, int access);

/* Close the run open on the tile, if any, with its epilogue */
void
parsec_dtd_atomic_write_close_run(parsec_dtd_taskpool_t *dtd_tp, parsec_dtd_tile_t *tile);

/* Count the write of a task of a run executing on the host */
void
parsec_dtd_atomic_write_cpu_update(parsec_data_copy_t *copy);

/* Evaluate hook of the DTD chores: keeps the tasks of a run on one device */
parsec_hook_return_t
parsec_dtd_atomic_write_evaluate_chore(const parsec_task_t *task);

/*
 * Direct insert_task calls intentionally use a coarse cache key: the user
 * function pointer plus the number of data flows. Keep the arithmetic in one
 * place so callers agree on the legacy behavior, and so a future key extension
 * has a single obvious entry point.
 */
static inline uint64_t
parsec_dtd_task_class_cache_key(uintptr_t function_key, int flow_count)
{
    return (uint64_t)function_key + (uint64_t)flow_count;
}

int
parsec_dtd_taskpool_supports_device_type(parsec_taskpool_t *tp, int device_type, int require_exact);

static inline void
parsec_dtd_retain_data_copy( parsec_data_copy_t *copy )
{
    assert( copy->super.super.obj_reference_count >= 1 );
    PARSEC_DATA_COPY_RETAIN(copy);
}

static inline void
parsec_dtd_release_data_copy(parsec_data_copy_t *copy)
{
    PARSEC_DATA_COPY_RELEASE(copy);
}

/*
 * DTD keeps the readers that precede a writer on the tile. A writer waits for
 * them before it starts, and they are counted there, and not on a copy of the
 * data, because the copy a writer is handed depends on the device that wrote
 * the previous version, whose reader count that device keeps for itself.
 */
static inline int32_t
parsec_dtd_tile_reader_count(parsec_dtd_tile_t *tile)
{
    assert(NULL != tile);
    return parsec_atomic_fetch_add_int32(&tile->readers, 0);
}

static inline int32_t
parsec_dtd_tile_reader_retain(parsec_dtd_tile_t *tile)
{
    assert(NULL != tile);
    return parsec_atomic_fetch_inc_int32(&tile->readers) + 1;
}

static inline int32_t
parsec_dtd_tile_reader_release(parsec_dtd_tile_t *tile)
{
    int32_t previous;
    assert(NULL != tile);
    previous = parsec_atomic_fetch_dec_int32(&tile->readers);
    assert(previous > 0);
    return previous - 1;
}

/* The same, for the readers of a host copy: this is what a message in flight
 * and a task body keep, and DTD only looks at it. */
static inline int32_t
parsec_dtd_data_copy_reader_count(parsec_data_copy_t *data)
{
    assert(NULL != data);
    return parsec_atomic_fetch_add_int32(&data->readers, 0);
}

static inline int32_t
parsec_dtd_data_copy_reader_retain(parsec_data_copy_t *data)
{
    int32_t previous;
    assert(NULL != data);
    previous = parsec_atomic_fetch_inc_int32(&data->readers);
    assert(previous >= 0);
    return previous + 1;
}

static inline int32_t
parsec_dtd_data_copy_reader_release(parsec_data_copy_t *data)
{
    int32_t previous;
    assert(NULL != data);
    previous = parsec_atomic_fetch_dec_int32(&data->readers);
    assert(previous > 0);
    return previous - 1;
}

/***************************************************************************//**
 *
 * Function to lock last_user of a tile
 *
 * @param[in,out]   last_user
 *                      User we are trying to lock
 * @ingroup         DTD_INTERFACE_INTERNAL
 *
 ******************************************************************************/
static inline void
parsec_dtd_last_user_lock( parsec_dtd_tile_user_t *last_user )
{
    parsec_atomic_lock(&last_user->atomic_lock);
}

/***************************************************************************//**
 *
 * Function to unlock last_user of a tile
 *
 * @param[in,out]   last_user
 *                      User we are trying to unlock
 * @ingroup         DTD_INTERFACE_INTERNAL
 *
 ******************************************************************************/
static inline void
parsec_dtd_last_user_unlock( parsec_dtd_tile_user_t *last_user )
{
    parsec_atomic_unlock(&last_user->atomic_lock);
}

/***************************************************************************
 *
 *     Iterator functions for parsec_dtd_arg_iterator.
 *
 **************************************************************************/

int
parsec_dtd_iterator_arg_set_param_local(int first_arg, void *tile,
                                        int tile_op_type, void *cb_data);
int
parsec_dtd_iterator_arg_set_param_remote(int first_arg, void *tile,
                                         int tile_op_type, void *cb_data);
int
parsec_dtd_iterator_arg_get_rank(int first_arg, void *tile,
                                 int tile_op_type, void *cb_data);
int
parsec_dtd_iterator_arg_get_size(int first_arg, void *tile,
                                 int tile_op_type, void *cb_data);

END_C_DECLS

#endif  /* INSERT_FUNCTION_INTERNAL_H_HAS_BEEN_INCLUDED */
