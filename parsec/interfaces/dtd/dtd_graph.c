/**
 * Copyright (c) 2026      NVIDIA Corporation.  All rights reserved.
 */

/* **************************************************************************** */
/**
 * @file dtd_graph.c
 *
 * Record and replay of DTD task sequences.
 *
 * While a capture is open, parsec_insert_dtd_task() hands every task it has
 * just built to parsec_dtd_graph_capture_task() instead of resolving its
 * dependencies and scheduling it. The capture keeps the task object itself
 * (it already holds the parameter block, the tiles and the access modes) and
 * resolves the dependencies with the very rule DTD applies on the fly, on a
 * private per-tile state:
 *
 *   - a reader depends on the last writer of the tile (data edge);
 *   - a writer depends on the last writer (data edge) and on every reader
 *     that came after it (control edge, this is what the `readers` counter
 *     of the data copy enforces in the streaming implementation).
 *
 * Closing the capture turns the list of edges into immutable CSR tables.
 * Launching the graph resets the mutable state of every task from the
 * recorded template, adds all the tasks to the termination detector at once,
 * and schedules the tasks without predecessors. Completion of a task walks its
 * row of the successor table, forwards the data copy along the data edges and
 * decrements the counters of the successors.
 *
 * On several ranks every rank records the whole sequence, as it has to insert
 * it, and closing the capture keeps what concerns the rank: its tasks, stand-ins
 * for the tasks of other ranks that feed them, and the ranks it sends data to.
 * Launches take identifiers that are the same on all ranks, which is what the
 * activations carry.
 */

#include "parsec/parsec_config.h"

#include <stdint.h>
#include <alloca.h>
#include <stdlib.h>
#include <string.h>
#include <time.h>

#include "parsec/parsec_internal.h"
#include "parsec/scheduling.h"
#include "parsec/remote_dep.h"
#include "parsec/runtime.h"
#include "parsec/constants.h"
#include "parsec/mca/device/device.h"
#include "parsec/interfaces/dtd/insert_function.h"
#include "parsec/interfaces/dtd/insert_function_internal.h"
#include "parsec/utils/debug.h"

#define GRAPH_NO_FLOW   UINT8_MAX
#define GRAPH_NO_TASK   (-1)
#define GRAPH_NO_LABEL  INT64_MIN

typedef enum {
    GRAPH_STATE_CAPTURING = 0,
    GRAPH_STATE_READY     = 1
} parsec_dtd_graph_state_t;

/* A dependency found during the capture. */
typedef struct parsec_dtd_graph_raw_edge_s {
    int32_t  predecessor;
    int32_t  successor;
    uint8_t  predecessor_flow;  /* only meaningful when carries_data */
    uint8_t  successor_flow;    /* only meaningful when carries_data */
    uint8_t  carries_data;      /* the successor takes its data from the predecessor */
} parsec_dtd_graph_raw_edge_t;

/* Flows of a task are numbered in a 32 bit mask. */
#define GRAPH_MAX_FLOWS             32
#define GRAPH_NO_FANOUT             (-1)

/* A dependency as stored in the successor table of the finished graph. */
typedef struct parsec_dtd_graph_edge_s {
    int32_t  successor;
    uint8_t  predecessor_flow;
    uint8_t  successor_flow;
    uint8_t  carries_data;
    int32_t  fanout;            /* the output of the predecessor that several tasks take, see
                                 * parsec_dtd_graph_t::fanout_size, or GRAPH_NO_FANOUT */
} parsec_dtd_graph_edge_t;

/* What a launch must restore on a task to bring it back to its recorded state. */
typedef struct parsec_dtd_graph_task_info_s {
    int32_t   priority;          /* a body that returns AGAIN gets demoted */
    int32_t   recorded_priority; /* what the task was inserted with, the base of assigned priorities */
    int64_t   label;             /* chosen by the user to find the task again, GRAPH_NO_LABEL if none */
    uint32_t  data_fed_flows;    /* flows that receive their data from a predecessor, one bit
                                  * per flow; the other tracked flows start from the data
                                  * copy their tile holds at launch time */
    uint32_t  stand_in_flows;    /* a task of another rank that feeds a local one: the flows
                                  * whose data is expected from there */
    int32_t   global_id;         /* where the task was recorded, the same on every rank: the
                                  * identifier of a launch is the base of the launch plus this */
    uint8_t   chore_mask;
    uint8_t   has_fanout;        /* an output of the task goes to several tasks */
} parsec_dtd_graph_task_info_t;

/* Data a local task has to send to a rank when it completes, one entry per flow and rank. */
typedef struct parsec_dtd_graph_send_s {
    int32_t  rank;
    int32_t  priority;           /* of the most urgent task of the rank that waits for it */
    uint8_t  flow;
} parsec_dtd_graph_send_t;

/* The tasks that carry a label, sorted, to find them without a scan. */
typedef struct parsec_dtd_graph_label_entry_s {
    int64_t  label;
    int32_t  task_index;
} parsec_dtd_graph_label_entry_t;

/* A tile of the graph and where it sits in graph->tiles, sorted by tile. */
typedef struct parsec_dtd_graph_tile_ref_s {
    parsec_dtd_tile_t *tile;
    int32_t            index;
} parsec_dtd_graph_tile_ref_t;

/* A flow of a recorded task that names a tile. */
typedef struct parsec_dtd_graph_tile_use_s {
    int32_t  task_index;
    int32_t  flow_index;
} parsec_dtd_graph_tile_use_t;

/* What is tracked for a task when the graph is profiled: what is reported, and what is needed on
 * the way to it. Every task writes its own slot only, from the thread that runs it, except
 * received_bytes, which the thread that completes a stand-in adds to. */
typedef struct parsec_dtd_graph_profile_slot_s {
    parsec_dtd_graph_task_profile_t report;
    int64_t                         sum_ns;          /* of the durations, for the mean */
    uint64_t                        ready_ns;        /* when the task last became ready, 0 once picked up */
    volatile int64_t                received_bytes;  /* from other ranks, in the launch under way */
} parsec_dtd_graph_profile_slot_t;

/* What the capture remembers about a tile. */
typedef struct parsec_dtd_graph_tile_state_s {
    parsec_dtd_tile_t *tile;
    int32_t            last_writer;       /* task index, GRAPH_NO_TASK if none yet */
    uint8_t            last_writer_flow;
    parsec_dtd_tile_atomic_write_t atomic_write;  /* the run state the regular insertion keeps on a tile:
                                                   * only last_access and rank are used here */
    int32_t            nb_readers;        /* readers since the last writer: the tasks that read the
                                           * tile, and those of a run of ATOMIC_WRITE accesses */
    int32_t            capacity_readers;
    int32_t           *readers;           /* their task indexes */
} parsec_dtd_graph_tile_state_t;

struct parsec_dtd_graph_s {
    parsec_dtd_taskpool_t           *taskpool;
    struct parsec_dtd_graph_s       *next;          /* list of the taskpool's graphs */
    parsec_dtd_graph_state_t         state;

    /* The recorded tasks, in insertion order. On several ranks, once the capture is closed, the tasks
     * of this rank and the stand-ins for the tasks of other ranks that feed them. */
    int32_t                          nb_tasks;
    int32_t                          capacity_tasks;
    parsec_dtd_task_t              **tasks;
    parsec_dtd_graph_task_info_t    *task_info;      /* same indexing as tasks */

    /* What is recorded of the whole sequence of tasks, and what part of it runs here. Every rank
     * records all the tasks it is inserted. */
    int32_t                          nb_recorded;
    int32_t                          nb_local;       /* tasks of this rank, the ones that run */
    int32_t                          nb_stand_in_flows; /* data activations a launch waits for */
    int32_t                         *send_start;     /* nb_tasks + 1 offsets in sends, NULL if none */
    parsec_dtd_graph_send_t         *sends;

    /* Dependencies found so far (capture only). */
    int32_t                          nb_raw_edges;
    int32_t                          capacity_raw_edges;
    parsec_dtd_graph_raw_edge_t     *raw_edges;

    /* Open addressing table tile -> state (capture only). */
    parsec_dtd_graph_tile_state_t  **tile_states;
    size_t                           nb_tile_slots;
    size_t                           nb_tile_states;

    /* The tiles the graph keeps alive, one reference each. */
    int32_t                          nb_tiles;
    int32_t                          capacity_tiles;
    parsec_dtd_tile_t              **tiles;

    /* The finished graph. */
    int32_t                         *in_degree;      /* per task */
    int32_t                         *successor_start;/* nb_tasks + 1 offsets in successors */
    parsec_dtd_graph_edge_t         *successors;
    int32_t                          nb_edges;
    int32_t                          nb_roots;
    int32_t                         *roots;          /* tasks without predecessor */

    /* An output that several tasks take is handed over as a group: the producer pins the copy once
     * for all of them, and the last of them to complete gives it back, so that the counters of the
     * copy are not fought for by every successor, twice. One entry per such output. */
    int32_t                          nb_fanouts;
    int32_t                         *fanout_size;    /* tasks that take the output */
    int32_t                         *fanout_readers; /* those of them that only read it */
    volatile int32_t                *fanout_remaining; /* of the current launch, those that have not completed */
    parsec_data_copy_t             **fanout_copy;    /* the copy handed over by the current launch */
    volatile int32_t                *fanout_swapped; /* of the tasks that took it, those that were moved off it */
    int32_t                         *flow_fanout_start; /* nb_tasks + 1 offsets in flow_fanout */
    int32_t                         *flow_fanout;    /* per flow of a task, the output it takes, if grouped */
    parsec_data_copy_t             **handed_copy;    /* like flow_fanout: the copy the current launch pinned
                                                      * for the flow. What the runtime later leaves in data_in
                                                      * may be another one: a task that runs on the host is moved
                                                      * from a device copy to its host mirror. */

    /* Built when first needed, once the graph is finished (it is immutable):
     * the labeled tasks, and for every tile of graph->tiles the flows that name it. */
    int64_t                          pending_label;  /* for the next task recorded */
    int32_t                          nb_labeled;
    int32_t                          nb_recorded_labels;
    int64_t                         *recorded_labels;/* every label recorded, sorted, when a rank keeps only
                                                      * some of the tasks: the others are not an error */
    parsec_dtd_graph_label_entry_t  *label_index;
    int                              label_index_built;
    parsec_dtd_graph_tile_ref_t     *tile_refs;      /* NULL when it has to be rebuilt */
    int32_t                         *tile_use_start; /* nb_tiles + 1 offsets in tile_uses */
    parsec_dtd_graph_tile_use_t     *tile_uses;

    /* Tasks of the current launch that have not completed yet. Also used to
     * hold the graph while its priorities are being rewritten (-1). */
    volatile int32_t                 remaining;

    /* Execution times, measured at launch when timing is enabled. A task writes
     * its own slot only, from the thread that runs it. */
    volatile int32_t                 timing_enabled;
    uint64_t                        *start_ns;       /* when the task last began its body, 0 if not running */
    int64_t                         *measured_ns;    /* duration of the last run of each task, -1 if never measured */

    /* What the tasks cost and where they ran, when profiling is enabled. It needs the timing above. */
    volatile int32_t                 profile_enabled;
    parsec_dtd_graph_profile_slot_t *profile;        /* nb_tasks + 1, NULL until first enabled */
    int8_t                          *flow_source;    /* like flow_fanout: device that held the latest version
                                                      * of the data of a flow when its task started, -1 if none */
    int64_t                         *edge_bytes;     /* nb_edges + 1: what each dependency carried, 0 if no data */
    uint64_t                         launch_ns;      /* when the launch under way began */

    /* Where an optimizer wants a task to run, -1 to let the runtime choose. NULL until used. */
    int16_t                         *forced_device;

    /* The tasks of this rank are numbered among themselves for the user: the recorded order, minus
     * the stand-ins. NULL when there are no stand-ins, and the two numberings are the same. */
    int32_t                         *public_to_internal;
    int32_t                         *internal_to_public;   /* -1 for a stand-in */
};

/* **************************************************************************** */
/* Small helpers                                                                */
/* **************************************************************************** */

static void *
graph_grow(void *array, int32_t *capacity, int32_t needed, size_t element_size)
{
    if( needed <= *capacity ) {
        return array;
    }
    int32_t new_capacity = (0 == *capacity) ? 64 : *capacity;
    while( new_capacity < needed ) {
        new_capacity *= 2;
    }
    void *grown = realloc(array, (size_t)new_capacity * element_size);
    if( NULL == grown ) {
        parsec_fatal("DTD graph: out of memory growing a table to %d entries\n", new_capacity);
    }
    *capacity = new_capacity;
    return grown;
}

static inline int
graph_flow_is_tracked(const parsec_dtd_flow_info_t *flow)
{
    return (NULL != flow->tile) && !(flow->op_type & PARSEC_DONT_TRACK);
}

/* A copy is held for the task that is going to work on it: kept alive, and, for a reader, counted
 * among the readers of the tile, as DTD does, which is what keeps a writer from starting on it
 * (the graph orders them too). The readers are not counted on the copy: it may be one of a device,
 * which arbitrates its own accesses, and a count there would keep it from being evicted for as
 * long as the reader has not run. The two are given back at different times, see
 * parsec_dtd_graph_release_deps() and parsec_dtd_graph_release_data(). */
static inline void
graph_pin_copy(parsec_data_copy_t *copy, const parsec_dtd_flow_info_t *flow)
{
    parsec_dtd_retain_data_copy(copy);
    if( PARSEC_INPUT == (flow->op_type & PARSEC_GET_OP_TYPE) ) {
        (void)parsec_dtd_tile_reader_retain(flow->tile);
    }
}

/* The same as nb_references calls of graph_pin_copy(), nb_readers of which on a reader. A copy that
 * many tasks take from the same producer is touched twice, not twice per successor: with the
 * successors on several cores the counters of the copy are what they would otherwise all fight for. */
static inline void
graph_pin_copy_many(parsec_data_copy_t *copy, parsec_dtd_tile_t *tile, int32_t nb_references, int32_t nb_readers)
{
    assert(copy->super.super.obj_reference_count >= 1);
    (void)parsec_obj_update((parsec_object_t *)copy, nb_references);
    if( nb_readers > 0 ) {
        (void)parsec_atomic_fetch_add_int32(&tile->readers, nb_readers);
    }
}

static inline int
graph_op_is_writer(int op_type)
{
    int access = op_type & PARSEC_GET_OP_TYPE;
    return (PARSEC_INOUT == access) || (PARSEC_OUTPUT == access);
}

/* **************************************************************************** */
/* Tile table                                                                   */
/* **************************************************************************** */

static inline size_t
graph_tile_hash(const parsec_dtd_tile_t *tile)
{
    uint64_t mixed = (uint64_t)(uintptr_t)tile >> 4;
    mixed *= 0x9E3779B97F4A7C15ULL;
    return (size_t)(mixed ^ (mixed >> 29));
}

static void
graph_tile_table_insert_slot(parsec_dtd_graph_tile_state_t **slots, size_t nb_slots,
                             parsec_dtd_graph_tile_state_t *state)
{
    size_t slot = graph_tile_hash(state->tile) & (nb_slots - 1);
    while( NULL != slots[slot] ) {
        slot = (slot + 1) & (nb_slots - 1);
    }
    slots[slot] = state;
}

static void
graph_tile_table_grow(parsec_dtd_graph_t *graph)
{
    size_t new_nb_slots = (0 == graph->nb_tile_slots) ? 256 : 2 * graph->nb_tile_slots;
    parsec_dtd_graph_tile_state_t **new_slots =
        (parsec_dtd_graph_tile_state_t **)calloc(new_nb_slots, sizeof(*new_slots));
    if( NULL == new_slots ) {
        parsec_fatal("DTD graph: out of memory growing the tile table\n");
    }
    for( size_t slot = 0; slot < graph->nb_tile_slots; slot++ ) {
        if( NULL != graph->tile_states[slot] ) {
            graph_tile_table_insert_slot(new_slots, new_nb_slots, graph->tile_states[slot]);
        }
    }
    free(graph->tile_states);
    graph->tile_states = new_slots;
    graph->nb_tile_slots = new_nb_slots;
}

/* Find the state of a tile the capture has already seen, NULL otherwise. */
static parsec_dtd_graph_tile_state_t *
graph_tile_state_find(const parsec_dtd_graph_t *graph, const parsec_dtd_tile_t *tile)
{
    if( 0 == graph->nb_tile_slots ) {
        return NULL;
    }
    size_t slot = graph_tile_hash(tile) & (graph->nb_tile_slots - 1);
    while( NULL != graph->tile_states[slot] ) {
        if( graph->tile_states[slot]->tile == tile ) {
            return graph->tile_states[slot];
        }
        slot = (slot + 1) & (graph->nb_tile_slots - 1);
    }
    return NULL;
}

/* Find the state of a tile, creating it (and taking a reference on the tile)
 * the first time the capture sees it. */
static parsec_dtd_graph_tile_state_t *
graph_tile_state(parsec_dtd_graph_t *graph, parsec_dtd_tile_t *tile)
{
    parsec_dtd_graph_tile_state_t *known = graph_tile_state_find(graph, tile);
    if( NULL != known ) {
        return known;
    }
    if( 2 * (graph->nb_tile_states + 1) > graph->nb_tile_slots ) {
        graph_tile_table_grow(graph);
    }
    size_t slot = graph_tile_hash(tile) & (graph->nb_tile_slots - 1);
    while( NULL != graph->tile_states[slot] ) {
        slot = (slot + 1) & (graph->nb_tile_slots - 1);
    }

    if( FLUSHED == tile->flushed ) {
        parsec_fatal("DTD graph: a task uses a tile that has already been flushed\n");
    }
    parsec_dtd_graph_tile_state_t *state =
        (parsec_dtd_graph_tile_state_t *)calloc(1, sizeof(*state));
    if( NULL == state ) {
        parsec_fatal("DTD graph: out of memory tracking a tile\n");
    }
    state->tile = tile;
    parsec_dtd_tile_atomic_write_init(&state->atomic_write);
    state->last_writer = GRAPH_NO_TASK;
    state->last_writer_flow = GRAPH_NO_FLOW;
    graph->tile_states[slot] = state;
    graph->nb_tile_states++;

    /* The graph keeps every tile it touches alive until it is destroyed. */
    graph->tiles = (parsec_dtd_tile_t **)graph_grow(graph->tiles, &graph->capacity_tiles,
                                                    graph->nb_tiles + 1, sizeof(*graph->tiles));
    graph->tiles[graph->nb_tiles++] = tile;
    parsec_dtd_tile_retain(tile);
    return state;
}

static void
graph_add_edge(parsec_dtd_graph_t *graph, int32_t predecessor, uint8_t predecessor_flow,
               int32_t successor, uint8_t successor_flow, int carries_data)
{
    graph->raw_edges = (parsec_dtd_graph_raw_edge_t *)graph_grow(graph->raw_edges,
                                                &graph->capacity_raw_edges,
                                                graph->nb_raw_edges + 1,
                                                sizeof(*graph->raw_edges));
    parsec_dtd_graph_raw_edge_t *edge = &graph->raw_edges[graph->nb_raw_edges++];
    edge->predecessor      = predecessor;
    edge->successor        = successor;
    edge->predecessor_flow = predecessor_flow;
    edge->successor_flow   = successor_flow;
    edge->carries_data     = (uint8_t)(0 != carries_data);
    if( carries_data ) {
        graph->task_info[successor].data_fed_flows |= (1U << successor_flow);
    }
}

/* **************************************************************************** */
/* Capture                                                                      */
/* **************************************************************************** */

int
parsec_dtd_graph_begin_capture(parsec_taskpool_t *taskpool)
{
    if( NULL == taskpool || PARSEC_TASKPOOL_TYPE_DTD != taskpool->taskpool_type ||
        NULL == taskpool->context ) {
        return PARSEC_ERR_BAD_PARAM;
    }
    parsec_dtd_taskpool_t *dtd_tp = (parsec_dtd_taskpool_t *)taskpool;
    if( NULL != dtd_tp->graph_capture ) {
        return PARSEC_ERR_EXISTS;
    }
    parsec_dtd_graph_t *graph = (parsec_dtd_graph_t *)calloc(1, sizeof(*graph));
    if( NULL == graph ) {
        return PARSEC_ERR_OUT_OF_RESOURCE;
    }
    graph->taskpool = dtd_tp;
    graph->pending_label = GRAPH_NO_LABEL;
    graph->state = GRAPH_STATE_CAPTURING;
    dtd_tp->graph_capture = graph;
    return PARSEC_SUCCESS;
}

/* What a regular insertion puts in front of a task, recorded the same way, from the same kind of
 * state, and before the task: the fences of the runs of PARSEC_ATOMIC_WRITE accesses (the empty
 * prologue and epilogue tasks), and, on several ranks, the task that gives a tile its first user
 * on the rank that owns it when the first access comes from another rank or only reads.
 *
 * A recorded run is ordered as an inserted one: the members of a run depend on what came before
 * it and are not ordered among themselves, and whatever follows the run depends on its epilogue,
 * which waits for all of them. */
static void
graph_insert_prerequisites(parsec_dtd_taskpool_t *dtd_tp, parsec_dtd_graph_t *graph,
                           parsec_dtd_task_t *task)
{
    const parsec_task_class_t *task_class = task->super.task_class;
    const int is_fence = parsec_dtd_is_atomic_write_fence((const parsec_dtd_task_class_t *)task_class);
    const int distributed = dtd_tp->super.context->nb_nodes > 1;

    for( int flow_index = 0; flow_index < task_class->nb_flows; flow_index++ ) {
        parsec_dtd_flow_info_t *flow = FLOW_OF(task, flow_index);
        if( !graph_flow_is_tracked(flow) || FLUSHED == flow->tile->flushed ) {
            continue;  /* the second one is reported with the task */
        }
        parsec_dtd_graph_tile_state_t *state = graph_tile_state(graph, flow->tile);
        const int access = flow->op_type & PARSEC_GET_OP_TYPE;
        /* A label is meant for the task of the user, not for what is added to it. */
        const int64_t pending_label = graph->pending_label;
        graph->pending_label = GRAPH_NO_LABEL;
        if( !is_fence ) {
            /* The flush names no arena in its access, and the fence it needs (the epilogue of a run)
             * has to move the data with the datatype of the tile, as a regular flush does. */
            int op_type = flow->op_type;
            if( PARSEC_DTD_FLUSH_TC_ID == task_class->task_class_id && flow->tile->arena_index >= 0 ) {
                op_type = (op_type & ~PARSEC_GET_REGION_INFO) | flow->tile->arena_index;
            }
            parsec_dtd_atomic_write_order_with(dtd_tp, task, flow->tile, op_type, &state->atomic_write);
        }
        if( distributed && GRAPH_NO_TASK == state->last_writer && 0 == state->nb_readers &&
            (task->rank != flow->tile->rank || PARSEC_INPUT == access || PARSEC_ATOMIC_WRITE == access) ) {
            parsec_dtd_insert_fake_first_out(&dtd_tp->super, flow->tile, flow->op_type);
        }
        graph->pending_label = pending_label;
    }
}

void
parsec_dtd_graph_capture_task(parsec_dtd_taskpool_t *dtd_tp, parsec_dtd_task_t *task)
{
    parsec_dtd_graph_t *graph = dtd_tp->graph_capture;
    const parsec_task_class_t *task_class = task->super.task_class;
    assert(NULL != graph);

    graph_insert_prerequisites(dtd_tp, graph, task);

    const int32_t task_index = graph->nb_tasks;
    if( task_index + 1 > graph->capacity_tasks ) {
        /* Both tables always have the same capacity. */
        int32_t tasks_capacity = graph->capacity_tasks;
        graph->tasks = (parsec_dtd_task_t **)graph_grow(graph->tasks, &tasks_capacity,
                                                        task_index + 1, sizeof(*graph->tasks));
        graph->task_info = (parsec_dtd_graph_task_info_t *)graph_grow(graph->task_info,
                                                        &graph->capacity_tasks,
                                                        task_index + 1, sizeof(*graph->task_info));
    }
    graph->tasks[task_index] = task;
    graph->task_info[task_index].priority = task->super.priority;
    graph->task_info[task_index].recorded_priority = task->super.priority;
    graph->task_info[task_index].label = graph->pending_label;
    graph->pending_label = GRAPH_NO_LABEL;
    graph->task_info[task_index].chore_mask = task->super.chore_mask;
    graph->task_info[task_index].data_fed_flows = 0;
    graph->task_info[task_index].stand_in_flows = 0;
    graph->task_info[task_index].has_fanout = 0;
    graph->task_info[task_index].global_id = task_index;
    graph->nb_tasks++;

    task->graph = graph;
    task->graph_index = task_index;
    /* The task never goes back to its mempool until the graph is destroyed, so
     * none of the references DTD takes for its own chain tracking apply. */
    task->super.super.super.obj_reference_count = 1;

    for( int flow_index = 0; flow_index < task_class->nb_flows; flow_index++ ) {
        parsec_dtd_flow_info_t *flow = FLOW_OF(task, flow_index);
        if( NULL == flow->tile ) {
            continue;
        }
        if( FLUSHED == flow->tile->flushed ) {
            parsec_fatal("DTD graph: task '%s' uses a tile that has already been flushed\n",
                         task_class->name);
        }

        parsec_dtd_graph_tile_state_t *state = graph_tile_state(graph, flow->tile);
        if( parsec_dtd_task_is_local(task) ) {
            /* A local task holds the tiles it uses until it is released (see
             * parsec_dtd_set_params_of_task()). A task of a graph is not released until the graph is
             * destroyed, and the graph holds a reference on each of its tiles, which is the one that
             * keeps them: this one is given back. */
            (void)parsec_atomic_fetch_dec_int32(&flow->tile->super.super.obj_reference_count);
        }
        if( !graph_flow_is_tracked(flow) ) {
            continue;  /* the user manages the ordering of this one */
        }

        /* What a regular insertion does to the tile and the flow, which a distributed dependency
         * needs to know the datatype of the data. */
        if( -1 == flow->tile->arena_index ) {
            flow->tile->arena_index = (int16_t)(flow->op_type & PARSEC_GET_REGION_INFO);
        }
        if( PARSEC_DTD_FLUSH_TC_ID == task_class->task_class_id ) {
            /* The flush has no region in its access, it takes the datatype of the tile (regular
             * insertion does the same). Reading it from the access gives the first arena, which
             * is right only when the tile uses that one. */
            flow->arena_index = flow->tile->arena_index;
        } else {
            flow->arena_index = (int16_t)(flow->op_type & PARSEC_GET_REGION_INFO);
        }

        for( int earlier = 0; earlier < flow_index; earlier++ ) {
            if( graph_flow_is_tracked(FLOW_OF(task, earlier)) &&
                FLOW_OF(task, earlier)->tile == flow->tile ) {
                parsec_fatal("DTD graph: task '%s' uses the same tile in flows %d and %d, "
                             "this cannot be captured yet\n",
                             task_class->name, earlier, flow_index);
            }
        }

        if( graph_op_is_writer(flow->op_type) ) {
            if( GRAPH_NO_TASK != state->last_writer ) {
                graph_add_edge(graph, state->last_writer, state->last_writer_flow,
                               task_index, (uint8_t)flow_index, 1);
            }
            for( int32_t reader = 0; reader < state->nb_readers; reader++ ) {
                graph_add_edge(graph, state->readers[reader], GRAPH_NO_FLOW,
                               task_index, (uint8_t)flow_index, 0);
            }
            state->last_writer = task_index;
            state->last_writer_flow = (uint8_t)flow_index;
            state->nb_readers = 0;
        } else {  /* a reader, or a member of a run of ATOMIC_WRITE accesses */
            if( GRAPH_NO_TASK != state->last_writer ) {
                graph_add_edge(graph, state->last_writer, state->last_writer_flow,
                               task_index, (uint8_t)flow_index, 1);
            }
            state->readers = (int32_t *)graph_grow(state->readers, &state->capacity_readers,
                                                   state->nb_readers + 1, sizeof(int32_t));
            state->readers[state->nb_readers++] = task_index;
        }
        /* What the regular insertion tracks for the runs, as the access is now the last one. This
         * also gives the members of a run, and the epilogue, the run they belong to: the device they
         * must share is latched under that identifier when the first of them is selected. */
        parsec_dtd_atomic_write_track_with(task, flow_index, flow->tile, flow->op_type & PARSEC_GET_OP_TYPE,
                                           &state->atomic_write);
    }
}

static void
graph_record_flush_task(parsec_dtd_taskpool_t *dtd_tp, parsec_dtd_tile_t *tile, int32_t rank)
{
    const parsec_task_class_t *flush_class = dtd_tp->super.task_classes_array[PARSEC_DTD_FLUSH_TC_ID];
    parsec_dtd_task_t *flush_task = parsec_dtd_create_and_initialize_task(dtd_tp,
                                        (parsec_task_class_t *)flush_class, rank);
    flush_task->super.priority = 0;
    flush_task->super.chore_mask = 1;  /* the flush class has a single incarnation */
    int flow_index = 0;
    parsec_dtd_set_params_of_task(flush_task, tile, PARSEC_INOUT, &flow_index, NULL, NULL, PASSED_BY_REF);
    FLOW_OF(flush_task, 0)->arena_index = tile->arena_index;
    parsec_dtd_graph_capture_task(dtd_tp, flush_task);
}

int
parsec_dtd_graph_capture_flush(parsec_dtd_graph_t *graph, parsec_dtd_tile_t *tile)
{
    parsec_dtd_taskpool_t *dtd_tp = graph->taskpool;

    /* A tile the graph never touched has nothing to be ordered against here:
     * the regular flush handles it, outside of the graph. */
    if( NULL == graph_tile_state_find(graph, tile) ) {
        return 0;
    }

    /* The flush is a task like any other that writes the tile: it is ordered
     * after the last writer and after every reader that followed it, which is
     * all the data copy dependencies there are. On one process its body has
     * nothing to move, but the node marks the last use of the tile. On several
     * ranks the data has to come back to the rank that owns the tile, and the flush
     * is a pair as in a regular insertion: the first runs where the last writer
     * ran (when that is not the owner) and hands the data to the second, on the owner. */
    int32_t first_rank = -1;
    const int32_t owner_rank = tile->rank;
    const int32_t last_writer = graph_tile_state_find(graph, tile)->last_writer;
    if( dtd_tp->super.context->nb_nodes > 1 ) {
        if( GRAPH_NO_TASK != last_writer && graph->tasks[last_writer]->rank != owner_rank ) {
            first_rank = graph->tasks[last_writer]->rank;
        }
    } else {
        first_rank = dtd_tp->super.context->my_rank;
    }
    /* A label set for the next task is meant for a task of the user, not for these. */
    const int64_t pending_label = graph->pending_label;
    graph->pending_label = GRAPH_NO_LABEL;
    if( first_rank >= 0 ) {
        graph_record_flush_task(dtd_tp, tile, first_rank);
    }
    if( dtd_tp->super.context->nb_nodes > 1 && GRAPH_NO_TASK != last_writer ) {
        graph_record_flush_task(dtd_tp, tile, owner_rank);
    }
    graph->pending_label = pending_label;

    /* What a flush does once, as opposed to at every launch: the tile is out of
     * the data collection from now on, and no further task may use it. The
     * graph keeps the tile alive for as long as it can be launched. */
    tile->flushed = FLUSHED;
    parsec_dtd_tile_remove(tile->dc, tile->key);
    /* The flush gives back the reference of the owner of the tile (see parsec_dtd_tile_release()), as
     * the regular one does. The graph holds one of its own on every tile it touches: that one keeps the
     * tile for the launches to come. */
    parsec_dtd_tile_release(tile);

    /* A task of the regular insertion that wrote the tile before the capture keeps a
     * reference on itself until the next owner takes over, and a regular flush is that
     * next owner. Here the flush is a node of the graph, which is not chained to the
     * tile's history: nothing will ever take over, so the reference is given back now.
     * The taskpool is quiescent when the capture begins, so the task has completed. */
    parsec_dtd_task_t *previous_writer = tile->last_writer.task;
    if( NULL != previous_writer && NULL == previous_writer->graph &&
        parsec_dtd_task_is_local(previous_writer) &&
        (PARSEC_INOUT == (tile->last_writer.op_type & PARSEC_GET_OP_TYPE) ||
         PARSEC_OUTPUT == (tile->last_writer.op_type & PARSEC_GET_OP_TYPE)) ) {
        tile->last_writer.task = NULL;
        tile->last_writer.alive = TASK_IS_NOT_ALIVE;
        tile->last_user.task = NULL;
        tile->last_user.alive = TASK_IS_NOT_ALIVE;
        parsec_dtd_release_local_task(previous_writer);
    }
    return 1;
}

/* The scheduler takes ready tasks in the order it is handed them: its local
 * buffer is small (a few tasks per core), what does not fit goes to an overflow
 * queue served in arrival order. A priority only helps if the most urgent tasks
 * come first. The roots and the successors of every task are therefore kept
 * sorted by decreasing priority, here, once, instead of at every launch. */
typedef struct parsec_dtd_graph_sort_key_s {
    int32_t priority;
    int32_t position;  /* where the item was, to keep ties in their order */
} parsec_dtd_graph_sort_key_t;

static int
graph_sort_key_compare(const void *left, const void *right)
{
    const parsec_dtd_graph_sort_key_t *first = (const parsec_dtd_graph_sort_key_t *)left;
    const parsec_dtd_graph_sort_key_t *second = (const parsec_dtd_graph_sort_key_t *)right;
    if( first->priority != second->priority ) {
        return (first->priority > second->priority) ? -1 : 1;
    }
    return (first->position > second->position) - (first->position < second->position);
}

static void
graph_sort_ready_order(parsec_dtd_graph_t *graph)
{
    const int32_t nb_tasks = graph->nb_tasks;
    int32_t longest_row = graph->nb_roots;
    for( int32_t task_index = 0; task_index < nb_tasks; task_index++ ) {
        const int32_t row_length = graph->successor_start[task_index + 1] - graph->successor_start[task_index];
        if( row_length > longest_row ) {
            longest_row = row_length;
        }
    }
    if( longest_row < 2 ) {
        return;
    }
    parsec_dtd_graph_sort_key_t *keys = (parsec_dtd_graph_sort_key_t *)malloc((size_t)longest_row * sizeof(*keys));
    parsec_dtd_graph_edge_t *edges_before = (parsec_dtd_graph_edge_t *)malloc((size_t)longest_row * sizeof(*edges_before));
    if( NULL == keys || NULL == edges_before ) {
        parsec_fatal("DTD graph: out of memory ordering the ready tasks\n");
    }

    for( int32_t task_index = 0; task_index < nb_tasks; task_index++ ) {
        parsec_dtd_graph_edge_t *row = &graph->successors[graph->successor_start[task_index]];
        const int32_t row_length = graph->successor_start[task_index + 1] - graph->successor_start[task_index];
        if( row_length < 2 ) {
            continue;
        }
        for( int32_t item = 0; item < row_length; item++ ) {
            keys[item].priority = graph->task_info[row[item].successor].priority;
            keys[item].position = item;
            edges_before[item] = row[item];
        }
        qsort(keys, (size_t)row_length, sizeof(*keys), graph_sort_key_compare);
        for( int32_t item = 0; item < row_length; item++ ) {
            row[item] = edges_before[keys[item].position];
        }
    }

    if( graph->nb_roots >= 2 ) {
        int32_t *roots_before = (int32_t *)malloc((size_t)graph->nb_roots * sizeof(int32_t));
        if( NULL == roots_before ) {
            parsec_fatal("DTD graph: out of memory ordering the ready tasks\n");
        }
        for( int32_t item = 0; item < graph->nb_roots; item++ ) {
            keys[item].priority = graph->task_info[graph->roots[item]].priority;
            keys[item].position = item;
            roots_before[item] = graph->roots[item];
        }
        qsort(keys, (size_t)graph->nb_roots, sizeof(*keys), graph_sort_key_compare);
        for( int32_t item = 0; item < graph->nb_roots; item++ ) {
            graph->roots[item] = roots_before[keys[item].position];
        }
        free(roots_before);
    }
    free(edges_before);
    free(keys);
}

static void
graph_release_capture_state(parsec_dtd_graph_t *graph)
{
    for( size_t slot = 0; slot < graph->nb_tile_slots; slot++ ) {
        parsec_dtd_graph_tile_state_t *state = graph->tile_states[slot];
        if( NULL != state ) {
            free(state->readers);
            free(state);
        }
    }
    free(graph->tile_states);
    graph->tile_states = NULL;
    graph->nb_tile_slots = graph->nb_tile_states = 0;
    free(graph->raw_edges);
    graph->raw_edges = NULL;
    graph->nb_raw_edges = graph->capacity_raw_edges = 0;
}

/* On several ranks every rank has recorded the whole sequence of tasks, and keeps what concerns it:
 *   - its own tasks, with the dependencies among them, the control ones as well;
 *   - a stand-in for each task of another rank that sends data to one of its tasks, with those
 *     data dependencies: this is where the activation of the communication engine lands at launch;
 *   - for each of its tasks, the ranks the data of a flow goes to, which is what it sends when it
 *     completes (one activation per flow, whatever the number of tasks that wait for it there).
 * A dependency between two tasks of other ranks, and a control dependency across ranks, concern nobody
 * here: a writer does not need to wait for a remote reader, as the activation that feeds that
 * reader counts as a reader of the data and keeps a local writer away from it until it is done. */
typedef struct parsec_dtd_graph_send_item_s {
    int32_t                     task;     /* before the tasks are renumbered */
    parsec_dtd_graph_send_t     send;
} parsec_dtd_graph_send_item_t;

static int
graph_send_item_compare(const void *left, const void *right)
{
    const parsec_dtd_graph_send_item_t *first = (const parsec_dtd_graph_send_item_t *)left;
    const parsec_dtd_graph_send_item_t *second = (const parsec_dtd_graph_send_item_t *)right;
    if( first->task != second->task ) {
        return (first->task > second->task) ? 1 : -1;
    }
    if( first->send.flow != second->send.flow ) {
        return (first->send.flow > second->send.flow) ? 1 : -1;
    }
    return (first->send.rank > second->send.rank) - (first->send.rank < second->send.rank);
}

static int
graph_label_compare(const void *left, const void *right)
{
    const int64_t first = *(const int64_t *)left;
    const int64_t second = *(const int64_t *)right;
    return (first > second) - (first < second);
}

static void
graph_prune(parsec_dtd_graph_t *graph)
{
    const int32_t nb_recorded = graph->nb_tasks;
    int32_t *new_index = (int32_t *)malloc(((size_t)nb_recorded + 1) * sizeof(int32_t));
    uint32_t *feeds_flows = (uint32_t *)calloc((size_t)nb_recorded + 1, sizeof(uint32_t));
    parsec_dtd_graph_send_item_t *items = (parsec_dtd_graph_send_item_t *)malloc(
        ((size_t)graph->nb_raw_edges + 1) * sizeof(*items));
    if( NULL == new_index || NULL == feeds_flows || NULL == items ) {
        parsec_fatal("DTD graph: out of memory pruning the graph\n");
    }

    /* A label belongs to the whole sequence, whichever rank the task runs on. */
    graph->recorded_labels = (int64_t *)malloc(((size_t)nb_recorded + 1) * sizeof(int64_t));
    if( NULL == graph->recorded_labels ) {
        parsec_fatal("DTD graph: out of memory pruning the graph\n");
    }
    for( int32_t task_index = 0; task_index < nb_recorded; task_index++ ) {
        if( GRAPH_NO_LABEL != graph->task_info[task_index].label ) {
            graph->recorded_labels[graph->nb_recorded_labels++] = graph->task_info[task_index].label;
        }
    }
    qsort(graph->recorded_labels, (size_t)graph->nb_recorded_labels, sizeof(int64_t), graph_label_compare);

    /* The tasks of other ranks that feed a task of this one, and the data this one sends away. */
    int32_t nb_items = 0;
    for( int32_t edge_index = 0; edge_index < graph->nb_raw_edges; edge_index++ ) {
        const parsec_dtd_graph_raw_edge_t *edge = &graph->raw_edges[edge_index];
        const int predecessor_local = parsec_dtd_task_is_local(graph->tasks[edge->predecessor]);
        const int successor_local = parsec_dtd_task_is_local(graph->tasks[edge->successor]);
        if( !edge->carries_data ) {
            continue;
        }
        if( !predecessor_local && successor_local ) {
            feeds_flows[edge->predecessor] |= (1U << edge->predecessor_flow);
        } else if( predecessor_local && !successor_local ) {
            items[nb_items].task = edge->predecessor;
            items[nb_items].send.flow = edge->predecessor_flow;
            items[nb_items].send.rank = graph->tasks[edge->successor]->rank;
            items[nb_items].send.priority = graph->task_info[edge->successor].priority;
            nb_items++;
        }
    }

    /* One entry per flow and rank, with the priority of the most urgent task that waits there. */
    qsort(items, (size_t)nb_items, sizeof(*items), graph_send_item_compare);
    int32_t nb_sends = 0;
    for( int32_t item = 0; item < nb_items; item++ ) {
        if( nb_sends > 0 && 0 == graph_send_item_compare(&items[nb_sends - 1], &items[item]) ) {
            if( items[item].send.priority > items[nb_sends - 1].send.priority ) {
                items[nb_sends - 1].send.priority = items[item].send.priority;
            }
        } else {
            items[nb_sends++] = items[item];
        }
    }

    /* Renumber what is kept (in the recorded order, which is still a topological one). */
    int32_t nb_kept = 0;
    graph->nb_local = 0;
    graph->nb_stand_in_flows = 0;
    for( int32_t task_index = 0; task_index < nb_recorded; task_index++ ) {
        parsec_dtd_task_t *task = graph->tasks[task_index];
        const int local = parsec_dtd_task_is_local(task);
        if( !local && 0 == feeds_flows[task_index] ) {
            new_index[task_index] = -1;
            task->graph = NULL;
            task->super.super.super.obj_reference_count = 1;
            parsec_thread_mempool_free(task->mempool_owner, task);
            continue;
        }
        new_index[task_index] = nb_kept;
        graph->tasks[nb_kept] = task;
        graph->task_info[nb_kept] = graph->task_info[task_index];
        graph->task_info[nb_kept].stand_in_flows = feeds_flows[task_index];
        task->graph_index = nb_kept;
        if( local ) {
            graph->nb_local++;
        } else {
            graph->nb_stand_in_flows += __builtin_popcount(feeds_flows[task_index]);
        }
        nb_kept++;
    }
    graph->nb_recorded = nb_recorded;
    graph->nb_tasks = nb_kept;

    int32_t nb_kept_edges = 0;
    for( int32_t edge_index = 0; edge_index < graph->nb_raw_edges; edge_index++ ) {
        parsec_dtd_graph_raw_edge_t edge = graph->raw_edges[edge_index];
        if( new_index[edge.predecessor] < 0 || new_index[edge.successor] < 0 ) {
            continue;
        }
        const int predecessor_local = (0 == graph->task_info[new_index[edge.predecessor]].stand_in_flows);
        const int successor_local = (0 == graph->task_info[new_index[edge.successor]].stand_in_flows);
        if( !successor_local || (!predecessor_local && !edge.carries_data) ) {
            continue;  /* nothing here waits for what a task of another rank runs, or for the control of one */
        }
        edge.predecessor = new_index[edge.predecessor];
        edge.successor = new_index[edge.successor];
        graph->raw_edges[nb_kept_edges++] = edge;
    }
    graph->nb_raw_edges = nb_kept_edges;

    if( nb_sends > 0 ) {
        graph->send_start = (int32_t *)calloc((size_t)nb_kept + 1, sizeof(int32_t));
        graph->sends = (parsec_dtd_graph_send_t *)malloc((size_t)nb_sends * sizeof(*graph->sends));
        if( NULL == graph->send_start || NULL == graph->sends ) {
            parsec_fatal("DTD graph: out of memory pruning the graph\n");
        }
        for( int32_t send = 0; send < nb_sends; send++ ) {
            graph->send_start[new_index[items[send].task] + 1]++;
            graph->sends[send] = items[send].send;
        }
        for( int32_t task_index = 0; task_index < nb_kept; task_index++ ) {
            graph->send_start[task_index + 1] += graph->send_start[task_index];
        }
    }
    free(items);
    free(feeds_flows);
    free(new_index);
}

/* Find the outputs that several tasks take, and number them. Called once the successor table is
 * built; the graph does not change after that. */
static void
graph_group_fanouts(parsec_dtd_graph_t *graph)
{
    const int32_t nb_tasks = graph->nb_tasks;

    graph->flow_fanout_start = (int32_t *)malloc(((size_t)nb_tasks + 1) * sizeof(int32_t));
    if( NULL == graph->flow_fanout_start ) {
        parsec_fatal("DTD graph: out of memory grouping the outputs\n");
    }
    graph->flow_fanout_start[0] = 0;
    for( int32_t task_index = 0; task_index < nb_tasks; task_index++ ) {
        graph->flow_fanout_start[task_index + 1] = graph->flow_fanout_start[task_index] +
                                                   graph->tasks[task_index]->super.task_class->nb_flows;
    }
    const size_t nb_flows = (size_t)graph->flow_fanout_start[nb_tasks];
    graph->flow_fanout = (int32_t *)malloc((nb_flows + 1) * sizeof(int32_t));
    if( NULL == graph->flow_fanout ) {
        parsec_fatal("DTD graph: out of memory grouping the outputs\n");
    }
    for( size_t flow_slot = 0; flow_slot < nb_flows; flow_slot++ ) {
        graph->flow_fanout[flow_slot] = GRAPH_NO_FANOUT;
    }
    graph->handed_copy = (parsec_data_copy_t **)calloc(nb_flows + 1, sizeof(parsec_data_copy_t *));
    if( NULL == graph->handed_copy ) {
        parsec_fatal("DTD graph: out of memory grouping the outputs\n");
    }

    /* At most one group per data edge: size the tables for that, then keep what is used. */
    int32_t *sizes = (int32_t *)malloc(((size_t)graph->nb_edges + 1) * sizeof(int32_t));
    int32_t *readers = (int32_t *)malloc(((size_t)graph->nb_edges + 1) * sizeof(int32_t));
    if( NULL == sizes || NULL == readers ) {
        parsec_fatal("DTD graph: out of memory grouping the outputs\n");
    }
    int32_t nb_fanouts = 0;
    for( int32_t task_index = 0; task_index < nb_tasks; task_index++ ) {
        const int32_t first_edge = graph->successor_start[task_index];
        const int32_t end_edge = graph->successor_start[task_index + 1];
        int32_t nb_takers[GRAPH_MAX_FLOWS];
        int32_t group_of_flow[GRAPH_MAX_FLOWS];
        if( end_edge - first_edge < 2 ) {
            continue;
        }
        memset(nb_takers, 0, sizeof(nb_takers));
        for( int32_t edge_index = first_edge; edge_index < end_edge; edge_index++ ) {
            if( graph->successors[edge_index].carries_data ) {
                nb_takers[graph->successors[edge_index].predecessor_flow]++;
            }
        }
        for( int flow_index = 0; flow_index < GRAPH_MAX_FLOWS; flow_index++ ) {
            group_of_flow[flow_index] = GRAPH_NO_FANOUT;
            if( nb_takers[flow_index] >= 2 ) {
                group_of_flow[flow_index] = nb_fanouts;
                sizes[nb_fanouts] = nb_takers[flow_index];
                readers[nb_fanouts] = 0;
                nb_fanouts++;
                graph->task_info[task_index].has_fanout = 1;
            }
        }
        for( int32_t edge_index = first_edge; edge_index < end_edge; edge_index++ ) {
            parsec_dtd_graph_edge_t *edge = &graph->successors[edge_index];
            if( !edge->carries_data || GRAPH_NO_FANOUT == group_of_flow[edge->predecessor_flow] ) {
                continue;
            }
            edge->fanout = group_of_flow[edge->predecessor_flow];
            const parsec_dtd_flow_info_t *taker = FLOW_OF(graph->tasks[edge->successor], edge->successor_flow);
            readers[edge->fanout] += (PARSEC_INPUT == (taker->op_type & PARSEC_GET_OP_TYPE));
            graph->flow_fanout[graph->flow_fanout_start[edge->successor] + edge->successor_flow] = edge->fanout;
        }
    }

    graph->nb_fanouts = nb_fanouts;
    graph->fanout_size = sizes;
    graph->fanout_readers = readers;
    graph->fanout_remaining = (volatile int32_t *)calloc((size_t)nb_fanouts + 1, sizeof(int32_t));
    graph->fanout_copy = (parsec_data_copy_t **)calloc((size_t)nb_fanouts + 1, sizeof(parsec_data_copy_t *));
    graph->fanout_swapped = (volatile int32_t *)calloc((size_t)nb_fanouts + 1, sizeof(int32_t));
    if( NULL == graph->fanout_remaining || NULL == graph->fanout_copy || NULL == graph->fanout_swapped ) {
        parsec_fatal("DTD graph: out of memory grouping the outputs\n");
    }
}

/* The numbering of the tasks of this rank, see parsec_dtd_graph_t::public_to_internal. */
static void
graph_number_local_tasks(parsec_dtd_graph_t *graph)
{
    if( graph->nb_local == graph->nb_tasks ) {
        return;
    }
    graph->public_to_internal = (int32_t *)malloc(((size_t)graph->nb_local + 1) * sizeof(int32_t));
    graph->internal_to_public = (int32_t *)malloc(((size_t)graph->nb_tasks + 1) * sizeof(int32_t));
    if( NULL == graph->public_to_internal || NULL == graph->internal_to_public ) {
        parsec_fatal("DTD graph: out of memory numbering the tasks\n");
    }
    int32_t position = 0;
    for( int32_t task_index = 0; task_index < graph->nb_tasks; task_index++ ) {
        if( 0 == graph->task_info[task_index].stand_in_flows ) {
            graph->public_to_internal[position] = task_index;
            graph->internal_to_public[task_index] = position++;
        } else {
            graph->internal_to_public[task_index] = -1;
        }
    }
    assert(position == graph->nb_local);
}

int
parsec_dtd_graph_end_capture(parsec_taskpool_t *taskpool, parsec_dtd_graph_t **graph_out)
{
    if( NULL == taskpool || PARSEC_TASKPOOL_TYPE_DTD != taskpool->taskpool_type ||
        NULL == graph_out ) {
        return PARSEC_ERR_BAD_PARAM;
    }
    parsec_dtd_taskpool_t *dtd_tp = (parsec_dtd_taskpool_t *)taskpool;
    parsec_dtd_graph_t *graph = dtd_tp->graph_capture;
    if( NULL == graph ) {
        return PARSEC_ERR_BAD_PARAM;
    }

    graph->nb_recorded = graph->nb_tasks;
    graph->nb_local = graph->nb_tasks;
    if( dtd_tp->super.context->nb_nodes > 1 ) {
        graph_prune(graph);
    }
    const int32_t nb_tasks = graph->nb_tasks;
    graph->in_degree = (int32_t *)calloc((size_t)nb_tasks + 1, sizeof(int32_t));
    graph->successor_start = (int32_t *)calloc((size_t)nb_tasks + 1, sizeof(int32_t));
    graph->successors = (parsec_dtd_graph_edge_t *)malloc(
        ((size_t)graph->nb_raw_edges + 1) * sizeof(parsec_dtd_graph_edge_t));
    graph->roots = (int32_t *)malloc(((size_t)nb_tasks + 1) * sizeof(int32_t));
    if( NULL == graph->in_degree || NULL == graph->successor_start ||
        NULL == graph->successors || NULL == graph->roots ) {
        parsec_fatal("DTD graph: out of memory building the successor tables\n");
    }

    /* Counting sort of the edges by predecessor. */
    for( int32_t edge_index = 0; edge_index < graph->nb_raw_edges; edge_index++ ) {
        const parsec_dtd_graph_raw_edge_t *edge = &graph->raw_edges[edge_index];
        graph->successor_start[edge->predecessor + 1]++;
        graph->in_degree[edge->successor]++;
    }
    for( int32_t task_index = 0; task_index < nb_tasks; task_index++ ) {
        graph->successor_start[task_index + 1] += graph->successor_start[task_index];
    }
    int32_t *fill_cursor = (int32_t *)malloc(((size_t)nb_tasks + 1) * sizeof(int32_t));
    if( NULL == fill_cursor ) {
        parsec_fatal("DTD graph: out of memory building the successor tables\n");
    }
    memcpy(fill_cursor, graph->successor_start, ((size_t)nb_tasks + 1) * sizeof(int32_t));
    for( int32_t edge_index = 0; edge_index < graph->nb_raw_edges; edge_index++ ) {
        const parsec_dtd_graph_raw_edge_t *edge = &graph->raw_edges[edge_index];
        parsec_dtd_graph_edge_t *slot = &graph->successors[fill_cursor[edge->predecessor]++];
        slot->successor        = edge->successor;
        slot->predecessor_flow = edge->predecessor_flow;
        slot->successor_flow   = edge->successor_flow;
        slot->carries_data     = edge->carries_data;
        slot->fanout           = GRAPH_NO_FANOUT;
    }
    free(fill_cursor);
    graph->nb_edges = graph->nb_raw_edges;
    graph_group_fanouts(graph);
    graph_number_local_tasks(graph);

    graph->nb_roots = 0;
    for( int32_t task_index = 0; task_index < nb_tasks; task_index++ ) {
        if( 0 == graph->in_degree[task_index] && 0 == graph->task_info[task_index].stand_in_flows ) {
            graph->roots[graph->nb_roots++] = task_index;
        }
    }

    graph_sort_ready_order(graph);

    graph_release_capture_state(graph);
    graph->state = GRAPH_STATE_READY;
    graph->remaining = 0;

    dtd_tp->graph_capture = NULL;
    graph->next = dtd_tp->graphs;
    dtd_tp->graphs = graph;

    *graph_out = graph;
    return PARSEC_SUCCESS;
}

/* **************************************************************************** */
/* Launch and completion                                                        */
/* **************************************************************************** */

static uint64_t
graph_now_ns(void)
{
    struct timespec now;
    clock_gettime(CLOCK_MONOTONIC, &now);
    return (uint64_t)now.tv_sec * 1000000000ull + (uint64_t)now.tv_nsec;
}

static void graph_profile_task_done(parsec_execution_stream_t *es, parsec_dtd_graph_t *graph,
                                    parsec_dtd_task_t *task, uint64_t completed_ns);

/* Put a task back in the state it had when it was recorded. */
static void
graph_reset_task(parsec_dtd_graph_t *graph, int32_t task_index)
{
    parsec_dtd_task_t *task = graph->tasks[task_index];
    const int nb_flows = task->super.task_class->nb_flows;

    PARSEC_LIST_ITEM_SINGLETON(task);
    task->flow_count = graph->in_degree[task_index];
    task->super.status = PARSEC_TASK_STATUS_NONE;
    task->super.priority = graph->task_info[task_index].priority;
    task->super.chore_mask = graph->task_info[task_index].chore_mask;
    task->super.selected_chore = -1;
    task->super.selected_device = NULL;
    if( NULL != graph->forced_device && graph->forced_device[task_index] >= 0 ) {
        /* Where an optimizer wants the task: the selection leaves a task that has a device alone */
        task->super.selected_device = parsec_mca_device_get(graph->forced_device[task_index]);
    }
    task->super.load = 0;
    task->super.pinned_input_mask = 0;
    task->super.repo_entry = NULL;

    /* The members of a run share the device the first of them is selected on. Every launch picks
     * it again: the data may be somewhere else by now, and the device that was picked for the
     * previous launch is not a reason to go there. Nothing is selected yet, this is the time. */
    if( 0 != task->atomic_write.run ) {
        FLOW_OF(task, task->atomic_write.flow)->tile->atomic_write.latch = 0;
    }

    for( int flow_index = 0; flow_index < nb_flows; flow_index++ ) {
        parsec_data_pair_t *data = &task->super.data[flow_index];
        const parsec_dtd_flow_info_t *flow = FLOW_OF(task, flow_index);
        data->data_in = NULL;
        data->data_out = NULL;
        data->source_repo_entry = NULL;
        data->source_repo = NULL;
        data->fulfill = 0;
        graph->handed_copy[graph->flow_fanout_start[task_index] + flow_index] = NULL;
        if( NULL == flow->tile ) {
            continue;
        }
        /* Flows nobody feeds start from whatever the tile holds right now. Each task keeps the
         * copy it works on alive until it completes, as an inserted task does: a device may
         * otherwise evict and recycle it before the task has run. */
        if( !graph_flow_is_tracked(flow) ||
            !(graph->task_info[task_index].data_fed_flows & (1U << flow_index)) ) {
            data->data_in = flow->tile->data_copy;
            if( graph_flow_is_tracked(flow) && NULL != data->data_in ) {
                graph_pin_copy(data->data_in, flow);
                graph->handed_copy[graph->flow_fanout_start[task_index] + flow_index] = data->data_in;
            }
        }
    }
}

static void
graph_release_successors(parsec_execution_stream_t *es, parsec_dtd_task_t *task, uint32_t flow_mask);

/* The datatype a flow is sent and received with, as the iteration of a regular task describes it. */
static void
graph_describe_flow_data(parsec_execution_stream_t *es, const parsec_dtd_task_t *task, int flow_index,
                         parsec_dep_data_description_t *data)
{
    parsec_arena_datatype_t *adt = parsec_dtd_get_arena_datatype(es->virtual_process->parsec_context,
                                                                 FLOW_OF(task, flow_index)->arena_index);
    data->data = task->super.data[flow_index].data_out;
    if( NULL != adt ) {
        /* Not all programs need to define types for each flow: they might not create a communication. */
        data->wire.arena = adt->arena;
        data->wire.forward.datatype = data->wire.layout.datatype = adt->opaque_dtt;
    }
    data->wire.forward.count = data->wire.layout.count = 1;
    data->wire.forward.displ = data->wire.layout.displ = 0;
    data->data_future = NULL;
    data->local.arena = NULL;
    data->local.from.datatype = data->local.to.datatype = PARSEC_DATATYPE_NULL;
    data->local.from.count = data->local.to.count = data->local.from.displ = data->local.to.displ = 0;
}

void
parsec_dtd_graph_iterate_stand_in(parsec_execution_stream_t *es, parsec_dtd_task_t *stand_in,
                                  uint32_t flow_mask, parsec_ontask_function_t *ontask, void *ontask_arg)
{
    const parsec_dtd_graph_t *graph = stand_in->graph;
    const int32_t task_index = stand_in->graph_index;

    for( int flow_index = 0; flow_index < stand_in->super.task_class->nb_flows; flow_index++ ) {
        if( !(flow_mask & (1U << flow_index)) ) {
            continue;
        }
        parsec_dep_data_description_t data;
        graph_describe_flow_data(es, stand_in, flow_index, &data);
        for( int32_t edge_index = graph->successor_start[task_index];
             edge_index < graph->successor_start[task_index + 1]; edge_index++ ) {
            const parsec_dtd_graph_edge_t *edge = &graph->successors[edge_index];
            if( !edge->carries_data || edge->predecessor_flow != flow_index ) {
                continue;
            }
            parsec_dtd_task_t *successor = graph->tasks[edge->successor];
            parsec_dep_t dep;
            dep.cond = NULL;
            dep.ctl_gather_nb = NULL;
            dep.task_class_id = successor->super.task_class->task_class_id;
            dep.flow = successor->super.task_class->in[edge->successor_flow];
            dep.dep_index = 0;  /* not used for DTD */
            dep.belongs_to = stand_in->super.task_class->out[flow_index];
            dep.direct_data = NULL;
            dep.dep_datatype_index = flow_index;
            ontask(es, (parsec_task_t *)successor, (parsec_task_t *)stand_in, &dep, &data,
                   stand_in->rank, successor->rank, 0, NULL, 0, ontask_arg);
        }
    }
}

#if defined(DISTRIBUTED)
/* What a task of this rank sends when it completes: for each flow, one activation that goes to all
 * the ranks that wait for the data, the way a regular task does. It counts the activation among the
 * readers of the data, which keeps a writer that follows locally from overwriting it before it
 * has left, so it must be done before the successors are released. */
static void
graph_send_data(parsec_execution_stream_t *es, const parsec_dtd_graph_t *graph, parsec_dtd_task_t *task)
{
    if( NULL == graph->send_start ) {
        return;
    }
    const int32_t task_index = task->graph_index;
    const int32_t my_rank = es->virtual_process->parsec_context->my_rank;
    int32_t send = graph->send_start[task_index];
    const int32_t last_send = graph->send_start[task_index + 1];

    while( send < last_send ) {
        const int flow_index = graph->sends[send].flow;
        parsec_remote_deps_t *remote_deps = NULL;
        PARSEC_ALLOCATE_REMOTE_DEPS_IF_NULL(remote_deps, task, MAX_PARAM_COUNT);
        parsec_dep_data_description_t data;
        graph_describe_flow_data(es, task, flow_index, &data);
        assert(NULL != data.data);

        struct remote_dep_output_param_s *output = &remote_deps->output[flow_index];
        remote_deps->root = my_rank;
        remote_deps->outgoing_mask |= (1U << flow_index);
        output->data.data_future = NULL;
#ifdef PARSEC_RESHAPE_BEFORE_SEND_TO_REMOTE
        output->data.repo = NULL;
        output->data.repo_key = -1;
#endif
        for( ; send < last_send && graph->sends[send].flow == flow_index; send++ ) {
            uint32_t bank, bit;
            remote_dep_rank_to_bit(graph->sends[send].rank, &bank, &bit, my_rank);
            if( output->rank_bits[bank] & (1U << bit) ) {
                continue;
            }
            output->rank_bits[bank] |= (1U << bit);
            output->deps_mask |= 1U;  /* means nothing for DTD */
            if( 0 == output->count_bits ) {
                output->data = data;
            }
            output->count_bits++;
            if( graph->sends[send].priority > output->priority ) {
                output->priority = graph->sends[send].priority;
                if( output->priority > remote_deps->max_priority ) {
                    remote_deps->max_priority = output->priority;
                }
            }
        }
        parsec_remote_dep_activate(es, (parsec_task_t *)task, remote_deps, remote_deps->outgoing_mask);
    }
}
#endif /* defined(DISTRIBUTED) */

/* The data activation of a task of another rank is there: the successors that wait for the flows
 * that arrived are told about it. */
void
parsec_dtd_graph_receive(parsec_execution_stream_t *es, const parsec_task_t *received, uint32_t flow_mask)
{
    parsec_dtd_taskpool_t *dtd_tp = (parsec_dtd_taskpool_t *)received->taskpool;
    parsec_dtd_task_t *stand_in = NULL;
    int nb_arrived = 0;

    for( int flow_index = 0; flow_index < received->task_class->nb_flows; flow_index++ ) {
        if( !(flow_mask & (1U << flow_index)) ) {
            continue;
        }
        const uint64_t key = ((uint64_t)received->locals[0].value << 32) | (1U << flow_index);
        parsec_hash_table_lock_bucket(dtd_tp->task_hash_table, (parsec_key_t)key);
        stand_in = (parsec_dtd_task_t *)parsec_dtd_find_task(dtd_tp, key);
        assert(NULL != stand_in && NULL != stand_in->graph);
        stand_in->super.data[flow_index].data_in = received->data[flow_index].data_in;
        stand_in->super.data[flow_index].data_out = received->data[flow_index].data_out;
        (void)parsec_dtd_untrack_task(dtd_tp, key);
        parsec_hash_table_unlock_bucket(dtd_tp->task_hash_table, (parsec_key_t)key);
        nb_arrived++;
    }
    assert(NULL != stand_in);

    graph_release_successors(es, stand_in, flow_mask);
    /* Only now may the taskpool see that the activation is not awaited any more. */
    parsec_taskpool_update_runtime_nbtask(&dtd_tp->super, -nb_arrived);
}

#if defined(DISTRIBUTED)
/* The stand-in of a task of another rank waits for the activation of its data from this launch on. */
static void
graph_expect_activation(parsec_dtd_taskpool_t *dtd_tp, parsec_dtd_task_t *stand_in, int flow_index)
{
    const uint64_t key = ((uint64_t)stand_in->super.locals[0].value << 32) | (1U << flow_index);

    parsec_hash_table_lock_bucket(dtd_tp->task_hash_table, (parsec_key_t)key);
    /* The sender may have been quicker than us: its activation is waiting to be released. */
    parsec_remote_deps_t *early = (parsec_remote_deps_t *)parsec_dtd_find_remote_dep(dtd_tp, key);
    if( NULL != early ) {
        (void)parsec_dtd_untrack_remote_dep(dtd_tp, key);
    }
    parsec_dtd_track_task(dtd_tp, key, stand_in);
    if( NULL != early ) {
        remote_dep_dequeue_delayed_dep_release(early);
    }
    parsec_hash_table_unlock_bucket(dtd_tp->task_hash_table, (parsec_key_t)key);
}
#endif /* defined(DISTRIBUTED) */

/* Tell the successors of a task, on the flows given, that it is done, and schedule the ones that
 * became ready. The data goes along the data dependencies. For a task of this rank every
 * dependency is released, a stand-in only releases what its data activation carried. */
static void
graph_release_successors(parsec_execution_stream_t *es, parsec_dtd_task_t *task, uint32_t flow_mask)
{
    const parsec_dtd_graph_t *graph = task->graph;
    const int32_t task_index = task->graph_index;
    const int32_t first_edge = graph->successor_start[task_index];
    const int32_t end_edge = graph->successor_start[task_index + 1];
    parsec_list_item_t *ready_ring = NULL;

#if defined(DISTRIBUTED)
    /* The activation counts itself among the readers of the data, and has to be one before the
     * first successor is released, not only before one is scheduled: the thread that releases the
     * last dependency of a successor is the one that schedules it, and it need not be this one.
     * A writer that follows the readers of this data could otherwise start while this thread is
     * still on its way to the activation, and overwrite what is yet to be sent. */
    if( UINT32_MAX == flow_mask ) {
        graph_send_data(es, graph, task);
    }
#endif

    /* An output that several tasks take is pinned once for all of them, before any of them can
     * see it (see graph_pin_copy_many()). */
    if( graph->task_info[task_index].has_fanout ) {
        uint32_t pinned_flows = 0;
        for( int32_t edge_index = first_edge; edge_index < end_edge; edge_index++ ) {
            const parsec_dtd_graph_edge_t *edge = &graph->successors[edge_index];
            if( GRAPH_NO_FANOUT == edge->fanout || (pinned_flows & (1U << edge->predecessor_flow)) ||
                (UINT32_MAX != flow_mask && !(flow_mask & (1U << edge->predecessor_flow))) ) {
                continue;
            }
            pinned_flows |= (1U << edge->predecessor_flow);
            parsec_data_copy_t *handed_over = task->super.data[edge->predecessor_flow].data_out;
            if( NULL != handed_over ) {
                graph->fanout_copy[edge->fanout] = handed_over;
                graph->fanout_swapped[edge->fanout] = 0;
                graph->fanout_remaining[edge->fanout] = graph->fanout_size[edge->fanout];
                graph_pin_copy_many(handed_over, FLOW_OF(task, edge->predecessor_flow)->tile,
                                    graph->fanout_size[edge->fanout], graph->fanout_readers[edge->fanout]);
            }
        }
    }

    for( int32_t edge_index = first_edge; edge_index < end_edge; edge_index++ ) {
        const parsec_dtd_graph_edge_t *edge = &graph->successors[edge_index];
        parsec_dtd_task_t *successor = graph->tasks[edge->successor];

        if( UINT32_MAX != flow_mask &&
            !(edge->carries_data && (flow_mask & (1U << edge->predecessor_flow))) ) {
            continue;
        }
        /* The data must be in place before the successor can be seen ready:
         * the atomic decrement below orders it for whoever releases the last
         * dependency. */
        if( edge->carries_data ) {
            parsec_data_copy_t *handed_over = task->super.data[edge->predecessor_flow].data_out;
            successor->super.data[edge->successor_flow].data_in = handed_over;
            graph->handed_copy[graph->flow_fanout_start[edge->successor] + edge->successor_flow] = handed_over;
            if( NULL != handed_over && GRAPH_NO_FANOUT == edge->fanout ) {
                /* given back when the successor completes */
                graph_pin_copy(handed_over, FLOW_OF(successor, edge->successor_flow));
            }
            if( graph->profile_enabled && NULL != handed_over && NULL != handed_over->original ) {
                graph->edge_bytes[edge_index] = (int64_t)handed_over->original->span;
                if( 0 != graph->task_info[task_index].stand_in_flows ) {
                    /* it travelled to get here */
                    (void)parsec_atomic_fetch_add_int64(&graph->profile[edge->successor].received_bytes,
                                                        (int64_t)handed_over->original->span);
                }
            }
        }
        if( 1 == parsec_atomic_fetch_dec_int32(&successor->flow_count) ) {
            if( graph->profile_enabled ) {
                graph->profile[edge->successor].ready_ns = graph_now_ns();
            }
            parsec_list_item_t *item = (parsec_list_item_t *)successor;
            ready_ring = (NULL == ready_ring) ? item : parsec_list_item_ring_push(ready_ring, item);
        }
    }
    if( NULL != ready_ring ) {
        if( NULL == es->scheduler_object ) {
            /* The communication thread, which has no scheduler of its own: the tasks go to the
             * streams of the first virtual process. */
            parsec_task_t **rings = (parsec_task_t **)alloca(sizeof(parsec_task_t *) *
                                                             es->virtual_process->parsec_context->nb_vp);
            memset(rings, 0, sizeof(parsec_task_t *) * es->virtual_process->parsec_context->nb_vp);
            rings[0] = (parsec_task_t *)ready_ring;
            __parsec_schedule_vp(es, rings, 0);
        } else {
            __parsec_schedule(es, (parsec_task_t *)ready_ring, 0);
        }
    }
}

int
parsec_dtd_graph_launch(parsec_dtd_graph_t *graph)
{
    if( NULL == graph || GRAPH_STATE_READY != graph->state ) {
        return PARSEC_ERR_BAD_PARAM;
    }
    const int32_t nb_tasks = graph->nb_tasks;
    if( 0 == graph->nb_recorded ) {
        return PARSEC_SUCCESS;
    }
    parsec_dtd_taskpool_t *dtd_tp = graph->taskpool;
    if( NULL == dtd_tp->super.context ) {
        return PARSEC_ERR_BAD_PARAM;
    }
    /* Claim the graph: only one launch may be in flight. */
    if( !parsec_atomic_cas_int32(&graph->remaining, 0, graph->nb_local) ) {
        return PARSEC_ERR_EXISTS;
    }

    /* On several ranks the tasks are identified across ranks, by what the activations carry. A
     * launch takes as many identifiers as tasks were recorded, on every rank, whether it runs them
     * or not: the ranks must agree on what an identifier means. */
    const int distributed = dtd_tp->super.context->nb_nodes > 1;
    int32_t first_identifier = 0;
    if( distributed ) {
        first_identifier = parsec_atomic_fetch_add_int32(&dtd_tp->task_id, graph->nb_recorded);
    }

    for( int32_t task_index = 0; task_index < nb_tasks; task_index++ ) {
        parsec_dtd_task_t *task = graph->tasks[task_index];
        if( distributed ) {
            const int32_t identifier = first_identifier + graph->task_info[task_index].global_id;
            task->ht_item.key = (parsec_key_t)(uintptr_t)identifier;
            task->super.locals[0].value = identifier;
        }
        if( 0 != graph->task_info[task_index].stand_in_flows ) {
            for( int flow_index = 0; flow_index < task->super.task_class->nb_flows; flow_index++ ) {
                task->super.data[flow_index].data_in = NULL;
                task->super.data[flow_index].data_out = NULL;
            }
        } else {
            graph_reset_task(graph, task_index);
        }
    }

    /* One update for the whole graph, before any task can complete. */
    if( graph->nb_local > 0 ) {
        dtd_tp->super.tdm.module->taskpool_addto_nb_tasks(&dtd_tp->super, graph->nb_local);
    }
#if defined(DISTRIBUTED)
    if( graph->nb_stand_in_flows > 0 ) {
        /* The taskpool is not done as long as an activation is awaited. */
        parsec_taskpool_update_runtime_nbtask(&dtd_tp->super, graph->nb_stand_in_flows);
        for( int32_t task_index = 0; task_index < nb_tasks; task_index++ ) {
            const uint32_t stand_in_flows = graph->task_info[task_index].stand_in_flows;
            for( int flow_index = 0; 0 != (stand_in_flows >> flow_index); flow_index++ ) {
                if( stand_in_flows & (1U << flow_index) ) {
                    graph_expect_activation(dtd_tp, graph->tasks[task_index], flow_index);
                }
            }
        }
    }
#endif

    parsec_execution_stream_t *es = parsec_my_execution_stream();
    parsec_list_item_t *ready_ring = NULL;
    if( graph->profile_enabled ) {
        const uint64_t launched_ns = graph_now_ns();
        graph->launch_ns = launched_ns;
        for( int32_t root = 0; root < graph->nb_roots; root++ ) {
            graph->profile[graph->roots[root]].ready_ns = launched_ns;
        }
    }
    for( int32_t root = 0; root < graph->nb_roots; root++ ) {
        parsec_list_item_t *item = (parsec_list_item_t *)graph->tasks[graph->roots[root]];
        ready_ring = (NULL == ready_ring) ? item : parsec_list_item_ring_push(ready_ring, item);
    }
    if( NULL != ready_ring ) {
        __parsec_schedule(es, (parsec_task_t *)ready_ring, 0);
    }
    return PARSEC_SUCCESS;
}

void
parsec_dtd_graph_release_deps(parsec_execution_stream_t *es, parsec_dtd_task_t *task)
{
    parsec_dtd_graph_t *graph = task->graph;
    const int32_t task_index = task->graph_index;

    if( graph->timing_enabled && 0 != graph->start_ns[task_index] ) {
        const uint64_t completed_ns = graph_now_ns();
        graph->measured_ns[task_index] = (int64_t)(completed_ns - graph->start_ns[task_index]);
        graph->start_ns[task_index] = 0;
        if( graph->profile_enabled ) {
            graph_profile_task_done(es, graph, task, completed_ns);
        }
    }

    /* A reader is not one any more once it has completed. Its successors may be writers of the
     * same copy, which would be turned away while the count is up. */
    for( int flow_index = 0; flow_index < task->super.task_class->nb_flows; flow_index++ ) {
        const parsec_dtd_flow_info_t *flow = FLOW_OF(task, flow_index);
        /* Counted when a copy was handed over, which is not always the one in data_in any more. */
        if( graph_flow_is_tracked(flow) && PARSEC_INPUT == (flow->op_type & PARSEC_GET_OP_TYPE) &&
            NULL != graph->handed_copy[graph->flow_fanout_start[task_index] + flow_index] ) {
            (void)parsec_dtd_tile_reader_release(flow->tile);
        }
    }

    graph_release_successors(es, task, UINT32_MAX);
}

void
parsec_dtd_graph_release_data(parsec_dtd_task_t *task)
{
    const parsec_dtd_graph_t *graph = task->graph;
    const int32_t *fanout_of_flow = &graph->flow_fanout[graph->flow_fanout_start[task->graph_index]];
    const int nb_flows = task->super.task_class->nb_flows;
    for( int flow_index = 0; flow_index < nb_flows; flow_index++ ) {
        parsec_data_copy_t *copy = task->super.data[flow_index].data_in;
        if( !graph_flow_is_tracked(FLOW_OF(task, flow_index)) || NULL == copy ) {
            continue;
        }
        const int32_t fanout = fanout_of_flow[flow_index];
        if( GRAPH_NO_FANOUT == fanout ) {
            /* Whatever the task holds now is what it has to give back: when the runtime moved it
             * off the copy it was handed, it moved the reference along. */
            parsec_dtd_release_data_copy(copy);
        } else {
            parsec_data_copy_t *pinned = graph->fanout_copy[fanout];
            if( copy != pinned ) {
                /* This task was moved off the shared copy (a body on the host is given the mirror of
                 * a device copy): the reference it had on it is gone, and it holds one on the other. */
                (void)parsec_atomic_fetch_inc_int32(&graph->fanout_swapped[fanout]);
                parsec_dtd_release_data_copy(copy);
            }
            if( 1 == parsec_atomic_fetch_dec_int32(&graph->fanout_remaining[fanout]) ) {
                /* the last of the tasks that took the output gives back what the producer pinned for
                 * all of them, but for those that gave theirs back on their own */
                const int32_t nb_references = graph->fanout_size[fanout] - graph->fanout_swapped[fanout];
                if( nb_references > 1 ) {
                    (void)parsec_obj_update((parsec_object_t *)pinned, -(nb_references - 1));
                }
                if( nb_references > 0 ) {
                    parsec_dtd_release_data_copy(pinned);
                }
            }
        }
    }
}

void
parsec_dtd_graph_task_done(parsec_dtd_task_t *task)
{
    (void)parsec_atomic_fetch_dec_int32(&task->graph->remaining);
}

/* **************************************************************************** */
/* Priorities from the critical path                                            */
/* **************************************************************************** */

/* The graph cannot be launched, destroyed or reprioritized by someone else
 * while it is held: a launch claims it by moving `remaining` away from 0 and
 * so does this. */
static int
graph_hold(parsec_dtd_graph_t *graph)
{
    if( NULL == graph || GRAPH_STATE_READY != graph->state ) {
        return PARSEC_ERR_BAD_PARAM;
    }
    return parsec_atomic_cas_int32(&graph->remaining, 0, -1) ? PARSEC_SUCCESS : PARSEC_ERR_EXISTS;
}

static void
graph_unhold(parsec_dtd_graph_t *graph)
{
    (void)parsec_atomic_cas_int32(&graph->remaining, -1, 0);
}

/* A task has been picked up: how long it waited, and where the data it is going to work on is. It is
 * not known yet where the task will run, so the sources are kept for when it has completed. */
static void
graph_profile_task_started(parsec_dtd_graph_t *graph, parsec_dtd_task_t *task, uint64_t started_ns)
{
    const int32_t task_index = task->graph_index;
    parsec_dtd_graph_profile_slot_t *slot = &graph->profile[task_index];
    if( 0 != slot->ready_ns ) {
        slot->report.wait_ns = (int64_t)(started_ns - slot->ready_ns);
        slot->ready_ns = 0;
    }
    slot->report.start_offset_ns = (int64_t)(started_ns - graph->launch_ns);
    int8_t *source = &graph->flow_source[graph->flow_fanout_start[task_index]];
    const int nb_flows = task->super.task_class->nb_flows;
    for( int flow_index = 0; flow_index < nb_flows; flow_index++ ) {
        const parsec_data_copy_t *copy = task->super.data[flow_index].data_in;
        source[flow_index] = (graph_flow_is_tracked(FLOW_OF(task, flow_index)) && NULL != copy &&
                              NULL != copy->original) ? copy->original->owner_device : -1;
    }
}

/* A task has completed: what it cost, and where it ran. */
static void
graph_profile_task_done(parsec_execution_stream_t *es, parsec_dtd_graph_t *graph, parsec_dtd_task_t *task,
                        uint64_t completed_ns)
{
    const int32_t task_index = task->graph_index;
    parsec_dtd_graph_profile_slot_t *slot = &graph->profile[task_index];
    parsec_dtd_graph_task_profile_t *report = &slot->report;
    const parsec_device_module_t *device = task->super.selected_device;
    const int32_t device_index = (NULL != device) ? (int32_t)device->device_index : -1;
    const int8_t *source = &graph->flow_source[graph->flow_fanout_start[task_index]];

    int64_t bytes_in = 0, bytes_moved = 0, bytes_out = 0;
    const int nb_flows = task->super.task_class->nb_flows;
    for( int flow_index = 0; flow_index < nb_flows; flow_index++ ) {
        const parsec_dtd_flow_info_t *flow = FLOW_OF(task, flow_index);
        const parsec_data_copy_t *copy = task->super.data[flow_index].data_in;
        if( !graph_flow_is_tracked(flow) || NULL == copy || NULL == copy->original ) {
            continue;
        }
        const int64_t span = (int64_t)copy->original->span;
        const int access = flow->op_type & PARSEC_GET_OP_TYPE;
        if( PARSEC_OUTPUT != access ) {
            bytes_in += span;
            if( source[flow_index] >= 0 && source[flow_index] != device_index ) {
                bytes_moved += span;
            }
        }
        if( PARSEC_INPUT != access ) {
            bytes_out += span;
        }
    }

    report->duration_ns = graph->measured_ns[task_index];
    report->end_offset_ns = (int64_t)(completed_ns - graph->launch_ns);
    slot->sum_ns += report->duration_ns;
    report->nb_runs++;
    report->mean_duration_ns = slot->sum_ns / report->nb_runs;
    report->bytes_in = bytes_in;
    report->bytes_moved = bytes_moved;
    report->bytes_out = bytes_out;
    report->bytes_received = slot->received_bytes;
    slot->received_bytes = 0;
    report->device_index = device_index;
    report->device_type = (NULL != device) ? (int32_t)device->type : 0;
    report->thread_id = (int32_t)es->th_id;
}

void
parsec_dtd_graph_task_started(parsec_dtd_task_t *task)
{
    parsec_dtd_graph_t *graph = task->graph;
    if( graph->timing_enabled ) {
        const uint64_t started_ns = graph_now_ns();
        graph->start_ns[task->graph_index] = started_ns;
        if( graph->profile_enabled ) {
            graph_profile_task_started(graph, task, started_ns);
        }
    }
}

/* Give every task the length of the longest chain that starts with it, and
 * add that to the priority the task was inserted with.
 *
 * The recorded order is a topological order (a task only depends on earlier
 * ones), so one backward sweep is enough. Every edge counts, the control ones
 * as well: a writer really cannot start before the readers it follows.
 *
 * Priorities are 32 bits. When the longest chain is too long to fit, all the
 * lengths are scaled down by the same power of two, which keeps their order. */
static void
graph_assign_bottom_levels(parsec_dtd_graph_t *graph, const int64_t *cost, int64_t *critical_path)
{
    const int32_t nb_tasks = graph->nb_tasks;
    int64_t *bottom_level = (int64_t *)malloc(((size_t)nb_tasks + 1) * sizeof(int64_t));
    if( NULL == bottom_level ) {
        parsec_fatal("DTD graph: out of memory computing the priorities\n");
    }

    int64_t longest = 0;
    for( int32_t task_index = nb_tasks - 1; task_index >= 0; task_index-- ) {
        int64_t longest_successor = 0;
        for( int32_t edge_index = graph->successor_start[task_index];
             edge_index < graph->successor_start[task_index + 1]; edge_index++ ) {
            const int32_t successor = graph->successors[edge_index].successor;
            assert(successor > task_index);
            if( bottom_level[successor] > longest_successor ) {
                longest_successor = bottom_level[successor];
            }
        }
        bottom_level[task_index] = cost[task_index] + longest_successor;
        if( bottom_level[task_index] > longest ) {
            longest = bottom_level[task_index];
        }
    }

    int scale_shift = 0;
    while( (longest >> scale_shift) > ((int64_t)1 << 30) ) {
        scale_shift++;
    }
    for( int32_t task_index = 0; task_index < nb_tasks; task_index++ ) {
        int64_t priority = (int64_t)graph->task_info[task_index].recorded_priority +
                           (bottom_level[task_index] >> scale_shift);
        if( priority > INT32_MAX ) priority = INT32_MAX;
        if( priority < INT32_MIN ) priority = INT32_MIN;
        graph->task_info[task_index].priority = (int32_t)priority;
    }
    free(bottom_level);
    graph_sort_ready_order(graph);
    if( NULL != critical_path ) {
        *critical_path = longest;
    }
}

int
parsec_dtd_graph_assign_priorities(parsec_dtd_graph_t *graph, parsec_dtd_graph_cost_fn_t cost_function,
                                   void *cost_arg, int64_t *critical_path)
{
    int rc = graph_hold(graph);
    if( PARSEC_SUCCESS != rc ) {
        return rc;
    }
    const int32_t nb_tasks = graph->nb_tasks;
    int64_t *cost = (int64_t *)malloc(((size_t)nb_tasks + 1) * sizeof(int64_t));
    if( NULL == cost ) {
        graph_unhold(graph);
        return PARSEC_ERR_OUT_OF_RESOURCE;
    }
    for( int32_t task_index = 0; task_index < nb_tasks; task_index++ ) {
        int32_t task_cost = 1;
        if( NULL != cost_function ) {
            task_cost = cost_function((const parsec_task_t *)graph->tasks[task_index], cost_arg);
            if( task_cost < 0 ) {
                task_cost = 0;
            }
        }
        cost[task_index] = task_cost;
    }
    graph_assign_bottom_levels(graph, cost, critical_path);
    free(cost);
    graph_unhold(graph);
    return PARSEC_SUCCESS;
}

/* Make room for the timing of the tasks. The graph is held by the caller. */
static int
graph_allocate_timing(parsec_dtd_graph_t *graph)
{
    if( NULL != graph->start_ns ) {
        return PARSEC_SUCCESS;
    }
    const size_t nb_slots = (size_t)graph->nb_tasks + 1;
    graph->start_ns = (uint64_t *)calloc(nb_slots, sizeof(uint64_t));
    graph->measured_ns = (int64_t *)malloc(nb_slots * sizeof(int64_t));
    if( NULL == graph->start_ns || NULL == graph->measured_ns ) {
        free(graph->start_ns);
        free(graph->measured_ns);
        graph->start_ns = NULL;
        graph->measured_ns = NULL;
        return PARSEC_ERR_OUT_OF_RESOURCE;
    }
    for( size_t slot = 0; slot < nb_slots; slot++ ) {
        /* What runs on another rank is not ours to measure, it costs nothing here. */
        graph->measured_ns[slot] =
            (slot < (size_t)graph->nb_tasks && 0 != graph->task_info[slot].stand_in_flows) ? 0 : -1;
    }
    return PARSEC_SUCCESS;
}

int
parsec_dtd_graph_set_timing(parsec_dtd_graph_t *graph, int enable)
{
    int rc = graph_hold(graph);
    if( PARSEC_SUCCESS != rc ) {
        return rc;
    }
    if( enable ) {
        rc = graph_allocate_timing(graph);
        if( PARSEC_SUCCESS != rc ) {
            graph_unhold(graph);
            return rc;
        }
    }
    graph->timing_enabled = enable ? 1 : 0;
    if( !enable ) {
        graph->profile_enabled = 0;  /* it cannot do without */
    }
    graph_unhold(graph);
    return PARSEC_SUCCESS;
}

/* Nothing measured yet. */
static void
graph_clear_profile(parsec_dtd_graph_t *graph)
{
    for( int32_t task_index = 0; task_index < graph->nb_tasks; task_index++ ) {
        parsec_dtd_graph_profile_slot_t *slot = &graph->profile[task_index];
        memset(slot, 0, sizeof(*slot));
        slot->report.duration_ns = -1;
        slot->report.device_index = -1;
        slot->report.thread_id = -1;
    }
    memset(&graph->profile[graph->nb_tasks], 0, sizeof(graph->profile[0]));
    memset(graph->flow_source, -1, (size_t)graph->flow_fanout_start[graph->nb_tasks] + 1);
    memset(graph->edge_bytes, 0, ((size_t)graph->nb_edges + 1) * sizeof(int64_t));
}

int
parsec_dtd_graph_set_profiling(parsec_dtd_graph_t *graph, int enable)
{
    int rc = graph_hold(graph);
    if( PARSEC_SUCCESS != rc ) {
        return rc;
    }
    if( enable ) {
        rc = graph_allocate_timing(graph);
        if( PARSEC_SUCCESS == rc && NULL == graph->profile ) {
            graph->profile = (parsec_dtd_graph_profile_slot_t *)malloc(((size_t)graph->nb_tasks + 1) *
                                                                       sizeof(parsec_dtd_graph_profile_slot_t));
            graph->flow_source = (int8_t *)malloc((size_t)graph->flow_fanout_start[graph->nb_tasks] + 1);
            graph->edge_bytes = (int64_t *)malloc(((size_t)graph->nb_edges + 1) * sizeof(int64_t));
            if( NULL == graph->profile || NULL == graph->flow_source || NULL == graph->edge_bytes ) {
                free(graph->profile);
                free(graph->flow_source);
                free(graph->edge_bytes);
                graph->profile = NULL;
                graph->flow_source = NULL;
                graph->edge_bytes = NULL;
                rc = PARSEC_ERR_OUT_OF_RESOURCE;
            } else {
                graph_clear_profile(graph);
            }
        }
        if( PARSEC_SUCCESS != rc ) {
            graph_unhold(graph);
            return rc;
        }
        graph->timing_enabled = 1;
    }
    graph->profile_enabled = enable ? 1 : 0;
    graph_unhold(graph);
    return PARSEC_SUCCESS;
}

int
parsec_dtd_graph_reset_profile(parsec_dtd_graph_t *graph)
{
    int rc = graph_hold(graph);
    if( PARSEC_SUCCESS != rc ) {
        return rc;
    }
    if( NULL == graph->profile ) {
        graph_unhold(graph);
        return PARSEC_ERR_NOT_FOUND;
    }
    graph_clear_profile(graph);
    graph_unhold(graph);
    return PARSEC_SUCCESS;
}

int
parsec_dtd_graph_get_task_profile(parsec_dtd_graph_t *graph, int task_index,
                                  parsec_dtd_graph_task_profile_t *profile)
{
    if( NULL == graph || NULL == profile || task_index < 0 || task_index >= graph->nb_local ) {
        return PARSEC_ERR_BAD_PARAM;
    }
    int rc = graph_hold(graph);
    if( PARSEC_SUCCESS != rc ) {
        return rc;
    }
    if( NULL == graph->profile ) {
        graph_unhold(graph);
        return PARSEC_ERR_NOT_FOUND;
    }
    if( NULL != graph->public_to_internal ) {
        task_index = graph->public_to_internal[task_index];
    }
    *profile = graph->profile[task_index].report;
    graph_unhold(graph);
    return PARSEC_SUCCESS;
}

int
parsec_dtd_graph_get_task_description(const parsec_dtd_graph_t *graph, int task_index,
                                      parsec_dtd_graph_task_description_t *description)
{
    if( NULL == graph || NULL == description || task_index < 0 || task_index >= graph->nb_local ||
        GRAPH_STATE_READY != graph->state ) {
        return PARSEC_ERR_BAD_PARAM;
    }
    if( NULL != graph->public_to_internal ) {
        task_index = graph->public_to_internal[task_index];
    }
    const parsec_dtd_task_t *task = graph->tasks[task_index];
    const __parsec_chore_t *incarnations = (const __parsec_chore_t *)task->super.task_class->incarnations;
    int32_t device_types = 0;
    for( int chore = 0; chore < PARSEC_DEV_MAX_NB_TYPE && PARSEC_DEV_NONE != incarnations[chore].type; chore++ ) {
        if( graph->task_info[task_index].chore_mask & (1U << chore) ) {
            device_types |= incarnations[chore].type;
        }
    }
    description->name = task->super.task_class->name;
    description->nb_flows = (int32_t)task->super.task_class->nb_flows;
    description->priority = graph->task_info[task_index].priority;
    description->label = graph->task_info[task_index].label;
    description->device_types = device_types;
    description->pinned_device = (NULL != graph->forced_device) ? graph->forced_device[task_index] : -1;
    return PARSEC_SUCCESS;
}

int
parsec_dtd_graph_get_dependencies(const parsec_dtd_graph_t *graph, int task_index, int capacity,
                                  parsec_dtd_graph_dependency_t *dependencies)
{
    if( NULL == graph || task_index < 0 || task_index >= graph->nb_local || capacity < 0 ||
        (capacity > 0 && NULL == dependencies) || GRAPH_STATE_READY != graph->state ) {
        return PARSEC_ERR_BAD_PARAM;
    }
    if( NULL != graph->public_to_internal ) {
        task_index = graph->public_to_internal[task_index];
    }
    const int32_t first_edge = graph->successor_start[task_index];
    const int32_t end_edge = graph->successor_start[task_index + 1];
    for( int32_t edge_index = first_edge; edge_index < end_edge && edge_index - first_edge < capacity; edge_index++ ) {
        const parsec_dtd_graph_edge_t *edge = &graph->successors[edge_index];
        dependencies[edge_index - first_edge].successor =
            (NULL != graph->internal_to_public) ? graph->internal_to_public[edge->successor] : edge->successor;
        dependencies[edge_index - first_edge].carries_data = edge->carries_data;
        dependencies[edge_index - first_edge].flow = edge->carries_data ? edge->predecessor_flow : -1;
        dependencies[edge_index - first_edge].successor_flow = edge->carries_data ? edge->successor_flow : -1;
        dependencies[edge_index - first_edge].bytes = (NULL != graph->edge_bytes) ? graph->edge_bytes[edge_index] : 0;
    }
    return (int)(end_edge - first_edge);
}

int
parsec_dtd_graph_set_task_device(parsec_dtd_graph_t *graph, int task_index, int device_index)
{
    if( NULL == graph || task_index < 0 || task_index >= graph->nb_local || device_index < -1 ) {
        return PARSEC_ERR_BAD_PARAM;
    }
    int rc = graph_hold(graph);
    if( PARSEC_SUCCESS != rc ) {
        return rc;
    }
    if( NULL != graph->public_to_internal ) {
        task_index = graph->public_to_internal[task_index];
    }
    parsec_dtd_task_t *task = graph->tasks[task_index];
    if( device_index >= 0 ) {
        parsec_device_module_t *device = (device_index < (int)parsec_nb_devices) ? parsec_mca_device_get(device_index) : NULL;
        const __parsec_chore_t *incarnations = (const __parsec_chore_t *)task->super.task_class->incarnations;
        int has_body = 0;
        for( int chore = 0; NULL != device && chore < PARSEC_DEV_MAX_NB_TYPE && PARSEC_DEV_NONE != incarnations[chore].type; chore++ ) {
            has_body |= ((graph->task_info[task_index].chore_mask & (1U << chore)) &&
                         (incarnations[chore].type & device->type));
        }
        if( NULL == device || !has_body ||
            !(graph->taskpool->super.devices_index_mask & (1U << device_index)) ) {
            graph_unhold(graph);
            return PARSEC_ERR_BAD_PARAM;
        }
        if( 0 != task->atomic_write.run ) {
            graph_unhold(graph);
            return PARSEC_ERR_NOT_SUPPORTED;
        }
    }
    if( NULL == graph->forced_device ) {
        if( device_index < 0 ) {
            graph_unhold(graph);
            return PARSEC_SUCCESS;  /* nothing was pinned */
        }
        graph->forced_device = (int16_t *)malloc(((size_t)graph->nb_tasks + 1) * sizeof(int16_t));
        if( NULL == graph->forced_device ) {
            graph_unhold(graph);
            return PARSEC_ERR_OUT_OF_RESOURCE;
        }
        for( int32_t slot = 0; slot <= graph->nb_tasks; slot++ ) {
            graph->forced_device[slot] = -1;
        }
    }
    graph->forced_device[task_index] = (int16_t)device_index;
    graph_unhold(graph);
    return PARSEC_SUCCESS;
}

int
parsec_dtd_graph_assign_priorities_from_timing(parsec_dtd_graph_t *graph, int64_t *critical_path_ns)
{
    int rc = graph_hold(graph);
    if( PARSEC_SUCCESS != rc ) {
        return rc;
    }
    if( NULL == graph->measured_ns ) {
        graph_unhold(graph);
        return PARSEC_ERR_NOT_FOUND;
    }
    for( int32_t task_index = 0; task_index < graph->nb_tasks; task_index++ ) {
        if( graph->measured_ns[task_index] < 0 ) {
            graph_unhold(graph);
            return PARSEC_ERR_NOT_FOUND;  /* some task has not been timed yet */
        }
    }
    graph_assign_bottom_levels(graph, graph->measured_ns, critical_path_ns);
    graph_unhold(graph);
    return PARSEC_SUCCESS;
}

int
parsec_dtd_graph_get_task_priority(const parsec_dtd_graph_t *graph, int task_index, int32_t *priority)
{
    if( NULL == graph || NULL == priority || task_index < 0 || task_index >= graph->nb_local ) {
        return PARSEC_ERR_BAD_PARAM;
    }
    if( NULL != graph->public_to_internal ) {
        task_index = graph->public_to_internal[task_index];
    }
    *priority = graph->task_info[task_index].priority;
    return PARSEC_SUCCESS;
}

/* **************************************************************************** */
/* Changing what a graph works on between launches                              */
/* **************************************************************************** */

int
parsec_dtd_graph_set_next_label(parsec_taskpool_t *taskpool, int64_t label)
{
    if( NULL == taskpool || PARSEC_TASKPOOL_TYPE_DTD != taskpool->taskpool_type ||
        GRAPH_NO_LABEL == label ) {
        return PARSEC_ERR_BAD_PARAM;
    }
    parsec_dtd_graph_t *graph = ((parsec_dtd_taskpool_t *)taskpool)->graph_capture;
    if( NULL == graph ) {
        return PARSEC_ERR_BAD_PARAM;
    }
    graph->pending_label = label;
    return PARSEC_SUCCESS;
}

static int
graph_label_entry_compare(const void *left, const void *right)
{
    const parsec_dtd_graph_label_entry_t *first = (const parsec_dtd_graph_label_entry_t *)left;
    const parsec_dtd_graph_label_entry_t *second = (const parsec_dtd_graph_label_entry_t *)right;
    if( first->label != second->label ) {
        return (first->label > second->label) ? 1 : -1;
    }
    return (first->task_index > second->task_index) - (first->task_index < second->task_index);
}

/* The graph is held by the caller. */
static void
graph_build_label_index(parsec_dtd_graph_t *graph)
{
    if( graph->label_index_built ) {
        return;
    }
    int32_t nb_labeled = 0;
    for( int32_t task_index = 0; task_index < graph->nb_tasks; task_index++ ) {
        if( GRAPH_NO_LABEL != graph->task_info[task_index].label &&
            0 == graph->task_info[task_index].stand_in_flows ) {
            nb_labeled++;
        }
    }
    graph->label_index = (parsec_dtd_graph_label_entry_t *)malloc(((size_t)nb_labeled + 1) * sizeof(*graph->label_index));
    if( NULL == graph->label_index ) {
        parsec_fatal("DTD graph: out of memory indexing the labels\n");
    }
    graph->nb_labeled = 0;
    for( int32_t task_index = 0; task_index < graph->nb_tasks; task_index++ ) {
        if( GRAPH_NO_LABEL != graph->task_info[task_index].label &&
            0 == graph->task_info[task_index].stand_in_flows ) {
            graph->label_index[graph->nb_labeled].label = graph->task_info[task_index].label;
            graph->label_index[graph->nb_labeled].task_index = task_index;
            graph->nb_labeled++;
        }
    }
    qsort(graph->label_index, (size_t)graph->nb_labeled, sizeof(*graph->label_index), graph_label_entry_compare);
    graph->label_index_built = 1;
}

/* The labeled tasks with this label are label_index[first] to label_index[last - 1]. */
static void
graph_find_label(const parsec_dtd_graph_t *graph, int64_t label, int32_t *first, int32_t *last)
{
    int32_t low = 0, high = graph->nb_labeled;
    while( low < high ) {  /* first entry not below the label */
        const int32_t middle = low + (high - low) / 2;
        if( graph->label_index[middle].label < label ) low = middle + 1; else high = middle;
    }
    *first = low;
    high = graph->nb_labeled;
    while( low < high ) {  /* first entry above the label */
        const int32_t middle = low + (high - low) / 2;
        if( graph->label_index[middle].label <= label ) low = middle + 1; else high = middle;
    }
    *last = low;
}

static parsec_dtd_task_param_t *
graph_param_of(const parsec_dtd_task_t *task, int param_index)
{
    const parsec_dtd_task_class_t *task_class = (const parsec_dtd_task_class_t *)task->super.task_class;
    if( param_index < 0 || param_index >= task_class->count_of_params ) {
        return NULL;
    }
    return GET_HEAD_OF_PARAM_LIST(task) + param_index;
}

/* Update one parameter of all the tasks that carry a label. Nothing is changed
 * unless every one of them accepts the new value. */
static int
graph_update_param(parsec_dtd_graph_t *graph, int64_t label, int param_index, int expected_op_type,
                   const void *value, size_t size, int *nb_updated)
{
    if( NULL != nb_updated ) {
        *nb_updated = 0;
    }
    if( GRAPH_NO_LABEL == label ) {
        return PARSEC_ERR_BAD_PARAM;
    }
    int rc = graph_hold(graph);
    if( PARSEC_SUCCESS != rc ) {
        return rc;
    }
    graph_build_label_index(graph);
    int32_t first, last;
    graph_find_label(graph, label, &first, &last);
    if( first == last ) {
        /* On several ranks the task may simply run elsewhere. */
        const int recorded = (NULL != graph->recorded_labels) &&
            (NULL != bsearch(&label, graph->recorded_labels, (size_t)graph->nb_recorded_labels,
                             sizeof(int64_t), graph_label_compare));
        graph_unhold(graph);
        return recorded ? PARSEC_SUCCESS : PARSEC_ERR_NOT_FOUND;
    }

    for( int32_t entry = first; entry < last; entry++ ) {
        const parsec_dtd_task_t *task = graph->tasks[graph->label_index[entry].task_index];
        const parsec_dtd_task_param_t *param = graph_param_of(task, param_index);
        if( NULL == param || expected_op_type != (int)(param->op_type & PARSEC_GET_OP_TYPE) ||
            (PARSEC_VALUE == expected_op_type && (size_t)param->arg_size != size) ) {
            graph_unhold(graph);
            return PARSEC_ERR_BAD_PARAM;
        }
    }
    for( int32_t entry = first; entry < last; entry++ ) {
        parsec_dtd_task_param_t *param =
            graph_param_of(graph->tasks[graph->label_index[entry].task_index], param_index);
        if( PARSEC_VALUE == expected_op_type ) {
            memcpy(param->pointer_to_tile, value, size);  /* the value lives in the task */
        } else {
            param->pointer_to_tile = (void *)value;
        }
    }
    if( NULL != nb_updated ) {
        *nb_updated = last - first;
    }
    graph_unhold(graph);
    return PARSEC_SUCCESS;
}

int
parsec_dtd_graph_set_value(parsec_dtd_graph_t *graph, int64_t label, int param_index,
                           const void *value, size_t size, int *nb_updated)
{
    if( NULL == value || 0 == size ) {
        return PARSEC_ERR_BAD_PARAM;
    }
    return graph_update_param(graph, label, param_index, PARSEC_VALUE, value, size, nb_updated);
}

int
parsec_dtd_graph_set_reference(parsec_dtd_graph_t *graph, int64_t label, int param_index,
                               void *reference, int *nb_updated)
{
    return graph_update_param(graph, label, param_index, PARSEC_REF, reference, 0, nb_updated);
}

static int
graph_tile_ref_compare(const void *left, const void *right)
{
    const parsec_dtd_tile_t *first = ((const parsec_dtd_graph_tile_ref_t *)left)->tile;
    const parsec_dtd_tile_t *second = ((const parsec_dtd_graph_tile_ref_t *)right)->tile;
    return (first > second) - (first < second);
}

static int
graph_pointer_compare(const void *left, const void *right)
{
    const void *first = *(const void *const *)left;
    const void *second = *(const void *const *)right;
    return (first > second) - (first < second);
}

/* Index in graph->tiles of a tile of the graph, -1 if the graph does not use it. */
static int32_t
graph_tile_index(const parsec_dtd_graph_t *graph, parsec_dtd_tile_t *tile)
{
    parsec_dtd_graph_tile_ref_t key = { tile, 0 };
    const parsec_dtd_graph_tile_ref_t *found = (const parsec_dtd_graph_tile_ref_t *)
        bsearch(&key, graph->tile_refs, (size_t)graph->nb_tiles, sizeof(*graph->tile_refs), graph_tile_ref_compare);
    return (NULL == found) ? -1 : found->index;
}

/* The graph is held by the caller. The tiles of a graph are found by pointer,
 * and the flows that name each one are listed once; the lists are by position in
 * graph->tiles, so they stay valid when a tile is replaced by another. */
static void
graph_build_tile_index(parsec_dtd_graph_t *graph)
{
    const int32_t nb_tiles = graph->nb_tiles;
    if( NULL == graph->tile_refs ) {
        graph->tile_refs = (parsec_dtd_graph_tile_ref_t *)malloc(((size_t)nb_tiles + 1) * sizeof(*graph->tile_refs));
        if( NULL == graph->tile_refs ) {
            parsec_fatal("DTD graph: out of memory indexing the tiles\n");
        }
        for( int32_t index = 0; index < nb_tiles; index++ ) {
            graph->tile_refs[index].tile = graph->tiles[index];
            graph->tile_refs[index].index = index;
        }
        qsort(graph->tile_refs, (size_t)nb_tiles, sizeof(*graph->tile_refs), graph_tile_ref_compare);
    }
    if( NULL != graph->tile_uses ) {
        return;
    }

    graph->tile_use_start = (int32_t *)calloc((size_t)nb_tiles + 2, sizeof(int32_t));
    if( NULL == graph->tile_use_start ) {
        parsec_fatal("DTD graph: out of memory indexing the tiles\n");
    }
    for( int pass = 0; pass < 2; pass++ ) {
        for( int32_t task_index = 0; task_index < graph->nb_tasks; task_index++ ) {
            const parsec_dtd_task_t *task = graph->tasks[task_index];
            for( int flow_index = 0; flow_index < task->super.task_class->nb_flows; flow_index++ ) {
                parsec_dtd_tile_t *tile = FLOW_OF(task, flow_index)->tile;
                if( NULL == tile ) {
                    continue;
                }
                const int32_t tile_slot = graph_tile_index(graph, tile);
                assert(tile_slot >= 0);
                if( 0 == pass ) {
                    graph->tile_use_start[tile_slot + 1]++;
                } else {
                    graph->tile_uses[graph->tile_use_start[tile_slot]].task_index = task_index;
                    graph->tile_uses[graph->tile_use_start[tile_slot]].flow_index = flow_index;
                    graph->tile_use_start[tile_slot]++;
                }
            }
        }
        if( 0 == pass ) {
            for( int32_t index = 0; index < nb_tiles; index++ ) {
                graph->tile_use_start[index + 1] += graph->tile_use_start[index];
            }
            graph->tile_uses = (parsec_dtd_graph_tile_use_t *)malloc(
                ((size_t)graph->tile_use_start[nb_tiles] + 1) * sizeof(*graph->tile_uses));
            if( NULL == graph->tile_uses ) {
                parsec_fatal("DTD graph: out of memory indexing the tiles\n");
            }
        }
    }
    /* The second pass moved every start to the end of its list: shift them back. */
    for( int32_t index = nb_tiles; index > 0; index-- ) {
        graph->tile_use_start[index] = graph->tile_use_start[index - 1];
    }
    graph->tile_use_start[0] = 0;
}

int
parsec_dtd_graph_rebind_tiles(parsec_dtd_graph_t *graph, int count,
                              parsec_dtd_tile_t *const from[], parsec_dtd_tile_t *const to[])
{
    if( count < 0 || (count > 0 && (NULL == from || NULL == to)) ) {
        return PARSEC_ERR_BAD_PARAM;
    }
    int rc = graph_hold(graph);
    if( PARSEC_SUCCESS != rc ) {
        return rc;
    }
    if( 0 == count ) {
        graph_unhold(graph);
        return PARSEC_SUCCESS;
    }
    graph_build_tile_index(graph);

    int32_t *slot_of = (int32_t *)malloc((size_t)count * sizeof(int32_t));
    uint8_t *is_rebound = (uint8_t *)calloc((size_t)graph->nb_tiles + 1, sizeof(uint8_t));
    parsec_dtd_tile_t **sorted_to = (parsec_dtd_tile_t **)malloc((size_t)count * sizeof(*sorted_to));
    if( NULL == slot_of || NULL == is_rebound || NULL == sorted_to ) {
        free(slot_of); free(is_rebound); free(sorted_to);
        graph_unhold(graph);
        return PARSEC_ERR_OUT_OF_RESOURCE;
    }

    /* The mapping must be a renaming: the tiles of the graph that are not
     * mentioned keep their name, and no two tiles may end up with the same one.
     * Then every dependency of the graph is still the one that was recorded. */
    for( int item = 0; PARSEC_SUCCESS == rc && item < count; item++ ) {
        if( NULL == from[item] || NULL == to[item] ) {
            rc = PARSEC_ERR_BAD_PARAM;
            break;
        }
        slot_of[item] = graph_tile_index(graph, from[item]);
        if( slot_of[item] < 0 ) {
            rc = PARSEC_ERR_NOT_FOUND;                 /* the graph does not use it */
        } else if( is_rebound[slot_of[item]] ) {
            rc = PARSEC_ERR_BAD_PARAM;                 /* named twice */
        } else if( FLUSHED == from[item]->flushed || FLUSHED == to[item]->flushed ) {
            rc = PARSEC_ERR_BAD_PARAM;                 /* flushed tiles are gone for good */
        } else if( graph->taskpool->super.context->nb_nodes > 1 && from[item]->rank != to[item]->rank ) {
            rc = PARSEC_ERR_BAD_PARAM;                 /* where tasks run and data go was recorded */
        } else {
            is_rebound[slot_of[item]] = 1;
            sorted_to[item] = to[item];
        }
    }
    if( PARSEC_SUCCESS == rc ) {
        qsort(sorted_to, (size_t)count, sizeof(*sorted_to), graph_pointer_compare);
        for( int item = 1; item < count; item++ ) {
            if( sorted_to[item] == sorted_to[item - 1] ) {
                rc = PARSEC_ERR_BAD_PARAM;             /* two tiles would become one */
            }
        }
    }
    for( int item = 0; PARSEC_SUCCESS == rc && item < count; item++ ) {
        const int32_t existing = graph_tile_index(graph, to[item]);
        if( existing >= 0 && !is_rebound[existing] ) {
            rc = PARSEC_ERR_BAD_PARAM;                 /* a tile of the graph that stays where it is */
        }
    }
    if( PARSEC_SUCCESS != rc ) {
        free(slot_of); free(is_rebound); free(sorted_to);
        graph_unhold(graph);
        return rc;
    }

    /* The graph keeps one reference on each of its tiles: take one on those that
     * come in, give back those of the ones that leave. A tile that only moves
     * around keeps its reference. */
    for( int item = 0; item < count; item++ ) {
        if( graph_tile_index(graph, to[item]) < 0 ) {
            parsec_dtd_tile_retain(to[item]);
        }
        if( NULL == bsearch(&from[item], sorted_to, (size_t)count, sizeof(*sorted_to), graph_pointer_compare) ) {
            (void)parsec_atomic_fetch_dec_int32(&from[item]->super.super.obj_reference_count);
        }
    }
    for( int item = 0; item < count; item++ ) {
        for( int32_t use = graph->tile_use_start[slot_of[item]]; use < graph->tile_use_start[slot_of[item] + 1]; use++ ) {
            parsec_dtd_task_t *task = graph->tasks[graph->tile_uses[use].task_index];
            FLOW_OF(task, graph->tile_uses[use].flow_index)->tile = to[item];
        }
    }
    for( int item = 0; item < count; item++ ) {
        graph->tiles[slot_of[item]] = to[item];
    }
    free(graph->tile_refs);  /* sorted by the old names: rebuilt when next needed */
    graph->tile_refs = NULL;

    free(slot_of); free(is_rebound); free(sorted_to);
    graph_unhold(graph);
    return PARSEC_SUCCESS;
}

/* **************************************************************************** */
/* Destruction                                                                  */
/* **************************************************************************** */

static void
graph_unlink(parsec_dtd_graph_t *graph)
{
    parsec_dtd_taskpool_t *dtd_tp = graph->taskpool;
    if( dtd_tp->graph_capture == graph ) {
        dtd_tp->graph_capture = NULL;
        return;
    }
    for( parsec_dtd_graph_t **link = &dtd_tp->graphs; NULL != *link; link = &(*link)->next ) {
        if( *link == graph ) {
            *link = graph->next;
            return;
        }
    }
}

static void
graph_free(parsec_dtd_graph_t *graph)
{
    graph_unlink(graph);

    for( int32_t task_index = 0; task_index < graph->nb_tasks; task_index++ ) {
        parsec_dtd_task_t *task = graph->tasks[task_index];
        task->graph = NULL;
        task->super.super.super.obj_reference_count = 1;
        parsec_thread_mempool_free(task->mempool_owner, task);
    }
    for( int32_t tile_index = 0; tile_index < graph->nb_tiles; tile_index++ ) {
        parsec_dtd_tile_t *tile = graph->tiles[tile_index];
        if( FLUSHED == tile->flushed ) {
            /* Flushed while we held it: the last holder gives the tile back. */
            parsec_dtd_tile_release(tile);
        } else {
            (void)parsec_atomic_fetch_dec_int32(&tile->super.super.obj_reference_count);
        }
    }

    graph_release_capture_state(graph);
    free(graph->tasks);
    free(graph->task_info);
    free(graph->start_ns);
    free(graph->measured_ns);
    free(graph->profile);
    free(graph->flow_source);
    free(graph->edge_bytes);
    free(graph->forced_device);
    free(graph->public_to_internal);
    free(graph->internal_to_public);
    free(graph->label_index);
    free(graph->tile_refs);
    free(graph->tile_use_start);
    free(graph->tile_uses);
    free(graph->tiles);
    free(graph->in_degree);
    free(graph->successor_start);
    free(graph->successors);
    free(graph->roots);
    free(graph->fanout_size);
    free(graph->fanout_readers);
    free((void *)graph->fanout_remaining);
    free(graph->fanout_copy);
    free((void *)graph->fanout_swapped);
    free(graph->handed_copy);
    free(graph->flow_fanout_start);
    free(graph->flow_fanout);
    free(graph->send_start);
    free(graph->sends);
    free(graph->recorded_labels);
    free(graph);
}

int
parsec_dtd_graph_destroy(parsec_dtd_graph_t *graph)
{
    if( NULL == graph ) {
        return PARSEC_ERR_BAD_PARAM;
    }
    if( 0 != graph->remaining ) {
        return PARSEC_ERR_EXISTS;
    }
    graph_free(graph);
    return PARSEC_SUCCESS;
}

void
parsec_dtd_graph_taskpool_fini(parsec_dtd_taskpool_t *dtd_tp)
{
    if( NULL != dtd_tp->graph_capture ) {
        graph_free(dtd_tp->graph_capture);
    }
    while( NULL != dtd_tp->graphs ) {
        graph_free(dtd_tp->graphs);
    }
}

int
parsec_dtd_graph_nb_tasks(const parsec_dtd_graph_t *graph)
{
    return (NULL == graph) ? 0 : graph->nb_local;
}

int
parsec_dtd_graph_nb_edges(const parsec_dtd_graph_t *graph)
{
    return (NULL == graph) ? 0 : graph->nb_edges;
}
