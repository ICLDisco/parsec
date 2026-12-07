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
 * See docs/design/dtd-record-replay.md.
 */

#include "parsec/parsec_config.h"

#include <stdint.h>
#include <stdlib.h>
#include <string.h>
#include <time.h>

#include "parsec/parsec_internal.h"
#include "parsec/scheduling.h"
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

/* A dependency as stored in the successor table of the finished graph. */
typedef struct parsec_dtd_graph_edge_s {
    int32_t  successor;
    uint8_t  predecessor_flow;
    uint8_t  successor_flow;
    uint8_t  carries_data;
} parsec_dtd_graph_edge_t;

/* What a launch must restore on a task to bring it back to its recorded state. */
typedef struct parsec_dtd_graph_task_info_s {
    int32_t   priority;          /* a body that returns AGAIN gets demoted */
    int32_t   recorded_priority; /* what the task was inserted with, the base of assigned priorities */
    int64_t   label;             /* chosen by the user to find the task again, GRAPH_NO_LABEL if none */
    uint32_t  data_fed_flows;    /* flows that receive their data from a predecessor, one bit
                                  * per flow; the other tracked flows start from the data
                                  * copy their tile holds at launch time */
    uint8_t   chore_mask;
} parsec_dtd_graph_task_info_t;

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

    /* The recorded tasks, in insertion order. */
    int32_t                          nb_tasks;
    int32_t                          capacity_tasks;
    parsec_dtd_task_t              **tasks;
    parsec_dtd_graph_task_info_t    *task_info;      /* same indexing as tasks */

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

    /* Built when first needed, once the graph is finished (it is immutable):
     * the labeled tasks, and for every tile of graph->tiles the flows that name it. */
    int64_t                          pending_label;  /* for the next task recorded */
    int32_t                          nb_labeled;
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

/* A copy is held for the task that is going to work on it: kept alive, and, for a reader,
 * counted among the readers, which is what keeps a device from evicting it in the meantime
 * and a writer from starting on it. The two are given back at different times, see
 * parsec_dtd_graph_release_deps() and parsec_dtd_graph_release_data(). */
static inline void
graph_pin_copy(parsec_data_copy_t *copy, const parsec_dtd_flow_info_t *flow)
{
    parsec_dtd_retain_data_copy(copy);
    if( PARSEC_INPUT == (flow->op_type & PARSEC_GET_OP_TYPE) ) {
        (void)parsec_dtd_data_copy_reader_retain(copy);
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
    if( taskpool->context->nb_nodes > 1 ) {
        return PARSEC_ERR_NOT_SUPPORTED;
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

/* The fences of the runs of PARSEC_ATOMIC_WRITE accesses (the empty prologue and epilogue tasks) are
 * recorded like in a regular insertion, with the same rule and from the same kind of state, so that a
 * recorded run is ordered as an inserted one: the members of a run depend on what came before it and
 * are not ordered among themselves, and whatever follows the run depends on its epilogue, which waits
 * for all of them. The fences must be recorded before the task that needs them. */
static void
graph_insert_atomic_write_fences(parsec_dtd_taskpool_t *dtd_tp, parsec_dtd_graph_t *graph,
                                 parsec_dtd_task_t *task)
{
    const parsec_task_class_t *task_class = task->super.task_class;

    if( parsec_dtd_is_atomic_write_fence((const parsec_dtd_task_class_t *)task_class) ) {
        return;  /* a fence needs no fence */
    }
    for( int flow_index = 0; flow_index < task_class->nb_flows; flow_index++ ) {
        parsec_dtd_flow_info_t *flow = FLOW_OF(task, flow_index);
        if( !graph_flow_is_tracked(flow) || FLUSHED == flow->tile->flushed ) {
            continue;  /* the second one is reported with the task */
        }
        parsec_dtd_graph_tile_state_t *state = graph_tile_state(graph, flow->tile);
        /* A label is meant for the task of the user, not for a fence. */
        const int64_t pending_label = graph->pending_label;
        graph->pending_label = GRAPH_NO_LABEL;
        parsec_dtd_atomic_write_order_with(dtd_tp, task, flow->tile, flow->op_type, &state->atomic_write);
        graph->pending_label = pending_label;
    }
}

void
parsec_dtd_graph_capture_task(parsec_dtd_taskpool_t *dtd_tp, parsec_dtd_task_t *task)
{
    parsec_dtd_graph_t *graph = dtd_tp->graph_capture;
    const parsec_task_class_t *task_class = task->super.task_class;
    assert(NULL != graph);

    assert(parsec_dtd_task_is_local(task));

    graph_insert_atomic_write_fences(dtd_tp, graph, task);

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
        if( !graph_flow_is_tracked(flow) ) {
            continue;  /* the user manages the ordering of this one */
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
     * nothing to move, but the node marks the last use of the tile. */
    const parsec_task_class_t *flush_class = dtd_tp->super.task_classes_array[PARSEC_DTD_FLUSH_TC_ID];
    parsec_dtd_task_t *flush_task = parsec_dtd_create_and_initialize_task(dtd_tp,
                                        (parsec_task_class_t *)flush_class,
                                        dtd_tp->super.context->my_rank);
    flush_task->super.priority = 0;
    flush_task->super.chore_mask = 1;  /* the flush class has a single incarnation */
    int flow_index = 0;
    parsec_dtd_set_params_of_task(flush_task, tile, PARSEC_INOUT, &flow_index, NULL, NULL, PASSED_BY_REF);
    FLOW_OF(flush_task, 0)->arena_index = tile->arena_index;
    /* A label set for the next task is meant for a task of the user, not for this one. */
    const int64_t pending_label = graph->pending_label;
    graph->pending_label = GRAPH_NO_LABEL;
    parsec_dtd_graph_capture_task(dtd_tp, flush_task);
    graph->pending_label = pending_label;

    /* What a flush does once, as opposed to at every launch: the tile is out of
     * the data collection from now on, and no further task may use it. The
     * graph keeps the tile alive for as long as it can be launched. */
    tile->flushed = FLUSHED;
    parsec_dtd_tile_remove(tile->dc, tile->key);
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
    }
    free(fill_cursor);
    graph->nb_edges = graph->nb_raw_edges;

    graph->nb_roots = 0;
    for( int32_t task_index = 0; task_index < nb_tasks; task_index++ ) {
        if( 0 == graph->in_degree[task_index] ) {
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
            }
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
    if( 0 == nb_tasks ) {
        return PARSEC_SUCCESS;
    }
    parsec_dtd_taskpool_t *dtd_tp = graph->taskpool;
    if( NULL == dtd_tp->super.context ) {
        return PARSEC_ERR_BAD_PARAM;
    }
    /* Claim the graph: only one launch may be in flight. */
    if( !parsec_atomic_cas_int32(&graph->remaining, 0, nb_tasks) ) {
        return PARSEC_ERR_EXISTS;
    }

    for( int32_t task_index = 0; task_index < nb_tasks; task_index++ ) {
        graph_reset_task(graph, task_index);
    }

    /* One update for the whole graph, before any task can complete. */
    dtd_tp->super.tdm.module->taskpool_addto_nb_tasks(&dtd_tp->super, nb_tasks);

    parsec_execution_stream_t *es = parsec_my_execution_stream();
    parsec_list_item_t *ready_ring = NULL;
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
    parsec_list_item_t *ready_ring = NULL;

    if( graph->timing_enabled && 0 != graph->start_ns[task_index] ) {
        graph->measured_ns[task_index] = (int64_t)(graph_now_ns() - graph->start_ns[task_index]);
        graph->start_ns[task_index] = 0;
    }

    /* A reader is not one any more once it has completed. Its successors may be writers of the
     * same copy, which would be turned away while the count is up. */
    for( int flow_index = 0; flow_index < task->super.task_class->nb_flows; flow_index++ ) {
        const parsec_dtd_flow_info_t *flow = FLOW_OF(task, flow_index);
        parsec_data_copy_t *copy = task->super.data[flow_index].data_in;
        if( graph_flow_is_tracked(flow) && NULL != copy &&
            PARSEC_INPUT == (flow->op_type & PARSEC_GET_OP_TYPE) ) {
            (void)parsec_dtd_data_copy_reader_release(copy);
        }
    }

    for( int32_t edge_index = graph->successor_start[task_index];
         edge_index < graph->successor_start[task_index + 1]; edge_index++ ) {
        const parsec_dtd_graph_edge_t *edge = &graph->successors[edge_index];
        parsec_dtd_task_t *successor = graph->tasks[edge->successor];

        /* The data must be in place before the successor can be seen ready:
         * the atomic decrement below orders it for whoever releases the last
         * dependency. */
        if( edge->carries_data ) {
            parsec_data_copy_t *handed_over = task->super.data[edge->predecessor_flow].data_out;
            successor->super.data[edge->successor_flow].data_in = handed_over;
            if( NULL != handed_over ) {
                /* given back when the successor completes */
                graph_pin_copy(handed_over, FLOW_OF(successor, edge->successor_flow));
            }
        }
        if( 1 == parsec_atomic_fetch_dec_int32(&successor->flow_count) ) {
            parsec_list_item_t *item = (parsec_list_item_t *)successor;
            ready_ring = (NULL == ready_ring) ? item : parsec_list_item_ring_push(ready_ring, item);
        }
    }
    if( NULL != ready_ring ) {
        __parsec_schedule(es, (parsec_task_t *)ready_ring, 0);
    }
}

void
parsec_dtd_graph_release_data(parsec_dtd_task_t *task)
{
    const int nb_flows = task->super.task_class->nb_flows;
    for( int flow_index = 0; flow_index < nb_flows; flow_index++ ) {
        parsec_data_copy_t *copy = task->super.data[flow_index].data_in;
        if( graph_flow_is_tracked(FLOW_OF(task, flow_index)) && NULL != copy ) {
            parsec_dtd_release_data_copy(copy);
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

void
parsec_dtd_graph_task_started(parsec_dtd_task_t *task)
{
    parsec_dtd_graph_t *graph = task->graph;
    if( graph->timing_enabled ) {
        graph->start_ns[task->graph_index] = graph_now_ns();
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

int
parsec_dtd_graph_set_timing(parsec_dtd_graph_t *graph, int enable)
{
    int rc = graph_hold(graph);
    if( PARSEC_SUCCESS != rc ) {
        return rc;
    }
    if( enable && NULL == graph->start_ns ) {
        const size_t nb_slots = (size_t)graph->nb_tasks + 1;
        graph->start_ns = (uint64_t *)calloc(nb_slots, sizeof(uint64_t));
        graph->measured_ns = (int64_t *)malloc(nb_slots * sizeof(int64_t));
        if( NULL == graph->start_ns || NULL == graph->measured_ns ) {
            free(graph->start_ns);
            free(graph->measured_ns);
            graph->start_ns = NULL;
            graph->measured_ns = NULL;
            graph_unhold(graph);
            return PARSEC_ERR_OUT_OF_RESOURCE;
        }
        for( size_t slot = 0; slot < nb_slots; slot++ ) {
            graph->measured_ns[slot] = -1;
        }
    }
    graph->timing_enabled = enable ? 1 : 0;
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
    if( NULL == graph || NULL == priority || task_index < 0 || task_index >= graph->nb_tasks ) {
        return PARSEC_ERR_BAD_PARAM;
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
        if( GRAPH_NO_LABEL != graph->task_info[task_index].label ) {
            nb_labeled++;
        }
    }
    graph->label_index = (parsec_dtd_graph_label_entry_t *)malloc(((size_t)nb_labeled + 1) * sizeof(*graph->label_index));
    if( NULL == graph->label_index ) {
        parsec_fatal("DTD graph: out of memory indexing the labels\n");
    }
    graph->nb_labeled = 0;
    for( int32_t task_index = 0; task_index < graph->nb_tasks; task_index++ ) {
        if( GRAPH_NO_LABEL != graph->task_info[task_index].label ) {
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
        graph_unhold(graph);
        return PARSEC_ERR_NOT_FOUND;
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
    free(graph->label_index);
    free(graph->tile_refs);
    free(graph->tile_use_start);
    free(graph->tile_uses);
    free(graph->tiles);
    free(graph->in_degree);
    free(graph->successor_start);
    free(graph->successors);
    free(graph->roots);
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
    return (NULL == graph) ? 0 : graph->nb_tasks;
}

int
parsec_dtd_graph_nb_edges(const parsec_dtd_graph_t *graph)
{
    return (NULL == graph) ? 0 : graph->nb_edges;
}
