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

#include <stdlib.h>
#include <string.h>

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
    uint32_t  data_fed_flows;    /* flows that receive their data from a predecessor, one bit
                                  * per flow; the other tracked flows start from the data
                                  * copy their tile holds at launch time */
    uint8_t   chore_mask;
} parsec_dtd_graph_task_info_t;

/* What the capture remembers about a tile. */
typedef struct parsec_dtd_graph_tile_state_s {
    parsec_dtd_tile_t *tile;
    int32_t            last_writer;       /* task index, GRAPH_NO_TASK if none yet */
    uint8_t            last_writer_flow;
    int32_t            nb_readers;        /* readers since the last writer */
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

    /* Tasks of the current launch that have not completed yet. */
    volatile int32_t                 remaining;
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
    graph->state = GRAPH_STATE_CAPTURING;
    dtd_tp->graph_capture = graph;
    return PARSEC_SUCCESS;
}

void
parsec_dtd_graph_capture_task(parsec_dtd_taskpool_t *dtd_tp, parsec_dtd_task_t *task)
{
    parsec_dtd_graph_t *graph = dtd_tp->graph_capture;
    const parsec_task_class_t *task_class = task->super.task_class;
    assert(NULL != graph);

    assert(parsec_dtd_task_is_local(task));

    /* Only CPU bodies are supported for now: the device layer keeps its own
     * accounting on the data copies of a task. */
    for( int chore = 0; NULL != task_class->incarnations[chore].hook; chore++ ) {
        if( (task->super.chore_mask & (1U << chore)) &&
            PARSEC_DEV_IS_GPU(task_class->incarnations[chore].type) ) {
            parsec_fatal("DTD graph: task class '%s' has a device chore, only CPU tasks can be captured\n",
                         task_class->name);
        }
    }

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
        if( PARSEC_ATOMIC_WRITE == (flow->op_type & PARSEC_GET_OP_TYPE) ) {
            parsec_fatal("DTD graph: PARSEC_ATOMIC_WRITE flows cannot be captured\n");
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
        } else {
            if( GRAPH_NO_TASK != state->last_writer ) {
                graph_add_edge(graph, state->last_writer, state->last_writer_flow,
                               task_index, (uint8_t)flow_index, 1);
            }
            state->readers = (int32_t *)graph_grow(state->readers, &state->capacity_readers,
                                                   state->nb_readers + 1, sizeof(int32_t));
            state->readers[state->nb_readers++] = task_index;
        }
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
    parsec_dtd_graph_capture_task(dtd_tp, flush_task);

    /* What a flush does once, as opposed to at every launch: the tile is out of
     * the data collection from now on, and no further task may use it. The
     * graph keeps the tile alive for as long as it can be launched. */
    tile->flushed = FLUSHED;
    parsec_dtd_tile_remove(tile->dc, tile->key);
    return 1;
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
        /* Flows nobody feeds start from whatever the tile holds right now. */
        if( !graph_flow_is_tracked(flow) ||
            !(graph->task_info[task_index].data_fed_flows & (1U << flow_index)) ) {
            data->data_in = flow->tile->data_copy;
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

    for( int32_t edge_index = graph->successor_start[task_index];
         edge_index < graph->successor_start[task_index + 1]; edge_index++ ) {
        const parsec_dtd_graph_edge_t *edge = &graph->successors[edge_index];
        parsec_dtd_task_t *successor = graph->tasks[edge->successor];

        /* The data must be in place before the successor can be seen ready:
         * the atomic decrement below orders it for whoever releases the last
         * dependency. */
        if( edge->carries_data ) {
            successor->super.data[edge->successor_flow].data_in =
                task->super.data[edge->predecessor_flow].data_out;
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
parsec_dtd_graph_task_done(parsec_dtd_task_t *task)
{
    (void)parsec_atomic_fetch_dec_int32(&task->graph->remaining);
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
