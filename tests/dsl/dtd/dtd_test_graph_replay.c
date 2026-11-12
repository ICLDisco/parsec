/*
 * Copyright (c) 2026      NVIDIA Corporation.  All rights reserved.
 */

/* Record and replay of DTD task sequences.
 *
 * Each scenario builds a small taskpool, captures a sequence of insertions,
 * launches the resulting graph one or several times and checks the outcome:
 *
 *   differential   a pseudo-random order-sensitive task sequence, run by regular
 *                  insertion and by repeated launches, against a sequential
 *                  reference; any dependency the graph misses changes the result
 *   war_fanout     write, many readers, write: readers must see exactly the
 *                  first write, at every launch
 *   no_data        tasks without data are all roots; their parameters survive
 *                  the launches
 *   busy_and_errors  error codes, relaunch and destroy while running
 *   again          bodies that decline once per launch (PARSEC_HOOK_RETURN_AGAIN)
 *   tile_lifetime  tiles are left in a usable state by destroying a graph
 *   leftover_graph the taskpool destroys the graphs the user forgot
 */

#include "parsec/runtime.h"

#include <stdlib.h>
#include <stdio.h>
#include <string.h>
#include <time.h>
#include <unistd.h>

#include "tests/tests_data.h"
#include "tests/tests_runtime.h"
#include "parsec/interfaces/dtd/insert_function_internal.h"
#include "parsec/utils/debug.h"
#include "parsec/data_dist/matrix/two_dim_rectangle_cyclic.h"

/* ------------------------------------------------------------------------- */
/* Fixture: a taskpool over a data collection of one-element tiles           */
/* ------------------------------------------------------------------------- */

typedef struct {
    parsec_context_t         *context;
    parsec_taskpool_t        *taskpool;
    parsec_tiled_matrix_t    *matrix;
    parsec_data_collection_t *collection;
    int                       arena;       /* arena datatype id used as region info */
    int                       nb_tiles;
} fixture_t;

static void
fixture_init(fixture_t *fixture, parsec_context_t *context, int nb_tiles)
{
    int rc;
    fixture->context = context;
    fixture->nb_tiles = nb_tiles;
    fixture->taskpool = parsec_dtd_taskpool_new();

    parsec_arena_datatype_t *adt = parsec_matrix_adt_new_rect(parsec_datatype_int32_t, 1, 1, 1);
    parsec_dtd_attach_arena_datatype(context, adt, &fixture->arena);

    fixture->matrix = create_and_distribute_data(0, 1, 1, nb_tiles);
    fixture->collection = (parsec_data_collection_t *)fixture->matrix;
    parsec_data_collection_set_key(fixture->collection, "A");
    parsec_dtd_data_collection_init(fixture->collection);

    rc = parsec_context_add_taskpool(context, fixture->taskpool);
    PARSEC_CHECK_ERROR(rc, "parsec_context_add_taskpool");
}

static void
fixture_fini(fixture_t *fixture)
{
    parsec_taskpool_free(fixture->taskpool);
    parsec_dtd_data_collection_fini(fixture->collection);
    free_data(fixture->matrix);
    parsec_dtd_free_arena_datatype(fixture->context, fixture->arena);
}

static parsec_dtd_tile_t *
tile_of(fixture_t *fixture, int tile_index)
{
    parsec_data_collection_t *collection = fixture->collection;
    return parsec_dtd_tile_of(collection, collection->data_key(collection, tile_index, 0));
}

static uint32_t *
tile_storage(fixture_t *fixture, int tile_index)
{
    parsec_data_collection_t *collection = fixture->collection;
    parsec_data_t *data = collection->data_of_key(collection, collection->data_key(collection, tile_index, 0));
    return (uint32_t *)data->device_copies[0]->device_private;
}

static void
wait_for_taskpool(fixture_t *fixture)
{
    int rc = parsec_taskpool_wait(fixture->taskpool);
    PARSEC_CHECK_ERROR(rc, "parsec_taskpool_wait");
}

static int
expect(int condition, const char *scenario, const char *what)
{
    if( !condition ) {
        parsec_output(0, "[%s] FAILED: %s\n", scenario, what);
        return 1;
    }
    return 0;
}

/* ------------------------------------------------------------------------- */
/* Task bodies shared by several scenarios                                   */
/* ------------------------------------------------------------------------- */

static volatile int32_t bodies_executed = 0;

static uint32_t
apply_mix(uint32_t old_value, uint32_t first, uint32_t second, int salt)
{
    return old_value * 31u + first * 17u + second * 13u + (uint32_t)salt;
}

static uint32_t
apply_inc(uint32_t old_value, int salt)
{
    return old_value * 3u + (uint32_t)salt;
}

static int
body_mix(parsec_execution_stream_t *es, parsec_task_t *this_task)
{
    (void)es;
    uint32_t *written, *first, *second;
    int salt;
    parsec_dtd_unpack_args(this_task, &written, &first, &second, &salt);
    *written = apply_mix(*written, *first, *second, salt);
    (void)parsec_atomic_fetch_inc_int32(&bodies_executed);
    return PARSEC_HOOK_RETURN_DONE;
}

static int
body_inc(parsec_execution_stream_t *es, parsec_task_t *this_task)
{
    (void)es;
    uint32_t *written;
    int salt;
    parsec_dtd_unpack_args(this_task, &written, &salt);
    *written = apply_inc(*written, salt);
    (void)parsec_atomic_fetch_inc_int32(&bodies_executed);
    return PARSEC_HOOK_RETURN_DONE;
}

/* ------------------------------------------------------------------------- */
/* Scenario: differential                                                    */
/* ------------------------------------------------------------------------- */

#define DIFF_NB_TILES    12
#define DIFF_NB_TASKS    3000
#define DIFF_NB_LAUNCHES 5

typedef struct {
    int is_mix;      /* mix: write from two reads; otherwise inc: update alone */
    int write_tile;
    int read_tile_1;
    int read_tile_2;
    int salt;
} operation_t;

static operation_t operations[DIFF_NB_TASKS];

static uint32_t
initial_value(int tile_index)
{
    return (uint32_t)tile_index * 1000u + 7u;
}

static void
generate_operations(unsigned int seed)
{
    unsigned int state = seed;
#define NEXT_RANDOM() (state = state * 1103515245u + 12345u, (state >> 8))
    for( int index = 0; index < DIFF_NB_TASKS; index++ ) {
        operation_t *operation = &operations[index];
        operation->is_mix = (NEXT_RANDOM() % 10) < 7;
        operation->write_tile = (int)(NEXT_RANDOM() % DIFF_NB_TILES);
        do {
            operation->read_tile_1 = (int)(NEXT_RANDOM() % DIFF_NB_TILES);
        } while( operation->read_tile_1 == operation->write_tile );
        do {
            operation->read_tile_2 = (int)(NEXT_RANDOM() % DIFF_NB_TILES);
        } while( operation->read_tile_2 == operation->write_tile ||
                 operation->read_tile_2 == operation->read_tile_1 );
        operation->salt = (int)(NEXT_RANDOM() % 1000);
    }
#undef NEXT_RANDOM
}

static void
compute_reference(uint32_t *reference)
{
    for( int tile_index = 0; tile_index < DIFF_NB_TILES; tile_index++ ) {
        reference[tile_index] = initial_value(tile_index);
    }
    for( int index = 0; index < DIFF_NB_TASKS; index++ ) {
        const operation_t *operation = &operations[index];
        if( operation->is_mix ) {
            reference[operation->write_tile] = apply_mix(reference[operation->write_tile],
                                                         reference[operation->read_tile_1],
                                                         reference[operation->read_tile_2],
                                                         operation->salt);
        } else {
            reference[operation->write_tile] = apply_inc(reference[operation->write_tile],
                                                         operation->salt);
        }
    }
}

static void
diff_reset_tiles(fixture_t *fixture)
{
    for( int tile_index = 0; tile_index < DIFF_NB_TILES; tile_index++ ) {
        *tile_storage(fixture, tile_index) = initial_value(tile_index);
    }
}

static int
diff_count_mismatches(fixture_t *fixture, const uint32_t *reference, const char *what)
{
    int mismatches = 0;
    for( int tile_index = 0; tile_index < DIFF_NB_TILES; tile_index++ ) {
        uint32_t value = *tile_storage(fixture, tile_index);
        if( value != reference[tile_index] ) {
            parsec_output(0, "[differential] %s: tile %d holds %u, expected %u\n",
                          what, tile_index, value, reference[tile_index]);
            mismatches++;
        }
    }
    return mismatches;
}

static void
diff_insert_operations(fixture_t *fixture)
{
    parsec_taskpool_t *taskpool = fixture->taskpool;
    const int arena = fixture->arena;
    for( int index = 0; index < DIFF_NB_TASKS; index++ ) {
        operation_t *operation = &operations[index];
        if( operation->is_mix ) {
            parsec_dtd_insert_task(taskpool, body_mix, 0, PARSEC_DEV_CPU, "Mix",
                                   PASSED_BY_REF, tile_of(fixture, operation->write_tile),  PARSEC_INOUT | arena | PARSEC_AFFINITY,
                                   PASSED_BY_REF, tile_of(fixture, operation->read_tile_1), PARSEC_INPUT | arena,
                                   PASSED_BY_REF, tile_of(fixture, operation->read_tile_2), PARSEC_INPUT | arena,
                                   sizeof(int), &operation->salt, PARSEC_VALUE,
                                   PARSEC_DTD_ARG_END);
        } else {
            parsec_dtd_insert_task(taskpool, body_inc, 0, PARSEC_DEV_CPU, "Inc",
                                   PASSED_BY_REF, tile_of(fixture, operation->write_tile), PARSEC_INOUT | arena | PARSEC_AFFINITY,
                                   sizeof(int), &operation->salt, PARSEC_VALUE,
                                   PARSEC_DTD_ARG_END);
        }
    }
}

static double
now_seconds(void)
{
    struct timespec now;
    clock_gettime(CLOCK_MONOTONIC, &now);
    return (double)now.tv_sec + 1e-9 * (double)now.tv_nsec;
}

static int
scenario_differential(parsec_context_t *context)
{
    static const char *name = "differential";
    int failures = 0, rc;
    fixture_t fixture;
    fixture_init(&fixture, context, DIFF_NB_TILES);

    generate_operations(20260512u);
    uint32_t reference[DIFF_NB_TILES];
    compute_reference(reference);

    /* The regular insertion, as the baseline. */
    diff_reset_tiles(&fixture);
    bodies_executed = 0;
    double begin = now_seconds();
    diff_insert_operations(&fixture);
    parsec_dtd_data_flush_all(fixture.taskpool, fixture.collection);
    wait_for_taskpool(&fixture);
    double insertion_time = now_seconds() - begin;
    failures += diff_count_mismatches(&fixture, reference, "insertion");
    failures += expect(DIFF_NB_TASKS == bodies_executed, name, "insertion ran every body once");

    /* Capture once, with the flush of the data inside the capture. */
    rc = parsec_dtd_graph_begin_capture(fixture.taskpool);
    PARSEC_CHECK_ERROR(rc, "parsec_dtd_graph_begin_capture");
    bodies_executed = 0;
    diff_insert_operations(&fixture);
    parsec_dtd_data_flush_all(fixture.taskpool, fixture.collection);
    parsec_dtd_graph_t *graph = NULL;
    rc = parsec_dtd_graph_end_capture(fixture.taskpool, &graph);
    PARSEC_CHECK_ERROR(rc, "parsec_dtd_graph_end_capture");

    failures += expect(0 == bodies_executed, name, "capture executes nothing");
    failures += expect(parsec_dtd_graph_nb_tasks(graph) > DIFF_NB_TASKS, name,
                       "the graph holds the operations and the flushes");
    parsec_output(0, "[%s] graph: %d tasks (%d operations), %d dependencies\n", name,
                  parsec_dtd_graph_nb_tasks(graph), DIFF_NB_TASKS, parsec_dtd_graph_nb_edges(graph));

    double launch_time = 0.0;
    for( int launch = 0; launch < DIFF_NB_LAUNCHES; launch++ ) {
        diff_reset_tiles(&fixture);
        bodies_executed = 0;
        begin = now_seconds();
        rc = parsec_dtd_graph_launch(graph);
        PARSEC_CHECK_ERROR(rc, "parsec_dtd_graph_launch");
        wait_for_taskpool(&fixture);
        launch_time += now_seconds() - begin;

        char what[64];
        snprintf(what, sizeof(what), "launch %d", launch);
        failures += diff_count_mismatches(&fixture, reference, what);
        failures += expect(DIFF_NB_TASKS == bodies_executed, name, "a launch ran every body exactly once");
    }
    parsec_output(0, "[%s] insertion: %.2f us/task, launch: %.2f us/task (mean of %d launches)\n",
                  name, 1e6 * insertion_time / DIFF_NB_TASKS,
                  1e6 * launch_time / DIFF_NB_LAUNCHES / DIFF_NB_TASKS, DIFF_NB_LAUNCHES);

    rc = parsec_dtd_graph_destroy(graph);
    failures += expect(PARSEC_SUCCESS == rc, name, "destroy of an idle graph succeeds");

    fixture_fini(&fixture);
    return failures;
}

/* ------------------------------------------------------------------------- */
/* Scenario: write, many readers, write                                      */
/* ------------------------------------------------------------------------- */

#define WAR_NB_TILES    4
#define WAR_NB_READERS  200
#define WAR_NB_LAUNCHES 5

static volatile int32_t raw_errors = 0;
static volatile int32_t war_errors = 0;

static int
body_war_read(parsec_execution_stream_t *es, parsec_task_t *this_task)
{
    (void)es;
    uint32_t *data;
    parsec_dtd_unpack_args(this_task, &data);
    if( *data < 1 ) (void)parsec_atomic_fetch_inc_int32(&raw_errors);
    if( *data > 1 ) (void)parsec_atomic_fetch_inc_int32(&war_errors);
    (void)parsec_atomic_fetch_inc_int32(&bodies_executed);
    return PARSEC_HOOK_RETURN_DONE;
}

static int
body_war_write(parsec_execution_stream_t *es, parsec_task_t *this_task)
{
    (void)es;
    uint32_t *data;
    parsec_dtd_unpack_args(this_task, &data);
    *data += 1;
    (void)parsec_atomic_fetch_inc_int32(&bodies_executed);
    return PARSEC_HOOK_RETURN_DONE;
}

static int
scenario_war_fanout(parsec_context_t *context)
{
    static const char *name = "war_fanout";
    int failures = 0, rc;
    fixture_t fixture;
    fixture_init(&fixture, context, WAR_NB_TILES);

    rc = parsec_dtd_graph_begin_capture(fixture.taskpool);
    PARSEC_CHECK_ERROR(rc, "parsec_dtd_graph_begin_capture");
    for( int tile_index = 0; tile_index < WAR_NB_TILES; tile_index++ ) {
        parsec_dtd_insert_task(fixture.taskpool, body_war_write, 0, PARSEC_DEV_CPU, "Write",
                               PASSED_BY_REF, tile_of(&fixture, tile_index), PARSEC_INOUT | fixture.arena | PARSEC_AFFINITY,
                               PARSEC_DTD_ARG_END);
        for( int reader = 0; reader < WAR_NB_READERS; reader++ ) {
            parsec_dtd_insert_task(fixture.taskpool, body_war_read, 0, PARSEC_DEV_CPU, "Read",
                                   PASSED_BY_REF, tile_of(&fixture, tile_index), PARSEC_INPUT | fixture.arena | PARSEC_AFFINITY,
                                   PARSEC_DTD_ARG_END);
        }
        parsec_dtd_insert_task(fixture.taskpool, body_war_write, 0, PARSEC_DEV_CPU, "Write",
                               PASSED_BY_REF, tile_of(&fixture, tile_index), PARSEC_INOUT | fixture.arena | PARSEC_AFFINITY,
                               PARSEC_DTD_ARG_END);
    }
    parsec_dtd_data_flush_all(fixture.taskpool, fixture.collection);
    parsec_dtd_graph_t *graph = NULL;
    rc = parsec_dtd_graph_end_capture(fixture.taskpool, &graph);
    PARSEC_CHECK_ERROR(rc, "parsec_dtd_graph_end_capture");

    for( int launch = 0; launch < WAR_NB_LAUNCHES; launch++ ) {
        for( int tile_index = 0; tile_index < WAR_NB_TILES; tile_index++ ) {
            *tile_storage(&fixture, tile_index) = 0;
        }
        raw_errors = war_errors = bodies_executed = 0;
        rc = parsec_dtd_graph_launch(graph);
        PARSEC_CHECK_ERROR(rc, "parsec_dtd_graph_launch");
        wait_for_taskpool(&fixture);

        failures += expect(0 == raw_errors, name, "no reader ran before the first write");
        failures += expect(0 == war_errors, name, "no reader ran after the second write");
        failures += expect(WAR_NB_TILES * (WAR_NB_READERS + 2) == bodies_executed, name,
                           "every task ran exactly once");
        for( int tile_index = 0; tile_index < WAR_NB_TILES; tile_index++ ) {
            failures += expect(2 == *tile_storage(&fixture, tile_index), name,
                               "both writes landed on every tile");
        }
    }

    rc = parsec_dtd_graph_destroy(graph);
    failures += expect(PARSEC_SUCCESS == rc, name, "destroy succeeds");
    fixture_fini(&fixture);
    return failures;
}

/* ------------------------------------------------------------------------- */
/* Scenario: tasks without data                                              */
/* ------------------------------------------------------------------------- */

#define NODATA_NB_TASKS    5000
#define NODATA_NB_LAUNCHES 3

static volatile int64_t value_sum = 0;

static int
body_add_value(parsec_execution_stream_t *es, parsec_task_t *this_task)
{
    (void)es;
    int value;
    parsec_dtd_unpack_args(this_task, &value);
    (void)parsec_atomic_fetch_add_int64((volatile int64_t *)&value_sum, value);
    (void)parsec_atomic_fetch_inc_int32(&bodies_executed);
    return PARSEC_HOOK_RETURN_DONE;
}

static int
scenario_no_data(parsec_context_t *context)
{
    static const char *name = "no_data";
    int failures = 0, rc;
    fixture_t fixture;
    fixture_init(&fixture, context, 1);

    int values[NODATA_NB_TASKS];
    int64_t expected_sum = 0;

    rc = parsec_dtd_graph_begin_capture(fixture.taskpool);
    PARSEC_CHECK_ERROR(rc, "parsec_dtd_graph_begin_capture");
    for( int index = 0; index < NODATA_NB_TASKS; index++ ) {
        values[index] = index + 1;
        expected_sum += values[index];
        parsec_dtd_insert_task(fixture.taskpool, body_add_value, 0, PARSEC_DEV_CPU, "AddValue",
                               sizeof(int), &values[index], PARSEC_VALUE,
                               PARSEC_DTD_ARG_END);
    }
    parsec_dtd_graph_t *graph = NULL;
    rc = parsec_dtd_graph_end_capture(fixture.taskpool, &graph);
    PARSEC_CHECK_ERROR(rc, "parsec_dtd_graph_end_capture");

    failures += expect(NODATA_NB_TASKS == parsec_dtd_graph_nb_tasks(graph), name, "one node per task");
    failures += expect(0 == parsec_dtd_graph_nb_edges(graph), name, "tasks without data have no dependency");

    /* The values live in the tasks: clobbering the caller's copy must not matter. */
    memset(values, 0, sizeof(values));

    for( int launch = 0; launch < NODATA_NB_LAUNCHES; launch++ ) {
        value_sum = 0;
        bodies_executed = 0;
        rc = parsec_dtd_graph_launch(graph);
        PARSEC_CHECK_ERROR(rc, "parsec_dtd_graph_launch");
        wait_for_taskpool(&fixture);
        failures += expect(NODATA_NB_TASKS == bodies_executed, name, "every task ran once per launch");
        failures += expect(expected_sum == value_sum, name, "the recorded values were used at every launch");
    }

    rc = parsec_dtd_graph_destroy(graph);
    failures += expect(PARSEC_SUCCESS == rc, name, "destroy succeeds");
    fixture_fini(&fixture);
    return failures;
}

/* ------------------------------------------------------------------------- */
/* Scenario: recording is not subject to the insertion window                */
/* ------------------------------------------------------------------------- */

#define WINDOW_NB_TASKS 20000

static int
scenario_capture_beyond_window(parsec_context_t *context)
{
    static const char *name = "capture_beyond_window";
    int failures = 0, rc;
    fixture_t fixture;

    /* A window and a threshold far below the number of tasks inserted. */
    const int saved_window = parsec_dtd_window_size, saved_threshold = parsec_dtd_threshold_size;
    parsec_dtd_window_size = 16;
    parsec_dtd_threshold_size = 8;

    int value = 1;
    fixture_init(&fixture, context, 1);

    /* Control: regular insertion is throttled, the master runs tasks to stay
     * under the threshold, so tasks complete while it is still inserting. */
    bodies_executed = 0;
    for( int index = 0; index < WINDOW_NB_TASKS; index++ ) {
        parsec_dtd_insert_task(fixture.taskpool, body_add_value, 0, PARSEC_DEV_CPU, "AddValue",
                               sizeof(int), &value, PARSEC_VALUE,
                               PARSEC_DTD_ARG_END);
    }
    int executed_during_insertion = bodies_executed;
    failures += expect(executed_during_insertion > 0, name,
                       "control: regular insertion past the window runs tasks while inserting");
    wait_for_taskpool(&fixture);
    failures += expect(WINDOW_NB_TASKS == bodies_executed, name, "control: every task ran");

    /* Recording the same number of tasks never waits and never runs anything. */
    bodies_executed = 0;
    value_sum = 0;
    rc = parsec_dtd_graph_begin_capture(fixture.taskpool);
    PARSEC_CHECK_ERROR(rc, "parsec_dtd_graph_begin_capture");
    for( int index = 0; index < WINDOW_NB_TASKS; index++ ) {
        parsec_dtd_insert_task(fixture.taskpool, body_add_value, 0, PARSEC_DEV_CPU, "AddValue",
                               sizeof(int), &value, PARSEC_VALUE,
                               PARSEC_DTD_ARG_END);
    }
    failures += expect(0 == bodies_executed, name, "no task runs while recording");

    parsec_dtd_graph_t *graph = NULL;
    rc = parsec_dtd_graph_end_capture(fixture.taskpool, &graph);
    PARSEC_CHECK_ERROR(rc, "parsec_dtd_graph_end_capture");
    failures += expect(WINDOW_NB_TASKS == parsec_dtd_graph_nb_tasks(graph), name, "every task was recorded");
    failures += expect(0 == bodies_executed, name, "no task runs when the recording ends");

    rc = parsec_dtd_graph_launch(graph);
    PARSEC_CHECK_ERROR(rc, "parsec_dtd_graph_launch");
    wait_for_taskpool(&fixture);
    failures += expect(WINDOW_NB_TASKS == bodies_executed, name, "every recorded task ran at launch");
    failures += expect(WINDOW_NB_TASKS == value_sum, name, "the recorded values were used");

    rc = parsec_dtd_graph_destroy(graph);
    failures += expect(PARSEC_SUCCESS == rc, name, "destroy succeeds");
    fixture_fini(&fixture);

    parsec_dtd_window_size = saved_window;
    parsec_dtd_threshold_size = saved_threshold;
    return failures;
}

/* ------------------------------------------------------------------------- */
/* Scenario: error codes, relaunch and destroy while running                 */
/* ------------------------------------------------------------------------- */

static volatile int gate_is_open = 0;
static volatile int gate_timed_out = 0;

static int
body_gate(parsec_execution_stream_t *es, parsec_task_t *this_task)
{
    (void)es; (void)this_task;
    /* Holds the graph open until the main thread has finished its checks. */
    for( int spin = 0; !gate_is_open; spin++ ) {
        if( spin > 300000 ) {  /* about 30 s: never hang the test suite */
            gate_timed_out = 1;
            break;
        }
        usleep(100);
    }
    return PARSEC_HOOK_RETURN_DONE;
}

static int
scenario_busy_and_errors(parsec_context_t *context)
{
    static const char *name = "busy_and_errors";
    int failures = 0, rc;
    fixture_t fixture;
    fixture_init(&fixture, context, 1);
    parsec_dtd_graph_t *graph = NULL;

    failures += expect(PARSEC_ERR_BAD_PARAM == parsec_dtd_graph_begin_capture(NULL), name,
                       "begin_capture(NULL) is rejected");
    failures += expect(PARSEC_ERR_BAD_PARAM == parsec_dtd_graph_end_capture(fixture.taskpool, &graph), name,
                       "end_capture without begin_capture is rejected");
    failures += expect(PARSEC_ERR_BAD_PARAM == parsec_dtd_graph_launch(NULL), name,
                       "launch(NULL) is rejected");
    failures += expect(PARSEC_ERR_BAD_PARAM == parsec_dtd_graph_destroy(NULL), name,
                       "destroy(NULL) is rejected");

    /* An empty graph is valid and launching it does nothing. */
    rc = parsec_dtd_graph_begin_capture(fixture.taskpool);
    failures += expect(PARSEC_SUCCESS == rc, name, "begin_capture succeeds");
    failures += expect(PARSEC_ERR_EXISTS == parsec_dtd_graph_begin_capture(fixture.taskpool), name,
                       "a second begin_capture is rejected");
    rc = parsec_dtd_graph_end_capture(fixture.taskpool, &graph);
    PARSEC_CHECK_ERROR(rc, "parsec_dtd_graph_end_capture");
    failures += expect(0 == parsec_dtd_graph_nb_tasks(graph), name, "the empty graph has no task");
    failures += expect(PARSEC_SUCCESS == parsec_dtd_graph_launch(graph), name, "launching an empty graph succeeds");
    wait_for_taskpool(&fixture);
    failures += expect(PARSEC_SUCCESS == parsec_dtd_graph_destroy(graph), name, "destroying an empty graph succeeds");

    /* A gate task followed by a task that depends on it through a tile. */
    *tile_storage(&fixture, 0) = 10;
    rc = parsec_dtd_graph_begin_capture(fixture.taskpool);
    PARSEC_CHECK_ERROR(rc, "parsec_dtd_graph_begin_capture");
    int salt = 1;
    parsec_dtd_insert_task(fixture.taskpool, body_gate, 0, PARSEC_DEV_CPU, "Gate",
                           PASSED_BY_REF, tile_of(&fixture, 0), PARSEC_INOUT | fixture.arena | PARSEC_AFFINITY,
                           PARSEC_DTD_ARG_END);
    parsec_dtd_insert_task(fixture.taskpool, body_inc, 0, PARSEC_DEV_CPU, "Inc",
                           PASSED_BY_REF, tile_of(&fixture, 0), PARSEC_INOUT | fixture.arena | PARSEC_AFFINITY,
                           sizeof(int), &salt, PARSEC_VALUE,
                           PARSEC_DTD_ARG_END);
    parsec_dtd_data_flush_all(fixture.taskpool, fixture.collection);
    rc = parsec_dtd_graph_end_capture(fixture.taskpool, &graph);
    PARSEC_CHECK_ERROR(rc, "parsec_dtd_graph_end_capture");
    failures += expect(3 == parsec_dtd_graph_nb_tasks(graph), name, "gate, increment and flush");
    failures += expect(2 == parsec_dtd_graph_nb_edges(graph), name, "gate -> increment -> flush");

    for( int launch = 0; launch < 2; launch++ ) {
        gate_is_open = 0;
        bodies_executed = 0;
        *tile_storage(&fixture, 0) = 10;
        rc = parsec_dtd_graph_launch(graph);
        failures += expect(PARSEC_SUCCESS == rc, name, "launch succeeds");
        failures += expect(PARSEC_ERR_EXISTS == parsec_dtd_graph_launch(graph), name,
                           "launching a graph that is running is rejected");
        failures += expect(PARSEC_ERR_EXISTS == parsec_dtd_graph_destroy(graph), name,
                           "destroying a graph that is running is rejected");
        gate_is_open = 1;
        wait_for_taskpool(&fixture);
        failures += expect(!gate_timed_out, name, "the gate was opened in time");
        failures += expect(1 == bodies_executed, name, "the increment ran once");
        failures += expect(apply_inc(10, 1) == *tile_storage(&fixture, 0), name,
                           "the increment ran after the gate");
    }

    failures += expect(PARSEC_SUCCESS == parsec_dtd_graph_destroy(graph), name,
                       "destroy succeeds once the graph is idle");
    fixture_fini(&fixture);
    return failures;
}

/* ------------------------------------------------------------------------- */
/* Scenario: bodies that decline once per launch                             */
/* ------------------------------------------------------------------------- */

#define AGAIN_NB_TASKS    50
#define AGAIN_NB_LAUNCHES 4

static volatile int32_t attempts[AGAIN_NB_TASKS];

static int
body_decline_once(parsec_execution_stream_t *es, parsec_task_t *this_task)
{
    (void)es;
    uint32_t *data;
    int index;
    parsec_dtd_unpack_args(this_task, &data, &index);
    if( 0 == parsec_atomic_fetch_inc_int32(&attempts[index]) ) {
        return PARSEC_HOOK_RETURN_AGAIN;
    }
    *data += 1;
    (void)parsec_atomic_fetch_inc_int32(&bodies_executed);
    return PARSEC_HOOK_RETURN_DONE;
}

static int
scenario_again(parsec_context_t *context)
{
    static const char *name = "again";
    int failures = 0, rc;
    fixture_t fixture;
    fixture_init(&fixture, context, 1);

    int indexes[AGAIN_NB_TASKS];
    rc = parsec_dtd_graph_begin_capture(fixture.taskpool);
    PARSEC_CHECK_ERROR(rc, "parsec_dtd_graph_begin_capture");
    for( int index = 0; index < AGAIN_NB_TASKS; index++ ) {
        indexes[index] = index;
        /* A non-zero priority, which the runtime divides every time a task is declined. */
        parsec_dtd_insert_task(fixture.taskpool, body_decline_once, 1000, PARSEC_DEV_CPU, "DeclineOnce",
                               PASSED_BY_REF, tile_of(&fixture, 0), PARSEC_INOUT | fixture.arena | PARSEC_AFFINITY,
                               sizeof(int), &indexes[index], PARSEC_VALUE,
                               PARSEC_DTD_ARG_END);
    }
    parsec_dtd_data_flush_all(fixture.taskpool, fixture.collection);
    parsec_dtd_graph_t *graph = NULL;
    rc = parsec_dtd_graph_end_capture(fixture.taskpool, &graph);
    PARSEC_CHECK_ERROR(rc, "parsec_dtd_graph_end_capture");

    for( int launch = 0; launch < AGAIN_NB_LAUNCHES; launch++ ) {
        for( int index = 0; index < AGAIN_NB_TASKS; index++ ) {
            attempts[index] = 0;
        }
        *tile_storage(&fixture, 0) = 0;
        bodies_executed = 0;
        rc = parsec_dtd_graph_launch(graph);
        PARSEC_CHECK_ERROR(rc, "parsec_dtd_graph_launch");
        wait_for_taskpool(&fixture);

        failures += expect(AGAIN_NB_TASKS == bodies_executed, name, "every task completed after being declined");
        failures += expect(AGAIN_NB_TASKS == *tile_storage(&fixture, 0), name, "the chain ran to the end");
        int attempts_ok = 1;
        for( int index = 0; index < AGAIN_NB_TASKS; index++ ) {
            attempts_ok = attempts_ok && (2 == attempts[index]);
        }
        failures += expect(attempts_ok, name, "every body was tried exactly twice");
    }

    failures += expect(PARSEC_SUCCESS == parsec_dtd_graph_destroy(graph), name, "destroy succeeds");
    fixture_fini(&fixture);
    return failures;
}

/* ------------------------------------------------------------------------- */
/* Scenario: tiles are left usable                                           */
/* ------------------------------------------------------------------------- */

static void
insert_regular_incs(fixture_t *fixture, int *salt)
{
    for( int tile_index = 0; tile_index < 2; tile_index++ ) {
        parsec_dtd_insert_task(fixture->taskpool, body_inc, 0, PARSEC_DEV_CPU, "Inc",
                               PASSED_BY_REF, tile_of(fixture, tile_index), PARSEC_INOUT | fixture->arena | PARSEC_AFFINITY,
                               sizeof(int), salt, PARSEC_VALUE,
                               PARSEC_DTD_ARG_END);
    }
}

static int
scenario_tile_lifetime(parsec_context_t *context)
{
    static const char *name = "tile_lifetime";
    int failures = 0, rc;
    int graph_salt = 1, regular_salt = 2;
    fixture_t fixture;
    fixture_init(&fixture, context, 2);
    *tile_storage(&fixture, 0) = 5;
    *tile_storage(&fixture, 1) = 9;

    /* A graph that never flushes: destroying it must hand the tiles back as it found them. */
    parsec_dtd_graph_t *graph = NULL;
    rc = parsec_dtd_graph_begin_capture(fixture.taskpool);
    PARSEC_CHECK_ERROR(rc, "parsec_dtd_graph_begin_capture");
    insert_regular_incs(&fixture, &graph_salt);
    rc = parsec_dtd_graph_end_capture(fixture.taskpool, &graph);
    PARSEC_CHECK_ERROR(rc, "parsec_dtd_graph_end_capture");
    rc = parsec_dtd_graph_launch(graph);
    PARSEC_CHECK_ERROR(rc, "parsec_dtd_graph_launch");
    wait_for_taskpool(&fixture);
    rc = parsec_dtd_graph_destroy(graph);
    failures += expect(PARSEC_SUCCESS == rc, name, "destroy succeeds");

    uint32_t expected_0 = apply_inc(5, graph_salt), expected_1 = apply_inc(9, graph_salt);
    failures += expect(expected_0 == *tile_storage(&fixture, 0) && expected_1 == *tile_storage(&fixture, 1), name,
                       "the graph updated the data");

    /* The same tiles go on being used by the regular insertion. */
    insert_regular_incs(&fixture, &regular_salt);
    wait_for_taskpool(&fixture);
    expected_0 = apply_inc(expected_0, regular_salt);
    expected_1 = apply_inc(expected_1, regular_salt);
    failures += expect(expected_0 == *tile_storage(&fixture, 0) && expected_1 == *tile_storage(&fixture, 1), name,
                       "regular insertion works on the tiles after the graph is gone");

    /* A graph that flushes: the tiles leave the collection, and come back as fresh ones. */
    rc = parsec_dtd_graph_begin_capture(fixture.taskpool);
    PARSEC_CHECK_ERROR(rc, "parsec_dtd_graph_begin_capture");
    insert_regular_incs(&fixture, &graph_salt);
    parsec_dtd_data_flush_all(fixture.taskpool, fixture.collection);
    rc = parsec_dtd_graph_end_capture(fixture.taskpool, &graph);
    PARSEC_CHECK_ERROR(rc, "parsec_dtd_graph_end_capture");
    failures += expect(4 == parsec_dtd_graph_nb_tasks(graph), name, "two increments and two flushes");
    rc = parsec_dtd_graph_launch(graph);
    PARSEC_CHECK_ERROR(rc, "parsec_dtd_graph_launch");
    wait_for_taskpool(&fixture);
    rc = parsec_dtd_graph_destroy(graph);
    failures += expect(PARSEC_SUCCESS == rc, name, "destroy of a graph that flushed succeeds");
    expected_0 = apply_inc(expected_0, graph_salt);
    expected_1 = apply_inc(expected_1, graph_salt);
    failures += expect(expected_0 == *tile_storage(&fixture, 0) && expected_1 == *tile_storage(&fixture, 1), name,
                       "the flushing graph updated the data");

    insert_regular_incs(&fixture, &regular_salt);
    parsec_dtd_data_flush_all(fixture.taskpool, fixture.collection);
    wait_for_taskpool(&fixture);
    expected_0 = apply_inc(expected_0, regular_salt);
    expected_1 = apply_inc(expected_1, regular_salt);
    failures += expect(expected_0 == *tile_storage(&fixture, 0) && expected_1 == *tile_storage(&fixture, 1), name,
                       "regular insertion works on the same keys after a graph flushed them");

    fixture_fini(&fixture);
    return failures;
}

/* ------------------------------------------------------------------------- */
/* Scenario: graphs the user forgot                                          */
/* ------------------------------------------------------------------------- */

static int
scenario_leftover_graph(parsec_context_t *context)
{
    static const char *name = "leftover_graph";
    int failures = 0, rc;
    int salt = 3;
    fixture_t fixture;
    fixture_init(&fixture, context, 2);
    *tile_storage(&fixture, 0) = 1;
    *tile_storage(&fixture, 1) = 2;

    /* A graph that was launched and never destroyed. */
    parsec_dtd_graph_t *graph = NULL;
    rc = parsec_dtd_graph_begin_capture(fixture.taskpool);
    PARSEC_CHECK_ERROR(rc, "parsec_dtd_graph_begin_capture");
    insert_regular_incs(&fixture, &salt);
    rc = parsec_dtd_graph_end_capture(fixture.taskpool, &graph);
    PARSEC_CHECK_ERROR(rc, "parsec_dtd_graph_end_capture");
    rc = parsec_dtd_graph_launch(graph);
    PARSEC_CHECK_ERROR(rc, "parsec_dtd_graph_launch");
    wait_for_taskpool(&fixture);
    failures += expect(apply_inc(1, salt) == *tile_storage(&fixture, 0), name, "the graph ran");

    /* A capture that is never closed. Its flush is recorded, not executed. */
    rc = parsec_dtd_graph_begin_capture(fixture.taskpool);
    PARSEC_CHECK_ERROR(rc, "parsec_dtd_graph_begin_capture");
    insert_regular_incs(&fixture, &salt);
    parsec_dtd_data_flush_all(fixture.taskpool, fixture.collection);
    failures += expect(PARSEC_ERR_EXISTS == parsec_dtd_graph_begin_capture(fixture.taskpool), name,
                       "the capture is still open");

    /* Freeing the taskpool takes both graphs with it, and returns the tiles. */
    fixture_fini(&fixture);
    return failures;
}

/* ------------------------------------------------------------------------- */

int main(int argc, char **argv)
{
    parsec_context_t *parsec;
    int rank, world, cores = -1, rc, failures = 0;

    if( NULL != argv[1] ) {
        cores = atoi(argv[1]);
    }

    rc = parsec_tests_context_init(cores, PARSEC_TEST_THREAD_SERIALIZED,
                                   &argc, &argv, &parsec, &rank, &world);
    PARSEC_CHECK_ERROR(rc, "parsec_tests_context_init");

    if( world > 1 ) {
        parsec_output(0, "DTD graph replay is single process only, skipping\n");
        rc = parsec_tests_context_fini(&parsec);
        PARSEC_CHECK_ERROR(rc, "parsec_tests_context_fini");
        return 0;
    }

    rc = parsec_context_start(parsec);
    PARSEC_CHECK_ERROR(rc, "parsec_context_start");

    failures += scenario_differential(parsec);
    failures += scenario_war_fanout(parsec);
    failures += scenario_no_data(parsec);
    failures += scenario_capture_beyond_window(parsec);
    failures += scenario_busy_and_errors(parsec);
    failures += scenario_again(parsec);
    failures += scenario_tile_lifetime(parsec);
    failures += scenario_leftover_graph(parsec);

    rc = parsec_context_wait(parsec);
    PARSEC_CHECK_ERROR(rc, "parsec_context_wait");

    /* Before the context is finalized: this closes the output stream. */
    if( 0 != failures ) {
        parsec_output(0, "DTD graph replay: %d checks FAILED\n", failures);
    } else {
        parsec_output(0, "DTD graph replay: all checks passed\n");
    }

    rc = parsec_tests_context_fini(&parsec);
    PARSEC_CHECK_ERROR(rc, "parsec_tests_context_fini");

    return (0 != failures) ? 1 : 0;
}
