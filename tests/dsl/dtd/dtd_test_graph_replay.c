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
 *   atomic_write   runs of PARSEC_ATOMIC_WRITE accesses between readers and writers:
 *                  values against a sequential reference, the empty tasks that delimit a
 *                  run, renaming of the tile, and members that really run concurrently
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
#include "parsec/arena.h"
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
    parsec_arena_datatype_t  *arena_datatype;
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
    fixture->arena_datatype = adt;

    fixture->matrix = create_and_distribute_data(0, 1, 1, nb_tiles);
    fixture->collection = (parsec_data_collection_t *)fixture->matrix;
    parsec_data_collection_set_key(fixture->collection, "A");
    parsec_dtd_data_collection_init(fixture->collection);

    rc = parsec_context_add_taskpool(context, fixture->taskpool);
    PARSEC_CHECK_ERROR(rc, "parsec_context_add_taskpool");
}

/* A collection with tiles left in it cannot be finalized, and the scenarios whose graph has no flush
 * leave some: flush what is left, as a program that uses insertion has to. */
static void wait_for_taskpool(fixture_t *fixture);

static void
fixture_fini(fixture_t *fixture)
{
    parsec_dtd_data_flush_all(fixture->taskpool, fixture->collection);
    wait_for_taskpool(fixture);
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

static parsec_data_copy_t *
tile_host_copy(fixture_t *fixture, int tile_index)
{
    parsec_data_collection_t *collection = fixture->collection;
    parsec_data_t *data = collection->data_of_key(collection, collection->data_key(collection, tile_index, 0));
    return data->device_copies[0];
}

static int32_t
tile_copy_references(fixture_t *fixture, int tile_index)
{
    return tile_host_copy(fixture, tile_index)->super.super.obj_reference_count;
}

static int32_t
tile_copy_readers(fixture_t *fixture, int tile_index)
{
    return tile_host_copy(fixture, tile_index)->readers;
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

    /* The readers of a tile take the copy from the writer before them, which pins it once for all of
     * them; what is pinned has to come back, launch after launch. */
    int32_t references_before[WAR_NB_TILES];
    for( int tile_index = 0; tile_index < WAR_NB_TILES; tile_index++ ) {
        references_before[tile_index] = tile_copy_references(&fixture, tile_index);
    }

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
            failures += expect(0 == tile_copy_readers(&fixture, tile_index), name,
                               "no reader is left on a copy once the launch is over");
            failures += expect(references_before[tile_index] == tile_copy_references(&fixture, tile_index), name,
                               "the references to a copy are what they were before the launch");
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
/* Scenario: priorities from the critical path                               */
/* ------------------------------------------------------------------------- */

/* Four task classes with the same effect and different names: the cost of a
 * task is told by its class. */
#define DEFINE_STEP_BODY(function_name)                                          \
    static int function_name(parsec_execution_stream_t *es, parsec_task_t *task) \
    {                                                                            \
        (void)es; (void)task;                                                    \
        (void)parsec_atomic_fetch_inc_int32(&bodies_executed);                   \
        return PARSEC_HOOK_RETURN_DONE;                                          \
    }
DEFINE_STEP_BODY(body_write_first)
DEFINE_STEP_BODY(body_read_heavy)
DEFINE_STEP_BODY(body_read_light)
DEFINE_STEP_BODY(body_write_second)

static int32_t
cost_by_class_name(const parsec_task_t *task, void *unused)
{
    (void)unused;
    return (0 == strcmp(task->task_class->name, "ReadHeavy")) ? 3 : 1;
}

static int
check_priority(const parsec_dtd_graph_t *graph, int task_index, int32_t expected,
               const char *name, const char *what)
{
    int32_t priority = -1;
    int rc = parsec_dtd_graph_get_task_priority(graph, task_index, &priority);
    if( PARSEC_SUCCESS != rc || expected != priority ) {
        parsec_output(0, "[%s] FAILED: %s (task %d has priority %d, expected %d)\n",
                      name, what, task_index, priority, expected);
        return 1;
    }
    return 0;
}

static int
scenario_priorities(parsec_context_t *context)
{
    static const char *name = "priorities";
    int failures = 0, rc;
    fixture_t fixture;
    fixture_init(&fixture, context, 1);
    const int arena = fixture.arena;

    /* A write, two reads of it (one three times as costly as the other), then a
     * write that must wait for both reads: only a control edge orders that last
     * write after the reads. Bottom levels with the costs 1, 3, 1, 1:
     *   write_second 1, read_heavy 3+1, read_light 1+1, write_first 1+max(4,2) = 5.
     * Plus a chain of 3 independent of all that, and a task without data that
     * was given a priority of its own. */
    int independent_value = 0;
    rc = parsec_dtd_graph_begin_capture(fixture.taskpool);
    PARSEC_CHECK_ERROR(rc, "parsec_dtd_graph_begin_capture");
    parsec_dtd_insert_task(fixture.taskpool, body_write_first, 0, PARSEC_DEV_CPU, "WriteFirst",
                           PASSED_BY_REF, tile_of(&fixture, 0), PARSEC_INOUT | arena | PARSEC_AFFINITY,
                           PARSEC_DTD_ARG_END);                                              /* 0 */
    parsec_dtd_insert_task(fixture.taskpool, body_read_heavy, 0, PARSEC_DEV_CPU, "ReadHeavy",
                           PASSED_BY_REF, tile_of(&fixture, 0), PARSEC_INPUT | arena,
                           PARSEC_DTD_ARG_END);                                              /* 1 */
    parsec_dtd_insert_task(fixture.taskpool, body_read_light, 0, PARSEC_DEV_CPU, "ReadLight",
                           PASSED_BY_REF, tile_of(&fixture, 0), PARSEC_INPUT | arena,
                           PARSEC_DTD_ARG_END);                                              /* 2 */
    parsec_dtd_insert_task(fixture.taskpool, body_write_second, 100, PARSEC_DEV_CPU, "WriteSecond",
                           PASSED_BY_REF, tile_of(&fixture, 0), PARSEC_INOUT | arena | PARSEC_AFFINITY,
                           PARSEC_DTD_ARG_END);                                              /* 3 */
    parsec_dtd_insert_task(fixture.taskpool, body_add_value, 7, PARSEC_DEV_CPU, "AddValue",
                           sizeof(int), &independent_value, PARSEC_VALUE,
                           PARSEC_DTD_ARG_END);                                              /* 4 */
    parsec_dtd_graph_t *graph = NULL;
    rc = parsec_dtd_graph_end_capture(fixture.taskpool, &graph);
    PARSEC_CHECK_ERROR(rc, "parsec_dtd_graph_end_capture");

    failures += check_priority(graph, 0, 0, name, "recorded priorities are kept before assigning");
    failures += check_priority(graph, 3, 100, name, "recorded priorities are kept before assigning");

    int64_t critical_path = -1;
    rc = parsec_dtd_graph_assign_priorities(graph, cost_by_class_name, NULL, &critical_path);
    failures += expect(PARSEC_SUCCESS == rc, name, "assign succeeds");
    failures += expect(5 == critical_path, name, "the critical path follows the control edge to the last write");
    failures += check_priority(graph, 0, 0 + 5, name, "first write: its cost and the longest successor chain");
    failures += check_priority(graph, 1, 0 + 4, name, "heavy read: its cost and the write that waits for it");
    failures += check_priority(graph, 2, 0 + 2, name, "light read: its cost and the write that waits for it");
    failures += check_priority(graph, 3, 100 + 1, name, "last write: the recorded priority is the base");
    failures += check_priority(graph, 4, 7 + 1, name, "a task without dependencies keeps its priority and adds its cost");

    /* Assigning again starts from the recorded priorities, it does not pile up. */
    rc = parsec_dtd_graph_assign_priorities(graph, cost_by_class_name, NULL, NULL);
    failures += expect(PARSEC_SUCCESS == rc, name, "assign again succeeds");
    failures += check_priority(graph, 3, 100 + 1, name, "assigning twice gives the same priorities");
    failures += check_priority(graph, 0, 0 + 5, name, "assigning twice gives the same priorities");

    /* Unit costs by default. */
    rc = parsec_dtd_graph_assign_priorities(graph, NULL, NULL, &critical_path);
    failures += expect(PARSEC_SUCCESS == rc && 3 == critical_path, name,
                       "without a cost function every task counts as 1: write, read, write is 3");
    failures += check_priority(graph, 1, 0 + 2, name, "unit costs: read then the last write");

    /* Whatever the priorities, the graph still does its work. */
    bodies_executed = 0;
    value_sum = 0;
    rc = parsec_dtd_graph_launch(graph);
    PARSEC_CHECK_ERROR(rc, "parsec_dtd_graph_launch");
    wait_for_taskpool(&fixture);
    failures += expect(5 == bodies_executed, name, "all the tasks run after the priorities changed");

    failures += expect(PARSEC_ERR_BAD_PARAM == parsec_dtd_graph_assign_priorities(NULL, NULL, NULL, NULL), name,
                       "NULL graph is rejected");
    failures += expect(PARSEC_ERR_BAD_PARAM == parsec_dtd_graph_get_task_priority(graph, 5, &(int32_t){0}), name,
                       "task index out of range is rejected");

    rc = parsec_dtd_graph_destroy(graph);
    failures += expect(PARSEC_SUCCESS == rc, name, "destroy succeeds");
    fixture_fini(&fixture);
    return failures;
}

/* The order in which tasks begin, when a single execution stream picks them. */
#define ORDER_NB_INDEPENDENT 40
#define ORDER_CHAIN_LENGTH   8

static volatile int32_t start_counter = 0;
static int32_t          start_position[ORDER_NB_INDEPENDENT + ORDER_CHAIN_LENGTH];

static int
body_order_independent(parsec_execution_stream_t *es, parsec_task_t *this_task)
{
    (void)es;
    int index;
    parsec_dtd_unpack_args(this_task, &index);
    start_position[index] = parsec_atomic_fetch_inc_int32(&start_counter);
    return PARSEC_HOOK_RETURN_DONE;
}

static int
body_order_chain(parsec_execution_stream_t *es, parsec_task_t *this_task)
{
    (void)es;
    uint32_t *tile;
    int index;
    parsec_dtd_unpack_args(this_task, &tile, &index);
    start_position[index] = parsec_atomic_fetch_inc_int32(&start_counter);
    return PARSEC_HOOK_RETURN_DONE;
}

static int
scenario_priority_order(parsec_context_t *context)
{
    static const char *name = "priority_order";
    int failures = 0, rc;

    /* Which task is picked first depends on every worker when there are
     * several; with one, it is the scheduler's choice alone. */
    if( context->nb_vp != 1 || context->virtual_processes[0]->nb_cores != 1 ) {
        return 0;
    }

    fixture_t fixture;
    fixture_init(&fixture, context, 1);
    const int arena = fixture.arena;
    int indexes[ORDER_NB_INDEPENDENT + ORDER_CHAIN_LENGTH];
    for( int index = 0; index < ORDER_NB_INDEPENDENT + ORDER_CHAIN_LENGTH; index++ ) {
        indexes[index] = index;
    }

    /* The chain comes last in insertion order, behind many tasks that hold up
     * nothing. */
    rc = parsec_dtd_graph_begin_capture(fixture.taskpool);
    PARSEC_CHECK_ERROR(rc, "parsec_dtd_graph_begin_capture");
    for( int index = 0; index < ORDER_NB_INDEPENDENT; index++ ) {
        parsec_dtd_insert_task(fixture.taskpool, body_order_independent, 0, PARSEC_DEV_CPU, "Independent",
                               sizeof(int), &indexes[index], PARSEC_VALUE,
                               PARSEC_DTD_ARG_END);
    }
    for( int index = ORDER_NB_INDEPENDENT; index < ORDER_NB_INDEPENDENT + ORDER_CHAIN_LENGTH; index++ ) {
        parsec_dtd_insert_task(fixture.taskpool, body_order_chain, 0, PARSEC_DEV_CPU, "Chain",
                               PASSED_BY_REF, tile_of(&fixture, 0), PARSEC_INOUT | arena | PARSEC_AFFINITY,
                               sizeof(int), &indexes[index], PARSEC_VALUE,
                               PARSEC_DTD_ARG_END);
    }
    parsec_dtd_graph_t *graph = NULL;
    rc = parsec_dtd_graph_end_capture(fixture.taskpool, &graph);
    PARSEC_CHECK_ERROR(rc, "parsec_dtd_graph_end_capture");

    rc = parsec_dtd_graph_assign_priorities(graph, NULL, NULL, NULL);
    failures += expect(PARSEC_SUCCESS == rc, name, "assign succeeds");

    start_counter = 0;
    rc = parsec_dtd_graph_launch(graph);
    PARSEC_CHECK_ERROR(rc, "parsec_dtd_graph_launch");
    wait_for_taskpool(&fixture);

    /* The chain is the longest path: all of it must begin before any of the
     * tasks that hold up nothing. */
    int32_t last_chain_start = -1, first_independent_start = ORDER_NB_INDEPENDENT + ORDER_CHAIN_LENGTH;
    for( int index = 0; index < ORDER_NB_INDEPENDENT; index++ ) {
        if( start_position[index] < first_independent_start ) first_independent_start = start_position[index];
    }
    for( int index = ORDER_NB_INDEPENDENT; index < ORDER_NB_INDEPENDENT + ORDER_CHAIN_LENGTH; index++ ) {
        if( start_position[index] > last_chain_start ) last_chain_start = start_position[index];
    }
    if( getenv("GRAPH_TEST_DEBUG") ) {
        char line[1024]; int len = 0;
        for( int slot = 0; slot < ORDER_NB_INDEPENDENT + ORDER_CHAIN_LENGTH; slot++ ) {
            for( int index = 0; index < ORDER_NB_INDEPENDENT + ORDER_CHAIN_LENGTH; index++ ) {
                if( start_position[index] == slot ) len += snprintf(line + len, sizeof(line) - len, "%s%d", index >= ORDER_NB_INDEPENDENT ? "C" : "i", index);
            }
            len += snprintf(line + len, sizeof(line) - len, " ");
        }
        parsec_output(0, "order: %s\n", line);
    }
    failures += expect(last_chain_start < first_independent_start, name,
                       "the whole critical chain begins before any task that holds nothing up");

    rc = parsec_dtd_graph_destroy(graph);
    failures += expect(PARSEC_SUCCESS == rc, name, "destroy succeeds");

    /* The priorities given at insertion order the ready tasks too, without any
     * assignment: tasks inserted with a higher priority begin first. */
    rc = parsec_dtd_graph_begin_capture(fixture.taskpool);
    PARSEC_CHECK_ERROR(rc, "parsec_dtd_graph_begin_capture");
    for( int index = 0; index < ORDER_NB_INDEPENDENT; index++ ) {
        parsec_dtd_insert_task(fixture.taskpool, body_order_independent, index, PARSEC_DEV_CPU, "Independent",
                               sizeof(int), &indexes[index], PARSEC_VALUE,
                               PARSEC_DTD_ARG_END);
    }
    rc = parsec_dtd_graph_end_capture(fixture.taskpool, &graph);
    PARSEC_CHECK_ERROR(rc, "parsec_dtd_graph_end_capture");
    start_counter = 0;
    rc = parsec_dtd_graph_launch(graph);
    PARSEC_CHECK_ERROR(rc, "parsec_dtd_graph_launch");
    wait_for_taskpool(&fixture);
    int in_priority_order = 1;
    for( int index = 1; index < ORDER_NB_INDEPENDENT; index++ ) {
        if( start_position[index] >= start_position[index - 1] ) in_priority_order = 0;
    }
    failures += expect(in_priority_order, name, "tasks inserted with a higher priority begin first");
    rc = parsec_dtd_graph_destroy(graph);
    failures += expect(PARSEC_SUCCESS == rc, name, "destroy succeeds");

    fixture_fini(&fixture);
    return failures;
}

/* Priorities from measured durations. */
#define TIMING_CHAIN_LENGTH   4
#define TIMING_NB_FREE        6
#define TIMING_CHAIN_MICROS   25000  /* the margin over a free task delayed by a loaded machine */

static int
body_sleep_chain(parsec_execution_stream_t *es, parsec_task_t *this_task)
{
    (void)es;
    uint32_t *tile;
    int micros;
    parsec_dtd_unpack_args(this_task, &tile, &micros);
    usleep((useconds_t)micros);
    return PARSEC_HOOK_RETURN_DONE;
}

static int
body_sleep_free(parsec_execution_stream_t *es, parsec_task_t *this_task)
{
    (void)es;
    int micros;
    parsec_dtd_unpack_args(this_task, &micros);
    usleep((useconds_t)micros);
    return PARSEC_HOOK_RETURN_DONE;
}

static int
scenario_timing(parsec_context_t *context)
{
    static const char *name = "timing";
    int failures = 0, rc;
    fixture_t fixture;
    fixture_init(&fixture, context, 1);
    const int arena = fixture.arena;
    int chain_micros = TIMING_CHAIN_MICROS, free_micros = 0;

    /* The free tasks come first in insertion order, the chain last. */
    rc = parsec_dtd_graph_begin_capture(fixture.taskpool);
    PARSEC_CHECK_ERROR(rc, "parsec_dtd_graph_begin_capture");
    for( int index = 0; index < TIMING_NB_FREE; index++ ) {
        parsec_dtd_insert_task(fixture.taskpool, body_sleep_free, 0, PARSEC_DEV_CPU, "Free",
                               sizeof(int), &free_micros, PARSEC_VALUE,
                               PARSEC_DTD_ARG_END);
    }
    for( int index = 0; index < TIMING_CHAIN_LENGTH; index++ ) {
        parsec_dtd_insert_task(fixture.taskpool, body_sleep_chain, 0, PARSEC_DEV_CPU, "TimedChain",
                               PASSED_BY_REF, tile_of(&fixture, 0), PARSEC_INOUT | arena | PARSEC_AFFINITY,
                               sizeof(int), &chain_micros, PARSEC_VALUE,
                               PARSEC_DTD_ARG_END);
    }
    parsec_dtd_graph_t *graph = NULL;
    rc = parsec_dtd_graph_end_capture(fixture.taskpool, &graph);
    PARSEC_CHECK_ERROR(rc, "parsec_dtd_graph_end_capture");

    int64_t critical_path_ns = -1;
    failures += expect(PARSEC_ERR_NOT_FOUND ==
                       parsec_dtd_graph_assign_priorities_from_timing(graph, &critical_path_ns), name,
                       "nothing has been timed yet");
    failures += expect(PARSEC_SUCCESS == parsec_dtd_graph_set_timing(graph, 1), name, "timing can be turned on");
    failures += expect(PARSEC_ERR_NOT_FOUND ==
                       parsec_dtd_graph_assign_priorities_from_timing(graph, &critical_path_ns), name,
                       "timing is on but nothing has run");

    rc = parsec_dtd_graph_launch(graph);
    PARSEC_CHECK_ERROR(rc, "parsec_dtd_graph_launch");
    wait_for_taskpool(&fixture);

    rc = parsec_dtd_graph_assign_priorities_from_timing(graph, &critical_path_ns);
    failures += expect(PARSEC_SUCCESS == rc, name, "priorities from the measured durations");
    failures += expect(critical_path_ns >= (int64_t)TIMING_CHAIN_LENGTH * TIMING_CHAIN_MICROS * 1000 * 9 / 10, name,
                       "the critical path is at least the time the chain sleeps");

    int32_t highest_free_priority = INT32_MIN, lowest_chain_priority = INT32_MAX, head_priority = 0;
    for( int index = 0; index < TIMING_NB_FREE + TIMING_CHAIN_LENGTH; index++ ) {
        int32_t priority = 0;
        (void)parsec_dtd_graph_get_task_priority(graph, index, &priority);
        if( index < TIMING_NB_FREE ) {
            if( priority > highest_free_priority ) highest_free_priority = priority;
        } else {
            if( TIMING_NB_FREE == index ) head_priority = priority;
            if( priority < lowest_chain_priority ) lowest_chain_priority = priority;
        }
    }
    failures += expect(head_priority > highest_free_priority, name,
                       "the chain head outranks every task that does not wait for anything");
    failures += expect(head_priority > lowest_chain_priority, name,
                       "priorities fall along the chain");

    /* Turned off, timing stops costing, and the last measurements stay usable. */
    failures += expect(PARSEC_SUCCESS == parsec_dtd_graph_set_timing(graph, 0), name, "timing can be turned off");
    bodies_executed = 0;
    rc = parsec_dtd_graph_launch(graph);
    PARSEC_CHECK_ERROR(rc, "parsec_dtd_graph_launch");
    wait_for_taskpool(&fixture);
    failures += expect(PARSEC_SUCCESS == parsec_dtd_graph_assign_priorities_from_timing(graph, NULL), name,
                       "the last measurements are kept when timing is off");

    rc = parsec_dtd_graph_destroy(graph);
    failures += expect(PARSEC_SUCCESS == rc, name, "destroy succeeds");
    fixture_fini(&fixture);
    return failures;
}

/* ------------------------------------------------------------------------- */
/* Scenario: parameters changed between launches                             */
/* ------------------------------------------------------------------------- */

#define PARAM_NB_TILES     3
#define PARAM_NB_TASKS     60
#define PARAM_NB_LAUNCHES  5
#define PARAM_SHARED_LABEL 1000
#define PARAM_SALT_INDEX   1   /* tile first, then the salt: position in the insertion call */

static int
salt_for(int launch, int task)
{
    return launch * 1000 + task * 7;
}

static int
body_add_reference(parsec_execution_stream_t *es, parsec_task_t *this_task)
{
    (void)es;
    int *cell;
    parsec_dtd_unpack_args(this_task, &cell);
    (void)parsec_atomic_fetch_add_int64((volatile int64_t *)&value_sum, *cell);
    (void)parsec_atomic_fetch_inc_int32(&bodies_executed);
    return PARSEC_HOOK_RETURN_DONE;
}

static int
scenario_update_values(parsec_context_t *context)
{
    static const char *name = "update_values";
    int failures = 0, rc;
    fixture_t fixture;
    fixture_init(&fixture, context, PARAM_NB_TILES);
    const int arena = fixture.arena;

    /* A chain of order-sensitive updates over three tiles: any salt that does
     * not reach its task changes the final value. Every task has a label of its
     * own, except every tenth one: those share a label and are updated together. */
    int salts[PARAM_NB_TASKS];
    rc = parsec_dtd_graph_begin_capture(fixture.taskpool);
    PARSEC_CHECK_ERROR(rc, "parsec_dtd_graph_begin_capture");
    for( int task = 0; task < PARAM_NB_TASKS; task++ ) {
        salts[task] = salt_for(0, task);
        rc = parsec_dtd_graph_set_next_label(fixture.taskpool, (0 == task % 10) ? PARAM_SHARED_LABEL : task);
        PARSEC_CHECK_ERROR(rc, "parsec_dtd_graph_set_next_label");
        parsec_dtd_insert_task(fixture.taskpool, body_inc, 0, PARSEC_DEV_CPU, "Inc",
                               PASSED_BY_REF, tile_of(&fixture, task % PARAM_NB_TILES),
                               PARSEC_INOUT | arena | PARSEC_AFFINITY,
                               sizeof(int), &salts[task], PARSEC_VALUE,
                               PARSEC_DTD_ARG_END);
    }
    parsec_dtd_graph_t *graph = NULL;
    rc = parsec_dtd_graph_end_capture(fixture.taskpool, &graph);
    PARSEC_CHECK_ERROR(rc, "parsec_dtd_graph_end_capture");

    for( int launch = 0; launch < PARAM_NB_LAUNCHES; launch++ ) {
        uint32_t expected[PARAM_NB_TILES];
        for( int tile = 0; tile < PARAM_NB_TILES; tile++ ) {
            expected[tile] = initial_value(tile);
            *tile_storage(&fixture, tile) = expected[tile];
        }
        for( int task = 0; task < PARAM_NB_TASKS; task++ ) {
            const int salt = salt_for(launch, task);
            const int label = (0 == task % 10) ? PARAM_SHARED_LABEL : task;
            if( 0 == task % 10 && task != 0 ) {
                continue;  /* the shared label is set once, below */
            }
            int nb_updated = -1;
            rc = parsec_dtd_graph_set_value(graph, label, PARAM_SALT_INDEX, &salt, sizeof(salt), &nb_updated);
            failures += expect(PARSEC_SUCCESS == rc, name, "set_value succeeds");
            failures += expect(nb_updated == ((0 == task) ? PARAM_NB_TASKS / 10 : 1), name,
                               "the number of tasks updated is the number that carry the label");
        }
        /* The tasks that share a label got the value of task 0 for this launch:
         * the reference does the same. */
        for( int task = 0; task < PARAM_NB_TASKS; task++ ) {
            const int salt = salt_for(launch, (0 == task % 10) ? 0 : task);
            expected[task % PARAM_NB_TILES] = apply_inc(expected[task % PARAM_NB_TILES], salt);
        }
        bodies_executed = 0;
        rc = parsec_dtd_graph_launch(graph);
        PARSEC_CHECK_ERROR(rc, "parsec_dtd_graph_launch");
        wait_for_taskpool(&fixture);
        failures += expect(PARAM_NB_TASKS == bodies_executed, name, "every task ran");
        for( int tile = 0; tile < PARAM_NB_TILES; tile++ ) {
            if( expected[tile] != *tile_storage(&fixture, tile) ) {
                parsec_output(0, "[%s] FAILED: launch %d, tile %d holds %u, expected %u\n",
                              name, launch, tile, *tile_storage(&fixture, tile), expected[tile]);
                failures++;
            }
        }
    }

    /* What is refused. */
    int salt = 1, nb_updated = 99;
    long wrong_size_value = 1;
    failures += expect(PARSEC_ERR_NOT_FOUND == parsec_dtd_graph_set_value(graph, 424242, PARAM_SALT_INDEX, &salt,
                                                                          sizeof(salt), &nb_updated) && 0 == nb_updated,
                       name, "a label nobody carries is not found");
    failures += expect(PARSEC_ERR_BAD_PARAM == parsec_dtd_graph_set_value(graph, 1, PARAM_SALT_INDEX, &wrong_size_value,
                                                                          sizeof(wrong_size_value), NULL),
                       name, "a value of another size is rejected");
    failures += expect(PARSEC_ERR_BAD_PARAM == parsec_dtd_graph_set_value(graph, 1, 0, &salt, sizeof(salt), NULL),
                       name, "a tile is not a value");
    failures += expect(PARSEC_ERR_BAD_PARAM == parsec_dtd_graph_set_value(graph, 1, 2, &salt, sizeof(salt), NULL),
                       name, "a position past the last argument is rejected");
    failures += expect(PARSEC_ERR_BAD_PARAM == parsec_dtd_graph_set_value(graph, 1, -1, &salt, sizeof(salt), NULL),
                       name, "a negative position is rejected");
    failures += expect(PARSEC_ERR_BAD_PARAM == parsec_dtd_graph_set_value(graph, 1, PARAM_SALT_INDEX, NULL, sizeof(salt), NULL),
                       name, "no value is rejected");
    failures += expect(PARSEC_ERR_BAD_PARAM == parsec_dtd_graph_set_value(graph, INT64_MIN, PARAM_SALT_INDEX, &salt,
                                                                          sizeof(salt), NULL),
                       name, "INT64_MIN is not a label");
    failures += expect(PARSEC_ERR_BAD_PARAM == parsec_dtd_graph_set_value(NULL, 1, PARAM_SALT_INDEX, &salt,
                                                                          sizeof(salt), NULL),
                       name, "no graph is rejected");
    failures += expect(PARSEC_ERR_BAD_PARAM == parsec_dtd_graph_set_next_label(fixture.taskpool, 5), name,
                       "a label cannot be set outside a capture");
    rc = parsec_dtd_graph_destroy(graph);
    failures += expect(PARSEC_SUCCESS == rc, name, "destroy succeeds");

    /* Nothing changes unless every task of the label accepts the value: one
     * task takes the position, the other has nothing there. */
    int increment_salt = 1, plain_value = 10;
    rc = parsec_dtd_graph_begin_capture(fixture.taskpool);
    PARSEC_CHECK_ERROR(rc, "parsec_dtd_graph_begin_capture");
    (void)parsec_dtd_graph_set_next_label(fixture.taskpool, 5);
    parsec_dtd_insert_task(fixture.taskpool, body_inc, 0, PARSEC_DEV_CPU, "Inc",
                           PASSED_BY_REF, tile_of(&fixture, 0), PARSEC_INOUT | arena | PARSEC_AFFINITY,
                           sizeof(int), &increment_salt, PARSEC_VALUE,
                           PARSEC_DTD_ARG_END);
    (void)parsec_dtd_graph_set_next_label(fixture.taskpool, 5);
    parsec_dtd_insert_task(fixture.taskpool, body_add_value, 0, PARSEC_DEV_CPU, "AddValue",
                           sizeof(int), &plain_value, PARSEC_VALUE,
                           PARSEC_DTD_ARG_END);
    rc = parsec_dtd_graph_end_capture(fixture.taskpool, &graph);
    PARSEC_CHECK_ERROR(rc, "parsec_dtd_graph_end_capture");
    int new_salt = 500;
    failures += expect(PARSEC_ERR_BAD_PARAM == parsec_dtd_graph_set_value(graph, 5, PARAM_SALT_INDEX, &new_salt,
                                                                          sizeof(new_salt), &nb_updated) && 0 == nb_updated,
                       name, "a label shared by tasks that do not all accept the update is rejected");
    *tile_storage(&fixture, 0) = 20;
    rc = parsec_dtd_graph_launch(graph);
    PARSEC_CHECK_ERROR(rc, "parsec_dtd_graph_launch");
    wait_for_taskpool(&fixture);
    failures += expect(apply_inc(20, 1) == *tile_storage(&fixture, 0), name,
                       "the task that would have accepted it kept its value");
    rc = parsec_dtd_graph_destroy(graph);
    failures += expect(PARSEC_SUCCESS == rc, name, "destroy succeeds");

    fixture_fini(&fixture);
    return failures;
}

static int
scenario_update_references(parsec_context_t *context)
{
    static const char *name = "update_references";
    int failures = 0, rc;
    fixture_t fixture;
    fixture_init(&fixture, context, 1);

    int first_cell = 3, second_cell = 100;
    rc = parsec_dtd_graph_begin_capture(fixture.taskpool);
    PARSEC_CHECK_ERROR(rc, "parsec_dtd_graph_begin_capture");
    for( int task = 0; task < 4; task++ ) {
        (void)parsec_dtd_graph_set_next_label(fixture.taskpool, 7);
        parsec_dtd_insert_task(fixture.taskpool, body_add_reference, 0, PARSEC_DEV_CPU, "AddReference",
                               sizeof(int), &first_cell, PARSEC_REF,
                               PARSEC_DTD_ARG_END);
    }
    parsec_dtd_graph_t *graph = NULL;
    rc = parsec_dtd_graph_end_capture(fixture.taskpool, &graph);
    PARSEC_CHECK_ERROR(rc, "parsec_dtd_graph_end_capture");

    value_sum = 0;
    rc = parsec_dtd_graph_launch(graph);
    PARSEC_CHECK_ERROR(rc, "parsec_dtd_graph_launch");
    wait_for_taskpool(&fixture);
    failures += expect(4 * 3 == value_sum, name, "the recorded reference is used at the first launch");

    int nb_updated = 0;
    rc = parsec_dtd_graph_set_reference(graph, 7, 0, &second_cell, &nb_updated);
    failures += expect(PARSEC_SUCCESS == rc && 4 == nb_updated, name, "set_reference updates every labeled task");
    value_sum = 0;
    rc = parsec_dtd_graph_launch(graph);
    PARSEC_CHECK_ERROR(rc, "parsec_dtd_graph_launch");
    wait_for_taskpool(&fixture);
    failures += expect(4 * 100 == value_sum, name, "the new reference is used");

    int value = 1;
    failures += expect(PARSEC_ERR_BAD_PARAM == parsec_dtd_graph_set_value(graph, 7, 0, &value, sizeof(value), NULL), name,
                       "a reference is not a value");

    rc = parsec_dtd_graph_destroy(graph);
    failures += expect(PARSEC_SUCCESS == rc, name, "destroy succeeds");
    fixture_fini(&fixture);
    return failures;
}

/* ------------------------------------------------------------------------- */
/* Scenario: tiles renamed between launches                                  */
/* ------------------------------------------------------------------------- */

#define REBIND_NB_ROLES   3
#define REBIND_NB_TILES   5     /* the roles, and spares to move to */
#define REBIND_NB_STEPS   12

typedef struct {
    parsec_dtd_tile_t *tile[REBIND_NB_ROLES];       /* what each role is bound to now */
    int                physical[REBIND_NB_ROLES];   /* the position of that tile in the collection */
} binding_t;

static int
check_rebind(parsec_dtd_graph_t *graph, int expected_rc, int count,
             parsec_dtd_tile_t *const from[], parsec_dtd_tile_t *const to[],
             const char *name, const char *what)
{
    return expect(expected_rc == parsec_dtd_graph_rebind_tiles(graph, count, from, to), name, what);
}

static int
refcount_of(parsec_dtd_tile_t *tile)
{
    return (int)tile->super.super.obj_reference_count;
}

/* Run the graph with its roles bound as given, from the initial values, and
 * compare the three tiles with a sequential execution. */
static int
launch_and_compare(parsec_dtd_graph_t *graph, fixture_t *fixture, const binding_t *binding,
                   const char *name, const char *what)
{
    int failures = 0, rc;
    uint32_t role_value[REBIND_NB_ROLES];
    for( int role = 0; role < REBIND_NB_ROLES; role++ ) {
        role_value[role] = initial_value(binding->physical[role]);
        *tile_storage(fixture, binding->physical[role]) = role_value[role];
    }
    for( int step = 0; step < REBIND_NB_STEPS; step++ ) {
        role_value[1] = apply_mix(role_value[1], role_value[0], role_value[2], step);
        role_value[0] = apply_inc(role_value[0], step);
        role_value[2] = apply_mix(role_value[2], role_value[1], role_value[0], step);
    }
    rc = parsec_dtd_graph_launch(graph);
    PARSEC_CHECK_ERROR(rc, "parsec_dtd_graph_launch");
    wait_for_taskpool(fixture);
    for( int role = 0; role < REBIND_NB_ROLES; role++ ) {
        if( role_value[role] != *tile_storage(fixture, binding->physical[role]) ) {
            parsec_output(0, "[%s] FAILED: %s (role %d on tile %d holds %u, expected %u)\n", name, what, role,
                          binding->physical[role], *tile_storage(fixture, binding->physical[role]), role_value[role]);
            failures++;
        }
    }
    return failures;
}

static int
scenario_rebind_tiles(parsec_context_t *context)
{
    static const char *name = "rebind_tiles";
    int failures = 0, rc;
    fixture_t fixture;
    fixture_init(&fixture, context, REBIND_NB_TILES);
    const int arena = fixture.arena;

    binding_t binding = { { NULL }, { 0, 1, 2 } };
    for( int role = 0; role < REBIND_NB_ROLES; role++ ) {
        binding.tile[role] = tile_of(&fixture, binding.physical[role]);
    }
    parsec_dtd_tile_t *spare_a = tile_of(&fixture, 3), *spare_b = tile_of(&fixture, 4);

    /* Three roles, every step touches all of them, in an order that matters. */
    rc = parsec_dtd_graph_begin_capture(fixture.taskpool);
    PARSEC_CHECK_ERROR(rc, "parsec_dtd_graph_begin_capture");
    int steps[REBIND_NB_STEPS];
    for( int step = 0; step < REBIND_NB_STEPS; step++ ) {
        steps[step] = step;
        parsec_dtd_insert_task(fixture.taskpool, body_mix, 0, PARSEC_DEV_CPU, "Mix",
                               PASSED_BY_REF, binding.tile[1], PARSEC_INOUT | arena | PARSEC_AFFINITY,
                               PASSED_BY_REF, binding.tile[0], PARSEC_INPUT | arena,
                               PASSED_BY_REF, binding.tile[2], PARSEC_INPUT | arena,
                               sizeof(int), &steps[step], PARSEC_VALUE,
                               PARSEC_DTD_ARG_END);
        parsec_dtd_insert_task(fixture.taskpool, body_inc, 0, PARSEC_DEV_CPU, "Inc",
                               PASSED_BY_REF, binding.tile[0], PARSEC_INOUT | arena | PARSEC_AFFINITY,
                               sizeof(int), &steps[step], PARSEC_VALUE,
                               PARSEC_DTD_ARG_END);
        parsec_dtd_insert_task(fixture.taskpool, body_mix, 0, PARSEC_DEV_CPU, "Mix",
                               PASSED_BY_REF, binding.tile[2], PARSEC_INOUT | arena | PARSEC_AFFINITY,
                               PASSED_BY_REF, binding.tile[1], PARSEC_INPUT | arena,
                               PASSED_BY_REF, binding.tile[0], PARSEC_INPUT | arena,
                               sizeof(int), &steps[step], PARSEC_VALUE,
                               PARSEC_DTD_ARG_END);
    }
    parsec_dtd_graph_t *graph = NULL;
    rc = parsec_dtd_graph_end_capture(fixture.taskpool, &graph);
    PARSEC_CHECK_ERROR(rc, "parsec_dtd_graph_end_capture");

    failures += launch_and_compare(graph, &fixture, &binding, name, "as recorded");

    /* Every mapping that is not a renaming is refused and leaves the graph as it was. */
    {
        parsec_dtd_tile_t *only_unused[1] = { spare_a };
        parsec_dtd_tile_t *any_target[1] = { spare_b };
        failures += check_rebind(graph, PARSEC_ERR_NOT_FOUND, 1, only_unused, any_target,
                                 name, "a tile the graph does not use cannot be renamed");

        parsec_dtd_tile_t *from_one[1] = { binding.tile[0] };
        parsec_dtd_tile_t *onto_a_staying_tile[1] = { binding.tile[1] };
        failures += check_rebind(graph, PARSEC_ERR_BAD_PARAM, 1, from_one, onto_a_staying_tile,
                                 name, "a tile cannot take the place of one that stays");

        parsec_dtd_tile_t *from_two[2] = { binding.tile[0], binding.tile[1] };
        parsec_dtd_tile_t *the_same_twice[2] = { spare_a, spare_a };
        failures += check_rebind(graph, PARSEC_ERR_BAD_PARAM, 2, from_two, the_same_twice,
                                 name, "two tiles cannot become one");

        parsec_dtd_tile_t *named_twice[2] = { binding.tile[0], binding.tile[0] };
        parsec_dtd_tile_t *two_targets[2] = { spare_a, spare_b };
        failures += check_rebind(graph, PARSEC_ERR_BAD_PARAM, 2, named_twice, two_targets,
                                 name, "a tile cannot be renamed twice");

        parsec_dtd_tile_t *with_null[2] = { binding.tile[0], NULL };
        failures += check_rebind(graph, PARSEC_ERR_BAD_PARAM, 2, with_null, two_targets,
                                 name, "no tile is rejected");
        failures += check_rebind(graph, PARSEC_ERR_BAD_PARAM, -1, from_two, two_targets,
                                 name, "a negative count is rejected");
        failures += check_rebind(graph, PARSEC_SUCCESS, 0, NULL, NULL,
                                 name, "nothing to rename is fine");
        failures += expect(PARSEC_ERR_BAD_PARAM == parsec_dtd_graph_rebind_tiles(NULL, 1, from_one, onto_a_staying_tile),
                           name, "no graph is rejected");

        /* A mapping with a good start and a bad end must not rename the good start. */
        parsec_dtd_tile_t *good_then_bad_to[2] = { spare_a, binding.tile[2] };
        failures += check_rebind(graph, PARSEC_ERR_BAD_PARAM, 2, from_two, good_then_bad_to,
                                 name, "a mapping that is only partly valid is refused whole");
    }
    failures += launch_and_compare(graph, &fixture, &binding, name, "after the refused renamings");

    /* Ping-pong: rename the roles to a rotating set of five tiles, keeping two,
     * bringing one new tile in and letting one go. */
    for( int round = 1; round <= REBIND_NB_TILES; round++ ) {
        int next_physical[REBIND_NB_ROLES];
        parsec_dtd_tile_t *next_tile[REBIND_NB_ROLES];
        for( int role = 0; role < REBIND_NB_ROLES; role++ ) {
            next_physical[role] = (binding.physical[role] + 1) % REBIND_NB_TILES;
            next_tile[role] = tile_of(&fixture, next_physical[role]);
        }
        const int leaving = refcount_of(binding.tile[0]);
        const int arriving = refcount_of(next_tile[REBIND_NB_ROLES - 1]);
        const int staying = refcount_of(binding.tile[1]);

        rc = parsec_dtd_graph_rebind_tiles(graph, REBIND_NB_ROLES, binding.tile, next_tile);
        failures += expect(PARSEC_SUCCESS == rc, name, "a rotation of the tiles is a valid renaming");
        failures += expect(refcount_of(binding.tile[0]) == leaving - 1, name, "the tile that leaves gives its reference back");
        failures += expect(refcount_of(next_tile[REBIND_NB_ROLES - 1]) == arriving + 1, name,
                           "the tile that comes in is held by the graph");
        failures += expect(refcount_of(binding.tile[1]) == staying, name, "a tile that stays in the graph keeps its reference");

        for( int role = 0; role < REBIND_NB_ROLES; role++ ) {
            binding.tile[role] = next_tile[role];
            binding.physical[role] = next_physical[role];
        }
        failures += launch_and_compare(graph, &fixture, &binding, name, "after a rotation");
    }

    /* Swapping two roles is allowed: ping-pong buffers. */
    {
        parsec_dtd_tile_t *swap_from[2] = { binding.tile[0], binding.tile[1] };
        parsec_dtd_tile_t *swap_to[2]   = { binding.tile[1], binding.tile[0] };
        const int count_before_0 = refcount_of(binding.tile[0]), count_before_1 = refcount_of(binding.tile[1]);
        rc = parsec_dtd_graph_rebind_tiles(graph, 2, swap_from, swap_to);
        failures += expect(PARSEC_SUCCESS == rc, name, "swapping two tiles is a valid renaming");
        failures += expect(refcount_of(binding.tile[0]) == count_before_0 && refcount_of(binding.tile[1]) == count_before_1,
                           name, "swapping tiles does not change what the graph holds");
        parsec_dtd_tile_t *swapped = binding.tile[0];
        binding.tile[0] = binding.tile[1];
        binding.tile[1] = swapped;
        const int swapped_physical = binding.physical[0];
        binding.physical[0] = binding.physical[1];
        binding.physical[1] = swapped_physical;
        failures += launch_and_compare(graph, &fixture, &binding, name, "after swapping two roles");
    }

    rc = parsec_dtd_graph_destroy(graph);
    failures += expect(PARSEC_SUCCESS == rc, name, "destroy succeeds");
    fixture_fini(&fixture);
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
        failures += expect(PARSEC_ERR_EXISTS == parsec_dtd_graph_assign_priorities(graph, NULL, NULL, NULL), name,
                           "changing the priorities of a graph that is running is rejected");
        failures += expect(PARSEC_ERR_EXISTS == parsec_dtd_graph_set_timing(graph, 1), name,
                           "changing the timing of a graph that is running is rejected");
        int unused_salt = 0;
        failures += expect(PARSEC_ERR_EXISTS == parsec_dtd_graph_set_value(graph, 1, 0, &unused_salt, sizeof(int), NULL), name,
                           "changing the values of a graph that is running is rejected");
        failures += expect(PARSEC_ERR_EXISTS == parsec_dtd_graph_rebind_tiles(graph, 0, NULL, NULL), name,
                           "renaming the tiles of a graph that is running is rejected");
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
/* Scenario: runs of PARSEC_ATOMIC_WRITE accesses                            */
/* ------------------------------------------------------------------------- */

#define ATOMIC_NB_TILES    4
#define ATOMIC_NB_OPERATIONS 2000
#define ATOMIC_NB_LAUNCHES 4
#define ATOMIC_NOT_OBSERVED 0xdeadbeefu

typedef enum {
    ATOMIC_OP_UPDATE,   /* INOUT, order sensitive */
    ATOMIC_OP_SET,      /* OUTPUT */
    ATOMIC_OP_OBSERVE,  /* INPUT: records what it sees */
    ATOMIC_OP_ADD       /* ATOMIC_WRITE: atomic addition, any order gives the same sum */
} atomic_operation_kind_t;

typedef struct {
    atomic_operation_kind_t kind;
    int                     tile;
    int                     salt;
} atomic_operation_t;

static atomic_operation_t atomic_operations[ATOMIC_NB_OPERATIONS];
static uint32_t           atomic_observed[ATOMIC_NB_OPERATIONS];
static uint32_t           atomic_expected[ATOMIC_NB_OPERATIONS];
static int                atomic_slot_of[ATOMIC_NB_OPERATIONS];

static int
body_set_value(parsec_execution_stream_t *es, parsec_task_t *this_task)
{
    (void)es;
    uint32_t *written;
    int salt;
    parsec_dtd_unpack_args(this_task, &written, &salt);
    *written = (uint32_t)salt * 7u + 1u;
    return PARSEC_HOOK_RETURN_DONE;
}

static int
body_observe(parsec_execution_stream_t *es, parsec_task_t *this_task)
{
    (void)es;
    uint32_t *seen;
    int slot;
    parsec_dtd_unpack_args(this_task, &seen, &slot);
    atomic_observed[slot] = *seen;
    return PARSEC_HOOK_RETURN_DONE;
}

static int
body_atomic_add(parsec_execution_stream_t *es, parsec_task_t *this_task)
{
    (void)es;
    uint32_t *shared;
    int salt;
    parsec_dtd_unpack_args(this_task, &shared, &salt);
    (void)parsec_atomic_fetch_add_int32((volatile int32_t *)shared, salt);
    return PARSEC_HOOK_RETURN_DONE;
}

static void
atomic_generate_operations(unsigned int seed)
{
    unsigned int state = seed;
#define NEXT_RANDOM() (state = state * 1103515245u + 12345u, (state >> 8))
    for( int index = 0; index < ATOMIC_NB_OPERATIONS; index++ ) {
        atomic_operation_t *operation = &atomic_operations[index];
        const unsigned int draw = NEXT_RANDOM() % 100;
        /* Mostly atomic writes and readers, so that runs of both are long
         * and switch often; a few order sensitive writes in between. */
        operation->kind = (draw < 12) ? ATOMIC_OP_UPDATE :
                          (draw < 20) ? ATOMIC_OP_SET :
                          (draw < 50) ? ATOMIC_OP_OBSERVE : ATOMIC_OP_ADD;
        operation->tile = (int)(NEXT_RANDOM() % ATOMIC_NB_TILES);
        operation->salt = (int)(NEXT_RANDOM() % 1000);
        atomic_slot_of[index] = index;
    }
#undef NEXT_RANDOM
}

static void
atomic_compute_reference(uint32_t *reference)
{
    for( int tile_index = 0; tile_index < ATOMIC_NB_TILES; tile_index++ ) {
        reference[tile_index] = initial_value(tile_index);
    }
    for( int index = 0; index < ATOMIC_NB_OPERATIONS; index++ ) {
        const atomic_operation_t *operation = &atomic_operations[index];
        uint32_t *value = &reference[operation->tile];
        switch( operation->kind ) {
        case ATOMIC_OP_UPDATE:  *value = apply_inc(*value, operation->salt); break;
        case ATOMIC_OP_SET:     *value = (uint32_t)operation->salt * 7u + 1u; break;
        case ATOMIC_OP_OBSERVE: atomic_expected[index] = *value; break;
        case ATOMIC_OP_ADD:     *value += (uint32_t)operation->salt; break;
        }
    }
}

static void
atomic_reset(fixture_t *fixture)
{
    for( int tile_index = 0; tile_index < fixture->nb_tiles; tile_index++ ) {
        *tile_storage(fixture, tile_index) = initial_value(tile_index);
    }
    for( int index = 0; index < ATOMIC_NB_OPERATIONS; index++ ) {
        atomic_observed[index] = ATOMIC_NOT_OBSERVED;
    }
}

static void
atomic_insert_operations(fixture_t *fixture)
{
    parsec_taskpool_t *taskpool = fixture->taskpool;
    const int arena = fixture->arena;
    for( int index = 0; index < ATOMIC_NB_OPERATIONS; index++ ) {
        atomic_operation_t *operation = &atomic_operations[index];
        parsec_dtd_tile_t *tile = tile_of(fixture, operation->tile);
        switch( operation->kind ) {
        case ATOMIC_OP_UPDATE:
            parsec_dtd_insert_task(taskpool, body_inc, 0, PARSEC_DEV_CPU, "Update",
                                   PASSED_BY_REF, tile, PARSEC_INOUT | arena | PARSEC_AFFINITY,
                                   sizeof(int), &operation->salt, PARSEC_VALUE,
                                   PARSEC_DTD_ARG_END);
            break;
        case ATOMIC_OP_SET:
            parsec_dtd_insert_task(taskpool, body_set_value, 0, PARSEC_DEV_CPU, "Set",
                                   PASSED_BY_REF, tile, PARSEC_OUTPUT | arena | PARSEC_AFFINITY,
                                   sizeof(int), &operation->salt, PARSEC_VALUE,
                                   PARSEC_DTD_ARG_END);
            break;
        case ATOMIC_OP_OBSERVE:
            parsec_dtd_insert_task(taskpool, body_observe, 0, PARSEC_DEV_CPU, "Observe",
                                   PASSED_BY_REF, tile, PARSEC_INPUT | arena,
                                   sizeof(int), &atomic_slot_of[index], PARSEC_VALUE,
                                   PARSEC_DTD_ARG_END);
            break;
        case ATOMIC_OP_ADD:
            parsec_dtd_insert_task(taskpool, body_atomic_add, 0, PARSEC_DEV_CPU, "AtomicAdd",
                                   PASSED_BY_REF, tile, PARSEC_ATOMIC_WRITE | arena | PARSEC_AFFINITY,
                                   sizeof(int), &operation->salt, PARSEC_VALUE,
                                   PARSEC_DTD_ARG_END);
            break;
        }
    }
}

static int
atomic_count_mismatches(fixture_t *fixture, const uint32_t *reference, const char *what)
{
    int mismatches = 0;
    for( int tile_index = 0; tile_index < ATOMIC_NB_TILES; tile_index++ ) {
        const uint32_t value = *tile_storage(fixture, tile_index);
        if( value != reference[tile_index] ) {
            if( mismatches < 5 ) {
                parsec_output(0, "[atomic_write] %s: tile %d holds %u, expected %u\n",
                              what, tile_index, value, reference[tile_index]);
            }
            mismatches++;
        }
    }
    for( int index = 0; index < ATOMIC_NB_OPERATIONS; index++ ) {
        if( ATOMIC_OP_OBSERVE != atomic_operations[index].kind ) {
            continue;
        }
        if( atomic_observed[index] != atomic_expected[index] ) {
            if( mismatches < 5 ) {
                parsec_output(0, "[atomic_write] %s: observer %d (tile %d) saw %u, expected %u\n",
                              what, index, atomic_operations[index].tile,
                              atomic_observed[index], atomic_expected[index]);
            }
            mismatches++;
        }
    }
    return mismatches;
}

/* The sequence is checked against its sequential outcome, for the regular
 * insertion and for several launches of the recorded graph. An observer that
 * is not ordered against a run, or a run that is not ordered against an
 * order sensitive write, shows in the values. */
static int
scenario_atomic_write_differential(parsec_context_t *context)
{
    static const char *name = "atomic_write";
    int failures = 0, rc;
    fixture_t fixture;
    fixture_init(&fixture, context, ATOMIC_NB_TILES);

    atomic_generate_operations(20260611u);
    uint32_t reference[ATOMIC_NB_TILES];
    atomic_compute_reference(reference);

    atomic_reset(&fixture);
    atomic_insert_operations(&fixture);
    parsec_dtd_data_flush_all(fixture.taskpool, fixture.collection);
    wait_for_taskpool(&fixture);
    failures += atomic_count_mismatches(&fixture, reference, "insertion");

    rc = parsec_dtd_graph_begin_capture(fixture.taskpool);
    PARSEC_CHECK_ERROR(rc, "parsec_dtd_graph_begin_capture");
    atomic_insert_operations(&fixture);
    parsec_dtd_data_flush_all(fixture.taskpool, fixture.collection);
    parsec_dtd_graph_t *graph = NULL;
    rc = parsec_dtd_graph_end_capture(fixture.taskpool, &graph);
    PARSEC_CHECK_ERROR(rc, "parsec_dtd_graph_end_capture");
    parsec_output(0, "[%s] graph: %d tasks (%d operations), %d dependencies\n", name,
                  parsec_dtd_graph_nb_tasks(graph), ATOMIC_NB_OPERATIONS, parsec_dtd_graph_nb_edges(graph));

    for( int launch = 0; launch < ATOMIC_NB_LAUNCHES; launch++ ) {
        atomic_reset(&fixture);
        rc = parsec_dtd_graph_launch(graph);
        PARSEC_CHECK_ERROR(rc, "parsec_dtd_graph_launch");
        wait_for_taskpool(&fixture);
        char what[64];
        snprintf(what, sizeof(what), "launch %d", launch);
        failures += atomic_count_mismatches(&fixture, reference, what);
    }

    rc = parsec_dtd_graph_destroy(graph);
    failures += expect(PARSEC_SUCCESS == rc, name, "destroy of an idle graph succeeds");
    fixture_fini(&fixture);
    return failures;
}

/* What the recorder adds around a run, and that the tiles of those added
 * tasks are renamed with the others. */
static int
scenario_atomic_write_structure(parsec_context_t *context)
{
    static const char *name = "atomic_write_structure";
    int failures = 0, rc;
    fixture_t fixture;
    fixture_init(&fixture, context, 2);
    const int arena = fixture.arena;

    /* reader, three members of a run, writer: a prologue before the run
     * (the reader must be done before anybody writes) and an epilogue after it. */
    static int salts[3] = { 1, 2, 3 };
    static int final_salt = 5;
    static int observed_slot[1] = { 0 };

    parsec_dtd_tile_t *original_tile = tile_of(&fixture, 0);
    rc = parsec_dtd_graph_begin_capture(fixture.taskpool);
    PARSEC_CHECK_ERROR(rc, "parsec_dtd_graph_begin_capture");
    parsec_dtd_insert_task(fixture.taskpool, body_observe, 0, PARSEC_DEV_CPU, "Observe",
                           PASSED_BY_REF, original_tile, PARSEC_INPUT | arena,
                           sizeof(int), &observed_slot[0], PARSEC_VALUE,
                           PARSEC_DTD_ARG_END);
    for( int member = 0; member < 3; member++ ) {
        parsec_dtd_insert_task(fixture.taskpool, body_atomic_add, 0, PARSEC_DEV_CPU, "AtomicAdd",
                               PASSED_BY_REF, original_tile, PARSEC_ATOMIC_WRITE | arena | PARSEC_AFFINITY,
                               sizeof(int), &salts[member], PARSEC_VALUE,
                               PARSEC_DTD_ARG_END);
    }
    parsec_dtd_insert_task(fixture.taskpool, body_inc, 0, PARSEC_DEV_CPU, "Update",
                           PASSED_BY_REF, original_tile, PARSEC_INOUT | arena | PARSEC_AFFINITY,
                           sizeof(int), &final_salt, PARSEC_VALUE,
                           PARSEC_DTD_ARG_END);
    parsec_dtd_graph_t *graph = NULL;
    rc = parsec_dtd_graph_end_capture(fixture.taskpool, &graph);
    PARSEC_CHECK_ERROR(rc, "parsec_dtd_graph_end_capture");

    /* 1 reader + prologue + 3 members + epilogue + 1 writer.
     * Edges: reader to the prologue; the prologue to the three members (the data);
     * the three members and the prologue to the epilogue; the epilogue to the writer. */
    failures += expect(7 == parsec_dtd_graph_nb_tasks(graph), name, "two empty tasks delimit the run");
    failures += expect(9 == parsec_dtd_graph_nb_edges(graph), name, "the run is ordered by 9 dependencies");

    for( int round = 0; round < 2; round++ ) {
        const int tile_index = round;  /* the second round runs on the other tile */
        if( 1 == round ) {
            parsec_dtd_tile_t *from[1] = { original_tile };
            parsec_dtd_tile_t *to[1]   = { tile_of(&fixture, 1) };
            rc = parsec_dtd_graph_rebind_tiles(graph, 1, from, to);
            failures += expect(PARSEC_SUCCESS == rc, name, "the tile of a run can be renamed");
        }
        *tile_storage(&fixture, 0) = initial_value(0);
        *tile_storage(&fixture, 1) = initial_value(1);
        atomic_observed[0] = ATOMIC_NOT_OBSERVED;
        rc = parsec_dtd_graph_launch(graph);
        PARSEC_CHECK_ERROR(rc, "parsec_dtd_graph_launch");
        wait_for_taskpool(&fixture);

        const uint32_t start = initial_value(tile_index);
        const uint32_t expected_final = apply_inc(start + 1u + 2u + 3u, final_salt);
        failures += expect(start == atomic_observed[0], name, "the reader sees the value before the run");
        failures += expect(expected_final == *tile_storage(&fixture, tile_index), name,
                           "the writer after the run sees every member");
        failures += expect(initial_value(1 - tile_index) == *tile_storage(&fixture, 1 - tile_index), name,
                           "the other tile is untouched");
    }

    rc = parsec_dtd_graph_destroy(graph);
    failures += expect(PARSEC_SUCCESS == rc, name, "destroy of an idle graph succeeds");
    fixture_fini(&fixture);
    return failures;
}

static volatile int32_t rendezvous_arrived = 0;
static volatile int     rendezvous_timed_out = 0;

static int
body_rendezvous(parsec_execution_stream_t *es, parsec_task_t *this_task)
{
    (void)es; (void)this_task;
    (void)parsec_atomic_fetch_inc_int32(&rendezvous_arrived);
    /* Returns only when both members are running at the same time. */
    for( int spin = 0; rendezvous_arrived < 2; spin++ ) {
        if( spin > 50000 ) {  /* about 5 s: never hang the test suite */
            rendezvous_timed_out = 1;
            break;
        }
        usleep(100);
    }
    return PARSEC_HOOK_RETURN_DONE;
}

/* Members of a run are not ordered among themselves: a graph that chained
 * them would be correct on every check of the values, and slower. Two members
 * that wait for each other can only finish if they run at the same time. */
static int
scenario_atomic_write_overlap(parsec_context_t *context)
{
    static const char *name = "atomic_write_overlap";
    int failures = 0, rc;

    int nb_streams = 0;
    for( int vp = 0; vp < context->nb_vp; vp++ ) {
        nb_streams += context->virtual_processes[vp]->nb_cores;
    }
    if( nb_streams < 2 ) {
        parsec_output(0, "[%s] skipped: needs two execution streams\n", name);
        return 0;
    }

    fixture_t fixture;
    fixture_init(&fixture, context, 1);
    const int arena = fixture.arena;
    static int salt = 1;

    rc = parsec_dtd_graph_begin_capture(fixture.taskpool);
    PARSEC_CHECK_ERROR(rc, "parsec_dtd_graph_begin_capture");
    parsec_dtd_insert_task(fixture.taskpool, body_inc, 0, PARSEC_DEV_CPU, "Update",
                           PASSED_BY_REF, tile_of(&fixture, 0), PARSEC_INOUT | arena | PARSEC_AFFINITY,
                           sizeof(int), &salt, PARSEC_VALUE,
                           PARSEC_DTD_ARG_END);
    for( int member = 0; member < 2; member++ ) {
        parsec_dtd_insert_task(fixture.taskpool, body_rendezvous, 0, PARSEC_DEV_CPU, "Rendezvous",
                               PASSED_BY_REF, tile_of(&fixture, 0), PARSEC_ATOMIC_WRITE | arena | PARSEC_AFFINITY,
                               PARSEC_DTD_ARG_END);
    }
    parsec_dtd_graph_t *graph = NULL;
    rc = parsec_dtd_graph_end_capture(fixture.taskpool, &graph);
    PARSEC_CHECK_ERROR(rc, "parsec_dtd_graph_end_capture");

    for( int launch = 0; launch < 2; launch++ ) {
        rendezvous_arrived = 0;
        rendezvous_timed_out = 0;
        rc = parsec_dtd_graph_launch(graph);
        PARSEC_CHECK_ERROR(rc, "parsec_dtd_graph_launch");
        wait_for_taskpool(&fixture);
        failures += expect(2 == rendezvous_arrived, name, "both members ran");
        failures += expect(!rendezvous_timed_out, name, "the members of a run execute concurrently");
    }

    rc = parsec_dtd_graph_destroy(graph);
    failures += expect(PARSEC_SUCCESS == rc, name, "destroy of an idle graph succeeds");
    fixture_fini(&fixture);
    return failures;
}

/* ------------------------------------------------------------------------- */
/* Scenario: what the tasks cost, and where they ran                         */
/* ------------------------------------------------------------------------- */

#define PROFILE_CHAIN_LENGTH 3
#define PROFILE_NB_READERS   3
#define PROFILE_CHAIN_MICROS 20000
#define PROFILE_NB_LAUNCHES  3

static int
body_profile_chain(parsec_execution_stream_t *es, parsec_task_t *this_task)
{
    (void)es;
    uint32_t *tile;
    int micros;
    parsec_dtd_unpack_args(this_task, &tile, &micros);
    usleep((useconds_t)micros);
    return PARSEC_HOOK_RETURN_DONE;
}

static int
body_profile_reader(parsec_execution_stream_t *es, parsec_task_t *this_task)
{
    (void)es;
    uint32_t *own, *shared;
    parsec_dtd_unpack_args(this_task, &own, &shared);
    *own += *shared;
    return PARSEC_HOOK_RETURN_DONE;
}

static int
body_profile_free(parsec_execution_stream_t *es, parsec_task_t *this_task)
{
    (void)es;
    (void)this_task;
    return PARSEC_HOOK_RETURN_DONE;
}

static int
scenario_profile(parsec_context_t *context)
{
    static const char *name = "profile";
    int failures = 0, rc;
    fixture_t fixture;
    fixture_init(&fixture, context, 1 + PROFILE_NB_READERS);
    const int arena = fixture.arena;
    int chain_micros = PROFILE_CHAIN_MICROS;
    const int nb_chain = PROFILE_CHAIN_LENGTH, nb_readers = PROFILE_NB_READERS;
    const int free_task = nb_chain + nb_readers;
    const int nb_tasks = free_task + 1;

    /* a chain of updates of tile 0, readers of the result that each update a tile of their own,
     * and a task that has nothing to do with data */
    rc = parsec_dtd_graph_begin_capture(fixture.taskpool);
    PARSEC_CHECK_ERROR(rc, "parsec_dtd_graph_begin_capture");
    for( int index = 0; index < nb_chain; index++ ) {
        parsec_dtd_insert_task(fixture.taskpool, body_profile_chain, 0, PARSEC_DEV_CPU, "ProfileChain",
                               PASSED_BY_REF, tile_of(&fixture, 0), PARSEC_INOUT | arena | PARSEC_AFFINITY,
                               sizeof(int), &chain_micros, PARSEC_VALUE,
                               PARSEC_DTD_ARG_END);
    }
    for( int index = 0; index < nb_readers; index++ ) {
        parsec_dtd_insert_task(fixture.taskpool, body_profile_reader, 0, PARSEC_DEV_CPU, "ProfileReader",
                               PASSED_BY_REF, tile_of(&fixture, 1 + index), PARSEC_INOUT | arena | PARSEC_AFFINITY,
                               PASSED_BY_REF, tile_of(&fixture, 0), PARSEC_INPUT | arena,
                               PARSEC_DTD_ARG_END);
    }
    parsec_dtd_insert_task(fixture.taskpool, body_profile_free, 0, PARSEC_DEV_CPU, "ProfileFree",
                           PARSEC_DTD_ARG_END);
    parsec_dtd_graph_t *graph = NULL;
    rc = parsec_dtd_graph_end_capture(fixture.taskpool, &graph);
    PARSEC_CHECK_ERROR(rc, "parsec_dtd_graph_end_capture");
    failures += expect(nb_tasks == parsec_dtd_graph_nb_tasks(graph), name, "one node per task");

    const int64_t span = (int64_t)tile_host_copy(&fixture, 0)->original->span;
    failures += expect(span > 0, name, "a tile has a size");

    parsec_dtd_graph_task_profile_t profile;
    failures += expect(PARSEC_ERR_NOT_FOUND == parsec_dtd_graph_get_task_profile(graph, 0, &profile), name,
                       "nothing is tracked until it is asked for");
    failures += expect(PARSEC_ERR_NOT_FOUND == parsec_dtd_graph_reset_profile(graph), name,
                       "nothing to reset before it is asked for");
    failures += expect(PARSEC_ERR_BAD_PARAM == parsec_dtd_graph_get_task_profile(graph, nb_tasks, &profile), name,
                       "an index that is not a task is refused");

    /* What the graph looks like from outside */
    parsec_dtd_graph_task_description_t description;
    failures += expect(PARSEC_SUCCESS == parsec_dtd_graph_get_task_description(graph, 0, &description) &&
                       0 == strcmp("ProfileChain", description.name) && 1 == description.nb_flows &&
                       (description.device_types & PARSEC_DEV_CPU), name, "description of a task");
    failures += expect(PARSEC_SUCCESS == parsec_dtd_graph_get_task_description(graph, nb_chain, &description) &&
                       0 == strcmp("ProfileReader", description.name) && 2 == description.nb_flows,
                       name, "description of another task");
    parsec_dtd_graph_dependency_t dependencies[PROFILE_NB_READERS];
    failures += expect(1 == parsec_dtd_graph_get_dependencies(graph, 0, 0, NULL), name,
                       "the first update has one dependency, counted without room for it");
    failures += expect(1 == parsec_dtd_graph_get_dependencies(graph, 0, PROFILE_NB_READERS, dependencies) &&
                       1 == dependencies[0].successor && dependencies[0].carries_data &&
                       0 == dependencies[0].flow && 0 == dependencies[0].successor_flow,
                       name, "the update passes its data to the next one");
    failures += expect(nb_readers == parsec_dtd_graph_get_dependencies(graph, nb_chain - 1, PROFILE_NB_READERS,
                                                                        dependencies), name,
                       "the last update feeds every reader");
    int fed = 0;
    for( int reader = 0; reader < nb_readers; reader++ ) {
        fed += (dependencies[reader].successor >= nb_chain && dependencies[reader].successor < free_task &&
                dependencies[reader].carries_data && 0 == dependencies[reader].flow &&
                1 == dependencies[reader].successor_flow);
    }
    failures += expect(nb_readers == fed, name, "they take it on their second flow");
    failures += expect(0 == parsec_dtd_graph_get_dependencies(graph, free_task, 0, NULL), name,
                       "a task without data has no dependency");

    failures += expect(PARSEC_SUCCESS == parsec_dtd_graph_set_profiling(graph, 1), name, "profiling can be turned on");
    failures += expect(PARSEC_SUCCESS == parsec_dtd_graph_get_task_profile(graph, 0, &profile) &&
                       0 == profile.nb_runs && profile.duration_ns < 0 && profile.device_index < 0,
                       name, "nothing has run yet");

    for( int launch = 0; launch < PROFILE_NB_LAUNCHES; launch++ ) {
        rc = parsec_dtd_graph_launch(graph);
        PARSEC_CHECK_ERROR(rc, "parsec_dtd_graph_launch");
        wait_for_taskpool(&fixture);
    }

    int wrong_location = 0, wrong_counts = 0, wrong_data = 0, wrong_time = 0;
    int64_t free_duration = 0;
    for( int index = 0; index < nb_tasks; index++ ) {
        rc = parsec_dtd_graph_get_task_profile(graph, index, &profile);
        failures += expect(PARSEC_SUCCESS == rc, name, "the profile of a task can be read");
        wrong_counts += (PROFILE_NB_LAUNCHES != profile.nb_runs);
        wrong_location += (0 != profile.device_index || PARSEC_DEV_CPU != profile.device_type ||
                           profile.thread_id < 0);
        wrong_time += (profile.duration_ns < 0 || profile.mean_duration_ns < 0 || profile.wait_ns < 0);
        int64_t expected_in = 0, expected_out = 0;
        if( index < nb_chain ) {
            expected_in = expected_out = span;
            wrong_time += (profile.duration_ns < (int64_t)PROFILE_CHAIN_MICROS * 1000 * 9 / 10 ||
                           profile.mean_duration_ns < (int64_t)PROFILE_CHAIN_MICROS * 1000 * 9 / 10);
        } else if( index < free_task ) {
            expected_in = 2 * span;
            expected_out = span;
        } else {
            free_duration = profile.duration_ns;
        }
        wrong_data += (expected_in != profile.bytes_in || expected_out != profile.bytes_out ||
                       0 != profile.bytes_moved || 0 != profile.bytes_received);
    }
    failures += expect(0 == wrong_counts, name, "every task was counted at every launch");
    failures += expect(0 == wrong_location, name, "on the cores of the host: device, type and stream");
    failures += expect(0 == wrong_time, name, "durations that match what the bodies did, and waits that are not negative");
    failures += expect(free_duration < (int64_t)PROFILE_CHAIN_MICROS * 1000 / 2, name,
                       "a task that does nothing is told apart from one that sleeps");
    failures += expect(0 == wrong_data, name, "the bytes read and written, none moved on the host");

    /* Off, the launches are not counted; on again, they are added to what was kept */
    failures += expect(PARSEC_SUCCESS == parsec_dtd_graph_set_profiling(graph, 0), name, "profiling can be turned off");
    rc = parsec_dtd_graph_launch(graph);
    PARSEC_CHECK_ERROR(rc, "parsec_dtd_graph_launch");
    wait_for_taskpool(&fixture);
    failures += expect(PARSEC_SUCCESS == parsec_dtd_graph_get_task_profile(graph, 0, &profile) &&
                       PROFILE_NB_LAUNCHES == profile.nb_runs, name, "a launch without profiling is not counted");
    failures += expect(PARSEC_SUCCESS == parsec_dtd_graph_set_profiling(graph, 1), name, "profiling can be turned on again");
    rc = parsec_dtd_graph_launch(graph);
    PARSEC_CHECK_ERROR(rc, "parsec_dtd_graph_launch");
    wait_for_taskpool(&fixture);
    failures += expect(PARSEC_SUCCESS == parsec_dtd_graph_get_task_profile(graph, 0, &profile) &&
                       PROFILE_NB_LAUNCHES + 1 == profile.nb_runs, name, "it adds to what was kept");

    failures += expect(PARSEC_SUCCESS == parsec_dtd_graph_reset_profile(graph), name, "the profile can be reset");
    failures += expect(PARSEC_SUCCESS == parsec_dtd_graph_get_task_profile(graph, 0, &profile) &&
                       0 == profile.nb_runs && profile.duration_ns < 0 && profile.device_index < 0 &&
                       0 == profile.bytes_in, name, "a reset forgets everything");

    /* The durations feed the priorities, as with the timing alone */
    rc = parsec_dtd_graph_launch(graph);
    PARSEC_CHECK_ERROR(rc, "parsec_dtd_graph_launch");
    wait_for_taskpool(&fixture);
    failures += expect(PARSEC_SUCCESS == parsec_dtd_graph_assign_priorities_from_timing(graph, NULL), name,
                       "profiling measures the durations the priorities can use");

    rc = parsec_dtd_graph_destroy(graph);
    failures += expect(PARSEC_SUCCESS == rc, name, "destroy succeeds");
    fixture_fini(&fixture);
    return failures;
}

/* ------------------------------------------------------------------------- */
/* Scenario: temporary tiles                                                 */
/* ------------------------------------------------------------------------- */

#define TEMP_NB_ROUNDS   8
#define TEMP_NB_LAUNCHES 3
#define TEMP_BASE_VALUE  7

static volatile int32_t temp_live_chunks = 0;  /* taken from the arena and not given back */

static void *
temp_counting_malloc(size_t size)
{
    void *chunk = parsec_data_allocate(size);
    if( NULL != chunk ) {
        (void)parsec_atomic_fetch_inc_int32((volatile int32_t *)&temp_live_chunks);
    }
    return chunk;
}

static void
temp_counting_free(void *chunk)
{
    (void)parsec_atomic_fetch_dec_int32((volatile int32_t *)&temp_live_chunks);
    parsec_data_free(chunk);
}

static int
body_produce_temp(parsec_execution_stream_t *es, parsec_task_t *this_task)
{
    (void)es;
    int *temp, offset;
    parsec_dtd_unpack_args(this_task, &temp, &offset);
    *temp = TEMP_BASE_VALUE + offset;
    return PARSEC_HOOK_RETURN_DONE;
}

static int
body_consume_temp(parsec_execution_stream_t *es, parsec_task_t *this_task)
{
    (void)es;
    int *own, *temp;
    parsec_dtd_unpack_args(this_task, &own, &temp);
    *own += *temp;
    return PARSEC_HOOK_RETURN_DONE;
}

/* Tiles made by parsec_dtd_tile_new() have no memory until their first writer runs. A graph can
 * record them: a writer and a reader of every temporary, then its flush. Every launch must hand
 * the readers what the writer of that launch wrote, and the memory of the temporaries must not
 * grow from one launch to the next nor outlive the graph. */
static int
scenario_temporary_tiles(parsec_context_t *context)
{
    static const char *name = "temporary_tiles";
    int failures = 0, rc;
    fixture_t fixture;
    fixture_init(&fixture, context, TEMP_NB_ROUNDS);
    const int arena = fixture.arena;

    /* every chunk is counted when it is taken and when it is given back, none is kept in between */
    fixture.arena_datatype->arena->data_malloc = temp_counting_malloc;
    fixture.arena_datatype->arena->data_free = temp_counting_free;
    fixture.arena_datatype->arena->max_released = 0;
    temp_live_chunks = 0;

    parsec_task_class_t *producer = parsec_dtd_create_task_class(fixture.taskpool, "ProduceTemp",
                                                                 PASSED_BY_REF, PARSEC_OUTPUT | arena | PARSEC_AFFINITY,
                                                                 sizeof(int), PARSEC_VALUE,
                                                                 PARSEC_DTD_ARG_END);
    parsec_dtd_task_class_add_chore(fixture.taskpool, producer, PARSEC_DEV_CPU, body_produce_temp);
    parsec_task_class_t *consumer = parsec_dtd_create_task_class(fixture.taskpool, "ConsumeTemp",
                                                                 PASSED_BY_REF, PARSEC_INOUT | arena | PARSEC_AFFINITY,
                                                                 PASSED_BY_REF, PARSEC_INPUT | arena,
                                                                 PARSEC_DTD_ARG_END);
    parsec_dtd_task_class_add_chore(fixture.taskpool, consumer, PARSEC_DEV_CPU, body_consume_temp);

    for( int tile_index = 0; tile_index < TEMP_NB_ROUNDS; tile_index++ ) {
        *tile_storage(&fixture, tile_index) = 100 * (uint32_t)tile_index;
    }

    int offsets[TEMP_NB_ROUNDS];
    rc = parsec_dtd_graph_begin_capture(fixture.taskpool);
    PARSEC_CHECK_ERROR(rc, "parsec_dtd_graph_begin_capture");
    for( int round = 0; round < TEMP_NB_ROUNDS; round++ ) {
        offsets[round] = round;
        parsec_dtd_tile_t *temp = parsec_dtd_tile_new(fixture.taskpool, 0);
        parsec_dtd_insert_task_with_task_class(fixture.taskpool, producer, 0, PARSEC_DEV_CPU,
                                               PARSEC_DTD_EMPTY_FLAG, temp,
                                               PARSEC_DTD_EMPTY_FLAG, &offsets[round],
                                               PARSEC_DTD_ARG_END);
        parsec_dtd_insert_task_with_task_class(fixture.taskpool, consumer, 0, PARSEC_DEV_CPU,
                                               PARSEC_DTD_EMPTY_FLAG, tile_of(&fixture, round),
                                               PARSEC_DTD_EMPTY_FLAG, temp,
                                               PARSEC_DTD_ARG_END);
        parsec_dtd_data_flush(fixture.taskpool, temp);
    }
    parsec_dtd_data_flush_all(fixture.taskpool, fixture.collection);
    parsec_dtd_graph_t *graph = NULL;
    rc = parsec_dtd_graph_end_capture(fixture.taskpool, &graph);
    PARSEC_CHECK_ERROR(rc, "parsec_dtd_graph_end_capture");
    failures += expect(0 == temp_live_chunks, name, "recording does not run anything, so takes no memory");

    int32_t chunks_after_first_launch = -1;
    for( int launch = 0; launch < TEMP_NB_LAUNCHES; launch++ ) {
        rc = parsec_dtd_graph_launch(graph);
        PARSEC_CHECK_ERROR(rc, "parsec_dtd_graph_launch");
        wait_for_taskpool(&fixture);
        int wrong = 0;
        for( int round = 0; round < TEMP_NB_ROUNDS; round++ ) {
            const uint32_t expected = 100 * (uint32_t)round + (uint32_t)(launch + 1) * (uint32_t)(TEMP_BASE_VALUE + round);
            wrong += (expected != *tile_storage(&fixture, round));
        }
        failures += expect(0 == wrong, name, "every launch gives the readers what its writer wrote");
        if( 0 == launch ) {
            chunks_after_first_launch = temp_live_chunks;
            failures += expect(chunks_after_first_launch > 0 && chunks_after_first_launch <= TEMP_NB_ROUNDS,
                               name, "the temporaries got memory, at most one chunk each");
        } else {
            failures += expect(chunks_after_first_launch == temp_live_chunks, name,
                               "the memory of the temporaries does not grow from one launch to the next");
        }
    }

    rc = parsec_dtd_graph_destroy(graph);
    failures += expect(PARSEC_SUCCESS == rc, name, "destroy succeeds");
    failures += expect(0 == temp_live_chunks, name, "the memory of the temporaries goes back to the arena with the graph");
    parsec_dtd_task_class_release(fixture.taskpool, producer);
    parsec_dtd_task_class_release(fixture.taskpool, consumer);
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
    failures += scenario_priorities(parsec);
    failures += scenario_priority_order(parsec);
    failures += scenario_timing(parsec);
    failures += scenario_update_values(parsec);
    failures += scenario_update_references(parsec);
    failures += scenario_rebind_tiles(parsec);
    failures += scenario_busy_and_errors(parsec);
    failures += scenario_again(parsec);
    failures += scenario_tile_lifetime(parsec);
    failures += scenario_leftover_graph(parsec);
    failures += scenario_atomic_write_differential(parsec);
    failures += scenario_atomic_write_structure(parsec);
    failures += scenario_atomic_write_overlap(parsec);
    failures += scenario_temporary_tiles(parsec);
    failures += scenario_profile(parsec);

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
