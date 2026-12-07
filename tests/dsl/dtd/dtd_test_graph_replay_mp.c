/*
 * Copyright (c) 2026      NVIDIA Corporation.  All rights reserved.
 */

/* Record and replay of DTD task sequences on several ranks.
 *
 *   dtd_test_graph_replay_mp [PaRSEC options] [-- [--scenario differential|broadcast|gather|update|all]
 *                                                   [--tile-ints N] [--tiles N] [--tasks N]
 *                                                   [--launches N] [--seed N]]
 *
 * Every rank inserts the whole sequence of tasks, as DTD asks; a task runs on the rank that owns the
 * tile it writes. Each scenario runs the sequence once by regular insertion, as the baseline, then
 * captures it, with the flush of the tiles inside the capture, and launches it several times, resetting
 * the tiles in between. Whatever a rank misses, in the dependencies it has to wait for or in the data it
 * has to send, changes the values the owners of the tiles find at the end, which are compared to the
 * ones of a sequential reference.
 *
 *   differential  a pseudo-random order-sensitive sequence of updates of one tile from two others
 *   broadcast     rounds in which a tile is updated, then read by an update of each of the other tiles:
 *                 the same data goes to every rank
 *   gather        rounds in which a tile is updated from each of the other tiles: a task waits for data
 *                 from every other rank
 *   update        the differential sequence, with the salt of every operation changed between the launches
 *                 through its label: every rank updates all the labels, and finds the task only where it runs
 */

#include "parsec/runtime.h"

#include <stdlib.h>
#include <stdio.h>
#include <string.h>

#include "tests/tests_data.h"
#include "tests/tests_runtime.h"
#include "parsec/interfaces/dtd/insert_function_internal.h"
#include "parsec/utils/debug.h"
#include "parsec/data_dist/matrix/two_dim_rectangle_cyclic.h"

static int tile_ints = 1;       /* 32 bit integers per tile */
static int nb_tiles = 0;        /* 0: three per rank */
static int nb_operations = 400;
static int nb_launches = 4;
static unsigned int seed = 20260512u;

/* ------------------------------------------------------------------------- */
/* Fixture                                                                   */
/* ------------------------------------------------------------------------- */

typedef struct {
    parsec_context_t         *context;
    parsec_taskpool_t        *taskpool;
    parsec_tiled_matrix_t    *matrix;
    parsec_data_collection_t *collection;
    int                       arena;
    int                       rank;
    int                       world;
} fixture_t;

static void
fixture_init(fixture_t *fixture, parsec_context_t *context, int rank, int world)
{
    fixture->context = context;
    fixture->rank = rank;
    fixture->world = world;
    fixture->taskpool = parsec_dtd_taskpool_new();

    parsec_arena_datatype_t *adt = parsec_matrix_adt_new_rect(parsec_datatype_int32_t, tile_ints, 1, tile_ints);
    parsec_dtd_attach_arena_datatype(context, adt, &fixture->arena);

    /* The tiles are made of complex doubles: as many as it takes to hold the integers. */
    const int block = (tile_ints * (int)sizeof(int32_t) + 15) / 16;
    fixture->matrix = create_and_distribute_data(rank, world, block, nb_tiles);
    fixture->collection = (parsec_data_collection_t *)fixture->matrix;
    parsec_data_collection_set_key(fixture->collection, "A");
    parsec_dtd_data_collection_init(fixture->collection);

    int rc = parsec_context_add_taskpool(context, fixture->taskpool);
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

static int
tile_owner(fixture_t *fixture, int tile_index)
{
    parsec_data_collection_t *collection = fixture->collection;
    return collection->rank_of_key(collection, collection->data_key(collection, tile_index, 0));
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
/* The operations                                                            */
/* ------------------------------------------------------------------------- */

typedef enum {
    OPERATION_INCREMENT,    /* written alone */
    OPERATION_ACCUMULATE,   /* written from one other tile */
    OPERATION_MIX           /* written from two other tiles */
} operation_kind_t;

typedef struct {
    operation_kind_t kind;
    int write_tile;
    int read_tile_1;
    int read_tile_2;
    int salt;
} operation_t;

static int          labeling = 0;   /* label every operation while recording */
static operation_t *operations = NULL;
static int          nb_generated = 0;
static volatile int32_t bodies_executed = 0;

static uint32_t
initial_value(int tile_index, int element)
{
    return (uint32_t)tile_index * 1000u + 7u + (uint32_t)element;
}

static int
body_increment(parsec_execution_stream_t *es, parsec_task_t *this_task)
{
    (void)es;
    uint32_t *written;
    int salt;
    parsec_dtd_unpack_args(this_task, &written, &salt);
    for( int element = 0; element < tile_ints; element++ ) {
        written[element] = written[element] * 3u + (uint32_t)salt + (uint32_t)element;
    }
    (void)parsec_atomic_fetch_inc_int32(&bodies_executed);
    return PARSEC_HOOK_RETURN_DONE;
}

static int
body_accumulate(parsec_execution_stream_t *es, parsec_task_t *this_task)
{
    (void)es;
    uint32_t *written, *first;
    int salt;
    parsec_dtd_unpack_args(this_task, &written, &first, &salt);
    for( int element = 0; element < tile_ints; element++ ) {
        written[element] = written[element] * 7u + first[element] + (uint32_t)salt;
    }
    (void)parsec_atomic_fetch_inc_int32(&bodies_executed);
    return PARSEC_HOOK_RETURN_DONE;
}

static int
body_mix(parsec_execution_stream_t *es, parsec_task_t *this_task)
{
    (void)es;
    uint32_t *written, *first, *second;
    int salt;
    parsec_dtd_unpack_args(this_task, &written, &first, &second, &salt);
    for( int element = 0; element < tile_ints; element++ ) {
        written[element] = written[element] * 31u + first[element] * 17u + second[element] * 13u +
                           (uint32_t)salt + (uint32_t)element;
    }
    (void)parsec_atomic_fetch_inc_int32(&bodies_executed);
    return PARSEC_HOOK_RETURN_DONE;
}

static void
apply_to_reference(uint32_t *const *reference, const operation_t *operation)
{
    uint32_t *written = reference[operation->write_tile];
    for( int element = 0; element < tile_ints; element++ ) {
        switch( operation->kind ) {
        case OPERATION_INCREMENT:
            written[element] = written[element] * 3u + (uint32_t)operation->salt + (uint32_t)element;
            break;
        case OPERATION_ACCUMULATE:
            written[element] = written[element] * 7u + reference[operation->read_tile_1][element] +
                               (uint32_t)operation->salt;
            break;
        case OPERATION_MIX:
            written[element] = written[element] * 31u + reference[operation->read_tile_1][element] * 17u +
                               reference[operation->read_tile_2][element] * 13u +
                               (uint32_t)operation->salt + (uint32_t)element;
            break;
        }
    }
}

static uint32_t **
compute_reference(void)
{
    uint32_t **reference = (uint32_t **)malloc((size_t)nb_tiles * sizeof(*reference));
    for( int tile_index = 0; tile_index < nb_tiles; tile_index++ ) {
        reference[tile_index] = (uint32_t *)malloc((size_t)tile_ints * sizeof(uint32_t));
        for( int element = 0; element < tile_ints; element++ ) {
            reference[tile_index][element] = initial_value(tile_index, element);
        }
    }
    for( int index = 0; index < nb_generated; index++ ) {
        apply_to_reference(reference, &operations[index]);
    }
    return reference;
}

static void
free_reference(uint32_t **reference)
{
    for( int tile_index = 0; tile_index < nb_tiles; tile_index++ ) {
        free(reference[tile_index]);
    }
    free(reference);
}

static void
reset_tiles(fixture_t *fixture)
{
    for( int tile_index = 0; tile_index < nb_tiles; tile_index++ ) {
        if( tile_owner(fixture, tile_index) != fixture->rank ) {
            continue;
        }
        uint32_t *storage = tile_storage(fixture, tile_index);
        for( int element = 0; element < tile_ints; element++ ) {
            storage[element] = initial_value(tile_index, element);
        }
    }
}

static int
count_mismatches(fixture_t *fixture, uint32_t *const *reference, const char *scenario, const char *what)
{
    int mismatches = 0;
    for( int tile_index = 0; tile_index < nb_tiles; tile_index++ ) {
        if( tile_owner(fixture, tile_index) != fixture->rank ) {
            continue;
        }
        const uint32_t *storage = tile_storage(fixture, tile_index);
        for( int element = 0; element < tile_ints; element++ ) {
            if( storage[element] != reference[tile_index][element] ) {
                parsec_output(0, "[%s] rank %d, %s: tile %d element %d holds %u, expected %u\n", scenario,
                              fixture->rank, what, tile_index, element, storage[element],
                              reference[tile_index][element]);
                mismatches++;
                break;
            }
        }
    }
    return mismatches;
}

/* The number of operations a rank has to execute: the ones that write a tile it owns. */
static int
count_own_operations(fixture_t *fixture)
{
    int count = 0;
    for( int index = 0; index < nb_generated; index++ ) {
        count += (tile_owner(fixture, operations[index].write_tile) == fixture->rank);
    }
    return count;
}

static void
insert_operations(fixture_t *fixture)
{
    parsec_taskpool_t *taskpool = fixture->taskpool;
    const int arena = fixture->arena;
    for( int index = 0; index < nb_generated; index++ ) {
        operation_t *operation = &operations[index];
        if( labeling ) {
            parsec_dtd_graph_set_next_label(taskpool, index + 1);
        }
        switch( operation->kind ) {
        case OPERATION_INCREMENT:
            parsec_dtd_insert_task(taskpool, body_increment, 0, PARSEC_DEV_CPU, "Increment",
                                   PASSED_BY_REF, tile_of(fixture, operation->write_tile), PARSEC_INOUT | arena | PARSEC_AFFINITY,
                                   sizeof(int), &operation->salt, PARSEC_VALUE,
                                   PARSEC_DTD_ARG_END);
            break;
        case OPERATION_ACCUMULATE:
            parsec_dtd_insert_task(taskpool, body_accumulate, 0, PARSEC_DEV_CPU, "Accumulate",
                                   PASSED_BY_REF, tile_of(fixture, operation->write_tile), PARSEC_INOUT | arena | PARSEC_AFFINITY,
                                   PASSED_BY_REF, tile_of(fixture, operation->read_tile_1), PARSEC_INPUT | arena,
                                   sizeof(int), &operation->salt, PARSEC_VALUE,
                                   PARSEC_DTD_ARG_END);
            break;
        case OPERATION_MIX:
            parsec_dtd_insert_task(taskpool, body_mix, 0, PARSEC_DEV_CPU, "Mix",
                                   PASSED_BY_REF, tile_of(fixture, operation->write_tile), PARSEC_INOUT | arena | PARSEC_AFFINITY,
                                   PASSED_BY_REF, tile_of(fixture, operation->read_tile_1), PARSEC_INPUT | arena,
                                   PASSED_BY_REF, tile_of(fixture, operation->read_tile_2), PARSEC_INPUT | arena,
                                   sizeof(int), &operation->salt, PARSEC_VALUE,
                                   PARSEC_DTD_ARG_END);
            break;
        }
    }
}

/* ------------------------------------------------------------------------- */
/* Generators                                                                */
/* ------------------------------------------------------------------------- */

#define NEXT_RANDOM() (state = state * 1103515245u + 12345u, (state >> 8))

static void
generate_differential(unsigned int base_seed)
{
    unsigned int state = base_seed;
    nb_generated = nb_operations;
    for( int index = 0; index < nb_generated; index++ ) {
        operation_t *operation = &operations[index];
        const unsigned int roll = NEXT_RANDOM() % 10;
        operation->kind = (roll < 5) ? OPERATION_MIX : ((roll < 8) ? OPERATION_ACCUMULATE : OPERATION_INCREMENT);
        operation->write_tile = (int)(NEXT_RANDOM() % nb_tiles);
        do {
            operation->read_tile_1 = (int)(NEXT_RANDOM() % nb_tiles);
        } while( operation->read_tile_1 == operation->write_tile );
        do {
            operation->read_tile_2 = (int)(NEXT_RANDOM() % nb_tiles);
        } while( operation->read_tile_2 == operation->write_tile ||
                 operation->read_tile_2 == operation->read_tile_1 );
        operation->salt = (int)(NEXT_RANDOM() % 1000);
    }
}

/* Rounds: tile 0 is updated, then every other tile is updated from it. */
static void
generate_broadcast(unsigned int base_seed)
{
    unsigned int state = base_seed;
    nb_generated = 0;
    const int nb_rounds = (nb_operations >= nb_tiles) ? nb_operations / nb_tiles : 1;
    for( int round = 0; round < nb_rounds; round++ ) {
        operation_t *source = &operations[nb_generated++];
        source->kind = OPERATION_INCREMENT;
        source->write_tile = 0;
        source->read_tile_1 = source->read_tile_2 = 0;
        source->salt = (int)(NEXT_RANDOM() % 1000);
        for( int tile_index = 1; tile_index < nb_tiles; tile_index++ ) {
            operation_t *reader = &operations[nb_generated++];
            reader->kind = OPERATION_ACCUMULATE;
            reader->write_tile = tile_index;
            reader->read_tile_1 = 0;
            reader->read_tile_2 = 0;
            reader->salt = (int)(NEXT_RANDOM() % 1000);
        }
    }
}

/* Rounds: tile 0 is updated from each of the other tiles, which are updated in between. */
static void
generate_gather(unsigned int base_seed)
{
    unsigned int state = base_seed;
    nb_generated = 0;
    const int nb_rounds = nb_operations / (2 * nb_tiles) + 1;
    for( int round = 0; round < nb_rounds; round++ ) {
        for( int tile_index = 1; tile_index < nb_tiles; tile_index++ ) {
            operation_t *producer = &operations[nb_generated++];
            producer->kind = OPERATION_INCREMENT;
            producer->write_tile = tile_index;
            producer->read_tile_1 = producer->read_tile_2 = 0;
            producer->salt = (int)(NEXT_RANDOM() % 1000);
        }
        for( int tile_index = 1; tile_index < nb_tiles; tile_index++ ) {
            operation_t *consumer = &operations[nb_generated++];
            consumer->kind = OPERATION_ACCUMULATE;
            consumer->write_tile = 0;
            consumer->read_tile_1 = tile_index;
            consumer->read_tile_2 = 0;
            consumer->salt = (int)(NEXT_RANDOM() % 1000);
        }
    }
}
#undef NEXT_RANDOM

/* ------------------------------------------------------------------------- */
/* The scenario driver                                                       */
/* ------------------------------------------------------------------------- */

/* The position of the salt among the parameters of an operation: the tiles come first. */
static int
salt_position(const operation_t *operation)
{
    return (OPERATION_INCREMENT == operation->kind) ? 1 : ((OPERATION_ACCUMULATE == operation->kind) ? 2 : 3);
}

static int
run_scenario(parsec_context_t *context, int rank, int world, const char *name,
             void (*generate)(unsigned int), int update_salts)
{
    int failures = 0, rc;
    fixture_t fixture;
    fixture_init(&fixture, context, rank, world);

    generate(seed);
    int *first_salts = (int *)malloc((size_t)nb_generated * sizeof(int));
    for( int index = 0; index < nb_generated; index++ ) {
        first_salts[index] = operations[index].salt;
    }
    uint32_t **reference = compute_reference();
    const int expected_bodies = count_own_operations(&fixture);

    /* The regular insertion, as the baseline. */
    reset_tiles(&fixture);
    bodies_executed = 0;
    insert_operations(&fixture);
    parsec_dtd_data_flush_all(fixture.taskpool, fixture.collection);
    wait_for_taskpool(&fixture);
    failures += count_mismatches(&fixture, reference, name, "insertion");
    failures += expect(expected_bodies == bodies_executed, name, "insertion ran the bodies of the rank once");

    /* Capture once, with the flush of the data inside the capture. */
    rc = parsec_dtd_graph_begin_capture(fixture.taskpool);
    PARSEC_CHECK_ERROR(rc, "parsec_dtd_graph_begin_capture");
    bodies_executed = 0;
    labeling = update_salts;
    insert_operations(&fixture);
    labeling = 0;
    parsec_dtd_data_flush_all(fixture.taskpool, fixture.collection);
    parsec_dtd_graph_t *graph = NULL;
    rc = parsec_dtd_graph_end_capture(fixture.taskpool, &graph);
    PARSEC_CHECK_ERROR(rc, "parsec_dtd_graph_end_capture");
    failures += expect(0 == bodies_executed, name, "capture executes nothing");
    parsec_output(0, "[%s] rank %d: %d tasks in the graph, %d dependencies, %d operations to run\n",
                  name, rank, parsec_dtd_graph_nb_tasks(graph), parsec_dtd_graph_nb_edges(graph),
                  expected_bodies);

    for( int launch = 0; launch < nb_launches; launch++ ) {
        if( update_salts && launch > 0 ) {
            /* Every rank changes all of them: where the task does not run, there is nothing to change. */
            for( int index = 0; index < nb_generated; index++ ) {
                operations[index].salt = first_salts[index] + 7 * launch;
                int nb_updated = -1;
                rc = parsec_dtd_graph_set_value(graph, index + 1, salt_position(&operations[index]),
                                                &operations[index].salt, sizeof(int), &nb_updated);
                const int runs_here = (tile_owner(&fixture, operations[index].write_tile) == rank);
                failures += expect(PARSEC_SUCCESS == rc && nb_updated == (runs_here ? 1 : 0), name,
                                   "a salt is updated where its task runs and only there");
            }
            free_reference(reference);
            reference = compute_reference();
        }
        reset_tiles(&fixture);
        bodies_executed = 0;
        rc = parsec_dtd_graph_launch(graph);
        PARSEC_CHECK_ERROR(rc, "parsec_dtd_graph_launch");
        wait_for_taskpool(&fixture);

        char what[64];
        snprintf(what, sizeof(what), "launch %d", launch);
        failures += count_mismatches(&fixture, reference, name, what);
        failures += expect(expected_bodies == bodies_executed, name,
                           "a launch ran the bodies of the rank exactly once");
    }

    rc = parsec_dtd_graph_destroy(graph);
    failures += expect(PARSEC_SUCCESS == rc, name, "destroy of an idle graph succeeds");

    free(first_salts);
    free_reference(reference);
    fixture_fini(&fixture);
    return failures;
}

int main(int argc, char **argv)
{
    parsec_context_t *parsec;
    int rank, world, rc, failures = 0;
    const char *scenario = "all";

    /* The options of this test, consumed here so that parsec_init() only sees its own */
    for( int i = 1; i < argc; ) {
        int consumed = 0;
        if( 0 == strcmp(argv[i], "--scenario") && i + 1 < argc ) {
            scenario = argv[i + 1];
            consumed = 2;
        } else if( 0 == strcmp(argv[i], "--tile-ints") && i + 1 < argc ) {
            tile_ints = atoi(argv[i + 1]);
            consumed = 2;
        } else if( 0 == strcmp(argv[i], "--tiles") && i + 1 < argc ) {
            nb_tiles = atoi(argv[i + 1]);
            consumed = 2;
        } else if( 0 == strcmp(argv[i], "--tasks") && i + 1 < argc ) {
            nb_operations = atoi(argv[i + 1]);
            consumed = 2;
        } else if( 0 == strcmp(argv[i], "--launches") && i + 1 < argc ) {
            nb_launches = atoi(argv[i + 1]);
            consumed = 2;
        } else if( 0 == strcmp(argv[i], "--seed") && i + 1 < argc ) {
            seed = (unsigned int)atoi(argv[i + 1]);
            consumed = 2;
        }
        if( 0 == consumed ) {
            i++;
            continue;
        }
        for( int j = i; j + consumed <= argc; j++ ) argv[j] = argv[j + consumed];
        argc -= consumed;
    }

    rc = parsec_tests_context_init(-1, PARSEC_TEST_THREAD_SERIALIZED,
                                   &argc, &argv, &parsec, &rank, &world);
    PARSEC_CHECK_ERROR(rc, "parsec_tests_context_init");
    if( world < 2 ) {
        parsec_output(0, "DTD graph replay on several ranks needs at least two, skipping\n");
        rc = parsec_tests_context_fini(&parsec);
        PARSEC_CHECK_ERROR(rc, "parsec_tests_context_fini");
        return 0;
    }
    if( 0 == nb_tiles ) {
        nb_tiles = 3 * world;
    }
    /* The broadcast and gather generators add whole rounds. */
    operations = (operation_t *)malloc(((size_t)nb_operations + 2 * (size_t)nb_tiles + 2) * sizeof(operation_t));

    rc = parsec_context_start(parsec);
    PARSEC_CHECK_ERROR(rc, "parsec_context_start");

    if( !strcmp(scenario, "all") || !strcmp(scenario, "differential") ) {
        failures += run_scenario(parsec, rank, world, "differential", generate_differential, 0);
    }
    if( !strcmp(scenario, "all") || !strcmp(scenario, "broadcast") ) {
        failures += run_scenario(parsec, rank, world, "broadcast", generate_broadcast, 0);
    }
    if( !strcmp(scenario, "all") || !strcmp(scenario, "gather") ) {
        failures += run_scenario(parsec, rank, world, "gather", generate_gather, 0);
    }

    if( !strcmp(scenario, "all") || !strcmp(scenario, "update") ) {
        failures += run_scenario(parsec, rank, world, "update", generate_differential, 1);
    }

    rc = parsec_context_wait(parsec);
    PARSEC_CHECK_ERROR(rc, "parsec_context_wait");

    if( 0 != failures ) {
        parsec_output(0, "DTD graph replay on %d ranks: %d checks FAILED\n", world, failures);
    } else {
        parsec_output(0, "DTD graph replay on %d ranks: all checks passed\n", world);
    }

    free(operations);
    rc = parsec_tests_context_fini(&parsec);
    PARSEC_CHECK_ERROR(rc, "parsec_tests_context_fini");

    return (0 != failures) ? 1 : 0;
}
