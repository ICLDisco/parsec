/*
 * Copyright (c) 2026      NVIDIA Corporation.  All rights reserved.
 */

/* Cost of launching a recorded graph whose tasks share data: a writer of a tile, then FANOUT
 * readers of it, each updating a tile of its own, repeated over ROUNDS rounds. The bodies do nothing,
 * so what is measured is what the graph itself does for every task and every data dependency.
 *
 * Usage: dtd_bench_graph_fanout [fanout [rounds [launches [cores]]]] -- <PaRSEC options>
 */

#include "parsec/runtime.h"

#include <stdlib.h>
#include <stdio.h>
#include <time.h>

#include "tests/tests_data.h"
#include "tests/tests_runtime.h"
#include "parsec/interfaces/dtd/insert_function_internal.h"
#include "parsec/utils/debug.h"

static int
write_shared(parsec_execution_stream_t *es, parsec_task_t *this_task)
{
    (void)es;
    int *shared;
    parsec_dtd_unpack_args(this_task, &shared);
    *shared += 1;
    return PARSEC_HOOK_RETURN_DONE;
}

static int
read_shared(parsec_execution_stream_t *es, parsec_task_t *this_task)
{
    (void)es;
    int *own, *shared;
    parsec_dtd_unpack_args(this_task, &own, &shared);
    *own += *shared;
    return PARSEC_HOOK_RETURN_DONE;
}

static double
now_seconds(void)
{
    struct timespec now;
    clock_gettime(CLOCK_MONOTONIC, &now);
    return (double)now.tv_sec + 1e-9 * (double)now.tv_nsec;
}

int main(int argc, char **argv)
{
    int fanout = 64, rounds = 200, launches = 20, cores = -1;
    if( argc > 1 && argv[1][0] != '-' ) { fanout = atoi(argv[1]); argc--; argv++; }
    if( argc > 1 && argv[1][0] != '-' ) { rounds = atoi(argv[1]); argc--; argv++; }
    if( argc > 1 && argv[1][0] != '-' ) { launches = atoi(argv[1]); argc--; argv++; }
    if( argc > 1 && argv[1][0] != '-' ) { cores = atoi(argv[1]); argc--; argv++; }

    parsec_context_t *parsec;
    int rank, world, rc;
    rc = parsec_tests_context_init(cores, PARSEC_TEST_THREAD_SERIALIZED, &argc, &argv, &parsec, &rank, &world);
    PARSEC_CHECK_ERROR(rc, "parsec_tests_context_init");

    const int nb_tiles = 1 + fanout;
    parsec_taskpool_t *taskpool = parsec_dtd_taskpool_new();
    int arena;
    parsec_arena_datatype_t *adt = parsec_matrix_adt_new_rect(parsec_datatype_int32_t, 1, 1, 1);
    parsec_dtd_attach_arena_datatype(parsec, adt, &arena);
    parsec_tiled_matrix_t *matrix = create_and_distribute_data(rank, world, 1, nb_tiles);
    parsec_data_collection_t *collection = (parsec_data_collection_t *)matrix;
    parsec_data_collection_set_key(collection, "A");
    parsec_dtd_data_collection_init(collection);
    rc = parsec_context_add_taskpool(parsec, taskpool);
    PARSEC_CHECK_ERROR(rc, "parsec_context_add_taskpool");
    rc = parsec_context_start(parsec);
    PARSEC_CHECK_ERROR(rc, "parsec_context_start");

    parsec_task_class_t *writer = parsec_dtd_create_task_class(taskpool, "Write",
                                                               PASSED_BY_REF, PARSEC_INOUT | arena | PARSEC_AFFINITY,
                                                               PARSEC_DTD_ARG_END);
    parsec_dtd_task_class_add_chore(taskpool, writer, PARSEC_DEV_CPU, write_shared);
    parsec_task_class_t *reader = parsec_dtd_create_task_class(taskpool, "Read",
                                                               PASSED_BY_REF, PARSEC_INOUT | arena | PARSEC_AFFINITY,
                                                               PASSED_BY_REF, PARSEC_INPUT | arena,
                                                               PARSEC_DTD_ARG_END);
    parsec_dtd_task_class_add_chore(taskpool, reader, PARSEC_DEV_CPU, read_shared);

#define TILE(index) parsec_dtd_tile_of(collection, collection->data_key(collection, index, 0))
    rc = parsec_dtd_graph_begin_capture(taskpool);
    PARSEC_CHECK_ERROR(rc, "parsec_dtd_graph_begin_capture");
    for( int round = 0; round < rounds; round++ ) {
        parsec_dtd_insert_task_with_task_class(taskpool, writer, 0, PARSEC_DEV_CPU,
                                               PARSEC_DTD_EMPTY_FLAG, TILE(0), PARSEC_DTD_ARG_END);
        for( int reader_index = 0; reader_index < fanout; reader_index++ ) {
            parsec_dtd_insert_task_with_task_class(taskpool, reader, 0, PARSEC_DEV_CPU,
                                                   PARSEC_DTD_EMPTY_FLAG, TILE(1 + reader_index),
                                                   PARSEC_DTD_EMPTY_FLAG, TILE(0), PARSEC_DTD_ARG_END);
        }
    }
    parsec_dtd_data_flush_all(taskpool, collection);
    parsec_dtd_graph_t *graph = NULL;
    rc = parsec_dtd_graph_end_capture(taskpool, &graph);
    PARSEC_CHECK_ERROR(rc, "parsec_dtd_graph_end_capture");
#undef TILE

    const int nb_tasks = parsec_dtd_graph_nb_tasks(graph);
    /* the first launches warm the caches */
    double best = 1e30, total = 0.0;
    for( int launch = -2; launch < launches; launch++ ) {
        const double started = now_seconds();
        rc = parsec_dtd_graph_launch(graph);
        PARSEC_CHECK_ERROR(rc, "parsec_dtd_graph_launch");
        rc = parsec_taskpool_wait(taskpool);
        PARSEC_CHECK_ERROR(rc, "parsec_taskpool_wait");
        const double elapsed = now_seconds() - started;
        if( launch >= 0 ) {
            total += elapsed;
            if( elapsed < best ) best = elapsed;
        }
    }
    parsec_output(0, "fanout %d rounds %d: %d tasks, %d edges; per task best %.3f us, mean %.3f us\n",
                  fanout, rounds, nb_tasks, parsec_dtd_graph_nb_edges(graph),
                  1e6 * best / nb_tasks, 1e6 * total / launches / nb_tasks);

    rc = parsec_dtd_graph_destroy(graph);
    PARSEC_CHECK_ERROR(rc, "parsec_dtd_graph_destroy");
    parsec_dtd_task_class_release(taskpool, writer);
    parsec_dtd_task_class_release(taskpool, reader);
    rc = parsec_context_wait(parsec);
    PARSEC_CHECK_ERROR(rc, "parsec_context_wait");
    parsec_taskpool_free(taskpool);
    parsec_dtd_data_collection_fini(collection);
    free_data(matrix);
    parsec_dtd_free_arena_datatype(parsec, arena);
    rc = parsec_tests_context_fini(&parsec);
    PARSEC_CHECK_ERROR(rc, "parsec_tests_context_fini");
    return 0;
}
