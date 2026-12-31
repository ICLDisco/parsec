/*
 * Copyright (c) 2026      NVIDIA Corporation.  All rights reserved.
 */

/*
 * What the runtime spends on the data of a task, one access pattern at a time.
 * The bodies are empty. Run count.py to turn two sizes of a pattern into
 * instructions, branches and locked instructions per task.
 */

#include <stdio.h>
#include <stdlib.h>
#include <string.h>

#include "parsec/runtime.h"
#include "parsec/arena.h"
#include "parsec/data_dist/matrix/matrix.h"
#include "parsec/data_dist/matrix/two_dim_rectangle_cyclic.h"
#include "parsec/interfaces/dtd/insert_function.h"
#include "tests/tests_data.h"
#include "tests/tests_runtime.h"

#include "data_overhead_ptg.h"

#define TILE_ELEMENTS 8

static int TILE_FULL;

static int
empty_body(parsec_execution_stream_t *es, parsec_task_t *this_task)
{
    (void)es;
    (void)this_task;
    return PARSEC_HOOK_RETURN_DONE;
}

/* count.py collects events inside run_ptg() and run_dtd() only */
static __attribute__((noinline)) void
run_ptg(parsec_context_t *parsec, parsec_tiled_matrix_t *dcA, const char *pattern,
        int size, int nb_readers)
{
    parsec_data_overhead_ptg_taskpool_t *tp;
    int rc;

    tp = parsec_data_overhead_ptg_new((parsec_matrix_block_cyclic_t *)dcA,
                                      (0 == strcmp(pattern, "chain")) ? size : 0,
                                      (0 == strcmp(pattern, "pipe")) ? size : 0,
                                      (0 == strcmp(pattern, "fan")) ? size : 0,
                                      nb_readers,
                                      (0 == strcmp(pattern, "convert")) ? size : 0);
    parsec_matrix_adt_define_rect(&tp->arenas_datatypes[PARSEC_data_overhead_ptg_DEFAULT_ADT_IDX],
                                  parsec_datatype_double_complex_t,
                                  TILE_ELEMENTS, 1, TILE_ELEMENTS);
    parsec_matrix_adt_define_rect(&tp->arenas_datatypes[PARSEC_data_overhead_ptg_OTHER_ADT_IDX],
                                  parsec_datatype_double_complex_t,
                                  TILE_ELEMENTS, 1, TILE_ELEMENTS);

    rc = parsec_context_add_taskpool(parsec, &tp->super);
    PARSEC_CHECK_ERROR(rc, "parsec_context_add_taskpool");
    rc = parsec_context_start(parsec);
    PARSEC_CHECK_ERROR(rc, "parsec_context_start");
    rc = parsec_context_wait(parsec);
    PARSEC_CHECK_ERROR(rc, "parsec_context_wait");

    parsec_matrix_adt_destruct_free_type(&tp->arenas_datatypes[PARSEC_data_overhead_ptg_DEFAULT_ADT_IDX]);
    parsec_matrix_adt_destruct_free_type(&tp->arenas_datatypes[PARSEC_data_overhead_ptg_OTHER_ADT_IDX]);
    parsec_taskpool_free(&tp->super);
}

static __attribute__((noinline)) void
run_dtd(parsec_context_t *parsec, parsec_tiled_matrix_t *dcA, const char *pattern,
        int size, int nb_readers)
{
    parsec_data_collection_t *A = &dcA->super;
    parsec_taskpool_t *dtd_tp = parsec_dtd_taskpool_new();
    parsec_arena_datatype_t *adt;
    int rc, step, reader, key;

    adt = parsec_matrix_adt_new_rect(parsec_datatype_double_complex_t,
                                     TILE_ELEMENTS, 1, TILE_ELEMENTS);
    parsec_dtd_attach_arena_datatype(parsec, adt, &TILE_FULL);
    parsec_data_collection_set_key(A, "A");
    parsec_dtd_data_collection_init(A);

    rc = parsec_context_add_taskpool(parsec, dtd_tp);
    PARSEC_CHECK_ERROR(rc, "parsec_context_add_taskpool");
    rc = parsec_context_start(parsec);
    PARSEC_CHECK_ERROR(rc, "parsec_context_start");

    key = A->data_key(A, 0, 0);
    if( 0 != strcmp(pattern, "dtd-fan") ) nb_readers = 0;
    for( step = 0; step < size; step++ ) {
        parsec_dtd_insert_task(dtd_tp, empty_body, 0, PARSEC_DEV_CPU, "writer",
                               PASSED_BY_REF, PARSEC_DTD_TILE_OF_KEY(A, key),
                               PARSEC_INOUT | TILE_FULL | PARSEC_AFFINITY,
                               PARSEC_DTD_ARG_END);
        for( reader = 0; reader < nb_readers; reader++ ) {
            parsec_dtd_insert_task(dtd_tp, empty_body, 0, PARSEC_DEV_CPU, "reader",
                                   PASSED_BY_REF, PARSEC_DTD_TILE_OF_KEY(A, key),
                                   PARSEC_INPUT | TILE_FULL | PARSEC_AFFINITY,
                                   PARSEC_DTD_ARG_END);
        }
    }

    parsec_dtd_data_flush_all(dtd_tp, A);
    rc = parsec_taskpool_wait(dtd_tp);
    PARSEC_CHECK_ERROR(rc, "parsec_taskpool_wait");
    rc = parsec_context_wait(parsec);
    PARSEC_CHECK_ERROR(rc, "parsec_context_wait");

    parsec_taskpool_free(dtd_tp);
    parsec_dtd_data_collection_fini(A);
    parsec_dtd_free_arena_datatype(parsec, TILE_FULL);
}

int
main(int argc, char *argv[])
{
    parsec_context_t *parsec;
    parsec_tiled_matrix_t *dcA;
    const char *pattern;
    int size, nb_readers, rank, world, rc;

    if( argc < 3 ) {
        fprintf(stderr, "usage: %s chain|pipe|fan|convert|dtd-chain|dtd-fan <size> [readers]\n", argv[0]);
        return EXIT_FAILURE;
    }
    pattern = argv[1];
    size = atoi(argv[2]);
    nb_readers = (argc > 3) ? atoi(argv[3]) : 4;

    /* One thread: idle workers looking for work would add noise to the counts */
    rc = parsec_tests_context_init(1, PARSEC_TEST_THREAD_SERIALIZED, &argc, &argv,
                                   &parsec, &rank, &world);
    PARSEC_CHECK_ERROR(rc, "parsec_tests_context_init");

    dcA = create_and_distribute_data(rank, world, TILE_ELEMENTS, 1);

    if( 0 == strncmp(pattern, "dtd-", 4) ) {
        run_dtd(parsec, dcA, pattern, size, nb_readers);
    } else {
        run_ptg(parsec, dcA, pattern, size, nb_readers);
    }

    free_data(dcA);
    rc = parsec_tests_context_fini(&parsec);
    PARSEC_CHECK_ERROR(rc, "parsec_tests_context_fini");

    return EXIT_SUCCESS;
}
