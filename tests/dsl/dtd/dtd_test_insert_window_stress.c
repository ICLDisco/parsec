/*
 * Copyright (c) 2026      The University of Tennessee and The University
 *                         of Tennessee Research Foundation.  All rights
 *                         reserved.
 */

/*
 * Tasks that insert tasks, from every worker at once, under a small insertion
 * window and threshold, so that inserting threads keep entering
 * parsec_execute_and_come_back() inside task bodies. The main thread inserts
 * the roots; each root inserts a chain of children on a tile of its own. Each
 * child checks that it runs in insertion order on its tile. The test fails on
 * an ordering error, a wrong final count, or a stall (ctest timeout).
 *
 *   dtd_test_insert_window_stress [-r roots] [-c children] [-w window] [-t threshold]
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

static int TILE_FULL;
static int nb_children = 512;
static volatile int32_t order_errors = 0;
static volatile int32_t children_done = 0;

static int
child( parsec_execution_stream_t *es, parsec_task_exec_t *exec)
{
    parsec_task_t *this_task = exec->task;
    int *data, idx;
    (void)es;

    parsec_dtd_unpack_args(this_task, &data, &idx);
    if( *data != idx ) {
        (void)parsec_atomic_fetch_inc_int32(&order_errors);
    }
    *data += 1;
    (void)parsec_atomic_fetch_inc_int32(&children_done);
    return PARSEC_HOOK_RETURN_DONE;
}

static int
root( parsec_execution_stream_t *es, parsec_task_exec_t *exec)
{
    parsec_task_t *this_task = exec->task;
    parsec_taskpool_t *tp = this_task->taskpool;
    parsec_dtd_tile_t *tile;
    int i;
    (void)es;

    /* The root does not access the tile: its children must not wait for it,
     * since it may wait for them in parsec_execute_and_come_back(). */
    parsec_dtd_unpack_args(this_task, &tile);
    for( i = 0; i < nb_children; i++ ) {
        parsec_dtd_insert_task(tp, child, 0, PARSEC_DEV_CPU, "child",
                               PASSED_BY_REF, tile, PARSEC_INOUT | TILE_FULL,
                               sizeof(int), &i, PARSEC_VALUE,
                               PARSEC_DTD_ARG_END);
    }
    return PARSEC_HOOK_RETURN_DONE;
}

int main(int argc, char **argv)
{
    parsec_context_t *parsec;
    parsec_tiled_matrix_t *dcA;
    parsec_data_collection_t *A;
    parsec_arena_datatype_t *adt;
    int rank, world, rc, i, j, errors = 0;
    int nb_roots = 64, window = 4, threshold = 16;

    /* Take our options out of argv before parsec_init() parses it: its parser
     * stops at the first option it does not know, and would then ignore a
     * --mca given after ours. */
    for( i = j = 1; i < argc; i++ ) {
        if( i + 1 < argc ) {
            if(      0 == strcmp(argv[i], "-r") ) { nb_roots    = atoi(argv[++i]); continue; }
            else if( 0 == strcmp(argv[i], "-c") ) { nb_children = atoi(argv[++i]); continue; }
            else if( 0 == strcmp(argv[i], "-w") ) { window      = atoi(argv[++i]); continue; }
            else if( 0 == strcmp(argv[i], "-t") ) { threshold   = atoi(argv[++i]); continue; }
        }
        argv[j++] = argv[i];
    }
    argc = j;
    argv[argc] = NULL;

    rc = parsec_tests_context_init(-1, PARSEC_TEST_THREAD_SERIALIZED,
                                   &argc, &argv, &parsec, &rank, &world);
    PARSEC_CHECK_ERROR(rc, "parsec_tests_context_init");
    if( 1 != world ) {
        /* tasks inserted by tasks exist only on their own rank */
        if( 0 == rank ) fprintf(stderr, "this test runs on one rank\n");
        parsec_tests_context_fini(&parsec);
        return 0;
    }

    parsec_taskpool_t *dtd_tp = parsec_dtd_taskpool_new();
    parsec_dtd_window_size = window;
    parsec_dtd_threshold_size = threshold;

    adt = parsec_matrix_adt_new_rect(parsec_datatype_int32_t, 1, 1, 1);
    parsec_dtd_attach_arena_datatype(parsec, adt, &TILE_FULL);

    dcA = create_and_distribute_data(rank, world, 1, nb_roots);
    memset(((parsec_matrix_block_cyclic_t *)dcA)->mat, 0,
           (size_t)dcA->nb_local_tiles * (size_t)dcA->bsiz *
           (size_t)parsec_datadist_getsizeoftype(dcA->mtype));
    parsec_data_collection_set_key((parsec_data_collection_t *)dcA, "A");
    A = (parsec_data_collection_t *)dcA;
    parsec_dtd_data_collection_init(A);

    rc = parsec_context_add_taskpool(parsec, dtd_tp);
    PARSEC_CHECK_ERROR(rc, "parsec_context_add_taskpool");
    rc = parsec_context_start(parsec);
    PARSEC_CHECK_ERROR(rc, "parsec_context_start");

    for( i = 0; i < nb_roots; i++ ) {
        parsec_dtd_tile_t *tile = PARSEC_DTD_TILE_OF_KEY(A, A->data_key(A, i, 0));
        parsec_dtd_insert_task(dtd_tp, root, 0, PARSEC_DEV_CPU, "root",
                               sizeof(parsec_dtd_tile_t *), &tile, PARSEC_VALUE,
                               PARSEC_DTD_ARG_END);
    }

    rc = parsec_taskpool_wait(dtd_tp);
    PARSEC_CHECK_ERROR(rc, "parsec_taskpool_wait");

    parsec_dtd_data_flush_all(dtd_tp, A);
    rc = parsec_taskpool_wait(dtd_tp);
    PARSEC_CHECK_ERROR(rc, "parsec_taskpool_wait");
    rc = parsec_context_wait(parsec);
    PARSEC_CHECK_ERROR(rc, "parsec_context_wait");

    for( i = 0; i < nb_roots; i++ ) {
        parsec_data_t *d = A->data_of_key(A, A->data_key(A, i, 0));
        int v = *(int *)parsec_data_copy_get_ptr(parsec_data_get_copy(d, 0));
        if( v != nb_children ) {
            if( errors < 10 )
                fprintf(stderr, "tile %d: %d children ran, expected %d\n", i, v, nb_children);
            errors++;
        }
    }
    if( order_errors > 0 ) {
        fprintf(stderr, "%d children ran out of insertion order\n", (int)order_errors);
        errors++;
    }
    if( children_done != nb_roots * nb_children ) {
        fprintf(stderr, "%d children ran, expected %d\n", (int)children_done, nb_roots * nb_children);
        errors++;
    }
    if( 0 == errors )
        printf("insert_window_stress: %d roots x %d children, window %d, threshold %d: passed\n",
               nb_roots, nb_children, window, threshold);

    parsec_taskpool_free(dtd_tp);
    parsec_dtd_data_collection_fini(A);
    free_data(dcA);
    parsec_dtd_free_arena_datatype(parsec, TILE_FULL);
    parsec_tests_context_fini(&parsec);
    return 0 == errors ? EXIT_SUCCESS : EXIT_FAILURE;
}
