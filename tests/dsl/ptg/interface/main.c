/*
 * Copyright (c) 2026      NVIDIA Corporation.  All rights reserved.
 *
 * One CPU kernel per interface, written against the interface only, serves
 * the task classes of iface_a.jdf and of iface_b.jdf that implement it.
 */

#include "parsec/parsec_config.h"
#include "parsec/parsec_internal.h"
#include "parsec/data_dist/matrix/two_dim_rectangle_cyclic.h"
#include "tests/tests_runtime.h"
#include "tests/tests_data.h"

#include "iface_a.h"
#include "iface_b.h"

#include <stdio.h>
#include <stdlib.h>

static parsec_hook_return_t fill_cpu(parsec_execution_stream_t *es, parsec_task_exec_t *exec)
{
    PARSEC_FILL_ARGS(exec);
    double *y = (double *)Y;

    (void)es;
    /* m is the row of the tile of the task, whatever its name in the class */
    if( m != (int)_f_Y->original->key ||
        _f_Y != exec->task->data[PARSEC_FILL_FLOW_Y].data_out ) {
        return PARSEC_HOOK_RETURN_ERROR;
    }
    for( int i = 0; i < V->n; i++ )
        y[i] = V->value;
    parsec_atomic_fetch_inc_int32(V->ncalls);
    return PARSEC_HOOK_RETURN_DONE;
}

static parsec_hook_return_t axpy_cpu(parsec_execution_stream_t *es, parsec_task_exec_t *exec)
{
    PARSEC_AXPY_ARGS(exec);
    const double *x = (const double *)X;
    double *y = (double *)Y;

    (void)es;
    /* m the row of the tiles and k the step, the flows Y then X, whatever
     * the names and the order in the class */
    if( m != (int)_f_X->original->key || k < 0 || k >= V->nb_steps ||
        _f_Y != exec->task->data[PARSEC_AXPY_FLOW_Y].data_out ||
        _f_X != exec->task->data[PARSEC_AXPY_FLOW_X].data_out ) {
        return PARSEC_HOOK_RETURN_ERROR;
    }
    for( int i = 0; i < V->n; i++ )
        y[i] += V->alpha * x[i];
    parsec_atomic_fetch_inc_int32(V->ncalls);
    return PARSEC_HOOK_RETURN_DONE;
}

static void matrix_init(parsec_context_t *parsec, parsec_matrix_block_cyclic_t *desc,
                        const char *key, int M, int MB, int NB)
{
    size_t bytes;

    parsec_matrix_block_cyclic_init(desc, PARSEC_MATRIX_DOUBLE, PARSEC_MATRIX_TILE,
                                    parsec->my_rank, MB, NB, M, NB, 0, 0,
                                    M, NB, 1, 1, 1, 1, 0, 0);
    bytes = test_tile_storage_bytes(desc);
    desc->mat = parsec_data_allocate(bytes);
    for( size_t i = 0; i < bytes / sizeof(double); i++ )
        ((double *)desc->mat)[i] = (double)(i % 17);
    parsec_data_collection_set_key((parsec_data_collection_t *)desc, (char *)key);
    (void)key;
}

static void matrix_fini(parsec_matrix_block_cyclic_t *desc)
{
    parsec_data_free(desc->mat);
    parsec_tiled_matrix_destroy((parsec_tiled_matrix_t *)desc);
}

static int run_tp(parsec_context_t *parsec, parsec_taskpool_t *tp, const char *fill, const char *axpy)
{
    int rc;

    rc = parsec_taskpool_add_incarnation(tp, fill, PARSEC_DEV_CPU, NULL, fill_cpu, NULL, NULL);
    PARSEC_CHECK_ERROR(rc, "parsec_taskpool_add_incarnation");
    rc = parsec_taskpool_add_incarnation(tp, axpy, PARSEC_DEV_CPU, NULL, axpy_cpu, NULL, NULL);
    PARSEC_CHECK_ERROR(rc, "parsec_taskpool_add_incarnation");
    rc = parsec_context_add_taskpool(parsec, tp);
    PARSEC_CHECK_ERROR(rc, "parsec_context_add_taskpool");
    rc = parsec_context_start(parsec);
    PARSEC_CHECK_ERROR(rc, "parsec_context_start");
    rc = parsec_context_wait(parsec);
    PARSEC_CHECK_ERROR(rc, "parsec_context_wait");
    parsec_taskpool_free(tp);
    return 0;
}

/* Y = fill + scale * X, where X keeps its initial values */
static int check(const char *name, parsec_matrix_block_cyclic_t *descX, parsec_matrix_block_cyclic_t *descY,
                 double fill, double scale, const int *ncalls, int nb_fill, int nb_axpy)
{
    size_t nb = test_tile_storage_bytes(descY) / sizeof(double);
    int errors = 0;

    for( size_t i = 0; i < nb; i++ ) {
        double expected = fill + scale * ((double *)descX->mat)[i];
        if( ((double *)descY->mat)[i] != expected ) errors++;
    }
    if( ncalls[0] != nb_fill || ncalls[1] != nb_axpy ) errors++;
    printf("%s: %d FILL and %d AXPY tasks (expected %d and %d), %d wrong elements\n",
           name, ncalls[0], ncalls[1], nb_fill, nb_axpy, errors);
    return errors;
}

int main(int argc, char *argv[])
{
    parsec_context_t *parsec = NULL;
    parsec_matrix_block_cyclic_t descX, descY;
    int size = 1, errors = 0, rc;
    int M = 64, MB = 8, NB = 4, KT = 5;
    int ncalls_a[2] = {0, 0}, ncalls_b[2] = {0, 0};
    double scale_a = 0.0;

    rc = parsec_tests_context_init(-1, PARSEC_TEST_THREAD_SERIALIZED,
                                   &argc, &argv, &parsec, NULL, &size);
    PARSEC_CHECK_ERROR(rc, "parsec_tests_context_init");

    matrix_init(parsec, &descX, "descX", M, MB, NB);
    matrix_init(parsec, &descY, "descY", M, MB, NB);
    rc = run_tp(parsec, &parsec_iface_a_new((parsec_tiled_matrix_t *)&descX, (parsec_tiled_matrix_t *)&descY,
                                            KT, ncalls_a)->super, "fill_a", "axpy_a");
    PARSEC_CHECK_ERROR(rc, "iface_a");
    for( int k = 0; k < KT; k++ ) scale_a += 0.5 * (k + 1);
    errors += check("iface_a", &descX, &descY, 1.0, scale_a, ncalls_a, M / MB, (M / MB) * KT);

    rc = run_tp(parsec, &parsec_iface_b_new((parsec_tiled_matrix_t *)&descX, (parsec_tiled_matrix_t *)&descY,
                                            KT, ncalls_b)->super, "b_fill", "b_axpy");
    PARSEC_CHECK_ERROR(rc, "iface_b");
    errors += check("iface_b", &descX, &descY, 2.0, -(double)KT, ncalls_b, M / MB, (M / MB) * KT);

    matrix_fini(&descX);
    matrix_fini(&descY);
    printf("%s\n", (0 == errors) ? "TEST PASSED" : "TEST FAILED");
    rc = parsec_tests_context_fini(&parsec);
    PARSEC_CHECK_ERROR(rc, "parsec_tests_context_fini");
    return (0 == errors) ? EXIT_SUCCESS : EXIT_FAILURE;
}
