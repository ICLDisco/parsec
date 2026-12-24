/*
 * Copyright (c) 2026      NVIDIA Corporation.  All rights reserved.
 */

/**
 * A DTD task that reads, on one GPU, what a task on another GPU wrote.
 *
 * Five small arrays, four GPU tasks. The first flow of a task is read and
 * written, the other two are only read:
 *
 *   T1: out=1 in_a=3 in_b=4      T2: out=3 in_a=0 in_b=4
 *   T3: out=2 in_a=1 in_b=4      T4: out=2 in_a=0 in_b=3
 *
 * Every array starts at version 0, set by a task on the host. A task records
 * the versions it sees on the device, and stores one more in its output. T4 must see the version of
 * array 3 that T2 wrote, wherever T2 and T4 happened to run. No flow asks for
 * its data to be pushed out to the host: the successors of a GPU task read the
 * copy that task wrote, wherever it is.
 */

#include "parsec/runtime.h"
#include "tests/tests_data.h"
#include "parsec/mca/device/device.h"
#include "parsec/interfaces/dtd/insert_function.h"
#include "parsec/utils/debug.h"

#include <stdio.h>
#include <stdlib.h>
#include <string.h>

#if defined(PARSEC_HAVE_MPI)
#include <mpi.h>
#endif  /* defined(PARSEC_HAVE_MPI) */

#if defined(PARSEC_HAVE_DEV_CUDA_SUPPORT)
#include <cuda_runtime.h>
#include "parsec/mca/device/device_gpu.h"
#include "parsec/mca/device/cuda/device_cuda.h"
#endif  /* defined(PARSEC_HAVE_DEV_CUDA_SUPPORT) */

#define NB_ARRAYS 5
#define NB_TASKS  4
#define ARRAY_LEN 8

static int TILE_FULL;

/* What a task saw on the device, and where it was running. */
typedef struct {
    double out, in_a, in_b;
    int    device;
} observation_t;

static observation_t observed[NB_TASKS];

static int init_on_host(parsec_execution_stream_t *es, parsec_task_t *this_task,
                        parsec_body_args_t *args)
{
    double *host_array;
    (void)es; (void)args;
    parsec_dtd_unpack_args(this_task, &host_array);
    for( int elem = 0; elem < ARRAY_LEN; elem++ ) host_array[elem] = 0;
    return PARSEC_HOOK_RETURN_DONE;
}

#if defined(PARSEC_HAVE_DEV_CUDA_SUPPORT)
static int step_on_cuda(parsec_execution_stream_t *es, parsec_task_t *this_task,
                        parsec_body_args_t *args)
{
    parsec_device_gpu_module_t *gpu_device = args->gpu.device;
    (void)es;
    int task_index;
    void *host_out, *host_in_a, *host_in_b;
    double staging[ARRAY_LEN];

    parsec_dtd_unpack_args(this_task, &task_index, &host_out, &host_in_a, &host_in_b);
    double *dev_out  = parsec_dtd_get_dev_ptr(this_task, 0);
    double *dev_in_a = parsec_dtd_get_dev_ptr(this_task, 1);
    double *dev_in_b = parsec_dtd_get_dev_ptr(this_task, 2);

    cudaMemcpy(&observed[task_index].in_a, dev_in_a, sizeof(double), cudaMemcpyDeviceToHost);
    cudaMemcpy(&observed[task_index].in_b, dev_in_b, sizeof(double), cudaMemcpyDeviceToHost);
    cudaMemcpy(staging, dev_out, ARRAY_LEN * sizeof(double), cudaMemcpyDeviceToHost);
    observed[task_index].out = staging[0];
    observed[task_index].device = ((parsec_device_cuda_module_t*)gpu_device)->cuda_index;

    for( int elem = 0; elem < ARRAY_LEN; elem++ ) staging[elem] += 1;
    cudaMemcpy(dev_out, staging, ARRAY_LEN * sizeof(double), cudaMemcpyHostToDevice);
    return PARSEC_HOOK_RETURN_DONE;
}
#endif  /* defined(PARSEC_HAVE_DEV_CUDA_SUPPORT) */

int main(int argc, char **argv)
{
    int rank = 0, provided, nb_gpus = 0, nb_trials = 400;
    long nb_wrong = 0, nb_trials_on_both = 0;
    parsec_context_t *parsec;

#if defined(PARSEC_HAVE_MPI)
    MPI_Init_thread(&argc, &argv, MPI_THREAD_SERIALIZED, &provided);
    MPI_Comm_rank(MPI_COMM_WORLD, &rank);
#endif  /* defined(PARSEC_HAVE_MPI) */
    (void)provided;

    parsec = parsec_init(-1, &argc, &argv);
    if( NULL == parsec ) exit(-1);
    /* -- -n <trials>: after the options of the runtime, which would not know it. */
    for( int arg_index = 1; arg_index + 1 < argc; arg_index++ ) {
        if( 0 == strcmp(argv[arg_index], "-n") ) nb_trials = atoi(argv[arg_index + 1]);
    }

    for( unsigned int dev_index = 0; dev_index < parsec_nb_devices; dev_index++ ) {
        if( PARSEC_DEV_CUDA == parsec_mca_device_get(dev_index)->type ) nb_gpus++;
    }
    if( nb_gpus < 2 ) {
        if( 0 == rank ) {
            fprintf(stderr, "Warning: test disabled because it needs two CUDA devices, and this run has %d\n", nb_gpus);
        }
        parsec_fini(&parsec);
#if defined(PARSEC_HAVE_MPI)
        MPI_Finalize();
#endif  /* defined(PARSEC_HAVE_MPI) */
        /* A skip, not a pass: nothing was exercised (see SKIP_RETURN_CODE in tests/CMakeLists.txt). */
        return -PARSEC_ERR_DEVICE;
    }

#if defined(PARSEC_HAVE_DEV_CUDA_SUPPORT)
    /* The flows each task touches: output, then the two it reads. */
    const int program[NB_TASKS][3] = { {1, 3, 4}, {3, 0, 4}, {2, 1, 4}, {2, 0, 3} };
    observation_t expected[NB_TASKS];
    double version[NB_ARRAYS] = {0};

    for( int task_index = 0; task_index < NB_TASKS; task_index++ ) {
        expected[task_index].out  = version[program[task_index][0]];
        expected[task_index].in_a = version[program[task_index][1]];
        expected[task_index].in_b = version[program[task_index][2]];
        version[program[task_index][0]] += 1;
    }

    parsec_arena_datatype_t *array_adt = parsec_matrix_adt_new_rect(parsec_datatype_double_t, ARRAY_LEN, 1, ARRAY_LEN);
    parsec_dtd_attach_arena_datatype(parsec, array_adt, &TILE_FULL);

    for( int trial = 0; trial < nb_trials; trial++ ) {
        parsec_dtd_tile_t *tiles[NB_ARRAYS];
        int ran_on_both = 0;

        parsec_taskpool_t *dtd_tp = parsec_dtd_taskpool_new();
        parsec_context_add_taskpool(parsec, dtd_tp);
        parsec_context_start(parsec);

        parsec_task_class_t *init_tc = parsec_dtd_create_task_class(dtd_tp, "init",
                PASSED_BY_REF, PARSEC_OUTPUT | TILE_FULL | PARSEC_AFFINITY,
                PARSEC_DTD_ARG_END);
        parsec_dtd_task_class_add_chore(dtd_tp, init_tc, PARSEC_DEV_CPU, init_on_host);
        parsec_task_class_t *step_tc = parsec_dtd_create_task_class(dtd_tp, "step",
                sizeof(int), PARSEC_VALUE,
                PASSED_BY_REF, PARSEC_INOUT | TILE_FULL | PARSEC_AFFINITY,
                PASSED_BY_REF, PARSEC_INPUT | TILE_FULL,
                PASSED_BY_REF, PARSEC_INPUT | TILE_FULL,
                PARSEC_DTD_ARG_END);
        parsec_dtd_task_class_add_chore(dtd_tp, step_tc, PARSEC_DEV_CUDA, step_on_cuda);

        for( int array_index = 0; array_index < NB_ARRAYS; array_index++ ) {
            tiles[array_index] = parsec_dtd_tile_new(dtd_tp, 0);
            parsec_dtd_insert_task_with_task_class(dtd_tp, init_tc, 0, PARSEC_DEV_CPU,
                    PARSEC_DTD_EMPTY_FLAG, tiles[array_index],
                    PARSEC_DTD_ARG_END);
        }
        for( int task_index = 0; task_index < NB_TASKS; task_index++ ) {
            parsec_dtd_insert_task_with_task_class(dtd_tp, step_tc, 0, PARSEC_DEV_CUDA,
                    PARSEC_DTD_EMPTY_FLAG, &task_index,
                    PARSEC_DTD_EMPTY_FLAG, tiles[program[task_index][0]],
                    PARSEC_DTD_EMPTY_FLAG, tiles[program[task_index][1]],
                    PARSEC_DTD_EMPTY_FLAG, tiles[program[task_index][2]],
                    PARSEC_DTD_ARG_END);
        }
        for( int array_index = 0; array_index < NB_ARRAYS; array_index++ ) {
            parsec_dtd_data_flush(dtd_tp, tiles[array_index]);
        }
        parsec_taskpool_wait(dtd_tp);
        parsec_context_wait(parsec);
        parsec_dtd_task_class_release(dtd_tp, init_tc);
        parsec_dtd_task_class_release(dtd_tp, step_tc);
        parsec_taskpool_free(dtd_tp);

        for( int task_index = 1; task_index < NB_TASKS; task_index++ ) {
            if( observed[task_index].device != observed[0].device ) ran_on_both = 1;
        }
        nb_trials_on_both += ran_on_both;
        for( int task_index = 0; task_index < NB_TASKS; task_index++ ) {
            if( observed[task_index].out  != expected[task_index].out  ||
                observed[task_index].in_a != expected[task_index].in_a ||
                observed[task_index].in_b != expected[task_index].in_b ) {
                if( nb_wrong < 4 ) {
                    printf("trial %d: T%d on GPU %d saw (out,in_a,in_b) = (%g,%g,%g), expected (%g,%g,%g); "
                           "devices of T1..T4: %d %d %d %d\n",
                           trial, task_index + 1, observed[task_index].device,
                           observed[task_index].out, observed[task_index].in_a, observed[task_index].in_b,
                           expected[task_index].out, expected[task_index].in_a, expected[task_index].in_b,
                           observed[0].device, observed[1].device, observed[2].device, observed[3].device);
                }
                nb_wrong++;
            }
        }
    }
    parsec_dtd_free_arena_datatype(parsec, TILE_FULL);
    printf("%ld wrong observations in %d trials (%ld trials used more than one GPU)\n",
           nb_wrong, nb_trials, nb_trials_on_both);
#endif  /* defined(PARSEC_HAVE_DEV_CUDA_SUPPORT) */

    parsec_fini(&parsec);
#if defined(PARSEC_HAVE_MPI)
    MPI_Finalize();
#endif  /* defined(PARSEC_HAVE_MPI) */
    return (0 == nb_wrong) ? EXIT_SUCCESS : EXIT_FAILURE;
}
