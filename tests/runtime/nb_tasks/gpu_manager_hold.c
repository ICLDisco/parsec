/*
 * Copyright (c) 2026      NVIDIA Corporation.  All rights reserved.
 */

/**
 * A stream that manages a GPU completes the tasks of that GPU without going
 * back to its scheduling loop, for as long as the GPU has work. It must not
 * hold back task-count decrements meanwhile (see parsec/scheduling.h): a
 * taskpool whose last GPU task it completes would otherwise not end until the
 * manager leaves, which another taskpool's GPU work can postpone indefinitely.
 *
 * Taskpool B has one GPU task, whose kernel spins until the host lets it go (or
 * gives up after a timeout). Once it spins, taskpool A gets one GPU task, and
 * the main thread waits for A. The manager completes A's task while B's kernel
 * keeps it managing: A must end while B's kernel still spins.
 *
 * The manager picks the CUDA stream of a task in turn as it loops, so A's task
 * may land on the stream B's kernel occupies, behind it. Such an attempt shows
 * nothing: A's body then lets B's kernel go, and the test tries again with new
 * taskpools, until A's task runs on another stream.
 */
#include "parsec/runtime.h"

#include <stdlib.h>
#include <stdio.h>
#include <string.h>
#include <time.h>
#include <unistd.h>
#include <cuda_runtime.h>

#include "tests/tests_data.h"
#include "tests/tests_runtime.h"
#include "parsec/interfaces/dtd/insert_function_internal.h"
#include "parsec/mca/device/cuda/device_cuda.h"

#define TILE_SIZE_IN_INT32 32
#define SPIN_TIMEOUT_NS    (10LL * 1000 * 1000 * 1000)
#define MAX_ATTEMPTS       20

extern void gpu_manager_hold_spin(int32_t *state, long long timeout_ns, void *stream);

static int TILE_FULL;
static volatile int32_t *vstate;       /* see gpu_manager_hold_kernels.cu */
static void *volatile spin_stream;     /* the CUDA stream B's kernel runs on */
static volatile int same_stream;       /* A's task ran on that stream too */

static double now(void)
{
    struct timespec t;
    clock_gettime(CLOCK_MONOTONIC, &t);
    return t.tv_sec + 1e-9 * t.tv_nsec;
}

/* B's task: start the spinning kernel and return, without waiting for it */
static int
spin_body(parsec_execution_stream_t *es, parsec_task_t *this_task,
          parsec_body_args_t *args)
{
    parsec_gpu_exec_stream_t *gpu_stream = args->gpu.stream;
    (void)es;
    parsec_cuda_exec_stream_t *cuda_stream = (parsec_cuda_exec_stream_t *)gpu_stream;
    void *dev_data;
    int32_t *state;
    long long timeout_ns;

    parsec_dtd_unpack_args(this_task, &dev_data, &state, &timeout_ns);
    spin_stream = cuda_stream->cuda_stream;
    gpu_manager_hold_spin(state, timeout_ns, cuda_stream->cuda_stream);
    return PARSEC_HOOK_RETURN_DONE;
}

/* A's task: nothing to run on the device. Behind B's kernel on the same
 * stream, it could not end before B's kernel does: let B's kernel go. */
static int
quick_body(parsec_execution_stream_t *es, parsec_task_t *this_task,
           parsec_body_args_t *args)
{
    parsec_gpu_exec_stream_t *gpu_stream = args->gpu.stream;
    (void)es; (void)this_task;
    if( ((parsec_cuda_exec_stream_t *)gpu_stream)->cuda_stream == spin_stream ) {
        same_stream = 1;
        vstate[1] = 1;
    }
    return PARSEC_HOOK_RETURN_DONE;
}

/* One attempt: returns 1 if A ended while B's kernel still spun, 0 if not,
 * -1 if A's task ran behind B's kernel and the attempt shows nothing. */
static int attempt(parsec_context_t *parsec, int rank, int world, int32_t *state_dev, int *errors)
{
    int rc;
    vstate[0] = vstate[1] = vstate[2] = 0;
    spin_stream = NULL;
    same_stream = 0;

    parsec_arena_datatype_t *adt = parsec_matrix_adt_new_rect(parsec_datatype_int32_t,
                                                              TILE_SIZE_IN_INT32, 1, TILE_SIZE_IN_INT32);
    parsec_dtd_attach_arena_datatype(parsec, adt, &TILE_FULL);
    parsec_tiled_matrix_t *dcA = create_and_distribute_data(rank, world, 8, 1);
    parsec_tiled_matrix_t *dcB = create_and_distribute_data(rank, world, 8, 1);
    parsec_data_collection_set_key((parsec_data_collection_t *)dcA, "A");
    parsec_data_collection_set_key((parsec_data_collection_t *)dcB, "B");
    parsec_dtd_data_collection_init((parsec_data_collection_t *)dcA);
    parsec_dtd_data_collection_init((parsec_data_collection_t *)dcB);

    parsec_taskpool_t *tpA = parsec_dtd_taskpool_new();
    parsec_taskpool_t *tpB = parsec_dtd_taskpool_new();
    rc = parsec_context_add_taskpool(parsec, tpB);
    PARSEC_CHECK_ERROR(rc, "parsec_context_add_taskpool(B)");
    rc = parsec_context_add_taskpool(parsec, tpA);
    PARSEC_CHECK_ERROR(rc, "parsec_context_add_taskpool(A)");
    rc = parsec_context_start(parsec);
    PARSEC_CHECK_ERROR(rc, "parsec_context_start");

    parsec_task_class_t *spin_tc = parsec_dtd_create_task_class(tpB, "spin",
                                                                PASSED_BY_REF, PARSEC_INOUT | TILE_FULL,
                                                                sizeof(int32_t *), PARSEC_VALUE,
                                                                sizeof(long long), PARSEC_VALUE,
                                                                PARSEC_DTD_ARG_END);
    parsec_dtd_task_class_add_chore(tpB, spin_tc, PARSEC_DEV_CUDA, spin_body);
    parsec_task_class_t *quick_tc = parsec_dtd_create_task_class(tpA, "quick",
                                                                 PASSED_BY_REF, PARSEC_INOUT | TILE_FULL,
                                                                 PARSEC_DTD_ARG_END);
    parsec_dtd_task_class_add_chore(tpA, quick_tc, PARSEC_DEV_CUDA, quick_body);

    long long timeout_ns = SPIN_TIMEOUT_NS;
    parsec_dtd_insert_task_with_task_class(tpB, spin_tc, 0, PARSEC_DEV_CUDA,
                                           PARSEC_AFFINITY, PARSEC_DTD_TILE_OF_KEY((parsec_data_collection_t *)dcB, 0),
                                           PARSEC_DTD_EMPTY_FLAG, &state_dev,
                                           PARSEC_DTD_EMPTY_FLAG, &timeout_ns,
                                           PARSEC_DTD_ARG_END);
    double t0 = now();
    while( 0 == vstate[0] && now() - t0 < 30.0 ) usleep(1000);
    if( 0 == vstate[0] ) {
        fprintf(stderr, "B's kernel did not start within 30 s\n");
        (*errors)++;
    }

    /* B's kernel keeps the manager managing: now A's task goes to the same GPU */
    parsec_dtd_insert_task_with_task_class(tpA, quick_tc, 0, PARSEC_DEV_CUDA,
                                           PARSEC_AFFINITY, PARSEC_DTD_TILE_OF_KEY((parsec_data_collection_t *)dcA, 0),
                                           PARSEC_DTD_ARG_END);
    parsec_dtd_data_flush_all(tpA, (parsec_data_collection_t *)dcA);
    double t1 = now();
    rc = parsec_taskpool_wait(tpA);
    PARSEC_CHECK_ERROR(rc, "parsec_taskpool_wait(A)");
    double t2 = now();
    int outcome_when_a_ended = vstate[2];

    vstate[1] = 1;  /* let B's kernel finish */
    parsec_dtd_data_flush_all(tpB, (parsec_data_collection_t *)dcB);
    rc = parsec_taskpool_wait(tpB);
    PARSEC_CHECK_ERROR(rc, "parsec_taskpool_wait(B)");
    rc = parsec_context_wait(parsec);
    PARSEC_CHECK_ERROR(rc, "parsec_context_wait");

    int result;
    if( same_stream ) {
        printf("gpu_manager_hold: A's task ran behind B's kernel on the same stream, trying again\n");
        result = -1;
    } else {
        printf("gpu_manager_hold: A ended %.3f s after its task was inserted; B's kernel %s then, and %s\n",
               t2 - t1, 0 == outcome_when_a_ended ? "still spun" : "had given up",
               1 == vstate[2] ? "was let go by the host" : (2 == vstate[2] ? "gave up after its timeout" : "never finished"));
        result = (0 == outcome_when_a_ended);
        if( !result )
            fprintf(stderr, "A ended only after B's kernel gave up: the GPU manager held A's task-count decrement "
                            "for as long as it kept managing\n");
        if( 1 != vstate[2] ) {
            fprintf(stderr, "B's kernel outcome %d, expected 1 (let go by the host)\n", vstate[2]);
            (*errors)++;
        }
    }

    parsec_dtd_task_class_release(tpB, spin_tc);
    parsec_dtd_task_class_release(tpA, quick_tc);
    parsec_dtd_data_collection_fini((parsec_data_collection_t *)dcA);
    parsec_dtd_data_collection_fini((parsec_data_collection_t *)dcB);
    free_data(dcA);
    free_data(dcB);
    parsec_dtd_free_arena_datatype(parsec, TILE_FULL);
    parsec_taskpool_free(tpA);
    parsec_taskpool_free(tpB);
    return result;
}

int main(int argc, char *argv[])
{
    parsec_context_t *parsec;
    int rank, world, rc, require_gpu = 0, errors = 0;

    for( int i = 1; i < argc; i++ ) {
        if( 0 != strcmp(argv[i], "--require-gpu") ) continue;
        require_gpu = 1;
        for( int j = i; j < argc; j++ ) argv[j] = argv[j+1];
        argc--;
        break;
    }

    /* the main thread and two workers: one becomes the manager, the other
     * (or the main thread) hands it A's task */
    rc = parsec_tests_context_init(3, PARSEC_TEST_THREAD_SERIALIZED, &argc, &argv, &parsec, &rank, &world);
    PARSEC_CHECK_ERROR(rc, "parsec_tests_context_init");

    int nb_gpus = 0;
    for( unsigned int i = 0; i < parsec_nb_devices; i++ ) {
        if( parsec_mca_device_get(i)->type & PARSEC_DEV_CUDA ) nb_gpus++;
    }
    if( 0 == nb_gpus || 1 != world ) {
        if( require_gpu && 0 == nb_gpus ) parsec_warning("This test requires a GPU but none is present");
        parsec_tests_context_fini(&parsec);
        return (require_gpu && 0 == nb_gpus) ? -PARSEC_ERR_DEVICE : EXIT_SUCCESS;
    }

    int32_t *state = NULL, *state_dev = NULL;
    if( cudaSuccess != cudaHostAlloc((void **)&state, 3 * sizeof(int32_t), cudaHostAllocMapped | cudaHostAllocPortable) ||
        cudaSuccess != cudaHostGetDevicePointer((void **)&state_dev, state, 0) ) {
        fprintf(stderr, "cannot allocate mapped host memory\n");
        return EXIT_FAILURE;
    }
    vstate = state;

    int result = -1, tries = 0;
    while( -1 == result && tries < MAX_ATTEMPTS ) {
        result = attempt(parsec, rank, world, state_dev, &errors);
        tries++;
    }
    if( -1 == result ) {
        fprintf(stderr, "A's task ran behind B's kernel in all %d attempts\n", MAX_ATTEMPTS);
        errors++;
    } else if( 0 == result ) {
        errors++;
    }

    cudaFreeHost(state);
    rc = parsec_tests_context_fini(&parsec);
    PARSEC_CHECK_ERROR(rc, "parsec_tests_context_fini");
    return errors ? EXIT_FAILURE : EXIT_SUCCESS;
}
