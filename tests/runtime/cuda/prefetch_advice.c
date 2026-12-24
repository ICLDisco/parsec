/*
 * Copyright (c) 2026      NVIDIA Corporation.  All rights reserved.
 */

/**
 * PARSEC_DEV_DATA_ADVICE_PREFETCH hands the device a command of its own, which
 * lives in the queue the DSLs use to hand their tasks to the manager, but did
 * not come with one of the slots the manager counts (gpu_device->mutex).
 *
 * 1. Advised while the device has no manager, the prefetch waits in the queue.
 *    A task then makes a manager, who pops the prefetch and runs it while the
 *    task is on the device. The manager must count the prefetch when it takes
 *    it: it gives the slot of the prefetch back when it is done, and with
 *    nothing counted, it believed the device had no work left while the task
 *    was still on the stream, and left, taking nobody to complete that task.
 *    The kernel of the task spins on the device until the prefetch is done, so
 *    that the task is surely on the device meanwhile. This phase hangs if
 *    the slot is not counted.
 *
 * 2. Advised and never picked up (no task comes), the prefetch holds a copy
 *    of its data. The device gives it back when it is finalized, which is
 *    checked by the reference count of the copy after the context is gone.
 *
 * With --oversized, the device memory is much smaller than a tile (the test is
 * run with a pool of a few blocks):
 *
 * 3. Phase 1 advises a prefetch of a tile larger than the pool. It can never be
 *    satisfied, so it is dropped: if it were parked waiting for room, the
 *    manager would never leave and the context would never be done. The prefetch
 *    must be gone, and its reference on the copy with it, while the task runs.
 *
 * With --oversized-task, the same pool, and a task whose flows each fit in the
 * pool but not all together. The device cannot run it, declines it as a body that
 * refuses the device would be, and the task goes on with its other incarnation, on
 * the host. The test passes when that incarnation ran, and the one of the device
 * did not.
 *
 * With --oversized-task-fatal, the same task has no other incarnation. Declined by
 * the only device that could run it, it has nowhere to go: the device reports it,
 * which is fatal for the process. The test runs that in a child process, and
 * passes when the child ended on that report: a child that crashed while cleaning up,
 * or hung, does not pass.
 */
#include "parsec/runtime.h"

#include <stdlib.h>
#include <stdio.h>
#include <string.h>
#include <time.h>
#include <unistd.h>
#include <sys/wait.h>
#include <cuda_runtime.h>

#include "tests/tests_data.h"
#include "tests/tests_runtime.h"
#include "parsec/data_internal.h"
#include "parsec/interfaces/dtd/insert_function_internal.h"
#include "parsec/mca/device/cuda/device_cuda.h"

#define TILE_SIZE_IN_INT32 32
#define SPIN_TIMEOUT_NS    (20LL * 1000 * 1000 * 1000)

extern void prefetch_advice_spin(int32_t *state, long long timeout_ns, void *stream);

static int TILE_FULL;
static int oversized = 0;  /* the pool is smaller than OVERSIZED_TILE_ROWS complex doubles */

/* A tile of OVERSIZED_TILE_ROWS complex doubles is 32 KiB, the pool of the oversized runs 16 KiB */
#define OVERSIZED_TILE_ROWS 2048
/* A tile of FLOW_TILE_ROWS complex doubles is 8 KiB: it fits the pool, three of them do not */
#define FLOW_TILE_ROWS      512
#define NB_FLOWS            3

static double now(void)
{
    struct timespec t;
    clock_gettime(CLOCK_MONOTONIC, &t);
    return t.tv_sec + 1e-9 * t.tv_nsec;
}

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
    prefetch_advice_spin(state, timeout_ns, cuda_stream->cuda_stream);
    return PARSEC_HOOK_RETURN_DONE;
}

static parsec_data_t *data_of_first_tile(parsec_tiled_matrix_t *dc)
{
    parsec_data_collection_t *collection = (parsec_data_collection_t *)dc;
    return collection->data_of_key(collection, collection->data_key(collection, 0, 0));
}

static int32_t reference_count_of_host_copy(parsec_data_t *data)
{
    return data->device_copies[0]->super.super.obj_reference_count;
}

/* The prefetch of a tile is done when the device holds a copy that is not in transfer. */
static int prefetch_done(parsec_data_t *data, int device_index)
{
    parsec_data_copy_t *copy = data->device_copies[device_index];
    return (NULL != copy) && (PARSEC_DATA_STATUS_COMPLETE_TRANSFER == copy->data_transfer_status);
}

/* Phase 1: a task on a device that was advised to prefetch while it had no manager */
static int phase_task_with_prefetch(parsec_context_t *parsec, int rank, int world,
                                    int device_index, int32_t *state, int32_t *state_dev)
{
    int errors = 0, rc;

    state[0] = state[1] = state[2] = 0;

    parsec_arena_datatype_t *adt = parsec_matrix_adt_new_rect(parsec_datatype_int32_t,
                                                              TILE_SIZE_IN_INT32, 1, TILE_SIZE_IN_INT32);
    parsec_dtd_attach_arena_datatype(parsec, adt, &TILE_FULL);
    parsec_tiled_matrix_t *dcK = create_and_distribute_data(rank, world, 8, 1);
    parsec_tiled_matrix_t *dcP = create_and_distribute_data(rank, world, oversized ? OVERSIZED_TILE_ROWS : 8, 1);
    parsec_data_collection_set_key((parsec_data_collection_t *)dcK, "K");
    parsec_data_collection_set_key((parsec_data_collection_t *)dcP, "P");
    parsec_dtd_data_collection_init((parsec_data_collection_t *)dcK);

    parsec_data_t *prefetched = data_of_first_tile(dcP);
    int32_t references_before = reference_count_of_host_copy(prefetched);

    /* No task has come to the device yet, so nobody manages it */
    rc = parsec_advise_data_on_device(prefetched, device_index, PARSEC_DEV_DATA_ADVICE_PREFETCH);
    if( PARSEC_SUCCESS != rc ) {
        fprintf(stderr, "PARSEC_DEV_DATA_ADVICE_PREFETCH failed with %d\n", rc);
        errors++;
    }

    parsec_taskpool_t *tp = parsec_dtd_taskpool_new();
    rc = parsec_context_add_taskpool(parsec, tp);
    PARSEC_CHECK_ERROR(rc, "parsec_context_add_taskpool");
    rc = parsec_context_start(parsec);
    PARSEC_CHECK_ERROR(rc, "parsec_context_start");

    parsec_task_class_t *spin_tc = parsec_dtd_create_task_class(tp, "spin",
                                                                PASSED_BY_REF, PARSEC_INOUT | TILE_FULL,
                                                                sizeof(int32_t *), PARSEC_VALUE,
                                                                sizeof(long long), PARSEC_VALUE,
                                                                PARSEC_DTD_ARG_END);
    parsec_dtd_task_class_add_chore(tp, spin_tc, PARSEC_DEV_CUDA, spin_body);
    long long timeout_ns = SPIN_TIMEOUT_NS;
    parsec_dtd_insert_task_with_task_class(tp, spin_tc, 0, PARSEC_DEV_CUDA,
                                           PARSEC_AFFINITY, PARSEC_DTD_TILE_OF_KEY((parsec_data_collection_t *)dcK, 0),
                                           PARSEC_DTD_EMPTY_FLAG, &state_dev,
                                           PARSEC_DTD_EMPTY_FLAG, &timeout_ns,
                                           PARSEC_DTD_ARG_END);

    /* The kernel runs: the manager has the task on the device. The prefetch
     * is advice, and is not owed to complete, but it must run if there is a manager. */
    double t0 = now();
    while( 0 == state[0] && now() - t0 < 30.0 ) usleep(1000);
    if( 0 == state[0] ) {
        fprintf(stderr, "the kernel did not start within 30 s\n");
        errors++;
    }
    t0 = now();
    if( oversized ) {
        /* Never to be satisfied: dropped, and its copy given back */
        while( reference_count_of_host_copy(prefetched) != references_before && now() - t0 < 10.0 ) usleep(1000);
        int dropped = (reference_count_of_host_copy(prefetched) == references_before);
        printf("prefetch_advice: the prefetch larger than the device memory %s while the kernel of the task still ran\n",
               dropped ? "was dropped" : "was not dropped");
        if( !dropped || prefetch_done(prefetched, device_index) ) {
            fprintf(stderr, "the prefetch larger than the device memory was not dropped by the manager\n");
            errors++;
        }
    } else {
        while( !prefetch_done(prefetched, device_index) && now() - t0 < 10.0 ) usleep(1000);
        int done = prefetch_done(prefetched, device_index);
        printf("prefetch_advice: the prefetch %s while the kernel of the task still ran\n",
               done ? "was done" : "was not done");
        if( !done ) {
            fprintf(stderr, "the prefetch advised before the task did not run while the manager had the task\n");
            errors++;
        }
    }

    state[1] = 1;  /* let the kernel finish: its task must complete */
    parsec_dtd_data_flush_all(tp, (parsec_data_collection_t *)dcK);
    rc = parsec_taskpool_wait(tp);
    PARSEC_CHECK_ERROR(rc, "parsec_taskpool_wait");
    rc = parsec_context_wait(parsec);
    PARSEC_CHECK_ERROR(rc, "parsec_context_wait");
    if( 1 != state[2] ) {
        fprintf(stderr, "the kernel outcome is %d, expected 1 (let go by the host)\n", state[2]);
        errors++;
    }

    int32_t references_after = reference_count_of_host_copy(prefetched);
    if( references_after != references_before ) {
        fprintf(stderr, "the prefetch left %d references on the copy of its data (before: %d)\n",
                references_after, references_before);
        errors++;
    }

    parsec_dtd_task_class_release(tp, spin_tc);
    parsec_dtd_data_collection_fini((parsec_data_collection_t *)dcK);
    free_data(dcK);
    free_data(dcP);
    parsec_dtd_free_arena_datatype(parsec, TILE_FULL);
    parsec_taskpool_free(tp);
    return errors;
}

/* The body of a task that cannot run: the device must decline it before it gets here */
static volatile int ran_on_device = 0;
static volatile int ran_on_host = 0;

static int
too_big_body(parsec_execution_stream_t *es, parsec_task_t *this_task,
             parsec_body_args_t *args)
{
    (void)es; (void)this_task; (void)args;
    ran_on_device = 1;
    fprintf(stderr, "a task that needs more memory than the device has was run on it\n");
    return PARSEC_HOOK_RETURN_DONE;
}

#define HOST_MARK 0x5a

/* The other incarnation of the task: it works on the host copies */
static int
too_big_on_host(parsec_execution_stream_t *es, parsec_task_t *this_task, parsec_body_args_t *args)
{
    int32_t *flow[NB_FLOWS];
    (void)es; (void)args;
    parsec_dtd_unpack_args(this_task, &flow[0], &flow[1], &flow[2]);
    for( int i = 0; i < NB_FLOWS; i++ ) flow[i][0] = HOST_MARK + i;
    ran_on_host = 1;
    return PARSEC_HOOK_RETURN_DONE;
}

/* Phase 3: a task whose flows fit the pool one by one but not all together. The
 * device cannot ever give it the memory it needs, whatever it evicts, and has to
 * decline it instead of waiting for the memory. Without another incarnation to go
 * on with that is fatal, and this does not return. */
static int phase_oversized_task(parsec_context_t *parsec, int rank, int world,
                                int device_index, int with_host_incarnation)
{
    int rc, errors = 0;
    const int tile_in_int32 = FLOW_TILE_ROWS * 4;  /* a complex double is 4 int32 */
    const uint64_t declined_before = parsec_mca_device_get(device_index)->nb_rejected_tasks;

    parsec_arena_datatype_t *adt = parsec_matrix_adt_new_rect(parsec_datatype_int32_t,
                                                              tile_in_int32, 1, tile_in_int32);
    parsec_dtd_attach_arena_datatype(parsec, adt, &TILE_FULL);
    parsec_tiled_matrix_t *dcT = create_and_distribute_data(rank, world, FLOW_TILE_ROWS, NB_FLOWS);
    parsec_data_collection_set_key((parsec_data_collection_t *)dcT, "T");
    parsec_dtd_data_collection_init((parsec_data_collection_t *)dcT);
    parsec_data_collection_t *collection = (parsec_data_collection_t *)dcT;

    parsec_taskpool_t *tp = parsec_dtd_taskpool_new();
    rc = parsec_context_add_taskpool(parsec, tp);
    PARSEC_CHECK_ERROR(rc, "parsec_context_add_taskpool");
    rc = parsec_context_start(parsec);
    PARSEC_CHECK_ERROR(rc, "parsec_context_start");

    parsec_task_class_t *tc = parsec_dtd_create_task_class(tp, "too_big",
                                                           PASSED_BY_REF, PARSEC_INOUT | TILE_FULL,
                                                           PASSED_BY_REF, PARSEC_INOUT | TILE_FULL,
                                                           PASSED_BY_REF, PARSEC_INOUT | TILE_FULL,
                                                           PARSEC_DTD_ARG_END);
    if( with_host_incarnation ) {
        rc = parsec_dtd_task_class_add_chore(tp, tc, PARSEC_DEV_CPU, too_big_on_host);
        PARSEC_CHECK_ERROR(rc, "parsec_dtd_task_class_add_chore");
    }
    parsec_dtd_task_class_add_chore(tp, tc, PARSEC_DEV_CUDA, too_big_body);
    /* Ask for the device: the data prefer it, which is what puts the task there first */
    for( int i = 0; i < NB_FLOWS; i++ ) {
        parsec_data_t *data = collection->data_of_key(collection, collection->data_key(collection, i, 0));
        parsec_advise_data_on_device(data, device_index, PARSEC_DEV_DATA_ADVICE_PREFERRED_DEVICE);
    }
    parsec_dtd_insert_task_with_task_class(tp, tc, 0, with_host_incarnation ? (PARSEC_DEV_CUDA | PARSEC_DEV_CPU) : PARSEC_DEV_CUDA,
                                           PARSEC_AFFINITY, PARSEC_DTD_TILE_OF_KEY(collection, 0),
                                           PARSEC_DTD_EMPTY_FLAG, PARSEC_DTD_TILE_OF_KEY(collection, 1),
                                           PARSEC_DTD_EMPTY_FLAG, PARSEC_DTD_TILE_OF_KEY(collection, 2),
                                           PARSEC_DTD_ARG_END);
    parsec_dtd_data_flush_all(tp, collection);
    rc = parsec_taskpool_wait(tp);
    PARSEC_CHECK_ERROR(rc, "parsec_taskpool_wait");
    rc = parsec_context_wait(parsec);
    PARSEC_CHECK_ERROR(rc, "parsec_context_wait");

    /* Not reached without the other incarnation: the device reported the task and the process ended */
    if( !with_host_incarnation ) {
        fprintf(stderr, "the task that needs more memory than the device has completed, it must be declined\n");
        return 1;
    }
    if( ran_on_device ) {
        fprintf(stderr, "the incarnation of the device ran a task that needs more memory than it has\n");
        errors++;
    }
    if( !ran_on_host ) {
        fprintf(stderr, "the task declined by the device did not go on with its other incarnation\n");
        errors++;
    }
    if( parsec_mca_device_get(device_index)->nb_rejected_tasks != declined_before + 1 ) {
        fprintf(stderr, "the device did not decline the task exactly once\n");
        errors++;
    }
    for( int i = 0; i < NB_FLOWS; i++ ) {
        parsec_data_t *data = collection->data_of_key(collection, collection->data_key(collection, i, 0));
        int32_t *host_value = (int32_t *)parsec_data_copy_get_ptr(data->device_copies[0]);
        if( (HOST_MARK + i) != host_value[0] ) {
            fprintf(stderr, "flow %d: the host holds %d, the incarnation on the host wrote %d\n",
                    i, host_value[0], HOST_MARK + i);
            errors++;
        }
    }
    printf("prefetch_advice: the task that needs more memory than the device has ran on the host after the device declined it\n");

    parsec_dtd_task_class_release(tp, tc);
    parsec_dtd_data_collection_fini(collection);
    free_data(dcT);
    parsec_dtd_free_arena_datatype(parsec, TILE_FULL);
    parsec_taskpool_free(tp);
    return errors;
}

/* Run the process again as a child, and report whether it ended by the report of the
 * device, as the one that has nowhere to run its task has to. A child that was killed by
 * a signal (a crash while cleaning up, an assertion) did not. Only the child returns. */
static int run_child_expecting_report(const char *expected_report, int *is_child)
{
    int pipe_fds[2], status = 0;
    char output[1 << 16];
    size_t used = 0;
    ssize_t nb_read;
    pid_t child;

    *is_child = 0;
    fflush(NULL);
    if( 0 != pipe(pipe_fds) ) { perror("pipe"); return EXIT_FAILURE; }
    child = fork();
    if( child < 0 ) { perror("fork"); return EXIT_FAILURE; }
    if( 0 == child ) {
        close(pipe_fds[0]);
        dup2(pipe_fds[1], STDERR_FILENO);
        dup2(pipe_fds[1], STDOUT_FILENO);
        close(pipe_fds[1]);
        *is_child = 1;
        return EXIT_SUCCESS;
    }
    close(pipe_fds[1]);
    while( (nb_read = read(pipe_fds[0], output + used, sizeof(output) - 1 - used)) > 0 ) {
        fwrite(output + used, 1, (size_t)nb_read, stderr);
        used += (size_t)nb_read;
        if( used == sizeof(output) - 1 ) used = 0;  /* keep the tail, which holds the report */
    }
    output[used] = '\0';
    close(pipe_fds[0]);
    (void)waitpid(child, &status, 0);
    if( !WIFEXITED(status) ) {
        fprintf(stderr, "the process did not end by itself (signal %d): a task that cannot run must be reported, not crash\n",
                WIFSIGNALED(status) ? WTERMSIG(status) : -1);
        return EXIT_FAILURE;
    }
    if( (0 == WEXITSTATUS(status)) || (NULL == strstr(output, expected_report)) ) {
        fprintf(stderr, "the process ended with status %d without reporting: %s\n", WEXITSTATUS(status), expected_report);
        return EXIT_FAILURE;
    }
    return EXIT_SUCCESS;
}

int main(int argc, char *argv[])
{
    parsec_context_t *parsec;
    int rank, world, rc, require_gpu = 0, errors = 0, device_index = -1;

    int oversized_task = 0, oversized_task_fatal = 0;
    for( int i = 1; i < argc; ) {
        int *flag = NULL;
        if( 0 == strcmp(argv[i], "--require-gpu") ) flag = &require_gpu;
        else if( 0 == strcmp(argv[i], "--oversized") ) flag = &oversized;
        else if( 0 == strcmp(argv[i], "--oversized-task") ) flag = &oversized_task;
        else if( 0 == strcmp(argv[i], "--oversized-task-fatal") ) flag = &oversized_task_fatal;
        if( NULL == flag ) { i++; continue; }
        *flag = 1;
        for( int j = i; j < argc; j++ ) argv[j] = argv[j+1];
        argc--;
    }

    if( oversized_task_fatal ) {
        /* Before anything is initialized: only the child gets to start the runtime */
        int is_child;
        rc = run_child_expecting_report("has no other incarnation to run on", &is_child);
        if( !is_child ) return rc;
        oversized_task = 1;
    }

    rc = parsec_tests_context_init(2, PARSEC_TEST_THREAD_SERIALIZED, &argc, &argv, &parsec, &rank, &world);
    PARSEC_CHECK_ERROR(rc, "parsec_tests_context_init");

    for( unsigned int i = 0; i < parsec_nb_devices; i++ ) {
        if( parsec_mca_device_get(i)->type & PARSEC_DEV_CUDA ) { device_index = (int)i; break; }
    }
    if( -1 == device_index || 1 != world ) {
        if( require_gpu && -1 == device_index ) parsec_warning("This test requires a GPU but none is present");
        parsec_tests_context_fini(&parsec);
        return (require_gpu && -1 == device_index) ? -PARSEC_ERR_DEVICE : EXIT_SUCCESS;
    }

    int32_t *state = NULL, *state_dev = NULL;
    if( cudaSuccess != cudaHostAlloc((void **)&state, 3 * sizeof(int32_t), cudaHostAllocMapped | cudaHostAllocPortable) ||
        cudaSuccess != cudaHostGetDevicePointer((void **)&state_dev, state, 0) ) {
        fprintf(stderr, "cannot allocate mapped host memory\n");
        return EXIT_FAILURE;
    }

    if( oversized_task ) {
        /* Without another incarnation, does not return: the device reports the task, which is fatal */
        errors += phase_oversized_task(parsec, rank, world, device_index, !oversized_task_fatal);
        rc = parsec_tests_context_fini(&parsec);
        PARSEC_CHECK_ERROR(rc, "parsec_tests_context_fini");
        cudaFreeHost(state);
        return errors ? EXIT_FAILURE : EXIT_SUCCESS;
    }

    errors += phase_task_with_prefetch(parsec, rank, world, device_index, state, state_dev);

    /* Phase 2: advised, and no task comes. */
    parsec_tiled_matrix_t *dcQ = create_and_distribute_data(rank, world, 8, 1);
    parsec_data_t *never_prefetched = data_of_first_tile(dcQ);
    int32_t references_before = reference_count_of_host_copy(never_prefetched);
    rc = parsec_advise_data_on_device(never_prefetched, device_index, PARSEC_DEV_DATA_ADVICE_PREFETCH);
    if( PARSEC_SUCCESS != rc ) {
        fprintf(stderr, "PARSEC_DEV_DATA_ADVICE_PREFETCH failed with %d\n", rc);
        errors++;
    }
    if( reference_count_of_host_copy(never_prefetched) != references_before + 1 ) {
        fprintf(stderr, "the prefetch request does not hold the copy of its data\n");
        errors++;
    }

    rc = parsec_tests_context_fini(&parsec);
    PARSEC_CHECK_ERROR(rc, "parsec_tests_context_fini");

    int32_t references_after = reference_count_of_host_copy(never_prefetched);
    printf("prefetch_advice: references on the copy of a prefetch nobody ran: %d before, %d after the context is gone\n",
           references_before, references_after);
    if( references_after != references_before ) {
        fprintf(stderr, "the prefetch request nobody ran still holds the copy of its data after the device is finalized\n");
        errors++;
    }
    /* The tiles cannot be destroyed once the devices are gone (the data looks its
     * device copies up), so the matrix is left to the exit of the process. */
    cudaFreeHost(state);
    return errors ? EXIT_FAILURE : EXIT_SUCCESS;
}
