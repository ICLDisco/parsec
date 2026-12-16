/*
 * Copyright (c) 2026      NVIDIA Corporation.  All rights reserved.
 */

/**
 * A DTD task that arrives after the GPU task that wrote its input is done.
 *
 * When a GPU task completes, the runtime decides from the successors it knows
 * whether the value must be pushed out to the host. A successor inserted later
 * was not part of that decision, and no flow here asks for a pushout, so the
 * host holds an older value and the only current one lives on the GPU. The
 * successor must be handed the current value regardless, by having the device
 * write it back to the host.
 *
 * Each scenario below writes an array on a GPU, waits for the task to be
 * complete, and only then inserts what comes next:
 *
 *   late_read       a task on the host reads the array
 *   late_write      a task on the host reads and updates the array, and a GPU
 *                   task reads that
 *   late_flush      the array is flushed, and the host looks at the result
 *   late_read_twice a task on the host reads the array after two such writes
 *   late_remote     a task on another process reads the array (a read on the
 *                   same process when there is only one), which is sent from
 *                   wherever the current value is
 *   late_read_new   as late_read, but the array belongs to a tile that has no
 *                   memory on the host: the GPU task creates it, and the host
 *                   has no copy to write the value back into until the reader
 *                   says how it expects to find it
 *   late_flush_new  as late_flush, with such a tile
 *   late_gpu_read   a GPU task on the other GPU reads the array
 *   late_gpu_write  a GPU task on the other GPU reads and updates the array
 *   late_flush_evicted
 *                   as late_flush, with tasks that need so much of the memory
 *                   of the GPU in between that its copy of the array is taken
 *                   back (it needs the memory of the GPU to be small, for
 *                   instance --mca device_cuda_memory_number_of_blocks 4)
 *
 * The last two need two GPUs. When the GPUs cannot read each other's memory
 * (--mca device_cuda_nvlink_mask 0), the value can only reach the second one
 * through the host, so the first has to write it back.
 *
 * With several processes only late_remote runs: a process on which none of the
 * tasks run cannot wait for the tasks of the others, so there the writer is
 * left to finish while the process that runs it sleeps.
 */

#include "parsec/runtime.h"
#include "tests/tests_data.h"
#include "parsec/mca/device/device.h"
#include "parsec/interfaces/dtd/insert_function.h"
#include "parsec/interfaces/dtd/insert_function_internal.h"
#include "parsec/utils/debug.h"

#include <stdio.h>
#include <stdlib.h>
#include <string.h>
#include <unistd.h>

#if defined(PARSEC_HAVE_MPI)
#include <mpi.h>
#endif  /* defined(PARSEC_HAVE_MPI) */

#if defined(PARSEC_HAVE_DEV_CUDA_SUPPORT)
#include <cuda_runtime.h>
#include "parsec/mca/device/device_gpu.h"
#include "parsec/mca/device/cuda/device_cuda.h"
#endif  /* defined(PARSEC_HAVE_DEV_CUDA_SUPPORT) */

#define ARRAY_LEN 8

static int TILE_FULL;

/* What the tasks on the host saw: the extremes of the array, and how many times they ran. */
static double host_saw_lowest, host_saw_highest;
static int    host_saw_count;

static int init_on_host(parsec_execution_stream_t *es, parsec_task_t *this_task)
{
    double *host_array;
    int exec_rank;
    (void)es;
    parsec_dtd_unpack_args(this_task, &exec_rank, &host_array);
    for( int elem = 0; elem < ARRAY_LEN; elem++ ) host_array[elem] = 0;
    return PARSEC_HOOK_RETURN_DONE;
}

static void record_what_the_host_sees(const double *host_array)
{
    host_saw_lowest = host_saw_highest = host_array[0];
    for( int elem = 1; elem < ARRAY_LEN; elem++ ) {
        if( host_array[elem] < host_saw_lowest )  host_saw_lowest  = host_array[elem];
        if( host_array[elem] > host_saw_highest ) host_saw_highest = host_array[elem];
    }
    host_saw_count++;
}

static int read_on_host(parsec_execution_stream_t *es, parsec_task_t *this_task)
{
    double *host_array;
    int exec_rank;
    (void)es;
    parsec_dtd_unpack_args(this_task, &exec_rank, &host_array);
    record_what_the_host_sees(host_array);
    return PARSEC_HOOK_RETURN_DONE;
}

static int update_on_host(parsec_execution_stream_t *es, parsec_task_t *this_task)
{
    double *host_array, amount;
    int exec_rank;
    (void)es;
    parsec_dtd_unpack_args(this_task, &exec_rank, &host_array, &amount);
    record_what_the_host_sees(host_array);
    for( int elem = 0; elem < ARRAY_LEN; elem++ ) host_array[elem] += amount;
    return PARSEC_HOOK_RETURN_DONE;
}

static int nop_on_host(parsec_execution_stream_t *es, parsec_task_t *this_task)
{
    (void)es; (void)this_task;
    return PARSEC_HOOK_RETURN_DONE;
}

/* Set once a step has run, for whoever inserts the tasks and cannot wait for them. */
static volatile int step_has_run;

#if defined(PARSEC_HAVE_DEV_CUDA_SUPPORT)
/* Add one to the array, and look at what it was on the way. */
static double device_saw_lowest, device_saw_highest;

static int step_on_cuda(parsec_device_gpu_module_t *gpu_device,
                        parsec_gpu_task_t *gpu_task,
                        parsec_gpu_exec_stream_t *gpu_stream)
{
    parsec_task_t *this_task = gpu_task->ec;
    void *host_array;
    int exec_rank;
    double staging[ARRAY_LEN];
    (void)gpu_device; (void)gpu_stream;

    parsec_dtd_unpack_args(this_task, &exec_rank, &host_array);
    double *dev_array = parsec_dtd_get_dev_ptr(this_task, 0);

    cudaMemcpy(staging, dev_array, ARRAY_LEN * sizeof(double), cudaMemcpyDeviceToHost);
    device_saw_lowest = device_saw_highest = staging[0];
    for( int elem = 0; elem < ARRAY_LEN; elem++ ) {
        if( staging[elem] < device_saw_lowest )  device_saw_lowest  = staging[elem];
        if( staging[elem] > device_saw_highest ) device_saw_highest = staging[elem];
        staging[elem] += 1;
    }
    cudaMemcpy(dev_array, staging, ARRAY_LEN * sizeof(double), cudaMemcpyHostToDevice);
    step_has_run = 1;
    return PARSEC_HOOK_RETURN_DONE;
}

/* Look at the array on a GPU, and leave it as it is. */
static int read_on_cuda(parsec_device_gpu_module_t *gpu_device,
                        parsec_gpu_task_t *gpu_task,
                        parsec_gpu_exec_stream_t *gpu_stream)
{
    parsec_task_t *this_task = gpu_task->ec;
    void *host_array;
    int exec_rank;
    double staging[ARRAY_LEN];
    (void)gpu_device; (void)gpu_stream;

    parsec_dtd_unpack_args(this_task, &exec_rank, &host_array);
    double *dev_array = parsec_dtd_get_dev_ptr(this_task, 0);

    cudaMemcpy(staging, dev_array, ARRAY_LEN * sizeof(double), cudaMemcpyDeviceToHost);
    device_saw_lowest = device_saw_highest = staging[0];
    for( int elem = 0; elem < ARRAY_LEN; elem++ ) {
        if( staging[elem] < device_saw_lowest )  device_saw_lowest  = staging[elem];
        if( staging[elem] > device_saw_highest ) device_saw_highest = staging[elem];
    }
    return PARSEC_HOOK_RETURN_DONE;
}

/* Write the array from scratch: what init_on_host and step_on_cuda make of it together. */
static int fill_on_cuda(parsec_device_gpu_module_t *gpu_device,
                        parsec_gpu_task_t *gpu_task,
                        parsec_gpu_exec_stream_t *gpu_stream)
{
    parsec_task_t *this_task = gpu_task->ec;
    void *host_array;
    int exec_rank;
    double staging[ARRAY_LEN];
    (void)gpu_device; (void)gpu_stream;

    parsec_dtd_unpack_args(this_task, &exec_rank, &host_array);
    double *dev_array = parsec_dtd_get_dev_ptr(this_task, 0);
    for( int elem = 0; elem < ARRAY_LEN; elem++ ) staging[elem] = 1;
    cudaMemcpy(dev_array, staging, ARRAY_LEN * sizeof(double), cudaMemcpyHostToDevice);
    step_has_run = 1;
    return PARSEC_HOOK_RETURN_DONE;
}
#endif  /* defined(PARSEC_HAVE_DEV_CUDA_SUPPORT) */

typedef enum { LATE_READ, LATE_WRITE, LATE_FLUSH, LATE_READ_TWICE, LATE_REMOTE,
               LATE_READ_NEW, LATE_FLUSH_NEW, LATE_GPU_READ, LATE_GPU_WRITE, LATE_FLUSH_EVICTED, NB_SCENARIOS } scenario_t;
static const char *scenario_name[NB_SCENARIOS] = { "late_read", "late_write", "late_flush", "late_read_twice", "late_remote",
                                                   "late_read_new", "late_flush_new", "late_gpu_read", "late_gpu_write", "late_flush_evicted" };
static int needs_two_gpus(scenario_t scenario) { return (LATE_GPU_READ == scenario) || (LATE_GPU_WRITE == scenario); }
/* The tile of these scenarios starts with no memory, and the first task is the GPU one that writes it. */
static int starts_without_host_memory(scenario_t scenario) { return (LATE_READ_NEW == scenario) || (LATE_FLUSH_NEW == scenario); }

#if defined(PARSEC_HAVE_DEV_CUDA_SUPPORT)
static int nb_wrong;
static int my_rank, nb_ranks;
/* The devices of the GPUs, in the order the runtime knows them. */
static int nb_gpus_here;
#define MAX_GPUS 64
static int gpu_device_index[MAX_GPUS];

/* Have the tasks that touch the array next run on a given GPU: the preference is read when they are scheduled. */
static void prefer_gpu(parsec_dtd_tile_t *tile, int gpu_number)
{
    parsec_advise_data_on_device(tile->data_copy->original, gpu_device_index[gpu_number],
                                 PARSEC_DEV_DATA_ADVICE_PREFERRED_DEVICE);
}
/* Everything but the late remote read runs on this process. */
static const int home_rank = 0;

/* Only the process that ran what is observed has anything to say about it. */
static void expect(int observer_rank, const char *what, int trial, scenario_t scenario, double got, double wanted)
{
    if( (my_rank != observer_rank) || (got == wanted) ) return;
    if( nb_wrong < 8 ) {
        printf("%s, trial %d: %s is %g, expected %g\n", scenario_name[scenario], trial, what, got, wanted);
    }
    nb_wrong++;
}

static int verbose;

/* Wait for what has been inserted so far. Every process is given a task of its
 * own first, so that a process none of the tasks run on still has something to
 * wait for. */
static void wait_everywhere(parsec_taskpool_t *dtd_tp, parsec_task_class_t *nop_tc)
{
    for( int target_rank = 0; target_rank < nb_ranks; target_rank++ ) {
        parsec_dtd_insert_task_with_task_class(dtd_tp, nop_tc, 0, PARSEC_DEV_CPU,
                PARSEC_DTD_EMPTY_FLAG, &target_rank,
                PARSEC_DTD_ARG_END);
    }
    int rc = parsec_taskpool_wait(dtd_tp);
    PARSEC_CHECK_ERROR(rc, "parsec_taskpool_wait");
}
#define PROGRESS(what) do { if( verbose ) { fprintf(stderr, "[rank %d] %s trial %d: %s\n", my_rank, scenario_name[scenario], trial, what); } } while(0)

/* How many tiles late_flush_evicted writes on the GPU to take the copy of the array back */
#define EVICTING_TILES 16

static void run_scenario(parsec_context_t *parsec, scenario_t scenario, int trial)
{
    parsec_taskpool_t *dtd_tp = parsec_dtd_taskpool_new();
    parsec_dtd_tile_t *pressure_tiles[EVICTING_TILES] = { NULL, };
    int rc;

    parsec_context_add_taskpool(parsec, dtd_tp);
    parsec_context_start(parsec);

    parsec_task_class_t *init_tc = parsec_dtd_create_task_class(dtd_tp, "init",
            sizeof(int), PARSEC_VALUE | PARSEC_AFFINITY,
            PASSED_BY_REF, PARSEC_OUTPUT | TILE_FULL,
            PARSEC_DTD_ARG_END);
    parsec_dtd_task_class_add_chore(dtd_tp, init_tc, PARSEC_DEV_CPU, init_on_host);
    parsec_task_class_t *step_tc = parsec_dtd_create_task_class(dtd_tp, "step",
            sizeof(int), PARSEC_VALUE | PARSEC_AFFINITY,
            PASSED_BY_REF, PARSEC_INOUT | TILE_FULL,
            PARSEC_DTD_ARG_END);
    parsec_dtd_task_class_add_chore(dtd_tp, step_tc, PARSEC_DEV_CUDA, step_on_cuda);
    parsec_task_class_t *fill_tc = parsec_dtd_create_task_class(dtd_tp, "fill",
            sizeof(int), PARSEC_VALUE | PARSEC_AFFINITY,
            PASSED_BY_REF, PARSEC_OUTPUT | TILE_FULL,
            PARSEC_DTD_ARG_END);
    parsec_dtd_task_class_add_chore(dtd_tp, fill_tc, PARSEC_DEV_CUDA, fill_on_cuda);
    parsec_task_class_t *read_tc = parsec_dtd_create_task_class(dtd_tp, "read",
            sizeof(int), PARSEC_VALUE | PARSEC_AFFINITY,
            PASSED_BY_REF, PARSEC_INPUT | TILE_FULL,
            PARSEC_DTD_ARG_END);
    parsec_dtd_task_class_add_chore(dtd_tp, read_tc, PARSEC_DEV_CPU, read_on_host);
    parsec_task_class_t *gpu_read_tc = parsec_dtd_create_task_class(dtd_tp, "gpu_read",
            sizeof(int), PARSEC_VALUE | PARSEC_AFFINITY,
            PASSED_BY_REF, PARSEC_INPUT | TILE_FULL,
            PARSEC_DTD_ARG_END);
    parsec_dtd_task_class_add_chore(dtd_tp, gpu_read_tc, PARSEC_DEV_CUDA, read_on_cuda);
    parsec_task_class_t *update_tc = parsec_dtd_create_task_class(dtd_tp, "update",
            sizeof(int), PARSEC_VALUE | PARSEC_AFFINITY,
            PASSED_BY_REF, PARSEC_INOUT | TILE_FULL,
            sizeof(double), PARSEC_VALUE,
            PARSEC_DTD_ARG_END);
    parsec_dtd_task_class_add_chore(dtd_tp, update_tc, PARSEC_DEV_CPU, update_on_host);

    parsec_task_class_t *nop_tc = parsec_dtd_create_task_class(dtd_tp, "nop",
            sizeof(int), PARSEC_VALUE | PARSEC_AFFINITY,
            PARSEC_DTD_ARG_END);
    parsec_dtd_task_class_add_chore(dtd_tp, nop_tc, PARSEC_DEV_CPU, nop_on_host);

    parsec_dtd_tile_t *tile = parsec_dtd_tile_new(dtd_tp, 0);
    /* The test looks at the array through the tile once everything is over. */
    parsec_dtd_tile_retain(tile);
    step_has_run = 0;
    host_saw_count = 0;
    host_saw_lowest = host_saw_highest = -1;
    device_saw_lowest = device_saw_highest = -1;

    PROGRESS("inserting the first tasks");
    if( needs_two_gpus(scenario) ) prefer_gpu(tile, 0);
    if( starts_without_host_memory(scenario) ) {
        /* Nothing touches the tile on the host: the value only ever exists on the GPU. */
        parsec_dtd_insert_task_with_task_class(dtd_tp, fill_tc, 0, PARSEC_DEV_CUDA,
                PARSEC_DTD_EMPTY_FLAG, &home_rank,
                PARSEC_DTD_EMPTY_FLAG, tile, PARSEC_DTD_ARG_END);
    } else {
        parsec_dtd_insert_task_with_task_class(dtd_tp, init_tc, 0, PARSEC_DEV_CPU,
                PARSEC_DTD_EMPTY_FLAG, &home_rank,
                PARSEC_DTD_EMPTY_FLAG, tile, PARSEC_DTD_ARG_END);
        parsec_dtd_insert_task_with_task_class(dtd_tp, step_tc, 0, PARSEC_DEV_CUDA,
                PARSEC_DTD_EMPTY_FLAG, &home_rank,
                PARSEC_DTD_EMPTY_FLAG, tile, PARSEC_DTD_ARG_END);
    }
    /* Nobody has been inserted after the GPU task, so nothing is known about
     * what follows when it completes. */
    PROGRESS("waiting for the first tasks");
    if( (LATE_REMOTE == scenario) && (nb_ranks > 1) ) {
        /* A process that runs none of the tasks cannot wait for those of
         * another one, so there is no waiting here. The process that runs the
         * step looks at it from the outside instead: the step has run, and the
         * completion that follows is given time to happen. The worker threads
         * take care of that while this one sleeps. */
        if( my_rank == home_rank ) {
            while( !step_has_run ) usleep(1000);
            usleep(200000);
        }
    } else {
        wait_everywhere(dtd_tp, nop_tc);
    }
    PROGRESS("first tasks done");
    if( !starts_without_host_memory(scenario) ) {
        expect(home_rank, "the array the first GPU task found", trial, scenario, device_saw_highest, 0);
    }

    double expected_final = 1;
    switch( scenario ) {
    case LATE_READ:
    case LATE_READ_NEW:
        parsec_dtd_insert_task_with_task_class(dtd_tp, read_tc, 0, PARSEC_DEV_CPU,
                PARSEC_DTD_EMPTY_FLAG, &home_rank,
                PARSEC_DTD_EMPTY_FLAG, tile, PARSEC_DTD_ARG_END);
        wait_everywhere(dtd_tp, nop_tc);
        expect(home_rank, "what the host read", trial, scenario, host_saw_lowest, 1);
        expect(home_rank, "what the host read", trial, scenario, host_saw_highest, 1);
        break;
    case LATE_WRITE: {
        double amount = 10;
        parsec_dtd_insert_task_with_task_class(dtd_tp, update_tc, 0, PARSEC_DEV_CPU,
                PARSEC_DTD_EMPTY_FLAG, &home_rank,
                PARSEC_DTD_EMPTY_FLAG, tile,
                PARSEC_DTD_EMPTY_FLAG, &amount,
                PARSEC_DTD_ARG_END);
        wait_everywhere(dtd_tp, nop_tc);
        expect(home_rank, "what the host updated", trial, scenario, host_saw_highest, 1);
        parsec_dtd_insert_task_with_task_class(dtd_tp, step_tc, 0, PARSEC_DEV_CUDA,
                PARSEC_DTD_EMPTY_FLAG, &home_rank,
                PARSEC_DTD_EMPTY_FLAG, tile, PARSEC_DTD_ARG_END);
        wait_everywhere(dtd_tp, nop_tc);
        expect(home_rank, "what the GPU found after the host update", trial, scenario, device_saw_lowest, 11);
        expected_final = 12;
        break;
    }
    case LATE_FLUSH:
    case LATE_FLUSH_NEW:
        break;
    case LATE_FLUSH_EVICTED:
        /* More tiles written on the GPU than it has memory for: the copy of the
         * array, which is not needed by anything that is known, is taken back. */
        for( int pressure_index = 0; pressure_index < EVICTING_TILES; pressure_index++ ) {
            pressure_tiles[pressure_index] = parsec_dtd_tile_new(dtd_tp, 0);
            parsec_dtd_insert_task_with_task_class(dtd_tp, init_tc, 0, PARSEC_DEV_CPU,
                    PARSEC_DTD_EMPTY_FLAG, &home_rank,
                    PARSEC_DTD_EMPTY_FLAG, pressure_tiles[pressure_index], PARSEC_DTD_ARG_END);
            parsec_dtd_insert_task_with_task_class(dtd_tp, step_tc, 0, PARSEC_DEV_CUDA,
                    PARSEC_DTD_EMPTY_FLAG, &home_rank,
                    PARSEC_DTD_EMPTY_FLAG, pressure_tiles[pressure_index], PARSEC_DTD_ARG_END);
        }
        wait_everywhere(dtd_tp, nop_tc);
        break;
    case LATE_GPU_READ:
        /* The first GPU has the only current value, and the second must get it. */
        prefer_gpu(tile, 1);
        parsec_dtd_insert_task_with_task_class(dtd_tp, gpu_read_tc, 0, PARSEC_DEV_CUDA,
                PARSEC_DTD_EMPTY_FLAG, &home_rank,
                PARSEC_DTD_EMPTY_FLAG, tile, PARSEC_DTD_ARG_END);
        wait_everywhere(dtd_tp, nop_tc);
        expect(home_rank, "what the second GPU read", trial, scenario, device_saw_lowest, 1);
        expect(home_rank, "what the second GPU read", trial, scenario, device_saw_highest, 1);
        break;
    case LATE_GPU_WRITE:
        prefer_gpu(tile, 1);
        parsec_dtd_insert_task_with_task_class(dtd_tp, step_tc, 0, PARSEC_DEV_CUDA,
                PARSEC_DTD_EMPTY_FLAG, &home_rank,
                PARSEC_DTD_EMPTY_FLAG, tile, PARSEC_DTD_ARG_END);
        wait_everywhere(dtd_tp, nop_tc);
        expect(home_rank, "what the second GPU found", trial, scenario, device_saw_lowest, 1);
        expect(home_rank, "what the second GPU found", trial, scenario, device_saw_highest, 1);
        expected_final = 2;
        break;
    case LATE_REMOTE: {
        /* The last process reads, which is the same one as the writer when there is only one */
        int reader_rank = nb_ranks - 1;
        parsec_dtd_insert_task_with_task_class(dtd_tp, read_tc, 0, PARSEC_DEV_CPU,
                PARSEC_DTD_EMPTY_FLAG, &reader_rank,
                PARSEC_DTD_EMPTY_FLAG, tile, PARSEC_DTD_ARG_END);
        if( 1 == nb_ranks ) wait_everywhere(dtd_tp, nop_tc);
        break;
    }
    case LATE_READ_TWICE:
        parsec_dtd_insert_task_with_task_class(dtd_tp, step_tc, 0, PARSEC_DEV_CUDA,
                PARSEC_DTD_EMPTY_FLAG, &home_rank,
                PARSEC_DTD_EMPTY_FLAG, tile, PARSEC_DTD_ARG_END);
        wait_everywhere(dtd_tp, nop_tc);
        expect(home_rank, "the array the second GPU task found", trial, scenario, device_saw_highest, 1);
        parsec_dtd_insert_task_with_task_class(dtd_tp, read_tc, 0, PARSEC_DEV_CPU,
                PARSEC_DTD_EMPTY_FLAG, &home_rank,
                PARSEC_DTD_EMPTY_FLAG, tile, PARSEC_DTD_ARG_END);
        wait_everywhere(dtd_tp, nop_tc);
        expect(home_rank, "what the host read", trial, scenario, host_saw_lowest, 2);
        expect(home_rank, "what the host read", trial, scenario, host_saw_highest, 2);
        expected_final = 2;
        break;
    default:
        break;
    }

    PROGRESS("flushing");
    /* However it went, the last value of the array has to reach the host. */
    parsec_dtd_data_flush(dtd_tp, tile);
    wait_everywhere(dtd_tp, nop_tc);
    for( int pressure_index = 0; pressure_index < EVICTING_TILES; pressure_index++ ) {
        if( NULL == pressure_tiles[pressure_index] ) continue;
        parsec_dtd_data_flush(dtd_tp, pressure_tiles[pressure_index]);
    }
    wait_everywhere(dtd_tp, nop_tc);
    rc = parsec_context_wait(parsec);
    PARSEC_CHECK_ERROR(rc, "parsec_context_wait");

    if( LATE_REMOTE == scenario ) {
        expect(nb_ranks - 1, "what the reader read", trial, scenario, host_saw_lowest, 1);
        expect(nb_ranks - 1, "what the reader read", trial, scenario, host_saw_highest, 1);
    }
    if( my_rank == home_rank ) {
        const double *host_array = parsec_data_copy_get_ptr(tile->data_copy);
        for( int elem = 0; elem < ARRAY_LEN; elem++ ) {
            expect(home_rank, "an element of the array after the flush", trial, scenario, host_array[elem], expected_final);
        }
    }
    parsec_dtd_tile_release(tile);

    parsec_dtd_task_class_release(dtd_tp, init_tc);
    parsec_dtd_task_class_release(dtd_tp, fill_tc);
    parsec_dtd_task_class_release(dtd_tp, step_tc);
    parsec_dtd_task_class_release(dtd_tp, read_tc);
    parsec_dtd_task_class_release(dtd_tp, gpu_read_tc);
    parsec_dtd_task_class_release(dtd_tp, update_tc);
    parsec_dtd_task_class_release(dtd_tp, nop_tc);
    parsec_taskpool_free(dtd_tp);
}
#endif  /* defined(PARSEC_HAVE_DEV_CUDA_SUPPORT) */

int main(int argc, char **argv)
{
    int rank = 0, world = 1, provided, nb_gpus = 0, nb_trials = 20;
    parsec_context_t *parsec;

#if defined(PARSEC_HAVE_MPI)
    MPI_Init_thread(&argc, &argv, MPI_THREAD_SERIALIZED, &provided);
    MPI_Comm_rank(MPI_COMM_WORLD, &rank);
    MPI_Comm_size(MPI_COMM_WORLD, &world);
#endif  /* defined(PARSEC_HAVE_MPI) */
    (void)provided;

    /* At least one worker thread next to this one: the processes may be bound to a
     * single core each, and the thread that inserts tasks has to be able to sleep
     * while they run. */
    parsec = parsec_init(2, &argc, &argv);
    if( NULL == parsec ) exit(-1);
    /* -- -n <trials>: after the options of the runtime, which would not know it. */
    for( int arg_index = 1; arg_index < argc; arg_index++ ) {
        if( (0 == strcmp(argv[arg_index], "-n")) && (arg_index + 1 < argc) ) nb_trials = atoi(argv[arg_index + 1]);
        if( 0 == strcmp(argv[arg_index], "-v") ) verbose = 1;
    }

    for( unsigned int dev_index = 0; dev_index < parsec_nb_devices; dev_index++ ) {
        if( PARSEC_DEV_CUDA == parsec_mca_device_get(dev_index)->type ) {
#if defined(PARSEC_HAVE_DEV_CUDA_SUPPORT)
            if( nb_gpus < MAX_GPUS ) gpu_device_index[nb_gpus] = (int)dev_index;
#endif  /* defined(PARSEC_HAVE_DEV_CUDA_SUPPORT) */
            nb_gpus++;
        }
    }
    if( nb_gpus < 1 ) {
        fprintf(stderr, "Warning: test disabled because it needs a CUDA device, and process %d of this run has none\n", rank);
        parsec_fini(&parsec);
#if defined(PARSEC_HAVE_MPI)
        MPI_Finalize();
#endif  /* defined(PARSEC_HAVE_MPI) */
        /* A skip, not a pass: nothing was exercised (see SKIP_RETURN_CODE in tests/CMakeLists.txt). */
        return -PARSEC_ERR_DEVICE;
    }

#if defined(PARSEC_HAVE_DEV_CUDA_SUPPORT)
    my_rank = rank;
    nb_ranks = world;
    nb_gpus_here = (nb_gpus < MAX_GPUS) ? nb_gpus : MAX_GPUS;
    parsec_arena_datatype_t *array_adt = parsec_matrix_adt_new_rect(parsec_datatype_double_t, ARRAY_LEN, 1, ARRAY_LEN);
    parsec_dtd_attach_arena_datatype(parsec, array_adt, &TILE_FULL);

    for( int trial = 0; trial < nb_trials; trial++ ) {
        for( int scenario = 0; scenario < NB_SCENARIOS; scenario++ ) {
            /* The others wait for tasks that run on one process only, which a process that runs none cannot do */
            if( (world > 1) && (LATE_REMOTE != scenario) ) continue;
            if( needs_two_gpus((scenario_t)scenario) && (nb_gpus_here < 2) ) continue;
            run_scenario(parsec, (scenario_t)scenario, trial);
        }
    }
    parsec_dtd_free_arena_datatype(parsec, TILE_FULL);
    printf("%d wrong observations in %d trials of %d scenarios\n", nb_wrong, nb_trials, (int)NB_SCENARIOS);
#endif  /* defined(PARSEC_HAVE_DEV_CUDA_SUPPORT) */

    parsec_fini(&parsec);
#if defined(PARSEC_HAVE_MPI)
    MPI_Finalize();
#endif  /* defined(PARSEC_HAVE_MPI) */
#if defined(PARSEC_HAVE_DEV_CUDA_SUPPORT)
    return (0 == nb_wrong) ? EXIT_SUCCESS : EXIT_FAILURE;
#else
    return EXIT_SUCCESS;
#endif
}
