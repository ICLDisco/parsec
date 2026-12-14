/*
 * Copyright (c) 2026      NVIDIA Corporation.  All rights reserved.
 */

/**
 * DTD tasks on several GPUs that hold far more data than the GPUs can.
 *
 * A set of small arrays is updated by tasks that write one array and only read
 * two others. The memory the GPUs may use is limited to a few blocks (the test
 * is meant to run with --mca device_cuda_memory_number_of_blocks), so the copies
 * that the devices staged for their readers, and the ones they wrote, have to be
 * reclaimed all the time, while tasks that were handed them still have to run.
 * The task bodies add the first element of what they read to what they write,
 * and the final values, which are read back on the host, are compared with a
 * sequential replay of the same program.
 *
 * No flow asks for its data to be pushed out to the host.
 *
 * Getting the right values is not enough: the test also checks, with the
 * statistics of the devices, that what it is meant to cover happened. Memory
 * was reclaimed (evictions), and, when the GPUs can reach each other, copies
 * moved from one GPU to the other. Without these, a change of the memory cap
 * or of the block size, or of the way the data is shared, would leave a test
 * that passes while exercising no memory pressure, or no transfer between GPUs.
 *
 * The devices also give memory back ahead of the need, once they use more than
 * device_mem_evict_upper percent of it (see the proactive eviction in
 * device_gpu.c). With a threshold low enough, that is what keeps the devices
 * from running dry, and the test can insist that it did:
 *   --expect-proactive          fail unless clean copies were evicted, and dirty ones
 *                               written back, ahead of the need
 *   --expect-evict-params U L   fail unless device_mem_evict_upper is U and
 *                               device_mem_evict_lower is L once the parameters
 *                               are read, whatever was asked for (they are clamped
 *                               to [0,100], and swapped if L > U)
 * Whatever the options, the test checks that no write-back is left in flight
 * when the devices are idle, and that the threshold of every device is still
 * between the two parameters.
 *
 * The test needs two CUDA devices, and skips (see SKIP_RETURN_CODE in
 * tests/CMakeLists.txt) when it has fewer.
 */

#include "parsec/runtime.h"
#include "tests/tests_data.h"
#include "parsec/mca/device/device.h"
#include "parsec/interfaces/dtd/insert_function.h"
#include "parsec/utils/debug.h"

#include <stdint.h>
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

#define NB_ARRAYS  48
#define ARRAY_LEN  64
#define NB_ROUNDS  60

static int TILE_FULL;
static double final_values[NB_ARRAYS];

static int init_on_host(parsec_execution_stream_t *es, parsec_task_t *this_task)
{
    double *host_array;
    int array_index;
    (void)es;
    parsec_dtd_unpack_args(this_task, &host_array, &array_index);
    for( int elem = 0; elem < ARRAY_LEN; elem++ ) host_array[elem] = array_index;
    return PARSEC_HOOK_RETURN_DONE;
}

static int read_on_host(parsec_execution_stream_t *es, parsec_task_t *this_task)
{
    double *host_array;
    int array_index;
    (void)es;
    parsec_dtd_unpack_args(this_task, &host_array, &array_index);
    final_values[array_index] = host_array[0];
    return PARSEC_HOOK_RETURN_DONE;
}

#if defined(PARSEC_HAVE_DEV_CUDA_SUPPORT)
static int update_on_cuda(parsec_device_gpu_module_t *gpu_device,
                          parsec_gpu_task_t *gpu_task,
                          parsec_gpu_exec_stream_t *gpu_stream)
{
    parsec_task_t *this_task = gpu_task->ec;
    void *host_out, *host_in_a, *host_in_b;
    double staging[ARRAY_LEN], first_a, first_b;
    (void)gpu_device; (void)gpu_stream;

    parsec_dtd_unpack_args(this_task, &host_out, &host_in_a, &host_in_b);
    double *dev_out  = parsec_dtd_get_dev_ptr(this_task, 0);
    double *dev_in_a = parsec_dtd_get_dev_ptr(this_task, 1);
    double *dev_in_b = parsec_dtd_get_dev_ptr(this_task, 2);

    cudaMemcpy(&first_a, dev_in_a, sizeof(double), cudaMemcpyDeviceToHost);
    cudaMemcpy(&first_b, dev_in_b, sizeof(double), cudaMemcpyDeviceToHost);
    cudaMemcpy(staging, dev_out, ARRAY_LEN * sizeof(double), cudaMemcpyDeviceToHost);
    for( int elem = 0; elem < ARRAY_LEN; elem++ ) staging[elem] += first_a + first_b;
    cudaMemcpy(dev_out, staging, ARRAY_LEN * sizeof(double), cudaMemcpyHostToDevice);
    return PARSEC_HOOK_RETURN_DONE;
}
#endif  /* defined(PARSEC_HAVE_DEV_CUDA_SUPPORT) */

/** Remove the argument at position @p index, and the @p count - 1 that follow it. */
static void remove_args(int *argc, char **argv, int index, int count)
{
    for( int arg = index; arg + count < *argc; arg++ ) argv[arg] = argv[arg + count];
    *argc -= count;
}

int main(int argc, char **argv)
{
    int rank = 0, provided, nb_gpus = 0;
    long nb_wrong = 0;
    int scenario_missed = 0;
    int expect_proactive = 0, expect_params = 0, expected_upper = 0, expected_lower = 0;
    parsec_context_t *parsec;

    for( int arg = 1; arg < argc; ) {
        if( 0 == strcmp(argv[arg], "--expect-proactive") ) {
            expect_proactive = 1;
            remove_args(&argc, argv, arg, 1);
        } else if( (0 == strcmp(argv[arg], "--expect-evict-params")) && (arg + 2 < argc) ) {
            expect_params = 1;
            expected_upper = atoi(argv[arg + 1]);
            expected_lower = atoi(argv[arg + 2]);
            remove_args(&argc, argv, arg, 3);
        } else {
            arg++;
        }
    }

#if defined(PARSEC_HAVE_MPI)
    MPI_Init_thread(&argc, &argv, MPI_THREAD_SERIALIZED, &provided);
    MPI_Comm_rank(MPI_COMM_WORLD, &rank);
#endif  /* defined(PARSEC_HAVE_MPI) */
    (void)provided;

    parsec = parsec_init(-1, &argc, &argv);
    if( NULL == parsec ) exit(-1);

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
    /* The program: round after round, every array is updated from two others. */
    double expected[NB_ARRAYS];
    for( int array_index = 0; array_index < NB_ARRAYS; array_index++ ) expected[array_index] = array_index;
    for( int round = 0; round < NB_ROUNDS; round++ ) {
        for( int array_index = 0; array_index < NB_ARRAYS; array_index++ ) {
            int in_a = (array_index + 1 + round % 5) % NB_ARRAYS;
            int in_b = (array_index + 7 + round % 3) % NB_ARRAYS;
            expected[array_index] += expected[in_a] + expected[in_b];
        }
    }

    parsec_arena_datatype_t *array_adt = parsec_matrix_adt_new_rect(parsec_datatype_double_t, ARRAY_LEN, 1, ARRAY_LEN);
    parsec_dtd_attach_arena_datatype(parsec, array_adt, &TILE_FULL);

    parsec_dtd_tile_t *tiles[NB_ARRAYS];
    parsec_taskpool_t *dtd_tp = parsec_dtd_taskpool_new();
    parsec_context_add_taskpool(parsec, dtd_tp);
    parsec_context_start(parsec);

    /* The statistics count since the start of the run: keep the ones before the first task */
    uint64_t *stats_before = NULL, *stats_after = NULL;
    parsec_devices_save_statistics(&stats_before);

    parsec_task_class_t *init_tc = parsec_dtd_create_task_class(dtd_tp, "init",
            PASSED_BY_REF, PARSEC_OUTPUT | TILE_FULL | PARSEC_AFFINITY,
            sizeof(int), PARSEC_VALUE,
            PARSEC_DTD_ARG_END);
    parsec_dtd_task_class_add_chore(dtd_tp, init_tc, PARSEC_DEV_CPU, init_on_host);
    parsec_task_class_t *update_tc = parsec_dtd_create_task_class(dtd_tp, "update",
            PASSED_BY_REF, PARSEC_INOUT | TILE_FULL | PARSEC_AFFINITY,
            PASSED_BY_REF, PARSEC_INPUT | TILE_FULL,
            PASSED_BY_REF, PARSEC_INPUT | TILE_FULL,
            PARSEC_DTD_ARG_END);
    parsec_dtd_task_class_add_chore(dtd_tp, update_tc, PARSEC_DEV_CUDA, update_on_cuda);
    parsec_task_class_t *read_tc = parsec_dtd_create_task_class(dtd_tp, "read",
            PASSED_BY_REF, PARSEC_INPUT | TILE_FULL | PARSEC_AFFINITY,
            sizeof(int), PARSEC_VALUE,
            PARSEC_DTD_ARG_END);
    parsec_dtd_task_class_add_chore(dtd_tp, read_tc, PARSEC_DEV_CPU, read_on_host);

    for( int array_index = 0; array_index < NB_ARRAYS; array_index++ ) {
        tiles[array_index] = parsec_dtd_tile_new(dtd_tp, 0);
        parsec_dtd_insert_task_with_task_class(dtd_tp, init_tc, 0, PARSEC_DEV_CPU,
                PARSEC_DTD_EMPTY_FLAG, tiles[array_index],
                PARSEC_DTD_EMPTY_FLAG, &array_index,
                PARSEC_DTD_ARG_END);
    }
    for( int round = 0; round < NB_ROUNDS; round++ ) {
        for( int array_index = 0; array_index < NB_ARRAYS; array_index++ ) {
            int in_a = (array_index + 1 + round % 5) % NB_ARRAYS;
            int in_b = (array_index + 7 + round % 3) % NB_ARRAYS;
            parsec_dtd_insert_task_with_task_class(dtd_tp, update_tc, 0, PARSEC_DEV_CUDA,
                    PARSEC_DTD_EMPTY_FLAG, tiles[array_index],
                    PARSEC_DTD_EMPTY_FLAG, tiles[in_a],
                    PARSEC_DTD_EMPTY_FLAG, tiles[in_b],
                    PARSEC_DTD_ARG_END);
        }
    }
    for( int array_index = 0; array_index < NB_ARRAYS; array_index++ ) {
        parsec_dtd_insert_task_with_task_class(dtd_tp, read_tc, 0, PARSEC_DEV_CPU,
                PARSEC_DTD_EMPTY_FLAG, tiles[array_index],
                PARSEC_DTD_EMPTY_FLAG, &array_index,
                PARSEC_DTD_ARG_END);
        parsec_dtd_data_flush(dtd_tp, tiles[array_index]);
    }
    parsec_taskpool_wait(dtd_tp);
    parsec_context_wait(parsec);
    parsec_devices_save_statistics(&stats_after);

    /* Did the run do what it is meant to cover? */
    uint64_t evictions = 0, device_to_device = 0, proactive_evictions = 0, proactive_out = 0;
    int peer_capable = 0;
    for( uint32_t dev_index = 0; dev_index < parsec_nb_devices; dev_index++ ) {
        parsec_device_module_t *device = parsec_mca_device_get(dev_index);
        if( (NULL == device) || (PARSEC_DEV_CUDA != device->type) ) continue;
#define STAT_DELTA(stat) (stats_after[(stat) * parsec_nb_devices + dev_index] - stats_before[(stat) * parsec_nb_devices + dev_index])
        evictions        += STAT_DELTA(PARSEC_DEVICE_STAT_EVICTIONS);
        device_to_device += STAT_DELTA(PARSEC_DEVICE_STAT_TRANSFER_D2D);
        proactive_evictions += STAT_DELTA(PARSEC_DEVICE_STAT_PROACTIVE_EVICTIONS);
        proactive_out       += STAT_DELTA(PARSEC_DEVICE_STAT_PROACTIVE_OUT);
#undef STAT_DELTA
        /* The devices are idle: nothing is on its way to the host, and the adaptive threshold
         * stayed within what the parameters allow. */
        parsec_device_gpu_module_t *gpu_device = (parsec_device_gpu_module_t *)device;
        if( (0 != gpu_device->mem_evict_in_flight_copies) || (0 != gpu_device->mem_evict_in_flight) ) {
            printf("device %u still counts %d copies (%zu bytes) of write-back in flight although it is idle\n",
                   dev_index, gpu_device->mem_evict_in_flight_copies, gpu_device->mem_evict_in_flight);
            scenario_missed = 1;
        }
        if( (gpu_device->mem_evict_threshold < parsec_gpu_mem_evict_lower) ||
            (gpu_device->mem_evict_threshold > parsec_gpu_mem_evict_upper) ) {
            printf("device %u has an eviction threshold of %d%%, outside of [%d,%d]\n",
                   dev_index, gpu_device->mem_evict_threshold, parsec_gpu_mem_evict_lower, parsec_gpu_mem_evict_upper);
            scenario_missed = 1;
        }
        /* The mask has a bit for the device itself, and one for each peer it can read from */
        if( ((parsec_device_gpu_module_t *)device)->peer_access_mask & ~(1 << dev_index) ) peer_capable = 1;
    }
    if( 0 == evictions + proactive_evictions ) {
        printf("no memory was reclaimed: the devices were not under memory pressure "
               "(is device_cuda_memory_number_of_blocks small enough for %d arrays?)\n", NB_ARRAYS);
        scenario_missed = 1;
    }
    if( expect_proactive && (0 == proactive_evictions) ) {
        printf("no clean copy was evicted ahead of the need (is device_mem_evict_upper low enough?)\n");
        scenario_missed = 1;
    }
    if( expect_proactive && (0 == proactive_out) ) {
        printf("no dirty copy was written back ahead of the need (is device_mem_evict_upper low enough?)\n");
        scenario_missed = 1;
    }
    if( expect_params && ((expected_upper != parsec_gpu_mem_evict_upper) || (expected_lower != parsec_gpu_mem_evict_lower)) ) {
        printf("device_mem_evict_upper/lower are %d/%d, expected %d/%d\n",
               parsec_gpu_mem_evict_upper, parsec_gpu_mem_evict_lower, expected_upper, expected_lower);
        scenario_missed = 1;
    }
    if( peer_capable && (0 == device_to_device) ) {
        printf("no copy went from one GPU to another although they can reach each other\n");
        scenario_missed = 1;
    }
    if( scenario_missed && (0 == rank) ) {
        parsec_devices_print_statistics(parsec, stats_before);  /* what the run did, to explain the failure */
    }
    parsec_devices_free_statistics(&stats_before);
    parsec_devices_free_statistics(&stats_after);

    for( int array_index = 0; array_index < NB_ARRAYS; array_index++ ) {
        double observed = final_values[array_index];
        if( observed != expected[array_index] ) {
            if( nb_wrong < 4 ) {
                printf("array %d holds %g, expected %g\n", array_index, observed, expected[array_index]);
            }
            nb_wrong++;
        }
    }
    parsec_dtd_task_class_release(dtd_tp, init_tc);
    parsec_dtd_task_class_release(dtd_tp, update_tc);
    parsec_dtd_task_class_release(dtd_tp, read_tc);
    parsec_taskpool_free(dtd_tp);
    parsec_dtd_free_arena_datatype(parsec, TILE_FULL);
    if( 0 == rank ) {
        printf("%s: %ld of %d arrays wrong, %d rounds on %d GPUs, %llu evictions on demand, %llu ahead of the need "
               "(%llu bytes written back ahead of the need), %llu bytes between GPUs\n",
               (0 == nb_wrong) && !scenario_missed ? "PASSED" : "FAILED", nb_wrong, NB_ARRAYS, NB_ROUNDS, nb_gpus,
               (unsigned long long)evictions, (unsigned long long)proactive_evictions,
               (unsigned long long)proactive_out, (unsigned long long)device_to_device);
    }
#endif  /* defined(PARSEC_HAVE_DEV_CUDA_SUPPORT) */

    parsec_fini(&parsec);
#if defined(PARSEC_HAVE_MPI)
    MPI_Finalize();
#endif  /* defined(PARSEC_HAVE_MPI) */
    return (nb_wrong || scenario_missed) ? -1 : 0;
}
