/*
 * Copyright (c) 2026      NVIDIA Corporation.  All rights reserved.
 */

/**
 * Write-after-read on one piece of data, over many iterations.
 *
 * Each iteration of the loop writes an array, and then lets a varying number of
 * tasks read it, before the next iteration writes it again:
 *
 *      W(1)  R R R .. R  W(2)  R R .. R  W(3)  ...
 *
 * Writer k expects to find k-1 in every element, and leaves k. The readers of
 * iteration k read the array, hold on to it for a moment, and read it again.
 * Everything that goes wrong shows up as one of
 *
 *   - a reader that finds an iteration other than its own (the writer before it
 *     was late, or the one after it was early),
 *   - a reader whose array changed while it held it (a writer started while
 *     readers were still there),
 *   - a writer that started while a reader on this process was inside its body,
 *   - a writer that did not find the array its predecessor left.
 *
 * Tasks run on the host or on a GPU, depending on the options, so that the
 * readers of one iteration may be spread over the host and several devices, and
 * with more than one process the readers and the writers move between them.
 *
 *   -- -n <iterations>  how many writes of each array (default 30)
 *      -r <readers>     most readers between two writes (default 12)
 *      -t <arrays>      how many arrays are used in an interleaved way (default 2)
 *      -w cpu|gpu|mix   where the writers run (default cpu)
 *      -d cpu|gpu|mix   where the readers run (default cpu)
 *      -h <scale>       multiplies the time readers hold the array; 0 makes them
 *                       as short as possible, which measures the cost of the
 *                       bookkeeping (default 1)
 */

#include "parsec/runtime.h"
#include "tests/tests_data.h"
#include "tests/tests_runtime.h"
#include "parsec/mca/device/device.h"
#include "parsec/interfaces/dtd/insert_function.h"
#include "parsec/interfaces/dtd/insert_function_internal.h"
#include "parsec/utils/debug.h"

#include <stdio.h>
#include <stdlib.h>
#include <string.h>
#include <unistd.h>
#include <sys/time.h>

#if defined(PARSEC_HAVE_DEV_CUDA_SUPPORT)
#include <cuda_runtime.h>
#include "parsec/mca/device/device_gpu.h"
#include "parsec/mca/device/cuda/device_cuda.h"
#endif  /* defined(PARSEC_HAVE_DEV_CUDA_SUPPORT) */

#define ARRAY_LEN 16
#define MAX_ARRAYS 8

typedef enum { WHERE_CPU, WHERE_GPU, WHERE_MIX } placement_t;

static int TILE_FULL;

/* What went wrong, counted on the process where it was seen. */
static volatile int32_t reader_found_other_iteration = 0;
static volatile int32_t reader_array_changed        = 0;
static volatile int32_t writer_started_among_readers = 0;
static volatile int32_t writer_found_other_value    = 0;
static volatile int32_t nb_readers_run              = 0;
static volatile int32_t nb_writers_run              = 0;

/* The readers of each array that are inside their body on this process right now. */
static volatile int32_t readers_inside[MAX_ARRAYS];

static int all_elements_are(const int *values, int wanted)
{
    for( int elem = 0; elem < ARRAY_LEN; elem++ ) {
        if( values[elem] != wanted ) return 0;
    }
    return 1;
}

static void do_the_write(const int *values_found, int *values_left, int array_index, int iteration)
{
    if( readers_inside[array_index] > 0 ) {
        (void)parsec_atomic_fetch_inc_int32(&writer_started_among_readers);
    }
    if( !all_elements_are(values_found, iteration - 1) ) {
        (void)parsec_atomic_fetch_inc_int32(&writer_found_other_value);
    }
    for( int elem = 0; elem < ARRAY_LEN; elem++ ) values_left[elem] = iteration;
    (void)parsec_atomic_fetch_inc_int32(&nb_writers_run);
}

static void do_the_read_begin(const int *values, int array_index, int iteration)
{
    (void)parsec_atomic_fetch_inc_int32(&readers_inside[array_index]);
    if( !all_elements_are(values, iteration) ) {
        (void)parsec_atomic_fetch_inc_int32(&reader_found_other_iteration);
    }
}

static void do_the_read_end(const int *values, int array_index, int iteration)
{
    if( !all_elements_are(values, iteration) ) {
        (void)parsec_atomic_fetch_inc_int32(&reader_array_changed);
    }
    (void)parsec_atomic_fetch_dec_int32(&readers_inside[array_index]);
    (void)parsec_atomic_fetch_inc_int32(&nb_readers_run);
}

static int init_on_host(parsec_execution_stream_t *es, parsec_task_t *this_task)
{
    int *array, exec_rank, array_index, iteration, hold_us;
    (void)es;
    parsec_dtd_unpack_args(this_task, &exec_rank, &array, &array_index, &iteration, &hold_us);
    for( int elem = 0; elem < ARRAY_LEN; elem++ ) array[elem] = 0;
    return PARSEC_HOOK_RETURN_DONE;
}

static int write_on_host(parsec_execution_stream_t *es, parsec_task_t *this_task)
{
    int *array, exec_rank, array_index, iteration, hold_us;
    (void)es;
    parsec_dtd_unpack_args(this_task, &exec_rank, &array, &array_index, &iteration, &hold_us);
    do_the_write(array, array, array_index, iteration);
    return PARSEC_HOOK_RETURN_DONE;
}

static int read_on_host(parsec_execution_stream_t *es, parsec_task_t *this_task)
{
    int *array, exec_rank, array_index, iteration, hold_us;
    (void)es;
    parsec_dtd_unpack_args(this_task, &exec_rank, &array, &array_index, &iteration, &hold_us);
    do_the_read_begin(array, array_index, iteration);
    usleep(hold_us);
    do_the_read_end(array, array_index, iteration);
    return PARSEC_HOOK_RETURN_DONE;
}

#if defined(PARSEC_HAVE_DEV_CUDA_SUPPORT)
static int write_on_cuda(parsec_device_gpu_module_t *gpu_device,
                         parsec_gpu_task_t *gpu_task,
                         parsec_gpu_exec_stream_t *gpu_stream)
{
    parsec_task_t *this_task = gpu_task->ec;
    int *host_array, exec_rank, array_index, iteration, hold_us;
    int staging[ARRAY_LEN], left[ARRAY_LEN];
    (void)gpu_device; (void)gpu_stream;

    parsec_dtd_unpack_args(this_task, &exec_rank, &host_array, &array_index, &iteration, &hold_us);
    int *device_array = parsec_dtd_get_dev_ptr(this_task, 0);

    cudaMemcpy(staging, device_array, sizeof(staging), cudaMemcpyDeviceToHost);
    do_the_write(staging, left, array_index, iteration);
    cudaMemcpy(device_array, left, sizeof(left), cudaMemcpyHostToDevice);
    return PARSEC_HOOK_RETURN_DONE;
}

static int read_on_cuda(parsec_device_gpu_module_t *gpu_device,
                        parsec_gpu_task_t *gpu_task,
                        parsec_gpu_exec_stream_t *gpu_stream)
{
    parsec_task_t *this_task = gpu_task->ec;
    int *host_array, exec_rank, array_index, iteration, hold_us;
    int staging[ARRAY_LEN];
    (void)gpu_device; (void)gpu_stream;

    parsec_dtd_unpack_args(this_task, &exec_rank, &host_array, &array_index, &iteration, &hold_us);
    int *device_array = parsec_dtd_get_dev_ptr(this_task, 0);

    cudaMemcpy(staging, device_array, sizeof(staging), cudaMemcpyDeviceToHost);
    do_the_read_begin(staging, array_index, iteration);
    usleep(hold_us);
    cudaMemcpy(staging, device_array, sizeof(staging), cudaMemcpyDeviceToHost);
    do_the_read_end(staging, array_index, iteration);
    return PARSEC_HOOK_RETURN_DONE;
}
#endif  /* defined(PARSEC_HAVE_DEV_CUDA_SUPPORT) */

static placement_t parse_placement(const char *name)
{
    if( 0 == strcmp(name, "gpu") ) return WHERE_GPU;
    if( 0 == strcmp(name, "mix") ) return WHERE_MIX;
    return WHERE_CPU;
}

static parsec_task_class_t *make_task_class(parsec_taskpool_t *dtd_tp, const char *name, int tile_access)
{
    return parsec_dtd_create_task_class(dtd_tp, name,
            sizeof(int), PARSEC_VALUE | PARSEC_AFFINITY,
            PASSED_BY_REF, tile_access | TILE_FULL,
            sizeof(int), PARSEC_VALUE,
            sizeof(int), PARSEC_VALUE,
            sizeof(int), PARSEC_VALUE,
            PARSEC_DTD_ARG_END);
}

static void insert(parsec_taskpool_t *dtd_tp, parsec_task_class_t *task_class, int device_type,
                   int exec_rank, parsec_dtd_tile_t *tile, int array_index, int iteration, int hold_us)
{
    parsec_dtd_insert_task_with_task_class(dtd_tp, task_class, 0, device_type,
            PARSEC_DTD_EMPTY_FLAG, &exec_rank,
            PARSEC_DTD_EMPTY_FLAG, tile,
            PARSEC_DTD_EMPTY_FLAG, &array_index,
            PARSEC_DTD_EMPTY_FLAG, &iteration,
            PARSEC_DTD_EMPTY_FLAG, &hold_us,
            PARSEC_DTD_ARG_END);
}

int main(int argc, char **argv)
{
    parsec_context_t *parsec;
    int rank, world, rc;
    int nb_iterations = 30, max_readers = 12, nb_arrays = 2, hold_scale = 1;
    placement_t where_writers = WHERE_CPU, where_readers = WHERE_CPU;

    rc = parsec_tests_context_init(2, PARSEC_TEST_THREAD_SERIALIZED, &argc, &argv, &parsec, &rank, &world);
    PARSEC_CHECK_ERROR(rc, "parsec_tests_context_init");

    for( int arg_index = 1; arg_index + 1 < argc; arg_index++ ) {
        if( 0 == strcmp(argv[arg_index], "-n") ) nb_iterations = atoi(argv[arg_index + 1]);
        if( 0 == strcmp(argv[arg_index], "-r") ) max_readers   = atoi(argv[arg_index + 1]);
        if( 0 == strcmp(argv[arg_index], "-h") ) hold_scale    = atoi(argv[arg_index + 1]);
        if( 0 == strcmp(argv[arg_index], "-t") ) nb_arrays     = atoi(argv[arg_index + 1]);
        if( 0 == strcmp(argv[arg_index], "-w") ) where_writers = parse_placement(argv[arg_index + 1]);
        if( 0 == strcmp(argv[arg_index], "-d") ) where_readers = parse_placement(argv[arg_index + 1]);
    }
    if( nb_arrays > MAX_ARRAYS ) nb_arrays = MAX_ARRAYS;

    if( (WHERE_CPU != where_writers) || (WHERE_CPU != where_readers) ) {
        int nb_gpus = 0;
        for( unsigned int dev_index = 0; dev_index < parsec_nb_devices; dev_index++ ) {
            if( PARSEC_DEV_CUDA == parsec_mca_device_get(dev_index)->type ) nb_gpus++;
        }
#if !defined(PARSEC_HAVE_DEV_CUDA_SUPPORT)
        nb_gpus = 0;
#endif
        if( nb_gpus < 1 ) {
            fprintf(stderr, "Warning: test disabled because it needs a CUDA device, and process %d of this run has none\n", rank);
            parsec_tests_context_fini(&parsec);
            /* A skip, not a pass: nothing was exercised (see SKIP_RETURN_CODE in tests/CMakeLists.txt). */
            return -PARSEC_ERR_DEVICE;
        }
    }

    parsec_arena_datatype_t *array_adt = parsec_matrix_adt_new_rect(parsec_datatype_int32_t, ARRAY_LEN, 1, ARRAY_LEN);
    parsec_dtd_attach_arena_datatype(parsec, array_adt, &TILE_FULL);

    parsec_taskpool_t *dtd_tp = parsec_dtd_taskpool_new();
    rc = parsec_context_add_taskpool(parsec, dtd_tp);
    PARSEC_CHECK_ERROR(rc, "parsec_context_add_taskpool");
    rc = parsec_context_start(parsec);
    PARSEC_CHECK_ERROR(rc, "parsec_context_start");

    parsec_task_class_t *init_class = make_task_class(dtd_tp, "init", PARSEC_OUTPUT);
    parsec_dtd_task_class_add_chore(dtd_tp, init_class, PARSEC_DEV_CPU, init_on_host);
    parsec_task_class_t *write_host_class = make_task_class(dtd_tp, "write_host", PARSEC_INOUT);
    parsec_dtd_task_class_add_chore(dtd_tp, write_host_class, PARSEC_DEV_CPU, write_on_host);
    parsec_task_class_t *read_host_class = make_task_class(dtd_tp, "read_host", PARSEC_INPUT);
    parsec_dtd_task_class_add_chore(dtd_tp, read_host_class, PARSEC_DEV_CPU, read_on_host);
    parsec_task_class_t *write_cuda_class = NULL, *read_cuda_class = NULL;
#if defined(PARSEC_HAVE_DEV_CUDA_SUPPORT)
    write_cuda_class = make_task_class(dtd_tp, "write_cuda", PARSEC_INOUT);
    parsec_dtd_task_class_add_chore(dtd_tp, write_cuda_class, PARSEC_DEV_CUDA, write_on_cuda);
    read_cuda_class = make_task_class(dtd_tp, "read_cuda", PARSEC_INPUT);
    parsec_dtd_task_class_add_chore(dtd_tp, read_cuda_class, PARSEC_DEV_CUDA, read_on_cuda);
#endif  /* defined(PARSEC_HAVE_DEV_CUDA_SUPPORT) */

    parsec_dtd_tile_t *tiles[MAX_ARRAYS];
    for( int array_index = 0; array_index < nb_arrays; array_index++ ) {
        tiles[array_index] = parsec_dtd_tile_new(dtd_tp, 0);
        /* The test looks at the array through the tile once everything is over. */
        parsec_dtd_tile_retain(tiles[array_index]);
        insert(dtd_tp, init_class, PARSEC_DEV_CPU, 0, tiles[array_index], array_index, 0, 0);
    }

    struct timeval time_start, time_end;
    gettimeofday(&time_start, NULL);
    int nb_readers_inserted = 0;
    for( int iteration = 1; iteration <= nb_iterations; iteration++ ) {
        for( int array_index = 0; array_index < nb_arrays; array_index++ ) {
            /* The writer moves between the processes, to move the data with it */
            int writer_rank = (iteration + array_index) % world;
            int writer_on_gpu = (WHERE_GPU == where_writers) || ((WHERE_MIX == where_writers) && (iteration & 1));
            if( writer_on_gpu ) {
                insert(dtd_tp, write_cuda_class, PARSEC_DEV_CUDA, writer_rank, tiles[array_index], array_index, iteration, 0);
            } else {
                insert(dtd_tp, write_host_class, PARSEC_DEV_CPU, writer_rank, tiles[array_index], array_index, iteration, 0);
            }

            /* Anything from no reader at all to max_readers, each holding the array for a different time. */
            int nb_readers = (iteration * 7 + array_index * 3) % (max_readers + 1);
            for( int reader = 0; reader < nb_readers; reader++ ) {
                int reader_rank = (iteration + reader) % world;
                int hold_us = hold_scale * (20 + 40 * ((iteration + reader) % 5));
                int reader_on_gpu = (WHERE_GPU == where_readers) || ((WHERE_MIX == where_readers) && (reader & 1));
                if( reader_on_gpu ) {
                    insert(dtd_tp, read_cuda_class, PARSEC_DEV_CUDA, reader_rank, tiles[array_index], array_index, iteration, hold_us);
                } else {
                    insert(dtd_tp, read_host_class, PARSEC_DEV_CPU, reader_rank, tiles[array_index], array_index, iteration, hold_us);
                }
                nb_readers_inserted++;
            }
        }
    }

    for( int array_index = 0; array_index < nb_arrays; array_index++ ) {
        parsec_dtd_data_flush(dtd_tp, tiles[array_index]);
    }
    rc = parsec_taskpool_wait(dtd_tp);
    PARSEC_CHECK_ERROR(rc, "parsec_taskpool_wait");
    rc = parsec_context_wait(parsec);
    PARSEC_CHECK_ERROR(rc, "parsec_context_wait");

    gettimeofday(&time_end, NULL);
    double elapsed = (time_end.tv_sec - time_start.tv_sec) + 1e-6 * (time_end.tv_usec - time_start.tv_usec);
    int nb_wrong = reader_found_other_iteration + reader_array_changed +
                   writer_started_among_readers + writer_found_other_value;
    if( 0 == rank ) {
        /* The last write has to have reached the owner of the arrays. */
        for( int array_index = 0; array_index < nb_arrays; array_index++ ) {
            const int *array = parsec_data_copy_get_ptr(tiles[array_index]->data_copy);
            if( !all_elements_are(array, nb_iterations) ) {
                printf("rank %d: array %d does not hold the last iteration (%d) after the flush\n",
                       rank, array_index, nb_iterations);
                nb_wrong++;
            }
        }
    }
    printf("rank %d: %d writers and %d readers run (%d readers inserted) in %.3f s. Wrong: readers found another iteration %d,"
           " array changed under a reader %d, writer started among readers %d, writer found another value %d\n",
           rank, nb_writers_run, nb_readers_run, nb_readers_inserted, elapsed,
           reader_found_other_iteration, reader_array_changed, writer_started_among_readers, writer_found_other_value);

    for( int array_index = 0; array_index < nb_arrays; array_index++ ) {
        parsec_dtd_tile_release(tiles[array_index]);
    }
    parsec_dtd_task_class_release(dtd_tp, init_class);
    parsec_dtd_task_class_release(dtd_tp, write_host_class);
    parsec_dtd_task_class_release(dtd_tp, read_host_class);
    if( NULL != write_cuda_class ) parsec_dtd_task_class_release(dtd_tp, write_cuda_class);
    if( NULL != read_cuda_class )  parsec_dtd_task_class_release(dtd_tp, read_cuda_class);
    parsec_taskpool_free(dtd_tp);
    parsec_dtd_free_arena_datatype(parsec, TILE_FULL);

    rc = parsec_tests_context_fini(&parsec);
    PARSEC_CHECK_ERROR(rc, "parsec_tests_context_fini");
    return (0 == nb_wrong) ? EXIT_SUCCESS : EXIT_FAILURE;
}
