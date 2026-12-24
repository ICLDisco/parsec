/*
 * Copyright (c) 2026      NVIDIA Corporation.  All rights reserved.
 */

/* A writer on a GPU must not change a tile while a message to another rank
 * still reads it.
 *
 * Adapted from the dtd_test_gpu_remote_reader of QingleiCao/parsec#36.
 *
 * Rank 0 owns the tiles and runs their writers on its GPU. Per tile:
 *
 *   W1  on rank 0, on the GPU:   tile += 1
 *   R   on every other rank, on the CPU: reads the tile, must see 1
 *   W2  on rank 0, on the GPU:   tile += 1, pushed out for the flush
 *
 * W2 has to wait for the message that carries the tile to the other ranks,
 * which reads the copy W1 wrote. The other ranks insert their tasks DELAY_MS
 * late. A receiver asks for a tile only once the task that reads it is
 * inserted, and the tiles are larger than the short message limit, so the
 * message reads the tile on rank 0 at least DELAY_MS after W1 completed. W2 is
 * inserted on rank 0 long before that: a W2 that the message does not hold back
 * overwrites the tile first, and R sees 2.
 *
 * When the communication engine of rank 0 can read the memory of the GPU, W1
 * does not push its flow out, and the message reads the copy W1 wrote on the
 * GPU. When it cannot, W1 pushes the flow out (the way to hand a flow written
 * on a GPU to a consumer that reads host memory), and the message reads the
 * host copy. The test reports which of the two it checked.
 *
 * usage: dtd_gpu_remote_reader [tiles [ints per tile [delay in ms]]] [-- PaRSEC options]
 */

#include "parsec/runtime.h"

#include <assert.h>
#include <stdlib.h>
#include <stdio.h>
#include <string.h>
#include <time.h>
#include <cuda_runtime.h>

#include "tests/tests_data.h"
#include "tests/tests_runtime.h"
#include "parsec/interfaces/dtd/insert_function_internal.h"
#include "parsec/mca/device/cuda/device_cuda.h"
#include "parsec/parsec_comm_engine.h"
#include "parsec/utils/debug.h"
#include "parsec/data_dist/matrix/two_dim_rectangle_cyclic.h"

#define DEFAULT_NB_TILES          8
#define DEFAULT_INTS_PER_TILE     16384   /* 64 KB: well above the short message limit */
#define DEFAULT_DELAY_MS          200
/* The code that parsec_addtest_cmd() in tests/CMakeLists.txt gives ctest as
 * SKIP_RETURN_CODE. */
#define SKIPPED_RETURN_CODE       10

static int ints_per_tile = DEFAULT_INTS_PER_TILE;
static int32_t count_read, count_after_second, count_before_first;

static int read_kernel(parsec_execution_stream_t *es, parsec_task_t *this_task,
                       parsec_body_args_t *args)
{
    int where, *data, after = 0, before = 0;
    (void)es; (void)args;

    parsec_dtd_unpack_args(this_task, &where, &data);
    for( int i = 0; i < ints_per_tile; i++ ) {
        after  |= (data[i] > 1);
        before |= (data[i] < 1);
    }
    (void)parsec_atomic_fetch_inc_int32(&count_read);
    if( after )  (void)parsec_atomic_fetch_inc_int32(&count_after_second);
    if( before ) (void)parsec_atomic_fetch_inc_int32(&count_before_first);
    return PARSEC_HOOK_RETURN_DONE;
}

static int gpu_write_kernel(parsec_execution_stream_t *es, parsec_task_t *this_task,
                            parsec_body_args_t *args)
{
    parsec_gpu_exec_stream_t *gpu_stream = args->gpu.stream;
    (void)es;
    cudaStream_t stream = ((parsec_cuda_exec_stream_t *)gpu_stream)->cuda_stream;
    size_t bytes = (size_t)ints_per_tile * sizeof(int);
    int tile, *dev, *host, rc = PARSEC_HOOK_RETURN_DONE;

    /* The flow unpacks as the memory on the device */
    parsec_dtd_unpack_args(this_task, &tile, &dev);
    host = (int *)malloc(bytes);
    if( (NULL == host) ||
        (cudaSuccess != cudaMemcpyAsync(host, dev, bytes, cudaMemcpyDeviceToHost, stream)) ||
        (cudaSuccess != cudaStreamSynchronize(stream)) ) {
        free(host);
        return PARSEC_HOOK_RETURN_ERROR;
    }
    for( int i = 0; i < ints_per_tile; i++ ) host[i] += 1;
    if( (cudaSuccess != cudaMemcpyAsync(dev, host, bytes, cudaMemcpyHostToDevice, stream)) ||
        (cudaSuccess != cudaStreamSynchronize(stream)) ) {
        rc = PARSEC_HOOK_RETURN_ERROR;
    }
    free(host);
    return rc;
}

int main(int argc, char **argv)
{
    parsec_context_t *parsec;
    int rank, world, rc, failed = 0, nb_gpus = 0, wrong_tiles = 0, expected_reads = 0;
    int nb_tiles = DEFAULT_NB_TILES, delay_ms = DEFAULT_DELAY_MS, TILE_FULL;
    parsec_tiled_matrix_t *dcA;
    parsec_arena_datatype_t *adt;

    /* The options of the test come first, those of PaRSEC after a -- */
    int nargs = argc, pargc = argc;
    char **pargv = argv;
    for( int i = 1; i < argc; i++ ) {
        if( 0 == strcmp(argv[i], "--") ) { nargs = i; pargc = argc - i; pargv = argv + i; break; }
    }
    if( nargs > 1 ) nb_tiles = atoi(argv[1]);
    if( nargs > 2 ) ints_per_tile = atoi(argv[2]);
    if( nargs > 3 ) delay_ms = atoi(argv[3]);
    if( (nb_tiles < 1) || (ints_per_tile < 1) || (delay_ms < 0) ) {
        fprintf(stderr, "usage: %s [tiles [ints per tile [delay in ms]]] [-- PaRSEC options]\n", argv[0]);
        return 1;
    }

    rc = parsec_tests_context_init(-1, PARSEC_TEST_THREAD_SERIALIZED, &pargc, &pargv, &parsec, &rank, &world);
    PARSEC_CHECK_ERROR(rc, "parsec_tests_context_init");

    for( unsigned int i = 0; i < parsec_nb_devices; i++ ) {
        parsec_device_module_t *dev = parsec_mca_device_get(i);
        if( (NULL != dev) && (PARSEC_DEV_CUDA & dev->type) ) nb_gpus++;
    }
    /* Rank 0 runs the writers on its GPU, and its engine decides what the message reads */
    int skip = (world < 2) || ((0 == rank) && (0 == nb_gpus));
    int host_only = (0 == rank) && !(parsec_comm_buffer_device_types & PARSEC_DEV_CUDA);
    rc = parsec_tests_allreduce(parsec, NULL, &skip, 1, parsec_datatype_int_t, PARSEC_TESTS_REDUCE_SUM);
    PARSEC_CHECK_ERROR(rc, "parsec_tests_allreduce");
    rc = parsec_tests_allreduce(parsec, NULL, &host_only, 1, parsec_datatype_int_t, PARSEC_TESTS_REDUCE_SUM);
    PARSEC_CHECK_ERROR(rc, "parsec_tests_allreduce");
    if( skip ) {
        if( 0 == rank )
            printf("this test needs two ranks or more and a GPU on rank 0; here %d ranks, %d GPUs on rank 0: skipped\n",
                   world, nb_gpus);
        rc = parsec_tests_context_fini(&parsec);
        PARSEC_CHECK_ERROR(rc, "parsec_tests_context_fini");
        return (0 == rank) ? SKIPPED_RETURN_CODE : 0;
    }

    parsec_taskpool_t *dtd_tp = parsec_dtd_taskpool_new();
    adt = parsec_matrix_adt_new_rect(parsec_datatype_int32_t, ints_per_tile, 1, ints_per_tile);
    parsec_dtd_attach_arena_datatype(parsec, adt, &TILE_FULL);
    /* Tile t * world is on rank 0 */
    dcA = create_and_distribute_data(rank, world, ints_per_tile, nb_tiles * world);
    memset(((parsec_matrix_block_cyclic_t *)dcA)->mat, 0,
           (size_t)dcA->nb_local_tiles * (size_t)dcA->bsiz * (size_t)parsec_datadist_getsizeoftype(dcA->mtype));
    parsec_data_collection_set_key((parsec_data_collection_t *)dcA, "A");
    parsec_data_collection_t *A = (parsec_data_collection_t *)dcA;
    parsec_dtd_data_collection_init(A);

    rc = parsec_context_add_taskpool(parsec, dtd_tp);
    PARSEC_CHECK_ERROR(rc, "parsec_context_add_taskpool");
    rc = parsec_context_start(parsec);
    PARSEC_CHECK_ERROR(rc, "parsec_context_start");

    parsec_task_class_t *write_tc = parsec_dtd_create_task_class(dtd_tp, "Write",
                                        sizeof(int), PARSEC_VALUE,
                                        PASSED_BY_REF, PARSEC_INOUT | TILE_FULL | PARSEC_AFFINITY,
                                        PARSEC_DTD_ARG_END);
    parsec_dtd_task_class_add_chore(dtd_tp, write_tc, PARSEC_DEV_CUDA, gpu_write_kernel);
    parsec_task_class_t *read_tc = parsec_dtd_create_task_class(dtd_tp, "Read",
                                        sizeof(int), PARSEC_VALUE | PARSEC_AFFINITY,
                                        PASSED_BY_REF, PARSEC_INPUT | TILE_FULL,
                                        PARSEC_DTD_ARG_END);
    parsec_dtd_task_class_add_chore(dtd_tp, read_tc, PARSEC_DEV_CPU, read_kernel);

    if( 0 != rank ) {
        struct timespec delay = { delay_ms / 1000, (long)(delay_ms % 1000) * 1000000 };
        nanosleep(&delay, NULL);
    }
    for( int t = 0; t < nb_tiles; t++ ) {
        int key = A->data_key(A, t * world, 0);
        parsec_dtd_tile_t *tile = PARSEC_DTD_TILE_OF_KEY(A, key);
        assert(0 == A->rank_of_key(A, key));

        parsec_dtd_insert_task_with_task_class(dtd_tp, write_tc, 0, PARSEC_DEV_CUDA,
                                               PARSEC_DTD_EMPTY_FLAG, &t,
                                               host_only ? PARSEC_PUSHOUT : PARSEC_DTD_EMPTY_FLAG, tile,
                                               PARSEC_DTD_ARG_END);
        for( int where = 1; where < world; where++ ) {
            if( where == rank ) expected_reads++;
            parsec_dtd_insert_task_with_task_class(dtd_tp, read_tc, 0, PARSEC_DEV_CPU,
                                                   PARSEC_DTD_EMPTY_FLAG, &where,
                                                   PARSEC_DTD_EMPTY_FLAG, tile,
                                                   PARSEC_DTD_ARG_END);
        }
        parsec_dtd_insert_task_with_task_class(dtd_tp, write_tc, 0, PARSEC_DEV_CUDA,
                                               PARSEC_DTD_EMPTY_FLAG, &t,
                                               PARSEC_PUSHOUT, tile,
                                               PARSEC_DTD_ARG_END);
    }
    parsec_dtd_data_flush_all(dtd_tp, A);
    rc = parsec_taskpool_wait(dtd_tp);
    PARSEC_CHECK_ERROR(rc, "parsec_taskpool_wait");
    rc = parsec_context_wait(parsec);
    PARSEC_CHECK_ERROR(rc, "parsec_context_wait");

    if( 0 == rank ) {
        for( int t = 0; t < nb_tiles; t++ ) {
            parsec_data_t *data = A->data_of_key(A, A->data_key(A, t * world, 0));
            int *ptr = PARSEC_DATA_COPY_GET_PTR(parsec_data_get_copy(data, 0));
            for( int i = 0; i < ints_per_tile; i++ ) {
                if( 2 != ptr[i] ) { wrong_tiles++; break; }
            }
        }
    }
    failed = (count_after_second != 0) || (count_before_first != 0) || (count_read != expected_reads) || (wrong_tiles != 0);
    printf("rank %d of %d: %d of %d readers ran here, %d saw the tile after the second writer changed it, "
           "%d before the first writer; %d tiles without the final value; the message read %s: %s\n",
           rank, world, count_read, expected_reads, count_after_second, count_before_first, wrong_tiles,
           host_only ? "host memory (the first writer pushed out)" : "the memory of the GPU",
           failed ? "FAILED" : "passed");

    /* Only rank 0 reports a failure through its exit code: a launcher seeing
     * several ranks fail at once can get stuck tearing the job down. */
    rc = parsec_tests_allreduce(parsec, NULL, &failed, 1, parsec_datatype_int_t, PARSEC_TESTS_REDUCE_SUM);
    PARSEC_CHECK_ERROR(rc, "parsec_tests_allreduce");

    parsec_dtd_task_class_release(dtd_tp, write_tc);
    parsec_dtd_task_class_release(dtd_tp, read_tc);
    parsec_taskpool_free(dtd_tp);
    parsec_dtd_data_collection_fini(A);
    free_data(dcA);
    parsec_dtd_free_arena_datatype(parsec, TILE_FULL);
    rc = parsec_tests_context_fini(&parsec);
    PARSEC_CHECK_ERROR(rc, "parsec_tests_context_fini");
    if( 0 != rank ) return 0;
    return failed ? 1 : 0;
}
