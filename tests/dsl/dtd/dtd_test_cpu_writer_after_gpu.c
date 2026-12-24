/*
 * Copyright (c) 2026      The University of Tennessee and The University
 *                         of Tennessee Research Foundation.  All rights
 *                         reserved.
 */

/*
 * CPU tasks that write a tile behind a task that wrote it on a GPU.
 *
 * Per tile and round, a writer that runs on a GPU adds one to every element,
 * then CPU writers add one each: one PARSEC_INOUT writer, or with --atomic two
 * PARSEC_ATOMIC_WRITE writers (a run). They are inserted with
 * parsec_dtd_insert_task(), or with --chore through a task class with a CPU
 * chore. The next round's GPU writer must see what the CPU writers left: the
 * data has to go back from the GPU to the host before a CPU writer, and the
 * host copy has to be staged in again before the next GPU writer. A CPU writer
 * that leaves the data owned by the GPU loses its write: the GPU writer then
 * works on its own copy. The epilogue of a run (before the next round, and
 * before the flush at the end) must hand on what the run wrote, the host copy,
 * and not the GPU copy the run was handed: a Debug build checks it when the
 * epilogue executes on the CPU. The same check lets the second task of a run
 * find the host copy its sibling already wrote. With --remote the writers run on the
 * rank after the owner of the tile, where the data is a copy received from the
 * owner, and the flush sends the result back. At the end every element of
 * every tile must hold the number of writes made to it.
 *
 * usage: dtd_test_cpu_writer_after_gpu [--require-gpu] [--atomic] [--chore] [--remote] [--tiles N] [--rounds N] [--mca ...]
 */

#include "parsec/runtime.h"

#include <stdlib.h>
#include <stdio.h>
#include <string.h>

#include "tests/tests_data.h"
#include "tests/tests_runtime.h"
#include "parsec/interfaces/dtd/insert_function_internal.h"
#include "parsec/mca/device/device.h"
#include "parsec/utils/debug.h"
#include "parsec/data_dist/matrix/two_dim_rectangle_cyclic.h"
#include "parsec/sys/atomic.h"
#if defined(PARSEC_HAVE_DEV_CUDA_SUPPORT) && defined(PARSEC_HAVE_CU_COMPILER)
#include "parsec/mca/device/cuda/device_cuda.h"
extern void dtd_test_cpu_writer_after_gpu_add_one(int *dev_data, int nb, void *stream);
#endif

#define INTS_PER_TILE  1024

static int TILE_FULL;

#if defined(PARSEC_HAVE_DEV_CUDA_SUPPORT) && defined(PARSEC_HAVE_CU_COMPILER)
static int cpu_add_one(parsec_execution_stream_t *es, parsec_task_t *this_task,
                       parsec_body_args_t *args)
{
    int on_rank, nb, *data;
    (void)es; (void)args;
    parsec_dtd_unpack_args(this_task, &on_rank, &nb, &data);
    for( int i = 0; i < nb; i++ ) data[i] += 1;
    return PARSEC_HOOK_RETURN_DONE;
}

/* The writers of a PARSEC_ATOMIC_WRITE run share the copy and may run at the same time */
static int cpu_atomic_add_one(parsec_execution_stream_t *es, parsec_task_t *this_task,
                              parsec_body_args_t *args)
{
    int on_rank, nb, *data;
    (void)es; (void)args;
    parsec_dtd_unpack_args(this_task, &on_rank, &nb, &data);
    for( int i = 0; i < nb; i++ ) (void)parsec_atomic_fetch_inc_int32((volatile int32_t *)&data[i]);
    return PARSEC_HOOK_RETURN_DONE;
}

static int cuda_add_one(parsec_execution_stream_t *es, parsec_task_t *this_task,
                        parsec_body_args_t *args)
{
    parsec_gpu_exec_stream_t *gpu_stream = args->gpu.stream;
    (void)es;
    parsec_cuda_exec_stream_t *cuda_stream = (parsec_cuda_exec_stream_t *)gpu_stream;
    int on_rank, nb, *dev_data;
    parsec_dtd_unpack_args(this_task, &on_rank, &nb, &dev_data);
    dtd_test_cpu_writer_after_gpu_add_one(dev_data, nb, cuda_stream->cuda_stream);
    return PARSEC_HOOK_RETURN_DONE;
}
#endif

/* Remove a flag from the command line, and tell whether it was there */
static int consume_flag(int *argc, char **argv, const char *flag)
{
    for( int i = 1; i < *argc; i++ ) {
        if( 0 != strcmp(argv[i], flag) ) continue;
        for( int j = i; j < *argc; j++ ) argv[j] = argv[j+1];
        (*argc)--;
        return 1;
    }
    return 0;
}

/* Remove a flag and its value from the command line, and return the value */
static int consume_value(int *argc, char **argv, const char *flag, int default_value)
{
    for( int i = 1; i < *argc - 1; i++ ) {
        if( 0 != strcmp(argv[i], flag) ) continue;
        int value = atoi(argv[i+1]);
        for( int j = i; j < *argc - 1; j++ ) argv[j] = argv[j+2];
        (*argc) -= 2;
        return value;
    }
    return default_value;
}

int main(int argc, char **argv)
{
    parsec_context_t *parsec;
    parsec_arena_datatype_t *adt;
    int rank, world, rc, nb_gpus = 0, wrong_tiles = 0, nb = INTS_PER_TILE;

    int require_gpu = consume_flag(&argc, argv, "--require-gpu");
    int atomic = consume_flag(&argc, argv, "--atomic");
    int chore = consume_flag(&argc, argv, "--chore");
    int remote = consume_flag(&argc, argv, "--remote");
    int nb_tiles = consume_value(&argc, argv, "--tiles", 16);
    int nb_rounds = consume_value(&argc, argv, "--rounds", 4);
    int cpu_writes = atomic ? 2 : 1;

    rc = parsec_tests_context_init(-1, PARSEC_TEST_THREAD_MULTIPLE, &argc, &argv, &parsec, &rank, &world);
    PARSEC_CHECK_ERROR(rc, "parsec_tests_context_init");

#if defined(PARSEC_HAVE_DEV_CUDA_SUPPORT) && defined(PARSEC_HAVE_CU_COMPILER)
    for( unsigned int i = 0; i < parsec_nb_devices; i++ ) {
        if( parsec_mca_device_get(i)->type & PARSEC_DEV_CUDA )
            nb_gpus++;
    }
#endif
    if( 0 == nb_gpus ) {
        /* Without a GPU there is nothing to check (see SKIP_RETURN_CODE in tests/CMakeLists.txt) */
        if( require_gpu ) parsec_warning("This run requires an accelerator but none is present");
        rc = parsec_tests_context_fini(&parsec);
        PARSEC_CHECK_ERROR(rc, "parsec_tests_context_fini");
        return require_gpu ? -PARSEC_ERR_DEVICE : 0;
    }

    parsec_taskpool_t *dtd_tp = parsec_dtd_taskpool_new();
    adt = parsec_matrix_adt_new_rect(parsec_datatype_int32_t, nb, 1, nb);
    parsec_dtd_attach_arena_datatype(parsec, adt, &TILE_FULL);
    parsec_tiled_matrix_t *dcA = create_and_distribute_data(rank, world, nb, nb_tiles);
    memset(((parsec_matrix_block_cyclic_t *)dcA)->mat, 0,
           (size_t)dcA->nb_local_tiles * (size_t)dcA->bsiz * (size_t)parsec_datadist_getsizeoftype(dcA->mtype));
    parsec_data_collection_set_key((parsec_data_collection_t *)dcA, "A");
    parsec_data_collection_t *A = (parsec_data_collection_t *)dcA;
    parsec_dtd_data_collection_init(A);

    rc = parsec_context_add_taskpool(parsec, dtd_tp);
    PARSEC_CHECK_ERROR(rc, "parsec_context_add_taskpool");
    rc = parsec_context_start(parsec);
    PARSEC_CHECK_ERROR(rc, "parsec_context_start");

#if defined(PARSEC_HAVE_DEV_CUDA_SUPPORT) && defined(PARSEC_HAVE_CU_COMPILER)
    /* The writers execute on the rank given by their first argument. The GPU writers: a task class with a
     * CUDA chore only */
    parsec_task_class_t *gpu_writer = parsec_dtd_create_task_class(dtd_tp, "gpu_add_one",
                                                                   sizeof(int), PARSEC_VALUE | PARSEC_AFFINITY,
                                                                   sizeof(int), PARSEC_VALUE,
                                                                   PASSED_BY_REF, PARSEC_INOUT | TILE_FULL,
                                                                   PARSEC_DTD_ARG_END);
    parsec_dtd_task_class_add_chore(dtd_tp, gpu_writer, PARSEC_DEV_CUDA, cuda_add_one);
    /* With --chore, the CPU writers: a task class with a CPU chore only */
    parsec_task_class_t *cpu_writer = NULL;
    if( chore ) {
        cpu_writer = parsec_dtd_create_task_class(dtd_tp, atomic ? "cpu_atomic_add_one" : "cpu_add_one",
                                                  sizeof(int), PARSEC_VALUE | PARSEC_AFFINITY,
                                                  sizeof(int), PARSEC_VALUE,
                                                  PASSED_BY_REF, (atomic ? PARSEC_ATOMIC_WRITE : PARSEC_INOUT) | TILE_FULL,
                                                  PARSEC_DTD_ARG_END);
        parsec_dtd_task_class_add_chore(dtd_tp, cpu_writer, PARSEC_DEV_CPU, atomic ? cpu_atomic_add_one : cpu_add_one);
    }

    for( int round = 0; round < nb_rounds; round++ ) {
        for( int t = 0; t < nb_tiles; t++ ) {
            int key = A->data_key(A, t, 0);
            int owner = (int)A->rank_of_key(A, key);
            /* With --remote every rank inserts every task, as the tasks of a tile involve two ranks */
            if( !remote && owner != rank ) continue;
            int on_rank = remote ? (owner + 1) % world : owner;
            parsec_dtd_insert_task_with_task_class(dtd_tp, gpu_writer, 0, PARSEC_DEV_CUDA,
                                                   PARSEC_DTD_EMPTY_FLAG, &on_rank,
                                                   PARSEC_DTD_EMPTY_FLAG, &nb,
                                                   PARSEC_DTD_EMPTY_FLAG, PARSEC_DTD_TILE_OF_KEY(A, key),
                                                   PARSEC_DTD_ARG_END);
            /* The CPU writers */
            for( int w = 0; w < cpu_writes; w++ ) {
                if( chore ) {
                    parsec_dtd_insert_task_with_task_class(dtd_tp, cpu_writer, 0, PARSEC_DEV_CPU,
                                                           PARSEC_DTD_EMPTY_FLAG, &on_rank,
                                                           PARSEC_DTD_EMPTY_FLAG, &nb,
                                                           PARSEC_DTD_EMPTY_FLAG, PARSEC_DTD_TILE_OF_KEY(A, key),
                                                           PARSEC_DTD_ARG_END);
                } else if( atomic ) {
                    parsec_dtd_insert_task(dtd_tp, cpu_atomic_add_one, 0, PARSEC_DEV_CPU, "cpu_atomic_add_one",
                                           sizeof(int), &on_rank, PARSEC_VALUE | PARSEC_AFFINITY,
                                           sizeof(int), &nb, PARSEC_VALUE,
                                           PASSED_BY_REF, PARSEC_DTD_TILE_OF_KEY(A, key), PARSEC_ATOMIC_WRITE | TILE_FULL,
                                           PARSEC_DTD_ARG_END);
                } else {
                    parsec_dtd_insert_task(dtd_tp, cpu_add_one, 0, PARSEC_DEV_CPU, "cpu_add_one",
                                           sizeof(int), &on_rank, PARSEC_VALUE | PARSEC_AFFINITY,
                                           sizeof(int), &nb, PARSEC_VALUE,
                                           PASSED_BY_REF, PARSEC_DTD_TILE_OF_KEY(A, key), PARSEC_INOUT | TILE_FULL,
                                           PARSEC_DTD_ARG_END);
                }
            }
        }
    }
#endif
    parsec_dtd_data_flush_all(dtd_tp, A);
    rc = parsec_taskpool_wait(dtd_tp);
    PARSEC_CHECK_ERROR(rc, "parsec_taskpool_wait");
    rc = parsec_context_wait(parsec);
    PARSEC_CHECK_ERROR(rc, "parsec_context_wait");

    /* Every write reached every element */
    int expected = nb_rounds * (1 + cpu_writes);
    for( int t = 0; t < nb_tiles; t++ ) {
        int key = A->data_key(A, t, 0);
        if( (int)A->rank_of_key(A, key) != rank ) continue;
        int *ptr = PARSEC_DATA_COPY_GET_PTR(parsec_data_get_copy(A->data_of_key(A, key), 0));
        for( int i = 0; i < nb; i++ ) {
            if( expected != ptr[i] ) {
                if( wrong_tiles < 4 )
                    fprintf(stderr, "rank %d: tile %d holds %d at index %d instead of %d\n", rank, t, ptr[i], i, expected);
                wrong_tiles++;
                break;
            }
        }
    }
    printf("rank %d of %d: %d rounds of a GPU writer and %d %s CPU writer%s (%s%s) on %d tiles: %d tiles wrong: %s\n",
           rank, world, nb_rounds, cpu_writes, atomic ? "PARSEC_ATOMIC_WRITE" : "PARSEC_INOUT",
           (cpu_writes > 1) ? "s" : "", chore ? "CPU chore" : "inserted directly",
           remote ? ", on the rank after the owner" : "", nb_tiles, wrong_tiles,
           wrong_tiles ? "FAILED" : "passed");

#if defined(PARSEC_HAVE_DEV_CUDA_SUPPORT) && defined(PARSEC_HAVE_CU_COMPILER)
    if( NULL != cpu_writer ) parsec_dtd_task_class_release(dtd_tp, cpu_writer);
    parsec_dtd_task_class_release(dtd_tp, gpu_writer);
#endif
    parsec_taskpool_free(dtd_tp);
    parsec_dtd_data_collection_fini(A);
    free_data(dcA);
    parsec_dtd_free_arena_datatype(parsec, TILE_FULL);
    rc = parsec_tests_context_fini(&parsec);
    PARSEC_CHECK_ERROR(rc, "parsec_tests_context_fini");
    return wrong_tiles ? 1 : 0;
}
