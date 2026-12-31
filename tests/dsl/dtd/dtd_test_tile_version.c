/*
 * Copyright (c) 2026      The University of Tennessee and The University
 *                         of Tennessee Research Foundation.  All rights
 *                         reserved.
 */

/* The version of a tile counts the tasks that wrote it, and nothing else.
 *
 * The devices compare versions to tell whether the copy they hold is the latest. DTD also inserts tasks
 * of its own that take a tile INOUT only to order the others: the placeholder in front of a first reader,
 * the flush, the fences of an ATOMIC_WRITE run. If one of them made a new version, a device would load
 * again data nobody changed.
 *
 * One tile, owned by rank 0, goes through epochs that end with a flush and a wait:
 *   read:         a reader on the owner, several times;
 *   read_after:   a writer on the last rank, then (next epoch) a reader on the owner;
 *   atomic_after: a reader on the owner, and an ATOMIC_WRITE task behind it;
 *   atomic_run:   several ATOMIC_WRITE tasks, each on its own elements, alone and with a reader behind;
 *   remote chain: three writers on the last rank, all before one flush;
 *   write_after:  a writer on the last rank, then (next epoch) a writer on the owner.
 * After each of them the version of the tile in the memory of the matrix has to have moved by the number
 * of writers, and the value has to be the one they made. A run of ATOMIC_WRITE tasks is one writer.
 *
 * With --gpu the tasks of the owner run on a CUDA device, and the data has to have been loaded on it once
 * per value written elsewhere, and no more. This mode is registered for one rank: with more, what a task
 * on the device finds also depends on a value that comes home from another rank reaching the device.
 */

#include "parsec/runtime.h"

#include <stdlib.h>
#include <stdio.h>
#include <string.h>

#include "tests/tests_data.h"
#include "tests/tests_runtime.h"
#include "parsec/interfaces/dtd/insert_function.h"
#include "parsec/data_dist/matrix/matrix.h"
#include "parsec/mca/device/device.h"
#include "parsec/data_internal.h"
#include "parsec/sys/atomic.h"
#include "parsec/utils/debug.h"

#if defined(PARSEC_HAVE_DEV_CUDA_SUPPORT)
#include <cuda_runtime.h>
#include "parsec/mca/device/device_gpu.h"
#endif  /* defined(PARSEC_HAVE_DEV_CUDA_SUPPORT) */

#define TILE_LEN      8192   /* doubles */
#define TILE_BYTES    (TILE_LEN * sizeof(double))
#define OWNER         0
#define NB_READS      3
#define NB_SLICES     8      /* tasks of an ATOMIC_WRITE run */
#define INITIAL_VALUE 5.0

static int TILE_FULL;
static volatile int32_t nb_errors = 0;

static void
check_value(const double *data, double expected)
{
    if( (data[0] != expected) || (data[TILE_LEN - 1] != expected) ) {
        parsec_output(0, "[tile_version] a task finds %g ... %g, expected %g\n",
                      data[0], data[TILE_LEN - 1], expected);
        (void)parsec_atomic_fetch_inc_int32(&nb_errors);
    }
}

static int
check_on_host(parsec_execution_stream_t *es, parsec_task_t *this_task)
{
    int exec_rank;
    double *data, expected;
    (void)es;
    parsec_dtd_unpack_args(this_task, &exec_rank, &data, &expected);
    check_value(data, expected);
    return PARSEC_HOOK_RETURN_DONE;
}

static int
add_on_host(parsec_execution_stream_t *es, parsec_task_t *this_task)
{
    int exec_rank;
    double *data, expected;
    (void)es;
    parsec_dtd_unpack_args(this_task, &exec_rank, &data, &expected);
    check_value(data, expected);
    for( int i = 0; i < TILE_LEN; i++ ) data[i] += 1.0;
    return PARSEC_HOOK_RETURN_DONE;
}

/* One task of an ATOMIC_WRITE run: the run adds 1 to the tile, each of its tasks to its own elements */
static int
add_slice_on_host(parsec_execution_stream_t *es, parsec_task_t *this_task)
{
    int exec_rank, slice;
    double *data;
    (void)es;
    parsec_dtd_unpack_args(this_task, &exec_rank, &data, &slice);
    for( int i = slice; i < TILE_LEN; i += NB_SLICES ) data[i] += 1.0;
    return PARSEC_HOOK_RETURN_DONE;
}

#if defined(PARSEC_HAVE_DEV_CUDA_SUPPORT)
static int
add_slice_on_cuda(parsec_device_gpu_module_t *gpu_device, parsec_gpu_task_t *gpu_task,
                  parsec_gpu_exec_stream_t *gpu_stream)
{
    int exec_rank, slice;
    double *data, element, *on_device;
    (void)gpu_device; (void)gpu_stream;
    parsec_dtd_unpack_args(gpu_task->ec, &exec_rank, &data, &slice);
    on_device = (double *)parsec_dtd_get_dev_ptr(gpu_task->ec, 0);
    for( int i = slice; i < TILE_LEN; i += NB_SLICES ) {
        cudaMemcpy(&element, on_device + i, sizeof(double), cudaMemcpyDeviceToHost);
        element += 1.0;
        cudaMemcpy(on_device + i, &element, sizeof(double), cudaMemcpyHostToDevice);
    }
    return PARSEC_HOOK_RETURN_DONE;
}

static int
check_on_cuda(parsec_device_gpu_module_t *gpu_device, parsec_gpu_task_t *gpu_task,
              parsec_gpu_exec_stream_t *gpu_stream)
{
    int exec_rank;
    double *data, expected, staging[TILE_LEN];
    (void)gpu_device; (void)gpu_stream;
    parsec_dtd_unpack_args(gpu_task->ec, &exec_rank, &data, &expected);
    cudaMemcpy(staging, parsec_dtd_get_dev_ptr(gpu_task->ec, 0), TILE_BYTES, cudaMemcpyDeviceToHost);
    check_value(staging, expected);
    return PARSEC_HOOK_RETURN_DONE;
}

static int
add_on_cuda(parsec_device_gpu_module_t *gpu_device, parsec_gpu_task_t *gpu_task,
            parsec_gpu_exec_stream_t *gpu_stream)
{
    int exec_rank;
    double *data, expected, staging[TILE_LEN];
    (void)gpu_device; (void)gpu_stream;
    parsec_dtd_unpack_args(gpu_task->ec, &exec_rank, &data, &expected);
    cudaMemcpy(staging, parsec_dtd_get_dev_ptr(gpu_task->ec, 0), TILE_BYTES, cudaMemcpyDeviceToHost);
    check_value(staging, expected);
    for( int i = 0; i < TILE_LEN; i++ ) staging[i] += 1.0;
    cudaMemcpy(parsec_dtd_get_dev_ptr(gpu_task->ec, 0), staging, TILE_BYTES, cudaMemcpyHostToDevice);
    return PARSEC_HOOK_RETURN_DONE;
}
#endif  /* defined(PARSEC_HAVE_DEV_CUDA_SUPPORT) */

static uint64_t
bytes_loaded_on_devices(void)
{
    uint64_t *stats = NULL, bytes = 0;
    parsec_devices_save_statistics(&stats);
    for( uint32_t dev = 0; dev < parsec_nb_devices; dev++ )
        bytes += stats[PARSEC_DEVICE_STAT_TRANSFER_IN * parsec_nb_devices + dev];
    parsec_devices_free_statistics(&stats);
    return bytes;
}

int main(int argc, char **argv)
{
    parsec_context_t *parsec;
    int rank, world, rc, use_gpu = 0, nb_gpus = 0;

    for( int arg = 1; arg < argc; arg++ ) {
        if( 0 == strcmp(argv[arg], "--gpu") ) {
            use_gpu = 1;
            for( ; arg < argc; arg++ ) argv[arg] = argv[arg + 1];
            argc--;
        }
    }
    rc = parsec_tests_context_init(4, PARSEC_TEST_THREAD_SERIALIZED, &argc, &argv, &parsec, &rank, &world);
    PARSEC_CHECK_ERROR(rc, "parsec_tests_context_init");

    for( uint32_t dev = 0; dev < parsec_nb_devices; dev++ )
        if( PARSEC_DEV_CUDA == parsec_mca_device_get(dev)->type ) nb_gpus++;
    if( use_gpu && (1 != nb_gpus) ) {
        /* With several of them the data would be loaded once on each */
        parsec_output(0, "[tile_version] needs one CUDA device and has %d: nothing tested\n", nb_gpus);
        rc = parsec_tests_context_fini(&parsec);
        PARSEC_CHECK_ERROR(rc, "parsec_tests_context_fini");
        return -PARSEC_ERR_DEVICE;
    }

    parsec_arena_datatype_t *adt = parsec_matrix_adt_new_rect(parsec_datatype_double_t, TILE_LEN, 1, TILE_LEN);
    parsec_dtd_attach_arena_datatype(parsec, adt, &TILE_FULL);
    /* The elements of this matrix are two doubles */
    parsec_tiled_matrix_t *matrix = create_and_distribute_data(rank, world, TILE_LEN / 2, world);
    parsec_data_collection_t *A = (parsec_data_collection_t *)matrix;
    parsec_data_collection_set_key(A, "A");
    parsec_dtd_data_collection_init(A);

    parsec_data_key_t key = A->data_key(A, 0, 0);
    parsec_data_copy_t *home = NULL;
    uint32_t version = 0;
    if( OWNER == rank ) {
        home = parsec_data_get_copy(A->data_of_key(A, key), 0);
        for( int i = 0; i < TILE_LEN; i++ ) ((double *)home->device_private)[i] = INITIAL_VALUE;
        version = home->version;
    }

    parsec_taskpool_t *tp = parsec_dtd_taskpool_new();
    rc = parsec_context_add_taskpool(parsec, tp);
    PARSEC_CHECK_ERROR(rc, "parsec_context_add_taskpool");
    rc = parsec_context_start(parsec);
    PARSEC_CHECK_ERROR(rc, "parsec_context_start");

    parsec_task_class_t *check = parsec_dtd_create_task_class(tp, "check",
            sizeof(int), PARSEC_VALUE | PARSEC_AFFINITY,
            PASSED_BY_REF, PARSEC_INPUT | TILE_FULL,
            sizeof(double), PARSEC_VALUE, PARSEC_DTD_ARG_END);
    parsec_task_class_t *add = parsec_dtd_create_task_class(tp, "add",
            sizeof(int), PARSEC_VALUE | PARSEC_AFFINITY,
            PASSED_BY_REF, PARSEC_INOUT | TILE_FULL,
            sizeof(double), PARSEC_VALUE, PARSEC_DTD_ARG_END);
    parsec_task_class_t *atomic_add = parsec_dtd_create_task_class(tp, "atomic_add",
            sizeof(int), PARSEC_VALUE | PARSEC_AFFINITY,
            PASSED_BY_REF, PARSEC_ATOMIC_WRITE | TILE_FULL,
            sizeof(double), PARSEC_VALUE, PARSEC_DTD_ARG_END);
    parsec_task_class_t *atomic_slice = parsec_dtd_create_task_class(tp, "atomic_slice",
            sizeof(int), PARSEC_VALUE | PARSEC_AFFINITY,
            PASSED_BY_REF, PARSEC_ATOMIC_WRITE | TILE_FULL,
            sizeof(int), PARSEC_VALUE, PARSEC_DTD_ARG_END);
    parsec_dtd_task_class_add_chore(tp, atomic_slice, PARSEC_DEV_CPU, add_slice_on_host);
    parsec_dtd_task_class_add_chore(tp, check, PARSEC_DEV_CPU, check_on_host);
    parsec_dtd_task_class_add_chore(tp, add, PARSEC_DEV_CPU, add_on_host);
    parsec_dtd_task_class_add_chore(tp, atomic_add, PARSEC_DEV_CPU, add_on_host);
#if defined(PARSEC_HAVE_DEV_CUDA_SUPPORT)
    if( nb_gpus ) {
        parsec_dtd_task_class_add_chore(tp, check, PARSEC_DEV_CUDA, check_on_cuda);
        parsec_dtd_task_class_add_chore(tp, add, PARSEC_DEV_CUDA, add_on_cuda);
        parsec_dtd_task_class_add_chore(tp, atomic_add, PARSEC_DEV_CUDA, add_on_cuda);
        parsec_dtd_task_class_add_chore(tp, atomic_slice, PARSEC_DEV_CUDA, add_slice_on_cuda);
    }
#endif  /* defined(PARSEC_HAVE_DEV_CUDA_SUPPORT) */

    int owner = OWNER, last = world - 1;
    int owner_device = use_gpu ? PARSEC_DEV_CUDA : PARSEC_DEV_CPU;
    double value = INITIAL_VALUE;
    uint64_t loaded = bytes_loaded_on_devices();

#define INSERT_EXPECTING(TC, DEVICE, WHERE, EXPECTED)                                          \
    parsec_dtd_insert_task_with_task_class(tp, TC, 0, DEVICE,                                  \
                                           PARSEC_DTD_EMPTY_FLAG, &(WHERE),                    \
                                           PARSEC_DTD_EMPTY_FLAG, parsec_dtd_tile_of(A, key),  \
                                           PARSEC_DTD_EMPTY_FLAG, &(EXPECTED),                 \
                                           PARSEC_DTD_ARG_END)
#define INSERT(TC, DEVICE, WHERE) INSERT_EXPECTING(TC, DEVICE, WHERE, value)
#define INSERT_ATOMIC_RUN(DEVICE, WHERE)                                                       \
    for( int slice = 0; slice < NB_SLICES; slice++ ) {                                         \
        parsec_dtd_insert_task_with_task_class(tp, atomic_slice, 0, DEVICE,                    \
                                               PARSEC_DTD_EMPTY_FLAG, &(WHERE),                \
                                               PARSEC_DTD_EMPTY_FLAG, parsec_dtd_tile_of(A, key), \
                                               PARSEC_DTD_EMPTY_FLAG, &slice,                  \
                                               PARSEC_DTD_ARG_END);                            \
    }
/* Flush, wait, and check what the epoch left on the owner. */
#define END_EPOCH(NAME, NB_WRITERS, NB_LOADS)                                                  \
    do {                                                                                       \
        parsec_dtd_data_flush(tp, parsec_dtd_tile_of(A, key));                                 \
        rc = parsec_taskpool_wait(tp);                                                         \
        PARSEC_CHECK_ERROR(rc, "parsec_taskpool_wait");                                        \
        value += (NB_WRITERS);                                                                 \
        version += (NB_WRITERS);                                                               \
        if( NULL != home ) {                                                                   \
            const uint64_t loads = (bytes_loaded_on_devices() - loaded) / TILE_BYTES;          \
            check_value((double *)home->device_private, value);                                \
            if( home->version != version ) {                                                   \
                parsec_output(0, "[tile_version] %s: version %u, expected %u\n",               \
                              NAME, home->version, version);                                   \
                (void)parsec_atomic_fetch_inc_int32(&nb_errors);                               \
                version = home->version;                                                       \
            }                                                                                  \
            if( use_gpu && ((NB_LOADS) != loads) ) {                                           \
                parsec_output(0, "[tile_version] %s: tile loaded %d times, expected %d\n",     \
                              NAME, (int)loads, NB_LOADS);                                     \
                (void)parsec_atomic_fetch_inc_int32(&nb_errors);                               \
            }                                                                                  \
        }                                                                                      \
        loaded = bytes_loaded_on_devices();                                                    \
    } while(0)

    /* The second round starts with data a device owns, when the owner has one */
    for( int round = 0; round < 2; round++ ) {
        for( int i = 0; i < NB_READS; i++ ) {
            INSERT(check, owner_device, owner);
            END_EPOCH("read", 0, (0 == round && 0 == i) ? 1 : 0);
        }

        INSERT(add, PARSEC_DEV_CPU, last);
        END_EPOCH("read_after (writer)", 1, 0);
        INSERT(check, owner_device, owner);
        END_EPOCH("read_after (reader)", 0, 1);

        INSERT(check, owner_device, owner);
        INSERT(atomic_add, owner_device, owner);
        END_EPOCH("atomic_after", 1, 0);

        INSERT_ATOMIC_RUN(owner_device, owner);
        END_EPOCH("atomic_run", 1, 0);

        /* The reader behind the run closes it with an epilogue */
        {
            double expected = value + 1;
            INSERT_ATOMIC_RUN(owner_device, owner);
            INSERT_EXPECTING(check, owner_device, owner, expected);
            END_EPOCH("atomic_run_read", 1, 0);
        }

        if( world > 1 ) {
            INSERT_ATOMIC_RUN(PARSEC_DEV_CPU, last);
            END_EPOCH("atomic_run (remote)", 1, 0);
        }

        if( world > 1 ) {
            /* One write-back must preserve all three writes to the same tile. */
            for( int i = 0; i < 3; i++ ) {
                double expected = value + i;
                INSERT_EXPECTING(add, PARSEC_DEV_CPU, last, expected);
            }
            END_EPOCH("remote chain", 3, 0);
        }

        INSERT(add, PARSEC_DEV_CPU, last);
        END_EPOCH("write_after (first writer)", 1, 0);
        INSERT(add, owner_device, owner);
        END_EPOCH("write_after (second writer)", 1, 1);
    }

#undef INSERT
#undef INSERT_EXPECTING
#undef END_EPOCH

    rc = parsec_context_wait(parsec);
    PARSEC_CHECK_ERROR(rc, "parsec_context_wait");
    parsec_dtd_task_class_release(tp, check);
    parsec_dtd_task_class_release(tp, add);
    parsec_dtd_task_class_release(tp, atomic_add);
    parsec_taskpool_free(tp);
    parsec_dtd_data_collection_fini(A);
    free_data(matrix);
    parsec_dtd_free_arena_datatype(parsec, TILE_FULL);

    parsec_output(0, "[tile_version] rank %d: %s\n", rank, nb_errors ? "FAILED" : "all checks passed");
    rc = parsec_tests_context_fini(&parsec);
    PARSEC_CHECK_ERROR(rc, "parsec_tests_context_fini");
    return 0 != nb_errors;
}
