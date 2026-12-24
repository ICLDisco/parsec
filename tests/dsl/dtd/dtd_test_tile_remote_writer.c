/*
 * Copyright (c) 2026      The University of Tennessee and The University
 *                         of Tennessee Research Foundation.  All rights
 *                         reserved.
 */

/* A value written on another rank reaches every later task of the rank that owns the tile.
 *
 * One tile, owned by rank 0, is used in turn by tasks of the owner and of the last rank, in epochs that
 * end with a flush and a wait. When the last writer of an epoch is on the last rank, the flush brings its
 * value home, and the runtime may have to copy it into the memory of the matrix. This is a write of the
 * tile: if it did not make a new version of it, a device of the owner that holds the version from before
 * would keep on using that one.
 *
 * Every task checks that it finds the value of the writers before it. After each epoch the memory of the
 * matrix has to hold that value, in a version that does not count fewer writers than there were. It may
 * count one more: when the owner already received the value that the flush brings, it cannot tell.
 * With --gpu the tasks of the owner, and some of the last rank, run on a CUDA device.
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
#define INITIAL_VALUE 5.0

static int TILE_FULL;
static volatile int32_t nb_errors = 0;

static void
check_value(const double *data, double expected)
{
    if( (data[0] != expected) || (data[TILE_LEN - 1] != expected) ) {
        parsec_output(0, "[remote_writer] a task finds %g ... %g, expected %g\n",
                      data[0], data[TILE_LEN - 1], expected);
        (void)parsec_atomic_fetch_inc_int32(&nb_errors);
    }
}

static int
check_on_host(parsec_execution_stream_t *es, parsec_task_t *this_task, parsec_body_args_t *args)
{
    int exec_rank;
    double *data, expected;
    (void)es; (void)args;
    parsec_dtd_unpack_args(this_task, &exec_rank, &data, &expected);
    check_value(data, expected);
    return PARSEC_HOOK_RETURN_DONE;
}

static int
add_on_host(parsec_execution_stream_t *es, parsec_task_t *this_task, parsec_body_args_t *args)
{
    int exec_rank;
    double *data, expected;
    (void)es; (void)args;
    parsec_dtd_unpack_args(this_task, &exec_rank, &data, &expected);
    check_value(data, expected);
    for( int i = 0; i < TILE_LEN; i++ ) data[i] += 1.0;
    return PARSEC_HOOK_RETURN_DONE;
}

/* Writes without reading: the tile becomes what a task that adds would have made of it */
static int
set_on_host(parsec_execution_stream_t *es, parsec_task_t *this_task, parsec_body_args_t *args)
{
    int exec_rank;
    double *data, expected;
    (void)es; (void)args;
    parsec_dtd_unpack_args(this_task, &exec_rank, &data, &expected);
    for( int i = 0; i < TILE_LEN; i++ ) data[i] = expected + 1.0;
    return PARSEC_HOOK_RETURN_DONE;
}

#if defined(PARSEC_HAVE_DEV_CUDA_SUPPORT)
static int
check_on_cuda(parsec_execution_stream_t *es, parsec_task_t *this_task,
              parsec_body_args_t *args)
{
    (void)es; (void)args;
    int exec_rank;
    double *data, expected, staging[TILE_LEN];
    parsec_dtd_unpack_args(this_task, &exec_rank, &data, &expected);
    cudaMemcpy(staging, parsec_dtd_get_dev_ptr(this_task, 0), TILE_BYTES, cudaMemcpyDeviceToHost);
    check_value(staging, expected);
    return PARSEC_HOOK_RETURN_DONE;
}

static int
add_on_cuda(parsec_execution_stream_t *es, parsec_task_t *this_task,
            parsec_body_args_t *args)
{
    (void)es; (void)args;
    int exec_rank;
    double *data, expected, staging[TILE_LEN];
    parsec_dtd_unpack_args(this_task, &exec_rank, &data, &expected);
    cudaMemcpy(staging, parsec_dtd_get_dev_ptr(this_task, 0), TILE_BYTES, cudaMemcpyDeviceToHost);
    check_value(staging, expected);
    for( int i = 0; i < TILE_LEN; i++ ) staging[i] += 1.0;
    cudaMemcpy(parsec_dtd_get_dev_ptr(this_task, 0), staging, TILE_BYTES, cudaMemcpyHostToDevice);
    return PARSEC_HOOK_RETURN_DONE;
}
#endif  /* defined(PARSEC_HAVE_DEV_CUDA_SUPPORT) */

int main(int argc, char **argv)
{
    parsec_context_t *parsec;
    int rank, world, rc, use_gpu = 0, has_gpu = 0;

    for( int arg = 1; arg < argc; arg++ ) {
        if( 0 == strcmp(argv[arg], "--gpu") ) {
            use_gpu = 1;
            for( ; arg < argc; arg++ ) argv[arg] = argv[arg + 1];
            argc--;
        }
    }
    rc = parsec_tests_context_init(4, PARSEC_TEST_THREAD_SERIALIZED, &argc, &argv, &parsec, &rank, &world);
    PARSEC_CHECK_ERROR(rc, "parsec_tests_context_init");

    for( uint32_t dev = 0; dev < parsec_nb_devices; dev++ ) {
        if( PARSEC_DEV_CUDA == parsec_mca_device_get(dev)->type ) {
            has_gpu = 1;
            break;
        }
    }
    if( use_gpu ) {
        int ranks_with_gpu;
        rc = parsec_tests_allreduce(parsec, &has_gpu, &ranks_with_gpu, 1,
                                    parsec_datatype_int_t, PARSEC_TESTS_REDUCE_SUM);
        PARSEC_CHECK_ERROR(rc, "parsec_tests_allreduce");
        if( ranks_with_gpu != world ) {
            if( OWNER == rank )
                parsec_output(0, "[remote_writer] CUDA available on %d of %d ranks: skipping\n",
                              ranks_with_gpu, world);
            rc = parsec_tests_context_fini(&parsec);
            PARSEC_CHECK_ERROR(rc, "parsec_tests_context_fini");
            return -PARSEC_ERR_DEVICE;
        }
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
    parsec_task_class_t *set = parsec_dtd_create_task_class(tp, "set",
            sizeof(int), PARSEC_VALUE | PARSEC_AFFINITY,
            PASSED_BY_REF, PARSEC_OUTPUT | TILE_FULL,
            sizeof(double), PARSEC_VALUE, PARSEC_DTD_ARG_END);
    parsec_dtd_task_class_add_chore(tp, check, PARSEC_DEV_CPU, check_on_host);
    parsec_dtd_task_class_add_chore(tp, set, PARSEC_DEV_CPU, set_on_host);
    parsec_dtd_task_class_add_chore(tp, add, PARSEC_DEV_CPU, add_on_host);
    parsec_dtd_task_class_add_chore(tp, atomic_add, PARSEC_DEV_CPU, add_on_host);
#if defined(PARSEC_HAVE_DEV_CUDA_SUPPORT)
    if( has_gpu ) {
        parsec_dtd_task_class_add_chore(tp, check, PARSEC_DEV_CUDA, check_on_cuda);
        parsec_dtd_task_class_add_chore(tp, add, PARSEC_DEV_CUDA, add_on_cuda);
        parsec_dtd_task_class_add_chore(tp, atomic_add, PARSEC_DEV_CUDA, add_on_cuda);
    }
#endif  /* defined(PARSEC_HAVE_DEV_CUDA_SUPPORT) */

    int owner = OWNER, last = world - 1;
    int owner_device = use_gpu ? PARSEC_DEV_CUDA : PARSEC_DEV_CPU;
    double value = INITIAL_VALUE;

#define INSERT(TC, DEVICE, WHERE)                                                              \
    parsec_dtd_insert_task_with_task_class(tp, TC, 0, DEVICE,                                  \
                                           PARSEC_DTD_EMPTY_FLAG, &(WHERE),                    \
                                           PARSEC_DTD_EMPTY_FLAG, parsec_dtd_tile_of(A, key),  \
                                           PARSEC_DTD_EMPTY_FLAG, &value,                      \
                                           PARSEC_DTD_ARG_END)
/* A task that reads, a task that writes (the next one expects its value), and the end of an epoch
 * of such tasks: a flush, a wait, the value, and a version that is not behind the writers. */
#define READ(DEVICE, WHERE)  INSERT(check, DEVICE, WHERE)
#define WRITE(TC, DEVICE, WHERE)                                                               \
    do {                                                                                       \
        INSERT(TC, DEVICE, WHERE);                                                             \
        value += 1.0;                                                                          \
        version += 1;                                                                          \
    } while(0)
#define END_MIXED(NAME)                                                                        \
    do {                                                                                       \
        parsec_dtd_data_flush(tp, parsec_dtd_tile_of(A, key));                                 \
        rc = parsec_taskpool_wait(tp);                                                         \
        PARSEC_CHECK_ERROR(rc, "parsec_taskpool_wait");                                        \
        if( NULL != home ) {                                                                   \
            check_value((double *)home->device_private, value);                                \
            if( home->version < version ) {                                                    \
                parsec_output(0, "[remote_writer] %s: version %u, expected %u or more\n",      \
                              NAME, home->version, version);                                   \
                (void)parsec_atomic_fetch_inc_int32(&nb_errors);                               \
            }                                                                                  \
            version = home->version;                                                           \
        }                                                                                      \
    } while(0)

    /* The second round starts with data a device owns, when the owner has one */
    for( int round = 0; round < 2; round++ ) {
        /* The device of the owner holds the tile when the value of the last rank comes home */
        WRITE(add, owner_device, owner);
        END_MIXED("owner");
        WRITE(add, PARSEC_DEV_CPU, last);
        END_MIXED("last");
        READ(owner_device, owner);
        END_MIXED("owner reads after the last rank wrote");
        WRITE(add, PARSEC_DEV_CPU, last);
        END_MIXED("last again");
        WRITE(add, owner_device, owner);
        END_MIXED("owner writes after the last rank wrote");

        WRITE(add, owner_device, owner); WRITE(add, PARSEC_DEV_CPU, last); READ(owner_device, owner);
        END_MIXED("owner, last, owner reads");

        WRITE(add, PARSEC_DEV_CPU, last); WRITE(add, owner_device, owner);
        END_MIXED("last, owner");

        WRITE(add, owner_device, owner); WRITE(add, PARSEC_DEV_CPU, last);
        WRITE(add, owner_device, owner); WRITE(add, PARSEC_DEV_CPU, last);
        END_MIXED("owner, last, owner, last");
        READ(owner_device, owner);
        END_MIXED("owner reads after them");

        /* The copy of the device of the owner is the latest when the value of the last rank arrives */
        WRITE(add, owner_device, owner); WRITE(set, PARSEC_DEV_CPU, last);
        END_MIXED("owner, last only writes");
        READ(owner_device, owner);
        END_MIXED("owner reads after a task that only writes");

        WRITE(add, owner_device, owner);
        END_MIXED("owner");
        WRITE(set, PARSEC_DEV_CPU, last);
        END_MIXED("last only writes");
        READ(owner_device, owner);
        END_MIXED("owner reads after a task that only wrote");

        WRITE(atomic_add, PARSEC_DEV_CPU, last);
        END_MIXED("last, ATOMIC_WRITE");
        READ(owner_device, owner);
        END_MIXED("owner reads after an ATOMIC_WRITE");

        /* The device of the last rank, which does not own the tile */
        WRITE(add, owner_device, last);
        END_MIXED("device of the last rank");
        READ(owner_device, last);
        END_MIXED("device of the last rank reads");
        WRITE(add, PARSEC_DEV_CPU, owner);
        END_MIXED("host of the owner");
        READ(owner_device, last);
        END_MIXED("device of the last rank reads again");

        WRITE(add, owner_device, owner); READ(PARSEC_DEV_CPU, last); READ(owner_device, owner);
        END_MIXED("owner, last reads, owner reads");
    }
#undef READ
#undef WRITE
#undef END_MIXED
#undef INSERT

    rc = parsec_context_wait(parsec);
    PARSEC_CHECK_ERROR(rc, "parsec_context_wait");
    parsec_dtd_task_class_release(tp, check);
    parsec_dtd_task_class_release(tp, add);
    parsec_dtd_task_class_release(tp, atomic_add);
    parsec_dtd_task_class_release(tp, set);
    parsec_taskpool_free(tp);
    parsec_dtd_data_collection_fini(A);
    free_data(matrix);
    parsec_dtd_free_arena_datatype(parsec, TILE_FULL);

    parsec_output(0, "[remote_writer] rank %d: %s\n", rank, nb_errors ? "FAILED" : "all checks passed");
    rc = parsec_tests_context_fini(&parsec);
    PARSEC_CHECK_ERROR(rc, "parsec_tests_context_fini");
    return 0 != nb_errors;
}
