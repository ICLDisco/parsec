/*
 * Copyright (c) 2026      NVIDIA Corporation.  All rights reserved.
 */

/* A read or a flush inserted after the last writer of a tile completed, when that writer ran on a GPU
 * on a version of the tile received from another rank.
 *
 * Two ranks, the tile T is owned by rank 0, and the other one U by rank 1:
 *  1. a task on the GPU of rank 0 writes T, and the value is also written back to the host: the data of T
 *     then has a copy on the device, and the owner cannot receive in its memory (it is not the only copy);
 *  2. a task placed on rank 1 (by U) writes T: it is sent there, modified, and sent back;
 *  3. a task on the GPU of rank 0 writes T again: the value it works on is received in a copy of its own,
 *     which belongs to no data of the tile, and its output is the latest version of T;
 *  4. once that task is done, a task on the CPU of rank 0 reads T, and the tile is flushed. Both must see
 *     the version of the task 3, not the one of the task 1, which is the latest the data of T holds.
 *
 * With the mca parameter dtd_recv_inplace=0 the first step leaves nothing behind that can be mistaken
 * for the value: it is the same test without the copy the owner could receive in.
 */

#include "parsec/runtime.h"

#include <stdlib.h>
#include <stdio.h>
#include <string.h>
#include <unistd.h>

#include "tests/tests_data.h"
#include "tests/tests_runtime.h"
#include "parsec/interfaces/dtd/insert_function_internal.h"
#include "parsec/mca/device/cuda/device_cuda.h"
#include "parsec/utils/debug.h"
#include "parsec/sys/atomic.h"

extern void memory_pressure_cuda_inc(uint32_t *written, int salt, void *stream);

#define SALT_GPU_FIRST   11
#define SALT_REMOTE      23
#define SALT_GPU_SECOND  37
#define INITIAL_VALUE    5u
#define COMPLETION_DELAY_US 300000

static int my_rank = 0;
static volatile int32_t gpu_bodies_executed = 0;
static volatile int32_t wrong_reads = 0;
static uint32_t expected_final = 0;

static uint32_t
apply_inc(uint32_t old_value, int salt)
{
    return old_value * 3u + (uint32_t)salt;
}

static int
cpu_inc(parsec_execution_stream_t *es, parsec_task_exec_t *exec)
{
    parsec_task_t *this_task = exec->task;
    (void)es;
    uint32_t *written;
    int salt;
    parsec_dtd_unpack_args(this_task, &written, &salt);
    *written = apply_inc(*written, salt);
    return PARSEC_HOOK_RETURN_DONE;
}

static int
gpu_inc(parsec_execution_stream_t *es, parsec_task_exec_t *exec)
{
    parsec_task_t *this_task = exec->task;
    parsec_gpu_exec_stream_t *gpu_stream = exec->gpu.stream;
    (void)es;
    uint32_t *written;
    int salt;
    parsec_dtd_unpack_args(this_task, &written, &salt);
    memory_pressure_cuda_inc(written, salt, ((parsec_cuda_exec_stream_t *)gpu_stream)->cuda_stream);
    (void)parsec_atomic_fetch_inc_int32(&gpu_bodies_executed);
    return PARSEC_HOOK_RETURN_DONE;
}

/* The writer of T, placed on the rank of U */
static int
cpu_inc_at(parsec_execution_stream_t *es, parsec_task_exec_t *exec)
{
    parsec_task_t *this_task = exec->task;
    (void)es;
    uint32_t *written, *placement;
    int salt;
    parsec_dtd_unpack_args(this_task, &written, &placement, &salt);
    *written = apply_inc(*written, salt);
    return PARSEC_HOOK_RETURN_DONE;
}

static int
cpu_check(parsec_execution_stream_t *es, parsec_task_exec_t *exec)
{
    parsec_task_t *this_task = exec->task;
    (void)es;
    uint32_t *read_value;
    parsec_dtd_unpack_args(this_task, &read_value);
    if( *read_value != expected_final ) {
        parsec_output(0, "[late_recv_gpu] rank %d: a late read finds %u, expected %u\n", my_rank,
                      *read_value, expected_final);
        (void)parsec_atomic_fetch_inc_int32(&wrong_reads);
    }
    return PARSEC_HOOK_RETURN_DONE;
}

int main(int argc, char **argv)
{
    parsec_context_t *parsec;
    int rank, world, rc, failures = 0, arena, require_gpu = 0;

    for( int i = 1; i < argc; i++ ) {
        if( 0 == strcmp(argv[i], "--require-gpu") ) {
            require_gpu = 1;
            for( int j = i; j + 1 <= argc; j++ ) argv[j] = argv[j + 1];
            argc--;
            break;
        }
    }

    /* The thread that inserts waits for a task of this rank (see below): other threads have to run it,
     * whatever the launcher binds the process to. */
    rc = parsec_tests_context_init(4, PARSEC_TEST_THREAD_SERIALIZED, &argc, &argv, &parsec, &rank, &world);
    PARSEC_CHECK_ERROR(rc, "parsec_tests_context_init");
    my_rank = rank;

    int nb_gpus = 0;
    for( unsigned int device = 0; device < parsec_nb_devices; device++ ) {
        parsec_device_module_t *module = parsec_mca_device_get(device);
        if( NULL != module && (module->type & PARSEC_DEV_CUDA) ) {
            nb_gpus++;
        }
    }
    if( 0 == nb_gpus || world < 2 ) {
        parsec_output(0, "%s: %s\n", (0 == nb_gpus) ? "No CUDA device" : "Needs two ranks",
                      require_gpu ? "FAILED, it is required" : "skipping");
        failures = require_gpu;
        rc = parsec_tests_context_fini(&parsec);
        PARSEC_CHECK_ERROR(rc, "parsec_tests_context_fini");
        return failures;
    }

    uint32_t value = INITIAL_VALUE;
    value = apply_inc(value, SALT_GPU_FIRST);
    value = apply_inc(value, SALT_REMOTE);
    value = apply_inc(value, SALT_GPU_SECOND);
    expected_final = value;

    rc = parsec_context_start(parsec);
    PARSEC_CHECK_ERROR(rc, "parsec_context_start");

    parsec_taskpool_t *taskpool = parsec_dtd_taskpool_new();
    parsec_arena_datatype_t *adt = parsec_matrix_adt_new_rect(parsec_datatype_int32_t, 1, 1, 1);
    parsec_dtd_attach_arena_datatype(parsec, adt, &arena);
    parsec_tiled_matrix_t *matrix = create_and_distribute_data(rank, world, 1, 2);
    parsec_data_collection_t *collection = (parsec_data_collection_t *)matrix;
    parsec_data_collection_set_key(collection, "A");
    parsec_dtd_data_collection_init(collection);
    rc = parsec_context_add_taskpool(parsec, taskpool);
    PARSEC_CHECK_ERROR(rc, "parsec_context_add_taskpool");

#define KEY(tile_index) collection->data_key(collection, tile_index, 0)
#define TILE(tile_index) parsec_dtd_tile_of(collection, KEY(tile_index))
    if( 0 == rank ) {
        *(uint32_t *)collection->data_of_key(collection, KEY(0))->device_copies[0]->device_private = INITIAL_VALUE;
    }

    parsec_task_class_t *inc = parsec_dtd_create_task_class(taskpool, "Inc",
                                                            PASSED_BY_REF, PARSEC_INOUT | arena | PARSEC_AFFINITY,
                                                            sizeof(int), PARSEC_VALUE,
                                                            PARSEC_DTD_ARG_END);
    parsec_dtd_task_class_add_chore(taskpool, inc, PARSEC_DEV_CUDA, gpu_inc);
    parsec_dtd_task_class_add_chore(taskpool, inc, PARSEC_DEV_CPU, cpu_inc);
    parsec_task_class_t *inc_at = parsec_dtd_create_task_class(taskpool, "IncAt",
                                                               PASSED_BY_REF, PARSEC_INOUT | arena,
                                                               PASSED_BY_REF, PARSEC_INPUT | arena | PARSEC_AFFINITY,
                                                               sizeof(int), PARSEC_VALUE,
                                                               PARSEC_DTD_ARG_END);
    parsec_dtd_task_class_add_chore(taskpool, inc_at, PARSEC_DEV_CPU, cpu_inc_at);
    parsec_task_class_t *check = parsec_dtd_create_task_class(taskpool, "Check",
                                                              PASSED_BY_REF, PARSEC_INPUT | arena | PARSEC_AFFINITY,
                                                              PARSEC_DTD_ARG_END);
    parsec_dtd_task_class_add_chore(taskpool, check, PARSEC_DEV_CPU, cpu_check);

    int salt_first = SALT_GPU_FIRST, salt_remote = SALT_REMOTE, salt_second = SALT_GPU_SECOND;
    parsec_dtd_insert_task_with_task_class(taskpool, inc, 0, PARSEC_DEV_CUDA,
                                           PARSEC_PUSHOUT, TILE(0),
                                           PARSEC_DTD_EMPTY_FLAG, &salt_first,
                                           PARSEC_DTD_ARG_END);
    parsec_dtd_insert_task_with_task_class(taskpool, inc_at, 0, PARSEC_DEV_CPU,
                                           PARSEC_DTD_EMPTY_FLAG, TILE(0),
                                           PARSEC_DTD_EMPTY_FLAG, TILE(1),
                                           PARSEC_DTD_EMPTY_FLAG, &salt_remote,
                                           PARSEC_DTD_ARG_END);
    parsec_dtd_insert_task_with_task_class(taskpool, inc, 0, PARSEC_DEV_CUDA,
                                           PARSEC_DTD_EMPTY_FLAG, TILE(0),
                                           PARSEC_DTD_EMPTY_FLAG, &salt_second,
                                           PARSEC_DTD_ARG_END);

    /* Whoever inserts after the last writer completed: wait for it on the rank that runs it. The
     * task is done on the device once its body ran, and its completion follows right after. */
    if( 0 == rank ) {
        while( gpu_bodies_executed < 2 ) usleep(1000);
        usleep(COMPLETION_DELAY_US);
    }

    parsec_dtd_insert_task_with_task_class(taskpool, check, 0, PARSEC_DEV_CPU,
                                           PARSEC_DTD_EMPTY_FLAG, TILE(0),
                                           PARSEC_DTD_ARG_END);
    parsec_dtd_data_flush_all(taskpool, collection);
    rc = parsec_taskpool_wait(taskpool);
    PARSEC_CHECK_ERROR(rc, "parsec_taskpool_wait");

    if( 0 == rank ) {
        const uint32_t host_value =
            *(uint32_t *)collection->data_of_key(collection, KEY(0))->device_copies[0]->device_private;
        if( host_value != expected_final ) {
            parsec_output(0, "[late_recv_gpu] the flush leaves %u on the host, expected %u\n", host_value,
                          expected_final);
            failures++;
        }
        if( gpu_bodies_executed != 2 ) {
            parsec_output(0, "[late_recv_gpu] %d bodies ran on a GPU, expected 2\n", gpu_bodies_executed);
            failures++;
        }
        failures += wrong_reads;
        parsec_output(0, "late_recv_gpu: %s\n", failures ? "FAILED" : "all checks passed");
    }
#undef TILE
#undef KEY

    parsec_dtd_task_class_release(taskpool, inc);
    parsec_dtd_task_class_release(taskpool, inc_at);
    parsec_dtd_task_class_release(taskpool, check);
    parsec_taskpool_free(taskpool);
    parsec_dtd_data_collection_fini(collection);
    free_data(matrix);
    parsec_dtd_free_arena_datatype(parsec, arena);

    rc = parsec_context_wait(parsec);
    PARSEC_CHECK_ERROR(rc, "parsec_context_wait");
    rc = parsec_tests_context_fini(&parsec);
    PARSEC_CHECK_ERROR(rc, "parsec_tests_context_fini");
    return failures;
}
