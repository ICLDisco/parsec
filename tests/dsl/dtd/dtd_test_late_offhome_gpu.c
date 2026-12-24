/*
 * Copyright (c) 2026      NVIDIA Corporation.  All rights reserved.
 */

/* A successor inserted after a GPU writer completed, on a rank that does not own the tile (#925, case 2).
 *
 * Two ranks. Tile 0 is owned by rank 0. A GPU task placed on rank 1 writes it, so the only copy of that
 * version on rank 1 belongs to the data the engine received into: the tile's own data_copy is NULL there.
 * Once that task has completed, and after further GPU tasks have taken its device copy back, rank 1 inserts
 * a reader of its own, a reader on rank 0, and the flush. All three must see the version the GPU wrote.
 *
 * The tile is one device block (512 KiB, the default), and the device is given four blocks, so the eight
 * tiles written on rank 1 in between do not fit. An eviction writes the value back to the host of the
 * received data; the late tasks have to read that, not the device copy the writer left behind.
 */

#include "parsec/runtime.h"

#include <stdlib.h>
#include <stdio.h>
#include <string.h>
#include <unistd.h>

#include "tests/tests_data.h"
#include "tests/tests_runtime.h"
#include "parsec/interfaces/dtd/insert_function_internal.h"
#include "parsec/data_dist/matrix/matrix.h"
#include "parsec/mca/device/cuda/device_cuda.h"
#include "parsec/utils/debug.h"
#include "parsec/sys/atomic.h"

extern void memory_pressure_cuda_inc(uint32_t *written, int salt, void *stream);

/* 131072 int32, which is 512 KiB: one default CUDA memory block.
 * create_and_distribute_data counts tile rows in complex doubles (16 bytes), so 32768 of them. */
#define TILE_INTS        131072
#define TILE_MB          32768
#define TILE_COUNT       16
#define PRESSURE_TILES   8
#define OWNER_RANK       0
#define WRITER_RANK      1
#define SALT_WRITER      41
#define SALT_PRESSURE    7
#define INITIAL_VALUE    5u
#define COMPLETION_DELAY_US 1000000
#define WAIT_SPINS       60000

static int my_rank = 0;
static volatile int32_t writer_bodies = 0;
static volatile int32_t pressure_bodies = 0;
static volatile int32_t wrong_reads = 0;
static uint32_t expected_final = 0;

static uint32_t
apply_inc(uint32_t old_value, int salt)
{
    return old_value * 3u + (uint32_t)salt;
}

static int
gpu_inc(parsec_execution_stream_t *es, parsec_task_exec_t *exec)
{
    parsec_task_t *this_task = exec->task;
    parsec_gpu_exec_stream_t *gpu_stream = exec->gpu.stream;
    (void)es;
    uint32_t *written;
    int exec_rank, salt;
    parsec_dtd_unpack_args(this_task, &exec_rank, &written, &salt);
    (void)exec_rank;
    memory_pressure_cuda_inc(written, salt, ((parsec_cuda_exec_stream_t *)gpu_stream)->cuda_stream);
    if( SALT_WRITER == salt ) {
        (void)parsec_atomic_fetch_inc_int32(&writer_bodies);
    } else {
        (void)parsec_atomic_fetch_inc_int32(&pressure_bodies);
    }
    return PARSEC_HOOK_RETURN_DONE;
}

static int
cpu_check(parsec_execution_stream_t *es, parsec_task_exec_t *exec)
{
    parsec_task_t *this_task = exec->task;
    (void)es;
    uint32_t *read_value;
    int exec_rank;
    parsec_dtd_unpack_args(this_task, &exec_rank, &read_value);
    if( *read_value != expected_final ) {
        parsec_output(0, "[late_offhome_gpu] rank %d: the reader on rank %d finds %u, expected %u\n",
                      my_rank, exec_rank, *read_value, expected_final);
        (void)parsec_atomic_fetch_inc_int32(&wrong_reads);
    }
    return PARSEC_HOOK_RETURN_DONE;
}

/* The body has run; the completion that follows it is given a moment. */
static int
wait_for_counter(volatile int32_t *counter, int wanted, const char *what)
{
    for( int spin = 0; spin < WAIT_SPINS && *counter < wanted; spin++ ) usleep(1000);
    if( *counter < wanted ) {
        parsec_output(0, "[late_offhome_gpu] rank %d: %s ran %d times, expected %d\n",
                      my_rank, what, *counter, wanted);
        return -1;
    }
    usleep(COMPLETION_DELAY_US);
    return 0;
}

int main(int argc, char **argv)
{
    parsec_context_t *parsec;
    int rank, world, rc, failures = 0, arena, require_gpu = 0;

    for( int arg = 1; arg < argc; arg++ ) {
        if( 0 == strcmp(argv[arg], "--require-gpu") ) {
            require_gpu = 1;
            for( int shift = arg; shift + 1 <= argc; shift++ ) argv[shift] = argv[shift + 1];
            argc--;
            break;
        }
    }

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
    if( 0 == nb_gpus || world != 2 ) {
        parsec_output(0, "%s: %s\n",
                      (0 == nb_gpus) ? "No CUDA device" : "Needs two ranks",
                      require_gpu ? "FAILED, it is required" : "skipping");
        failures = require_gpu;
        rc = parsec_tests_context_fini(&parsec);
        PARSEC_CHECK_ERROR(rc, "parsec_tests_context_fini");
        return failures;
    }
    if( TILE_MB * (int)parsec_datadist_getsizeoftype(PARSEC_MATRIX_COMPLEX_DOUBLE)
        != TILE_INTS * (int)sizeof(uint32_t) ) {
        parsec_fatal("late_offhome_gpu: the tile is %d bytes in the matrix and %d in the arena\n",
                     TILE_MB * (int)parsec_datadist_getsizeoftype(PARSEC_MATRIX_COMPLEX_DOUBLE),
                     TILE_INTS * (int)sizeof(uint32_t));
    }

    expected_final = apply_inc(INITIAL_VALUE, SALT_WRITER);

    rc = parsec_context_start(parsec);
    PARSEC_CHECK_ERROR(rc, "parsec_context_start");

    parsec_taskpool_t *taskpool = parsec_dtd_taskpool_new();
    parsec_arena_datatype_t *adt = parsec_matrix_adt_new_rect(parsec_datatype_int32_t, TILE_INTS, 1, TILE_INTS);
    parsec_dtd_attach_arena_datatype(parsec, adt, &arena);
    parsec_tiled_matrix_t *matrix = create_and_distribute_data(rank, world, TILE_MB, TILE_COUNT);
    parsec_data_collection_t *collection = (parsec_data_collection_t *)matrix;
    parsec_data_collection_set_key(collection, "A");
    parsec_dtd_data_collection_init(collection);
    rc = parsec_context_add_taskpool(parsec, taskpool);
    PARSEC_CHECK_ERROR(rc, "parsec_context_add_taskpool");

#define KEY(tile_index) collection->data_key(collection, tile_index, 0)
#define TILE(tile_index) parsec_dtd_tile_of(collection, KEY(tile_index))
    for( int tile_index = 0; tile_index < TILE_COUNT; tile_index++ ) {
        parsec_data_key_t key = KEY(tile_index);
        if( (int)collection->rank_of_key(collection, key) != rank ) continue;
        uint32_t *memory = collection->data_of_key(collection, key)->device_copies[0]->device_private;
        memory[0] = (0 == tile_index) ? INITIAL_VALUE : 0u;
    }

    parsec_task_class_t *inc = parsec_dtd_create_task_class(taskpool, "Inc",
                                                            sizeof(int), PARSEC_VALUE | PARSEC_AFFINITY,
                                                            PASSED_BY_REF, PARSEC_INOUT | arena,
                                                            sizeof(int), PARSEC_VALUE,
                                                            PARSEC_DTD_ARG_END);
    parsec_dtd_task_class_add_chore(taskpool, inc, PARSEC_DEV_CUDA, gpu_inc);
    parsec_task_class_t *check = parsec_dtd_create_task_class(taskpool, "Check",
                                                              sizeof(int), PARSEC_VALUE | PARSEC_AFFINITY,
                                                              PASSED_BY_REF, PARSEC_INPUT | arena,
                                                              PARSEC_DTD_ARG_END);
    parsec_dtd_task_class_add_chore(taskpool, check, PARSEC_DEV_CPU, cpu_check);

    int writer_rank = WRITER_RANK;
    int owner_rank = OWNER_RANK;
    int salt_writer = SALT_WRITER;
    int salt_pressure = SALT_PRESSURE;

    parsec_dtd_insert_task_with_task_class(taskpool, inc, 0, PARSEC_DEV_CUDA,
                                           PARSEC_DTD_EMPTY_FLAG, &writer_rank,
                                           PARSEC_DTD_EMPTY_FLAG, TILE(0),
                                           PARSEC_DTD_EMPTY_FLAG, &salt_writer,
                                           PARSEC_DTD_ARG_END);
    /* The rank that runs the writer waits for it here. The other rank inserts the rest and enters
     * the wait below, which is what moves the tile to the writer. */
    if( WRITER_RANK == rank ) {
        failures += (0 != wait_for_counter(&writer_bodies, 1, "the GPU writer"));
    }

    for( int pressure_index = 0; pressure_index < PRESSURE_TILES; pressure_index++ ) {
        int tile_index = 2 * pressure_index + 1; /* owned by rank 1 when two ranks share the matrix */
        parsec_dtd_insert_task_with_task_class(taskpool, inc, 0, PARSEC_DEV_CUDA,
                                               PARSEC_DTD_EMPTY_FLAG, &writer_rank,
                                               PARSEC_DTD_EMPTY_FLAG, TILE(tile_index),
                                               PARSEC_DTD_EMPTY_FLAG, &salt_pressure,
                                               PARSEC_DTD_ARG_END);
    }
    if( WRITER_RANK == rank ) {
        failures += (0 != wait_for_counter(&pressure_bodies, PRESSURE_TILES, "a pressure task"));
    }

    parsec_dtd_insert_task_with_task_class(taskpool, check, 0, PARSEC_DEV_CPU,
                                           PARSEC_DTD_EMPTY_FLAG, &writer_rank,
                                           PARSEC_DTD_EMPTY_FLAG, TILE(0),
                                           PARSEC_DTD_ARG_END);
    parsec_dtd_insert_task_with_task_class(taskpool, check, 0, PARSEC_DEV_CPU,
                                           PARSEC_DTD_EMPTY_FLAG, &owner_rank,
                                           PARSEC_DTD_EMPTY_FLAG, TILE(0),
                                           PARSEC_DTD_ARG_END);
    /* Tile 0, and the pressure tiles, which otherwise stay in the collection. */
    parsec_dtd_data_flush_all(taskpool, collection);

    rc = parsec_taskpool_wait(taskpool);
    PARSEC_CHECK_ERROR(rc, "parsec_taskpool_wait");

    if( OWNER_RANK == rank ) {
        const uint32_t host_value =
            *(uint32_t *)collection->data_of_key(collection, KEY(0))->device_copies[0]->device_private;
        if( host_value != expected_final ) {
            parsec_output(0, "[late_offhome_gpu] the flush leaves %u on the owner, expected %u\n",
                          host_value, expected_final);
            failures++;
        }
    }
    if( WRITER_RANK == rank ) {
        if( writer_bodies != 1 || pressure_bodies != PRESSURE_TILES ) {
            parsec_output(0, "[late_offhome_gpu] writer ran %d times and pressure %d, expected 1 and %d\n",
                          writer_bodies, pressure_bodies, PRESSURE_TILES);
            failures++;
        }
    }
    failures += wrong_reads;
    parsec_output(0, "late_offhome_gpu rank %d: %s\n", rank, failures ? "FAILED" : "all checks passed");
#undef TILE
#undef KEY

    parsec_dtd_task_class_release(taskpool, inc);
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
