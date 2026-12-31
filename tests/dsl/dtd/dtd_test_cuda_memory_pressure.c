/*
 * Copyright (c) 2026      NVIDIA Corporation.  All rights reserved.
 */

/* DTD tasks placed on the GPUs, on one or several ranks, with the devices short of memory.
 *
 * A random sequence of tasks, each reading two tiles and writing a third (or only updating one),
 * is inserted in order. Every task is placed on a GPU or on the CPU, so the tiles keep moving
 * between the host and the devices. The result is compared with a sequential reference.
 *
 * With a tile that takes a whole device block and device_cuda_memory_number_of_blocks barely above
 * what the tasks in flight can pin, the devices evict all the time. This used to be a place where
 * a rank spins in the device scheduler and the run never ends: use a CTest timeout.
 *
 * On several ranks, the tile i is owned by the rank i % ranks and the task that writes it runs there,
 * so the tiles also cross the network.
 *
 * Options (before the PaRSEC ones): --tiles, --tasks, --seed, --mix-percent (share of the tasks
 * that read two tiles), --tile-ints (number of 32 bit integers in a tile: 131072 is one device block
 * of the default size), --always-pushout (ask for the data on the host after every write on a
 * GPU, implied with several ranks or devices), --require-gpu.
 */

#include "parsec/runtime.h"

#include <stdlib.h>
#include <stdio.h>
#include <string.h>

#include "tests/tests_data.h"
#include "tests/tests_runtime.h"
#include "parsec/interfaces/dtd/insert_function_internal.h"
#include "parsec/mca/device/cuda/device_cuda.h"
#include "parsec/utils/debug.h"
#include "parsec/sys/atomic.h"

extern void memory_pressure_cuda_mix(uint32_t *written, const uint32_t *first, const uint32_t *second,
                                     int salt, void *stream);
extern void memory_pressure_cuda_inc(uint32_t *written, int salt, void *stream);

#define MAX_TILES 64
#define MAX_TASKS 4000

static int tile_ints = 1;       /* only the first one is used; a larger tile takes device memory (a block is 131072 ints) */
static int nb_tiles = 12;
static int nb_tasks = 1500;
static int mix_percent = 70;
static unsigned int seed_base = 20260617u;
static int always_pushout = 0;
static int print_operations = 0;
static int my_rank = 0;
static int world_size = 1;

typedef struct {
    int is_mix;
    int on_gpu;
    int write_tile;
    int read_tile_1;
    int read_tile_2;
    int salt;
    int pushout;
} operation_t;

static operation_t operations[MAX_TASKS];
static volatile int32_t cpu_bodies_executed = 0;
static volatile int32_t gpu_bodies_executed = 0;

static uint32_t
apply_mix(uint32_t old_value, uint32_t first, uint32_t second, int salt)
{
    return old_value * 31u + first * 17u + second * 13u + (uint32_t)salt;
}

static uint32_t
apply_inc(uint32_t old_value, int salt)
{
    return old_value * 3u + (uint32_t)salt;
}

static int
cpu_mix(parsec_execution_stream_t *es, parsec_task_exec_t *exec)
{
    parsec_task_t *this_task = exec->task;
    (void)es;
    uint32_t *written, *first, *second;
    int salt;
    parsec_dtd_unpack_args(this_task, &written, &first, &second, &salt);
    *written = apply_mix(*written, *first, *second, salt);
    (void)parsec_atomic_fetch_inc_int32(&cpu_bodies_executed);
    return PARSEC_HOOK_RETURN_DONE;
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
    (void)parsec_atomic_fetch_inc_int32(&cpu_bodies_executed);
    return PARSEC_HOOK_RETURN_DONE;
}

static int
gpu_mix(parsec_execution_stream_t *es, parsec_task_exec_t *exec)
{
    parsec_task_t *this_task = exec->task;
    parsec_gpu_exec_stream_t *gpu_stream = exec->gpu.stream;
    (void)es;
    uint32_t *written, *first, *second;
    int salt;
    parsec_dtd_unpack_args(this_task, &written, &first, &second, &salt);
    memory_pressure_cuda_mix(written, first, second, salt, ((parsec_cuda_exec_stream_t *)gpu_stream)->cuda_stream);
    (void)parsec_atomic_fetch_inc_int32(&gpu_bodies_executed);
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

static uint32_t
initial_value(int tile_index)
{
    return (uint32_t)tile_index * 1000u + 7u;
}

static int
operation_touches(const operation_t *operation, int tile_index)
{
    return operation->write_tile == tile_index ||
           (operation->is_mix && (operation->read_tile_1 == tile_index ||
                                  operation->read_tile_2 == tile_index));
}

/* After a write, does the host (a task on the CPU, a task on another rank, or the final flush) need the
 * data before the next write? Then the GPU task has to push it out. */
static int
host_needs_tile_after(int index)
{
    const int tile_index = operations[index].write_tile;
    for( int later = index + 1; later < nb_tasks; later++ ) {
        const operation_t *operation = &operations[later];
        if( !operation_touches(operation, tile_index) ) {
            continue;
        }
        if( !operation->on_gpu || operation->write_tile % world_size != tile_index % world_size ) {
            return 1;
        }
        if( operation->write_tile == tile_index ) {
            return 0;
        }
    }
    return 1;
}

static void
generate_operations(unsigned int seed, int gpu_percent)
{
    unsigned int state = seed;
#define NEXT_RANDOM() (state = state * 1103515245u + 12345u, (state >> 8))
    for( int index = 0; index < nb_tasks; index++ ) {
        operation_t *operation = &operations[index];
        operation->is_mix = (int)(NEXT_RANDOM() % 100) < mix_percent;
        operation->on_gpu = (int)(NEXT_RANDOM() % 100) < gpu_percent;
        operation->write_tile = (int)(NEXT_RANDOM() % nb_tiles);
        do {
            operation->read_tile_1 = (int)(NEXT_RANDOM() % nb_tiles);
        } while( operation->read_tile_1 == operation->write_tile );
        do {
            operation->read_tile_2 = (int)(NEXT_RANDOM() % nb_tiles);
        } while( operation->read_tile_2 == operation->write_tile ||
                 operation->read_tile_2 == operation->read_tile_1 );
        operation->salt = (int)(NEXT_RANDOM() % 1000);
    }
#undef NEXT_RANDOM
    for( int index = 0; index < nb_tasks; index++ ) {
        operations[index].pushout = operations[index].on_gpu &&
                                    (always_pushout || host_needs_tile_after(index));
        if( print_operations && 0 == my_rank ) {
            const operation_t *operation = &operations[index];
            parsec_output(0, "op %3d: %s%s writes tile %d%s%s (salt %d), on a %s%s\n", index,
                          operation->is_mix ? "Mix" : "Inc", "", operation->write_tile,
                          operation->is_mix ? ", reads tiles " : "", "", operation->salt,
                          operation->on_gpu ? "GPU" : "CPU", operation->pushout ? " with pushout" : "");
            if( operation->is_mix ) {
                parsec_output(0, "        reads tiles %d and %d\n", operation->read_tile_1, operation->read_tile_2);
            }
        }
    }
}

static void
compute_reference(uint32_t *reference)
{
    for( int tile_index = 0; tile_index < nb_tiles; tile_index++ ) {
        reference[tile_index] = initial_value(tile_index);
    }
    for( int index = 0; index < nb_tasks; index++ ) {
        const operation_t *operation = &operations[index];
        if( operation->is_mix ) {
            reference[operation->write_tile] = apply_mix(reference[operation->write_tile],
                                                         reference[operation->read_tile_1],
                                                         reference[operation->read_tile_2],
                                                         operation->salt);
        } else {
            reference[operation->write_tile] = apply_inc(reference[operation->write_tile],
                                                         operation->salt);
        }
    }
}

static int
tile_is_local(parsec_data_collection_t *collection, int tile_index)
{
    return my_rank == (int)collection->rank_of_key(collection, collection->data_key(collection, tile_index, 0));
}

static parsec_data_t *
tile_data(parsec_data_collection_t *collection, int tile_index)
{
    return collection->data_of_key(collection, collection->data_key(collection, tile_index, 0));
}

/* The task bodies of a rank: the operations that write one of its tiles */
static int
count_own_operations(parsec_data_collection_t *collection)
{
    int count = 0;
    for( int index = 0; index < nb_tasks; index++ ) {
        count += tile_is_local(collection, operations[index].write_tile);
    }
    return count;
}

static int
run_scenario(parsec_context_t *context, int gpu_percent)
{
    char name[48];
    snprintf(name, sizeof(name), "memory_pressure:%d%%", gpu_percent);
    int failures = 0, rc, arena;

    parsec_taskpool_t *taskpool = parsec_dtd_taskpool_new();
    parsec_arena_datatype_t *adt = parsec_matrix_adt_new_rect(parsec_datatype_int32_t, tile_ints, 1, tile_ints);
    parsec_dtd_attach_arena_datatype(context, adt, &arena);
    /* The data collection holds 16 byte elements: size its tiles to match the arena */
    int tile_rows = (tile_ints + 3) / 4;
    parsec_tiled_matrix_t *matrix = create_and_distribute_data(my_rank, world_size, tile_rows, nb_tiles);
    parsec_data_collection_t *collection = (parsec_data_collection_t *)matrix;
    parsec_data_collection_set_key(collection, "A");
    parsec_dtd_data_collection_init(collection);
    rc = parsec_context_add_taskpool(context, taskpool);
    PARSEC_CHECK_ERROR(rc, "parsec_context_add_taskpool");

    parsec_task_class_t *mix = parsec_dtd_create_task_class(taskpool, "Mix",
                                                            PASSED_BY_REF, PARSEC_INOUT | arena | PARSEC_AFFINITY,
                                                            PASSED_BY_REF, PARSEC_INPUT | arena,
                                                            PASSED_BY_REF, PARSEC_INPUT | arena,
                                                            sizeof(int), PARSEC_VALUE,
                                                            PARSEC_DTD_ARG_END);
    parsec_dtd_task_class_add_chore(taskpool, mix, PARSEC_DEV_CUDA, gpu_mix);
    parsec_dtd_task_class_add_chore(taskpool, mix, PARSEC_DEV_CPU, cpu_mix);
    parsec_task_class_t *inc = parsec_dtd_create_task_class(taskpool, "Inc",
                                                            PASSED_BY_REF, PARSEC_INOUT | arena | PARSEC_AFFINITY,
                                                            sizeof(int), PARSEC_VALUE,
                                                            PARSEC_DTD_ARG_END);
    parsec_dtd_task_class_add_chore(taskpool, inc, PARSEC_DEV_CUDA, gpu_inc);
    parsec_dtd_task_class_add_chore(taskpool, inc, PARSEC_DEV_CPU, cpu_inc);

    generate_operations(seed_base + (unsigned int)gpu_percent, gpu_percent);
    uint32_t reference[MAX_TILES];
    compute_reference(reference);

    for( int tile_index = 0; tile_index < nb_tiles; tile_index++ ) {
        if( tile_is_local(collection, tile_index) ) {
            *(uint32_t *)tile_data(collection, tile_index)->device_copies[0]->device_private =
                initial_value(tile_index);
        }
    }
    cpu_bodies_executed = gpu_bodies_executed = 0;

    for( int index = 0; index < nb_tasks; index++ ) {
        operation_t *operation = &operations[index];
        const int device_type = operation->on_gpu ? PARSEC_DEV_CUDA : PARSEC_DEV_CPU;
        const int pushout = operation->pushout ? PARSEC_PUSHOUT : PARSEC_DTD_EMPTY_FLAG;
#define TILE(tile_index) parsec_dtd_tile_of(collection, collection->data_key(collection, tile_index, 0))
        if( operation->is_mix ) {
            parsec_dtd_insert_task_with_task_class(taskpool, mix, 0, device_type,
                                                   pushout, TILE(operation->write_tile),
                                                   PARSEC_DTD_EMPTY_FLAG, TILE(operation->read_tile_1),
                                                   PARSEC_DTD_EMPTY_FLAG, TILE(operation->read_tile_2),
                                                   PARSEC_DTD_EMPTY_FLAG, &operation->salt,
                                                   PARSEC_DTD_ARG_END);
        } else {
            parsec_dtd_insert_task_with_task_class(taskpool, inc, 0, device_type,
                                                   pushout, TILE(operation->write_tile),
                                                   PARSEC_DTD_EMPTY_FLAG, &operation->salt,
                                                   PARSEC_DTD_ARG_END);
        }
#undef TILE
    }
    parsec_dtd_data_flush_all(taskpool, collection);
    rc = parsec_taskpool_wait(taskpool);
    PARSEC_CHECK_ERROR(rc, "parsec_taskpool_wait");

    int mismatches = 0;
    for( int tile_index = 0; tile_index < nb_tiles; tile_index++ ) {
        if( !tile_is_local(collection, tile_index) ) {
            continue;
        }
        const uint32_t value = *(uint32_t *)tile_data(collection, tile_index)->device_copies[0]->device_private;
        if( value != reference[tile_index] ) {
            if( mismatches < 5 ) {
                parsec_output(0, "[%s] tile %d holds %u, expected %u\n", name, tile_index, value,
                              reference[tile_index]);
            }
            mismatches++;
        }
    }
    failures += mismatches;
    const int expected_bodies = count_own_operations(collection);
    if( expected_bodies != cpu_bodies_executed + gpu_bodies_executed ) {
        parsec_output(0, "[%s] FAILED: %d bodies executed on rank %d, expected %d\n", name,
                      cpu_bodies_executed + gpu_bodies_executed, my_rank, expected_bodies);
        failures++;
    }
    parsec_output(0, "[%s] rank %d: %d tasks, %d ran on a GPU\n", name, my_rank, expected_bodies,
                  gpu_bodies_executed);

    parsec_dtd_task_class_release(taskpool, mix);
    parsec_dtd_task_class_release(taskpool, inc);
    parsec_taskpool_free(taskpool);
    parsec_dtd_data_collection_fini(collection);
    free_data(matrix);
    parsec_dtd_free_arena_datatype(context, arena);
    return failures;
}

int main(int argc, char **argv)
{
    parsec_context_t *parsec;
    int rank, world, rc, failures = 0, require_gpu = 0, forced_pushout = 0;

    for( int i = 1; i < argc; ) {
        int consumed = 0;
        if( 0 == strcmp(argv[i], "--require-gpu") ) {
            require_gpu = 1;
            consumed = 1;
        } else if( 0 == strcmp(argv[i], "--print-ops") ) {
            print_operations = 1;
            consumed = 1;
        } else if( 0 == strcmp(argv[i], "--always-pushout") ) {
            forced_pushout = 1;
            consumed = 1;
        } else if( i + 1 < argc && 0 == strcmp(argv[i], "--seed") ) {
            seed_base = (unsigned int)atoi(argv[i + 1]);
            consumed = 2;
        } else if( i + 1 < argc && 0 == strcmp(argv[i], "--mix-percent") ) {
            mix_percent = atoi(argv[i + 1]);
            consumed = 2;
        } else if( i + 1 < argc && 0 == strcmp(argv[i], "--tile-ints") ) {
            tile_ints = atoi(argv[i + 1]);
            consumed = 2;
        } else if( i + 1 < argc && 0 == strcmp(argv[i], "--tiles") ) {
            nb_tiles = atoi(argv[i + 1]);
            consumed = 2;
        } else if( i + 1 < argc && 0 == strcmp(argv[i], "--tasks") ) {
            nb_tasks = atoi(argv[i + 1]);
            consumed = 2;
        }
        if( 0 == consumed ) {
            i++;
            continue;
        }
        for( int j = i; j + consumed <= argc; j++ ) argv[j] = argv[j + consumed];
        argc -= consumed;
    }
    if( nb_tiles < 4 || nb_tiles > MAX_TILES || nb_tasks < 1 || nb_tasks > MAX_TASKS || tile_ints < 1 ) {
        fprintf(stderr, "Out of range option: --tiles is 4 to %d, --tasks at most %d\n", MAX_TILES, MAX_TASKS);
        return 2;
    }

    rc = parsec_tests_context_init(-1, PARSEC_TEST_THREAD_SERIALIZED, &argc, &argv, &parsec, &rank, &world);
    PARSEC_CHECK_ERROR(rc, "parsec_tests_context_init");
    my_rank = rank;
    world_size = world;

    int nb_gpus = 0;
    for( unsigned int device = 0; device < parsec_nb_devices; device++ ) {
        parsec_device_module_t *module = parsec_mca_device_get(device);
        if( NULL != module && (module->type & PARSEC_DEV_CUDA) ) {
            nb_gpus++;
        }
    }
    if( 0 == nb_gpus ) {
        parsec_output(0, "No CUDA device: %s\n", require_gpu ? "FAILED, a GPU is required" : "skipping");
        failures = require_gpu;
        rc = parsec_tests_context_fini(&parsec);
        PARSEC_CHECK_ERROR(rc, "parsec_tests_context_fini");
        return failures;
    }
    /* With several devices or ranks, the next user of a tile is often elsewhere: the data goes through the host */
    always_pushout = forced_pushout || nb_gpus > 1 || world > 1;

    rc = parsec_context_start(parsec);
    PARSEC_CHECK_ERROR(rc, "parsec_context_start");
    failures += run_scenario(parsec, 100);
    failures += run_scenario(parsec, 70);
    failures += run_scenario(parsec, 30);
    rc = parsec_context_wait(parsec);
    PARSEC_CHECK_ERROR(rc, "parsec_context_wait");

    parsec_output(0, 0 != failures ? "DTD memory pressure on GPUs: %d checks FAILED\n"
                                   : "DTD memory pressure on GPUs: all checks passed (%d)\n", failures);
    rc = parsec_tests_context_fini(&parsec);
    PARSEC_CHECK_ERROR(rc, "parsec_tests_context_fini");
    return (0 != failures) ? 1 : 0;
}
