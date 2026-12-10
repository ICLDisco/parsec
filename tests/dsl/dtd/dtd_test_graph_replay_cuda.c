/*
 * Copyright (c) 2026      NVIDIA Corporation.  All rights reserved.
 */

/* Record and replay of DTD task sequences whose tasks run on GPUs.
 *
 * The sequence is the one of the CPU test (an order sensitive mix of tiles), with
 * every task placed at random on a GPU or on the CPU. The tiles go from the host to
 * the devices and back, between devices, and are written by tasks on both sides. As
 * the regular insertion requires, a write that the host must see afterwards (the
 * next user of the tile is on the CPU, or the tile is flushed) asks for
 * PARSEC_PUSHOUT. The final values are compared with a sequential reference, for
 * the regular insertion and for repeated launches of the recorded graph.
 *
 * A second scenario records a run of PARSEC_ATOMIC_WRITE tasks that only have a GPU
 * chore: all its members must execute on one device at every launch, with the data
 * starting on the host or on a device.
 *
 * Options, to isolate a failure: --tiles, --tasks, --launches, --seed, --mix-percent
 * (share of the tasks that read two tiles), --tile-ints (a tile larger than a device
 * block, with --mca device_cuda_memory_number_of_blocks, makes the devices evict) and
 * --always-pushout (implied when there is more than one device or rank),
 * --no-forced-pushout (keep to what the tasks need) and --baseline-only (the regular
 * insertion alone, to see whether a failure is the graph's).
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
#include "parsec/data_dist/matrix/two_dim_rectangle_cyclic.h"

extern void graph_replay_cuda_mix(uint32_t *written, const uint32_t *first, const uint32_t *second,
                                  int salt, void *stream);
extern void graph_replay_cuda_inc(uint32_t *written, int salt, void *stream);
extern void graph_replay_cuda_aw_init(uint32_t *shared, void *stream);
extern void graph_replay_cuda_aw_write(uint32_t *shared, int slot, void *stream);
extern void graph_replay_cuda_aw_verify(uint32_t *shared, int expected_members, int nb_slots, void *stream);

/* ------------------------------------------------------------------------- */
/* Fixture: a taskpool over a data collection of one-element tiles           */
/* ------------------------------------------------------------------------- */

/* Number of 32 bit integers in a tile. Only the first one is used by the bodies: a larger tile is
 * there to make the devices run out of memory and evict. */
static int tile_ints = 1;

/* On several ranks the tile of index i is owned by the rank i % world, and the task that writes it
 * runs there. Every rank inserts, or records, the whole sequence. */
static int my_rank = 0;
static int world_size = 1;

typedef struct {
    parsec_context_t         *context;
    parsec_taskpool_t        *taskpool;
    parsec_tiled_matrix_t    *matrix;
    parsec_data_collection_t *collection;
    int                       arena;
    int                       nb_tiles;
} fixture_t;

static void
fixture_init(fixture_t *fixture, parsec_context_t *context, int nb_tiles)
{
    int rc;
    fixture->context = context;
    fixture->nb_tiles = nb_tiles;
    fixture->taskpool = parsec_dtd_taskpool_new();

    parsec_arena_datatype_t *adt = parsec_matrix_adt_new_rect(parsec_datatype_int32_t, tile_ints, 1, tile_ints);
    parsec_dtd_attach_arena_datatype(context, adt, &fixture->arena);

    fixture->matrix = create_and_distribute_data(my_rank, world_size, tile_ints, nb_tiles);
    fixture->collection = (parsec_data_collection_t *)fixture->matrix;
    parsec_data_collection_set_key(fixture->collection, "A");
    parsec_dtd_data_collection_init(fixture->collection);

    rc = parsec_context_add_taskpool(context, fixture->taskpool);
    PARSEC_CHECK_ERROR(rc, "parsec_context_add_taskpool");
}

static void
fixture_fini(fixture_t *fixture)
{
    parsec_taskpool_free(fixture->taskpool);
    parsec_dtd_data_collection_fini(fixture->collection);
    free_data(fixture->matrix);
    parsec_dtd_free_arena_datatype(fixture->context, fixture->arena);
}

static parsec_dtd_tile_t *
tile_of(fixture_t *fixture, int tile_index)
{
    parsec_data_collection_t *collection = fixture->collection;
    return parsec_dtd_tile_of(collection, collection->data_key(collection, tile_index, 0));
}

static int
tile_is_local(fixture_t *fixture, int tile_index)
{
    parsec_data_collection_t *collection = fixture->collection;
    return my_rank == (int)collection->rank_of_key(collection, collection->data_key(collection, tile_index, 0));
}

static uint32_t *
tile_storage(fixture_t *fixture, int tile_index)
{
    parsec_data_collection_t *collection = fixture->collection;
    parsec_data_t *data = collection->data_of_key(collection, collection->data_key(collection, tile_index, 0));
    return (uint32_t *)data->device_copies[0]->device_private;
}

static void
wait_for_taskpool(fixture_t *fixture)
{
    int rc = parsec_taskpool_wait(fixture->taskpool);
    PARSEC_CHECK_ERROR(rc, "parsec_taskpool_wait");
}

static int
expect(int condition, const char *scenario, const char *what)
{
    if( !condition ) {
        parsec_output(0, "[%s] FAILED: %s\n", scenario, what);
        return 1;
    }
    return 0;
}

/* ------------------------------------------------------------------------- */
/* The task classes: a body for the CPU and a body for the GPUs              */
/* ------------------------------------------------------------------------- */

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

static volatile int32_t cpu_bodies_executed = 0;
static volatile int32_t gpu_bodies_executed = 0;

static int
cpu_mix(parsec_execution_stream_t *es, parsec_task_t *this_task)
{
    (void)es;
    uint32_t *written, *first, *second;
    int salt;
    parsec_dtd_unpack_args(this_task, &written, &first, &second, &salt);
    *written = apply_mix(*written, *first, *second, salt);
    (void)parsec_atomic_fetch_inc_int32(&cpu_bodies_executed);
    return PARSEC_HOOK_RETURN_DONE;
}

static int
cpu_inc(parsec_execution_stream_t *es, parsec_task_t *this_task)
{
    (void)es;
    uint32_t *written;
    int salt;
    parsec_dtd_unpack_args(this_task, &written, &salt);
    *written = apply_inc(*written, salt);
    (void)parsec_atomic_fetch_inc_int32(&cpu_bodies_executed);
    return PARSEC_HOOK_RETURN_DONE;
}

static int
gpu_mix(parsec_device_gpu_module_t *gpu_device, parsec_gpu_task_t *gpu_task,
        parsec_gpu_exec_stream_t *gpu_stream)
{
    (void)gpu_device;
    parsec_task_t *this_task = gpu_task->ec;
    uint32_t *written, *first, *second;
    int salt;
    parsec_dtd_unpack_args(this_task, &written, &first, &second, &salt);
    graph_replay_cuda_mix(written, first, second, salt,
                          ((parsec_cuda_exec_stream_t *)gpu_stream)->cuda_stream);
    (void)parsec_atomic_fetch_inc_int32(&gpu_bodies_executed);
    return PARSEC_HOOK_RETURN_DONE;
}

static int
gpu_inc(parsec_device_gpu_module_t *gpu_device, parsec_gpu_task_t *gpu_task,
        parsec_gpu_exec_stream_t *gpu_stream)
{
    (void)gpu_device;
    parsec_task_t *this_task = gpu_task->ec;
    uint32_t *written;
    int salt;
    parsec_dtd_unpack_args(this_task, &written, &salt);
    graph_replay_cuda_inc(written, salt, ((parsec_cuda_exec_stream_t *)gpu_stream)->cuda_stream);
    (void)parsec_atomic_fetch_inc_int32(&gpu_bodies_executed);
    return PARSEC_HOOK_RETURN_DONE;
}

typedef struct {
    parsec_task_class_t *mix;
    parsec_task_class_t *inc;
} task_classes_t;

static void
create_task_classes(fixture_t *fixture, task_classes_t *classes)
{
    parsec_taskpool_t *taskpool = fixture->taskpool;
    const int arena = fixture->arena;

    classes->mix = parsec_dtd_create_task_class(taskpool, "Mix",
                                                PASSED_BY_REF, PARSEC_INOUT | arena | PARSEC_AFFINITY,
                                                PASSED_BY_REF, PARSEC_INPUT | arena,
                                                PASSED_BY_REF, PARSEC_INPUT | arena,
                                                sizeof(int), PARSEC_VALUE,
                                                PARSEC_DTD_ARG_END);
    parsec_dtd_task_class_add_chore(taskpool, classes->mix, PARSEC_DEV_CUDA, gpu_mix);
    parsec_dtd_task_class_add_chore(taskpool, classes->mix, PARSEC_DEV_CPU, cpu_mix);

    classes->inc = parsec_dtd_create_task_class(taskpool, "Inc",
                                                PASSED_BY_REF, PARSEC_INOUT | arena | PARSEC_AFFINITY,
                                                sizeof(int), PARSEC_VALUE,
                                                PARSEC_DTD_ARG_END);
    parsec_dtd_task_class_add_chore(taskpool, classes->inc, PARSEC_DEV_CUDA, gpu_inc);
    parsec_dtd_task_class_add_chore(taskpool, classes->inc, PARSEC_DEV_CPU, cpu_inc);
}

static void
release_task_classes(fixture_t *fixture, task_classes_t *classes)
{
    parsec_dtd_task_class_release(fixture->taskpool, classes->mix);
    parsec_dtd_task_class_release(fixture->taskpool, classes->inc);
}

/* ------------------------------------------------------------------------- */
/* Scenario: differential                                                    */
/* ------------------------------------------------------------------------- */

#define DIFF_MAX_TILES   12
#define DIFF_MAX_TASKS   1500
#define DIFF_MAX_LAUNCHES 5

/* Sizes of the scenario, lowered from the command line to isolate a failure */
static int diff_nb_tiles = DIFF_MAX_TILES;
static int diff_nb_tasks = DIFF_MAX_TASKS;
static int diff_nb_launches = DIFF_MAX_LAUNCHES;
static int mix_percent = 70;    /* the other tasks only write one tile, without readers */
static unsigned int seed_base = 20260617u;
static int baseline_only = 0;        /* run the regular insertion alone, to see whether a failure is the graph's */
static int never_force_pushout = 0;  /* keep to what the tasks need, even with several devices or ranks */
static int always_pushout = 0;  /* ask for the data on the host after every write on a GPU */

typedef struct {
    int is_mix;
    int on_gpu;
    int write_tile;
    int read_tile_1;
    int read_tile_2;
    int salt;
    int pushout;   /* the host needs the tile after this write */
} operation_t;

static operation_t operations[DIFF_MAX_TASKS];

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

/* After a write, who needs the data on the host? Any task on the CPU or on another rank that uses
 * the tile before the next write (that one included), and the flush at the end. */
static int
host_needs_tile_after(int index)
{
    const int tile_index = operations[index].write_tile;
    for( int later = index + 1; later < diff_nb_tasks; later++ ) {
        const operation_t *operation = &operations[later];
        if( !operation_touches(operation, tile_index) ) {
            continue;
        }
        /* A task on another rank gets the data from a message, which is sent from the host. */
        if( !operation->on_gpu || operation->write_tile % world_size != tile_index % world_size ) {
            return 1;
        }
        if( operation->write_tile == tile_index ) {
            return 0;  /* a GPU task overwrites it: the next one decides */
        }
    }
    return 1;  /* flushed at the end */
}

static void
generate_operations(unsigned int seed, int gpu_percent)
{
    unsigned int state = seed;
#define NEXT_RANDOM() (state = state * 1103515245u + 12345u, (state >> 8))
    for( int index = 0; index < diff_nb_tasks; index++ ) {
        operation_t *operation = &operations[index];
        operation->is_mix = (int)(NEXT_RANDOM() % 100) < mix_percent;
        operation->on_gpu = (int)(NEXT_RANDOM() % 100) < gpu_percent;
        operation->write_tile = (int)(NEXT_RANDOM() % diff_nb_tiles);
        do {
            operation->read_tile_1 = (int)(NEXT_RANDOM() % diff_nb_tiles);
        } while( operation->read_tile_1 == operation->write_tile );
        do {
            operation->read_tile_2 = (int)(NEXT_RANDOM() % diff_nb_tiles);
        } while( operation->read_tile_2 == operation->write_tile ||
                 operation->read_tile_2 == operation->read_tile_1 );
        operation->salt = (int)(NEXT_RANDOM() % 1000);
    }
#undef NEXT_RANDOM
    for( int index = 0; index < diff_nb_tasks; index++ ) {
        operations[index].pushout = operations[index].on_gpu &&
                                    (always_pushout || host_needs_tile_after(index));
    }
}

static void
compute_reference(uint32_t *reference)
{
    for( int tile_index = 0; tile_index < diff_nb_tiles; tile_index++ ) {
        reference[tile_index] = initial_value(tile_index);
    }
    for( int index = 0; index < diff_nb_tasks; index++ ) {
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

/* Write the initial values on the host the way a task on the CPU does: the new version of the
 * host copy makes the copies the devices kept stale, and the host owns the data again. Writing
 * the memory alone would leave a device holding the previous results as if they were current. */
static void
reset_tiles(fixture_t *fixture)
{
    parsec_data_collection_t *collection = fixture->collection;
    for( int tile_index = 0; tile_index < diff_nb_tiles; tile_index++ ) {
        if( !tile_is_local(fixture, tile_index) ) {
            continue;
        }
        parsec_data_t *data = collection->data_of_key(collection, collection->data_key(collection, tile_index, 0));
        parsec_data_copy_t *host_copy = data->device_copies[0];
        *(uint32_t *)host_copy->device_private = initial_value(tile_index);
        host_copy->version++;
        if( data->owner_device >= 0 ) {
            parsec_data_transfer_ownership_to_copy(data, 0, PARSEC_FLOW_ACCESS_WRITE);
        }
    }
}

static int
count_mismatches(fixture_t *fixture, const uint32_t *reference, const char *what)
{
    int mismatches = 0;
    for( int tile_index = 0; tile_index < diff_nb_tiles; tile_index++ ) {
        if( !tile_is_local(fixture, tile_index) ) {
            continue;
        }
        uint32_t value = *tile_storage(fixture, tile_index);
        if( value != reference[tile_index] ) {
            if( mismatches < 5 ) {
                parsec_output(0, "[gpu_differential] %s: tile %d holds %u, expected %u\n",
                              what, tile_index, value, reference[tile_index]);
            }
            mismatches++;
        }
    }
    return mismatches;
}

/* The operations that run on this rank: the ones that write one of its tiles. */
static int
count_own_operations(fixture_t *fixture)
{
    int count = 0;
    for( int index = 0; index < diff_nb_tasks; index++ ) {
        count += tile_is_local(fixture, operations[index].write_tile);
    }
    return count;
}

static void
insert_operations(fixture_t *fixture, const task_classes_t *classes)
{
    parsec_taskpool_t *taskpool = fixture->taskpool;
    for( int index = 0; index < diff_nb_tasks; index++ ) {
        operation_t *operation = &operations[index];
        const int device_type = operation->on_gpu ? PARSEC_DEV_CUDA : PARSEC_DEV_CPU;
        const int pushout = operation->pushout ? PARSEC_PUSHOUT : PARSEC_DTD_EMPTY_FLAG;
        if( operation->is_mix ) {
            parsec_dtd_insert_task_with_task_class(taskpool, classes->mix, 0, device_type,
                                                   pushout, tile_of(fixture, operation->write_tile),
                                                   PARSEC_DTD_EMPTY_FLAG, tile_of(fixture, operation->read_tile_1),
                                                   PARSEC_DTD_EMPTY_FLAG, tile_of(fixture, operation->read_tile_2),
                                                   PARSEC_DTD_EMPTY_FLAG, &operation->salt,
                                                   PARSEC_DTD_ARG_END);
        } else {
            parsec_dtd_insert_task_with_task_class(taskpool, classes->inc, 0, device_type,
                                                   pushout, tile_of(fixture, operation->write_tile),
                                                   PARSEC_DTD_EMPTY_FLAG, &operation->salt,
                                                   PARSEC_DTD_ARG_END);
        }
    }
}

static int
scenario_gpu_differential(parsec_context_t *context, int gpu_percent)
{
    char name[48];
    snprintf(name, sizeof(name), "gpu_differential:%d%%", gpu_percent);
    int failures = 0, rc;
    fixture_t fixture;
    task_classes_t classes;
    fixture_init(&fixture, context, diff_nb_tiles);
    create_task_classes(&fixture, &classes);

    generate_operations(seed_base + (unsigned int)gpu_percent, gpu_percent);
    uint32_t reference[DIFF_MAX_TILES];
    compute_reference(reference);

    /* The regular insertion, as the baseline. */
    reset_tiles(&fixture);
    cpu_bodies_executed = gpu_bodies_executed = 0;
    insert_operations(&fixture, &classes);
    parsec_dtd_data_flush_all(fixture.taskpool, fixture.collection);
    wait_for_taskpool(&fixture);
    failures += count_mismatches(&fixture, reference, "insertion");
    const int expected_bodies = count_own_operations(&fixture);
    failures += expect(expected_bodies == cpu_bodies_executed + gpu_bodies_executed, name,
                       "insertion ran the bodies of the rank once");
    const int32_t expected_gpu_bodies = gpu_bodies_executed;
    if( baseline_only ) {
        release_task_classes(&fixture, &classes);
        fixture_fini(&fixture);
        return failures;
    }

    /* Capture once, with the flush of the data inside the capture. */
    rc = parsec_dtd_graph_begin_capture(fixture.taskpool);
    PARSEC_CHECK_ERROR(rc, "parsec_dtd_graph_begin_capture");
    cpu_bodies_executed = gpu_bodies_executed = 0;
    insert_operations(&fixture, &classes);
    parsec_dtd_data_flush_all(fixture.taskpool, fixture.collection);
    parsec_dtd_graph_t *graph = NULL;
    rc = parsec_dtd_graph_end_capture(fixture.taskpool, &graph);
    PARSEC_CHECK_ERROR(rc, "parsec_dtd_graph_end_capture");
    failures += expect(0 == cpu_bodies_executed + gpu_bodies_executed, name, "capture executes nothing");
    parsec_output(0, "[%s] rank %d graph: %d tasks (%d operations, %d on a GPU), %d dependencies\n", name,
                  my_rank, parsec_dtd_graph_nb_tasks(graph), expected_bodies, expected_gpu_bodies,
                  parsec_dtd_graph_nb_edges(graph));

    failures += expect(PARSEC_SUCCESS == parsec_dtd_graph_set_profiling(graph, 1), name, "profiling can be turned on");
    for( int launch = 0; launch < diff_nb_launches; launch++ ) {
        reset_tiles(&fixture);
        cpu_bodies_executed = gpu_bodies_executed = 0;
        rc = parsec_dtd_graph_launch(graph);
        PARSEC_CHECK_ERROR(rc, "parsec_dtd_graph_launch");
        wait_for_taskpool(&fixture);

        char what[64];
        snprintf(what, sizeof(what), "launch %d", launch);
        failures += count_mismatches(&fixture, reference, what);
        failures += expect(expected_bodies == cpu_bodies_executed + gpu_bodies_executed, name,
                           "a launch ran the bodies of the rank exactly once");
        failures += expect(expected_gpu_bodies == gpu_bodies_executed, name,
                           "a launch ran the bodies on the devices they were placed on");
    }

    /* What the profile says about where the tasks ran, and what they had to bring along */
    int nb_on_gpu = 0, wrong_count = 0, wrong_device = 0, wrong_time = 0;
    int64_t bytes_moved_to_gpus = 0;
    for( int index = 0; index < parsec_dtd_graph_nb_tasks(graph); index++ ) {
        parsec_dtd_graph_task_profile_t profile;
        failures += expect(PARSEC_SUCCESS == parsec_dtd_graph_get_task_profile(graph, index, &profile), name,
                           "the profile of a task can be read");
        wrong_count += (diff_nb_launches != profile.nb_runs);
        wrong_time += (profile.duration_ns < 0 || profile.mean_duration_ns < 0 || profile.wait_ns < 0);
        if( PARSEC_DEV_CUDA == profile.device_type ) {
            nb_on_gpu++;
            wrong_device += (profile.device_index < 1);  /* 0 is the host */
            bytes_moved_to_gpus += profile.bytes_moved;
        } else {
            wrong_device += (PARSEC_DEV_CPU != profile.device_type || 0 != profile.device_index);
        }
    }
    failures += expect(0 == wrong_count, name, "the profile counted every launch of every task");
    failures += expect(0 == wrong_time, name, "durations and waits are measured");
    failures += expect(expected_gpu_bodies == nb_on_gpu, name, "the profile says which tasks ran on a GPU");
    failures += expect(0 == wrong_device, name, "the device a task ran on is a GPU or the host, as its type says");
    failures += expect(0 == nb_on_gpu || bytes_moved_to_gpus > 0, name,
                       "data had to be brought to the GPUs, the tiles start every launch on the host");

    rc = parsec_dtd_graph_destroy(graph);
    failures += expect(PARSEC_SUCCESS == rc, name, "destroy of an idle graph succeeds");

    release_task_classes(&fixture, &classes);
    fixture_fini(&fixture);
    return failures;
}

/* ------------------------------------------------------------------------- */
/* Scenario: a run of PARSEC_ATOMIC_WRITE tasks on a GPU                     */
/* ------------------------------------------------------------------------- */

/* The members of a run write the same tile at the same time, so they all have to execute on the
 * same device, whichever it is, at every launch. Each adds one to a counter, atomically, and
 * leaves its mark in its own slot. A task that follows the run checks them all on the device,
 * and pushes the tile out for the host to check as well.
 *
 *   word 0                       counter
 *   words 1 .. members           one slot per member
 *   word members + 1             mismatches found by the task that follows the run
 */
#define AW_MEMBERS   24
#define AW_TILE_INTS 64

static volatile int32_t aw_device_of_member[AW_MEMBERS];
static volatile int32_t aw_members_executed = 0;
static volatile int32_t aw_init_executed = 0;

static int
cpu_aw_init(parsec_execution_stream_t *es, parsec_task_t *this_task)
{
    (void)es;
    uint32_t *shared;
    parsec_dtd_unpack_args(this_task, &shared);
    memset(shared, 0, AW_TILE_INTS * sizeof(uint32_t));
    (void)parsec_atomic_fetch_inc_int32(&aw_init_executed);
    return PARSEC_HOOK_RETURN_DONE;
}

static int
gpu_aw_init(parsec_device_gpu_module_t *gpu_device, parsec_gpu_task_t *gpu_task,
            parsec_gpu_exec_stream_t *gpu_stream)
{
    (void)gpu_device;
    uint32_t *shared;
    parsec_dtd_unpack_args(gpu_task->ec, &shared);
    graph_replay_cuda_aw_init(shared, ((parsec_cuda_exec_stream_t *)gpu_stream)->cuda_stream);
    (void)parsec_atomic_fetch_inc_int32(&aw_init_executed);
    return PARSEC_HOOK_RETURN_DONE;
}

static int
gpu_aw_write(parsec_device_gpu_module_t *gpu_device, parsec_gpu_task_t *gpu_task,
             parsec_gpu_exec_stream_t *gpu_stream)
{
    uint32_t *shared;
    int slot;
    parsec_dtd_unpack_args(gpu_task->ec, &shared, &slot);
    aw_device_of_member[slot] = gpu_device->super.device_index;
    graph_replay_cuda_aw_write(shared, slot, ((parsec_cuda_exec_stream_t *)gpu_stream)->cuda_stream);
    (void)parsec_atomic_fetch_inc_int32(&aw_members_executed);
    return PARSEC_HOOK_RETURN_DONE;
}

static int
gpu_aw_verify(parsec_device_gpu_module_t *gpu_device, parsec_gpu_task_t *gpu_task,
              parsec_gpu_exec_stream_t *gpu_stream)
{
    (void)gpu_device;
    uint32_t *shared;
    int expected_members;
    parsec_dtd_unpack_args(gpu_task->ec, &shared, &expected_members);
    graph_replay_cuda_aw_verify(shared, expected_members, AW_MEMBERS,
                                ((parsec_cuda_exec_stream_t *)gpu_stream)->cuda_stream);
    return PARSEC_HOOK_RETURN_DONE;
}

typedef struct {
    parsec_task_class_t *init;
    parsec_task_class_t *write;
    parsec_task_class_t *verify;
} atomic_write_classes_t;

static void
insert_atomic_write_sequence(fixture_t *fixture, const atomic_write_classes_t *classes)
{
    parsec_taskpool_t *taskpool = fixture->taskpool;
    int expected_members = AW_MEMBERS;
    parsec_dtd_insert_task_with_task_class(taskpool, classes->init, 0, PARSEC_DEV_ALL,
                                           PARSEC_AFFINITY, tile_of(fixture, 0),
                                           PARSEC_DTD_ARG_END);
    for( int slot = 0; slot < AW_MEMBERS; slot++ ) {
        parsec_dtd_insert_task_with_task_class(taskpool, classes->write, 0, PARSEC_DEV_CUDA,
                                               PARSEC_DTD_EMPTY_FLAG, tile_of(fixture, 0),
                                               PARSEC_DTD_EMPTY_FLAG, &slot,
                                               PARSEC_DTD_ARG_END);
    }
    parsec_dtd_insert_task_with_task_class(taskpool, classes->verify, 0, PARSEC_DEV_CUDA,
                                           PARSEC_PUSHOUT | PARSEC_AFFINITY, tile_of(fixture, 0),
                                           PARSEC_DTD_EMPTY_FLAG, &expected_members,
                                           PARSEC_DTD_ARG_END);
    parsec_dtd_data_flush_all(taskpool, fixture->collection);
}

/* What the host holds once the sequence is over, and where the members ran */
static int
check_atomic_write_result(fixture_t *fixture, const char *name, const char *when)
{
    int failures = 0;
    const uint32_t *shared = tile_storage(fixture, 0);
    char what[96];

    snprintf(what, sizeof(what), "%s: the counter holds the number of members", when);
    failures += expect(AW_MEMBERS == shared[0], name, what);
    int wrong_slots = 0;
    for( int slot = 0; slot < AW_MEMBERS; slot++ ) {
        wrong_slots += ((uint32_t)(slot + 1) != shared[1 + slot]);
    }
    snprintf(what, sizeof(what), "%s: every member left its mark", when);
    failures += expect(0 == wrong_slots, name, what);
    snprintf(what, sizeof(what), "%s: the task after the run saw every write", when);
    failures += expect(0 == shared[AW_MEMBERS + 1], name, what);

    int distinct_devices = 0;
    for( int slot = 1; slot < AW_MEMBERS; slot++ ) {
        distinct_devices += (aw_device_of_member[slot] != aw_device_of_member[0]);
    }
    snprintf(what, sizeof(what), "%s: the members executed, all on one device", when);
    failures += expect(aw_device_of_member[0] > 0 && 0 == distinct_devices, name, what);
    snprintf(what, sizeof(what), "%s: every member executed once", when);
    failures += expect(AW_MEMBERS == aw_members_executed, name, what);
    return failures;
}

static void
reset_atomic_write_counters(void)
{
    for( int slot = 0; slot < AW_MEMBERS; slot++ ) {
        aw_device_of_member[slot] = -1;
    }
    aw_members_executed = 0;
    aw_init_executed = 0;
}

/* The data starts from the host (the run has to bring it to a device), or from a GPU task, and
 * the run has to follow it. */
static int
scenario_atomic_write_gpu(parsec_context_t *context, int init_on_gpu)
{
    const char *name = init_on_gpu ? "atomic_write_gpu:owner" : "atomic_write_gpu:host";
    int failures = 0, rc;

    const int saved_tile_ints = tile_ints;
    tile_ints = AW_TILE_INTS;
    fixture_t fixture;
    fixture_init(&fixture, context, 1);
    tile_ints = saved_tile_ints;

    parsec_taskpool_t *taskpool = fixture.taskpool;
    atomic_write_classes_t classes;
    classes.init = parsec_dtd_create_task_class(taskpool, "AwInit",
                                                PASSED_BY_REF, PARSEC_INOUT | fixture.arena | PARSEC_AFFINITY,
                                                PARSEC_DTD_ARG_END);
    parsec_dtd_task_class_add_chore(taskpool, classes.init, init_on_gpu ? PARSEC_DEV_CUDA : PARSEC_DEV_CPU,
                                    init_on_gpu ? (void *)gpu_aw_init : (void *)cpu_aw_init);
    classes.write = parsec_dtd_create_task_class(taskpool, "AwWrite",
                                                 PASSED_BY_REF, PARSEC_ATOMIC_WRITE | fixture.arena,
                                                 sizeof(int), PARSEC_VALUE,
                                                 PARSEC_DTD_ARG_END);
    parsec_dtd_task_class_add_chore(taskpool, classes.write, PARSEC_DEV_CUDA, gpu_aw_write);
    classes.verify = parsec_dtd_create_task_class(taskpool, "AwVerify",
                                                  PASSED_BY_REF, PARSEC_INOUT | fixture.arena,
                                                  sizeof(int), PARSEC_VALUE,
                                                  PARSEC_DTD_ARG_END);
    parsec_dtd_task_class_add_chore(taskpool, classes.verify, PARSEC_DEV_CUDA, gpu_aw_verify);

    /* The regular insertion, as the baseline. */
    reset_atomic_write_counters();
    insert_atomic_write_sequence(&fixture, &classes);
    wait_for_taskpool(&fixture);
    failures += check_atomic_write_result(&fixture, name, "insertion");

    rc = parsec_dtd_graph_begin_capture(taskpool);
    PARSEC_CHECK_ERROR(rc, "parsec_dtd_graph_begin_capture");
    reset_atomic_write_counters();
    insert_atomic_write_sequence(&fixture, &classes);
    parsec_dtd_graph_t *graph = NULL;
    rc = parsec_dtd_graph_end_capture(taskpool, &graph);
    PARSEC_CHECK_ERROR(rc, "parsec_dtd_graph_end_capture");
    failures += expect(0 == aw_members_executed + aw_init_executed, name, "capture executes nothing");
    parsec_output(0, "[%s] graph: %d tasks, %d dependencies\n", name,
                  parsec_dtd_graph_nb_tasks(graph), parsec_dtd_graph_nb_edges(graph));

    for( int launch = 0; launch < 5; launch++ ) {
        reset_atomic_write_counters();
        rc = parsec_dtd_graph_launch(graph);
        PARSEC_CHECK_ERROR(rc, "parsec_dtd_graph_launch");
        wait_for_taskpool(&fixture);
        char when[32];
        snprintf(when, sizeof(when), "launch %d", launch);
        failures += check_atomic_write_result(&fixture, name, when);
        failures += expect(1 == aw_init_executed, name, "the initialization executed once per launch");
    }

    rc = parsec_dtd_graph_destroy(graph);
    failures += expect(PARSEC_SUCCESS == rc, name, "destroy of an idle graph succeeds");

    parsec_dtd_task_class_release(taskpool, classes.init);
    parsec_dtd_task_class_release(taskpool, classes.write);
    parsec_dtd_task_class_release(taskpool, classes.verify);
    fixture_fini(&fixture);
    return failures;
}

/* ------------------------------------------------------------------------- */

int main(int argc, char **argv)
{
    parsec_context_t *parsec;
    int rank, world, rc, failures = 0, require_gpu = 0;

    /* The options of this test, consumed here so that parsec_init() only sees its own */
    for( int i = 1; i < argc; ) {
        int consumed = 0;
        if( 0 == strcmp(argv[i], "--require-gpu") ) {
            require_gpu = 1;
            consumed = 1;
        } else if( 0 == strcmp(argv[i], "--always-pushout") ) {
            always_pushout = 1;
            consumed = 1;
        } else if( 0 == strcmp(argv[i], "--baseline-only") ) {
            baseline_only = 1;
            consumed = 1;
        } else if( 0 == strcmp(argv[i], "--no-forced-pushout") ) {
            never_force_pushout = 1;
            consumed = 1;
        } else if( 0 == strcmp(argv[i], "--seed") && i + 1 < argc ) {
            seed_base = (unsigned int)atoi(argv[i + 1]);
            consumed = 2;
        } else if( 0 == strcmp(argv[i], "--mix-percent") && i + 1 < argc ) {
            mix_percent = atoi(argv[i + 1]);
            consumed = 2;
        } else if( 0 == strcmp(argv[i], "--tile-ints") && i + 1 < argc ) {
            tile_ints = atoi(argv[i + 1]);
            consumed = 2;
        } else if( 0 == strcmp(argv[i], "--tiles") && i + 1 < argc ) {
            diff_nb_tiles = atoi(argv[i + 1]);
            consumed = 2;
        } else if( 0 == strcmp(argv[i], "--tasks") && i + 1 < argc ) {
            diff_nb_tasks = atoi(argv[i + 1]);
            consumed = 2;
        } else if( 0 == strcmp(argv[i], "--launches") && i + 1 < argc ) {
            diff_nb_launches = atoi(argv[i + 1]);
            consumed = 2;
        }
        if( 0 == consumed ) {
            i++;
            continue;
        }
        if( diff_nb_tiles < 1 || diff_nb_tiles > DIFF_MAX_TILES || diff_nb_tasks < 1 || diff_nb_tasks > DIFF_MAX_TASKS ||
            diff_nb_launches < 1 || tile_ints < 1 ) {
            fprintf(stderr, "Out of range option: --tiles is at most %d, --tasks at most %d\n", DIFF_MAX_TILES, DIFF_MAX_TASKS);
            exit(2);
        }
        for( int j = i; j + consumed <= argc; j++ ) argv[j] = argv[j + consumed];
        argc -= consumed;
    }

    rc = parsec_tests_context_init(-1, PARSEC_TEST_THREAD_SERIALIZED,
                                   &argc, &argv, &parsec, &rank, &world);
    PARSEC_CHECK_ERROR(rc, "parsec_tests_context_init");

    int nb_gpus = 0;
    for( unsigned int device = 0; device < parsec_nb_devices; device++ ) {
        parsec_device_module_t *module = parsec_mca_device_get(device);
        if( NULL != module && (module->type & PARSEC_DEV_CUDA) ) {
            nb_gpus++;
        }
    }

    my_rank = rank;
    world_size = world;
    if( 0 == nb_gpus ) {
        parsec_output(0, "No CUDA device: %s\n", require_gpu ? "FAILED, a GPU is required" : "skipping");
        failures = require_gpu;
        rc = parsec_tests_context_fini(&parsec);
        PARSEC_CHECK_ERROR(rc, "parsec_tests_context_fini");
        return failures;
    }
    parsec_output(0, "%d CUDA device(s)\n", nb_gpus);
    /* Which GPU runs a task is decided at execution: with several of them, any write may be
     * followed by a user on another device, and the data has to be handed over through the host. */
    if( (nb_gpus > 1 || world > 1) && !never_force_pushout ) {
        always_pushout = 1;
    }

    rc = parsec_context_start(parsec);
    PARSEC_CHECK_ERROR(rc, "parsec_context_start");

    failures += scenario_gpu_differential(parsec, 100);
    failures += scenario_gpu_differential(parsec, 70);
    failures += scenario_gpu_differential(parsec, 30);
    if( 1 == world ) {
        failures += scenario_atomic_write_gpu(parsec, 0);
        failures += scenario_atomic_write_gpu(parsec, 1);
    }

    rc = parsec_context_wait(parsec);
    PARSEC_CHECK_ERROR(rc, "parsec_context_wait");

    /* Before the context is finalized: this closes the output stream. */
    if( 0 != failures ) {
        parsec_output(0, "DTD graph replay on GPUs: %d checks FAILED\n", failures);
    } else {
        parsec_output(0, "DTD graph replay on GPUs: all checks passed\n");
    }

    rc = parsec_tests_context_fini(&parsec);
    PARSEC_CHECK_ERROR(rc, "parsec_tests_context_fini");

    return (0 != failures) ? 1 : 0;
}
