/*
 * Copyright (c) 2026      NVIDIA Corporation.  All rights reserved.
 */

/* The GPU placement optimizer (parsec_dtd_graph_optimize_gpu_placement()) on a graph that keeps one
 * GPU busy and the others idle.
 *
 * The graph is a set of independent chains of tasks. Every task adds one to the tile of its chain and
 * keeps the device busy for a while, with a kernel that fills the whole device. All the tiles prefer the
 * first GPU, so the runtime runs everything there. The graph is launched with profiling on, the
 * optimizer is called, and the graph is launched again: the tasks must now be spread over the GPUs, the
 * values must be the same as without the optimizer, and a launch must take less time, as the kernels no
 * longer wait for each other.
 *
 * Options: --chains, --length, --micros (what a kernel keeps the device busy for), --launches.
 */

#include "parsec/runtime.h"

#include <stdlib.h>
#include <stdio.h>
#include <string.h>
#include <time.h>

#include "tests/tests_data.h"
#include "tests/tests_runtime.h"
#include "parsec/interfaces/dtd/insert_function_internal.h"
#include "parsec/mca/device/cuda/device_cuda.h"
#include "parsec/utils/debug.h"
#include "parsec/data_dist/matrix/two_dim_rectangle_cyclic.h"

extern void graph_placement_cuda_spin(uint32_t *tile, int micros, void *stream);

#define MAX_GPUS 16

static int nb_chains = 16;
static int chain_length = 3;
static int spin_micros = 2000;
static int nb_launches = 4;

static int
expect(int condition, const char *what)
{
    if( !condition ) {
        parsec_output(0, "[gpu_placement] FAILED: %s\n", what);
        return 1;
    }
    return 0;
}

static int
gpu_spin(parsec_device_gpu_module_t *gpu_device, parsec_gpu_task_t *gpu_task,
         parsec_gpu_exec_stream_t *gpu_stream)
{
    (void)gpu_device;
    uint32_t *tile;
    int micros;
    parsec_dtd_unpack_args(gpu_task->ec, &tile, &micros);
    graph_placement_cuda_spin(tile, micros, ((parsec_cuda_exec_stream_t *)gpu_stream)->cuda_stream);
    return PARSEC_HOOK_RETURN_DONE;
}

static double
now_seconds(void)
{
    struct timespec now;
    clock_gettime(CLOCK_MONOTONIC, &now);
    return (double)now.tv_sec + 1e-9 * (double)now.tv_nsec;
}

/* How many Spin tasks are pinned */
static int
count_pinned_tasks(const parsec_dtd_graph_t *graph)
{
    int pinned = 0;
    for( int task = 0; task < parsec_dtd_graph_nb_tasks(graph); task++ ) {
        parsec_dtd_graph_task_description_t description;
        (void)parsec_dtd_graph_get_task_description(graph, task, &description);
        pinned += (description.pinned_device >= 0);
    }
    return pinned;
}

/* One launch, and how long it took */
static double
timed_launch(parsec_dtd_graph_t *graph, parsec_taskpool_t *taskpool)
{
    const double started = now_seconds();
    int rc = parsec_dtd_graph_launch(graph);
    PARSEC_CHECK_ERROR(rc, "parsec_dtd_graph_launch");
    rc = parsec_taskpool_wait(taskpool);
    PARSEC_CHECK_ERROR(rc, "parsec_taskpool_wait");
    return now_seconds() - started;
}

/* The graph also has the tasks that flush the tiles at the end */
static int
task_is_spin(const parsec_dtd_graph_t *graph, int task)
{
    parsec_dtd_graph_task_description_t description;
    return PARSEC_SUCCESS == parsec_dtd_graph_get_task_description(graph, task, &description) &&
           0 == strcmp("Spin", description.name);
}

/* How many of the Spin tasks ran on every device in the last launch, and on how many devices that is */
static int
count_tasks_per_device(parsec_dtd_graph_t *graph, int *tasks_per_device)
{
    memset(tasks_per_device, 0, sizeof(int) * parsec_nb_devices);
    int nb_used = 0;
    for( int task = 0; task < parsec_dtd_graph_nb_tasks(graph); task++ ) {
        parsec_dtd_graph_task_profile_t profile;
        if( task_is_spin(graph, task) && PARSEC_SUCCESS == parsec_dtd_graph_get_task_profile(graph, task, &profile) &&
            profile.device_index >= 0 && profile.device_index < (int)parsec_nb_devices ) {
            nb_used += (0 == tasks_per_device[profile.device_index]++);
        }
    }
    return nb_used;
}

int main(int argc, char **argv)
{
    int require_gpu = 0, failures = 0, rc;
    for( int i = 1; i < argc; ) {
        int consumed = 0;
        if( 0 == strcmp(argv[i], "--require-gpu") ) {
            require_gpu = 1;
            consumed = 1;
        } else if( 0 == strcmp(argv[i], "--chains") && i + 1 < argc ) {
            nb_chains = atoi(argv[i + 1]);
            consumed = 2;
        } else if( 0 == strcmp(argv[i], "--length") && i + 1 < argc ) {
            chain_length = atoi(argv[i + 1]);
            consumed = 2;
        } else if( 0 == strcmp(argv[i], "--micros") && i + 1 < argc ) {
            spin_micros = atoi(argv[i + 1]);
            consumed = 2;
        } else if( 0 == strcmp(argv[i], "--launches") && i + 1 < argc ) {
            nb_launches = atoi(argv[i + 1]);
            consumed = 2;
        }
        if( 0 == consumed ) {
            i++;
            continue;
        }
        if( nb_chains < 1 || chain_length < 1 || spin_micros < 1 || nb_launches < 2 ) {
            fprintf(stderr, "Out of range option\n");
            exit(2);
        }
        for( int j = i; j + consumed <= argc; j++ ) argv[j] = argv[j + consumed];
        argc -= consumed;
    }

    parsec_context_t *parsec;
    int rank, world;
    rc = parsec_tests_context_init(-1, PARSEC_TEST_THREAD_SERIALIZED, &argc, &argv, &parsec, &rank, &world);
    PARSEC_CHECK_ERROR(rc, "parsec_tests_context_init");

    int gpu_devices[MAX_GPUS], nb_gpus = 0;
    for( unsigned int device = 0; device < parsec_nb_devices && nb_gpus < MAX_GPUS; device++ ) {
        parsec_device_module_t *module = parsec_mca_device_get(device);
        if( NULL != module && (module->type & PARSEC_DEV_CUDA) ) {
            gpu_devices[nb_gpus++] = (int)device;
        }
    }
    if( nb_gpus < 2 || world > 1 ) {
        parsec_output(0, "Needs a process with at least two CUDA devices: %s\n",
                      require_gpu ? "skipping" : "nothing to do");
        rc = parsec_tests_context_fini(&parsec);
        PARSEC_CHECK_ERROR(rc, "parsec_tests_context_fini");
        return require_gpu ? -PARSEC_ERR_DEVICE : 0;
    }
    parsec_output(0, "%d CUDA devices\n", nb_gpus);

    /* A taskpool over one tile per chain, all of which prefer the first GPU */
    parsec_taskpool_t *taskpool = parsec_dtd_taskpool_new();
    parsec_arena_datatype_t *adt = parsec_matrix_adt_new_rect(parsec_datatype_int32_t, 1, 1, 1);
    int arena;
    parsec_dtd_attach_arena_datatype(parsec, adt, &arena);
    parsec_tiled_matrix_t *matrix = create_and_distribute_data(0, 1, 1, nb_chains);
    parsec_data_collection_t *collection = (parsec_data_collection_t *)matrix;
    parsec_data_collection_set_key(collection, "A");
    parsec_dtd_data_collection_init(collection);
    rc = parsec_context_add_taskpool(parsec, taskpool);
    PARSEC_CHECK_ERROR(rc, "parsec_context_add_taskpool");
    for( int chain = 0; chain < nb_chains; chain++ ) {
        parsec_data_t *data = collection->data_of_key(collection, collection->data_key(collection, chain, 0));
        *(uint32_t *)data->device_copies[0]->device_private = 0;
        parsec_advise_data_on_device(data, gpu_devices[0], PARSEC_DEV_DATA_ADVICE_PREFERRED_DEVICE);
    }

    rc = parsec_context_start(parsec);
    PARSEC_CHECK_ERROR(rc, "parsec_context_start");

    parsec_task_class_t *spin = parsec_dtd_create_task_class(taskpool, "Spin",
                                                             PASSED_BY_REF, PARSEC_INOUT | arena | PARSEC_AFFINITY,
                                                             sizeof(int), PARSEC_VALUE,
                                                             PARSEC_DTD_ARG_END);
    parsec_dtd_task_class_add_chore(taskpool, spin, PARSEC_DEV_CUDA, gpu_spin);

    /* The chains advance together, a step after the other */
    rc = parsec_dtd_graph_begin_capture(taskpool);
    PARSEC_CHECK_ERROR(rc, "parsec_dtd_graph_begin_capture");
    for( int step = 0; step < chain_length; step++ ) {
        for( int chain = 0; chain < nb_chains; chain++ ) {
            parsec_dtd_insert_task_with_task_class(
                taskpool, spin, 0, PARSEC_DEV_CUDA,
                PARSEC_PUSHOUT, parsec_dtd_tile_of(collection, collection->data_key(collection, chain, 0)),
                PARSEC_DTD_EMPTY_FLAG, &spin_micros,
                PARSEC_DTD_ARG_END);
        }
    }
    parsec_dtd_data_flush_all(taskpool, collection);
    parsec_dtd_graph_t *graph = NULL;
    rc = parsec_dtd_graph_end_capture(taskpool, &graph);
    PARSEC_CHECK_ERROR(rc, "parsec_dtd_graph_end_capture");
    const int nb_tasks = parsec_dtd_graph_nb_tasks(graph);
    const int nb_spin = nb_chains * chain_length;
    failures += expect(nb_spin + nb_chains == nb_tasks, "one node per task, and one per flush");

    int *tasks_per_device = (int *)calloc(parsec_nb_devices + 1, sizeof(int));
    int launches_done = 0;

    /* What the optimizer says before anything was measured, and what it refuses */
    parsec_dtd_graph_gpu_placement_result_t result;
    failures += expect(PARSEC_ERR_NOT_FOUND == parsec_dtd_graph_optimize_gpu_placement(graph, NULL, &result),
                       "no placement without a profile");
    failures += expect(PARSEC_ERR_BAD_PARAM == parsec_dtd_graph_set_task_device(graph, nb_tasks, gpu_devices[0]),
                       "an index that is not a task is refused");
    failures += expect(PARSEC_ERR_BAD_PARAM == parsec_dtd_graph_set_task_device(graph, 0, 0),
                       "a task that has no body for the host cannot be pinned to it");
    failures += expect(PARSEC_ERR_BAD_PARAM == parsec_dtd_graph_set_task_device(graph, 0, (int)parsec_nb_devices + 3),
                       "neither to a device that does not exist");
    failures += expect(PARSEC_SUCCESS == parsec_dtd_graph_set_profiling(graph, 1), "profiling can be turned on");

    /* The runtime's choice: everything where the data prefers. The first launch brings the data. */
    double before_seconds = 1e30;
    for( int launch = 0; launch < nb_launches; launch++ ) {
        const double seconds = timed_launch(graph, taskpool);
        launches_done++;
        if( launch > 0 && seconds < before_seconds ) before_seconds = seconds;
    }
    const int nb_used_before = count_tasks_per_device(graph, tasks_per_device);
    failures += expect(1 == nb_used_before && nb_spin == tasks_per_device[gpu_devices[0]],
                       "the runtime runs everything on the GPU the data prefers (the test needs it to be unbalanced)");

    /* A dry run changes nothing */
    parsec_dtd_graph_gpu_placement_options_t dry_run_options = { .tasks_per_device = 1, .min_gain = 0.05, .dry_run = 1 };
    rc = parsec_dtd_graph_optimize_gpu_placement(graph, &dry_run_options, &result);
    failures += expect(PARSEC_SUCCESS == rc && 0 == result.applied && result.nb_tasks_moved > 0,
                       "a dry run reports a placement and applies nothing");
    failures += expect(0 == count_pinned_tasks(graph), "no task is pinned after a dry run");

    /* The placement */
    rc = parsec_dtd_graph_optimize_gpu_placement(graph, NULL, &result);
    failures += expect(PARSEC_SUCCESS == rc, "the optimizer succeeds");
    parsec_output(0, "[gpu_placement] %d GPUs, %d of %d tasks placed, %d moved; measured launch %.1f ms, predicted "
                  "%.1f ms before and %.1f ms after; occupancy %.0f%% before and %.0f%% after; %s\n",
                  result.nb_gpus, result.nb_tasks_placed, nb_spin, result.nb_tasks_moved,
                  1e-6 * (double)result.observed_makespan_ns, 1e-6 * (double)result.makespan_before_ns,
                  1e-6 * (double)result.makespan_after_ns, 100.0 * result.occupancy_before,
                  100.0 * result.occupancy_after, result.applied ? "applied" : "not applied");
    failures += expect(result.applied && nb_spin == result.nb_tasks_placed, "every task that ran on a GPU was placed");
    failures += expect(result.makespan_after_ns < result.makespan_before_ns, "a shorter launch is predicted");
    failures += expect(result.occupancy_after > result.occupancy_before, "a better occupancy of the GPUs is predicted");
    failures += expect(nb_spin == count_pinned_tasks(graph), "the tasks are pinned, and only them");

    /* What the graph does with it */
    double after_seconds = 1e30;
    for( int launch = 0; launch < nb_launches; launch++ ) {
        const double seconds = timed_launch(graph, taskpool);
        launches_done++;
        if( launch > 0 && seconds < after_seconds ) after_seconds = seconds;
    }
    const int nb_used_after = count_tasks_per_device(graph, tasks_per_device);
    int wrong_place = 0;
    for( int task = 0; task < nb_tasks; task++ ) {
        parsec_dtd_graph_task_description_t description;
        parsec_dtd_graph_task_profile_t profile;
        if( !task_is_spin(graph, task) ) continue;
        (void)parsec_dtd_graph_get_task_description(graph, task, &description);
        (void)parsec_dtd_graph_get_task_profile(graph, task, &profile);
        wrong_place += (description.pinned_device != profile.device_index);
    }
    failures += expect(0 == wrong_place, "every task ran on the device it was pinned to");
    failures += expect(nb_gpus == nb_used_after, "all the GPUs are used");
    int unbalanced = 0;
    for( int gpu = 0; gpu < nb_gpus; gpu++ ) {
        unbalanced += (tasks_per_device[gpu_devices[gpu]] < nb_spin / nb_gpus - 1 ||
                       tasks_per_device[gpu_devices[gpu]] > nb_spin / nb_gpus + 1);
    }
    failures += expect(0 == unbalanced, "the tasks are shared evenly (independent chains of the same length)");
    parsec_output(0, "[gpu_placement] best launch %.1f ms on one GPU, %.1f ms on %d (%.2fx)\n", 1e3 * before_seconds,
                  1e3 * after_seconds, nb_used_after, before_seconds / after_seconds);
    failures += expect(after_seconds < 0.8 * before_seconds, "a launch is shorter with the tasks spread over the GPUs");

    /* The work done is the same: every task added one to its tile, at every launch */
    int wrong_values = 0;
    for( int chain = 0; chain < nb_chains; chain++ ) {
        parsec_data_t *data = collection->data_of_key(collection, collection->data_key(collection, chain, 0));
        wrong_values += ((uint32_t)(chain_length * launches_done) != *(uint32_t *)data->device_copies[0]->device_private);
    }
    failures += expect(0 == wrong_values, "the values are the ones a sequential execution gives");

    /* Unpinned, the runtime chooses again */
    for( int task = 0; task < nb_tasks; task++ ) {
        failures += expect(PARSEC_SUCCESS == parsec_dtd_graph_set_task_device(graph, task, -1), "a task can be unpinned");
    }
    (void)timed_launch(graph, taskpool);
    launches_done++;
    failures += expect(0 == count_pinned_tasks(graph), "no task is pinned any more");

    rc = parsec_dtd_graph_destroy(graph);
    failures += expect(PARSEC_SUCCESS == rc, "destroy succeeds");
    free(tasks_per_device);
    parsec_dtd_task_class_release(taskpool, spin);
    rc = parsec_context_wait(parsec);
    PARSEC_CHECK_ERROR(rc, "parsec_context_wait");
    parsec_taskpool_free(taskpool);
    parsec_dtd_data_collection_fini(collection);
    free_data(matrix);
    parsec_dtd_free_arena_datatype(parsec, arena);

    parsec_output(0, failures ? "DTD graph GPU placement: %d checks FAILED\n" : "DTD graph GPU placement: all checks passed\n",
                  failures);
    rc = parsec_tests_context_fini(&parsec);
    PARSEC_CHECK_ERROR(rc, "parsec_tests_context_fini");
    return (0 != failures) ? 1 : 0;
}
