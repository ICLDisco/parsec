/*
 * Copyright (c) 2026      NVIDIA Corporation.  All rights reserved.
 */

/* A first optimizer of a recorded DTD graph, written on top of what the graph exposes to any
 * optimizer and nothing else: the profile of the tasks (parsec_dtd_graph_get_task_profile()), their
 * description and dependencies, and the pinning of a task to a device
 * (parsec_dtd_graph_set_task_device()). It decides, for the tasks of this rank that ran on a GPU,
 * which GPU should run them, so that the GPUs are busy together and the data does not travel
 * between them more than it must.
 *
 * The decision is made on a model of the launch that was measured: the tasks are placed one after
 * the other, the ones that hold up the most work first, each on the GPU where it is predicted to
 * finish first, counting the time the data takes to get there. The same model is applied to the
 * placement the runtime chose, so that the two are compared with the same yardstick, and the
 * new placement is only applied if it is predicted to be sufficiently better. */

#include "parsec/parsec_config.h"

#include <stdint.h>
#include <stdlib.h>
#include <string.h>

#include "parsec/runtime.h"
#include "parsec/constants.h"
#include "parsec/mca/device/device.h"
#include "parsec/interfaces/dtd/insert_function.h"

#define PLACEMENT_DEFAULT_LINK_BYTES_PER_NS  20.0  /* about what a PCIe 4 x16 link sustains */
#define PLACEMENT_DEFAULT_MIN_GAIN           0.05

/* What the model needs to know about the tasks and their dependencies */
typedef struct {
    int32_t                              nb_tasks;
    parsec_dtd_graph_task_profile_t     *profile;
    int32_t                             *observed_device;  /* where the task ran in the last launch */
    uint8_t                             *movable;          /* ran on a GPU and could run on another */
    int64_t                             *service_ns;       /* how long it keeps a device or a core busy */
    int64_t                             *rank_ns;          /* the longest chain that starts with it */
    int32_t                             *order;            /* the tasks, the most urgent first */
    /* dependencies, by task that has to complete first, and by task that waits */
    int32_t                             *successor_start;
    int32_t                             *successors;
    int64_t                             *successor_bytes;
    int32_t                             *predecessor_start;
    int32_t                             *predecessors;
    int64_t                             *predecessor_bytes;
} placement_input_t;

typedef struct {
    int32_t   nb_gpus;
    int32_t  *gpu_index;          /* device index of every GPU */
    int32_t  *gpu_type;
    int32_t   slots_per_gpu;
    double    link_bytes_per_ns;
} placement_machine_t;

typedef struct {
    int64_t   makespan_ns;
    double    occupancy;
    int32_t  *device;             /* where every task is placed by the simulation */
} placement_outcome_t;

static void
placement_input_free(placement_input_t *input)
{
    free(input->profile);
    free(input->observed_device);
    free(input->movable);
    free(input->service_ns);
    free(input->rank_ns);
    free(input->order);
    free(input->successor_start);
    free(input->successors);
    free(input->successor_bytes);
    free(input->predecessor_start);
    free(input->predecessors);
    free(input->predecessor_bytes);
    memset(input, 0, sizeof(*input));
}

typedef struct {
    int64_t  key;     /* sorted by it, decreasing or increasing as the caller wants */
    int32_t  task;
    int32_t  group;
} placement_sort_item_t;

static int
placement_compare_end(const void *left, const void *right)
{
    const placement_sort_item_t *first = (const placement_sort_item_t *)left;
    const placement_sort_item_t *second = (const placement_sort_item_t *)right;
    if( first->group != second->group ) return (first->group < second->group) ? -1 : 1;
    if( first->key != second->key ) return (first->key < second->key) ? -1 : 1;
    return (first->task < second->task) ? -1 : (first->task > second->task);
}

static int
placement_compare_rank(const void *left, const void *right)
{
    const placement_sort_item_t *first = (const placement_sort_item_t *)left;
    const placement_sort_item_t *second = (const placement_sort_item_t *)right;
    if( first->key != second->key ) return (first->key > second->key) ? -1 : 1;  /* longest first */
    return (first->task < second->task) ? -1 : (first->task > second->task);     /* recorded order */
}

static inline int
placement_is_gpu(int32_t device_type)
{
    return 0 != (device_type & PARSEC_DEV_GPU_MASK);
}

static inline int64_t
placement_transfer_ns(int64_t bytes, double link_bytes_per_ns)
{
    return (bytes <= 0) ? 0 : (int64_t)((double)bytes / link_bytes_per_ns);
}

/* Read the profile, the descriptions and the dependencies of the graph. */
static int
placement_gather(parsec_dtd_graph_t *graph, placement_input_t *input)
{
    const int32_t nb_tasks = (int32_t)parsec_dtd_graph_nb_tasks(graph);
    input->nb_tasks = nb_tasks;
    input->profile = (parsec_dtd_graph_task_profile_t *)calloc((size_t)nb_tasks, sizeof(*input->profile));
    input->observed_device = (int32_t *)calloc((size_t)nb_tasks, sizeof(int32_t));
    input->movable = (uint8_t *)calloc((size_t)nb_tasks, sizeof(uint8_t));
    input->service_ns = (int64_t *)calloc((size_t)nb_tasks, sizeof(int64_t));
    input->rank_ns = (int64_t *)calloc((size_t)nb_tasks, sizeof(int64_t));
    input->order = (int32_t *)calloc((size_t)nb_tasks, sizeof(int32_t));
    input->successor_start = (int32_t *)calloc((size_t)nb_tasks + 1, sizeof(int32_t));
    input->predecessor_start = (int32_t *)calloc((size_t)nb_tasks + 1, sizeof(int32_t));
    if( NULL == input->profile || NULL == input->observed_device || NULL == input->movable ||
        NULL == input->service_ns || NULL == input->rank_ns || NULL == input->order ||
        NULL == input->successor_start || NULL == input->predecessor_start ) {
        return PARSEC_ERR_OUT_OF_RESOURCE;
    }

    for( int32_t task = 0; task < nb_tasks; task++ ) {
        int rc = parsec_dtd_graph_get_task_profile(graph, task, &input->profile[task]);
        if( PARSEC_SUCCESS != rc ) {
            return rc;
        }
        if( 0 == input->profile[task].nb_runs ) {
            return PARSEC_ERR_NOT_FOUND;  /* nothing was measured for this one */
        }
        parsec_dtd_graph_task_description_t description;
        rc = parsec_dtd_graph_get_task_description(graph, task, &description);
        if( PARSEC_SUCCESS != rc ) {
            return rc;
        }
        input->observed_device[task] = input->profile[task].device_index;
        input->movable[task] = placement_is_gpu(input->profile[task].device_type) &&
                               (description.device_types & input->profile[task].device_type);
        int count = parsec_dtd_graph_get_dependencies(graph, task, 0, NULL);
        if( count < 0 ) {
            return count;
        }
        input->successor_start[task + 1] = input->successor_start[task] + count;
    }

    const int32_t nb_edges = input->successor_start[nb_tasks];
    input->successors = (int32_t *)calloc((size_t)nb_edges + 1, sizeof(int32_t));
    input->successor_bytes = (int64_t *)calloc((size_t)nb_edges + 1, sizeof(int64_t));
    input->predecessors = (int32_t *)calloc((size_t)nb_edges + 1, sizeof(int32_t));
    input->predecessor_bytes = (int64_t *)calloc((size_t)nb_edges + 1, sizeof(int64_t));
    if( NULL == input->successors || NULL == input->successor_bytes ||
        NULL == input->predecessors || NULL == input->predecessor_bytes ) {
        return PARSEC_ERR_OUT_OF_RESOURCE;
    }
    for( int32_t task = 0; task < nb_tasks; task++ ) {
        const int32_t first = input->successor_start[task];
        const int count = input->successor_start[task + 1] - first;
        parsec_dtd_graph_dependency_t *dependencies =
            (parsec_dtd_graph_dependency_t *)malloc(((size_t)count + 1) * sizeof(*dependencies));
        if( NULL == dependencies ) {
            return PARSEC_ERR_OUT_OF_RESOURCE;
        }
        (void)parsec_dtd_graph_get_dependencies(graph, task, count, dependencies);
        for( int dependency = 0; dependency < count; dependency++ ) {
            input->successors[first + dependency] = dependencies[dependency].successor;
            input->successor_bytes[first + dependency] = dependencies[dependency].bytes;
            input->predecessor_start[dependencies[dependency].successor + 1]++;
        }
        free(dependencies);
    }
    for( int32_t task = 0; task < nb_tasks; task++ ) {
        input->predecessor_start[task + 1] += input->predecessor_start[task];
    }
    int32_t *fill = (int32_t *)malloc(((size_t)nb_tasks + 1) * sizeof(int32_t));
    if( NULL == fill ) {
        return PARSEC_ERR_OUT_OF_RESOURCE;
    }
    memcpy(fill, input->predecessor_start, ((size_t)nb_tasks + 1) * sizeof(int32_t));
    for( int32_t task = 0; task < nb_tasks; task++ ) {
        for( int32_t edge = input->successor_start[task]; edge < input->successor_start[task + 1]; edge++ ) {
            const int32_t slot = fill[input->successors[edge]]++;
            input->predecessors[slot] = task;
            input->predecessor_bytes[slot] = input->successor_bytes[edge];
        }
    }
    free(fill);
    return PARSEC_SUCCESS;
}

/* How long a task keeps its resource busy. A device that takes one task after the other makes the
 * duration of a task contain the wait behind the ones before it, which is not a cost of the task:
 * what a task costs is the time the device took from the moment it could start it, that is, from the
 * later of its own start and the end of the previous task of the device, to its end. A core of the
 * host runs a task as soon as it picks it up, so it is its duration. */
static int
placement_estimate_service_times(placement_input_t *input)
{
    const int32_t nb_tasks = input->nb_tasks;
    placement_sort_item_t *items = (placement_sort_item_t *)malloc(((size_t)nb_tasks + 1) * sizeof(*items));
    if( NULL == items ) {
        return PARSEC_ERR_OUT_OF_RESOURCE;
    }
    int32_t nb_items = 0;
    for( int32_t task = 0; task < nb_tasks; task++ ) {
        if( placement_is_gpu(input->profile[task].device_type) ) {
            items[nb_items].group = input->observed_device[task];
            items[nb_items].key = input->profile[task].end_offset_ns;
            items[nb_items].task = task;
            nb_items++;
        } else {
            input->service_ns[task] = input->profile[task].mean_duration_ns;
        }
    }
    qsort(items, (size_t)nb_items, sizeof(*items), placement_compare_end);
    int32_t previous_group = -1;
    int64_t previous_end_ns = 0;
    for( int32_t item = 0; item < nb_items; item++ ) {
        const int32_t task = items[item].task;
        if( items[item].group != previous_group ) {
            previous_group = items[item].group;
            previous_end_ns = 0;
        }
        const int64_t start_ns = input->profile[task].start_offset_ns;
        const int64_t from_ns = (start_ns > previous_end_ns) ? start_ns : previous_end_ns;
        int64_t service_ns = input->profile[task].end_offset_ns - from_ns;
        input->service_ns[task] = (service_ns > 0) ? service_ns : 1;
        previous_end_ns = input->profile[task].end_offset_ns;
    }
    free(items);
    return PARSEC_SUCCESS;
}

/* The tasks, the ones that hold up the most work first: the length of the chain that starts with
 * each, data transfers included. The recorded order is a topological one, and breaks the ties, so
 * that a task always comes after what it depends on. */
static int
placement_order_tasks(placement_input_t *input, double link_bytes_per_ns)
{
    const int32_t nb_tasks = input->nb_tasks;
    for( int32_t task = nb_tasks - 1; task >= 0; task-- ) {
        int64_t longest_tail_ns = 0;
        for( int32_t edge = input->successor_start[task]; edge < input->successor_start[task + 1]; edge++ ) {
            const int64_t tail_ns = placement_transfer_ns(input->successor_bytes[edge], link_bytes_per_ns) +
                                    input->rank_ns[input->successors[edge]];
            if( tail_ns > longest_tail_ns ) longest_tail_ns = tail_ns;
        }
        input->rank_ns[task] = input->service_ns[task] + longest_tail_ns;
    }
    placement_sort_item_t *items = (placement_sort_item_t *)malloc(((size_t)nb_tasks + 1) * sizeof(*items));
    if( NULL == items ) {
        return PARSEC_ERR_OUT_OF_RESOURCE;
    }
    for( int32_t task = 0; task < nb_tasks; task++ ) {
        items[task].key = input->rank_ns[task];
        items[task].task = task;
        items[task].group = 0;
    }
    qsort(items, (size_t)nb_tasks, sizeof(*items), placement_compare_rank);
    for( int32_t position = 0; position < nb_tasks; position++ ) {
        input->order[position] = items[position].task;
    }
    free(items);
    return PARSEC_SUCCESS;
}

/* Play the launch on the model: one resource per GPU that takes slots_per_gpu tasks at a time, and as
 * many cores as needed for the tasks of the host. With choose_gpu the movable tasks go where they are
 * predicted to finish first, without it they go where they went in the measured launch. */
static int
placement_simulate(const placement_input_t *input, const placement_machine_t *machine, int choose_gpu,
                   placement_outcome_t *outcome)
{
    const int32_t nb_tasks = input->nb_tasks;
    const int32_t nb_slots = machine->nb_gpus * machine->slots_per_gpu;
    int64_t *slot_free_ns = (int64_t *)calloc((size_t)nb_slots + 1, sizeof(int64_t));
    int64_t *finish_ns = (int64_t *)calloc((size_t)nb_tasks + 1, sizeof(int64_t));
    int64_t *busy_ns = (int64_t *)calloc((size_t)machine->nb_gpus + 1, sizeof(int64_t));
    outcome->device = (int32_t *)calloc((size_t)nb_tasks + 1, sizeof(int32_t));
    if( NULL == slot_free_ns || NULL == finish_ns || NULL == busy_ns || NULL == outcome->device ) {
        free(slot_free_ns);
        free(finish_ns);
        free(busy_ns);
        free(outcome->device);
        outcome->device = NULL;
        return PARSEC_ERR_OUT_OF_RESOURCE;
    }

    int64_t makespan_ns = 0;
    for( int32_t position = 0; position < nb_tasks; position++ ) {
        const int32_t task = input->order[position];
        int32_t best_device = input->observed_device[task];
        int32_t best_gpu = -1;
        int64_t best_start_ns = 0, best_finish_ns = INT64_MAX;
        int32_t best_slot = -1;

        /* the candidates: every GPU of the type it ran on for a task that can move, only where it ran
         * for the others, a GPU or the host */
        const int32_t nb_candidates = (input->movable[task] && choose_gpu) ? machine->nb_gpus : 1;
        for( int32_t candidate = 0; candidate < nb_candidates; candidate++ ) {
            int32_t device, gpu = -1;
            if( input->movable[task] && choose_gpu ) {
                gpu = candidate;
                if( machine->gpu_type[gpu] != input->profile[task].device_type ) continue;
                device = machine->gpu_index[gpu];
            } else {
                device = input->observed_device[task];
                for( int32_t search = 0; search < machine->nb_gpus; search++ ) {
                    if( machine->gpu_index[search] == device ) gpu = search;
                }
            }
            int64_t ready_ns = 0;
            for( int32_t edge = input->predecessor_start[task]; edge < input->predecessor_start[task + 1]; edge++ ) {
                const int32_t predecessor = input->predecessors[edge];
                int64_t arrival_ns = finish_ns[predecessor];
                if( outcome->device[predecessor] != device ) {
                    arrival_ns += placement_transfer_ns(input->predecessor_bytes[edge], machine->link_bytes_per_ns);
                }
                if( arrival_ns > ready_ns ) ready_ns = arrival_ns;
            }
            int64_t start_ns = ready_ns;
            int32_t slot = -1;
            if( gpu >= 0 && placement_is_gpu(input->profile[task].device_type) ) {
                int64_t earliest_ns = INT64_MAX;
                for( int32_t offset = 0; offset < machine->slots_per_gpu; offset++ ) {
                    const int32_t candidate_slot = gpu * machine->slots_per_gpu + offset;
                    if( slot_free_ns[candidate_slot] < earliest_ns ) {
                        earliest_ns = slot_free_ns[candidate_slot];
                        slot = candidate_slot;
                    }
                }
                if( earliest_ns > start_ns ) start_ns = earliest_ns;
            }
            const int64_t finish = start_ns + input->service_ns[task];
            /* on a tie, stay where the runtime had put it */
            if( finish < best_finish_ns || (finish == best_finish_ns && device == input->observed_device[task]) ) {
                best_finish_ns = finish;
                best_start_ns = start_ns;
                best_device = device;
                best_gpu = gpu;
                best_slot = slot;
            }
        }
        if( INT64_MAX == best_finish_ns ) {  /* no GPU of its type: it stays where it was */
            best_start_ns = 0;
            best_finish_ns = input->service_ns[task];
        }
        outcome->device[task] = best_device;
        finish_ns[task] = best_finish_ns;
        if( best_slot >= 0 ) {
            slot_free_ns[best_slot] = best_finish_ns;
            busy_ns[best_gpu] += input->service_ns[task];
        }
        (void)best_start_ns;
        if( best_finish_ns > makespan_ns ) makespan_ns = best_finish_ns;
    }

    int64_t total_busy_ns = 0;
    for( int32_t gpu = 0; gpu < machine->nb_gpus; gpu++ ) total_busy_ns += busy_ns[gpu];
    outcome->makespan_ns = makespan_ns;
    outcome->occupancy = (makespan_ns > 0 && nb_slots > 0) ?
                         (double)total_busy_ns / ((double)makespan_ns * (double)nb_slots) : 0.0;
    free(slot_free_ns);
    free(finish_ns);
    free(busy_ns);
    return PARSEC_SUCCESS;
}

int
parsec_dtd_graph_optimize_gpu_placement(parsec_dtd_graph_t *graph,
                                        const parsec_dtd_graph_gpu_placement_options_t *options,
                                        parsec_dtd_graph_gpu_placement_result_t *result)
{
    if( NULL == graph || parsec_dtd_graph_nb_tasks(graph) <= 0 ) {
        return PARSEC_ERR_BAD_PARAM;
    }
    parsec_dtd_graph_gpu_placement_result_t local_result;
    if( NULL == result ) result = &local_result;
    memset(result, 0, sizeof(*result));

    placement_machine_t machine;
    memset(&machine, 0, sizeof(machine));
    machine.link_bytes_per_ns = (NULL != options && options->link_bytes_per_ns > 0.0) ?
                                options->link_bytes_per_ns : PLACEMENT_DEFAULT_LINK_BYTES_PER_NS;
    machine.slots_per_gpu = (NULL != options && options->tasks_per_device > 0) ? options->tasks_per_device : 1;
    const double min_gain = (NULL != options) ? options->min_gain : PLACEMENT_DEFAULT_MIN_GAIN;
    const int dry_run = (NULL != options) && options->dry_run;

    machine.gpu_index = (int32_t *)calloc(parsec_nb_devices + 1, sizeof(int32_t));
    machine.gpu_type = (int32_t *)calloc(parsec_nb_devices + 1, sizeof(int32_t));
    if( NULL == machine.gpu_index || NULL == machine.gpu_type ) {
        free(machine.gpu_index);
        free(machine.gpu_type);
        return PARSEC_ERR_OUT_OF_RESOURCE;
    }
    for( unsigned int device = 0; device < parsec_nb_devices; device++ ) {
        const parsec_device_module_t *module = parsec_mca_device_get(device);
        if( NULL != module && placement_is_gpu(module->type) ) {
            machine.gpu_index[machine.nb_gpus] = (int32_t)device;
            machine.gpu_type[machine.nb_gpus] = (int32_t)module->type;
            machine.nb_gpus++;
        }
    }
    result->nb_gpus = machine.nb_gpus;

    placement_input_t input;
    memset(&input, 0, sizeof(input));
    placement_outcome_t before, after;
    memset(&before, 0, sizeof(before));
    memset(&after, 0, sizeof(after));
    int rc = placement_gather(graph, &input);
    if( PARSEC_SUCCESS != rc ) goto done;

    for( int32_t task = 0; task < input.nb_tasks; task++ ) {
        result->nb_tasks_placed += input.movable[task];
        if( input.profile[task].end_offset_ns > result->observed_makespan_ns ) {
            result->observed_makespan_ns = input.profile[task].end_offset_ns;
        }
    }
    if( machine.nb_gpus < 2 || 0 == result->nb_tasks_placed ) {
        goto done;  /* nothing to choose between */
    }

    rc = placement_estimate_service_times(&input);
    if( PARSEC_SUCCESS != rc ) goto done;
    rc = placement_order_tasks(&input, machine.link_bytes_per_ns);
    if( PARSEC_SUCCESS != rc ) goto done;
    rc = placement_simulate(&input, &machine, 0, &before);
    if( PARSEC_SUCCESS != rc ) goto done;
    rc = placement_simulate(&input, &machine, 1, &after);
    if( PARSEC_SUCCESS != rc ) goto done;

    result->makespan_before_ns = before.makespan_ns;
    result->makespan_after_ns = after.makespan_ns;
    result->occupancy_before = before.occupancy;
    result->occupancy_after = after.occupancy;
    for( int32_t task = 0; task < input.nb_tasks; task++ ) {
        result->nb_tasks_moved += (input.movable[task] && after.device[task] != input.observed_device[task]);
    }

    if( dry_run || 0 == result->nb_tasks_moved ||
        (double)(before.makespan_ns - after.makespan_ns) < min_gain * (double)before.makespan_ns ) {
        goto done;
    }
    for( int32_t task = 0; task < input.nb_tasks; task++ ) {
        if( !input.movable[task] ) continue;
        rc = parsec_dtd_graph_set_task_device(graph, task, after.device[task]);
        if( PARSEC_SUCCESS != rc ) {
            for( int32_t undo = 0; undo <= task; undo++ ) {
                if( input.movable[undo] ) (void)parsec_dtd_graph_set_task_device(graph, undo, -1);
            }
            result->nb_tasks_moved = 0;
            goto done;
        }
    }
    result->applied = 1;

  done:
    free(before.device);
    free(after.device);
    placement_input_free(&input);
    free(machine.gpu_index);
    free(machine.gpu_type);
    return rc;
}
