/**
 * Copyright (c) 2013-2022 The University of Tennessee and The University
 *                         of Tennessee Research Foundation.  All rights
 *                         reserved.
 * Copyright (c) 2024-2026 NVIDIA Corporation.  All rights reserved.
 * $COPYRIGHT$
 *
 * Additional copyrights may follow
 *
 * $HEADER$
 *
 */

#include "parsec/parsec_config.h"
#include "parsec/parsec_internal.h"
#include "parsec/utils/debug.h"
#include "parsec/class/dequeue.h"

#include "parsec/mca/sched/sched.h"
#include "parsec/mca/sched/sched_local_queues_utils.h"
#include "parsec/mca/sched/lhq/sched_lhq.h"
#include "parsec/class/dequeue.h"
#include "parsec/mca/pins/pins.h"
#include "parsec/parsec_hwloc.h"
#include "parsec/papi_sde.h"

/**
 * Module functions
 */
static int sched_lhq_install(parsec_context_t* master);
static int sched_lhq_schedule(parsec_execution_stream_t* es,
                              parsec_task_t* new_context,
                              int32_t distance);
static parsec_task_t*
sched_lhq_select(parsec_execution_stream_t *es,
                 int32_t* distance);
static int flow_lhq_init(parsec_execution_stream_t* es, struct parsec_barrier_t* barrier);
static void sched_lhq_remove(parsec_context_t* master);

const parsec_sched_module_t parsec_sched_lhq_module = {
    &parsec_sched_lhq_component,
    {
        sched_lhq_install,
        flow_lhq_init,
        sched_lhq_schedule,
        sched_lhq_select,
        NULL,
        sched_lhq_remove
    }
};

static int sched_lhq_install( parsec_context_t *master )
{
    (void)master;
    return PARSEC_SUCCESS;
}

static int lhq_core_group(int level, const parsec_execution_stream_t *es)
{
    int core_id = es->core_id >= 0 ? es->core_id : es->th_id;
    int group = parsec_hwloc_master_id(level, core_id);
    if( group < 0 )
        parsec_fatal("lhq scheduler requires a working hwloc");
    return group;
}

typedef struct {
    parsec_mca_sched_local_queues_scheduler_object_t queues;
    /* The task queues of the other workers of the VP, closest in the hierarchy
     * first: the shared levels only get a task when a task queue overflows, so
     * without them an idle worker would never see the tasks of its siblings. */
    int nb_victims;
    parsec_hbbuffer_t **victims;
    int owner[];  /* VP worker owning each hierarchical queue. */
} lhq_scheduler_object_t;

/* Deepest level of the hierarchy at which workers a and b share a group, -1 if none */
static int lhq_shared_level(int levels, int nb_cores, const int *level_groups, int a, int b)
{
    for(int level = levels - 1; level >= 0; level--) {
        if( level_groups[level * nb_cores + a] == level_groups[level * nb_cores + b] )
            return level;
    }
    return -1;
}

static void lhq_build_victims(parsec_vp_t *vp, int levels, const int *level_groups)
{
    int nb_cores = vp->nb_cores;
    int *order = malloc(nb_cores * sizeof(*order));
    int *shared = malloc(nb_cores * sizeof(*shared));

    for(int t = 0; t < nb_cores; t++) {
        lhq_scheduler_object_t *lhq = vp->execution_streams[t]->scheduler_object;
        int n = 0;
        /* One entry per task queue: workers that share a task queue share its owner. */
        for(int k = 1; k < nb_cores; k++) {
            int v = (t + k) % nb_cores;
            lhq_scheduler_object_t *victim = vp->execution_streams[v]->scheduler_object;
            if( (victim->owner[0] != v) || (victim->queues.task_queue == lhq->queues.task_queue) )
                continue;
            shared[v] = lhq_shared_level(levels, nb_cores, level_groups, t, v);
            /* Insertion sort, closest first; ties keep the round robin order from t */
            int i = n++;
            for(; (i > 0) && (shared[order[i - 1]] < shared[v]); i--)
                order[i] = order[i - 1];
            order[i] = v;
        }
        lhq->nb_victims = n;
        lhq->victims = (0 == n) ? NULL : malloc(n * sizeof(*lhq->victims));
        for(int i = 0; i < n; i++)
            lhq->victims[i] = PARSEC_MCA_SCHED_LOCAL_QUEUES_OBJECT(vp->execution_streams[order[i]])->task_queue;
    }
    free(shared);
    free(order);
}

static int flow_lhq_init(parsec_execution_stream_t* ces, struct parsec_barrier_t* barrier)
{
    parsec_mca_sched_local_queues_scheduler_object_t *sched_obj = NULL;
    parsec_execution_stream_t *es;
    parsec_vp_t *vp;
    int t;

    vp = ces->virtual_process;

    /* Due to the complexity of the hierarchy, building the LHQ is centralized */
    if( ces->th_id == 0 ) {

        int levels = parsec_hwloc_nb_levels();
        int *group = malloc(vp->nb_cores * sizeof(*group));
        int *level_groups = malloc((size_t)levels * vp->nb_cores * sizeof(*level_groups));

        for(t = 0; t < vp->nb_cores; t++) {
            /* First of all, we allocate the scheduling object memory for all threads */
            es = vp->execution_streams[t];

            lhq_scheduler_object_t *lhq = calloc(1, sizeof(*lhq) + levels * sizeof(lhq->owner[0]));
            es->scheduler_object = lhq;
            sched_obj = &lhq->queues;

            if( es->th_id == 0 ) {
                assert(t == 0);
                sched_obj->system_queue = (parsec_dequeue_t*)malloc(sizeof(parsec_dequeue_t));
                PARSEC_OBJ_CONSTRUCT(sched_obj->system_queue, parsec_dequeue_t);
            } else {
                assert(t > 0);
                sched_obj->system_queue = PARSEC_MCA_SCHED_LOCAL_QUEUES_OBJECT(vp->execution_streams[0])->system_queue;
            }

            sched_obj->nb_hierarch_queues = levels;
            sched_obj->hierarch_queues = (parsec_hbbuffer_t **)malloc(sched_obj->nb_hierarch_queues * sizeof(parsec_hbbuffer_t*) );
        }

        for(int level = 0; level < levels; level++) {
            int idx = levels - 1 - level;
            int max_group = 0;
            for(t = 0; t < vp->nb_cores; t++) {
                group[t] = lhq_core_group(level, vp->execution_streams[t]);
                level_groups[level * vp->nb_cores + t] = group[t];
                if( group[t] > max_group ) max_group = group[t];
            }
            /* Group IDs are OS processor IDs and can exceed the VP worker count. */
            struct { int owner, workers; } *groups = calloc((size_t)max_group + 1, sizeof(*groups));
            for(t = 0; t < vp->nb_cores; t++) {
                if( groups[group[t]].workers++ == 0 )
                    groups[group[t]].owner = t;
            }

            for(t = 0; t < vp->nb_cores; t++) {
                es = vp->execution_streams[t];
                lhq_scheduler_object_t *lhq = es->scheduler_object;
                int owner = groups[group[t]].owner;
                lhq->owner[idx] = owner;
                sched_obj = &lhq->queues;
                if( t == owner ) {
                    int nbcores = groups[group[t]].workers;
                    int queue_size = 96 * (level+1) / nbcores;
                    if( queue_size < nbcores ) queue_size = nbcores;

                    /* The master(s) create the shared queues */
                    sched_obj->hierarch_queues[idx] =
                            parsec_hbbuffer_new( queue_size, nbcores,
                                                 level == 0 ? parsec_mca_sched_push_in_system_queue_wrapper : parsec_mca_sched_push_in_buffer_wrapper,
                                                 level == 0 ? (void*)sched_obj : (void*)sched_obj->hierarch_queues[idx+1]);
                    sched_obj->hierarch_queues[idx]->assoc_core_num = ces->virtual_process->vp_id * vp->nb_cores + t; // stored for PINS
                    PARSEC_DEBUG_VERBOSE(20, parsec_debug_output, "schedHQ %d: \tcreates hbbuffer of size %d (ideal %d) for level %d stored in %d: %p (parent: %p -- %s)",
                                         es->th_id, queue_size, nbcores,
                                         level, idx, sched_obj->hierarch_queues[idx],
                                         level == 0 ? (void*)sched_obj->system_queue : (void*)sched_obj->hierarch_queues[idx+1],
                                         level == 0 ? "System queue" : "upper level hhbuffer");
                } else {
                    sched_obj->hierarch_queues[idx] = PARSEC_MCA_SCHED_LOCAL_QUEUES_OBJECT(vp->execution_streams[owner])->hierarch_queues[idx];
                }
            }
            free(groups);
        }
        free(group);
        for(t = 0; t < vp->nb_cores; t++) {
            /* Last, the default task queue is the first hierarchical queue of each es */
            es = vp->execution_streams[t];
            sched_obj = (parsec_mca_sched_local_queues_scheduler_object_t*)es->scheduler_object;
            sched_obj->task_queue = sched_obj->hierarch_queues[0];
        }
        lhq_build_victims(vp, levels, level_groups);
        free(level_groups);

#if defined(PARSEC_PAPI_SDE)
        {
            char event_name[PARSEC_PAPI_SDE_MAX_COUNTER_NAME_LEN];
            int t;
            parsec_vp_t *vp;
            parsec_execution_stream_t *es;
            parsec_mca_sched_local_queues_scheduler_object_t* sched_obj;
            vp = ces->virtual_process;
        
            snprintf(event_name, 256, "SCHEDULER::PENDING_TASKS::QUEUE=%d/overflow::SCHED=LHQ",
                     vp->vp_id);
            parsec_papi_sde_register_fp_counter(event_name, PAPI_SDE_RO|PAPI_SDE_INSTANT,
                                         PAPI_SDE_int, (papi_sde_fptr_t)parsec_mca_sched_system_queue_length, vp);
            parsec_papi_sde_add_counter_to_group(event_name, "SCHEDULER::PENDING_TASKS", PAPI_SDE_SUM);
            parsec_papi_sde_add_counter_to_group(event_name, "SCHEDULER::PENDING_TASKS::SCHED=LHQ", PAPI_SDE_SUM);
            
            for(t = 0; t < vp->nb_cores; t++) {
                es = vp->execution_streams[t];
                sched_obj = (parsec_mca_sched_local_queues_scheduler_object_t*)es->scheduler_object;
                
                for(int level = 0; level < sched_obj->nb_hierarch_queues; level++) {
                    int idx = sched_obj->nb_hierarch_queues - 1 - level;
                    if( ((lhq_scheduler_object_t *)es->scheduler_object)->owner[idx] == t ) {
                        snprintf(event_name, 256, "SCHEDULER::PENDING_TASKS::QUEUE=%d/%d::SCHED=LHQ",
                                 es->virtual_process->vp_id, idx);
                        parsec_papi_sde_register_fp_counter(event_name, PAPI_SDE_RO|PAPI_SDE_INSTANT,
                                                     PAPI_SDE_int, (papi_sde_fptr_t)parsec_hbbuffer_approx_occupency,
                                                     sched_obj->hierarch_queues[idx]);
                        parsec_papi_sde_add_counter_to_group(event_name, "SCHEDULER::PENDING_TASKS", PAPI_SDE_SUM);
                        parsec_papi_sde_add_counter_to_group(event_name, "SCHEDULER::PENDING_TASKS::SCHED=LHQ", PAPI_SDE_SUM);
                    }
                }
            }
        }
#endif
    }

    /* All threads wait here until the main one has completed the build */
    parsec_barrier_wait(barrier);

    return PARSEC_SUCCESS;
}

static parsec_task_t*
sched_lhq_select(parsec_execution_stream_t *es,
                 int32_t* distance)
{
    parsec_task_t *task = NULL;
    int i;

    task = (parsec_task_t*)parsec_hbbuffer_pop_best(PARSEC_MCA_SCHED_LOCAL_QUEUES_OBJECT(es)->task_queue,
                                                    parsec_execution_context_priority_comparator);
    if( NULL != task ) {
        *distance = 0;
        return task;
    }
    /* hierarch_queues[0] is the task_queue we just tried */
    for(i = 1; i <  PARSEC_MCA_SCHED_LOCAL_QUEUES_OBJECT(es)->nb_hierarch_queues; i++ ) {
        task = (parsec_task_t*)parsec_hbbuffer_pop_best(PARSEC_MCA_SCHED_LOCAL_QUEUES_OBJECT(es)->hierarch_queues[i],
                                                        parsec_execution_context_priority_comparator);
        if( NULL != task ) {
            PARSEC_DEBUG_VERBOSE(20, parsec_debug_output, "LQ\t: %d:%d found task %p in its %d-preferred hierarchical queue %p",
                                 es->virtual_process->vp_id, es->th_id, task, i, PARSEC_MCA_SCHED_LOCAL_QUEUES_OBJECT(es)->hierarch_queues[i]);
            *distance = i + 1;
            return task;
        }
    }

    task = parsec_mca_sched_pop_from_system_queue_wrapper(PARSEC_MCA_SCHED_LOCAL_QUEUES_OBJECT(es));
    if( NULL != task ) {
        PARSEC_DEBUG_VERBOSE(20, parsec_debug_output, "LQ\t: %d:%d found task %p in its system queue %p",
                             es->virtual_process->vp_id, es->th_id, task, PARSEC_MCA_SCHED_LOCAL_QUEUES_OBJECT(es)->system_queue);
        *distance = 1 + PARSEC_MCA_SCHED_LOCAL_QUEUES_OBJECT(es)->nb_hierarch_queues;
        return task;
    }

    lhq_scheduler_object_t *lhq = (lhq_scheduler_object_t*)es->scheduler_object;
    for(i = 0; i < lhq->nb_victims; i++) {
        task = (parsec_task_t*)parsec_hbbuffer_pop_best(lhq->victims[i],
                                                        parsec_execution_context_priority_comparator);
        if( NULL != task ) {
            PARSEC_DEBUG_VERBOSE(20, parsec_debug_output, "LQ\t: %d:%d stole task %p from the task queue %p",
                                 es->virtual_process->vp_id, es->th_id, task, lhq->victims[i]);
            *distance = 1 + PARSEC_MCA_SCHED_LOCAL_QUEUES_OBJECT(es)->nb_hierarch_queues;
            return task;
        }
    }
    return NULL;
}

static int sched_lhq_schedule(parsec_execution_stream_t* es,
                              parsec_task_t* new_context,
                              int32_t distance)
{
    parsec_hbbuffer_push_all( PARSEC_MCA_SCHED_LOCAL_QUEUES_OBJECT(es)->task_queue,
                              (parsec_list_item_t*)new_context,
                              distance );
    return PARSEC_SUCCESS;
}

static void sched_lhq_remove( parsec_context_t *master )
{
    int p, t;
    parsec_execution_stream_t *es;
    parsec_vp_t *vp;
    parsec_mca_sched_local_queues_scheduler_object_t *sched_obj;

    for(p = 0; p < master->nb_vp; p++) {
        vp = master->virtual_processes[p];

        for(t = 0; t < vp->nb_cores; t++) {
            es = vp->execution_streams[t];
            sched_obj = PARSEC_MCA_SCHED_LOCAL_QUEUES_OBJECT(es);

            for(int level = 0; level < sched_obj->nb_hierarch_queues; level++) {
                int idx = sched_obj->nb_hierarch_queues - 1 - level;
                if( ((lhq_scheduler_object_t *)es->scheduler_object)->owner[idx] == t ) {
                    parsec_hbbuffer_destruct(sched_obj->hierarch_queues[idx]);
                    sched_obj->hierarch_queues[idx] = NULL;
                    PARSEC_PAPI_SDE_UNREGISTER_COUNTER("SCHEDULER::PENDING_TASKS::QUEUE=%d/%d::SCHED=LHQ", vp->vp_id, idx);
                } else {
                    sched_obj->hierarch_queues[idx] = NULL;
                }
            }

            sched_obj->task_queue = NULL;
            if( es->th_id == 0 ) {
                PARSEC_OBJ_DESTRUCT(sched_obj->system_queue);
                free(sched_obj->system_queue);
            }
            sched_obj->system_queue = NULL;
            free(sched_obj->hierarch_queues);
            sched_obj->hierarch_queues = NULL;
            free(((lhq_scheduler_object_t *)es->scheduler_object)->victims);

            free(es->scheduler_object);
            es->scheduler_object = NULL;
        }
        PARSEC_PAPI_SDE_UNREGISTER_COUNTER("SCHEDULER::PENDING_TASKS::QUEUE=%d/overflow::SCHED=LHQ", p);
    }
    PARSEC_PAPI_SDE_UNREGISTER_COUNTER("SCHEDULER::PENDING_TASKS::SCHED=LHQ");
}
