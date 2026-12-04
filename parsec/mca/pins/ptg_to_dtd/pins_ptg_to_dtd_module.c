/*
 * Copyright (c) 2013-2023 The University of Tennessee and The University
 *                         of Tennessee Research Foundation.  All rights
 *                         reserved.
 * Copyright (c) 2023-2026 NVIDIA Corporation.  All rights reserved.
 */

/**
 * This is a playground to transform Parameterized Task Graphs into insert_task type of
 * programming model. As the PTG engine of PaRSEC generate ready tasks we insert them into
 * a new DTD taskpool, and allow the new tasks to go through the system and eventually get
 * executed. Upon completion each of these tasks will trigger the completion of the
 * corresponding PTG task.
 *
 * The main complexity here is to synchronize the 2 parsec_taskpool_t, the one that the upper
 * level is manipulation (possible waiting on), and the one we create for internal purposes.
 */
#include "parsec/parsec_config.h"
#include "parsec/sys/atomic.h"
#include "parsec/mca/pins/pins.h"
#include "pins_ptg_to_dtd.h"
#include "parsec/profiling.h"
#include "parsec/parsec_binary_profile.h"
#include "parsec/scheduling.h"
#include "parsec/utils/mca_param.h"
#include "parsec/mca/device/device.h"
#include "parsec/interfaces/dtd/insert_function_internal.h"

#include <stdio.h>

extern parsec_mempool_t *parsec_dtd_tile_mempool;

/* Structure used to pre-pack arguments of insert_task(). These gets populated during the
 * conversion from PTG to DTD task, and released once the DTD task is properly created.
 */
typedef struct parsec_dtd_task_param_ptg_to_dtd_s parsec_dtd_task_param_ptg_to_dtd_t;
struct parsec_dtd_task_param_ptg_to_dtd_s {
    parsec_dtd_task_param_t             super;
    parsec_dtd_task_param_ptg_to_dtd_t* next;
};

/* list to push tasks in */
static parsec_list_t *dtd_global_deque = NULL;
/* for testing purpose of automatic insertion from Awesome PTG approach */
static parsec_dtd_taskpool_t *__dtd_taskpool = NULL;
/* We  use a global dc as PTG has varying behavior */
static parsec_data_collection_t *__dc;

static parsec_atomic_lock_t pins_ptg_to_dtd_class_lock;

/* Prototype of some of the static functions */
static void pins_init_ptg_to_dtd(parsec_context_t *master_context);
static void pins_fini_ptg_to_dtd(parsec_context_t *master_context);
static void pins_taskpool_init_ptg_to_dtd(struct parsec_taskpool_s *tp);
static void pins_taskpool_fini_ptg_to_dtd(struct parsec_taskpool_s *tp);
static int fake_hook_for_testing(parsec_execution_stream_t    *es,
                                 parsec_task_t *__this_task);

const parsec_pins_module_t parsec_pins_ptg_to_dtd_module = {
    &parsec_pins_ptg_to_dtd_component,
    {
        pins_init_ptg_to_dtd,
        pins_fini_ptg_to_dtd,
        pins_taskpool_init_ptg_to_dtd,
        pins_taskpool_fini_ptg_to_dtd,
        NULL,
        NULL
    },
    {
        NULL
    }
};

/**
 * Make a copy of the original chores of the parsec_taskpool_t and replace them with a
 * set of temporary hooks allowing to transition all tasks as DTD tasks. Only make
 * a copy of the officially exposed nb_function hooks, protecting all those that are
 * hidden (such as the initialization functions).
 */
static void
copy_chores(parsec_taskpool_t *tp, parsec_dtd_taskpool_t *dtd_tp)
{
    uint32_t i, j;
    for( i = 0; i < tp->nb_task_classes; i++) {
        for( j = 0; NULL != tp->task_classes_array[i]->incarnations[j].hook; j++) {
            parsec_hook_t **hook_not_const = (parsec_hook_t **)&(tp->task_classes_array[i]->incarnations[j].hook);

            /* saving the CPU hook only */
            if (tp->task_classes_array[i]->incarnations[j].type & PARSEC_DEV_CPU) {
                dtd_tp->actual_hook[i].hook = tp->task_classes_array[i]->incarnations[j].hook;
            }
            /* copying the fake hook in all the hooks (CPU, GPU etc) */
            *hook_not_const = &fake_hook_for_testing;
        }
    }
}

static void pins_init_ptg_to_dtd(parsec_context_t *master_context)
{
    (void)master_context;
    __dc = malloc(sizeof(parsec_data_collection_t));
    parsec_data_collection_init( __dc, 0 , 0 );
}

static void pins_fini_ptg_to_dtd(parsec_context_t *master_context)
{
    parsec_data_collection_destroy( __dc );
    free(__dc);
    (void)master_context;
}

static int pins_taskpool_complete_callback(parsec_taskpool_t* ptg_tp, void* void_dtd_tp)
{
    parsec_taskpool_t *dtd_tp = (parsec_taskpool_t*)void_dtd_tp;

    parsec_dtd_data_flush_all( (parsec_taskpool_t *)__dtd_taskpool, __dc );
    /* We can not wait until all tasks are done as:
     * 1. This callback is called from the complete hook of another task
     *    so we need to wait for at least until the counter reaches 2
     * 2. It might be the case that this last task from whose hook this callback
     *    has been called has "n" flows and this task writes last on all flows.
     *    Then all the special terminating tasks(copy_data_in_dist) will wait for
     *    the completion of this task.
     * There is no way to know for sure. We pass 10 as a arbitrary number.
     * If there is any task with more than 9 flows it will get stuck in the
     * following function call.
     */
    parsec_execute_and_come_back( dtd_tp, 10);

    (void)ptg_tp;
    return PARSEC_HOOK_RETURN_DONE;
}

/**
 * This PINS callback is triggered every time the PaRSEC runtime is notified
 * about the existence of a new parsec_taskpool_t. For each taskpool not corresponding
 * to a DTD version, we create a DTD taskpool, a placeholder where all intermediary
 * tasks will belong to. As we need to be informed about the completion of the PTG
 * taskpool, we hijack the completion_callback and register our own function.
 */
static void pins_taskpool_init_ptg_to_dtd(parsec_taskpool_t *ptg_tp)
{
    /* We only convert PTG taskpools */
    if( PARSEC_TASKPOOL_TYPE_PTG != ptg_tp->taskpool_type )
        return;

    /* Rebuild the local taskpool */
    if( __dtd_taskpool != NULL ) {
        parsec_taskpool_free((parsec_taskpool_t *)__dtd_taskpool);
    }
    __dtd_taskpool = (parsec_dtd_taskpool_t *)parsec_dtd_taskpool_new( );

    /* There can only be one valid data collection at any moment */
    parsec_dtd_data_collection_init( __dc );
    dtd_global_deque = PARSEC_OBJ_NEW(parsec_list_t);
    copy_chores(ptg_tp, __dtd_taskpool);
    /* Transfer the completion callback from the PTG taskpool to the DTD taskpool */
    {
        parsec_event_cb_t lfct = NULL;
        void* ldata = NULL;
        parsec_taskpool_get_complete_callback(ptg_tp, &lfct, &ldata);
        if( NULL != lfct ) {
            parsec_taskpool_set_complete_callback((parsec_taskpool_t*)__dtd_taskpool, lfct, ldata);
        }
        parsec_taskpool_set_complete_callback((parsec_taskpool_t*)ptg_tp, pins_taskpool_complete_callback, __dtd_taskpool);
    }
    parsec_context_add_taskpool(ptg_tp->context, (parsec_taskpool_t*)__dtd_taskpool);
}

static void pins_taskpool_fini_ptg_to_dtd(parsec_taskpool_t *tp)
{
    /* We only convert PTG taskpools */
    if( PARSEC_TASKPOOL_TYPE_PTG != tp->taskpool_type )
        return;

    parsec_dtd_data_collection_fini( __dc );
    PARSEC_OBJ_RELEASE(dtd_global_deque);
    dtd_global_deque = NULL;
}

/**
 * This function acts as the hook to connect the PaRSEC task with the actual task.
 * The function users passed while inserting task in PaRSEC is called in this procedure.
 * Called internally by the scheduler
 * Arguments:
 *   - the execution unit (parsec_execution_stream_t *)
 *   - the PaRSEC task (parsec_task_t *)
 */
static int
testing_hook_of_dtd_task(parsec_execution_stream_t *es,
                         parsec_dtd_task_t         *dtd_task)
{
    parsec_task_t *orig_task = dtd_task->orig_task;
    int rc = 0;

    /**
     * Check to see which interface, if it is the PTG inserting task in DTD then
     * this condition will be true
     */
    rc = ((parsec_dtd_task_class_t *)(dtd_task->super.task_class))->cpu_func_ptr(es, orig_task);
    if(rc == PARSEC_HOOK_RETURN_DONE) {
        /* Completing the orig task */
        dtd_task->orig_task = NULL;
        __parsec_complete_execution( es, orig_task );
    }

    return rc;
}

/* chores and parsec_task_class_t structure initialization
 * This is for the ptg inserting task in dtd mode
 */
static __parsec_chore_t dtd_chore_for_testing =
        {.type      = PARSEC_DEV_CPU,
         .evaluate  = NULL,
         .hook      = (parsec_hook_t*)testing_hook_of_dtd_task };

/* Function to manage tiles once insert_task() is called, this functions is to
 * generate tasks from PTG and insert it using insert task interface.
 * This function checks if the tile structure(parsec_dtd_tile_t) is created for the data
 * already or not.
 * Arguments:   - parsec taskpool (parsec_dtd_taskpool_t *)
                - data descriptor (parsec_data_collection_t *)
                - key of this data (parsec_data_key_t)
 * Returns:     - tile, creates one if not already created, and returns that
                  tile, (parsec_dtd_tile_t *)
 */
static parsec_dtd_tile_t*
tile_manage_for_testing(parsec_data_t *data, parsec_data_key_t key, int arena_index)
{
    uint64_t data_ptr = (uint64_t)(uintptr_t)data;
    /* One table holds the tiles of every collection, so the data pointer names
     * the tile: it is unique while the data lives. User space addresses fit in
     * 48 bits on x86-64 and aarch64, so the pointer takes the low 48 bits and
     * the low 16 bits of the key the high ones: they tell apart temporaries,
     * whose keys come from a counter, that a later allocation placed at a
     * freed address. */
    if( 0 != (data_ptr >> 48) ) {
        parsec_fatal("ptg_to_dtd: data %p is above 2^48 and cannot name a tile", (void*)data);
    }
    uint64_t combined_key = data_ptr | ((uint64_t)key << 48);

    parsec_dtd_tile_t *tile = parsec_dtd_tile_find(__dc, combined_key);
    if( NULL == tile ) {
        tile = (parsec_dtd_tile_t *) parsec_thread_mempool_allocate(parsec_dtd_tile_mempool->thread_mempools);
        tile->key                   = combined_key;
        tile->rank                  = 0;
        tile->flushed               = NOT_FLUSHED;
        tile->data_copy             = data->device_copies[0];
        /* The reader count on this copy is not ours to clear: the network, the
         * accelerators and the task bodies all keep it, and a write-back
         * holding it reads back the sentinel we would have dropped. */
        tile->arena_index           = arena_index;
        tile->dc                 = __dc;

        SET_LAST_ACCESSOR(tile);

        parsec_dtd_tile_retain(tile);
        parsec_dtd_tile_insert( combined_key,
                                tile, __dc );
    }
    return tile;
}

/* Prepare_input function */
static int
data_lookup_ptg_to_dtd_task(parsec_execution_stream_t *es,
                            parsec_task_t *this_task)
{
    (void)es;(void)this_task;

    return PARSEC_HOOK_RETURN_DONE;
}

/*
 * INSERT Task Function.
 * Each time the user calls it a task is created with the respective parameters the user has passed.
 * For each task class a structure is created. (e.g. for Cholesky 4 function
 * structures are created for each task class).
 * The flow of data from each task to others and all other dependencies are tracked from this function.
 */
static void
parsec_dtd_taskpool_insert_task_ptg_to_dtd( parsec_dtd_taskpool_t  *dtd_tp,
                              parsec_dtd_funcptr_t *fpointer, parsec_task_t *orig_task,
                              char *name_of_kernel, parsec_dtd_task_param_ptg_to_dtd_t *current_paramm, int count_of_params )
{
    parsec_taskpool_t *parsec_tp = (parsec_taskpool_t *)dtd_tp;
    if( 0 == dtd_tp->enqueue_flag ) {
        parsec_context_add_taskpool( parsec_tp->context, parsec_tp );
    }

    int tile_op_type, flow_index = 0;
    void *tile;

    parsec_atomic_lock(&pins_ptg_to_dtd_class_lock);
    /* Creating master function structures */
    /* Hash table lookup to check if the function structure exists or not */
    uint64_t fkey = (uint64_t)(uintptr_t)fpointer + count_of_params;
    parsec_task_class_t *tc = (parsec_task_class_t *)parsec_dtd_find_task_class(dtd_tp, fkey);

    if( NULL == tc ) {
        parsec_dtd_param_t *params;
        params = (parsec_dtd_param_t *)malloc(sizeof(parsec_dtd_param_t) * count_of_params);
        for(int i = 0; i < count_of_params; i++) {
            params[i].size = PASSED_BY_REF;
            assert(NULL != orig_task->task_class->in[i]);
            if( (orig_task->task_class->in[i]->flow_flags & PARSEC_FLOW_ACCESS_MASK) == PARSEC_FLOW_ACCESS_RW )
                params[i].op = PARSEC_INOUT;
            else if( (orig_task->task_class->in[i]->flow_flags & PARSEC_FLOW_ACCESS_MASK) == PARSEC_FLOW_ACCESS_READ )
                params[i].op = PARSEC_INPUT;
            else if( (orig_task->task_class->in[i]->flow_flags & PARSEC_FLOW_ACCESS_MASK) == PARSEC_FLOW_ACCESS_WRITE )
                params[i].op = PARSEC_OUTPUT;
            else
                assert(0);
        }
        tc = (parsec_task_class_t*)parsec_dtd_create_task_classv( name_of_kernel,
                                                                  count_of_params, params);
        parsec_dtd_task_class_add_chore(&dtd_tp->super, tc, PARSEC_DEV_CPU, fpointer);
        free(params);

        __parsec_chore_t *incarnations = (__parsec_chore_t *)tc->incarnations;
        for(int i = 0; PARSEC_DEV_NONE != (incarnations[i].type & PARSEC_DEV_ANY_TYPE); i++ ) {
            if( PARSEC_DEV_CPU & incarnations[i].type ) {
                incarnations[i] = dtd_chore_for_testing;
            }
        }
        tc->prepare_input = data_lookup_ptg_to_dtd_task;

        parsec_dtd_register_task_class(&dtd_tp->super, fkey, tc);
        assert(NULL != parsec_dtd_find_task_class(dtd_tp, fkey));
        parsec_atomic_unlock(&pins_ptg_to_dtd_class_lock);

#if defined(PARSEC_PROF_TRACE)
        parsec_dtd_add_profiling_info((parsec_taskpool_t *)dtd_tp, tc->task_class_id, name_of_kernel);
#endif /* defined(PARSEC_PROF_TRACE) */
    } else {
        parsec_atomic_unlock(&pins_ptg_to_dtd_class_lock);
    }

    parsec_dtd_task_t *this_task = parsec_dtd_create_and_initialize_task(dtd_tp, tc, 0/*setting rank as 0*/);
    this_task->orig_task = orig_task;

    /* Iterating through the parameters of the task */
    parsec_dtd_task_param_t *head_of_param_list, *current_param;
    void *value_block, *current_val;

    /* Getting the pointer to allocated memory by mempool */
    head_of_param_list = GET_HEAD_OF_PARAM_LIST(this_task);
    current_param      = head_of_param_list;
    value_block        = GET_VALUE_BLOCK(head_of_param_list, ((parsec_dtd_task_class_t*)tc)->count_of_params);
    current_val        = value_block;

    int write_flow_count = 1;
    while(NULL != current_paramm ) {
        tile         = current_paramm->super.pointer_to_tile;
        tile_op_type = ((parsec_dtd_task_param_ptg_to_dtd_t *)current_paramm)->super.op_type;

        if( PARSEC_INOUT == (tile_op_type & PARSEC_GET_OP_TYPE) || PARSEC_OUTPUT == (tile_op_type & PARSEC_GET_OP_TYPE) ) {
            write_flow_count++;
        }

        parsec_dtd_set_params_of_task( this_task, tile, tile_op_type,
                                       &flow_index, &current_val,
                                       current_param, PASSED_BY_REF );

        current_param = current_param + 1;

        current_paramm = current_paramm->next;
    }

    parsec_object_t *object;
    if( parsec_dtd_task_is_local(this_task) ) {
        /* retaining the local task as many write flows
         * as it has and one to indicate when we have
         * executed the task
         */
        object = (parsec_object_t *)this_task;
        (void)parsec_atomic_fetch_add_int32( &object->obj_reference_count, write_flow_count );
    }

    parsec_insert_dtd_task( (parsec_task_t *)this_task );
}

static int
fake_hook_for_testing(parsec_execution_stream_t *es,
                      parsec_task_t *this_task)
{
    static parsec_atomic_lock_t pins_ptg_to_dtd_atomic_lock = PARSEC_ATOMIC_UNLOCKED;
    parsec_list_item_t* local_list = NULL;

    /* We will try to push our tasks in the same Global Deque.
     * Then we will try to take ownership of the Global Deque and try to pull the tasks from there and build a list.
     */
    /* push task in the global dequeue */
    parsec_list_push_back( dtd_global_deque, (parsec_list_item_t*)this_task );

    /* try to get ownership of global deque*/
    if( !parsec_atomic_trylock(&pins_ptg_to_dtd_atomic_lock) )
        return PARSEC_HOOK_RETURN_ASYNC;
  redo:
    /* Extract all the elements in the queue and then release the queue as fast as possible */
    local_list = parsec_list_unchain(dtd_global_deque);

    if( NULL == local_list ) {
        parsec_atomic_unlock(&pins_ptg_to_dtd_atomic_lock);
        return PARSEC_HOOK_RETURN_ASYNC;
    }

    /* Successful in attaining the lock, now we will pop all the tasks out of the list and put it
     * in our local list.
     */
    for( this_task = (parsec_task_t*)local_list;
         NULL != this_task;
         this_task = (parsec_task_t*)local_list ) {

        int i, tmp_op_type;
        int count_of_params = 0;
        parsec_dtd_taskpool_t *dtd_tp= __dtd_taskpool;
        parsec_dtd_task_param_ptg_to_dtd_t *dtd_head_param = NULL, *dtd_current_param = NULL, *dtd_tmp_param = NULL;
        parsec_data_t *data;
        parsec_data_key_t key;

        local_list = parsec_list_item_ring_chop(local_list);

        for (i = 0; NULL != this_task->task_class->in[i]; i++) {

            tmp_op_type = this_task->task_class->in[i]->flow_flags;
            int op_type;
            parsec_dtd_tile_t *tile = NULL;

            if ((tmp_op_type & PARSEC_FLOW_ACCESS_RW) == PARSEC_FLOW_ACCESS_RW) {
                op_type = PARSEC_INOUT;
            } else if( (tmp_op_type & PARSEC_FLOW_ACCESS_RW) == PARSEC_FLOW_ACCESS_READ ) {
                op_type = PARSEC_INPUT;
            } else {
                continue;  /* next IN flow */
            }

            if( NULL != this_task->data[i].data_in ) {
                data = this_task->data[i].data_in->original;
                key = this_task->data[i].data_in->original->key;
                tile = tile_manage_for_testing(data, key, 0);
            }

            dtd_tmp_param = (parsec_dtd_task_param_ptg_to_dtd_t *) malloc(sizeof(parsec_dtd_task_param_ptg_to_dtd_t));
            dtd_tmp_param->super.pointer_to_tile = (void *)tile;
            dtd_tmp_param->super.op_type = op_type;
            dtd_tmp_param->next = NULL;

            if(dtd_head_param == NULL) {
                dtd_head_param = dtd_tmp_param;
            } else {
                dtd_current_param->next = dtd_tmp_param;
            }
            count_of_params++;
            dtd_current_param = dtd_tmp_param;
        }

        for( i = 0; NULL != this_task->task_class->out[i]; i++) {
            int op_type;

            tmp_op_type = this_task->task_class->out[i]->flow_flags;
            parsec_dtd_tile_t *tile = NULL;
            if((tmp_op_type & PARSEC_FLOW_ACCESS_RW) == PARSEC_FLOW_ACCESS_WRITE) {
                op_type = PARSEC_OUTPUT;
                if( NULL != this_task->data[i].data_out ) {
                    data = this_task->data[i].data_out->original;
                    key = this_task->data[i].data_out->original->key;
                    tile = tile_manage_for_testing(data, key, 0);
                }
            } else {
                continue;
            }

            dtd_tmp_param = (parsec_dtd_task_param_ptg_to_dtd_t *) malloc(sizeof(parsec_dtd_task_param_ptg_to_dtd_t));
            dtd_tmp_param->super.pointer_to_tile = (void *)tile;
            dtd_tmp_param->super.op_type = op_type;
            dtd_tmp_param->next = NULL;

            if(NULL == dtd_head_param) {
                dtd_head_param = dtd_tmp_param;
            } else {
                dtd_current_param->next = dtd_tmp_param;
            }
            count_of_params++;
            dtd_current_param = dtd_tmp_param;
        }

        parsec_dtd_taskpool_insert_task_ptg_to_dtd( dtd_tp, __dtd_taskpool->actual_hook[this_task->task_class->task_class_id].hook,
                                       this_task, (char *)this_task->task_class->name, dtd_head_param, count_of_params );

        /* Cleaning the params */
        while( NULL != dtd_head_param ) {
            dtd_tmp_param = dtd_head_param;
            dtd_head_param = dtd_head_param->next;
            free(dtd_tmp_param);
        }
    }
    goto redo;
    (void)es;
}
