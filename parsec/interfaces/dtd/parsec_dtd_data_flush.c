/**
 * Copyright (c) 2013-2023 The University of Tennessee and The University
 *                         of Tennessee Research Foundation.  All rights
 *                         reserved.
 * Copyright (c) 2026      NVIDIA Corporation.  All rights reserved.
 */

/* **************************************************************************** */
/**
 * @file parsec_dtd_data_flush.c
 *
 */

#include "parsec/runtime.h"
#include "parsec/parsec_internal.h"
#include "parsec/remote_dep.h"
#include "parsec/scheduling.h"
#include "parsec/execution_stream.h"
#include "parsec/interfaces/dtd/insert_function_internal.h"
#include "parsec/utils/debug.h"

/**
 * @addtogroup DTD_INTERFACE_INTERNAL
 */

/**
 * This is the body of the specialized data_flush task.
 * We use this body for both the send and receive task
 * in the case where the last writer of the data is in
 * remote node.
 */
int
parsec_dtd_data_flush_sndrcv(parsec_execution_stream_t *es,
                             parsec_task_t *this_task)
{
    (void)es;
    parsec_arena_datatype_t *adt;
    parsec_dtd_task_t *current_task = (parsec_dtd_task_t *)this_task;
    parsec_dtd_tile_t *tile = (FLOW_OF(current_task, 0))->tile;

    assert(tile != NULL);

#if defined(DISTRIBUTED)
    if(tile->rank == current_task->rank) { /* this is a receive task*/
        if( current_task->super.data[0].data_in != tile->data_copy ) {
            int16_t index = (FLOW_OF(current_task, 0))->arena_index;
            parsec_dep_data_description_t data;
            data.data   = current_task->super.data[0].data_in;
            adt = parsec_dtd_get_arena_datatype(this_task->taskpool->context, index);
            if( NULL == adt ) {
                parsec_fatal("DTD data flush flow requires arena datatype id %d, "
                             "but this arena datatype is not registered in the context\n",
                             index);
            }
            data.local.arena = adt->arena;
            data.local.from.datatype = data.local.to.datatype = adt->opaque_dtt;
            data.local.from.count = data.local.to.count = 1;
            data.local.from.displ = data.local.to.displ = 0;
            /* The remote writes belong to this same tile. Capture their
             * version now, even if the communication thread copies it later. */
            const uint32_t minimum_version = data.data->version;
            /* Only a flush that must refresh application buffers needs to
             * defer prepare_output until the host write completes. */
            const bool needs_resume = tile->data_copy->original->has_user_device_copy;
            int rc = parsec_remote_dep_memcpy_and_resume(es, this_task->taskpool,
                         tile->data_copy, data.data, &data, needs_resume ? this_task : NULL,
                         minimum_version);
            if( needs_resume ) return rc;
        }
    }
#endif

    return PARSEC_HOOK_RETURN_DONE;
}

/**
 * For general tasks we set the dependencies between
 * the task classes in a generic way. Data flush tasks
 * are special, where we know the kind of relationships
 * each flow of this task class will have.
 *
 * In this method we set the deps of each flow of
 * data_flush task class. The deps of each flow is
 * extremely simple, where the task class has only one
 * flow and for that flow there is one dep
 * (from send task -> receive task )
 */
int
set_deps_for_flush_task(const parsec_task_class_t *tc)
{
    parsec_dep_t *desc_dep = (parsec_dep_t *) malloc(sizeof(parsec_dep_t));
    parsec_dep_t *parent_dep = (parsec_dep_t *) malloc(sizeof(parsec_dep_t));

    parent_dep->cond            = NULL;
    parent_dep->ctl_gather_nb   = NULL;
    parent_dep->task_class_id   = tc->task_class_id;
    parent_dep->flow            = tc->in[0];
    parent_dep->dep_index       = ((parsec_dtd_task_class_t*)tc)->dep_out_index++;
    parent_dep->belongs_to      = tc->out[0];
    parent_dep->direct_data     = NULL;
    parent_dep->dep_datatype_index = tc->out[0]->flow_index;

    desc_dep->cond              = NULL;
    desc_dep->ctl_gather_nb     = NULL;
    desc_dep->task_class_id     = tc->task_class_id;
    desc_dep->flow              = tc->out[0];
    desc_dep->dep_index         = ((parsec_dtd_task_class_t*)tc)->dep_in_index++;
    desc_dep->belongs_to        = tc->in[0];
    desc_dep->direct_data       = NULL;
    desc_dep->dep_datatype_index = tc->in[0]->flow_index;


    parsec_flow_t **parent_out = (parsec_flow_t **)&(tc->out[0]);
    (*parent_out)->dep_out[0] = (parsec_dep_t *)parent_dep;
    (*parent_out)->flow_datatype_mask |= (1U << parent_dep->dep_datatype_index);

    parsec_flow_t **desc_in = (parsec_flow_t **)&(tc->in[0]);
    (*desc_in)->dep_in[0]  = (parsec_dep_t *)desc_dep;

    return 1;
}

/**
 * Function inserting special data flush task in the runtime.
 * This is a very simple form of the generic insert function,
 * where we know the exact number of flow this type of task
 * has and the behavior of that flow.
 */
int
parsec_insert_dtd_flush_task(parsec_dtd_task_t *this_task, parsec_dtd_tile_t *tile)
{
    parsec_dtd_taskpool_t *dtd_tp = (parsec_dtd_taskpool_t *)this_task->super.taskpool;

    int flow_index = 0;
    int satisfied_flow = 0, tile_op_type = PARSEC_INOUT;
    int should_block = 0;

    if( NULL == tile ) {
        assert(0);
    }

    /* Retaining every remote_task */
    if( parsec_dtd_task_is_remote( this_task ) ) {
        parsec_dtd_remote_task_retain( this_task );
    }

    parsec_dtd_tile_user_t last_user, last_writer;

    (FLOW_OF(this_task, flow_index))->arena_index = tile->arena_index;

    parsec_dtd_last_user_lock(&(tile->last_user));

    READ_FROM_TILE(last_user, tile->last_user);
    READ_FROM_TILE(last_writer, tile->last_writer);

#if defined(PARSEC_PROF_TRACE)
    this_task->super.prof_info.desc = NULL;
    this_task->super.prof_info.priority = 0;
    this_task->super.prof_info.data_id = tile->key;
    this_task->super.prof_info.task_class_id = this_task->super.task_class->task_class_id;
#endif

    /* Setting the last_user info with info of this_task */
    tile->last_writer.task        = this_task;
    tile->last_writer.flow_index  = flow_index;
    tile->last_writer.op_type     = tile_op_type;
    tile->last_writer.alive       = TASK_IS_ALIVE;

    /* Setting the last_user info with info of this_task */
    tile->last_user.task       = this_task;
    tile->last_user.flow_index = flow_index;
    tile->last_user.op_type    = tile_op_type;
    tile->last_user.alive      = TASK_IS_ALIVE;

    if( parsec_dtd_task_is_remote( this_task ) ) {
        if( parsec_dtd_task_is_local( last_writer.task ) ) {
            /* every time we have a remote_task as descendant of a local task */
            parsec_dtd_remote_task_retain( this_task );
        }
    }

    parsec_dtd_last_user_unlock(&(tile->last_user));

    if( NULL == last_writer.task ) {
        /* No predecessor: normal input lookup will select the latest copy. */
        assert(NULL == last_user.task && parsec_dtd_task_is_local(this_task));
        this_task->super.data[flow_index].data_in = tile->data_copy;
        parsec_dtd_retain_data_copy(tile->data_copy);
        satisfied_flow++;
    } else if(TASK_IS_ALIVE == last_user.alive) {
            assert( NULL != last_user.task );
            parsec_dtd_set_parent(last_writer.task, last_writer.flow_index,
                                  this_task, flow_index);

            parsec_dtd_set_descendant(last_user.task, last_user.flow_index,
                                      this_task, flow_index, last_user.alive);

    } else {
        parsec_dtd_set_parent(last_writer.task, last_writer.flow_index,
                              this_task, flow_index);
        parsec_dtd_set_descendant((PARENT_OF(this_task, flow_index))->task, (PARENT_OF(this_task, flow_index))->flow_index,
                                  this_task, flow_index, last_user.alive);


        parsec_dtd_task_t *parent_task = (PARENT_OF(this_task, flow_index))->task;
        if( parsec_dtd_task_is_local(parent_task) || parsec_dtd_task_is_local(this_task) ) {
            /* The parent completed: hand the flush what the data holds now, not what
             * the parent left behind, which a device may have taken back. */
            parsec_dtd_activate_successor_of_completed_writer(parsec_my_execution_stream(), tile,
                                                              parent_task, (PARENT_OF(this_task, flow_index))->flow_index,
                                                              this_task, flow_index);
        }
    }

    if( NULL != last_writer.task && parsec_dtd_task_is_remote( last_writer.task ) ) {
        /* releasing last writer every time writer is changed */
        parsec_dtd_remote_task_release( last_writer.task );
    }

    if( parsec_dtd_task_is_local(this_task) ) {/* Task is local */
        dtd_tp->super.tdm.module->taskpool_addto_nb_tasks(&dtd_tp->super, 1);
        should_block = parsec_dtd_record_local_task_inserted(dtd_tp);
        PARSEC_DEBUG_VERBOSE(parsec_dtd_dump_traversal_info, parsec_dtd_debug_output,
                             "Task generated -> %s %d rank %d\n", this_task->super.task_class->name, this_task->ht_item.key, this_task->rank);
    }

    /* Releasing every remote_task */
    if( parsec_dtd_task_is_remote( this_task ) ) {
        parsec_dtd_remote_task_release( this_task );
    }


    /* Increase the count of satisfied flows to counter-balance the increase in the
     * number of expected flows done during the task creation.  */
    satisfied_flow++;

    if( parsec_dtd_task_is_local(this_task) ) {
        parsec_dtd_schedule_task_if_ready(satisfied_flow, this_task);
    }

    if( should_block ) {
        parsec_execute_and_come_back(&dtd_tp->super, parsec_dtd_taskpool_threshold(dtd_tp));
    }

    return 1;
}

/**
 * This function inserts a flushing task to the taskpool. It is used to flush a data
 * using parsec_dtd_insert_flush_task_pair
 */
int
parsec_dtd_insert_flush_task(parsec_taskpool_t *tp, parsec_dtd_tile_t *tile, int task_rank,
                             int priority)
{
    parsec_dtd_taskpool_t *dtd_tp = (parsec_dtd_taskpool_t *)tp;

    const parsec_task_class_t *tc = dtd_tp->super.task_classes_array[PARSEC_DTD_FLUSH_TC_ID];

    /* Only the owner knows about attached buffers. A flush without a
     * predecessor has no network dependencies and must not consume an ID
     * from the sequence shared with the other ranks. */
    parsec_dtd_task_t *this_task = (NULL == tile->last_writer.task)
        ? parsec_dtd_create_task_with_id(dtd_tp, (parsec_task_class_t *)tc, task_rank, INT32_MAX)
        : parsec_dtd_create_and_initialize_task(dtd_tp, (parsec_task_class_t *)tc, task_rank);
    this_task->super.priority = priority;
    this_task->super.chore_mask = 1; /* data flush task class has only one incarnation */
    int flow_index = 0;
    parsec_dtd_set_params_of_task(this_task, tile, PARSEC_INOUT, &flow_index, NULL, NULL, PASSED_BY_REF);

    parsec_object_t *object = (parsec_object_t *)this_task;
    /* this task will vanish as we insert the next receive task */
    if(parsec_dtd_task_is_local(this_task)) {
        /* retaining the local task as many write flows as
         * it has and one to indicate when we have executed the task */
        (void)parsec_atomic_fetch_add_int32(&object->obj_reference_count, 2);
    } else {
        /* The reference of the last writer of the tile. The task that replaces it releases it, or the end of
         * parsec_dtd_insert_flush_task_pair() if there is none. Where a local task depends on this one, the
         * dependency holds a reference of its own until the data arrives. */
        parsec_dtd_remote_task_retain(this_task);
    }

    parsec_insert_dtd_flush_task(this_task, tile);

    return 1;
}

/**
 * This is the method called from the exposed interface to flush a data.
 * Here, we insert two tasks 1. Send task, 2. Receive task, given the last
 * writer of the data we are flushing does not reside on the rank of the
 * original owner of the data.
 * In the other case, where the last writer of the data is in the same
 * rank as the owner, we insert only one task to make sure we copy data
 * back to the matrix from a floating data copy, if there was a remote
 * writer in between(from the beginning of the execution to the point of
 * the data flush).
 */
int
parsec_dtd_insert_flush_task_pair(parsec_taskpool_t *tp, parsec_dtd_tile_t *tile)
{
    parsec_dtd_tile_user_t last_writer;

    parsec_dtd_last_user_lock(&(tile->last_user));
    READ_FROM_TILE(last_writer, tile->last_writer);
    parsec_dtd_last_user_unlock(&(tile->last_user));

    if( NULL == last_writer.task ) {
        /* Application edits can leave the permanent copies out of sync
         * even if no task used this tile since the previous flush. */
        if( tile->rank == tp->context->my_rank && NULL != tile->data_copy &&
            tile->data_copy->original->has_user_device_copy ) {
            parsec_dtd_insert_flush_task(tp, tile, tile->rank, 0);
        }
    } else {
        parsec_dtd_taskpool_t *dtd_tp = (parsec_dtd_taskpool_t *)tp;
        const int my_rank = tp->context->my_rank;
        const bool need_pair = (last_writer.task->rank != tile->rank);

        if( my_rank != tile->rank && my_rank != last_writer.task->rank ) {
            /* This rank is neither the last writer of the tile, nor its owner: the data does not move
             * through it, and it has nothing to wait for. A flush task here would only be a placeholder that
             * becomes the last writer of the tile for good, and holds it (and the data it points to) forever.
             * Do not create it. Ranks agree on the identifier of the tasks by counting them, so
             * account for the ones that are not created.
             *
             * The tasks of this rank that use the tile may not be done, and they do not need the flush
             * task for it to wait for them: each of them holds the tile until it is released. */
            for( int i = 0; i < (need_pair ? 2 : 1); i++ )
                (void)parsec_atomic_fetch_inc_int32(&dtd_tp->task_id);

            /* The flush is the end of the story for the tile: it releases the last writer, as the flush task would have. */
            parsec_dtd_last_user_lock(&(tile->last_user));
            READ_FROM_TILE(last_writer, tile->last_writer);
            tile->last_writer.task = NULL;
            parsec_dtd_last_user_unlock(&(tile->last_user));
            if( parsec_dtd_task_is_remote(last_writer.task) ) {
                parsec_dtd_remote_task_release(last_writer.task);
            }
            return 1;
        }

        /* We at first insert a task in the rank of the last_writer of the tile
         * to clean up the last_writer.
         */
        if( need_pair ) {
            /* We only need a pair if these ranks are not same */
            parsec_dtd_insert_flush_task(tp, tile, last_writer.task->rank, 0);
        }

        /* We insert a second task in the rank of the original owner of the tile
         * this task will be used to receive the data.
         */
        parsec_dtd_insert_flush_task(tp, tile, tile->rank, 0);

        /* The flush is the end of the story for the tile: no task will replace its last writer, and
         * the reference the last writer holds as such is released here, where it is a remote task. */
        parsec_dtd_last_user_lock(&(tile->last_user));
        READ_FROM_TILE(last_writer, tile->last_writer);
        if( parsec_dtd_task_is_remote(last_writer.task) ) {
            tile->last_writer.task = NULL;
        }
        parsec_dtd_last_user_unlock(&(tile->last_user));
        if( parsec_dtd_task_is_remote(last_writer.task) ) {
            parsec_dtd_remote_task_release(last_writer.task);
        }
    }

    return 1;
}

/**
 * The internal function to flush the data, aka bring the most updated version of
 * a data back to its owner. This call is asynchronous, if necessary it inserts a
 * transfer task into the associated taskpool, but does not wait until this transfer
 * task completes. Thus, to ensure correct behavior the application is expected to
 * wait on the taskpool completion before generating additional users of this data.
 */
static inline void
parsec_internal_dtd_data_flush(parsec_dtd_tile_t *tile, parsec_taskpool_t *tp)
{
    assert(tile->flushed == NOT_FLUSHED);
    parsec_dtd_graph_t *capture = ((parsec_dtd_taskpool_t *)tp)->graph_capture;
    if( NULL != capture && parsec_dtd_graph_capture_flush(capture, tile) ) {
        return;  /* recorded in the graph, ordered by its data dependencies */
    }

    /* The flush bypasses parsec_insert_dtd_task and takes its source from tile->last_writer, which the
     * tasks of a run never become: close the run first. */
    parsec_dtd_atomic_write_close_run((parsec_dtd_taskpool_t *)tp, tile);

    parsec_dtd_insert_flush_task_pair(tp, tile);

    tile->flushed = FLUSHED;
    parsec_dtd_tile_remove( tile->dc, tile->key );
    /* Give back the reference of the owner. The tile stays as long as a task holds it: the flush tasks
     * that were inserted, and the tasks inserted before them that are not done. */
    parsec_dtd_tile_release( tile );
}

/**
 * User facing function to flush a data. This will cause the data to move
 * back to the original owner. This data should not be reused task before
 * the flush is complete. To ensure consistent and correct behavior, users
 * must wait on the taskpool before inserting new tasks using this data.
 * This function is non-blocking.
 */
int
parsec_dtd_data_flush(parsec_taskpool_t *tp, parsec_dtd_tile_t *tile)
{
    parsec_internal_dtd_data_flush(tile, tp);
    return PARSEC_SUCCESS; /* TODO: internal_dtd_data_flush should care for error codepaths */
}

/**
 * This function will flush all the data DTD has seen so far
 * pertaining to the data collection passed. The same constraints
 * hold for this function as for flushing individual tasks.
 * This function is non-blocking and will comeback as soon as
 * flush tasks are inserted. Users have to wait on the taskpool
 * before reusing this data collection.
 */
int
parsec_dtd_data_flush_all(parsec_taskpool_t *tp, parsec_data_collection_t *dc)
{
    parsec_hash_table_t *hash_table   = (parsec_hash_table_t *)dc->tile_h_table;
    parsec_execution_stream_t *es = parsec_my_execution_stream();

    PARSEC_PINS(es, DATA_FLUSH_BEGIN, NULL);

    parsec_hash_table_for_all( hash_table, (parsec_hash_elem_fct_t)parsec_internal_dtd_data_flush, tp);

    PARSEC_PINS(es, DATA_FLUSH_END, NULL);
    return PARSEC_SUCCESS; /* TODO: internal_dtd_data_flush should care for error codepaths */
}
