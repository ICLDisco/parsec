/*
 * Copyright (c) 2009-2023 The University of Tennessee and The University
 *                         of Tennessee Research Foundation.  All rights
 *                         reserved.
 * Copyright (c) 2026      NVIDIA Corporation.  All rights reserved.
 */

#include "parsec/parsec_config.h"
#include "parsec/parsec_internal.h"
#include "parsec/remote_dep.h"
#include "parsec/mca/device/device.h"
#include "parsec/scheduling.h"
#include "parsec/execution_stream.h"
#include "parsec/data_internal.h"
#include "parsec/arena.h"
#include "parsec/interfaces/dtd/insert_function_internal.h"
#include "parsec/utils/debug.h"
#include <stdio.h>
#include <limits.h>

/**
 * Indicator for the status of the communication engine. The following values are valid:
 * - -1: the engine is not initialized (e.g. MPI is not up and running)
 * -  0: any value > 0 indicate communication capabilities
 * -  1: the communication capabilities are enabled (internal engine is initialized)
 * -  2: communication thread is running
 * -  3: communication thread is up but sleeping
 */
int parsec_communication_engine_up = -1;
int parsec_comm_output_stream = 0;
int parsec_comm_verbose = 0;

const parsec_dep_context_t parsec_dep_context_none = { .parent = NULL, .incoming_bytes = 0 };

/* The size of an element of layout as the sender packs it, 0 if unknown */
static int parsec_dep_auto_element_size(parsec_datatype_t layout)
{
    int esize = 0;
    if( (NULL == parsec_ce.pack_size) ||
        (PARSEC_SUCCESS != parsec_ce.pack_size(&parsec_ce, 1, layout, &esize)) ) {
        if( PARSEC_SUCCESS != parsec_type_size(layout, &esize) ) {
            esize = 0;
        }
    }
    return esize;
}

parsec_datatype_t parsec_dep_auto_datatype(const parsec_dep_context_t *dep_ctx, parsec_datatype_t layout)
{
    int esize;
    if( 0 == dep_ctx->incoming_bytes ) return PARSEC_DATATYPE_NULL;
    esize = parsec_dep_auto_element_size(layout);
    if( (esize <= 0) || (0 != (dep_ctx->incoming_bytes % (size_t)esize)) ) {
        PARSEC_DEBUG_VERBOSE(10, parsec_comm_output_stream,
                             "RDEP:\tAUTO receive of %zu bytes is not a whole number of %d byte elements, receive it as bytes",
                             dep_ctx->incoming_bytes, esize);
        return parsec_datatype_int8_t;
    }
    return layout;
}

uint64_t parsec_dep_auto_count(const parsec_dep_context_t *dep_ctx, parsec_datatype_t layout)
{
    int esize;
    if( 0 == dep_ctx->incoming_bytes ) return 0;
    esize = parsec_dep_auto_element_size(layout);
    if( (esize <= 0) || (0 != (dep_ctx->incoming_bytes % (size_t)esize)) ) {
        return dep_ctx->incoming_bytes;  /* as bytes */
    }
    return dep_ctx->incoming_bytes / (size_t)esize;
}

uint64_t parsec_dep_copy_count(const parsec_data_copy_t *copy, uint64_t count)
{
    ptrdiff_t lb = 0, extent = 0;

    /* Not from the arena chunk of a copy: a GPU copy keeps its zone allocator
     * there, and the host copy that came from the AUTO arena may be gone, or
     * rebuilt from another arena, by the time a GPU task forwards the data. */
    if( (1 != count) || (NULL == copy) || (NULL == copy->original) || !copy->original->auto_sized ) return count;
    if( (PARSEC_SUCCESS != parsec_type_extent(copy->dtt, &lb, &extent)) || (extent <= 0) ) return count;
    return (copy->original->span > (size_t)extent) ? copy->original->span / (size_t)extent : 1;
}

/* The side of a dependency, complete: what it set, and the default of what it did not */
static void parsec_dep_type_complete(const parsec_dep_type_spec_t *spec, parsec_dep_default_t policy,
                                     const parsec_data_copy_t *copy,
                                     parsec_datatype_t *datatype, uint64_t *count, int64_t *displ)
{
    int datatype_from_copy = 0;

    if( spec->set & PARSEC_DEP_TYPE_DATATYPE ) {
        *datatype = spec->datatype;
    } else if( PARSEC_DEP_DEFAULT_NONE == policy ) {
        *datatype = PARSEC_DATATYPE_NULL;
    } else {
        *datatype = (NULL != copy) ? copy->dtt : PARSEC_DATATYPE_NULL;
        datatype_from_copy = 1;
    }

    if( spec->set & PARSEC_DEP_TYPE_COUNT ) {
        *count = spec->count;
    } else if( datatype_from_copy && (PARSEC_DEP_DEFAULT_COPY_ALL == policy) ) {
        *count = parsec_dep_copy_count(copy, 1);
    } else {
        *count = 1;
    }

    *displ = (spec->set & PARSEC_DEP_TYPE_DISPL) ? spec->displ : 0;
}

void parsec_dep_type_set_auto(parsec_dep_type_spec_t *side, const parsec_dep_context_t *dep_ctx,
                              parsec_datatype_t layout)
{
    parsec_dep_type_set_arena(side, PARSEC_ARENA_AUTO);
    parsec_dep_type_set_datatype(side, parsec_dep_auto_datatype(dep_ctx, layout));
    parsec_dep_type_set_count(side, parsec_dep_auto_count(dep_ctx, layout));
    parsec_dep_type_set_displ(side, 0);
}

void parsec_dep_type_apply(parsec_dep_type_description_t *description,
                           const parsec_dep_type_spec_t *from, parsec_dep_default_t from_default,
                           const parsec_data_copy_t *from_copy,
                           const parsec_dep_type_spec_t *to, parsec_dep_default_t to_default,
                           const parsec_data_copy_t *to_copy)
{
    description->arena = (to->set & PARSEC_DEP_TYPE_ARENA) ? to->arena : NULL;
    parsec_dep_type_complete(from, from_default, from_copy,
                             &description->from.datatype, &description->from.count, &description->from.displ);
    parsec_dep_type_complete(to, to_default, to_copy,
                             &description->to.datatype, &description->to.count, &description->to.displ);
}

void parsec_dep_wire_apply(parsec_dep_wire_description_t *wire,
                           const parsec_dep_type_spec_t *spec, parsec_dep_default_t policy,
                           const parsec_data_copy_t *copy)
{
    wire->arena = (spec->set & PARSEC_DEP_TYPE_ARENA) ? spec->arena : NULL;
    parsec_dep_type_complete(spec, policy, copy,
                             &wire->layout.datatype, &wire->layout.count, &wire->layout.displ);
    wire->forward = wire->layout;
}

size_t parsec_dep_type_arena_count(const struct parsec_arena_s *arena, const parsec_dep_layout_t *layout)
{
    ptrdiff_t lb = 0, extent = 0, true_lb = 0, true_extent = 0;
    size_t bytes, count;

    if( (NULL == arena) || (0 == layout->count) || (0 == arena->elem_size) ) {
        return layout->count;
    }
    if( ((PARSEC_DATATYPE_PACKED != PARSEC_DATATYPE_NULL) && (PARSEC_DATATYPE_PACKED == layout->datatype)) ||
        (parsec_datatype_int8_t == layout->datatype) || (parsec_datatype_uint8_t == layout->datatype) ) {
        /* A byte stream: its count is in bytes, not in elements of a datatype */
        bytes = layout->count + (size_t)((layout->displ > 0) ? layout->displ : 0);
        return (bytes + arena->elem_size - 1) / arena->elem_size;
    }
    if( (PARSEC_SUCCESS != parsec_type_extent(layout->datatype, &lb, &extent)) ||
        (extent <= 0) || (layout->displ < 0) ) {
        return layout->count;
    }
    if( lb < 0 ) lb = 0;  /* data before the buffer is not ours to size */
    /* element i of the datatype spans [lb + i * extent, lb + (i + 1) * extent) */
    bytes = (size_t)layout->displ + (size_t)lb + layout->count * (size_t)extent;
    /* but its data spans [i * extent + true_lb, i * extent + true_lb + true_extent),
     * which goes further for a datatype resized below its data */
    if( (PARSEC_SUCCESS == parsec_type_true_extent(layout->datatype, &true_lb, &true_extent)) &&
        (true_extent > 0) && (true_lb + true_extent > 0) ) {
        size_t end = (size_t)layout->displ + (layout->count - 1) * (size_t)extent +
                     (size_t)(true_lb + true_extent);
        if( end > bytes ) bytes = end;
    }
    count = (bytes + arena->elem_size - 1) / arena->elem_size;
    return (0 == count) ? 1 : count;
}

#ifdef DISTRIBUTED

/* comm_yield mode: see valid values in the corresponding mca_register */
int comm_yield = 1;
/* comm_yield_duration (ns) */
int comm_yield_ns = 5000;
/* comm_thread_multiple: see values in the corresponding mca_register */
int parsec_param_comm_thread_multiple = -1;

static int remote_dep_bcast_star_child(int me, int him);
#ifdef PARSEC_DIST_COLLECTIVES
/* comm_coll_bcast: see values in the corresponding mca_register. This is the
 * default of the taskpools, which can override it through their bcast_topology. */
static int parsec_param_comm_coll_bcast = 1;
/* comm_coll_bcast_group: the most destinations of a broadcast before it gets split */
static int parsec_param_comm_coll_bcast_group = REMOTE_DEP_BCAST_SET_WORDS;
static int remote_dep_bcast_chainpipeline_child(int me, int him);
static int remote_dep_bcast_binomial_child(int me, int him);
static int (*remote_dep_bcast_child)(int me, int him) = remote_dep_bcast_chainpipeline_child;
#else
#define remote_dep_bcast_child(me, him) remote_dep_bcast_start_child(me, him)
#endif

int remote_dep_bind_thread(parsec_context_t* context);

/* Clear the already forwarded remote dependency matrix */
static inline void
remote_dep_reset_forwarded(parsec_execution_stream_t* es,
                           parsec_remote_deps_t* rdeps)
{
    PARSEC_DEBUG_VERBOSE(20, parsec_comm_output_stream, "fw reset\tcontext %p deps %p", (void*)es, rdeps);
    memset(rdeps->remote_dep_fw_mask, 0,
           es->virtual_process->parsec_context->remote_dep_fw_mask_sizeof);
}

/* Mark a rank as already forwarded the termination of the current task */
static inline void
remote_dep_mark_forwarded(parsec_execution_stream_t* es,
                          parsec_remote_deps_t* rdeps,
                          int rank)
{
    uint32_t boffset, bit;

    PARSEC_DEBUG_VERBOSE(20, parsec_comm_output_stream, "fw mark\tREMOTE rank %d", rank);
    remote_dep_rank_to_bit(rank, &boffset, &bit, rdeps->root);
    assert(boffset <= es->virtual_process->parsec_context->remote_dep_fw_mask_sizeof);
    (void)es;
    rdeps->remote_dep_fw_mask[boffset] |= ((uint32_t)1) << bit;
}

/* Check if rank has already been forwarded the termination of the current task */
static inline int
remote_dep_is_forwarded(parsec_execution_stream_t* es,
                        parsec_remote_deps_t* rdeps,
                        int rank)
{
    uint32_t boffset, bit, mask;

    remote_dep_rank_to_bit(rank, &boffset, &bit, rdeps->root);
    mask = ((uint32_t)1) << bit;
    assert(boffset <= es->virtual_process->parsec_context->remote_dep_fw_mask_sizeof);
    PARSEC_DEBUG_VERBOSE(20, parsec_comm_output_stream, "fw test\tREMOTE rank %d (value=%x)", rank, (int) (rdeps->remote_dep_fw_mask[boffset] & mask));
    (void)es;
    return (int) ((rdeps->remote_dep_fw_mask[boffset] & mask) != 0);
}

#if 0
/* make sure we don't leave before serving all data deps */
static inline void
remote_dep_inc_flying_messages(parsec_taskpool_t* handle)
{
    assert( handle->tdm.module->taskpool_state(handle) != PARSEC_TERM_TP_TERMINATED );
    handle->tdm.module->taskpool_addto_runtime_actions(handle, 1);
}

/* allow for termination when all deps have been served */
static inline void
remote_dep_dec_flying_messages(parsec_taskpool_t *handle)
{
    assert( handle->tdm.module->taskpool_state(handle) != PARSEC_TERM_TP_TERMINATED );
    handle->tdm.module->taskpool_addto_runtime_actions(handle, -1);
}
#endif

/* Mark that ncompleted of the remote deps are finished, and return the remote dep to
 * the free items queue if it is now done */
void parsec_dep_description_retarget(parsec_dep_layout_t *layout,
                                     const parsec_data_copy_t *from,
                                     const parsec_data_copy_t *to)
{
    /* Two copies of the same data hold the same value, which is what makes one
     * readable in place of the other, but the DSL is free to give them
     * different shapes. What to send was described against the copy we asked
     * for, so it only carries over to the one we got while the two agree on a
     * layout; otherwise the substitute has to be described by its own. */
    if( PARSEC_SUCCESS == parsec_type_match(from->dtt, to->dtt) ) return;
    layout->datatype = to->dtt;
    layout->count    = 1;
    layout->displ    = 0;
}

int
remote_dep_complete_and_cleanup(parsec_remote_deps_t** deps,
                                int ncompleted)
{
    int32_t saved = parsec_atomic_fetch_sub_int32(&(*deps)->pending_ack, ncompleted) - ncompleted;
    PARSEC_DEBUG_VERBOSE(10, parsec_comm_output_stream, "Complete %d (%d left) outputs of dep %p%s",
            ncompleted, saved, *deps,
            (0 == saved ? " (decrease inflight)" : ""));
    if(0 == saved) {
        /**
         * Decrease the refcount of each output data once to mark the completion
         * of all communications related to the task. This is not optimal as it
         * increases the timespan of a data, but it is much easier to implement.
         */
        for( int i = 0; (*deps)->outgoing_mask >> i; i++ )
            if( (1U << i) & (*deps)->outgoing_mask ) {
                assert( (*deps)->output[i].count_bits );
                if( NULL != (*deps)->output[i].data.data ) { /* if not CONTROL */
                    if( (1U << i) & (*deps)->pinned_mask ) {
                        (*deps)->pinned_mask ^= (1U << i);
                        parsec_device_data_copy_unpin_reader((*deps)->output[i].data.data);
                    }
                    /* The reference a DTD forwarder took on the copy it received
                     * (see remote_dep_release_incoming). The pin above does not
                     * stand in for it: the gate DTD puts in front of a writer
                     * only counts what it retained itself. */
                    if( (1U << i) & (*deps)->dtd_reader_mask ) {
                        (*deps)->dtd_reader_mask ^= (1U << i);
                        parsec_dtd_data_copy_reader_release((*deps)->output[i].data.data);
                    }
                    PARSEC_DATA_COPY_RELEASE((*deps)->output[i].data.data);
                }
            }
        (*deps)->outgoing_mask = 0;
        if(ncompleted)
            remote_dep_dec_flying_messages((*deps)->taskpool);
        remote_deps_free(*deps);
        *deps = NULL;
        return 1;
    }
    return 0;
}

parsec_remote_deps_t* remote_deps_allocate( parsec_lifo_t* lifo )
{
    parsec_remote_deps_t* remote_deps = (parsec_remote_deps_t*)parsec_lifo_pop(lifo);
    uint32_t i, rank_bit_size;

    if( NULL == remote_deps ) {
        char *ptr;
        remote_deps = (parsec_remote_deps_t*)parsec_lifo_item_alloc( lifo, parsec_remote_dep_context.elem_size );
        PARSEC_VALGRIND_MEMPOOL_ALLOC(lifo,
                                      ((unsigned char *)remote_deps)+sizeof(parsec_list_item_t),
                                      parsec_remote_dep_context.elem_size - sizeof(parsec_list_item_t));
        remote_deps->origin = lifo;
        remote_deps->taskpool = NULL;
        ptr = (char*)(&(remote_deps->output[parsec_remote_dep_context.max_dep_count]));
        rank_bit_size = sizeof(uint32_t) * remote_dep_rank_bits_length();
        memset(ptr, 0, rank_bit_size * parsec_remote_dep_context.max_dep_count);
        for( i = 0; i < parsec_remote_dep_context.max_dep_count; i++ ) {
            PARSEC_OBJ_CONSTRUCT(&remote_deps->output[i].super, parsec_list_item_t);
            remote_deps->output[i].parent     = remote_deps;
            remote_deps->output[i].rank_bits  = (uint32_t*)ptr;
            remote_deps->output[i].deps_mask  = 0;
            remote_deps->output[i].count_bits = 0;
            remote_deps->output[i].priority   = 0xffffffff;
            ptr += rank_bit_size;
        }
        /* fw_mask immediately follows outputs */
        remote_deps->remote_dep_fw_mask = (uint32_t*) ptr;
        assert( (int)(ptr - (char*)remote_deps) ==
                (int)(parsec_remote_dep_context.elem_size - rank_bit_size));
    } else {
        PARSEC_VALGRIND_MEMPOOL_ALLOC(lifo,
                                      ((unsigned char *)remote_deps)+sizeof(parsec_list_item_t),
                                      parsec_remote_dep_context.elem_size - sizeof(parsec_list_item_t));
    }
    assert(NULL == remote_deps->taskpool);
    remote_deps->max_priority    = 0xffffffff;
    remote_deps->root            = -1;
    remote_deps->pending_ack     = 0;
    remote_deps->incoming_mask   = 0;
    remote_deps->outgoing_mask   = 0;
    remote_deps->pinned_mask     = 0;
    remote_deps->dtd_reader_mask = 0;
    PARSEC_DEBUG_VERBOSE(30, parsec_comm_output_stream, "remote_deps_allocate: %p", remote_deps);
    return remote_deps;
}

inline void remote_deps_free(parsec_remote_deps_t* deps)
{
    uint32_t k, a;
    assert(0 == deps->pending_ack);
    assert(0 == deps->incoming_mask);
    assert(0 == deps->outgoing_mask);
    for( k = 0; k < parsec_remote_dep_context.max_dep_count; k++ ) {
        if( 0 == deps->output[k].count_bits ) continue;
        for(a = 0; a < remote_dep_rank_bits_length(); a++)
            deps->output[k].rank_bits[a] = 0;
        deps->output[k].count_bits = 0;
        deps->output[k].data.incoming_bytes = 0;
        deps->output[k].data.preferred_device = 0;
#if defined(PARSEC_DEBUG_PARANOID)
        deps->output[k].data.data   = NULL;
        deps->output[k].data.local.arena  = NULL;
        deps->output[k].data.local.from.displ = deps->output[k].data.local.to.displ = 0xFFFFFFFF;
        deps->output[k].data.local.from.datatype = deps->output[k].data.local.to.datatype = PARSEC_DATATYPE_NULL;
        deps->output[k].data.local.from.count = deps->output[k].data.local.to.count = -1;
        deps->output[k].data.wire.arena  = NULL;
        deps->output[k].data.wire.forward.displ = deps->output[k].data.wire.layout.displ = 0xFFFFFFFF;
        deps->output[k].data.wire.forward.datatype = deps->output[k].data.wire.layout.datatype = PARSEC_DATATYPE_NULL;
        deps->output[k].data.wire.forward.count = deps->output[k].data.wire.layout.count = -1;
#endif
    }
    PARSEC_DEBUG_VERBOSE(30, parsec_comm_output_stream, "remote_deps_free: %p mask %x", deps, deps->outgoing_mask);
#if defined(PARSEC_DEBUG_PARANOID)
    memset( &deps->msg, 0, sizeof(remote_dep_wire_activate_t) );
#endif
    deps->taskpool      = NULL;
    parsec_lifo_push(deps->origin, (parsec_list_item_t*)deps);
    PARSEC_VALGRIND_MEMPOOL_FREE(deps->origin, ((unsigned char *)deps)+sizeof(parsec_list_item_t));
}

#endif

#ifdef DISTRIBUTED

#include "parsec/utils/mca_param.h"

int parsec_remote_dep_init(parsec_context_t* context)
{
    parsec_mca_param_reg_int_name("runtime", "comm_thread_yield", "Controls the yielding behavior of the communication thread (if applicable).\n"
                                                                  "  0: the communication thread never yield.\n"
                                                                  "  1: the communication thread remain active when communication are pending.\n"
                                                                  "  2: the communication thread yields as soon as it idles.",
                                 false, false, comm_yield, &comm_yield);
    parsec_mca_param_reg_int_name("runtime", "comm_thread_yield_duration", "Controls how long (in nanoseconds) the communication thread yields (if applicable).",
                                  false, false, comm_yield_ns, &comm_yield_ns);
    parsec_mca_param_reg_int_name("runtime", "comm_thread_multiple", "Controls the threaded access to the communication thread.\n"
            " -1: the communication thread access is automatically selected based on transport capabilities (e.g., MPI_THREAD_MULTIPLE).\n"
            "  0: the communication thread access is serialized.\n"
            "  1: the communication thread access is multiple (if the underlying transports allows (e.g., MPI_THREAD_MULTIPLE).",
                                  false, false, parsec_param_comm_thread_multiple, &parsec_param_comm_thread_multiple);
    parsec_mca_param_reg_int_name("comm", "verbose",
                                  "Set the output level for the communication engine messages"
                                  ", 0: Errors only"
                                  ", 1: Warnings (minimum recommended)"
                                  ", 2: Info (default)"
                                  ", 3-4: User Debug"
                                  ", 5-9: Devel Debug"
                                  ", >=10: Chatterbox Debug"
#if !defined(PARSEC_DEBUG_PARANOID) || !defined(PARSEC_DEBUG_NOISIER) || !defined(PARSEC_DEBUG_HISTORY)
                                  " (heaviest debug output available only when compiling with PARSEC_DEBUG_PARANOID, PARSEC_DEBUG_NOISIER and/or PARSEC_DEBUG_HISTORY in ccmake)"
#endif
                                  , false, false, 1, &parsec_comm_verbose);
    if( parsec_comm_verbose >= 0 ) {
        parsec_comm_output_stream = parsec_output_open(NULL);
        parsec_output_set_verbosity(parsec_comm_output_stream, parsec_comm_verbose);
    } else {
        parsec_comm_output_stream = parsec_debug_output;
    }

#ifdef PARSEC_DIST_COLLECTIVES
    parsec_mca_param_reg_int_name("runtime", "comm_coll_bcast", "Controls the default broadcast algorithm topology.\n"
                                                                "  0: star topology (direct one to all).\n"
                                                                "  1: chain topology.\n"
                                                                "  2: binomial topology.\n",
                                  false, false, parsec_param_comm_coll_bcast, &parsec_param_comm_coll_bcast);
    switch(parsec_param_comm_coll_bcast) {
    case 0:
        remote_dep_bcast_child = remote_dep_bcast_star_child;
        break;
    case 1:
        remote_dep_bcast_child = remote_dep_bcast_chainpipeline_child;
        break;
    case 2:
        remote_dep_bcast_child = remote_dep_bcast_binomial_child;
        break;
    default:
        parsec_warning("Invalid collective type requested %d; using star topology.", parsec_param_comm_coll_bcast);
        remote_dep_bcast_child = remote_dep_bcast_star_child;
        break;
    }
    parsec_mca_param_reg_int_name("runtime", "comm_coll_bcast_group", "Maximum number of destinations of a broadcast of a DTD task. "
                                                                      "A broadcast to more destinations is split into several, each to a distinct group.\n",
                                  false, false, parsec_param_comm_coll_bcast_group, &parsec_param_comm_coll_bcast_group);
    if( parsec_param_comm_coll_bcast_group > REMOTE_DEP_BCAST_SET_WORDS ) {
        parsec_warning("Broadcast groups are limited to %d destinations; %d requested.",
                       REMOTE_DEP_BCAST_SET_WORDS, parsec_param_comm_coll_bcast_group);
        parsec_param_comm_coll_bcast_group = REMOTE_DEP_BCAST_SET_WORDS;
    }
    if( parsec_param_comm_coll_bcast_group < 2 ) parsec_param_comm_coll_bcast_group = 2;
#endif

    (void)remote_dep_dequeue_init(context);

    context->remote_dep_fw_mask_sizeof = 0;

    return PARSEC_SUCCESS;
}

/**
 * @brief This function is called by the progress thread every time a change in
 * the execution context is noticed. As an example when the user change the
 * distributed context via parsec_remote_dep_set_ctx.
 * 
 * @param context The updated context where the change has been noted.
 * @return int mostly PARSEC_SUCCESS
 */
int parsec_remote_dep_reconfigure(parsec_context_t* context)
{
    if(context->nb_nodes > 1)
        context->remote_dep_fw_mask_sizeof = ((context->nb_nodes + 31) / 32) * sizeof(uint32_t);
    return PARSEC_SUCCESS;
}

int parsec_remote_dep_fini(parsec_context_t* context)
{
    int rc = remote_dep_dequeue_fini(context);
    remote_deps_allocation_fini();
    return rc;
}

int parsec_remote_dep_set_ctx( parsec_context_t* context, intptr_t opaque_comm_ctx )
{
    (void)context;
    return parsec_ce.set_ctx(&parsec_ce, opaque_comm_ctx);
}

static int remote_dep_bcast_star_child(int me, int him)
{
    (void)him;
    if(me == 0) return 1;
    else return 0;
}

#ifdef PARSEC_DIST_COLLECTIVES
int remote_dep_bcast_is_star(const parsec_taskpool_t *taskpool)
{
    switch( taskpool->bcast_topology ) {
    case PARSEC_BCAST_TOPOLOGY_STAR:     return 1;
    case PARSEC_BCAST_TOPOLOGY_CHAIN:
    case PARSEC_BCAST_TOPOLOGY_BINOMIAL: return 0;
    default:                             return remote_dep_bcast_child == remote_dep_bcast_star_child;
    }
}

/* The destination sets of all the outputs of an activation have to share the
 * room of one message, see REMOTE_DEP_BCAST_SET_WORDS. */
int remote_dep_bcast_group_size(int nb_outputs)
{
    int size = parsec_param_comm_coll_bcast_group / (nb_outputs > 0 ? nb_outputs : 1);
    return size < 2 ? 2 : size;
}
#endif

#ifdef PARSEC_DIST_COLLECTIVES

static int remote_dep_bcast_chainpipeline_child(int me, int him)
{
    assert(him >= 0);
    if(me == -1) return 0;
    if(him == me+1) return 1;
    return 0;
}

static int remote_dep_bcast_binomial_child(int me, int him)
{
    int k, mask;

    /* flush out the easy cases first */
    assert(him >= 0);
    if(him == 0) return 0; /* root is child to nobody */
    if(me == -1) return 0; /* I don't even know who I am yet... */

    /* look for the leftmost 1 bit */
    for(k = sizeof(int) * 8 - 1; k >= 0; k--)
    {
        mask = 0x1<<k;
        if(him & mask)
        {
            him ^= mask;
            break;
        }
    }
    /* is the remainder suffix "me" ? */
    return him == me;
}

/* Whether the destination in position him (the root is in position 0) is a
 * child of the one in position me, in the topology of the taskpool. */
static int remote_dep_bcast_child_for(const parsec_taskpool_t *taskpool, int me, int him)
{
    switch( taskpool->bcast_topology ) {
    case PARSEC_BCAST_TOPOLOGY_STAR:     return remote_dep_bcast_star_child(me, him);
    case PARSEC_BCAST_TOPOLOGY_CHAIN:    return remote_dep_bcast_chainpipeline_child(me, him);
    case PARSEC_BCAST_TOPOLOGY_BINOMIAL: return remote_dep_bcast_binomial_child(me, him);
    default:                             return remote_dep_bcast_child(me, him);
    }
}

/**
 * This function is called from the successor iterator in order to rebuilt
 * the information needed to propagate the collective in a meaningful way. In
 * other words it reconstruct the entire information as viewed by the root of
 * the collective. This information is stored in the corresponding output
 * structures. In addition, this function compute the set of data currently
 * available locally and can be propagated to our predecessors.
 */
parsec_ontask_iterate_t
parsec_gather_collective_pattern(parsec_execution_stream_t *es,
                                 const parsec_task_t *newcontext,
                                 const parsec_task_t *oldcontext,
                                 const parsec_dep_t* dep,
                                 parsec_dep_data_description_t* data,
                                 int src_rank, int dst_rank, int dst_vpid,
                                 data_repo_t *successor_repo, parsec_key_t successor_repo_key,
                                 void *param)
{
    uint32_t _array_pos, _array_bit, _array_mask;
    (void)successor_repo; (void) successor_repo_key;
    parsec_remote_deps_t* deps = (parsec_remote_deps_t*)param;
    struct remote_dep_output_param_s* output = &deps->output[dep->dep_datatype_index];
    remote_dep_rank_to_bit(dst_rank, &_array_pos, &_array_bit, src_rank);
    _array_mask = 1 << _array_bit;

    if( dst_rank == es->virtual_process->parsec_context->my_rank )
        deps->outgoing_mask |= (1 << dep->dep_datatype_index);

    if( !(output->rank_bits[_array_pos] & _array_mask) ) {  /* new participant */
        output->rank_bits[_array_pos] |= _array_mask;
        output->deps_mask |= (1 << dep->dep_index);
        output->count_bits++;
    }
    if(newcontext->priority > output->priority) {  /* select the priority */
        output->priority = newcontext->priority;
        if(newcontext->priority > deps->max_priority)
            deps->max_priority = newcontext->priority;
    }
    (void)oldcontext; (void)dst_vpid; (void)data; (void)src_rank;
    return PARSEC_ITERATE_CONTINUE;
}

/**
 * This is the local continuation of a collective pattern. Upon receiving an
 * activation from the predecessor the first thing is to retrieve all the data
 * needed locally (this is a super-set of the data to be propagated down
 * the collective tree). Thus, once all the data become available locally, this
 * function is called to start propagating the activation order and the data.
 */
int parsec_remote_dep_propagate(parsec_execution_stream_t* es,
                                const parsec_task_t* task,
                                parsec_remote_deps_t* deps)
{
    const parsec_task_class_t* tc = task->task_class;
    uint32_t dep_mask = 0, propagation_mask = deps->msg.output_mask;

    assert(deps->root != es->virtual_process->parsec_context->my_rank );
    assert(0 == deps->outgoing_mask);

    if( 0 != deps->msg.bcast_mask ) {
        /* The sender handed us the destination set, so there is nothing to
         * rebuild: we only have to forward the outputs it covers. */
        propagation_mask = deps->outgoing_mask = deps->msg.bcast_mask;
        /* What we serve is the copy as we received it: the layout on the sending
         * side is the one of our reception, whatever our local consumer
         * described, so that we never send more than what we hold. We can't
         * tell whether the ranks of the broadcast described the flow with the
         * same type signature, and expect them to. */
        for(int k = 0; propagation_mask >> k; k++) {
            parsec_dep_wire_description_t *wire = &deps->output[k].data.wire;

            if( !((1U << k) & propagation_mask) || (NULL == deps->output[k].data.data) ) continue;
            wire->forward = wire->layout;
        }
    } else {
        /* If I am not the root of the collective I must rebuild the same
         * information as the root, i.e. the exact same propagation tree as the
         * initiator.
         */

        /* We need to convert from a dep_datatype_index mask into a dep_index mask */
        for(int i = 0; NULL != tc->out[i]; i++ )
            for(int j = 0; NULL != tc->out[i]->dep_out[j]; j++ )
                if(deps->msg.output_mask & (1U << tc->out[i]->dep_out[j]->dep_datatype_index))
                    dep_mask |= (1U << tc->out[i]->dep_out[j]->dep_index);

        tc->iterate_successors(es, task,
                               dep_mask | PARSEC_ACTION_RELEASE_REMOTE_DEPS,
                               parsec_gather_collective_pattern,
                               deps);
    }

    return parsec_remote_dep_activate(es, task, deps, propagation_mask);
}
#endif

/**
 *
 */
int parsec_remote_dep_activate(parsec_execution_stream_t* es,
                               const parsec_task_t* task,
                               parsec_remote_deps_t* remote_deps,
                               uint32_t propagation_mask)
{
    const parsec_task_class_t* tc = task->task_class;
    int i, my_idx, idx, current_mask, keeper = 0;
    unsigned int array_index, count, bit_index;
    struct remote_dep_output_param_s* output;

    assert(es->virtual_process->parsec_context->nb_nodes > 1);

#if defined(PARSEC_DEBUG_NOISIER)
    char tmp[MAX_TASK_STRLEN];
    parsec_task_snprintf(tmp, MAX_TASK_STRLEN, task);
#endif

    remote_dep_reset_forwarded(es, remote_deps);
    remote_deps->taskpool    = task->taskpool;
    /* Safe-keep the propagation mask (it must be packed in the message) */
    remote_deps->msg.output_mask = propagation_mask;
    remote_deps->msg.deps        = (uintptr_t)remote_deps;
    remote_deps->msg.taskpool_id   = task->taskpool->taskpool_id;
    remote_deps->msg.task_class_id = tc->task_class_id;
    for(i = 0; i < tc->nb_locals; i++) {
        remote_deps->msg.locals[i] = task->locals[i];
    }
#if defined(PARSEC_DEBUG_PARANOID)
    /* make valgrind happy */
    memset(&remote_deps->msg.locals[i], 0, (MAX_LOCAL_COUNT - i) * sizeof(int));
#endif

    /* Mark the root of the collective as rank 0 */
    remote_dep_mark_forwarded(es, remote_deps, remote_deps->root);
    assert((propagation_mask & remote_deps->outgoing_mask) == remote_deps->outgoing_mask);

    /* The destination set of a DTD collective travels with the activation, and
     * is limited in size: past that limit the root treats the destinations as
     * several groups, and all the groups see the root as theirs. The ranks of a
     * group are numbered from 1 within it, as the topologies expect. */
    int group_size = INT_MAX;
#if defined(PARSEC_DIST_COLLECTIVES)
    if( PARSEC_TASKPOOL_TYPE_DTD == task->taskpool->taskpool_type )
        group_size = remote_dep_bcast_group_size(remote_dep_popcount(propagation_mask));
#endif  /* PARSEC_DIST_COLLECTIVES */
    (void)group_size;

    for( i = 0; propagation_mask >> i; i++ ) {
        if( !((1U << i) & propagation_mask )) continue;
        output = &remote_deps->output[i];
        assert( 0 != output->count_bits );

        my_idx = (remote_deps->root == es->virtual_process->parsec_context->my_rank) ? 0 : -1;
        idx = 0;
        /**
         * Increase the refcount of each local output data once, to ensure the
         * data is protected during the entire execution of the communication,
         * independent on what is happening with the data outside of the
         * communication engine.
         */
        if( (remote_deps->outgoing_mask & (1U<<i)) && (NULL != output->data.data) ) {
            /* if propagated and not a CONTROL */
            /* This assert is not correct anymore, we don't need an arena to send to a remote
             * assert(NULL != output->data.wire.arena);*/
            assert( !parsec_is_CTL_dep(&output->data) );
            PARSEC_DATA_COPY_RETAIN(output->data.data);
            /* The engine is about to read this memory itself, from its own
             * thread, for as long as the message is outstanding. Count it among
             * the readers so the device that owns the copy cannot reclaim the
             * memory while the network is still reading it.
             *
             * A rank that forwards what it received activates an output it is
             * already reading, having been given it by the receive. One reader
             * covers both: the mask says this message holds one, and it is the
             * release of the last user that gives it back.
             */
            if( remote_deps->pinned_mask & (1U << i) ) {
                /* nothing to take, this message already holds it */
            } else {
                /* What goes on the wire is the value, not the copy it is read
                 * from, so a copy whose memory the device took back sends just
                 * as well from the host mirror it was written down into. An
                 * empty answer means the value is readable nowhere.
                 */
                parsec_data_copy_t *readable = parsec_device_data_copy_pin_value(output->data.data);
                if( NULL == readable ) {
                    parsec_fatal("Data copy %p holds version %u of data %p, which is no longer readable "
                                 "on any device: the communication engine has nothing to send.",
                                 output->data.data, output->data.data->version,
                                 output->data.data->original);
                } else {
                    if( readable != output->data.data ) {
                        PARSEC_DATA_COPY_RETAIN(readable);
                        parsec_dep_description_retarget(&output->data.wire.forward,
                                                        output->data.data, readable);
                        PARSEC_DATA_COPY_RELEASE(output->data.data);
                        output->data.data = readable;
                    }
                    remote_deps->pinned_mask |= (1U << i);
                }
            }
        }

        for( array_index = count = 0; count < remote_deps->output[i].count_bits; array_index++ ) {
            current_mask = output->rank_bits[array_index];
            if( 0 == current_mask ) continue;  /* no bits here */
            for( bit_index = 0; current_mask != 0; bit_index++ ) {
                if( !(current_mask & (1 << bit_index)) ) continue;

                int rank;
                remote_dep_bit_to_rank(&rank, array_index, bit_index, remote_deps->root);
                assert((rank >= 0) && (rank < es->virtual_process->parsec_context->nb_nodes));

                current_mask ^= (1 << bit_index);
                count++;

                if(remote_dep_is_forwarded(es, remote_deps, rank)) {  /* already in the counting */
                    PARSEC_DEBUG_VERBOSE(20, parsec_comm_output_stream, "[%d:%d] task %s my_idx %d idx %d rank %d -- skip (already done)",
                            remote_deps->root, i, tmp, my_idx, idx, rank);
                    continue;
                }
                idx++;
                if(my_idx == -1) {
                    PARSEC_DEBUG_VERBOSE(20, parsec_comm_output_stream, "[%d:%d] task %s my_idx %d idx %d rank %d -- skip",
                            remote_deps->root, i, tmp, my_idx, idx, rank);
                    if(rank == es->virtual_process->parsec_context->my_rank) {
                        my_idx = idx;
                    }
                    remote_dep_mark_forwarded(es, remote_deps, rank);
                    continue;
                }
                PARSEC_DEBUG_VERBOSE(20, parsec_comm_output_stream, " TOPO\t%s\troot=%d\t%d (d%d) -? %d (dna)",
                        tmp, remote_deps->root, es->virtual_process->parsec_context->my_rank, my_idx, rank);

#ifdef PARSEC_DIST_COLLECTIVES
                int remote_dep_bcast_child_permits = remote_dep_bcast_child_for(task->taskpool, my_idx, ((idx - 1) % group_size) + 1);
#else
                int remote_dep_bcast_child_permits = remote_dep_bcast_star_child(my_idx, idx);
#endif  /* PARSEC_DIST_COLLECTIVES */

                if(remote_dep_bcast_child_permits) {
                    PARSEC_DEBUG_VERBOSE(20, parsec_comm_output_stream, "[%d:%d] task %s my_idx %d idx %d rank %d -- send (%x)",
                            remote_deps->root, i, tmp, my_idx, idx, rank, remote_deps->outgoing_mask);
                    assert(remote_deps->outgoing_mask & (1U<<i));
#if defined(PARSEC_DEBUG_NOISIER)
                    for(int flow_index = 0; NULL != task->task_class->out[flow_index]; flow_index++) {
                        if( task->task_class->out[flow_index]->flow_datatype_mask & (1<<i) ) {
                            assert( NULL != task->task_class->out[flow_index] );
                            PARSEC_DEBUG_VERBOSE(10, parsec_comm_output_stream, " TOPO\t%s flow %s root=%d\t%d (d%d) -> %d (d%d)",
                                    tmp, task->task_class->out[flow_index]->name, remote_deps->root,
                                    es->virtual_process->parsec_context->my_rank, my_idx, rank, idx);
                            break;
                        }
                    }
#endif  /* PARSEC_DEBUG_NOISIER */
                    assert(output->parent->taskpool == task->taskpool);
                    if( 0 == parsec_atomic_fetch_inc_int32(&remote_deps->pending_ack) ) {
                        keeper = 1;
                        /* Let the engine know we're working to activate the dependencies remotely */
                        remote_dep_inc_flying_messages(task->taskpool);
                        /* We need to increase the pending_ack to make the deps persistent until the
                         * end of this function.
                         */
                        (void)parsec_atomic_fetch_inc_int32(&remote_deps->pending_ack);
                    }
                    if( task->taskpool->tdm.module->outgoing_message_start(task->taskpool, rank, remote_deps) )
                        remote_dep_dequeue_send(es, rank, remote_deps);
                } else {
                    PARSEC_DEBUG_VERBOSE(20, parsec_comm_output_stream, "[%d:%d] task %s my_idx %d idx %d rank %d -- skip (not my direct descendant)",
                            remote_deps->root, i, tmp, my_idx, idx, rank);
                }
                assert(!remote_dep_is_forwarded(es, remote_deps, rank));
                remote_dep_mark_forwarded(es, remote_deps, rank);
            }
        }
    }
    remote_dep_complete_and_cleanup(&remote_deps, (keeper ? 1 : 0));
    return 0;
}

parsec_remote_dep_context_t parsec_remote_dep_context;
int parsec_remote_dep_inited = 0;

/* THIS FUNCTION MUST NOT BE CALLED WHILE REMOTE DEP IS ON.
 * NOT THREAD SAFE (AND SHOULD NOT BE) */
void remote_deps_allocation_init(int np, int max_output_deps)
{
    /* First, if we have already allocated the list but it is now too tight,
     * lets redo it at the right size */
    if( parsec_remote_dep_inited &&
        (max_output_deps > (int)parsec_remote_dep_context.max_dep_count) ) {
        remote_deps_allocation_fini();
    }

    if( 0 == parsec_remote_dep_inited ) {
        /* compute the maximum size of the dependencies array */
        int rankbits_size = sizeof(uint32_t) * remote_dep_rank_bits_length_for(np);
        parsec_remote_deps_t fake_rdep;

        parsec_remote_dep_context.max_dep_count = max_output_deps;
        parsec_remote_dep_context.max_nodes_number = np;
        parsec_remote_dep_context.elem_size =
            /* sizeof(parsec_remote_deps_t+outputs+padding) */
            ((intptr_t)&fake_rdep.output[parsec_remote_dep_context.max_dep_count])-(intptr_t)&fake_rdep +
            /* One rankbits fw array per output param */
            parsec_remote_dep_context.max_dep_count * rankbits_size +
            /* One extra rankbit to track the delivery of Activates */
            rankbits_size;
        PARSEC_OBJ_CONSTRUCT(&parsec_remote_dep_context.freelist, parsec_lifo_t);
        PARSEC_VALGRIND_CREATE_MEMPOOL(&parsec_remote_dep_context.freelist, 0, 1);
        parsec_remote_dep_inited = 1;
    }

    assert( (int)parsec_remote_dep_context.max_dep_count >= max_output_deps );
    assert( (int)parsec_remote_dep_context.max_nodes_number >= np );
}


void remote_deps_allocation_fini(void)
{
    if(1 == parsec_remote_dep_inited) {
        parsec_remote_deps_t* rdeps;
        while(NULL != (rdeps = (parsec_remote_deps_t*) parsec_lifo_pop(&parsec_remote_dep_context.freelist))) {
            free(rdeps);
        }
        PARSEC_OBJ_DESTRUCT(&parsec_remote_dep_context.freelist);
        PARSEC_VALGRIND_DESTROY_MEMPOOL(&parsec_remote_dep_context.freelist);
    }
    parsec_remote_dep_inited = 0;
}

/* Bind the communication thread on an unused core if possible */
int remote_dep_bind_thread(parsec_context_t* context)
{
#if defined(PARSEC_HAVE_HWLOC) && defined(PARSEC_HAVE_HWLOC_BITMAP)
    char *str = NULL;
    if( context->comm_th_core >= 0 ) {
        /* Bind to the specified core */
        if(parsec_bindthread(context->comm_th_core, -1) == context->comm_th_core) {

            /* Check if this core is not used by a computation thread */
            if( hwloc_bitmap_isset(context->cpuset_free_mask, context->comm_th_core) ) {
                /* The thread enjoys an exclusive core. Force disable comm_yield. */
                parsec_debug_verbose(4, parsec_comm_output_stream, "Communication thread bound to physical core %d (without yield back-off)",  context->comm_th_core);
                comm_yield = 0;
            } else {
                /* The thread shares the core. Let comm_yield as user-set. */
                parsec_debug_verbose(4, parsec_comm_output_stream, "Communication thread is bound to core %d (with%s yield back-off); This core is also hosting a compute execution unit", context->comm_th_core, comm_yield? "": "out");
            }
        } else {
            /* There is no guarantee the thread doesn't share the core. Let comm_yield as user-set. */
            parsec_warning("Request to bind the communication thread on core %d failed.", context->comm_th_core);
        }
    } else {
        /* bind the communication thread to any available core (which means described by the
         * binding scheme but not used by a computational thread), or if no such core exists
         * as a floating thread on all computational cores.
         */
        if( !hwloc_bitmap_iszero(context->cpuset_free_mask) ) {
            if( parsec_bindthread_mask(context->cpuset_free_mask) > -1 ) {
                hwloc_bitmap_asprintf(&str, context->cpuset_free_mask);
                /* The thread enjoys an exclusive core. Force disable comm_yield. */
                comm_yield = 0;
            }
        } else {
            if( parsec_bindthread_mask(context->cpuset_allowed_mask) > -1 ) {
                hwloc_bitmap_asprintf(&str, context->cpuset_allowed_mask);
                /* There is no guarantee the thread doesn't share the core. Let comm_yield as user-set. */
            }
        }
        parsec_debug_verbose(4, parsec_comm_output_stream,
                            "Communication thread bound on the cpu mask %s (with%s yield back-off)",
                            str? str: "NOT BOUND", (comm_yield ? "" : "out"));
        if(str) free(str);
    }
#else /* NO PARSEC_HAVE_HWLOC */
    /* If we don't have hwloc, try to bind the thread on the core #nbcore as the
     * default strategy distributes the computation threads from core 0 to nbcore-1 */
    int p, nb_total_comp_threads = 0;
    for(p = 0; p < context->nb_vp; p++) {
        nb_total_comp_threads += context->virtual_processes[p]->nb_cores;
    }
    int boundto = parsec_bindthread(nb_total_comp_threads, -1);
    if (boundto != nb_total_comp_threads) {
        parsec_debug_verbose(4, parsec_comm_output_stream, "Communication thread floats");
    } else {
        parsec_debug_verbose(4, parsec_comm_output_stream, "Communication thread bound to physical core %d", boundto);
        /* The thread (presumably) enjoys an exclusive core. Force disable comm_yield. */
        comm_yield = 0;
    }
#endif /* NO PARSEC_HAVE_HWLOC */
    return 0;
}

#endif /* DISTRIBUTED */
