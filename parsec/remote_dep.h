/*
 * Copyright (c) 2009-2023 The University of Tennessee and The University
 *                         of Tennessee Research Foundation.  All rights
 *                         reserved.
 * Copyright (c) 2023-2026 NVIDIA Corporation.  All rights reserved.
 */
#ifndef __USE_PARSEC_REMOTE_DEP_H__
#define __USE_PARSEC_REMOTE_DEP_H__

/** @addtogroup parsec_internal_communication
 *  @{
 */


#define PARSEC_REMOTE_DEP_USE_THREADS

#include "parsec/bindthread.h"
#include "parsec/class/dequeue.h"
#include "parsec/class/lifo.h"
#include "parsec/parsec_description_structures.h"
#include "parsec/parsec_internal.h"
#include "parsec/parsec_comm_engine.h"
#include "parsec/scheduling.h"
#include "parsec/parsec_internal.h"

typedef struct dep_cmd_item_s dep_cmd_item_t;
typedef union dep_cmd_u dep_cmd_t;

typedef unsigned long remote_dep_datakey_t;

#define PARSEC_ACTION_DEPS_MASK                  0x00FFFFFF
#define PARSEC_ACTION_RELEASE_LOCAL_DEPS         0x01000000
#define PARSEC_ACTION_RELEASE_LOCAL_REFS         0x02000000
#define PARSEC_ACTION_GET_REPO_ENTRY             0x04000000
#define PARSEC_ACTION_RESHAPE_ON_RELEASE         0x08000000
#define PARSEC_ACTION_SEND_INIT_REMOTE_DEPS      0x10000000
#define PARSEC_ACTION_SEND_REMOTE_DEPS           0x20000000
#define PARSEC_ACTION_RECV_INIT_REMOTE_DEPS      0x40000000
#define PARSEC_ACTION_RESHAPE_REMOTE_ON_RELEASE  0x80000000
#define PARSEC_ACTION_RELEASE_REMOTE_DEPS        (PARSEC_ACTION_SEND_INIT_REMOTE_DEPS | PARSEC_ACTION_SEND_REMOTE_DEPS)

/**
 * Destination sets of a collective, appended to an activation message (see
 * bcast_mask below). Each starts with a word holding the number of destinations,
 * flagged with REMOTE_DEP_BCAST_SET_LIST if what follows is that many
 * root-relative ranks in increasing order, or else a bitmask of
 * remote_dep_rank_bits_length() words, whichever is shorter.
 *
 * An activation is never larger than a short message (the header, the sizes of
 * the data, and RDEP_MSG_SHORT_LIMIT bytes for what follows), because a
 * transport only guarantees that a message of up to its eager limit is sent
 * without waiting for the receiver, and the sends of the activations block. The
 * destination sets share the bytes of the short message with the data of the
 * outputs, and have priority over them. A broadcast to more destinations than
 * what fits in REMOTE_DEP_BCAST_SET_WINDOW is split by its root into several,
 * each to a distinct group of destinations, see remote_dep_bcast_group_size().
 * The window is not smaller than what is needed for the smallest groups (two
 * destinations) of all the outputs of an activation.
 */
#define REMOTE_DEP_BCAST_SET_WORDS 2048
#define REMOTE_DEP_BCAST_SET_LIST  (1U << 31)
#define REMOTE_DEP_BCAST_SET_WINDOW \
    ((RDEP_MSG_SHORT_LIMIT) > (3 * MAX_PARAM_COUNT * sizeof(uint32_t)) ? \
     (RDEP_MSG_SHORT_LIMIT) : (3 * MAX_PARAM_COUNT * sizeof(uint32_t)))

typedef struct remote_dep_wire_activate_s {
    remote_dep_datakey_t deps;         /**< a pointer to the dep structure on the source */
    remote_dep_datakey_t output_mask;  /**< the mask of the output dependencies satisfied by this activation message */
    uint32_t             taskpool_id;
    uint16_t             task_class_id;
    uint16_t             length;
    uint32_t             root;
    uint32_t             bcast_mask;   /**< outputs of a collective, for which the destination set is
                                        *   appended to this message. Every destination of such an output
                                        *   receives the same set, unmodified at every hop, finds its own
                                        *   position in it, and from there the peers it has to forward
                                        *   to. */
    parsec_assignment_t  locals[MAX_LOCAL_COUNT];
} remote_dep_wire_activate_t;

/**
 * A DTD task class has a single local, the task id, so the other slots of
 * remote_dep_wire_activate_t.locals are free on the wire. They carry the
 * version of the data copy each output flow sends: slot 1+k holds the version
 * of the copy sent for output (flow) k, and the receiver gives the copy it
 * receives that version instead of restarting at zero. A flow that does not
 * fit in the slots is read back as unknown (see remote_dep_msg_version_get),
 * and the receiver then behaves as if the version did not travel. Only the
 * slots of the outputs that send data are written, and only those are read.
 */
#define REMOTE_DEP_VERSION_UNKNOWN 0xFFFFFFFFU

static inline uint32_t
remote_dep_msg_version_get(const remote_dep_wire_activate_t *msg, int k)
{
    if( (k < 0) || ((k + 1) >= MAX_LOCAL_COUNT) ) return REMOTE_DEP_VERSION_UNKNOWN;
    return (uint32_t)msg->locals[1 + k].value;
}

static inline void
remote_dep_msg_version_set(remote_dep_wire_activate_t *msg, int k, uint32_t version)
{
    if( (k < 0) || ((k + 1) >= MAX_LOCAL_COUNT) ) return;
    msg->locals[1 + k].value = (int)version;
}

typedef struct remote_dep_wire_get_s {
    remote_dep_datakey_t       source_deps;
    remote_dep_datakey_t       remote_callback_data;
    remote_dep_datakey_t       output_mask;
    uintptr_t                  callback_fn;
    parsec_ce_mem_reg_handle_t remote_memory_handle;
} remote_dep_wire_get_t;

/**
 * A memory layout: count elements of datatype, starting displ bytes after the
 * pointer of the data copy.
 */
typedef struct parsec_dep_layout_s {
    parsec_datatype_t          datatype;
    uint64_t                   count;
    int64_t                    displ;
} parsec_dep_layout_t;

/**
 * The reshape of a data copy for a successor: the copy is read with from and
 * the reshaped one, allocated from arena, is written with to.
 */
struct parsec_dep_type_description_s {
    struct parsec_arena_s     *arena;
    parsec_dep_layout_t        from;
    parsec_dep_layout_t        to;
};

/**
 * The data of a dependency on the wire. The dependency declares layout: where
 * the data is received (in a buffer allocated from arena), or, on the rank that
 * produced it, what is sent. forward is what this rank sends on, which is not
 * set by the dependency but by the runtime: it is layout, until a receive
 * shows that less arrived than declared, and then it is what arrived.
 */
struct parsec_dep_wire_description_s {
    struct parsec_arena_s     *arena;
    parsec_dep_layout_t        layout;
    parsec_dep_layout_t        forward;
};

/**
 * This structure holds the key information for any data movement. It contains the arena
 * where the data is allocated from, or will be allocated from. It also contains the
 * pointer to the buffer involved in the communication (or NULL if the data will be
 * allocated before the reception). Finally, it contains the triplet allowing a correct send
 * or receive operation: the memory layout, the number of repetitions and the displacement
 * from the data pointer where the operation will start. If the memory layout is NULL the
 * one attached to the arena must be used instead.
 */
struct parsec_dep_data_description_s {
    struct parsec_data_copy_s *data;
    struct parsec_dep_type_description_s local;
    struct parsec_dep_wire_description_s wire;

    /* Input of get_datatype(), which does not change it: the size, in bytes,
     * of the data crossing the dependency, as the sender packs it (0 when
     * unknown). It is what the properties of the dependency see as
     * dep_ctx->incoming_bytes, for every successor of the same data.
     */
    size_t incoming_bytes;

    /* Keeping the datacopy future on the parsec description enables
     * the reusing the same future to all successor instances that are
     * doing the same reshape.
     */
    parsec_datacopy_future_t      *data_future;

    /* If we can extract a preferred location for the incoming data set it
     * here, otherwise the memory for the incoming data will be allocated
     * on the main memory (device 0). It is -1 when one of the successors that
     * will read the data can only do so in main memory, which no other
     * successor may then override.
     */
    int32_t preferred_device;
#ifdef PARSEC_RESHAPE_BEFORE_SEND_TO_REMOTE
    /* Keeping current repo & key to be able to consume when
     * the "remote" successors (aka the communication engine)
     * have done the reshaping before packing for sending
     * the data to the remote.
     */
    struct data_repo_s            *repo;
    parsec_key_t                   repo_key;
#endif
};

#define PARSEC_AVOID_RESHAPE_AFTER_RECEPTION 0x0F
struct parsec_reshape_promise_description_s {
    struct parsec_data_copy_s            *data;         /* Data in consumed by reshape promise */
    struct parsec_dep_type_description_s *local;        /* Description to performed reshape */
#ifdef PARSEC_RESHAPE_BEFORE_SEND_TO_REMOTE
    uint32_t                              remote_send_guard; /* Use to prevent multiple remotes setting up
                                                              * the same reshape promise (workaround comm engine) */
#endif
    uint32_t                              remote_recv_guard; /* Use to prevent re-reshaping after reception */
};

/* Callback to do a local reshaping of a datacopy */
void parsec_local_reshape_cb(parsec_base_future_t *future, ... );
/* assumed: void **in_data, parsec_execution_stream_t *es, parsec_task_t *task */

/**
 * Move the data of @p src into @p dst (a host copy) through the layouts of
 * @p layout, with the communication engine. Data held only by a device cannot
 * be read by the engine: this is fatal (see the definition).
 */
int parsec_reshape_copy(struct parsec_execution_stream_s *es,
                        struct parsec_data_copy_s *dst, struct parsec_data_copy_s *src,
                        const struct parsec_dep_type_description_s *layout);

struct remote_dep_output_param_s {
    /** Never change this structure without understanding the
     *   "subtle" relation with remote_deps_allocation_init in
     *  remote_dep.c
     */
    parsec_list_item_t                    super;
    parsec_remote_deps_t                 *parent;
    struct parsec_dep_data_description_s  data;        /**< The data propagated by this message. */
    uint32_t                             deps_mask;   /**< A bitmask of all the output dependencies
                                                       propagated by this message. The bitmask uses
                                                       dependencies indexes not flow indexes. */
    int32_t                              priority;    /**< the priority of the message */
    uint32_t                             count_bits;  /**< The number of participants */
    uint32_t*                            rank_bits;   /**< The array of bits representing the propagation path */
    struct parsec_data_s                *merge_held;  /**< The tile this message holds for a merged
                                                       taskpool until it is sent, or NULL */
};

struct parsec_remote_deps_s {
    parsec_list_item_t               super;
    parsec_lifo_t                   *origin;        /**< The memory arena where the data pointer is coming from */
    struct parsec_taskpool_s        *taskpool;      /**< parsec taskpool generating this data transfer */
    int32_t                          pending_ack;   /**< Number of releases before completion */
    int32_t                          from;          /**< From whom we received the control */
    int32_t                          root;          /**< The root of the control message */
    uint32_t                         incoming_mask; /**< track all incoming actions (receives) */
    uint32_t                         outgoing_mask; /**< track all outgoing actions (send) */
    uint32_t                         pinned_mask;   /**< outputs holding a reader on their copy; a pin can be refused */
    uint32_t                         dtd_reader_mask; /**< outputs on which a DTD forwarder retained a DTD reader (the root of a broadcast retains none) */
    remote_dep_wire_activate_t       msg;           /**< A copy of the message control */
    void                            *eager_msg;     /**< A pointer to the eager buffer if this is an eager msg, otherwise NULL */
    int32_t                          max_priority;
    int32_t                          priority;
    uint32_t                        *remote_dep_fw_mask;  /**< list of peers already notified about
                                                           * the control sequence (only used for control messages) */
    struct data_repo_entry_s        *repo_entry;
    struct remote_dep_output_param_s output[1];
};
/* { item .. remote_dep_fw_mask (points to fw_mask_bitfield),
 *   output[0] .. output[max_deps < MAX_PARAM_COUNT],
 *   (max_dep_count x (np+31)/32 uint32_t) rank_bits
 *   ((np+31)/32 x uint32_t) fw_mask_bitfield } */

/* This int can take the following values:
 * - negative: no communication engine has been enabled
 * - 0: the communication engine is not turned on
 * - positive: the meaning is defined by the communication engine.
 */
extern int parsec_communication_engine_up;
extern int parsec_comm_output_stream;
extern int parsec_comm_verbose;
extern parsec_execution_stream_t parsec_comm_es;


/**
 * The number of elements of arena that hold what a layout receives
 * (displ, then count elements of datatype). An arena counts in elements of
 * its own size, while the layout counts in elements of its datatype: the two
 * only agree when the datatype spans exactly one arena element. A tile arena
 * holds a short receive in one element, an arena of small elements holds it
 * in as many as it takes.
 *
 * A byte stream does not count elements of a datatype: the packed fallback
 * (remote_dep_wire_join) receives count bytes of PARSEC_DATATYPE_PACKED, and the
 * eager path unpacks a payload that is not a whole number of receive elements
 * as int8. Allocating count arena elements for those would cost elem_size times
 * the payload (gigabytes for a short payload into a tile), so their count is
 * converted into arena elements. Byte streams are recognized by their handle,
 * not by asking the datatype backend for their size: a 1-byte type with a larger
 * extent (a resized or strided byte) spans more than one byte per element, and
 * without MPI there is no PACKED type at all (PARSEC_DATATYPE_PACKED is
 * PARSEC_DATATYPE_NULL, which no size query accepts, and which is not a byte stream).
 */
PARSEC_DECLSPEC size_t parsec_dep_type_arena_count(const struct parsec_arena_s *arena, const parsec_dep_layout_t *layout);

/**
 * The count of elements of datatype that the incoming data of a dependency holds, from its size in
 * the context of the dependency, measured as the sender packs them. A receive that does not say
 * how many it expects gets this count (parsec_dep_wire_receive). The size must be a whole number
 * of elements of the datatype, and not 0: otherwise the receive aborts, with what that names the
 * dependency.
 */
/**
 * A receive with AUTO at a negative displacement would put the data before the buffer it is
 * received in: abort, with what that names the dependency.
 */
PARSEC_DECLSPEC void parsec_dep_refuse_auto_displ(const char *what, int64_t displ);

PARSEC_DECLSPEC uint64_t parsec_dep_receive_count(const parsec_dep_context_t *dep_ctx, parsec_datatype_t datatype,
                                                  const char *what);

/**
 * What a dependency says about the memory of one side of the data, and which
 * of it: the fields in the set mask are the ones the dependency initialized,
 * the others are left to the runtime defaults (parsec_dep_default_t).
 */
typedef enum {
    PARSEC_DEP_TYPE_ARENA    = 1 << 0,
    PARSEC_DEP_TYPE_DATATYPE = 1 << 1,
    PARSEC_DEP_TYPE_COUNT    = 1 << 2,
    PARSEC_DEP_TYPE_DISPL    = 1 << 3
} parsec_dep_type_field_t;

typedef struct parsec_dep_type_spec_s {
    uint32_t               set;       /**< mask of parsec_dep_type_field_t */
    struct parsec_arena_s *arena;
    parsec_datatype_t      datatype;
    uint64_t               count;
    int64_t                displ;
} parsec_dep_type_spec_t;

/**
 * The two sides of a dependency: where the data is (the buffer that is sent or
 * received, or the tile of a data collection), and what the task is handed (or
 * hands over). They differ when the dependency reshapes the data.
 */
typedef struct parsec_dep_spec_s {
    parsec_dep_type_spec_t data;
    parsec_dep_type_spec_t task;
} parsec_dep_spec_t;

/**
 * Setters for the shape of a dependency ([shape = %{ ... %}]): each
 * stores a field of one side of the spec and marks it as set.
 */
static inline void parsec_dep_type_set_arena(parsec_dep_type_spec_t *side, struct parsec_arena_s *arena)
{
    side->arena = arena;
    side->set |= PARSEC_DEP_TYPE_ARENA;
}

static inline void parsec_dep_type_set_datatype(parsec_dep_type_spec_t *side, parsec_datatype_t datatype)
{
    side->datatype = datatype;
    side->set |= PARSEC_DEP_TYPE_DATATYPE;
}

static inline void parsec_dep_type_set_count(parsec_dep_type_spec_t *side, uint64_t count)
{
    side->count = count;
    side->set |= PARSEC_DEP_TYPE_COUNT;
}

static inline void parsec_dep_type_set_displ(parsec_dep_type_spec_t *side, int64_t displ)
{
    side->displ = displ;
    side->set |= PARSEC_DEP_TYPE_DISPL;
}

/**
 * The arena of an arena datatype (the PARSEC_<jdf>_<NAME>_ADT of a JDF) and the
 * datatype it was registered with: the arena and the datatype of the old
 * [type = NAME].
 */
static inline void parsec_dep_type_set_adt(parsec_dep_type_spec_t *side, const struct parsec_arena_datatype_s *adt)
{
    parsec_dep_type_set_arena(side, adt->arena);
    parsec_dep_type_set_datatype(side, adt->opaque_dtt);
}

/**
 * What a field the dependency did not set becomes.
 *  - NONE: no datatype, a count of 1, no displacement. A side that is not
 *    reshaped.
 *  - COPY: the datatype of the data copy (none without a copy), a count of 1.
 *  - COPY_ALL: as COPY, but a dependency that sets neither the count nor the
 *    displacement forwards what the copy holds, so that a copy received with
 *    AUTO is sent whole: such a copy holds its data as (span - displacement it
 *    was received at) / extent elements of its datatype, starting at that
 *    displacement. Any other copy gets a count of 1 and a displacement of 0.
 *    It only applies when the datatype comes from the copy: a count next to a
 *    datatype of its own is taken as it is.
 *
 * The count and the displacement are not defaulted independently. A dependency
 * that sets a count, 1 included, describes the layout it sends: that count is
 * sent as written, from the displacement it sets or, if it sets none, from 0,
 * the start of the copy. The displacement a copy was received at is private
 * to the receive (the task may have written around the data, and the sender of
 * the forward does not see it in the dependency): a forward that wants to start
 * anywhere else than at the start of the copy has to say so with a displacement.
 */
typedef enum {
    PARSEC_DEP_DEFAULT_NONE,
    PARSEC_DEP_DEFAULT_COPY,
    PARSEC_DEP_DEFAULT_COPY_ALL
} parsec_dep_default_t;

/*
 * The three functions below are inline, and always so: the generated code
 * calls them for every output dependency with a constant mask and policy,
 * which the compiler folds away only when it sees their bodies. As a call
 * into the library each costs about twice as much, on a path that runs once
 * per output dependency of every task. The consequence is that this logic is
 * compiled into the generated code, so it changes with a regeneration.
 */

/* The side of a dependency, complete: what it set, and the default of what it did not */
static inline void parsec_dep_type_complete(const parsec_dep_type_spec_t *spec, parsec_dep_default_t policy,
                                            const parsec_data_copy_t *copy,
                                            parsec_datatype_t *datatype, uint64_t *count, int64_t *displ)
    __parsec_attribute_always_inline__;

static inline void parsec_dep_type_complete(const parsec_dep_type_spec_t *spec, parsec_dep_default_t policy,
                                            const parsec_data_copy_t *copy,
                                            parsec_datatype_t *datatype, uint64_t *count, int64_t *displ)
{
    int datatype_from_copy = 0;
    int64_t received_displ = 0;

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
    } else {
        *count = 1;
        if( datatype_from_copy && (PARSEC_DEP_DEFAULT_COPY_ALL == policy) &&
            (NULL != copy) && (NULL != copy->original) && copy->original->auto_sized ) {
            /* Not from the arena chunk of a copy: a GPU copy keeps its zone allocator
             * there, and the host copy that came from the AUTO arena may be gone, or
             * rebuilt from another arena, by the time a GPU task forwards the data. */
            ptrdiff_t lb = 0, extent = 0;
            /* span covers the displacement the data was received at, followed by the data:
             * what arrived is the rest. */
            const size_t arrived = (copy->original->span > copy->original->auto_displ) ?
                                   (copy->original->span - copy->original->auto_displ) : 0;
            if( (PARSEC_SUCCESS == parsec_type_extent(copy->dtt, &lb, &extent)) && (extent > 0) &&
                (arrived > (size_t)extent) ) {
                *count = arrived / (size_t)extent;
            }
            /* ...and, the count being derived from what arrived, it is sent from where it
             * arrived, unless the dependency sets a displacement. This is not extended to
             * a dependency that sets a count: that one has described its layout, and a
             * displacement it does not set is 0. */
            received_displ = (int64_t)copy->original->auto_displ;
        }
    }

    *displ = (spec->set & PARSEC_DEP_TYPE_DISPL) ? spec->displ : received_displ;
}

/**
 * Store the reshape a dependency asks for: from is the layout the copy is read
 * with, to the layout the reshaped copy is written with, and the arena is the
 * one of to (none when it did not set one). Each side completes what it did
 * not set with its default, from its copy. The same side may be given for both.
 */
static inline void parsec_dep_type_apply(parsec_dep_type_description_t *description,
                                         const parsec_dep_type_spec_t *from, parsec_dep_default_t from_default,
                                         const parsec_data_copy_t *from_copy,
                                         const parsec_dep_type_spec_t *to, parsec_dep_default_t to_default,
                                         const parsec_data_copy_t *to_copy)
    __parsec_attribute_always_inline__;

static inline void parsec_dep_type_apply(parsec_dep_type_description_t *description,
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

/**
 * Store what a dependency says of the data on the wire: the layout and the
 * arena it declares, completed with the default for what it did not set, from
 * the copy. What is forwarded starts as the layout.
 *
 * The receive of an input from another task (parsec_dep_wire_receive) has its own
 * defaults, from the data that comes in.
 */
static inline void parsec_dep_wire_apply(parsec_dep_wire_description_t *wire,
                                         const parsec_dep_type_spec_t *spec, parsec_dep_default_t policy,
                                         const parsec_data_copy_t *copy)
    __parsec_attribute_always_inline__;

static inline void parsec_dep_wire_apply(parsec_dep_wire_description_t *wire,
                                         const parsec_dep_type_spec_t *spec, parsec_dep_default_t policy,
                                         const parsec_data_copy_t *copy)
{
    wire->arena = (spec->set & PARSEC_DEP_TYPE_ARENA) ? spec->arena : NULL;
    parsec_dep_type_complete(spec, policy, copy,
                             &wire->layout.datatype, &wire->layout.count, &wire->layout.displ);
    wire->forward = wire->layout;
}

/**
 * Store what an input dependency from another task receives. What the shape did not set is
 * left to the runtime, which knows what comes in (dep_ctx):
 *  - the arena is the DEFAULT arena of the taskpool (default_adt). It is PARSEC_ARENA_AUTO only
 *    when the shape says so: the buffer then holds what arrives and no more;
 *  - the datatype is the one of default_adt (the bytes, as int8, in an AUTO arena: no datatype
 *    when nothing arrives);
 *  - the count is the number of elements of that datatype that arrive (parsec_dep_receive_count),
 *    1 when the sender did not say what arrives, 0 (a control) in an AUTO arena when nothing arrives;
 *  - the displacement is 0.
 * what names the dependency, for the receive that cannot work out its count.
 */
static inline void parsec_dep_wire_receive(parsec_dep_wire_description_t *wire,
                                           const parsec_dep_type_spec_t *spec,
                                           const struct parsec_arena_datatype_s *default_adt,
                                           const parsec_dep_context_t *dep_ctx, const char *what)
    __parsec_attribute_always_inline__;

static inline void parsec_dep_wire_receive(parsec_dep_wire_description_t *wire,
                                           const parsec_dep_type_spec_t *spec,
                                           const struct parsec_arena_datatype_s *default_adt,
                                           const parsec_dep_context_t *dep_ctx, const char *what)
{
    const int is_auto = (spec->set & PARSEC_DEP_TYPE_ARENA) && (PARSEC_ARENA_AUTO == spec->arena);

    wire->arena = (spec->set & PARSEC_DEP_TYPE_ARENA) ? spec->arena : default_adt->arena;

    if( spec->set & PARSEC_DEP_TYPE_DATATYPE ) {
        wire->layout.datatype = spec->datatype;
    } else if( is_auto ) {
        wire->layout.datatype = (0 == dep_ctx->incoming_bytes) ? PARSEC_DATATYPE_NULL : parsec_datatype_int8_t;
    } else {
        wire->layout.datatype = default_adt->opaque_dtt;
    }

    if( spec->set & PARSEC_DEP_TYPE_COUNT ) {
        wire->layout.count = spec->count;
    } else if( 0 == dep_ctx->incoming_bytes ) {
        wire->layout.count = is_auto ? 0 : 1;
    } else {
        wire->layout.count = parsec_dep_receive_count(dep_ctx, wire->layout.datatype, what);
    }

    wire->layout.displ = (spec->set & PARSEC_DEP_TYPE_DISPL) ? spec->displ : 0;
    if( PARSEC_UNLIKELY(is_auto && (wire->layout.displ < 0)) ) {
        parsec_dep_refuse_auto_displ(what, wire->layout.displ);
    }
    wire->forward = wire->layout;
}
extern int parsec_param_comm_thread_multiple;

/**
 * What the runtime counts about the data it receives from other processes,
 * whatever the DSL: every received version of a data goes in the memory of its
 * data collection (in place, which only DTD does, and only for the owner) or in
 * a new copy. The counts are for the process, since it started.
 */
typedef enum parsec_remote_dep_statistic_e {
    PARSEC_REMOTE_DEP_STAT_RECV_IN_PLACE = 0,  /**< received in the memory of the data collection */
    PARSEC_REMOTE_DEP_STAT_RECV_COPIED,        /**< received in a new copy */
    PARSEC_REMOTE_DEP_STAT_COUNT
} parsec_remote_dep_statistic_t;

PARSEC_DECLSPEC void parsec_remote_dep_count_statistic(parsec_remote_dep_statistic_t which);
PARSEC_DECLSPEC void parsec_remote_dep_get_statistics(uint64_t stats[PARSEC_REMOTE_DEP_STAT_COUNT]);
/** Print the statistics of the remote dependencies of this process */
PARSEC_DECLSPEC void parsec_remote_dep_print_statistics(parsec_context_t* context);

/* Generated PTG completions collect only the writes that could not finish
 * inline. The last one resumes the producer to release its successors. */
typedef struct parsec_ptg_writebacks_s parsec_ptg_writebacks_t;
PARSEC_DECLSPEC void parsec_ptg_writeback(parsec_execution_stream_t *es, parsec_task_t *producer,
                                          parsec_data_copy_t *dst, parsec_data_copy_t *src,
                                          const parsec_dep_type_description_t *layout,
                                          parsec_ptg_writebacks_t **pending);
PARSEC_DECLSPEC void parsec_ptg_writebacks_submitted(parsec_execution_stream_t *es,
                                                     parsec_ptg_writebacks_t *pending);

/* A typed write into an existing host tile. Keep the common prefix with
 * memcpy_reshape below: a fresh reshape uses the same copy command. */
typedef struct {
    parsec_taskpool_t             *taskpool;
    parsec_data_copy_t            *source;
    parsec_data_copy_t            *destination;
    parsec_dep_type_description_t layout;
    parsec_task_t                 *resume;
    uint32_t                      minimum_version;
    parsec_ptg_writebacks_t       *ptg_writes;
} parsec_writeback_t;

/* Called only where the communication engine may be used. A partial write
 * to a stale host tile defers the merge until the GPU has refreshed it. */
int parsec_reshape_writeback(parsec_execution_stream_t *es, const parsec_writeback_t *writeback);

void parsec_remote_dep_memcpy(parsec_execution_stream_t* es,
                              parsec_taskpool_t* tp,
                              parsec_data_copy_t *dst,
                              parsec_data_copy_t *src,
                              parsec_dep_data_description_t* data);

#ifdef DISTRIBUTED

typedef struct {
    parsec_lifo_t freelist;
    uint32_t     max_dep_count;
    uint32_t     max_nodes_number;
    uint32_t     elem_size;
} parsec_remote_dep_context_t;

extern parsec_remote_dep_context_t parsec_remote_dep_context;

parsec_remote_deps_t* remote_deps_allocate( parsec_lifo_t* lifo );

#define PARSEC_ALLOCATE_REMOTE_DEPS_IF_NULL(REMOTE_DEPS, TASK, COUNT) \
    if( NULL == (REMOTE_DEPS) ) { /* only once per function */                 \
        (REMOTE_DEPS) = (parsec_remote_deps_t*)remote_deps_allocate(&parsec_remote_dep_context.freelist); \
    }

int remote_dep_dequeue_on(parsec_context_t* context);
int remote_dep_dequeue_off(parsec_context_t* context);

int remote_dep_dequeue_new_taskpool(parsec_taskpool_t* tp);
int remote_dep_dequeue_nothread_progress(parsec_execution_stream_t* es, int cycles);

/* This returns the deps to the freelist, no use counter */
void remote_deps_free(parsec_remote_deps_t* deps);


int parsec_remote_dep_init(parsec_context_t* context);
int parsec_remote_dep_fini(parsec_context_t* context);
static inline int parsec_remote_dep_on(parsec_context_t* context)
{
    return remote_dep_dequeue_on(context);
}

static inline int parsec_remote_dep_off(parsec_context_t* context)
{
    return remote_dep_dequeue_off(context);
}


/* Poll for remote completion of tasks that would enable some work locally */
static inline int parsec_remote_dep_progress(parsec_execution_stream_t* es)
{
    return remote_dep_dequeue_nothread_progress(es, 1);
}

/* Inform the communication engine from the creation of new taskpools */
static inline int parsec_remote_dep_new_taskpool(parsec_taskpool_t* tp)
{
    return remote_dep_dequeue_new_taskpool(tp);
}

/* Send remote dependencies to target processes */
int parsec_remote_dep_activate(parsec_execution_stream_t* es,
                               const parsec_task_t* origin,
                               parsec_remote_deps_t* remote_deps,
                               uint32_t propagation_mask);

void parsec_remote_dep_enqueue_writeback(const parsec_writeback_t *writeback);

/* Publish the destination at or above minimum_version. A queued copy
 * resumes the optional task at prepare_output on a worker after publication.
 * An inline copy returns DONE. */
int parsec_remote_dep_memcpy_and_resume(parsec_execution_stream_t *es, parsec_taskpool_t *tp,
                                        parsec_data_copy_t *dst, parsec_data_copy_t *src,
                                        parsec_dep_data_description_t *data, parsec_task_t *task,
                                        uint32_t minimum_version);

/* This function adds a command in the command queue to activate
 * release_deps of dep we had to delay in DTD runs.
 */
int remote_dep_dequeue_delayed_dep_release(parsec_remote_deps_t *deps);

/* Reconfigure the remote_dep part of the communication engine */
int parsec_remote_dep_reconfigure(parsec_context_t* context);

#if defined(PARSEC_DIST_COLLECTIVES)
/* Propagate an activation order from the current node down the original tree */
int parsec_remote_dep_propagate(parsec_execution_stream_t* es,
                               const parsec_task_t* task,
                               parsec_remote_deps_t* deps);

/* True if the broadcast topology of the taskpool is a star: the root sends to
 * everybody and nobody forwards. */
int remote_dep_bcast_is_star(const parsec_taskpool_t *taskpool);

/* The largest number of destinations a broadcast of the given number of outputs
 * can have, before its root splits it. */
int remote_dep_bcast_group_size(int nb_outputs);
#endif

#else
#define parsec_remote_dep_init(ctx)            0
#define parsec_remote_dep_fini(ctx)            0
#define parsec_remote_dep_on(ctx)              0
#define parsec_remote_dep_off(ctx)             0
#define parsec_remote_dep_progress(ctx)        0
#define parsec_remote_dep_activate(ctx, o, r) -1
#define parsec_remote_dep_new_taskpool(ctx)    0
#endif /* DISTRIBUTED */

/**
 * Re-describe a transfer that will read @p to where it was going to read
 * @p from. @p layout is the one that describes what is read (the source side
 * of a local copy, or what a rank sends on). Both copies hold the same value,
 * so the layout carries over unchanged while they agree on a layout, and is
 * rebuilt from the substitute's own when they do not.
 */
PARSEC_DECLSPEC void parsec_dep_description_retarget(parsec_dep_layout_t *layout,
                                     const struct parsec_data_copy_s *from,
                                     const struct parsec_data_copy_s *to);

/* check if this data description represents a CTL dependency */
#define parsec_is_CTL_dep(PDEP_DATA_DESC)\
    ((NULL == (PDEP_DATA_DESC)->data) \
     && (PARSEC_DATATYPE_NULL == (PDEP_DATA_DESC)->wire.forward.datatype) \
     && (0 == (PDEP_DATA_DESC)->wire.forward.count))

/* set this data description to CTL dependency */
#define parsec_set_CTL_dep(PDEP_DATA_DESC)\
    { (PDEP_DATA_DESC)->data = NULL; (PDEP_DATA_DESC)->wire.forward.datatype = PARSEC_DATATYPE_NULL; (PDEP_DATA_DESC)->wire.forward.count=0; }


/** @} */

#define DEP_NB_CONCURRENT 3

extern int parsec_comm_gets_max;
extern int parsec_comm_gets;
extern int parsec_comm_puts_max;
extern int parsec_comm_puts;

/**
 * The order is important as it will be used to compute the index in the
 * pending array of messages.
 */
typedef enum dep_cmd_action_t {
    DEP_ACTIVATE      = -1,
    DEP_NEW_TASKPOOL  =  0,
    DEP_MEMCPY,
    DEP_MEMCPY_RESHAPE,
    DEP_RELEASE,
    DEP_DTD_DELAYED_RELEASE,
    DEP_PUT_DATA,
    DEP_GET_DATA,
    DEP_CTL,
    DEP_LAST  /* always the last element. it should not be used */
} dep_cmd_action_t;

union dep_cmd_u {
    struct {
        remote_dep_wire_get_t      task;
        int                        peer;
        parsec_ce_mem_reg_handle_t remote_memory_handle;
    } activate;
    struct {
        parsec_remote_deps_t  *deps;
    } release;
    struct {
        int enable;
    } ctl;
    struct {
        parsec_taskpool_t    *tp;
    } new_taskpool;
    parsec_writeback_t memcpy;
    struct {
        parsec_taskpool_t    *taskpool;
        parsec_data_copy_t   *source;
        parsec_data_copy_t   *destination;
        parsec_dep_type_description_t layout;
        parsec_task_t        *task;
        parsec_datacopy_future_t *future;
        parsec_reshape_promise_description_t *dt;
    } memcpy_reshape;

};

struct dep_cmd_item_s {
    parsec_list_item_t super;
    parsec_list_item_t pos_list;
    dep_cmd_action_t  action;
    int               priority;
    dep_cmd_t         cmd;
};

#define dep_cmd_prio (offsetof(dep_cmd_item_t, priority))
#define dep_cmd_pos_list (offsetof(dep_cmd_item_t, priority) - offsetof(dep_cmd_item_t, pos_list))
#define rdep_prio (offsetof(parsec_remote_deps_t, max_priority))

/**
 * Remote-dependency communication protocol entry points.  These functions are
 * implemented by the transport-neutral protocol layer and use the selected
 * parsec_comm_engine_t backend for network operations.
 */
void* remote_dep_dequeue_main(parsec_context_t* context);

int remote_dep_dequeue_init(parsec_context_t* context);
int remote_dep_dequeue_fini(parsec_context_t* context);

int remote_dep_dequeue_send(parsec_execution_stream_t* es, int rank,
                            parsec_remote_deps_t* deps);

int remote_dep_bind_thread(parsec_context_t* context);
int remote_dep_complete_and_cleanup(parsec_remote_deps_t** deps,
                                int ncompleted);

/* comm_yield mode: see valid values in the corresponding mca_register */
extern int comm_yield;
/* comm_yield_duration (ns) */
extern int comm_yield_ns;

/* make sure we don't leave before serving all data deps */
static inline void
remote_dep_inc_flying_messages(parsec_taskpool_t* handle)
{
    (void)parsec_taskpool_update_runtime_nbtask(handle, 1);
}

/* allow for termination when all deps have been served */
static inline void
remote_dep_dec_flying_messages(parsec_taskpool_t *handle)
{
    (void)parsec_taskpool_update_runtime_nbtask(handle, -1);
}

parsec_remote_deps_t* remote_deps_allocate( parsec_lifo_t* lifo );

void remote_deps_allocation_init(int np, int max_output_deps);
void remote_deps_allocation_fini(void);

typedef struct {
    int rank_src;  //  0
    int rank_dst;  //  4
    uint64_t tid;  //  8
    uint32_t tpid; // 16
    uint32_t tcid; // 20
    int msg_size;  // 24
    int dep;       // 28
} parsec_profile_remote_dep_comm_info_t; // 32 bytes

#ifdef PARSEC_PROF_TRACE
#define TAKE_TIME_WITH_INFO(PROF, KEY, I, k, src, dst, rdw, nbdtt, dtt) \
  do {                                                                  \
    if( parsec_profile_enabled ) {                                      \
        parsec_profile_remote_dep_comm_info_t __info;                    \
        parsec_taskpool_t *__tp = parsec_taskpool_lookup( (rdw).taskpool_id ); \
        const parsec_task_class_t *__tc = __tp->task_classes_array[(rdw).task_class_id ]; \
        __info.rank_src = (src);                                        \
        __info.rank_dst = (dst);                                        \
        __info.tpid = __tp->taskpool_id;                                \
        __info.tcid = (rdw).task_class_id;                              \
        __info.tid  = __tc->key_functions->key_hash(                    \
                             __tc->make_key(__tp, (rdw).locals), NULL); \
        parsec_ce.pack_size(&parsec_ce, nbdtt, dtt, &__info.msg_size);  \
        __info.dep = (k);                                               \
        PARSEC_PROFILING_TRACE((PROF), (KEY), (I),                      \
                               PROFILE_OBJECT_ID_NULL, &__info);        \
    }                                                                   \
  } while (0)

#define TAKE_TIME(PROF, KEY, I) PARSEC_PROFILING_TRACE((PROF), (KEY), (I), PROFILE_OBJECT_ID_NULL, NULL)

#else
#define TAKE_TIME_WITH_INFO(PROF, KEY, I, k, src, dst, rdw, nbdtt, dtt) do {} while(0)
#define TAKE_TIME(PROF, KEY, I) do {} while(0)
#endif  /* PARSEC_PROF_TRACE */

char*
remote_dep_cmd_to_string(const remote_dep_wire_activate_t* origin,
                         char* str,
                         size_t len);

extern int parsec_comm_gets_max;
extern int parsec_comm_gets;
extern int parsec_comm_puts_max;
extern int parsec_comm_puts;

/* Length, in uint32_t, of one root-relative rank set (output[].rank_bits) for np nodes. */
static inline uint32_t remote_dep_rank_bits_length_for(int np)
{
    return (uint32_t)((np + 31) / 32);
}

/* Same, for the number of nodes the remote dependencies were sized for. */
static inline uint32_t remote_dep_rank_bits_length(void)
{
#if defined(DISTRIBUTED)
    return remote_dep_rank_bits_length_for((int)parsec_remote_dep_context.max_nodes_number);
#else
    return 1;
#endif
}

static inline int remote_dep_popcount(uint32_t word)
{
    word = word - ((word >> 1) & 0x55555555u);
    word = (word & 0x33333333u) + ((word >> 2) & 0x33333333u);
    return (int)((((word + (word >> 4)) & 0x0F0F0F0Fu) * 0x01010101u) >> 24);
}

/* Position (starting at 1) of the given rank among the destinations of a
 * root-relative rank set, in the order the topologies see them. */
static inline int remote_dep_rank_position(const uint32_t *rank_bits, uint32_t bank, uint32_t bit)
{
    int position = remote_dep_popcount(rank_bits[bank] & (0xFFFFFFFFu >> (31 - bit)));

    for(uint32_t b = 0; b < bank; b++)
        position += remote_dep_popcount(rank_bits[b]);
    return position;
}

static inline void
remote_dep_rank_to_bit(int rank, uint32_t *bank, uint32_t *bit, int root)
{
#if defined(DISTRIBUTED)
    uint32_t nb_nodes = parsec_remote_dep_context.max_nodes_number;
    uint32_t _rank = (rank + nb_nodes - root) % nb_nodes;
    *bank = _rank / (8 * sizeof(uint32_t));
    *bit =  _rank % (8 * sizeof(uint32_t));
#else
    (void)rank; (void)root;
    *bank = 0;
    *bit = 0;
#endif
}

static inline void
remote_dep_bit_to_rank(int *rank, uint32_t bank, uint32_t bit, int root)
{
#if defined(DISTRIBUTED)
    int nb_nodes = parsec_remote_dep_context.max_nodes_number;
    uint32_t _rank = bank * (8 * sizeof(uint32_t)) + bit;
    *rank = (_rank + root) % nb_nodes;
#else
    (void)bank; (void)bit; (void)root;
    *rank = 0;
#endif
}

#endif /* __USE_PARSEC_REMOTE_DEP_H__ */
