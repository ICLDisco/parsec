/*
 * Copyright (c) 2026      NVIDIA Corporation.  All rights reserved.
 */
/**
 * @file
 *
 * Local communication engine MCA component declaration.
 *
 * This component serves a process that has nobody to talk to: a build without
 * MPI, where a taskpool still needs to describe a copy as two different
 * layouts and to move data from one to the other. It implements the datatype
 * module and the in-process entry points of the communication engine
 * (reshape, pack, unpack, active message tags). Everything that needs a peer
 * (sending an active message, one-sided put and get) fails cleanly instead of
 * being left empty.
 */
#ifndef PARSEC_COMM_LOCAL_H_HAS_BEEN_INCLUDED
#define PARSEC_COMM_LOCAL_H_HAS_BEEN_INCLUDED

#include "parsec/mca/comm/comm.h"
#include "parsec/datatype_module.h"

BEGIN_C_DECLS

/**
 * MCA component descriptor for the local communication engine.
 */
PARSEC_DECLSPEC extern const parsec_comm_base_component_t parsec_comm_local_component;

/**
 * Datatype backend installed together with the local communication engine.
 */
PARSEC_DECLSPEC extern const parsec_datatype_module_t parsec_comm_local_datatype_module;

/**
 * Constructor used by the static MCA component table.
 */
PARSEC_DECLSPEC mca_base_component_t *comm_local_static_component(void);

/**
 * Initialize the local communication engine for this context.
 */
parsec_comm_engine_t *comm_local_init(parsec_context_t *context);

/**
 * A run of contiguous bytes of a datatype, at a byte displacement from the
 * start of one element.
 */
typedef struct parsec_comm_local_segment_s {
    ptrdiff_t displacement;
    size_t    length;
} parsec_comm_local_segment_t;

/**
 * How a datatype lays out its bytes: the segments of one element, in the order
 * their bytes are packed, and how far apart consecutive elements are.
 *
 * A view of a predefined type points at storage of its own, so a view must not
 * be copied once it has been filled.
 */
typedef struct parsec_comm_local_layout_s {
    const parsec_comm_local_segment_t *segments;
    int                                nb_segments;
    int                                size;         /**< bytes of data in one element */
    ptrdiff_t                          lower_bound;
    ptrdiff_t                          extent;       /**< distance between two elements */
    int                                alignment;    /**< bytes the most restrictive member needs, 0 if no data */
    int                                resized;      /**< bounds were set by hand, not computed from the data */
    parsec_comm_local_segment_t        single;       /**< backs the segment of a predefined type */
} parsec_comm_local_layout_t;

/**
 * Describe the layout of a datatype of this backend.
 *
 * @return PARSEC_SUCCESS, or PARSEC_ERR_BAD_PARAM if the handle is not a datatype
 *         this backend created or predefines.
 */
int comm_local_datatype_layout(parsec_datatype_backend_t type,
                               parsec_comm_local_layout_t *layout);

END_C_DECLS

#endif  /* PARSEC_COMM_LOCAL_H_HAS_BEEN_INCLUDED */
