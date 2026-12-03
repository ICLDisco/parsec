/*
 * Copyright (c) 2026      NVIDIA Corporation.  All rights reserved.
 */
#ifndef PARSEC_TESTS_DSL_PTG_AUTO_RECEIVE_H
#define PARSEC_TESTS_DSL_PTG_AUTO_RECEIVE_H

#include "parsec/remote_dep.h"

/**
 * Receive the data in a buffer of the size of what comes in (the AUTO arena), as elements of
 * layout when it is a whole number of them, as bytes (int8) when it is not: the shapes of these
 * tests want the data whatever its size. What they leave out the runtime works out from what comes
 * in: the count, and for no layout at all the bytes.
 */
static inline void auto_receive(parsec_dep_type_spec_t *side, const parsec_dep_context_t *dep_ctx,
                                parsec_datatype_t layout)
{
    int esize = 0;

    parsec_dep_type_set_arena(side, PARSEC_ARENA_AUTO);
    if( (0 != dep_ctx->incoming_bytes) &&
        ((PARSEC_SUCCESS != parsec_type_size(layout, &esize)) || (esize <= 0) ||
         (0 != (dep_ctx->incoming_bytes % (size_t)esize))) ) {
        parsec_dep_type_set_datatype(side, parsec_datatype_int8_t);
    } else {
        parsec_dep_type_set_datatype(side, layout);
    }
}

#endif  /* PARSEC_TESTS_DSL_PTG_AUTO_RECEIVE_H */
