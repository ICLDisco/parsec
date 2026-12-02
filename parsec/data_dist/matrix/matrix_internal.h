/*
 * Copyright (c) 2009-2022 The University of Tennessee and The University
 *                         of Tennessee Research Foundation.  All rights
 *                         reserved.
 */
#ifndef __MATRIX_INTERNAL_H__
#define __MATRIX_INTERNAL_H__

#include "parsec/runtime.h"
#include "parsec/data.h"
#include "parsec/data_dist/matrix/sym_two_dim_rectangle_cyclic.h"

BEGIN_C_DECLS

/**
 * The key of the tile at global tile coordinates (M, N) of the tiled matrix
 * DC, the (i, j) offset of a submatrix already applied: its position
 * N * lmt + M in the whole matrix. With PARSEC_64BIT_INDICES the key is
 * computed in 64 bits. Without it, the expression is the one the collections
 * have always used, evaluated in the caller's own types (unsigned int in
 * data_key, int in the data_of functions), so a matrix of 2^31 tiles or more
 * gets wrong keys.
 */
#if defined(PARSEC_64BIT_INDICES)
#define PARSEC_TILED_MATRIX_TILE_KEY(DC, M, N)                         \
    ((parsec_data_key_t)(N) * (parsec_data_key_t)(DC)->lmt + (parsec_data_key_t)(M))
#else
#define PARSEC_TILED_MATRIX_TILE_KEY(DC, M, N) (((N) * (DC)->lmt) + (M))
#endif  /* defined(PARSEC_64BIT_INDICES) */

#include <limits.h>
#include "parsec/utils/debug.h"

/**
 * X / B for a submatrix offset X (an extent) and a tile size B: the tile
 * that holds element X, a parsec_index_t. The collections divide the
 * offsets (i, j) in every rank_of, vpid_of, data_of and data_key call. With
 * PARSEC_64BIT_INDICES the offsets are 64-bit, and the division is done in
 * 32 bits when X fits (PARSEC_INDEX_DIV). Without the option this is X / B.
 */
#define PARSEC_TILED_MATRIX_TILE_OF(X, B) PARSEC_INDEX_DIV((X), (B))

/**
 * The leading dimension of LAPACK storage is kept in an int (BLAS takes an
 * int), even with 64-bit extents: abort with a clear message when VALUE, the
 * WHAT of a matrix, does not fit.
 */
static inline void parsec_tiled_matrix_check_int(const char *what, int64_t value)
{
    if( (value > INT_MAX) || (value < INT_MIN) ) {
        parsec_fatal("Tiled matrix: %s is %" PRId64 ", which does not fit in an int", what, value);
    }
}

/**
 * Abort when COUNT, the number of tiles a collection stores on this rank,
 * does not fit in nb_local_tiles: an int, or an int64_t with
 * PARSEC_64BIT_INDICES, which holds any count.
 */
static inline void parsec_tiled_matrix_check_local_tiles(int64_t count)
{
#if defined(PARSEC_64BIT_INDICES)
    (void)count;
#else
    parsec_tiled_matrix_check_int("the number of local tiles", count);
#endif  /* defined(PARSEC_64BIT_INDICES) */
}

/* Also use in *band* structure */
void parsec_matrix_block_cyclic_key2coords(parsec_data_collection_t *desc,
                                           parsec_data_key_t key, parsec_index_t *m, parsec_index_t *n);

/**
 * The body of a *_of_key call of a collection whose data have two indices:
 * KEY2COORDS turns KEY into the indices, then the typed call IDXFN (with
 * PARSEC_64BIT_INDICES) or the variadic call VARFN (without) is made.
 */
#if defined(PARSEC_64BIT_INDICES)
#define PARSEC_DC_CALL_OF_KEY(KEY2COORDS, IDXFN, VARFN, DESC, KEY)        \
    do {                                                                \
        parsec_index_t idx_[2];                                         \
        KEY2COORDS((DESC), (KEY), &idx_[0], &idx_[1]);                  \
        return IDXFN((DESC), 2, idx_);                                  \
    } while(0)
#else
#define PARSEC_DC_CALL_OF_KEY(KEY2COORDS, IDXFN, VARFN, DESC, KEY)        \
    do {                                                                \
        int m_, n_;                                                     \
        KEY2COORDS((DESC), (KEY), &m_, &n_);                            \
        return VARFN((DESC), m_, n_);                                   \
    } while(0)
#endif  /* defined(PARSEC_64BIT_INDICES) */

#if defined(PARSEC_64BIT_INDICES)
/**
 * With PARSEC_64BIT_INDICES the typed calls of a collection hold its logic,
 * and its variadic calls read their int indices and call the typed ones:
 * PARSEC_DC_VARIADIC_FROM_IDX(name, return type, typed call, number of
 * indices) defines such a variadic call.
 */
#define PARSEC_DC_VARIADIC_FROM_IDX(NAME, RET, IDXFN, NB)                    \
    static RET NAME(parsec_data_collection_t *dc_, ...)                     \
    {                                                                       \
        parsec_index_t idx_[NB];                                            \
        va_list ap_;                                                        \
        va_start(ap_, dc_);                                                 \
        for( int i_ = 0; i_ < (NB); i_++ ) idx_[i_] = va_arg(ap_, int);     \
        va_end(ap_);                                                        \
        return IDXFN(dc_, (NB), idx_);                                      \
    }
#endif  /* defined(PARSEC_64BIT_INDICES) */


size_t parsec_matrix_sym_block_cyclic_coord2pos(
    parsec_matrix_sym_block_cyclic_t *dc,
    parsec_index_t m,
    parsec_index_t n);


END_C_DECLS

#endif /* __MATRIX_INTERNAL_H__*/
