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
 * N * lmt + M in the whole matrix. With PARSEC_TILED_MATRIX_64BIT the key is
 * computed in 64 bits. Without it, the expression is the one the collections
 * have always used, evaluated in the caller's own types (unsigned int in
 * data_key, int in the data_of functions), so a matrix of 2^31 tiles or more
 * gets wrong keys.
 */
#if defined(PARSEC_TILED_MATRIX_64BIT)
#define PARSEC_TILED_MATRIX_TILE_KEY(DC, M, N)                         \
    ((parsec_data_key_t)(N) * (parsec_data_key_t)(DC)->lmt + (parsec_data_key_t)(M))
#else
#define PARSEC_TILED_MATRIX_TILE_KEY(DC, M, N) (((N) * (DC)->lmt) + (M))
#endif  /* defined(PARSEC_TILED_MATRIX_64BIT) */

#include <limits.h>
#include "parsec/utils/debug.h"

/**
 * Tile counts and the leading dimension of LAPACK storage are kept in an
 * int, even with 64-bit extents: abort with a clear message when VALUE, the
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
 * PARSEC_TILED_MATRIX_64BIT, which holds any count.
 */
static inline void parsec_tiled_matrix_check_local_tiles(int64_t count)
{
#if defined(PARSEC_TILED_MATRIX_64BIT)
    (void)count;
#else
    parsec_tiled_matrix_check_int("the number of local tiles", count);
#endif  /* defined(PARSEC_TILED_MATRIX_64BIT) */
}

/* Also use in *band* structure */
void parsec_matrix_block_cyclic_key2coords(parsec_data_collection_t *desc,
                                           parsec_data_key_t key, int *m, int *n);


size_t parsec_matrix_sym_block_cyclic_coord2pos(
    parsec_matrix_sym_block_cyclic_t *dc,
    int m,
    int n);


END_C_DECLS

#endif /* __MATRIX_INTERNAL_H__*/
