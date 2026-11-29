/*
 * Copyright (c) 2009-2022 The University of Tennessee and The University
 *                         of Tennessee Research Foundation.  All rights
 *                         reserved.
 */
#ifndef __TWODTD_H__
#define __TWODTD_H__

#include "parsec/data_internal.h"
#include "parsec/data_dist/matrix/matrix.h"

BEGIN_C_DECLS

/*******************************************************************
 * distributed data structure and basic functionalities
 *******************************************************************/

/* With PARSEC_TILED_MATRIX_64BIT, the table can hold more than INT_MAX tiles,
 * and a rank more than INT_MAX of them. */
typedef struct parsec_two_dim_td_table_elem_s {
    uint32_t             rank;
    int32_t              vpid;
#if defined(PARSEC_TILED_MATRIX_64BIT)
    parsec_matrix_tile_count_t pos;
#else
    int32_t              pos;
#endif  /* defined(PARSEC_TILED_MATRIX_64BIT) */
    void                *data;
} parsec_two_dim_td_table_elem_t;

typedef struct parsec_two_dim_td_table_s {
    parsec_matrix_tile_count_t nbelem;
    parsec_two_dim_td_table_elem_t elems[1]; /**< Elements of table are arranged column major. */
} parsec_two_dim_td_table_t;

/* The extent arguments of parsec_matrix_tabular_init */
#if defined(PARSEC_TILED_MATRIX_64BIT)
typedef parsec_matrix_extent_t parsec_matrix_tabular_extent_t;
#else
typedef unsigned int parsec_matrix_tabular_extent_t;
#endif  /* defined(PARSEC_TILED_MATRIX_64BIT) */

/* structure equivalent to PLASMA_desc, but for distributed matrix data
 */
typedef struct parsec_matrix_tabular_s {
    parsec_tiled_matrix_t super;
    int user_table;
    parsec_two_dim_td_table_t *tiles_table;
} parsec_matrix_tabular_t;

/**
 * Initialize the description of a tabular arbitrary distribution
 * @param dc matrix description structure, already allocated, that will be initialize
 * @param nodes number of nodes
 * @param myrank rank of the local node (as of mpi rank)
 * @param mb number of row in a tile
 * @param nb number of column in a tile
 * @param lm number of rows of the entire matrix
 * @param ln number of column of the entire matrix
 * @param i starting row index for the computation on a submatrix
 * @param j starting column index for the computation on a submatrix
 * @param m number of rows of the entire submatrix
 * @param n number of columns of the entire submatrix
 * @param table associative table to assign tiles to all ranks. Can be NULL.
 *        In that case, you need to call set_table or set_random_table before
 *        using that descriptor.
 */
void parsec_matrix_tabular_init(parsec_matrix_tabular_t * dc,
                          parsec_matrix_type_t mtype,
                          unsigned int nodes, unsigned int myrank,
                          unsigned int mb, unsigned int nb,
                          parsec_matrix_tabular_extent_t lm, parsec_matrix_tabular_extent_t ln,
                          parsec_matrix_tabular_extent_t i,  parsec_matrix_tabular_extent_t j,
                          parsec_matrix_tabular_extent_t m,  parsec_matrix_tabular_extent_t n,
                          parsec_two_dim_td_table_t *table );

void parsec_matrix_tabular_destroy(parsec_matrix_tabular_t *tdc);
void parsec_matrix_tabular_set_table(parsec_matrix_tabular_t *dc, parsec_two_dim_td_table_t *table);
void parsec_matrix_tabular_set_user_table(parsec_matrix_tabular_t *dc, parsec_two_dim_td_table_t *table);
void parsec_matrix_tabular_set_random_table(parsec_matrix_tabular_t *dc, unsigned int seed);
void parsec_matrix_tabular_clone_table_structure(parsec_matrix_tabular_t *Src, parsec_matrix_tabular_t *Dst);

/* include deprecated symbols */
#include "parsec/data_dist/matrix/deprecated/two_dim_tabular.h"

END_C_DECLS

#endif /* __TWODTD_H__ */
