/*
 * Copyright (c) 2017-2022 The University of Tennessee and The University
 *                         of Tennessee Research Foundation.  All rights
 *                         reserved.
 */
#include "parsec.h"
#include "parsec/data_dist/matrix/two_dim_rectangle_cyclic.h"
#include "parsec/data_dist/matrix/sym_two_dim_rectangle_cyclic.h"
#include "parsec/data_dist/matrix/two_dim_tabular.h"
#include "parsec/data_dist/matrix/sbc.h"
#include "parsec/data_dist/matrix/matrix.h"
#include "parsec/datatype.h"
#include "parsec/arena.h"
#include <stdio.h>
#include <math.h>
#include <string.h>

#if defined(PARSEC_HAVE_MPI)
#include <mpi.h>
#endif

/** @brief Define datatype, should be the same as dc source */
#define DTYPE           double
#define MY_TYPE parsec_datatype_double_t

/** @brief Macro, defined copy submatrix of S (Source) to submatrix of D (Destination).
 *  The offsets are computed in size_t: with LAPACK storage the leading
 *  dimension is the local row count, so (j * lda) can pass 2^31. */
#define MOVE_SUBMATRIX(m, n, S, S_i, S_j, S_lda, D, D_i, D_j, D_lda)      \
    do {                                                                  \
        for(int j = 0; j < n; j++) {                                      \
            memcpy((void *)&D[(size_t)((D_j)+j)*(size_t)(D_lda)+(size_t)(D_i)], (void *)&S[(size_t)((S_j)+j)*(size_t)(S_lda)+(size_t)(S_i)], (size_t)(m)*sizeof(DTYPE));     \
        }                                                                 \
    } while(0)

#define MOVE_SUBMATRIX_SEND(m, n, S, S_i, S_j, S_lda, D, D_i, D_j, D_lda) \
    do {                                                                  \
        if( m == S_lda && m == D_lda ) {                                  \
            memcpy((void *)&D[(size_t)(D_j)*(size_t)(D_lda)+(size_t)(D_i)], (void *)&S[(size_t)(S_j)*(size_t)(S_lda)+(size_t)(S_i)], (size_t)(m)*(size_t)(n)*sizeof(DTYPE));     \
        } else {                                                          \
            for(int j = 0; j < n; j++)                                    \
                memcpy((void *)&D[(size_t)((D_j)+j)*(size_t)(D_lda)+(size_t)(D_i)], (void *)&S[(size_t)((S_j)+j)*(size_t)(S_lda)+(size_t)(S_i)], (size_t)(m)*sizeof(DTYPE)); \
        }                                                                 \
    } while(0)

#define MOVE_SUBMATRIX_RECEIVE(m, n, S, S_i, S_j, S_lda, D, D_i, D_j, D_lda) \
    do {                                                                     \
        if( m == S_lda && m == D_lda ) {                                     \
            memcpy((void *)&D[(size_t)(D_j)*(size_t)(D_lda)+(size_t)(D_i)], (void *)&S[(size_t)(S_j)*(size_t)(S_lda)+(size_t)(S_i)], (size_t)(m)*(size_t)(n)*sizeof(DTYPE));     \
        } else {                                                             \
            for(int j = 0; j < n; j++)                                       \
                memcpy((void *)&D[(size_t)((D_j)+j)*(size_t)(D_lda)+(size_t)(D_i)], (void *)&S[(size_t)((S_j)+j)*(size_t)(S_lda)+(size_t)(S_i)], (size_t)(m)*sizeof(DTYPE)); \
        }                                                                    \
    } while(0)

/**
 * @brief Get size
 *
 * @param [in] index: tile index
 * @param [in] index_start: tile index start
 * @param [in] index_end: tile index end
 * @param [in] mb: tile size
 * @param [in] size: total size of submatrix
 * @param [in] dis: displacement
 * @return size in different case
 */
static inline int
getsize(const parsec_index_t index, const parsec_index_t index_start, const parsec_index_t index_end,
        const int mb, const parsec_matrix_extent_t size, const int dis)
{
    /* size is the whole submatrix, the result a part of one tile */
    if( index_start == index_end )
        return (int)size;
    if( index == index_start )
        return mb - dis;
    if( index == index_end )
        return (int)(size + dis - (parsec_matrix_extent_t)(index_end-index_start) * mb);

    return mb;
}

static inline int
redistribute_distribution_num_cols(parsec_tiled_matrix_t *dc, parsec_matrix_extent_t size_col)
{
    if( dc->dtype & parsec_matrix_tabular_type ) {
        /* the tile columns of the submatrix (size_col >= 1), in 64 bits:
         * there can be more than INT_MAX */
        int64_t tile_cols = ((int64_t)size_col + dc->nb - 1) / dc->nb;
        return (tile_cols <= (int64_t)dc->super.nodes) ? (int)tile_cols : (int)dc->super.nodes;
    }
    if( dc->dtype & parsec_matrix_block_cyclic_type ) {
        parsec_matrix_block_cyclic_t *bc = (parsec_matrix_block_cyclic_t *)dc;
        return bc->grid.cols * bc->grid.kcols;
    }
    if( dc->dtype & parsec_matrix_sym_block_cyclic_type ) {
        parsec_matrix_sym_block_cyclic_t *sym =
            (parsec_matrix_sym_block_cyclic_t *)dc;
        return sym->grid.cols * sym->grid.kcols;
    }
    if( dc->dtype & parsec_matrix_sbc_type ) {
        parsec_matrix_sbc_t *sbc = (parsec_matrix_sbc_t *)dc;
        return sbc->r;
    }

    return -1;
}

static inline int
redistribute_pair_num_cols(parsec_tiled_matrix_t *dcY,
                           parsec_tiled_matrix_t *dcT,
                           parsec_matrix_extent_t size_col)
{
    int num_col_Y = redistribute_distribution_num_cols(dcY, size_col);
    int num_col_T = redistribute_distribution_num_cols(dcT, size_col);

    if( (num_col_Y <= 0) || (num_col_T <= 0) ) {
        return -1;
    }

    if( (dcY->dtype & parsec_matrix_tabular_type) &&
        (dcT->dtype & parsec_matrix_tabular_type) ) {
        return num_col_Y;
    }
    if( dcY->dtype & parsec_matrix_tabular_type ) {
        return num_col_T;
    }
    if( dcT->dtype & parsec_matrix_tabular_type ) {
        return num_col_Y;
    }

    return (num_col_Y >= num_col_T) ? num_col_Y : num_col_T;
}

static inline int
redistribute_region_is_stored(parsec_tiled_matrix_t *dc,
                              parsec_matrix_extent_t size_row, parsec_matrix_extent_t size_col,
                              parsec_matrix_extent_t disi, parsec_matrix_extent_t disj)
{
    parsec_matrix_uplo_t uplo;
    parsec_index_t m_offset, n_offset;
    parsec_index_t m_start, m_end, n_start, n_end;

    if( dc->dtype & parsec_matrix_sbc_type ) {
        uplo = ((parsec_matrix_sbc_t *)dc)->uplo;
    } else if( dc->dtype & parsec_matrix_sym_block_cyclic_type ) {
        uplo = ((parsec_matrix_sym_block_cyclic_t *)dc)->uplo;
    } else {
        return 1;
    }

    /* The displacements are relative to the descriptor's (i, j) origin, but
     * rank_of decides whether a tile is stored from its global position.
     * Shift by the same tile offset rank_of adds, so both agree. */
    m_offset = dc->i / dc->mb;
    n_offset = dc->j / dc->nb;

    m_start = m_offset + (parsec_index_t)(disi / dc->mb);
    m_end = m_offset + (parsec_index_t)(((int64_t)disi + size_row - 1) / dc->mb);
    n_start = n_offset + (parsec_index_t)(disj / dc->nb);
    n_end = n_offset + (parsec_index_t)(((int64_t)disj + size_col - 1) / dc->nb);

    if( PARSEC_MATRIX_LOWER == uplo ) {
        return m_start >= n_end;
    }
    if( PARSEC_MATRIX_UPPER == uplo ) {
        return n_start >= m_end;
    }

    return 0;
}

/**
 * @brief CORE function, used in parsec_redistribute_dtd
 *
 * @details
 * Copy data for Y to T
 *
 * @param [out] T: data, already distributed and allocated
 * @param [in] Y: data, already distributed and allocated
 * @param [in] mb_Y: row tile size
 * @param [in] nb_Y: column tile size
 * @param [in] m_Y: row tile index
 * @param [in] n_Y: column tile index
 * @param [in] m_Y_start: row tile index start
 * @param [in] m_Y_end: row tile index end
 * @param [in] n_Y_start: column tile index start
 * @param [in] n_Y_end: column tile index end
 * @param [in] i_start: row start index of submatrix
 * @param [in] i_end: row end index of submatrix
 * @param [in] j_start: column start index of submatrix
 * @param [in] j_end: column end index of submatrix
 * @param [in] mb_T_inner: row size, not including ghost region
 * @param [in] R: radius of ghost region
 * @param [in] i_start_T: row displacement in T
 * @param [in] j_start_T: column displacement in T
 */
void CORE_redistribute_dtd(DTYPE* T, DTYPE* Y, int mb_Y, int nb_Y, parsec_index_t m_Y, parsec_index_t n_Y,
                           parsec_index_t m_Y_start, parsec_index_t m_Y_end, parsec_index_t n_Y_start, parsec_index_t n_Y_end,
                           int i_start, int i_end, int j_start, int j_end, int mb_T_inner,
                           int size_row, int size_col, int R, int i_start_T, int j_start_T);

/**
 * @brief Copy from Y to T
 *
 * @param [out] T: target
 * @param [in] Y: source
 * @param [in] mb: row size to be copied
 * @param [in] nb: column size to be copied
 * @param [in] T_LDA: LDA of T
 * @param [in] Y_LDA: LDA of Y
 */
static inline void
CORE_redistribute_reshuffle_copy(DTYPE *T, DTYPE *Y, const int mb,
                                 const int nb, const int T_LDA, const int Y_LDA)
{
    MOVE_SUBMATRIX(mb, nb, Y, 0, 0, Y_LDA, T, 0, 0, T_LDA);
}
