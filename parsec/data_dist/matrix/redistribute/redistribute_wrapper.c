/*
 * Copyright (c) 2017-2023 The University of Tennessee and The University
 *                         of Tennessee Research Foundation.  All rights
 *                         reserved.
 */
#include "redistribute_internal.h"
#include "redistribute.h"
#include "redistribute_reshuffle.h"

/**
 * @brief New function for redistribute
 *
 * @param [in] dcY: the data, already distributed and allocated
 * @param [out] dcT: the data, redistributed and allocated
 * @param [in] size_row: row size to be redistributed
 * @param [in] size_col: column size to be redistributed
 * @param [in] disi_Y: row displacement in dcY
 * @param [in] disj_Y: column displacement in dcY
 * @param [in] disi_T: row displacement in dcT
 * @param [in] disj_T: column displacement in dcT
 * @return the parsec object to schedule.
 */
parsec_taskpool_t*
parsec_redistribute_New(parsec_tiled_matrix_t *dcY,
                        parsec_tiled_matrix_t *dcT,
                        parsec_matrix_extent_t size_row, parsec_matrix_extent_t size_col,
                        parsec_matrix_extent_t disi_Y, parsec_matrix_extent_t disj_Y,
                        parsec_matrix_extent_t disi_T, parsec_matrix_extent_t disj_T)
{
    parsec_taskpool_t* redistribute_taskpool;
    int num_cols;

    if( size_row < 1 || size_col < 1 ) {
        if( 0 == dcY->super.myrank )
            parsec_warning("ERROR: Submatrix size should be bigger than 1\n");
        return NULL;
    }

    if( disi_Y < 0 || disj_Y < 0 ||
        disi_T < 0 || disj_T < 0 ) {
        if( 0 == dcY->super.myrank )
            parsec_warning("ERROR: Submatrix displacement should not be negative\n");
        return NULL;
    }

    if( ((int64_t)disi_Y + size_row > (int64_t)dcY->lmt*dcY->mb) ||
        ((int64_t)disj_Y + size_col > (int64_t)dcY->lnt*dcY->nb) ){
        if( 0 == dcY->super.myrank )
            parsec_warning("ERROR: Submatrix exceed SOURCE size\n");
        return NULL;
    }

    if( ((int64_t)disi_T + size_row > (int64_t)dcT->lmt*dcT->mb)
        || ((int64_t)disj_T + size_col > (int64_t)dcT->lnt*dcT->nb) ){
        if( 0 == dcY->super.myrank )
            parsec_warning("ERROR: Submatrix exceed TARGET size\n");
        return NULL;
    }

    if( !redistribute_region_is_stored(dcY, size_row, size_col, disi_Y, disj_Y) ) {
        if( 0 == dcY->super.myrank )
            parsec_warning("ERROR: Submatrix references unstored SOURCE tiles\n");
        return NULL;
    }

    if( !redistribute_region_is_stored(dcT, size_row, size_col, disi_T, disj_T) ) {
        if( 0 == dcY->super.myrank )
            parsec_warning("ERROR: Submatrix references unstored TARGET tiles\n");
        return NULL;
    }

    /* Check distribution, and determine batch size: num_col */
    num_cols = redistribute_pair_num_cols(dcY, dcT, size_col);
    if( num_cols <= 0 ) {
        parsec_warning("This version of data redistribution only supports parsec_matrix_block_cyclic_type, parsec_matrix_sym_block_cyclic_type, parsec_matrix_tabular_type, and parsec_matrix_sbc_type");
        return NULL;
    }

    /* Optimized version: tile sizes of source and target ar the same,
     * displacements in both source and target are at the start of tiles */
    if( (dcY->mb == dcT->mb) && (dcY->nb == dcT->nb) && (disi_Y % dcY->mb == 0)
        && (disj_Y % dcY->nb == 0) && (disi_T % dcT->mb == 0) && (disj_T % dcT->nb == 0) ) {
        parsec_redistribute_reshuffle_taskpool_t* taskpool = NULL;

        taskpool = parsec_redistribute_reshuffle_new(dcY, dcT, size_row, size_col, disi_Y, disj_Y, disi_T, disj_T);
        taskpool->_g_num_col = num_cols;
        redistribute_taskpool = (parsec_taskpool_t*)taskpool;

        /* Calculate NT, need to update !!! */
        parsec_index_t n_T_START = (parsec_index_t)(disj_T / dcT->nb);
        parsec_index_t n_T_END = (parsec_index_t)((size_col+disj_T-1) / dcT->nb);
        taskpool->_g_NT = (n_T_END-n_T_START)/taskpool->_g_num_col;

        parsec_matrix_adt_define_rect(&taskpool->arenas_datatypes[PARSEC_redistribute_reshuffle_DEFAULT_ADT_IDX],
                         MY_TYPE, dcY->mb, dcY->nb, dcY->mb);
        /* General version */
    } else {
        parsec_redistribute_taskpool_t* taskpool = NULL;
        /* R will be used for padding tiles like in AMR,
         * here for a normal redistribution problem, R is set to 0.
         */
        int R = 0;

        taskpool = parsec_redistribute_new(dcY, dcT, size_row, size_col, disi_Y, disj_Y, disi_T, disj_T, R);
        taskpool->_g_num_col = num_cols;
        redistribute_taskpool = (parsec_taskpool_t*)taskpool;

        /* Calculate NT, need to update !!! */
        parsec_index_t n_T_START = (parsec_index_t)(disj_T / (dcT->nb-2*R));
        parsec_index_t n_T_END = (parsec_index_t)((size_col+disj_T-1) / (dcT->nb-2*R));
        taskpool->_g_NT = (n_T_END-n_T_START)/taskpool->_g_num_col;

        parsec_matrix_adt_define_square(&taskpool->arenas_datatypes[PARSEC_redistribute_DEFAULT_ADT_IDX],
                         MY_TYPE, 1);

        int Y_LDA = dcY->storage == PARSEC_MATRIX_LAPACK ? dcY->llm : dcY->mb;
        int T_LDA = dcT->storage == PARSEC_MATRIX_LAPACK ? dcT->llm : dcT->mb;

        parsec_matrix_adt_define_rect(&taskpool->arenas_datatypes[PARSEC_redistribute_TARGET_ADT_IDX],
                         MY_TYPE, dcT->mb, dcT->nb, T_LDA);

        parsec_matrix_adt_define_rect(&taskpool->arenas_datatypes[PARSEC_redistribute_INNER_ADT_IDX],
                         MY_TYPE, dcY->mb-2*R, dcY->nb-2*R, Y_LDA);
    }

    return redistribute_taskpool;
}

/**
 * @param [inout] the parsec object to destroy
 */
static void
__parsec_redistribute_destructor(parsec_redistribute_taskpool_t *redistribute_taskpool)
{
    /* Optimized version: tile sizes of source and target ar the same,
     * displacements in both source and target are at the start of tiles */
    if( (redistribute_taskpool->_g_descY->mb == redistribute_taskpool->_g_descT->mb)
        && (redistribute_taskpool->_g_descY->nb == redistribute_taskpool->_g_descT->nb)
        && (redistribute_taskpool->_g_disi_Y % redistribute_taskpool->_g_descY->mb == 0)
        && (redistribute_taskpool->_g_disj_Y % redistribute_taskpool->_g_descY->nb == 0)
        && (redistribute_taskpool->_g_disi_T % redistribute_taskpool->_g_descT->mb == 0)
        && (redistribute_taskpool->_g_disj_T % redistribute_taskpool->_g_descT->nb == 0) )
    {
        parsec_redistribute_reshuffle_taskpool_t *redistribute_reshuffle_taskpool = (parsec_redistribute_reshuffle_taskpool_t *)redistribute_taskpool;
        parsec_matrix_arena_datatype_destruct_free_type(&redistribute_reshuffle_taskpool->arenas_datatypes[PARSEC_redistribute_reshuffle_DEFAULT_ADT_IDX]);
    } else {
        parsec_matrix_arena_datatype_destruct_free_type(&redistribute_taskpool->arenas_datatypes[PARSEC_redistribute_DEFAULT_ADT_IDX]);
        parsec_matrix_arena_datatype_destruct_free_type(&redistribute_taskpool->arenas_datatypes[PARSEC_redistribute_TARGET_ADT_IDX]);
        // parsec_matrix_arena_datatype_destruct_free_type(&redistribute_taskpool->arenas_datatypes[PARSEC_redistribute_SOURCE_ADT_IDX]);
        parsec_matrix_arena_datatype_destruct_free_type(&redistribute_taskpool->arenas_datatypes[PARSEC_redistribute_INNER_ADT_IDX]);
    }
}

PARSEC_OBJ_CLASS_INSTANCE(parsec_redistribute_taskpool_t, parsec_taskpool_t,
                          NULL, __parsec_redistribute_destructor);
PARSEC_OBJ_CLASS_INSTANCE(parsec_redistribute_reshuffle_taskpool_t, parsec_taskpool_t,
                          NULL, __parsec_redistribute_destructor);

/**
 * @brief Redistribute dcY to dcT in PTG
 *
 * @param [in] dcY: source distribution, already distributed and allocated
 * @param [out] dcT: target distribution, redistributed and allocated
 * @param [in] size_row: row size to be redistributed
 * @param [in] size_col: column size to be redistributed
 * @param [in] disi_Y: row displacement in dcY
 * @param [in] disj_Y: column displacement in dcY
 * @param [in] disi_T: row displacement in dcT
 * @param [in] disj_T: column displacement in dcT
 */
int parsec_redistribute(parsec_context_t *parsec,
                        parsec_tiled_matrix_t *dcY,
                        parsec_tiled_matrix_t *dcT,
                        parsec_matrix_extent_t size_row, parsec_matrix_extent_t size_col,
                        parsec_matrix_extent_t disi_Y, parsec_matrix_extent_t disj_Y,
                        parsec_matrix_extent_t disi_T, parsec_matrix_extent_t disj_T)
{
    parsec_taskpool_t *parsec_redistribute_ptg = NULL;

    parsec_redistribute_ptg = parsec_redistribute_New(
                              dcY, dcT, size_row, size_col, disi_Y,
                              disj_Y, disi_T, disj_T);

    if( NULL != parsec_redistribute_ptg ){
        parsec_context_add_taskpool(parsec, parsec_redistribute_ptg);
        parsec_context_start(parsec);
        parsec_context_wait(parsec);
        parsec_taskpool_free(parsec_redistribute_ptg);
        return PARSEC_SUCCESS;
    }

    return PARSEC_ERR_NOT_SUPPORTED;
}
