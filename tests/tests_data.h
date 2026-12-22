/*
 * Copyright (c) 2021-2023 The University of Tennessee and The University
 *                         of Tennessee Research Foundation.  All rights
 *                         reserved.
 */
#if !defined(_TESTS_DATA_H_)
#define _TESTS_DATA_H_

#include "parsec/runtime.h"
#include "parsec/data_dist/matrix/two_dim_rectangle_cyclic.h"

/* These tests allocate whole local tiles, including padding at the edges. */
static inline size_t test_tile_storage_bytes(const parsec_matrix_block_cyclic_t *matrix)
{
    return (size_t)matrix->super.nb_local_tiles * (size_t)matrix->super.bsiz *
           (size_t)parsec_datadist_getsizeoftype(matrix->super.mtype);
}

/* The allocating helper registers the local storage; free_data unregisters it. */
parsec_tiled_matrix_t *create_and_distribute_data(int rank, int world, int nb, int nt);
parsec_tiled_matrix_t *create_and_distribute_empty_data(int rank, int world, int nb, int nt);
void free_data(parsec_tiled_matrix_t *d);

#endif
