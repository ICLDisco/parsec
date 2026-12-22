/*
 * Copyright (c) 2009-2023 The University of Tennessee and The University
 *                         of Tennessee Research Foundation.  All rights
 *                         reserved.
 */

#include "parsec/runtime.h"
#include "parsec/utils/debug.h"
#include "tests/tests_data.h"

parsec_tiled_matrix_t *create_and_distribute_data(int rank, int world, int mb, int mt)
{
    parsec_matrix_block_cyclic_t *m = (parsec_matrix_block_cyclic_t*)malloc(sizeof(parsec_matrix_block_cyclic_t));
    parsec_matrix_block_cyclic_init(m, PARSEC_MATRIX_COMPLEX_DOUBLE, PARSEC_MATRIX_TILE,
                              rank,
                              mb, 1,      /* Tile size */
                              mt*mb, 1,   /* Global matrix size (what is stored)*/
                              0, 0,       /* Staring point in the global matrix */
                              mt*mb, 1,   /* Submatrix size (the one concerned by the computation */
                              world, 1,
                              1, 1,       /* k-cyclicity */
                              0, 0);

    const size_t mat_bytes = test_tile_storage_bytes(m);
    /* malloc(0) can return a non-NULL pointer, but there is no registration to undo. */
    m->mat = (0 == mat_bytes) ? NULL : parsec_data_allocate(mat_bytes);
    int rc = parsec_data_collection_register_memory(&m->super.super, mat_bytes, PARSEC_DEVICES_ALL);
    PARSEC_CHECK_ERROR(rc, "parsec_data_collection_register_memory");

    return (parsec_tiled_matrix_t*)m;
}

parsec_tiled_matrix_t *create_and_distribute_empty_data(int rank, int world, int mb, int mt)
{
    parsec_matrix_block_cyclic_t *m = (parsec_matrix_block_cyclic_t*)malloc(sizeof(parsec_matrix_block_cyclic_t));
    parsec_matrix_block_cyclic_init(m, PARSEC_MATRIX_COMPLEX_DOUBLE, PARSEC_MATRIX_TILE,
                              rank,
                              mb, 1,      /* Tile size */
                              mt*mb, 1,   /* Global matrix size (what is stored)*/
                              0, 0,       /* Staring point in the global matrix */
                              mt*mb, 1,   /* Submatrix size (the one concerned by the computation */
                              world, 1,
                              1, 1,       /* k-cyclicity */
                              0, 0);

    return (parsec_tiled_matrix_t*)m;
}

void free_data(parsec_tiled_matrix_t *d)
{
    parsec_matrix_block_cyclic_t *m = (parsec_matrix_block_cyclic_t*)d;
    if(NULL != m->mat) {
        int rc = parsec_data_collection_unregister_memory(&d->super, PARSEC_DEVICES_ALL);
        PARSEC_CHECK_ERROR(rc, "parsec_data_collection_unregister_memory");
        parsec_data_free(m->mat);
    }
    parsec_tiled_matrix_destroy(d);
    free(d);
}
