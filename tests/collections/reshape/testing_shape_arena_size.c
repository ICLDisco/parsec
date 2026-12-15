/*
 * Copyright (c) 2026      NVIDIA Corporation.  All rights reserved.
 */

#include <string.h>

#include "parsec/data_dist/matrix/two_dim_rectangle_cyclic.h"
#include "common.h"

#include "shape_arena_size.h"

/* A reshaped copy is sized from the arena, the datatype, the count and the
 * displacement the task side of the shape sets (see shape_arena_size.jdf). */

int main(int argc, char *argv[])
{
    parsec_context_t* parsec;
    int rank, nodes, ch;
    int ret = 0;
    parsec_matrix_block_cyclic_t dcA;
    parsec_taskpool_t * tp;

    /* Default */
    int m = 0;
    int M = 8;
    int N = 8;
    int MB = 8;
    int NB = 8;
    int P = 1;
    int cores = -1;
    const int NT = 4;
    int32_t errors = 0;

    DO_INIT();

    assert(1 == nodes);

    /* NT tiles of NB x NB doubles */
    (void)M; (void)N; (void)P; (void)MB;
    parsec_matrix_block_cyclic_init(&dcA, PARSEC_MATRIX_DOUBLE, PARSEC_MATRIX_TILE,
                                    rank, NB, NB, NB, NT * NB, 0, 0,
                                    NB, NT * NB, 1, 1, 1, 1, 0, 0);
    dcA.mat = parsec_data_allocate((size_t)dcA.super.nb_local_tiles * (size_t)dcA.super.bsiz * sizeof(double));
    parsec_data_collection_set_key((parsec_data_collection_t*)&dcA, "dcA");
    for(int k = 0; k < NT; k++) {
        double *tile = (double*)parsec_data_copy_get_ptr(
            parsec_data_get_copy(dcA.super.super.data_of(&dcA.super.super, 0, k), 0));
        for(int i = 0; i < NB * NB; i++) tile[i] = 1000.0 * k + i;
    }

    parsec_arena_datatype_t *tile = parsec_matrix_adt_new_rect(parsec_datatype_double_t, NB, NB, NB);
    parsec_arena_datatype_t *elem = parsec_matrix_adt_new_rect(parsec_datatype_double_t, 1, 1, 1);

    for(int mode = 0; mode < 3; mode++) {
        parsec_shape_arena_size_taskpool_t *ctp =
            parsec_shape_arena_size_new((parsec_tiled_matrix_t *)&dcA, NB, mode, &errors);
        ctp->arenas_datatypes[PARSEC_shape_arena_size_DEFAULT_ADT_IDX] = *tile;
        ctp->arenas_datatypes[PARSEC_shape_arena_size_TILE_ADT_IDX]    = *tile;
        ctp->arenas_datatypes[PARSEC_shape_arena_size_ELEM_ADT_IDX]    = *elem;
        DO_RUN(ctp);
        if( 0 == rank ) {
            printf("Test shape_arena_size mode %d %s\n", mode, errors ? "FAILED" : "PASSED");
        }
        ret |= (errors ? 1 : 0);
        errors = 0;
    }

    parsec_matrix_adt_free(&tile);
    parsec_matrix_adt_free(&elem);
    parsec_data_free(dcA.mat);
    parsec_tiled_matrix_destroy((parsec_tiled_matrix_t*)&dcA);

    int fini_rc = parsec_tests_context_fini(&parsec);
    PARSEC_CHECK_ERROR(fini_rc, "parsec_tests_context_fini");

    return ret;
}
