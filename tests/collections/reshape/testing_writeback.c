/*
 * Copyright (c) 2026      NVIDIA Corporation.  All rights reserved.
 */

#include <string.h>

#include "parsec/data_dist/matrix/two_dim_rectangle_cyclic.h"
#include "common.h"

#include "writeback_untyped.h"
#include "writeback_typed_read.h"
#include "writeback_typed_succ.h"

#define MARKER 4242

/* A task writes a marker in its tile, through a flow that is, or is not,
 * reshaped on input, and that is written back to the collection without a
 * datatype on the output dependency. Whether the tile was reshaped on the way
 * must not decide if the write back reaches the collection. */

static int check_markers(const parsec_matrix_block_cyclic_t *dcA, const char *name, int rank)
{
    const int *tiles = (const int *)dcA->mat;
    int bsiz = (int)dcA->super.bsiz;
    int wrong = 0;

    for(int tile = 0; tile < (int)dcA->super.nb_local_tiles; tile++) {
        const int *content = tiles + (size_t)tile * (size_t)bsiz;
        if( MARKER != content[0] ) {
            wrong++;
            continue;
        }
        for(int index = 1; index < bsiz; index++) {
            if( 0 != content[index] ) {
                wrong++;
                break;
            }
        }
    }
    if( 0 == rank ) {
        printf("Test %s %s (%d of %d tiles wrong)\n", name, wrong ? "FAILED" : "PASSED",
               wrong, (int)dcA->super.nb_local_tiles);
    }
    return wrong ? 1 : 0;
}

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
    int MB = 4;
    int NB = 4;
    int P = 1;
    int cores = -1;
    size_t bytes;

    DO_INIT();

    assert(nodes == 1);

    DO_INI_DATATYPES();

    parsec_matrix_block_cyclic_init(&dcA, PARSEC_MATRIX_INTEGER, PARSEC_MATRIX_TILE,
                                    rank, MB, NB, M, N, 0, 0,
                                    M, N, P, nodes/P, 1, 1, 0, 0);
    bytes = (size_t)dcA.super.nb_local_tiles * (size_t)dcA.super.bsiz *
            (size_t)parsec_datadist_getsizeoftype(dcA.super.mtype);
    dcA.mat = parsec_data_allocate(bytes);
    parsec_data_collection_set_key((parsec_data_collection_t*)&dcA, "dcA");

    {
        memset(dcA.mat, 0, bytes);
        parsec_writeback_untyped_taskpool_t *ctp =
            parsec_writeback_untyped_new((parsec_tiled_matrix_t *)&dcA);
        DO_RUN(ctp);
        ret |= check_markers(&dcA, "writeback_untyped", rank);
    }
    {
        memset(dcA.mat, 0, bytes);
        parsec_writeback_typed_read_taskpool_t *ctp =
            parsec_writeback_typed_read_new((parsec_tiled_matrix_t *)&dcA);
        ctp->arenas_datatypes[PARSEC_writeback_typed_read_DEFAULT_ADT_IDX] = adt_default;
        DO_RUN(ctp);
        ret |= check_markers(&dcA, "writeback_typed_read", rank);
    }
    {
        memset(dcA.mat, 0, bytes);
        parsec_writeback_typed_succ_taskpool_t *ctp =
            parsec_writeback_typed_succ_new((parsec_tiled_matrix_t *)&dcA);
        ctp->arenas_datatypes[PARSEC_writeback_typed_succ_DEFAULT_ADT_IDX] = adt_default;
        DO_RUN(ctp);
        ret |= check_markers(&dcA, "writeback_typed_succ", rank);
    }

    DO_FINI_DATATYPES();

    parsec_data_free(dcA.mat);
    parsec_tiled_matrix_destroy((parsec_tiled_matrix_t*)&dcA);

    int fini_rc = parsec_tests_context_fini(&parsec);
    PARSEC_CHECK_ERROR(fini_rc, "parsec_tests_context_fini");

    return ret;
}
