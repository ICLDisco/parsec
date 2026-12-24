/*
 * Copyright (c) 2026      NVIDIA Corporation.  All rights reserved.
 */

/*
 * Every process of a vector_two_dim_cyclic collection must store exactly the
 * segments rank_of() gives it, each at its own place in its local storage.
 * The setup of a collection only computes this for the given rank, so one
 * process checks all the ranks of each grid.
 */

#include "parsec/runtime.h"
#include "parsec/data_dist/matrix/vector_two_dim_cyclic.h"
#include "tests/tests_runtime.h"
#include <stdio.h>
#include <string.h>

static const char *distrib_name[] = { "ROW", "COL", "DIAG" };

static int check_rank(enum parsec_vector_two_dim_cyclic_distrib_t distrib,
                      int P, int Q, int rank, int mb, int lm, int i, int m)
{
    parsec_vector_two_dim_cyclic_t vector, whole;
    parsec_data_collection_t *dc = &vector.super.super;
    int owned = 0, errors = 0;

    parsec_vector_two_dim_cyclic_init(&vector, PARSEC_MATRIX_INTEGER, distrib,
                                      rank, mb, lm, i, m, P, Q);
    vector.mat = calloc((size_t)vector.super.nb_local_tiles * mb + 1, sizeof(int));

    /* A process stores its segments of the whole vector, not only of the view. */
    parsec_vector_two_dim_cyclic_init(&whole, PARSEC_MATRIX_INTEGER, distrib,
                                      rank, mb, lm, 0, lm, P, Q);
    for(int g = 0; g < whole.super.lmt; g++)
        if( whole.super.super.rank_of(&whole.super.super, g) == (uint32_t)rank ) owned++;
    parsec_tiled_matrix_destroy(&whole.super);

    if( owned != vector.super.nb_local_tiles ) {
        fprintf(stderr, "%s %dx%d rank %d lm %d mb %d i %d: stores %d segments, rank_of gives it %d\n",
                distrib_name[distrib], P, Q, rank, lm, mb, i, vector.super.nb_local_tiles, owned);
        errors++;
    }

    /* The segments of the view it owns have distinct, in-bounds storage. */
    for(int k = 0; k < vector.super.mt && !errors; k++) {
        if( dc->rank_of(dc, k) != (uint32_t)rank ) continue;
        /* data_of() records the segment at this index of an array of nb_local_tiles. */
        if( (k + i / mb) / vector.lcm >= vector.super.nb_local_tiles ) {
            fprintf(stderr, "%s %dx%d rank %d lm %d mb %d i %d: segment %d is stored outside the local storage\n",
                    distrib_name[distrib], P, Q, rank, lm, mb, i, k);
            errors++;
            break;
        }
        parsec_data_t *data = dc->data_of(dc, k);
        int *ptr = parsec_data_copy_get_ptr(parsec_data_get_copy(data, 0));
        ptrdiff_t offset = ptr - (int*)vector.mat;
        if( (offset < 0) || (offset + mb > (ptrdiff_t)vector.super.nb_local_tiles * mb) ) {
            fprintf(stderr, "%s %dx%d rank %d lm %d mb %d i %d: segment %d is stored outside the local storage\n",
                    distrib_name[distrib], P, Q, rank, lm, mb, i, k);
            errors++;
        } else if( 0 != ptr[0] ) {
            fprintf(stderr, "%s %dx%d rank %d lm %d mb %d i %d: segment %d shares its storage with another one\n",
                    distrib_name[distrib], P, Q, rank, lm, mb, i, k);
            errors++;
        } else {
            ptr[0] = k + 1;
        }
    }

    free(vector.mat);
    parsec_tiled_matrix_destroy(&vector.super);
    return errors;
}

int main(int argc, char *argv[])
{
    parsec_context_t *parsec;
    int rank = 0, world = 1, rc, errors = 0;
    static const int grids[][2] = { {1, 1}, {1, 2}, {2, 1}, {2, 2}, {1, 3}, {3, 1},
                                    {2, 3}, {3, 2}, {2, 4}, {4, 2}, {4, 6}, {6, 4} };
    static const int sizes[][3] = { /* mb, lm, i */
        {4, 40, 0}, {4, 37, 0}, {3, 11, 0}, {5, 100, 10}, {2, 2, 0} };

    rc = parsec_tests_context_init(1, PARSEC_TEST_THREAD_SERIALIZED, &argc, &argv,
                                   &parsec, &rank, &world);
    PARSEC_CHECK_ERROR(rc, "parsec_tests_context_init");

    for(size_t g = 0; g < sizeof(grids) / sizeof(grids[0]); g++) {
        int P = grids[g][0], Q = grids[g][1];
        for(int distrib = PARSEC_VECTOR_DISTRIB_ROW; distrib <= PARSEC_VECTOR_DISTRIB_DIAG; distrib++) {
            for(size_t s = 0; s < sizeof(sizes) / sizeof(sizes[0]); s++) {
                int mb = sizes[s][0], lm = sizes[s][1], i = sizes[s][2];
                for(int r = 0; r < P * Q; r++)
                    errors += check_rank(distrib, P, Q, r, mb, lm, i, lm - i);
            }
        }
    }

    if( 0 == rank ) printf("vector_two_dim_cyclic: %s\n", errors ? "FAILED" : "PASSED");
    parsec_tests_context_fini(&parsec);
    return errors ? 1 : 0;
}
