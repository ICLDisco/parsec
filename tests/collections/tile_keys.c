/*
 * Copyright (c) 2026      The University of Tennessee and The University
 *                         of Tennessee Research Foundation.  All rights
 *                         reserved.
 */

/*
 * Tile keys of the tiled matrix collections.
 *
 * For the block-cyclic, k-cyclic, symmetric block-cyclic, SBC and tabular
 * distributions, whole and as submatrices, the key data_key() gives a tile,
 * the key data_of() stores in the tile, and the tile data_of_key() finds
 * must agree, and the key must be the tile's position n * lmt + m in the
 * whole matrix; the vector and hash distributions are checked the same way
 * below. The band distributions, the k-view of a block-cyclic matrix and
 * subtile are not checked here: their data hold the key the collection
 * they view gives them, not data_key() of the view. The collections own no
 * memory (mat stays NULL) and the test plays rank 0 of a process grid of
 * any size, so one process can look at very large matrices.
 *
 * Keys of 2^31 and more need PARSEC_64BIT_INDICES: those cases run in
 * such builds, and with -L in the others, where they show the 32-bit keys.
 * Such builds also check matrices of 2^31 elements or more in one dimension,
 * and of more than INT_MAX tiles in one dimension through the typed calls
 * (PARSEC_DC_*), including a wrapper that replaces a variadic call: the
 * call falls back to it, and with -x an index past INT_MAX must abort.
 * They also check the tile indices past 2^32 that the redistribute and
 * reduce taskpools keep.
 *
 * Every build also checks the places where a size used to be computed in 32
 * bits: the keys of a vector, a matrix of INT_MAX tile rows, the tabular and
 * hash distributions, a write/read round trip of LAPACK storage, the extent
 * of a triangle datatype with a long leading dimension, and redistribute's
 * bound checks. -s asks for a symmetric matrix of more local tiles than an
 * int holds, which must abort in builds without PARSEC_64BIT_INDICES.
 */

#include "parsec/runtime.h"
#include "parsec/data_distribution.h"
#include "parsec/data_dist/matrix/two_dim_rectangle_cyclic.h"
#include "parsec/data_dist/matrix/sym_two_dim_rectangle_cyclic.h"
#include "parsec/data_dist/matrix/sbc.h"
#include "parsec/data_dist/matrix/vector_two_dim_cyclic.h"
#include "parsec/data_dist/matrix/two_dim_tabular.h"
#include "parsec/data_dist/hash_datadist.h"
#include "parsec/data_dist/matrix/reduce.h"
#include "parsec/data_dist/matrix/redistribute/redistribute.h"
#include "parsec/data_dist/matrix/redistribute/redistribute_reshuffle.h"
#include "parsec/datatype.h"
#include "parsec/utils/debug.h"
#include "tests/tests_runtime.h"
#include <inttypes.h>
#include <stdarg.h>
#include <limits.h>
#include <stdio.h>
#include <stdlib.h>
#include <string.h>
#include <unistd.h>

#define TYPE PARSEC_MATRIX_DOUBLE

/* No triangle, or the triangle a symmetric distribution stores */
#define FULL 0

static int nb_checks = 0;
static int nb_errors = 0;

static void report(const char *name, int m, int n, const char *what,
                   uint64_t got, uint64_t want)
{
    nb_errors++;
    fprintf(stderr, "%s: tile (%d, %d): %s is %" PRIu64 ", expected %" PRIu64 "\n",
            name, m, n, what, got, want);
}

/* The key of tile (m, n) of the submatrix: its position in the whole matrix. */
static uint64_t expected_key(const parsec_tiled_matrix_t *dc, int m, int n)
{
    uint64_t gm = (uint64_t)m + (uint64_t)(dc->i / dc->mb);
    uint64_t gn = (uint64_t)n + (uint64_t)(dc->j / dc->nb);
    return gn * (uint64_t)dc->lmt + gm;
}

/* Checks tile (m, n), which must be local, and returns the key its data holds. */
static uint64_t check_tile(const char *name, parsec_tiled_matrix_t *dc, int m, int n)
{
    parsec_data_collection_t *d = &dc->super;
    uint64_t want = expected_key(dc, m, n);
    parsec_data_key_t key = d->data_key(d, m, n);
    char str[64], want_str[64];
    parsec_data_t *data;

    nb_checks++;
    if( key != want ) {
        /* A wrong key can name a tile of another rank, and the lookups below
         * would then assert: stop here. */
        report(name, m, n, "data_key", key, want);
        return key;
    }
    data = d->data_of(d, m, n);
    if( data->key != key ) {
        report(name, m, n, "the key data_of stored", data->key, key);
    }
    if( d->data_of_key(d, key) != data ) {
        nb_errors++;
        fprintf(stderr, "%s: tile (%d, %d): data_of_key(%" PRIu64 ") is another tile\n",
                name, m, n, key);
    }
    if( d->rank_of_key(d, key) != d->rank_of(d, m, n) ) {
        report(name, m, n, "rank_of_key", d->rank_of_key(d, key), d->rank_of(d, m, n));
    }
    if( d->vpid_of_key(d, key) != d->vpid_of(d, m, n) ) {
        report(name, m, n, "vpid_of_key", d->vpid_of_key(d, key), d->vpid_of(d, m, n));
    }
    snprintf(want_str, sizeof(want_str), "(%" PRIu64 ", %" PRIu64 ")",
             want % (uint64_t)dc->lmt, want / (uint64_t)dc->lmt);
    d->key_to_string(d, key, str, sizeof(str));
    if( 0 != strcmp(str, want_str) ) {
        nb_errors++;
        fprintf(stderr, "%s: tile (%d, %d): key_to_string gives %s, expected %s\n",
                name, m, n, str, want_str);
    }
    return data->key;
}

/* Checks the first and the last local tile of every column; a symmetric
 * distribution stores only the rows of its triangle. */
static void check_columns(const char *name, parsec_tiled_matrix_t *dc, int uplo)
{
    parsec_data_collection_t *d = &dc->super;
    int m, n, first, last, found;

    for( n = 0; n < dc->nt; n++ ) {
        first = (PARSEC_MATRIX_LOWER == uplo) ? n : 0;
        last  = ((PARSEC_MATRIX_UPPER == uplo) && (n < dc->mt)) ? n : dc->mt - 1;
        found = 0;
        for( m = first; m <= last; m++ ) {
            if( d->rank_of(d, m, n) == d->myrank ) {
                check_tile(name, dc, m, n);
                found = 1;
                break;
            }
        }
        for( m = last; found && m >= first; m-- ) {
            if( d->rank_of(d, m, n) == d->myrank ) {
                check_tile(name, dc, m, n);
                break;
            }
        }
    }
}

/* Every tile of a small k-cyclic matrix, all local: the keys must differ. */
static void check_kcyclic_all_tiles(void)
{
    parsec_matrix_block_cyclic_t dc;
    uint64_t keys[64];
    int m, n, k, nb = 0;

    parsec_matrix_block_cyclic_init(&dc, TYPE, PARSEC_MATRIX_TILE, 0,
                                    1, 1, 8, 8, 0, 0, 8, 8,
                                    1, 1, 2, 2, 0, 0);
    for( n = 0; n < dc.super.nt; n++ ) {
        for( m = 0; m < dc.super.mt; m++ ) {
            keys[nb] = check_tile("k-cyclic 8x8", &dc.super, m, n);
            for( k = 0; k < nb; k++ ) {
                if( keys[k] == keys[nb] ) {
                    nb_errors++;
                    fprintf(stderr, "k-cyclic 8x8: tile (%d, %d) has the key %" PRIu64
                            " of tile (%d, %d)\n", m, n, keys[nb], k % 8, k / 8);
                }
            }
            nb++;
        }
    }
    parsec_tiled_matrix_destroy(&dc.super);
}

static void check_block_cyclic(const char *name, int mb, int nb, int lm, int ln,
                               int i, int j, int m, int n,
                               int P, int Q, int kp, int kq)
{
    parsec_matrix_block_cyclic_t dc;
    parsec_matrix_block_cyclic_init(&dc, TYPE, PARSEC_MATRIX_TILE, 0,
                                    mb, nb, lm, ln, i, j, m, n,
                                    P, Q, kp, kq, 0, 0);
    check_columns(name, &dc.super, FULL);
    parsec_tiled_matrix_destroy(&dc.super);
}

/* A symmetric submatrix starts on the diagonal (i = j), so that its own
 * triangle is the one stored. */
static void check_sym(const char *name, int mb, int nb, int lm, int ln,
                      int i, int m, int n, int P, int Q, int uplo)
{
    parsec_matrix_sym_block_cyclic_t dc;
    parsec_matrix_sym_block_cyclic_init(&dc, TYPE, 0, mb, nb, lm, ln,
                                        i, i, m, n, P, Q, uplo);
    check_columns(name, &dc.super, uplo);
    parsec_tiled_matrix_destroy(&dc.super);
}

static void check_sbc(const char *name, int mb, int nb, int lm, int ln,
                      int i, int m, int n, int nodes, int r, int uplo)
{
    parsec_matrix_sbc_t dc;
    if( PARSEC_SUCCESS != parsec_matrix_sbc_init(&dc, TYPE, 0, mb, nb, lm, ln,
                                                 i, i, m, n, nodes, r, uplo) ) {
        nb_errors++;
        fprintf(stderr, "%s: parsec_matrix_sbc_init failed\n", name);
        return;
    }
    check_columns(name, &dc.super, uplo);
    parsec_tiled_matrix_destroy(&dc.super);
}

static void check_extent(const char *name, const char *what, int64_t got, int64_t want)
{
    if( got != want ) {
        nb_errors++;
        fprintf(stderr, "%s: %s is %" PRId64 ", expected %" PRId64 "\n", name, what, got, want);
    }
}

/* Every segment of rank 0: keys, data, and the *_of_key functions. The
 * offset of a sub-vector must be applied once. */
static void check_vector(const char *name, int mb, int lm, int i, int m, int P, int Q,
                         enum parsec_vector_two_dim_cyclic_distrib_t distrib)
{
    parsec_vector_two_dim_cyclic_t v;
    parsec_data_collection_t *d = &v.super.super;
    int k, nlocal = 0;

    parsec_vector_two_dim_cyclic_init(&v, TYPE, distrib, 0, mb, lm, i, m, P, Q);
    if( (NULL == d->rank_of_key) || (NULL == d->vpid_of_key) || (NULL == d->data_of_key) ) {
        nb_errors++;
        fprintf(stderr, "%s: the vector has no rank_of_key, vpid_of_key or data_of_key\n", name);
        parsec_tiled_matrix_destroy(&v.super);
        return;
    }
    for( k = 0; k < v.super.mt; k++ ) {
        uint64_t want = (uint64_t)k + (uint64_t)(v.super.i / v.super.mb);
        parsec_data_key_t key;
        parsec_data_t *data;

        if( d->rank_of(d, k) != d->myrank ) continue;
        nb_checks++;
        nlocal++;
        key = d->data_key(d, k);
        if( key != want ) {
            report(name, k, 0, "data_key", key, want);
            continue;
        }
        data = d->data_of(d, k);
        if( data->key != key ) {
            report(name, k, 0, "the key data_of stored", data->key, key);
        }
        if( d->data_of_key(d, key) != data ) {
            nb_errors++;
            fprintf(stderr, "%s: segment %d: data_of_key(%" PRIu64 ") is another segment\n",
                    name, k, key);
        }
        if( d->rank_of_key(d, key) != d->rank_of(d, k) ) {
            report(name, k, 0, "rank_of_key", d->rank_of_key(d, key), d->rank_of(d, k));
        }
        if( d->vpid_of_key(d, key) != d->vpid_of(d, k) ) {
            report(name, k, 0, "vpid_of_key", d->vpid_of_key(d, key), d->vpid_of(d, k));
        }
    }
    if( 0 == nlocal ) {
        nb_errors++;
        fprintf(stderr, "%s: rank 0 holds no segment\n", name);
    }
    parsec_tiled_matrix_destroy(&v.super);
}

/* INT_MAX one-element tile rows on a grid of 2^16 rows: counting the rows of
 * rank 0 steps past INT_MAX. */
static void check_int_max_rows(void)
{
    const int P = 1 << 16;
    parsec_matrix_block_cyclic_t dc;

    parsec_matrix_block_cyclic_init(&dc, TYPE, PARSEC_MATRIX_TILE, 0,
                                    1, 1, INT_MAX, 1, 0, 0, INT_MAX, 1, P, 1, 1, 1, 0, 0);
    nb_checks++;
    check_extent("block-cyclic, INT_MAX rows", "nb_local_tiles", dc.super.nb_local_tiles,
                 ((int64_t)INT_MAX + P - 1) / P);
    check_columns("block-cyclic, INT_MAX rows", &dc.super, FULL);
    parsec_tiled_matrix_destroy(&dc.super);
}

static void check_tabular(void)
{
    parsec_matrix_tabular_t dc;

    parsec_matrix_tabular_init(&dc, TYPE, 4, 0, 10, 9, 1000, 900, 20, 27, 700, 600, NULL);
    parsec_matrix_tabular_set_random_table(&dc, 3872);
    check_columns("tabular submatrix", &dc.super, FULL);
    parsec_matrix_tabular_destroy(&dc);
}

/* The hash distribution must not find the entry of key k for key 2^32 + k.
 * With 64-bit keys, key 2^32 + k is an entry of its own. The variadic calls
 * read a key as an int: a key in [2^31, 2^32) must still find its entry. */
static void check_hash(void)
{
    const parsec_data_key_t small = 5, big = (UINT64_C(1) << 32) + 5;
    const uint32_t high = UINT32_C(3000000000);
    parsec_hash_datadist_t *h = parsec_hash_datadist_create(2, 0);
    parsec_data_collection_t *d = &h->super;
    double buf = 0.0;
#if defined(PARSEC_64BIT_INDICES)
    uint32_t want_big = 1;
    parsec_hash_datadist_set_data(h, NULL, big, 0, 1, sizeof(double));
#else
    uint32_t want_big = d->nodes;  /* the rank an unknown key gets */
#endif  /* defined(PARSEC_64BIT_INDICES) */

    parsec_hash_datadist_set_data(h, &buf, small, 0, 0, sizeof(double));
    nb_checks++;
    if( 0 != d->rank_of_key(d, small) ) {
        report("hash", (int)small, 0, "rank_of_key", d->rank_of_key(d, small), 0);
    }
    if( want_big != d->rank_of_key(d, big) ) {
        report("hash, key 2^32 + 5", 0, 0, "rank_of_key", d->rank_of_key(d, big), want_big);
    }
    parsec_hash_datadist_set_data(h, &buf, high, 0, 1, sizeof(double));
    if( high != d->data_key(d, high) ) {
        report("hash, key 3 * 10^9", 0, 0, "data_key", d->data_key(d, high), high);
    }
    if( 1 != d->rank_of(d, high) ) {
        report("hash, key 3 * 10^9", 0, 0, "rank_of", d->rank_of(d, high), 1);
    }
    parsec_hash_datadist_destroy(h);
}

/* Write and read back LAPACK storage held by rank 0 of a 2x1 grid, whose
 * leading dimension (llm = 4) is not the global one (lm = 8). */
static void check_io(void)
{
    const int mb = 2, nb = 3, lm = 8, ln = 9, P = 2;
    parsec_matrix_block_cyclic_t dc;
    double *mat, *copy;
    size_t count, k, nb_wrong = 0;
    char fname[64];
    int rc;

    parsec_matrix_block_cyclic_lapack_init(&dc, TYPE, PARSEC_MATRIX_LAPACK, 0,
                                           mb, nb, lm, ln, 0, 0, lm, ln,
                                           P, 1, 1, 1, 0, 0, lm / P, ln);
    count = (size_t)dc.super.llm * (size_t)dc.super.lln;
    mat  = (double*)malloc(count * sizeof(double));
    copy = (double*)malloc(count * sizeof(double));
    for( k = 0; k < count; k++ ) {
        mat[k] = copy[k] = (double)(k + 1);
    }
    dc.mat = mat;

    snprintf(fname, sizeof(fname), "tile_keys_io.%d.bin", (int)getpid());
    rc = parsec_tiled_matrix_data_write(&dc.super, fname);
    memset(mat, 0, count * sizeof(double));
    if( PARSEC_SUCCESS == rc ) {
        rc = parsec_tiled_matrix_data_read(&dc.super, fname);
    }
    nb_checks++;
    if( PARSEC_SUCCESS != rc ) {
        nb_errors++;
        fprintf(stderr, "LAPACK storage round trip: write or read returned %d\n", rc);
    } else {
        for( k = 0; k < count; k++ ) {
            nb_wrong += (mat[k] != copy[k]);
        }
        if( 0 != nb_wrong ) {
            nb_errors++;
            fprintf(stderr, "LAPACK storage round trip: %zu of %zu elements differ\n", nb_wrong, count);
        }
    }
    unlink(fname);
    parsec_tiled_matrix_destroy(&dc.super);
    free(mat);
    free(copy);
}

/* A lower triangle of 64x64 elements with a leading dimension of 2^26: its
 * extent, 2^35 bytes, and its displacements pass 32 bits. */
static void check_triangle_extent(void)
{
    const unsigned int n = 64, ld = 1u << 26;
    const ptrdiff_t want = (ptrdiff_t)ld * n * (ptrdiff_t)sizeof(double);
    parsec_datatype_t t = PARSEC_DATATYPE_NULL;
    ptrdiff_t extent = 0;
    int rc;

    rc = parsec_matrix_define_datatype(&t, parsec_datatype_double_t, PARSEC_MATRIX_LOWER, 1,
                                       n, n, ld, -1, &extent);
    nb_checks++;
    if( PARSEC_SUCCESS != rc ) {
        nb_errors++;
        fprintf(stderr, "triangle datatype, ld 2^26: creation returned %d\n", rc);
        return;
    }
    check_extent("triangle datatype, ld 2^26", "the extent", extent, want);
#if defined(PARSEC_HAVE_MPI)
    {
        int size = 0;
        parsec_type_size(t, &size);
        check_extent("triangle datatype, ld 2^26", "the size", size,
                     (int64_t)(n * (n + 1) / 2) * (int64_t)sizeof(double));
    }
    parsec_type_free(&t);
#endif  /* defined(PARSEC_HAVE_MPI) */
}

/* A submatrix whose last row is past INT_MAX must be refused, not wrapped
 * around: rows lm-50 .. lm-50+2P-1 of matrices of lm = INT_MAX - P rows. */
static void check_redistribute_bounds(void)
{
    const int P = 1 << 16, lm = INT_MAX - P;
    parsec_matrix_block_cyclic_t Y, T;
    parsec_taskpool_t *tp;

    parsec_matrix_block_cyclic_init(&Y, TYPE, PARSEC_MATRIX_TILE, 0,
                                    1, 1, lm, 1, 0, 0, lm, 1, P, 1, 1, 1, 0, 0);
    parsec_matrix_block_cyclic_init(&T, TYPE, PARSEC_MATRIX_TILE, 0,
                                    1, 1, lm, 1, 0, 0, lm, 1, P, 1, 1, 1, 0, 0);
    tp = parsec_redistribute_New(&Y.super, &T.super, 2 * P, 1, lm - 50, 0, 0, 0);
    nb_checks++;
    if( NULL != tp ) {
        nb_errors++;
        fprintf(stderr, "redistribute: a submatrix that ends at row %" PRId64 " was accepted\n",
                (int64_t)lm - 50 + 2 * P - 1);
        parsec_taskpool_free(tp);
    }
    parsec_tiled_matrix_destroy(&Y.super);
    parsec_tiled_matrix_destroy(&T.super);
}

#if defined(PARSEC_64BIT_INDICES)

/* redistribute takes sizes and offsets of 2^31 and more: one submatrix of
 * 2^31 + 5 rows starting at a tile boundary (the reshuffle version), and
 * one starting past 2^32 inside a tile (the general version). The
 * taskpools are created and freed, not run. */
static void check_redistribute_wide(void)
{
    const int64_t lm = INT64_C(1) << 33, size = (INT64_C(1) << 31) + 5;
    const int mb = 1 << 12, P = 1 << 10;
    parsec_matrix_block_cyclic_t Y, T;
    parsec_taskpool_t *tp;

    parsec_matrix_block_cyclic_init(&Y, TYPE, PARSEC_MATRIX_TILE, 0,
                                    mb, 1, lm, 1, 0, 0, lm, 1, P, 1, 1, 1, 0, 0);
    parsec_matrix_block_cyclic_init(&T, TYPE, PARSEC_MATRIX_TILE, 0,
                                    mb, 1, lm, 1, 0, 0, lm, 1, P, 1, 1, 1, 0, 0);
    tp = parsec_redistribute_New(&Y.super, &T.super, size, 1, 0, 0, mb, 0);
    nb_checks++;
    if( NULL == tp ) {
        nb_errors++;
        fprintf(stderr, "redistribute: a submatrix of 2^31 + 5 rows was refused\n");
    } else {
        parsec_taskpool_free(tp);
    }
    tp = parsec_redistribute_New(&Y.super, &T.super, size, 1, (INT64_C(1) << 32) + 7, 0, 3, 0);
    nb_checks++;
    if( NULL == tp ) {
        nb_errors++;
        fprintf(stderr, "redistribute: a submatrix starting at row 2^32 + 7 was refused\n");
    } else {
        parsec_taskpool_free(tp);
    }
    parsec_tiled_matrix_destroy(&Y.super);
    parsec_tiled_matrix_destroy(&T.super);
}

/* The tile indices redistribute and reduce keep in their taskpools. With
 * one-element tiles, a submatrix that starts past row (column) 2^32 has
 * tile indices past 2^32, and a matrix of 2^33 tile columns has as many
 * columns to batch: the taskpools must hold them as they are. The
 * taskpools are created and freed, not run. */
static void check_taskpool_tile_indices(void)
{
    const int64_t big = INT64_C(1) << 33, off = (INT64_C(1) << 32) + 8;
    const int64_t wide = (INT64_C(1) << 31) + 5;
    const int grid = 1 << 16;
    parsec_matrix_block_cyclic_t Y, T;
    parsec_redistribute_reshuffle_taskpool_t *rtp;
    parsec_redistribute_taskpool_t *gtp;
    parsec_reduce_taskpool_t *tp;

    /* 2^33 one-element tile rows: rows off .. off + 3 of Y go to rows
     * off + 16 .. off + 19 of T, tile for tile (the reshuffle version) */
    parsec_matrix_block_cyclic_init(&Y, TYPE, PARSEC_MATRIX_TILE, 0,
                                    1, 1, big, 1, 0, 0, big, 1, grid, 1, 1, 1, 0, 0);
    parsec_matrix_block_cyclic_init(&T, TYPE, PARSEC_MATRIX_TILE, 0,
                                    1, 1, big, 1, 0, 0, big, 1, grid, 1, 1, 1, 0, 0);
    rtp = (parsec_redistribute_reshuffle_taskpool_t*)
        parsec_redistribute_New(&Y.super, &T.super, 4, 1, off, 0, off + 16, 0);
    nb_checks++;
    if( NULL == rtp ) {
        nb_errors++;
        fprintf(stderr, "redistribute, tile rows from 2^32 + 8: refused\n");
    } else {
        check_extent("redistribute, tile rows from 2^32 + 8", "m_Y_START", rtp->_g_m_Y_START, off);
        check_extent("redistribute, tile rows from 2^32 + 8", "m_Y_END", rtp->_g_m_Y_END, off + 3);
        check_extent("redistribute, tile rows from 2^32 + 8", "m_T_START", rtp->_g_m_T_START, off + 16);
        check_extent("redistribute, tile rows from 2^32 + 8", "m_T_END", rtp->_g_m_T_END, off + 19);
        parsec_taskpool_free(&rtp->super);
    }

    /* reduce goes over the 2^33 tile rows */
    tp = parsec_reduce_new(&Y.super, &T.super, NULL);
    nb_checks++;
    check_extent("reduce, 2^33 tile rows", "MT", tp->_g_MT, big);
    parsec_taskpool_free(&tp->super);
    parsec_tiled_matrix_destroy(&Y.super);
    parsec_tiled_matrix_destroy(&T.super);

    /* Tiles of two rows, rows from off + 1, inside a tile (the general
     * version): tile rows (off + 1) / 2 = 2^31 + 4 .. 2^31 + 6 */
    parsec_matrix_block_cyclic_init(&Y, TYPE, PARSEC_MATRIX_TILE, 0,
                                    2, 1, big, 1, 0, 0, big, 1, grid, 1, 1, 1, 0, 0);
    parsec_matrix_block_cyclic_init(&T, TYPE, PARSEC_MATRIX_TILE, 0,
                                    2, 1, big, 1, 0, 0, big, 1, grid, 1, 1, 1, 0, 0);
    gtp = (parsec_redistribute_taskpool_t*)
        parsec_redistribute_New(&Y.super, &T.super, 4, 1, off + 1, 0, off + 1, 0);
    nb_checks++;
    if( NULL == gtp ) {
        nb_errors++;
        fprintf(stderr, "redistribute, tile rows from 2^31 + 4: refused\n");
    } else {
        check_extent("redistribute, tile rows from 2^31 + 4", "m_T_START", gtp->_g_m_T_START, (off + 1) / 2);
        check_extent("redistribute, tile rows from 2^31 + 4", "m_T_END", gtp->_g_m_T_END, (off + 4) / 2);
        parsec_taskpool_free(&gtp->super);
    }
    parsec_tiled_matrix_destroy(&Y.super);
    parsec_tiled_matrix_destroy(&T.super);

    /* 2^33 one-element tile columns over 2^16 process columns: columns
     * off .. off + wide - 1 of Y go to columns from off + 16 of T, in
     * batches of 2^16 columns */
    parsec_matrix_block_cyclic_init(&Y, TYPE, PARSEC_MATRIX_TILE, 0,
                                    1, 1, 1, big, 0, 0, 1, big, 1, grid, 1, 1, 0, 0);
    parsec_matrix_block_cyclic_init(&T, TYPE, PARSEC_MATRIX_TILE, 0,
                                    1, 1, 1, big, 0, 0, 1, big, 1, grid, 1, 1, 0, 0);
    rtp = (parsec_redistribute_reshuffle_taskpool_t*)
        parsec_redistribute_New(&Y.super, &T.super, 1, wide, 0, off, 0, off + 16);
    nb_checks++;
    if( NULL == rtp ) {
        nb_errors++;
        fprintf(stderr, "redistribute, tile columns from 2^32 + 8: refused\n");
    } else {
        check_extent("redistribute, tile columns from 2^32 + 8", "n_Y_START", rtp->_g_n_Y_START, off);
        check_extent("redistribute, tile columns from 2^32 + 8", "n_T_START", rtp->_g_n_T_START, off + 16);
        check_extent("redistribute, tile columns from 2^32 + 8", "n_T_END", rtp->_g_n_T_END, off + 16 + wide - 1);
        check_extent("redistribute, tile columns from 2^32 + 8", "NT", rtp->_g_NT, (wide - 1) / grid);
        parsec_taskpool_free(&rtp->super);
    }
    parsec_tiled_matrix_destroy(&Y.super);
    parsec_tiled_matrix_destroy(&T.super);
}

/* Matrices of 2^31 elements or more in one dimension. */
static void check_large_extents(void)
{
    const int64_t lm = INT64_C(1) << 33, i = INT64_C(1) << 32;
    const int mb = 1 << 12, P = 1 << 10;
    const int lmt = (int)(lm / mb);
    /* data_of only computes the address of a tile: a made-up base address
     * stands for memory the test never touches */
    const uintptr_t base = 0x100000;
    parsec_matrix_block_cyclic_t dc;
    parsec_vector_two_dim_cyclic_t v;
    parsec_data_collection_t *d;
    parsec_data_t *data;
    uintptr_t want;

    /* 2^33 rows of 2^12-element tiles: 2^21 tile rows, 2^11 on rank 0 */
    parsec_matrix_block_cyclic_init(&dc, TYPE, PARSEC_MATRIX_TILE, 0,
                                    mb, 1, lm, 8, 0, 0, lm, 8, P, 1, 1, 1, 0, 0);
    check_extent("block-cyclic, 2^33 rows", "lm", dc.super.lm, lm);
    check_extent("block-cyclic, 2^33 rows", "lmt", dc.super.lmt, lmt);
    check_extent("block-cyclic, 2^33 rows", "mt", dc.super.mt, lmt);
    check_extent("block-cyclic, 2^33 rows", "m", dc.super.m, lm);
    check_extent("block-cyclic, 2^33 rows", "llm", dc.super.llm, (int64_t)(lmt / P) * mb);
    check_extent("block-cyclic, 2^33 rows", "nb_local_tiles", dc.super.nb_local_tiles, (lmt / P) * 8);
    check_columns("block-cyclic, 2^33 rows", &dc.super, FULL);
    parsec_tiled_matrix_destroy(&dc.super);

    /* Its submatrix that starts at row 2^32 */
    parsec_matrix_block_cyclic_init(&dc, TYPE, PARSEC_MATRIX_TILE, 0,
                                    mb, 1, lm, 8, i, 1, lm - i, 7, P, 1, 1, 1, 0, 0);
    check_extent("block-cyclic, rows from 2^32", "i", dc.super.i, i);
    check_extent("block-cyclic, rows from 2^32", "mt", dc.super.mt, (int)((lm - i) / mb));
    check_columns("block-cyclic, rows from 2^32", &dc.super, FULL);
    parsec_tiled_matrix_destroy(&dc.super);

    /* A vector of 2^33 elements, all on rank 0 */
    parsec_vector_two_dim_cyclic_init(&v, TYPE, PARSEC_VECTOR_DISTRIB_COL, 0,
                                      mb, lm, 0, lm, 1, 1);
    check_extent("vector, 2^33 elements", "lm", v.super.lm, lm);
    check_extent("vector, 2^33 elements", "llm", v.super.llm, lm);
    d = &v.super.super;
    v.mat = (void*)base;
    data = d->data_of(d, lmt - 1);
    want = base + (uintptr_t)(lmt - 1) * mb * sizeof(double);
    nb_checks++;
    if( (uintptr_t)parsec_data_get_ptr(data, 0) != want ) {
        nb_errors++;
        fprintf(stderr, "vector, 2^33 elements: the last tile is at %p, expected %p\n",
                parsec_data_get_ptr(data, 0), (void*)want);
    }
    parsec_tiled_matrix_destroy(&v.super);
}

/* More than INT_MAX tiles in one dimension, through the typed calls */
static void report_idx(const char *name, parsec_index_t m, parsec_index_t n, const char *what,
                       uint64_t got, uint64_t want)
{
    nb_errors++;
    fprintf(stderr, "%s: tile (%" PARSEC_INDEX_PRI ", %" PARSEC_INDEX_PRI "): %s is %" PRIu64 ", expected %" PRIu64 "\n",
            name, m, n, what, got, want);
}

/* Tile (m, n) of the submatrix, which rank want_rank holds */
static void check_tile_idx(const char *name, parsec_tiled_matrix_t *dc,
                           parsec_index_t m, parsec_index_t n, uint32_t want_rank)
{
    parsec_data_collection_t *d = &dc->super;
    uint64_t gm = (uint64_t)m + (uint64_t)(dc->i / dc->mb);
    uint64_t gn = (uint64_t)n + (uint64_t)(dc->j / dc->nb);
    uint64_t want = gn * (uint64_t)dc->lmt + gm;
    parsec_data_key_t key = PARSEC_DC_DATA_KEY(d, m, n);
    uint32_t rank;
    parsec_data_t *data;
    char str[64], want_str[64];

    nb_checks++;
    if( key != want ) {
        report_idx(name, m, n, "data_key", key, want);
        return;
    }
    rank = PARSEC_DC_RANK_OF(d, m, n);
    if( rank != want_rank ) {
        report_idx(name, m, n, "rank_of", rank, want_rank);
        return;
    }
    if( d->rank_of_key(d, key) != rank ) {
        report_idx(name, m, n, "rank_of_key", d->rank_of_key(d, key), rank);
    }
    snprintf(want_str, sizeof(want_str), "(%" PRIu64 ", %" PRIu64 ")", gm, gn);
    d->key_to_string(d, key, str, sizeof(str));
    if( 0 != strcmp(str, want_str) ) {
        nb_errors++;
        fprintf(stderr, "%s: tile (%" PARSEC_INDEX_PRI ", %" PARSEC_INDEX_PRI "): key_to_string gives %s, expected %s\n",
                name, m, n, str, want_str);
    }
    if( rank != d->myrank ) return;
    data = PARSEC_DC_DATA_OF(d, m, n);
    if( data->key != key ) {
        report_idx(name, m, n, "the key data_of stored", data->key, key);
    }
    if( d->data_of_key(d, key) != data ) {
        nb_errors++;
        fprintf(stderr, "%s: tile (%" PARSEC_INDEX_PRI ", %" PARSEC_INDEX_PRI "): data_of_key(%" PRIu64 ") is another tile\n",
                name, m, n, key);
    }
    if( d->vpid_of_key(d, key) != PARSEC_DC_VPID_OF(d, m, n) ) {
        report_idx(name, m, n, "vpid_of_key", d->vpid_of_key(d, key), PARSEC_DC_VPID_OF(d, m, n));
    }
}

#define BIG (INT64_C(1) << 33)  /* 2^33 one-element tiles in one dimension */
#define GRID (1 << 16)          /* processes in that dimension */

/* Tile rows (columns) to check, past INT_MAX and around it */
static const parsec_index_t big_rows[] = { 0, 1, INT_MAX, (parsec_index_t)INT_MAX + 1,
                                           INT64_C(1) << 32, (INT64_C(1) << 32) + 1, BIG - 1 };
#define NB_BIG_ROWS (int)(sizeof(big_rows) / sizeof(big_rows[0]))

/* A variadic rank_of that a wrapper puts in place of the collection's own */
static uint32_t (*wrapped_rank_of)(parsec_data_collection_t *d, ...) = NULL;
static int wrapper_calls = 0;
static uint32_t wrapper_rank_of(parsec_data_collection_t *d, ...)
{
    va_list ap;
    int m, n;
    va_start(ap, d);
    m = va_arg(ap, int);
    n = va_arg(ap, int);
    va_end(ap);
    wrapper_calls++;
    return wrapped_rank_of(d, m, n);
}

static void check_huge_tile_counts(int past_int_max)
{
    parsec_matrix_block_cyclic_t dc, copy;
    parsec_vector_two_dim_cyclic_t v;
    int r;

    /* 2^33 tile rows over a grid of 2^16 process rows */
    parsec_matrix_block_cyclic_init(&dc, TYPE, PARSEC_MATRIX_TILE, 0,
                                    1, 1, BIG, 2, 0, 0, BIG, 2, GRID, 1, 1, 1, 0, 0);
    check_extent("block-cyclic, 2^33 tile rows", "lmt", dc.super.lmt, BIG);
    check_extent("block-cyclic, 2^33 tile rows", "mt", dc.super.mt, BIG);
    check_extent("block-cyclic, 2^33 tile rows", "nb_local_tiles", dc.super.nb_local_tiles, 2 * (BIG / GRID));
    for( r = 0; r < NB_BIG_ROWS; r++ ) {
        check_tile_idx("block-cyclic, 2^33 tile rows", &dc.super, big_rows[r], 1, (uint32_t)(big_rows[r] % GRID));
    }

    /* A wrapper replaces rank_of: the call falls back to it with int indices */
    copy = dc;
    wrapped_rank_of = dc.super.super.rank_of;
    copy.super.super.rank_of = wrapper_rank_of;
    nb_checks++;
    if( (PARSEC_DC_RANK_OF(&copy.super.super, 5, 1) != 5) || (1 != wrapper_calls) ) {
        nb_errors++;
        fprintf(stderr, "block-cyclic with a rank_of wrapper: the wrapper was called %d times, expected 1\n",
                wrapper_calls);
    }
    if( past_int_max ) {
        /* must abort: the wrapper takes int indices */
        printf("tile_keys: rank %u\n", PARSEC_DC_RANK_OF(&copy.super.super, INT64_C(1) << 32, 0));
        fprintf(stderr, "tile_keys: a wrapper got tile row 2^32\n");
        exit(EXIT_FAILURE);
    }
    parsec_tiled_matrix_destroy(&dc.super);

    /* Its submatrix from tile row 2^32 */
    parsec_matrix_block_cyclic_init(&dc, TYPE, PARSEC_MATRIX_TILE, 0,
                                    1, 1, BIG, 2, INT64_C(1) << 32, 0, BIG - (INT64_C(1) << 32), 2,
                                    GRID, 1, 1, 1, 0, 0);
    check_extent("block-cyclic, rows from 2^32", "mt", dc.super.mt, BIG - (INT64_C(1) << 32));
    for( r = 0; r < NB_BIG_ROWS; r++ ) {
        parsec_index_t m = big_rows[r] / 2;
        check_tile_idx("block-cyclic, rows from 2^32", &dc.super, m, 0,
                       (uint32_t)((m + (INT64_C(1) << 32)) % GRID));
    }
    parsec_tiled_matrix_destroy(&dc.super);

    /* 2^33 tile columns over a grid of 2^16 process columns */
    parsec_matrix_block_cyclic_init(&dc, TYPE, PARSEC_MATRIX_TILE, 0,
                                    1, 1, 2, BIG, 0, 0, 2, BIG, 1, GRID, 1, 1, 0, 0);
    check_extent("block-cyclic, 2^33 tile columns", "nt", dc.super.nt, BIG);
    for( r = 0; r < NB_BIG_ROWS; r++ ) {
        check_tile_idx("block-cyclic, 2^33 tile columns", &dc.super, 1, big_rows[r], (uint32_t)(big_rows[r] % GRID));
    }
    parsec_tiled_matrix_destroy(&dc.super);

    /* k-cyclic: two tile rows at a time over 2^15 process rows */
    parsec_matrix_block_cyclic_init(&dc, TYPE, PARSEC_MATRIX_TILE, 0,
                                    1, 1, BIG, 1, 0, 0, BIG, 1, GRID / 2, 1, 2, 1, 0, 0);
    for( r = 0; r < NB_BIG_ROWS; r++ ) {
        check_tile_idx("k-cyclic, 2^33 tile rows", &dc.super, big_rows[r], 0,
                       (uint32_t)((big_rows[r] / 2) % (GRID / 2)));
    }
    parsec_tiled_matrix_destroy(&dc.super);

    /* A vector of 2^33 one-element segments over 2^16 processes, dealt like
     * the diagonal of a 2^16 x 1 grid: segment k on process k % 2^16 */
    parsec_vector_two_dim_cyclic_init(&v, TYPE, PARSEC_VECTOR_DISTRIB_DIAG, 0,
                                      1, BIG, 0, BIG, GRID, 1);
    check_extent("vector, 2^33 segments", "mt", v.super.mt, BIG);
    for( r = 0; r < NB_BIG_ROWS; r++ ) {
        parsec_data_collection_t *d = &v.super.super;
        parsec_index_t k = big_rows[r];
        uint32_t rank = PARSEC_DC_RANK_OF(d, k);
        parsec_data_key_t key = PARSEC_DC_DATA_KEY(d, k);
        nb_checks++;
        if( key != (uint64_t)k ) {
            report_idx("vector, 2^33 segments", k, 0, "data_key", key, (uint64_t)k);
            continue;
        }
        if( rank != (uint32_t)(k % GRID) ) {
            report_idx("vector, 2^33 segments", k, 0, "rank_of", rank, (uint64_t)(k % GRID));
            continue;
        }
        if( d->rank_of_key(d, key) != rank ) {
            report_idx("vector, 2^33 segments", k, 0, "rank_of_key", d->rank_of_key(d, key), rank);
            continue;
        }
        if( rank == d->myrank ) {
            parsec_data_t *data = PARSEC_DC_DATA_OF(d, k);
            if( (data->key != key) || (d->data_of_key(d, key) != data) ) {
                report_idx("vector, 2^33 segments", k, 0, "the key data_of stored", data->key, key);
            }
        }
    }
    parsec_tiled_matrix_destroy(&v.super);
}
#undef BIG
#undef GRID
#endif  /* defined(PARSEC_64BIT_INDICES) */

int main(int argc, char *argv[])
{
    parsec_context_t *parsec;
    int rc, rank = 0, world = 1, i;
    int pargc = 0;
    char **pargv = NULL;
#if defined(PARSEC_64BIT_INDICES)
    int large_keys = 1;
#else
    int large_keys = 0;
#endif  /* defined(PARSEC_64BIT_INDICES) */
    int past_int_max = 0, sym_too_many_local = 0;

    for( i = 1; i < argc; i++ ) {
        if( 0 == strcmp(argv[i], "--") ) {
            pargc = argc - i;
            pargv = argv + i;
            break;
        }
        if( 0 == strcmp(argv[i], "-L") ) {
            large_keys = 1;
            continue;
        }
        if( 0 == strcmp(argv[i], "-x") ) {
            past_int_max = 1;
            continue;
        }
        if( 0 == strcmp(argv[i], "-s") ) {
            sym_too_many_local = 1;
            continue;
        }
        fprintf(stderr, "usage: %s [-L] [-x] [-s] [-- parsec options]\n"
                "  -L  check keys of 2^31 and more even without PARSEC_64BIT_INDICES\n"
                "  -x  give tile row 2^32 to a variadic wrapper, which must abort\n"
                "      (needs PARSEC_64BIT_INDICES)\n"
                "  -s  create a symmetric matrix of more local tiles than an int holds,\n"
                "      which must abort without PARSEC_64BIT_INDICES\n",
                argv[0]);
        return EXIT_FAILURE;
    }

    rc = parsec_tests_context_init(1, PARSEC_TEST_THREAD_SERIALIZED,
                                   &pargc, &pargv, &parsec, &rank, &world);
    PARSEC_CHECK_ERROR(rc, "parsec_tests_context_init");

    if( past_int_max ) {
#if defined(PARSEC_64BIT_INDICES)
        check_huge_tile_counts(1);  /* aborts */
#else
        fprintf(stderr, "tile_keys: -x needs PARSEC_64BIT_INDICES\n");
#endif  /* defined(PARSEC_64BIT_INDICES) */
        return EXIT_FAILURE;
    }

    if( sym_too_many_local ) {
#if !defined(PARSEC_64BIT_INDICES)
        /* The lower triangle of 70000 x 70000 tiles, all on rank 0:
         * 2450035000 local tiles, more than nb_local_tiles holds */
        parsec_matrix_sym_block_cyclic_t dc;
        parsec_matrix_sym_block_cyclic_init(&dc, TYPE, 0, 1, 1, 70000, 70000,
                                            0, 0, 70000, 70000, 1, 1, PARSEC_MATRIX_LOWER);
        fprintf(stderr, "tile_keys: a symmetric matrix of %d local tiles was accepted\n",
                dc.super.nb_local_tiles);
#else
        fprintf(stderr, "tile_keys: -s needs a build without PARSEC_64BIT_INDICES\n");
#endif  /* !defined(PARSEC_64BIT_INDICES) */
        return EXIT_FAILURE;
    }

    /* Keys that fit in 31 bits, in every build */
    check_kcyclic_all_tiles();
    check_block_cyclic("block-cyclic", 10, 9, 1000, 900, 0, 0, 1000, 900, 4, 2, 1, 1);
    check_block_cyclic("block-cyclic submatrix", 10, 9, 1000, 900, 20, 27, 700, 600, 4, 2, 1, 1);
    check_block_cyclic("k-cyclic", 10, 9, 1000, 900, 0, 0, 1000, 900, 2, 2, 3, 2);
    check_block_cyclic("k-cyclic submatrix", 10, 9, 1000, 900, 20, 27, 700, 600, 2, 2, 3, 2);
    check_sym("sym lower", 10, 10, 1000, 1000, 0, 1000, 1000, 2, 2, PARSEC_MATRIX_LOWER);
    check_sym("sym upper", 10, 10, 1000, 1000, 0, 1000, 1000, 2, 2, PARSEC_MATRIX_UPPER);
    check_sym("sym lower submatrix", 10, 10, 1000, 1000, 30, 700, 700, 2, 2, PARSEC_MATRIX_LOWER);
    check_sym("sym upper submatrix", 10, 10, 1000, 1000, 30, 700, 700, 2, 2, PARSEC_MATRIX_UPPER);
    check_sbc("sbc lower", 10, 10, 600, 600, 0, 600, 600, 3, 3, PARSEC_MATRIX_LOWER);
    check_sbc("sbc upper", 10, 10, 600, 600, 0, 600, 600, 3, 3, PARSEC_MATRIX_UPPER);
    check_sbc("sbc lower submatrix", 10, 10, 600, 600, 40, 500, 500, 3, 3, PARSEC_MATRIX_LOWER);
    check_sbc("sbc upper submatrix", 10, 10, 600, 600, 40, 500, 500, 3, 3, PARSEC_MATRIX_UPPER);
    check_tabular();

    /* Sizes that used to be computed in 32 bits, in every build */
    check_vector("vector", 10, 1000, 0, 1000, 1, 1, PARSEC_VECTOR_DISTRIB_COL);
    check_vector("sub-vector on 4 ranks", 10, 1000, 30, 900, 1, 4, PARSEC_VECTOR_DISTRIB_COL);
    check_int_max_rows();
    check_hash();
    check_io();
    check_triangle_extent();
    check_redistribute_bounds();

    if( large_keys ) {
        /* A tall matrix of 2^30 x 8 one-element tiles: tile column 2 starts
         * at key 2^31 and column 4 at 2^32. Rank 0 of a grid of 2^16 rows
         * holds 2^17 of its tiles. SBC keeps the upper triangle, whose
         * tiles all sit in the first 8 rows: its lower triangle would make
         * the initialization visit all 2^33 tiles. */
        const int lm = 1 << 30, P = 1 << 16;
        check_block_cyclic("block-cyclic, 2^33 tiles", 1, 1, lm, 8, 0, 0, lm, 8, P, 1, 1, 1);
        check_block_cyclic("block-cyclic submatrix, 2^33 tiles", 1, 1, lm, 8, P, 1, lm - P, 7, P, 1, 1, 1);
        check_block_cyclic("k-cyclic, 2^33 tiles", 1, 1, lm, 8, 0, 0, lm, 8, P / 2, 1, 2, 2);
        check_sym("sym lower, 2^33 tiles", 1, 1, lm, 8, 0, lm, 8, P, 1, PARSEC_MATRIX_LOWER);
        check_sbc("sbc upper, 2^33 tiles", 1, 1, lm, 8, 0, lm, 8, 1, 2, PARSEC_MATRIX_UPPER);
    }
#if defined(PARSEC_64BIT_INDICES)
    check_large_extents();
    check_redistribute_wide();
    check_taskpool_tile_indices();
    check_huge_tile_counts(0);
#endif  /* defined(PARSEC_64BIT_INDICES) */

    printf("tile_keys: %d tiles checked, %d errors\n", nb_checks, nb_errors);

    rc = parsec_tests_context_fini(&parsec);
    PARSEC_CHECK_ERROR(rc, "parsec_tests_context_fini");
    return (0 == nb_errors) ? EXIT_SUCCESS : EXIT_FAILURE;
}
