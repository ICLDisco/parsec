/*
 * Copyright (c) 2026      The University of Tennessee and The University
 *                         of Tennessee Research Foundation.  All rights
 *                         reserved.
 */

/*
 * Tile keys of the tiled matrix collections.
 *
 * For every distribution, the key data_key() gives a tile, the key data_of()
 * stores in the tile, and the tile data_of_key() finds must agree, and the
 * key must be the tile's position n * lmt + m in the whole matrix. The
 * collections own no memory (mat stays NULL) and the test plays rank 0 of a
 * process grid of any size, so one process can look at very large matrices.
 *
 * Keys of 2^31 and more need PARSEC_TILED_MATRIX_64BIT: those cases run in
 * such builds, and with -L in the others, where they show the 32-bit keys.
 */

#include "parsec/runtime.h"
#include "parsec/data_distribution.h"
#include "parsec/data_dist/matrix/two_dim_rectangle_cyclic.h"
#include "parsec/data_dist/matrix/sym_two_dim_rectangle_cyclic.h"
#include "parsec/data_dist/matrix/sbc.h"
#include "parsec/utils/debug.h"
#include "tests/tests_runtime.h"
#include <inttypes.h>
#include <stdio.h>
#include <stdlib.h>
#include <string.h>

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

static void check_sym(const char *name, int mb, int nb, int lm, int ln,
                      int P, int Q, int uplo)
{
    parsec_matrix_sym_block_cyclic_t dc;
    parsec_matrix_sym_block_cyclic_init(&dc, TYPE, 0, mb, nb, lm, ln,
                                        0, 0, lm, ln, P, Q, uplo);
    check_columns(name, &dc.super, uplo);
    parsec_tiled_matrix_destroy(&dc.super);
}

static void check_sbc(const char *name, int mb, int nb, int lm, int ln,
                      int nodes, int r, int uplo)
{
    parsec_matrix_sbc_t dc;
    if( PARSEC_SUCCESS != parsec_matrix_sbc_init(&dc, TYPE, 0, mb, nb, lm, ln,
                                                 0, 0, lm, ln, nodes, r, uplo) ) {
        nb_errors++;
        fprintf(stderr, "%s: parsec_matrix_sbc_init failed\n", name);
        return;
    }
    check_columns(name, &dc.super, uplo);
    parsec_tiled_matrix_destroy(&dc.super);
}

int main(int argc, char *argv[])
{
    parsec_context_t *parsec;
    int rc, rank = 0, world = 1, i;
    int pargc = 0;
    char **pargv = NULL;
#if defined(PARSEC_TILED_MATRIX_64BIT)
    int large_keys = 1;
#else
    int large_keys = 0;
#endif  /* defined(PARSEC_TILED_MATRIX_64BIT) */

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
        fprintf(stderr, "usage: %s [-L] [-- parsec options]\n"
                "  -L  check keys of 2^31 and more even without PARSEC_TILED_MATRIX_64BIT\n",
                argv[0]);
        return EXIT_FAILURE;
    }

    rc = parsec_tests_context_init(1, PARSEC_TEST_THREAD_SERIALIZED,
                                   &pargc, &pargv, &parsec, &rank, &world);
    PARSEC_CHECK_ERROR(rc, "parsec_tests_context_init");

    /* Keys that fit in 31 bits, in every build */
    check_kcyclic_all_tiles();
    check_block_cyclic("block-cyclic", 10, 9, 1000, 900, 0, 0, 1000, 900, 4, 2, 1, 1);
    check_block_cyclic("block-cyclic submatrix", 10, 9, 1000, 900, 20, 27, 700, 600, 4, 2, 1, 1);
    check_block_cyclic("k-cyclic", 10, 9, 1000, 900, 0, 0, 1000, 900, 2, 2, 3, 2);
    check_block_cyclic("k-cyclic submatrix", 10, 9, 1000, 900, 20, 27, 700, 600, 2, 2, 3, 2);
    check_sym("sym lower", 10, 10, 1000, 1000, 2, 2, PARSEC_MATRIX_LOWER);
    check_sym("sym upper", 10, 10, 1000, 1000, 2, 2, PARSEC_MATRIX_UPPER);
    check_sbc("sbc lower", 10, 10, 600, 600, 3, 3, PARSEC_MATRIX_LOWER);
    check_sbc("sbc upper", 10, 10, 600, 600, 3, 3, PARSEC_MATRIX_UPPER);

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
        check_sym("sym lower, 2^33 tiles", 1, 1, lm, 8, P, 1, PARSEC_MATRIX_LOWER);
        check_sbc("sbc upper, 2^33 tiles", 1, 1, lm, 8, 1, 2, PARSEC_MATRIX_UPPER);
    }

    printf("tile_keys: %d tiles checked, %d errors\n", nb_checks, nb_errors);

    rc = parsec_tests_context_fini(&parsec);
    PARSEC_CHECK_ERROR(rc, "parsec_tests_context_fini");
    return (0 == nb_errors) ? EXIT_SUCCESS : EXIT_FAILURE;
}
