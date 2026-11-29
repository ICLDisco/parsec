/*
 * Copyright (c) 2009-2023 The University of Tennessee and The University
 *                         of Tennessee Research Foundation.  All rights
 *                         reserved.
 */

#include "parsec/parsec_config.h"
#include "parsec/parsec_internal.h"
#include "parsec/utils/debug.h"

#include <stdlib.h>
#include <stdio.h>
#ifdef PARSEC_HAVE_STRING_H
#include <string.h>
#endif
#ifdef PARSEC_HAVE_LIMITS_H
#include <limits.h>
#endif
#include <assert.h>
#ifdef PARSEC_HAVE_ERRNO_H
#include <errno.h>
#endif
#ifdef PARSEC_HAVE_STDARG_H
#include <stdarg.h>
#endif
#include <stdint.h>
#include <inttypes.h>
#include <math.h>

#include <assert.h>
#include "parsec/data_dist/matrix/matrix.h"
#include "parsec/data_dist/matrix/sym_two_dim_rectangle_cyclic.h"
#include "parsec/data_dist/matrix/matrix_internal.h"
#include "parsec/mca/device/device.h"
#include "parsec/vpmap.h"
#include "parsec/data.h"

#if !defined(UINT_MAX)
#define UINT_MAX (~0UL)
#endif

#if defined(PARSEC_64BIT_INDICES)
static uint32_t sym_twoDBC_rank_of_idx(parsec_data_collection_t* dc, int nb, const parsec_index_t *idx);
static int32_t sym_twoDBC_vpid_of_idx(parsec_data_collection_t* dc, int nb, const parsec_index_t *idx);
static parsec_data_t* sym_twoDBC_data_of_idx(parsec_data_collection_t* dc, int nb, const parsec_index_t *idx);
#endif  /* defined(PARSEC_64BIT_INDICES) */

static int sym_twoDBC_memory_register(parsec_data_collection_t* desc, parsec_device_module_t* device)
{
    parsec_matrix_sym_block_cyclic_t * sym_twodbc = (parsec_matrix_sym_block_cyclic_t *)desc;
    if( NULL == sym_twodbc->mat ) {
        return PARSEC_SUCCESS;
    }
    return device->memory_register(device, desc,
                                   sym_twodbc->mat,
                                   ((size_t)sym_twodbc->super.nb_local_tiles * (size_t)sym_twodbc->super.bsiz *
                                   (size_t)parsec_datadist_getsizeoftype(sym_twodbc->super.mtype)));
}

static int sym_twoDBC_memory_unregister(parsec_data_collection_t* desc, parsec_device_module_t* device)
{
    parsec_matrix_sym_block_cyclic_t * sym_twodbc = (parsec_matrix_sym_block_cyclic_t *)desc;
    if( NULL == sym_twodbc->mat ) {
        return PARSEC_SUCCESS;
    }
    return device->memory_unregister(device, desc, sym_twodbc->mat);
}

#if !defined(PARSEC_64BIT_INDICES)
static uint32_t sym_twoDBC_rank_of(parsec_data_collection_t * desc, ...)
{
    int cr, m, n;
    int rr;
    int res;
    va_list ap;
    parsec_matrix_sym_block_cyclic_t * dc;
    dc = (parsec_matrix_sym_block_cyclic_t *)desc;

    /* Get coordinates */
    va_start(ap, desc);
    m = va_arg(ap, unsigned int);
    n = va_arg(ap, unsigned int);
    va_end(ap);

    /* Assert using local info */
    assert( m < dc->super.mt );
    assert( n < dc->super.nt );

    /* Offset by (i,j) to translate (m,n) in the global matrix */
    m += PARSEC_TILED_MATRIX_TILE_OF(dc->super.i, dc->super.mb);
    n += PARSEC_TILED_MATRIX_TILE_OF(dc->super.j, dc->super.nb);

    assert( m < dc->super.lmt );
    assert( n < dc->super.lnt );

    assert( (dc->uplo == PARSEC_MATRIX_LOWER && m>=n) ||
            (dc->uplo == PARSEC_MATRIX_UPPER && n>=m) );
    if ( ((dc->uplo == PARSEC_MATRIX_LOWER) && (m < n)) ||
         ((dc->uplo == PARSEC_MATRIX_UPPER) && (m > n)) )
    {
        return UINT_MAX;
    }

    /* for tile (m,n), first find coordinate of process in
     process grid which possess the tile in block cyclic dist */
    rr = m % dc->grid.rows;
    cr = n % dc->grid.cols;

    /* P(rr, cr) has the tile, compute the mpi rank*/
    res = rr * dc->grid.cols + cr;

    return res;
}
#endif  /* !defined(PARSEC_64BIT_INDICES) */

static void sym_twoDBC_key_to_coordinates(parsec_data_collection_t *desc, parsec_data_key_t key, parsec_index_t *m, parsec_index_t *n)
{
    parsec_index_t _m, _n;
    parsec_tiled_matrix_t * dc;

    dc = (parsec_tiled_matrix_t *)desc;

    _m = key % dc->lmt;
    _n = key / dc->lmt;
    *m = _m - PARSEC_TILED_MATRIX_TILE_OF(dc->i, dc->mb);
    *n = _n - PARSEC_TILED_MATRIX_TILE_OF(dc->j, dc->nb);
}

static uint32_t sym_twoDBC_rank_of_key(parsec_data_collection_t *desc, parsec_data_key_t key)
{
    PARSEC_DC_CALL_OF_KEY(sym_twoDBC_key_to_coordinates, sym_twoDBC_rank_of_idx,
                          sym_twoDBC_rank_of, desc, key);
}

#if !defined(PARSEC_64BIT_INDICES)
static parsec_data_t* sym_twoDBC_data_of(parsec_data_collection_t *desc, ...)
{
    int m, n;
    size_t position;
    parsec_matrix_sym_block_cyclic_t * dc;
    size_t pos = 0;
    va_list ap;

    dc = (parsec_matrix_sym_block_cyclic_t *)desc;

    /* Get coordinates */
    va_start(ap, desc);
    m = (int)va_arg(ap, unsigned int);
    n = (int)va_arg(ap, unsigned int);
    va_end(ap);

    /* Assert using local info: rank_of applies the (i,j) offset itself */
    assert( m < dc->super.mt );
    assert( n < dc->super.nt );

#if defined(DISTRIBUTED)
    assert(desc->myrank == desc->rank_of(desc, m, n));
#endif

    /* Offset by (i,j) to translate (m,n) in the global matrix */
    m += PARSEC_TILED_MATRIX_TILE_OF(dc->super.i, dc->super.mb);
    n += PARSEC_TILED_MATRIX_TILE_OF(dc->super.j, dc->super.nb);

    assert( dc->super.storage == PARSEC_MATRIX_TILE );
    assert( (dc->uplo == PARSEC_MATRIX_LOWER && m>=n) ||
            (dc->uplo == PARSEC_MATRIX_UPPER && n>=m) );

    position = parsec_matrix_sym_block_cyclic_coord2pos(dc, m, n);

    /* If mat allocated, set pos to the right position for each tile */
    if( NULL != dc->mat )
        pos = position;

    assert( position < (size_t)dc->super.nb_local_tiles );
    return parsec_tiled_matrix_create_data( &dc->super,
                                     (char*)dc->mat + pos * dc->super.bsiz * parsec_datadist_getsizeoftype(dc->super.mtype),
                                     (parsec_matrix_tile_count_t)position, PARSEC_TILED_MATRIX_TILE_KEY(&dc->super, m, n) );
}
#endif  /* !defined(PARSEC_64BIT_INDICES) */

static parsec_data_t* sym_twoDBC_data_of_key(parsec_data_collection_t *desc, parsec_data_key_t key)
{
    PARSEC_DC_CALL_OF_KEY(sym_twoDBC_key_to_coordinates, sym_twoDBC_data_of_idx,
                          sym_twoDBC_data_of, desc, key);
}

#if !defined(PARSEC_64BIT_INDICES)
static int32_t sym_twoDBC_vpid_of(parsec_data_collection_t *desc, ...)
{
    int m, n, p, q, pq;
    int local_m, local_n;
    parsec_matrix_sym_block_cyclic_t * dc;
    va_list ap;
    int32_t vpid;
    dc = (parsec_matrix_sym_block_cyclic_t *)desc;

    pq = parsec_vpmap_get_nb_vp();
    if ( pq == 1 )
        return 0;

    q = dc->grid.vp_q;
    p = dc->grid.vp_p;
    assert(p*q == pq);


    /* Get coordinates */
    va_start(ap, desc);
    m = (int)va_arg(ap, unsigned int);
    n = (int)va_arg(ap, unsigned int);
    va_end(ap);

    /* Assert using local info: rank_of applies the (i,j) offset itself */
    assert( m < dc->super.mt );
    assert( n < dc->super.nt );

#if defined(DISTRIBUTED)
    assert(desc->myrank == desc->rank_of(desc, m, n));
#endif

    /* Offset by (i,j) to translate (m,n) in the global matrix */
    m += PARSEC_TILED_MATRIX_TILE_OF(dc->super.i, dc->super.mb);
    n += PARSEC_TILED_MATRIX_TILE_OF(dc->super.j, dc->super.nb);

    assert( (dc->uplo == PARSEC_MATRIX_LOWER && m>=n) ||
            (dc->uplo == PARSEC_MATRIX_UPPER && n>=m) );

    /* Compute the local tile row */
    local_m = m / dc->grid.rows;
    assert( (m % dc->grid.rows) == dc->grid.rrank );

    /* Compute the local column */
    local_n = n / dc->grid.cols;
    assert( (n % dc->grid.cols) == dc->grid.crank );

    vpid = (local_n % q) * p + (local_m % p);
    assert( vpid < parsec_vpmap_get_nb_vp() );
    return vpid;
}
#endif  /* !defined(PARSEC_64BIT_INDICES) */

static int32_t sym_twoDBC_vpid_of_key(parsec_data_collection_t *desc, parsec_data_key_t key)
{
    PARSEC_DC_CALL_OF_KEY(sym_twoDBC_key_to_coordinates, sym_twoDBC_vpid_of_idx,
                          sym_twoDBC_vpid_of, desc, key);
}

#if defined(PARSEC_64BIT_INDICES)
/*
 * With PARSEC_64BIT_INDICES: the typed calls, on parsec_index_t tile
 * indices, and the variadic calls on top of them.
 */
static uint32_t sym_twoDBC_rank_of_idx(parsec_data_collection_t *desc, int nb, const parsec_index_t *idx)
{
    parsec_matrix_sym_block_cyclic_t *dc = (parsec_matrix_sym_block_cyclic_t *)desc;
    parsec_index_t m = idx[0], n = idx[1];
    int rr, cr;

    assert(2 == nb); (void)nb;
    /* Assert using local info */
    assert( m < dc->super.mt );
    assert( n < dc->super.nt );

    /* Offset by (i,j) to translate (m,n) in the global matrix */
    m += PARSEC_TILED_MATRIX_TILE_OF(dc->super.i, dc->super.mb);
    n += PARSEC_TILED_MATRIX_TILE_OF(dc->super.j, dc->super.nb);

    assert( m < dc->super.lmt );
    assert( n < dc->super.lnt );

    assert( (dc->uplo == PARSEC_MATRIX_LOWER && m>=n) ||
            (dc->uplo == PARSEC_MATRIX_UPPER && n>=m) );
    if ( ((dc->uplo == PARSEC_MATRIX_LOWER) && (m < n)) ||
         ((dc->uplo == PARSEC_MATRIX_UPPER) && (m > n)) )
    {
        return UINT_MAX;
    }

    /* for tile (m,n), first find coordinate of process in
     process grid which possess the tile in block cyclic dist */
    rr = PARSEC_INDEX_MOD(m, dc->grid.rows);
    cr = PARSEC_INDEX_MOD(n, dc->grid.cols);

    /* P(rr, cr) has the tile, compute the mpi rank*/
    return rr * dc->grid.cols + cr;
}

static parsec_data_t* sym_twoDBC_data_of_idx(parsec_data_collection_t *desc, int nb, const parsec_index_t *idx)
{
    parsec_matrix_sym_block_cyclic_t *dc = (parsec_matrix_sym_block_cyclic_t *)desc;
    parsec_index_t m = idx[0], n = idx[1];
    size_t position;
    size_t pos = 0;

    assert(2 == nb); (void)nb;
    /* Assert using local info: rank_of applies the (i,j) offset itself */
    assert( m < dc->super.mt );
    assert( n < dc->super.nt );

#if defined(DISTRIBUTED)
    assert(desc->myrank == sym_twoDBC_rank_of_idx(desc, 2, idx));
#endif

    /* Offset by (i,j) to translate (m,n) in the global matrix */
    m += PARSEC_TILED_MATRIX_TILE_OF(dc->super.i, dc->super.mb);
    n += PARSEC_TILED_MATRIX_TILE_OF(dc->super.j, dc->super.nb);

    assert( dc->super.storage == PARSEC_MATRIX_TILE );
    assert( (dc->uplo == PARSEC_MATRIX_LOWER && m>=n) ||
            (dc->uplo == PARSEC_MATRIX_UPPER && n>=m) );

    position = parsec_matrix_sym_block_cyclic_coord2pos(dc, m, n);

    /* If mat allocated, set pos to the right position for each tile */
    if( NULL != dc->mat )
        pos = position;

    assert( position < (size_t)dc->super.nb_local_tiles );
    return parsec_tiled_matrix_create_data( &dc->super,
                                     (char*)dc->mat + pos * dc->super.bsiz * parsec_datadist_getsizeoftype(dc->super.mtype),
                                     (parsec_matrix_tile_count_t)position, PARSEC_TILED_MATRIX_TILE_KEY(&dc->super, m, n) );
}

static int32_t sym_twoDBC_vpid_of_idx(parsec_data_collection_t *desc, int nb, const parsec_index_t *idx)
{
    parsec_matrix_sym_block_cyclic_t *dc = (parsec_matrix_sym_block_cyclic_t *)desc;
    parsec_index_t m = idx[0], n = idx[1], local_m, local_n;
    int p, q, pq;
    int32_t vpid;

    assert(2 == nb); (void)nb;
    pq = parsec_vpmap_get_nb_vp();
    if ( pq == 1 )
        return 0;

    q = dc->grid.vp_q;
    p = dc->grid.vp_p;
    assert(p*q == pq);

    /* Assert using local info: rank_of applies the (i,j) offset itself */
    assert( m < dc->super.mt );
    assert( n < dc->super.nt );

#if defined(DISTRIBUTED)
    assert(desc->myrank == sym_twoDBC_rank_of_idx(desc, 2, idx));
#endif

    /* Offset by (i,j) to translate (m,n) in the global matrix */
    m += PARSEC_TILED_MATRIX_TILE_OF(dc->super.i, dc->super.mb);
    n += PARSEC_TILED_MATRIX_TILE_OF(dc->super.j, dc->super.nb);

    assert( (dc->uplo == PARSEC_MATRIX_LOWER && m>=n) ||
            (dc->uplo == PARSEC_MATRIX_UPPER && n>=m) );

    /* Compute the local tile row */
    local_m = PARSEC_INDEX_DIV(m, dc->grid.rows);
    assert( PARSEC_INDEX_MOD(m, dc->grid.rows) == dc->grid.rrank );

    /* Compute the local column */
    local_n = PARSEC_INDEX_DIV(n, dc->grid.cols);
    assert( PARSEC_INDEX_MOD(n, dc->grid.cols) == dc->grid.crank );

    vpid = PARSEC_INDEX_MOD(local_n, q) * p + PARSEC_INDEX_MOD(local_m, p);
    assert( vpid < parsec_vpmap_get_nb_vp() );
    return vpid;
}

PARSEC_DC_VARIADIC_FROM_IDX(sym_twoDBC_rank_of, uint32_t, sym_twoDBC_rank_of_idx, 2)
PARSEC_DC_VARIADIC_FROM_IDX(sym_twoDBC_vpid_of, int32_t, sym_twoDBC_vpid_of_idx, 2)
PARSEC_DC_VARIADIC_FROM_IDX(sym_twoDBC_data_of, parsec_data_t*, sym_twoDBC_data_of_idx, 2)
#endif  /* defined(PARSEC_64BIT_INDICES) */

void parsec_matrix_sym_block_cyclic_init(parsec_matrix_sym_block_cyclic_t * dc,
                                   parsec_matrix_type_t mtype,
                                   int myrank,
                                   int mb,   int nb,   /* Tile size */
                                   parsec_matrix_extent_t lm, parsec_matrix_extent_t ln, /* Global matrix size (what is stored)*/
                                   parsec_matrix_extent_t i,  parsec_matrix_extent_t j,  /* Staring point in the global matrix */
                                   parsec_matrix_extent_t m,  parsec_matrix_extent_t n,  /* Submatrix size (the one concerned by the computation */
                                   int P,    int Q,    /* process process grid */
                                   parsec_matrix_uplo_t uplo )
{
    parsec_index_t nb_elem;
    int64_t total;
    int nodes = P*Q;
    /* Initialize the tiled_matrix descriptor */
    parsec_data_collection_t *o = &(dc->super.super);

    parsec_tiled_matrix_init( &(dc->super), mtype, PARSEC_MATRIX_TILE,
                            parsec_matrix_sym_block_cyclic_type,
                            nodes, myrank,
                            mb, nb, lm, ln, i, j, m, n );
    dc->mat = NULL;  /* No data associated with the matrix yet */

    o->rank_of     = sym_twoDBC_rank_of;
    o->rank_of_key = sym_twoDBC_rank_of_key;
    o->vpid_of     = sym_twoDBC_vpid_of;
    o->vpid_of_key = sym_twoDBC_vpid_of_key;
    o->data_of     = sym_twoDBC_data_of;
    o->data_of_key = sym_twoDBC_data_of_key;
#if defined(PARSEC_64BIT_INDICES)
    parsec_data_collection_set_idx(o, NULL, sym_twoDBC_rank_of_idx, sym_twoDBC_data_of_idx, sym_twoDBC_vpid_of_idx);
#endif  /* defined(PARSEC_64BIT_INDICES) */

    o->register_memory   = sym_twoDBC_memory_register;
    o->unregister_memory = sym_twoDBC_memory_unregister;

    if(nodes < P) {
        parsec_warning("Block Cyclic Distribution:\tThere are not enough nodes (%d) to make a process grid with P=%d", nodes, P);
        P = nodes;
    }
    if(nodes != P*Q)
        parsec_warning("Block Cyclic Distribution:\tNumber of nodes %d doesn't match the process grid %dx%d", nodes, P, Q);
    parsec_grid_2Dcyclic_init(&dc->grid, myrank, P, Q, 1, 1, 0, 0);

    /* Extra parameters */
    dc->uplo = uplo;

    /* find the number of tiles this process will handle */
    total = 0; /* number of tiles handled by the process */
    if ( uplo == PARSEC_MATRIX_LOWER ) {
        int64_t column = dc->grid.crank; /* tile column considered */
        parsec_index_t nb_elem_col = (dc->super.lmt) / (dc->grid.rows); //nb of tile associated to that proc in a full column
        if( (dc->super.lmt) % (dc->grid.rows) > dc->grid.rrank )
            nb_elem_col++;

        /* for each column of tiles in memory before searched element, compute the number of tile for displacement */
        while(column < dc->super.lnt)
        {
            nb_elem = (parsec_index_t)(column / (dc->grid.rows));
            if ( (column % (dc->grid.rows)) > dc->grid.rrank)
                nb_elem++;

            total += (nb_elem_col - nb_elem);
            column += dc->grid.cols;
        }
    } else { /* Upper */
        int64_t row = dc->grid.rrank; /* tile row considered */
        parsec_index_t nb_elem_row = (dc->super.lnt) / (dc->grid.cols); //nb of tile associated to that proc in a full row
        if( (dc->super.lnt) % (dc->grid.cols) > dc->grid.crank )
            nb_elem_row++;

        /* for each row of tiles in memory before searched element, compute the number of tile for displacement */
        while(row < dc->super.lmt)
        {
            nb_elem = (parsec_index_t)(row / (dc->grid.cols));
            if ( (row % (dc->grid.cols)) > dc->grid.crank)
                nb_elem++;

            total += (nb_elem_row - nb_elem);
            row += dc->grid.rows;
        }
    }

    parsec_tiled_matrix_check_local_tiles(total);
    dc->super.nb_local_tiles = total;
    dc->super.data_map = (parsec_data_t**)calloc(dc->super.nb_local_tiles, sizeof(parsec_data_t*));
}

size_t parsec_matrix_sym_block_cyclic_coord2pos(
    parsec_matrix_sym_block_cyclic_t *dc,
    parsec_index_t m,
    parsec_index_t n)
{
    size_t pos;
    parsec_index_t nb_elem, nb_elem_col, column;

    pos = 0; /* current position (as number of tile) in the buffer */
    column = dc->grid.crank; /* tile column considered */

    /**********************************/
    if(dc->uplo == PARSEC_MATRIX_LOWER ) {
        nb_elem_col = PARSEC_INDEX_DIV(dc->super.lmt, dc->grid.rows); //nb of tile associated to that proc in a full column
        if( PARSEC_INDEX_MOD(dc->super.lmt, dc->grid.rows) > dc->grid.rrank )
            nb_elem_col++;

        while(column != n) {
            /* for each column of tiles in memory before searched element, compute the number of tile for displacement */
            nb_elem = (parsec_index_t)PARSEC_INDEX_DIV(column, dc->grid.rows);
            if ( PARSEC_INDEX_MOD(column, dc->grid.rows) > dc->grid.rrank)
                nb_elem++;

            pos += (nb_elem_col - nb_elem);
            column += dc->grid.cols;
        }

        pos += PARSEC_INDEX_DIV(m - n, dc->grid.rows);
    } else {
        while(column != n) {
            /* for each column of tiles in memory before searched element, compute the number of tile for displacement */
            nb_elem = PARSEC_INDEX_DIV(column + 1, dc->grid.rows);
            if ( PARSEC_INDEX_MOD(column + 1, dc->grid.rows) > dc->grid.rrank)
                nb_elem++;

            pos += nb_elem;
            column += dc->grid.cols;
        }

        pos += PARSEC_INDEX_DIV(m, dc->grid.rows);
    }
    return pos;
}
