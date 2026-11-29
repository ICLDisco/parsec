/*
 * Copyright (c) 2009-2022 The University of Tennessee and The University
 *                         of Tennessee Research Foundation.  All rights
 *                         reserved.
 */

#include "parsec/parsec_config.h"
#include "parsec/data_dist/matrix/matrix.h"
#include "parsec/data_dist/matrix/subtile.h"
#include "parsec/data_dist/matrix/matrix_internal.h"

static uint32_t      subtile_rank_of(parsec_data_collection_t* dc, ...);
static int32_t       subtile_vpid_of(parsec_data_collection_t* dc, ...);
static parsec_data_t* subtile_data_of(parsec_data_collection_t* dc, ...);
static uint32_t      subtile_rank_of_key(parsec_data_collection_t* dc, parsec_data_key_t key);
static int32_t       subtile_vpid_of_key(parsec_data_collection_t* dc, parsec_data_key_t key);
static parsec_data_t* subtile_data_of_key(parsec_data_collection_t* dc, parsec_data_key_t key);
#if defined(PARSEC_64BIT_INDICES)
static uint32_t      subtile_rank_of_idx(parsec_data_collection_t* dc, int nb, const parsec_index_t *idx);
static int32_t       subtile_vpid_of_idx(parsec_data_collection_t* dc, int nb, const parsec_index_t *idx);
static parsec_data_t* subtile_data_of_idx(parsec_data_collection_t* dc, int nb, const parsec_index_t *idx);
#endif  /* defined(PARSEC_64BIT_INDICES) */

subtile_desc_t *subtile_desc_create( const parsec_tiled_matrix_t *tdesc,
                                     parsec_index_t mt, parsec_index_t nt,   /* Tile in tdesc */
                                     int mb, int nb,   /* sub-tiles size  */
                                     int i,  int j,    /* Starting point in the tile */
                                     int m,  int n)    /* Submatrix size (the one concerned by the computation) */
{
    subtile_desc_t *sdesc = (subtile_desc_t*)malloc( sizeof(subtile_desc_t) );
    parsec_data_collection_t *o = &(sdesc->super.super);
    (void)mt; (void)nt;

    /* Initialize the tiled_matrix descriptor */
    parsec_tiled_matrix_init( &(sdesc->super), tdesc->mtype, PARSEC_MATRIX_LAPACK, 0,
                            tdesc->super.nodes, tdesc->super.myrank,
                            mb, nb, BLKLDD( tdesc, mt ), tdesc->nb,
                            i, j, m, n );

    parsec_tiled_matrix_check_local_tiles((int64_t)sdesc->super.lmt * sdesc->super.lnt);
    sdesc->super.nb_local_tiles = (parsec_matrix_tile_count_t)sdesc->super.lmt * sdesc->super.lnt;
    sdesc->super.data_map = (parsec_data_t**)calloc(sdesc->super.nb_local_tiles, sizeof(parsec_data_t*));

    sdesc->mat = NULL;  /* No data associated with the matrix yet */
    //sdesc->mat  = tdesc->super.data_of( (parsec_data_collection_t*)tdesc, mt, nt );
    sdesc->vpid = 0;

    /* set the methods */
    o->rank_of      = subtile_rank_of;
    o->vpid_of      = subtile_vpid_of;
    o->data_of      = subtile_data_of;
    o->rank_of_key  = subtile_rank_of_key;
    o->vpid_of_key  = subtile_vpid_of_key;
    o->data_of_key  = subtile_data_of_key;
#if defined(PARSEC_64BIT_INDICES)
    parsec_data_collection_set_idx(o, NULL, subtile_rank_of_idx, subtile_data_of_idx, subtile_vpid_of_idx);
#endif  /* defined(PARSEC_64BIT_INDICES) */

    /* Memory is already registered at direct upper level */
    o->register_memory   = NULL;
    o->unregister_memory = NULL;

    return sdesc;
}

static inline void subtile_key_to_coordinates(parsec_data_collection_t *desc, parsec_data_key_t key, parsec_index_t *m, parsec_index_t *n)
{
    parsec_index_t _m, _n;
    parsec_tiled_matrix_t *tdesc;

    tdesc = (parsec_tiled_matrix_t *)desc;

    _m = key % tdesc->lmt;
    _n = key / tdesc->lmt;
    *m = _m - PARSEC_TILED_MATRIX_TILE_OF(tdesc->i, tdesc->mb);
    *n = _n - PARSEC_TILED_MATRIX_TILE_OF(tdesc->j, tdesc->nb);
}

/*
 *
 * Set of functions do not support k-cycling
 *
 */
#if !defined(PARSEC_64BIT_INDICES)
static uint32_t subtile_rank_of(parsec_data_collection_t * desc, ...)
{
    return desc->myrank;
}
#endif  /* !defined(PARSEC_64BIT_INDICES) */

static uint32_t subtile_rank_of_key(parsec_data_collection_t *desc, parsec_data_key_t key)
{
    (void)key;
    return desc->myrank;
}

#if !defined(PARSEC_64BIT_INDICES)
static int32_t subtile_vpid_of(parsec_data_collection_t *desc, ...)
{
    return ((subtile_desc_t*)desc)->vpid;
}
#endif  /* !defined(PARSEC_64BIT_INDICES) */

static int32_t subtile_vpid_of_key(parsec_data_collection_t *desc, parsec_data_key_t key)
{
    (void)key;
    return ((subtile_desc_t*)desc)->vpid;
}

#if !defined(PARSEC_64BIT_INDICES)
static parsec_data_t* subtile_data_of(parsec_data_collection_t *desc, ...)
{
    int m, n;
    parsec_matrix_tile_count_t position;
    size_t pos = 0;
    va_list ap;
    subtile_desc_t * sdesc;
    sdesc = (subtile_desc_t *)desc;

    /* Get coordinates */
    va_start(ap, desc);
    m = (int)va_arg(ap, unsigned int);
    n = (int)va_arg(ap, unsigned int);
    va_end(ap);

    /* Offset by (i,j) to translate (m,n) in the global matrix */
    m += PARSEC_TILED_MATRIX_TILE_OF(sdesc->super.i, sdesc->super.mb);
    n += PARSEC_TILED_MATRIX_TILE_OF(sdesc->super.j, sdesc->super.nb);

    position = (parsec_matrix_tile_count_t)sdesc->super.lmt * n + m;

    /* If mat allocated, set pos to the right position for each tile */
    if( NULL != sdesc->mat ) {
        pos = ((size_t)n * (size_t)sdesc->super.nb) * (size_t)sdesc->super.lm
            +  (size_t)m * (size_t)sdesc->super.mb;
        pos *= parsec_datadist_getsizeoftype(sdesc->super.mtype);
    }

    return parsec_tiled_matrix_create_data( &sdesc->super,
                                     (char*)sdesc->mat + pos,
                                     position, position );
}
#endif  /* !defined(PARSEC_64BIT_INDICES) */

static parsec_data_t* subtile_data_of_key(parsec_data_collection_t *desc, parsec_data_key_t key)
{
    PARSEC_DC_CALL_OF_KEY(subtile_key_to_coordinates, subtile_data_of_idx,
                          subtile_data_of, desc, key);
}

#if defined(PARSEC_64BIT_INDICES)
/*
 * With PARSEC_64BIT_INDICES: the typed calls, on parsec_index_t tile
 * indices, and the variadic calls on top of them.
 */
static uint32_t subtile_rank_of_idx(parsec_data_collection_t *desc, int nb, const parsec_index_t *idx)
{
    assert(2 == nb); (void)nb; (void)idx;
    return desc->myrank;
}

static int32_t subtile_vpid_of_idx(parsec_data_collection_t *desc, int nb, const parsec_index_t *idx)
{
    assert(2 == nb); (void)nb; (void)idx;
    return ((subtile_desc_t*)desc)->vpid;
}

static parsec_data_t* subtile_data_of_idx(parsec_data_collection_t *desc, int nb, const parsec_index_t *idx)
{
    subtile_desc_t *sdesc = (subtile_desc_t *)desc;
    parsec_index_t m = idx[0], n = idx[1];
    parsec_matrix_tile_count_t position;
    size_t pos = 0;

    assert(2 == nb); (void)nb;
    /* Offset by (i,j) to translate (m,n) in the global matrix */
    m += PARSEC_TILED_MATRIX_TILE_OF(sdesc->super.i, sdesc->super.mb);
    n += PARSEC_TILED_MATRIX_TILE_OF(sdesc->super.j, sdesc->super.nb);

    position = (parsec_matrix_tile_count_t)sdesc->super.lmt * n + m;

    /* If mat allocated, set pos to the right position for each tile */
    if( NULL != sdesc->mat ) {
        pos = ((size_t)n * (size_t)sdesc->super.nb) * (size_t)sdesc->super.lm
            +  (size_t)m * (size_t)sdesc->super.mb;
        pos *= parsec_datadist_getsizeoftype(sdesc->super.mtype);
    }

    return parsec_tiled_matrix_create_data( &sdesc->super,
                                     (char*)sdesc->mat + pos,
                                     position, position );
}

PARSEC_DC_VARIADIC_FROM_IDX(subtile_rank_of, uint32_t, subtile_rank_of_idx, 2)
PARSEC_DC_VARIADIC_FROM_IDX(subtile_vpid_of, int32_t, subtile_vpid_of_idx, 2)
PARSEC_DC_VARIADIC_FROM_IDX(subtile_data_of, parsec_data_t*, subtile_data_of_idx, 2)
#endif  /* defined(PARSEC_64BIT_INDICES) */
