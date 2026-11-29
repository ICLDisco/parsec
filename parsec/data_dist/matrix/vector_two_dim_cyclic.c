/*
 * Copyright (c) 2009-2024 The University of Tennessee and The University
 *                         of Tennessee Research Foundation.  All rights
 *                         reserved.
 * Copyright (c) 2024-2026 NVIDIA Corporation.  All rights reserved.
 */

#include "parsec/parsec_config.h"
#include "parsec/parsec_internal.h"
#include "parsec/utils/debug.h"
#include "parsec/data_dist/matrix/matrix.h"
#include "parsec/data_dist/matrix/vector_two_dim_cyclic.h"
#include "parsec/data_dist/matrix/matrix_internal.h"
#include "parsec/vpmap.h"

static uint32_t vector_twoDBC_rank_of(parsec_data_collection_t* dc, ...);
static int32_t  vector_twoDBC_vpid_of(parsec_data_collection_t* dc, ...);
static parsec_data_t* vector_twoDBC_data_of(parsec_data_collection_t* dc, ...);
static uint32_t vector_twoDBC_rank_of_key(parsec_data_collection_t* dc, parsec_data_key_t key);
static int32_t  vector_twoDBC_vpid_of_key(parsec_data_collection_t* dc, parsec_data_key_t key);
static parsec_data_t* vector_twoDBC_data_of_key(parsec_data_collection_t* dc, parsec_data_key_t key);
static parsec_data_key_t vector_twoDBC_data_key(struct parsec_data_collection_s *desc, ...);
#if defined(PARSEC_64BIT_INDICES)
static uint32_t vector_twoDBC_rank_of_idx(parsec_data_collection_t* dc, int nb, const parsec_index_t *idx);
static int32_t  vector_twoDBC_vpid_of_idx(parsec_data_collection_t* dc, int nb, const parsec_index_t *idx);
static parsec_data_t* vector_twoDBC_data_of_idx(parsec_data_collection_t* dc, int nb, const parsec_index_t *idx);
static parsec_data_key_t vector_twoDBC_data_key_idx(parsec_data_collection_t* dc, int nb, const parsec_index_t *idx);
#endif  /* defined(PARSEC_64BIT_INDICES) */

static int      vector_twoDBC_key_to_string(struct parsec_data_collection_s * desc, parsec_data_key_t datakey, char * buffer, uint32_t buffer_size);

static inline int gcd(int a, int b){
    int x, y, t;
    x = a;
    y = b;
    while( y != 0 ) {
        t = y;
        y = x%y;
        x = t;
    }
    return x;
}

static inline int lcm(int a, int b) {
    return (a / gcd(a, b)) * b;
}

void parsec_vector_two_dim_cyclic_init( parsec_vector_two_dim_cyclic_t * dc,
                                 parsec_matrix_type_t mtype,
                                 enum parsec_vector_two_dim_cyclic_distrib_t distrib,
                                 int myrank,
                                 int mb,   /* Segment size                                           */
                                 parsec_matrix_extent_t lm, /* Global vector size (what is stored)   */
                                 parsec_matrix_extent_t i,  /* Staring point in the global vector    */
                                 parsec_matrix_extent_t m,  /* Sub-vector size (the one concerned by the computation) */
                                 int P, int Q )/* process process grid */
{
    int nodes = P*Q;
    parsec_data_collection_t *o = &(dc->super.super);

    /* Initialize the tiled_matrix descriptor */
    parsec_tiled_matrix_init( &(dc->super), mtype, PARSEC_MATRIX_TILE, parsec_matrix_block_cyclic_type,
                            nodes, myrank,
                            mb, 1, lm, 1, i, 0, m, 1 );
    dc->mat = NULL;  /* No data associated with the vector yet */

    parsec_grid_2Dcyclic_init(&dc->grid, myrank, P, Q, 1, 1, 0, 0);

    dc->super.nb_local_tiles = 0;
    dc->distrib = distrib;

    switch ( distrib ) {
    case PARSEC_VECTOR_DISTRIB_DIAG:
    {
        int pmq   = dc->grid.crank - dc->grid.rrank;
        int gcdpq = gcd( P, Q );
        int lcmpq = lcm( P, Q );

        dc->lcm = lcmpq;

        /*
         * Compute the number of segment stored locally
         * Segments are owned only if pmq is part of the corpse gcdZ.
         */
        if ( pmq % gcdpq == 0 ) {
            int drank = pmq;

            dc->super.nb_local_tiles = dc->super.lmt / lcmpq;

            /* Compute rank on the diagonal */
            while ( drank % Q != 0 ) {
                drank += Q;
            }
            drank = drank + dc->grid.rrank;

            if ( drank < (dc->super.lmt % lcmpq) )
                (dc->super.nb_local_tiles)++;
        }
    }
    break;

    case PARSEC_VECTOR_DISTRIB_ROW:
    {
        dc->lcm = Q;

        if ( dc->grid.rrank == 0 ) {
            dc->super.nb_local_tiles = dc->super.lmt / Q;

            if ( dc->grid.rrank < (dc->super.lmt % Q) )
                (dc->super.nb_local_tiles)++;
        }
    }
    break;

    case PARSEC_VECTOR_DISTRIB_COL:
    default:
        dc->lcm = P;

        if ( dc->grid.crank == 0 ) {
            dc->super.nb_local_tiles = dc->super.lmt / P;

            if ( dc->grid.crank < (dc->super.lmt % P) )
                (dc->super.nb_local_tiles)++;
        }
    }

    /* Update llm and lln */
    dc->super.llm = (parsec_matrix_extent_t)dc->super.nb_local_tiles * mb;
    dc->super.lln = 1;

    /* set the methods */
    o->rank_of     = vector_twoDBC_rank_of;
    o->vpid_of     = vector_twoDBC_vpid_of;
    o->data_of     = vector_twoDBC_data_of;
    o->rank_of_key = vector_twoDBC_rank_of_key;
    o->vpid_of_key = vector_twoDBC_vpid_of_key;
    o->data_of_key = vector_twoDBC_data_of_key;

    /* The default data_key reads two coordinates, a vector passes one */
    o->data_key      = vector_twoDBC_data_key;
    o->key_to_string = vector_twoDBC_key_to_string;
    o->key_dim       = NULL;
    o->key           = NULL;
#if defined(PARSEC_64BIT_INDICES)
    parsec_data_collection_set_idx(o, vector_twoDBC_data_key_idx, vector_twoDBC_rank_of_idx,
                                   vector_twoDBC_data_of_idx, vector_twoDBC_vpid_of_idx);
#endif  /* defined(PARSEC_64BIT_INDICES) */
    if( asprintf(&(o->key_dim), "(%" PARSEC_INDEX_PRI ")", dc->super.lmt) <= 0 ) {
        o->key_dim = NULL;
    }
    dc->super.data_map = (parsec_data_t**)calloc(dc->super.nb_local_tiles, sizeof(parsec_data_t*));

    PARSEC_DEBUG_VERBOSE(20, parsec_debug_output, "parsec_vector_two_dim_cyclic_init: \n"
            "      dc = %p, mtype = %d, nodes = %u, myrank = %d, \n"
            "      mb = %d, nb = %d, lm = %" PARSEC_MATRIX_EXTENT_PRI ", ln = %" PARSEC_MATRIX_EXTENT_PRI
            ", i = %" PARSEC_MATRIX_EXTENT_PRI ", j = %" PARSEC_MATRIX_EXTENT_PRI
            ", m = %" PARSEC_MATRIX_EXTENT_PRI ", n = %" PARSEC_MATRIX_EXTENT_PRI ", \n"
            "      kp = %d, kq = %d, P = %d, Q = %d",
            dc, dc->super.mtype, dc->super.super.nodes, dc->super.super.myrank,
            dc->super.mb, dc->super.nb,
            dc->super.lm, dc->super.ln,
            dc->super.i,  dc->super.j,
            dc->super.m,  dc->super.n,
            dc->grid.krows, dc->grid.kcols,
            P, Q);
}


/*
 *
 * Set of functions do not support k-cycling
 *
 * The *_global helpers take the segment index in the whole vector, i.e.
 * with the offset of the sub-vector already added. That index is also the
 * key of the segment.
 */
#if !defined(PARSEC_64BIT_INDICES)
static uint32_t vector_twoDBC_rank_of_global(const parsec_vector_two_dim_cyclic_t *dc,
                                             unsigned int m)
{
    unsigned int rr = 0;
    unsigned int cr = 0;

    /* P(rr, cr) has the tile, compute the rank*/
    if ( dc->distrib != PARSEC_VECTOR_DISTRIB_COL )
        rr = m % dc->grid.rows;

    if ( dc->distrib != PARSEC_VECTOR_DISTRIB_ROW )
        cr = m % dc->grid.cols;

    return rr * dc->grid.cols + cr;
}

static int32_t vector_twoDBC_vpid_of_global(const parsec_vector_two_dim_cyclic_t *dc, int m)
{
    int p, q, pq;
    int local_m = 0;
    int local_n = 0;
    int32_t vpid;

    /* If 1 VP, always return 0 */
    pq = parsec_vpmap_get_nb_vp();
    if ( pq == 1 )
        return 0;

    p = dc->grid.vp_p;
    q = dc->grid.vp_q;
    assert(p*q == pq);

#if defined(DISTRIBUTED)
    assert(dc->super.super.myrank == vector_twoDBC_rank_of_global(dc, m));
#endif

    /* Compute the local tile row */
    if ( dc->distrib != PARSEC_VECTOR_DISTRIB_COL )
        local_m = (m / dc->grid.rows) % p;

    if ( dc->distrib != PARSEC_VECTOR_DISTRIB_ROW )
        local_n = (m / dc->grid.cols) % q;

    vpid = local_m * q + local_n;

    assert( vpid < parsec_vpmap_get_nb_vp() );
    return vpid;
}

static parsec_data_t* vector_twoDBC_data_of_global(parsec_vector_two_dim_cyclic_t *dc, int m)
{
    size_t pos = 0;
    int local_m;

#if defined(DISTRIBUTED)
    assert(dc->super.super.myrank == vector_twoDBC_rank_of_global(dc, m));
#endif

    /* Compute the local tile row */
    assert( dc->super.bsiz == (size_t)dc->super.mb );

    local_m = m / dc->lcm;

    /* If mat allocated, set pos to the right position for each tile */
    if( NULL != dc->mat ) {
        pos = (size_t)local_m * (size_t)dc->super.mb;
        pos *= parsec_datadist_getsizeoftype(dc->super.mtype);
    }

    return parsec_tiled_matrix_create_data(&dc->super,
                                    (char*)dc->mat + pos,
                                    local_m, m);
}

/* Read the segment index of a call and add the offset of the sub-vector */
static inline int vector_twoDBC_global_index(const parsec_vector_two_dim_cyclic_t *dc, va_list ap)
{
    int m = (int)va_arg(ap, unsigned int);
    return m + PARSEC_TILED_MATRIX_TILE_OF(dc->super.i, dc->super.mb);
}

static uint32_t vector_twoDBC_rank_of(parsec_data_collection_t * desc, ...)
{
    parsec_vector_two_dim_cyclic_t *dc = (parsec_vector_two_dim_cyclic_t *)desc;
    va_list ap;
    int m;

    va_start(ap, desc);
    m = vector_twoDBC_global_index(dc, ap);
    va_end(ap);
    return vector_twoDBC_rank_of_global(dc, m);
}

static int32_t vector_twoDBC_vpid_of(parsec_data_collection_t *desc, ...)
{
    parsec_vector_two_dim_cyclic_t *dc = (parsec_vector_two_dim_cyclic_t *)desc;
    va_list ap;
    int m;

    /* If 1 VP, always return 0, without reading the coordinates */
    if( 1 == parsec_vpmap_get_nb_vp() )
        return 0;
    va_start(ap, desc);
    m = vector_twoDBC_global_index(dc, ap);
    va_end(ap);
    return vector_twoDBC_vpid_of_global(dc, m);
}

static parsec_data_t* vector_twoDBC_data_of(parsec_data_collection_t *desc, ...)
{
    parsec_vector_two_dim_cyclic_t *dc = (parsec_vector_two_dim_cyclic_t *)desc;
    va_list ap;
    int m;

    va_start(ap, desc);
    m = vector_twoDBC_global_index(dc, ap);
    va_end(ap);
    return vector_twoDBC_data_of_global(dc, m);
}

/* return a unique key (unique only for the specified parsec_dc) associated to a data */
static parsec_data_key_t vector_twoDBC_data_key(struct parsec_data_collection_s *desc, ...)
{
    parsec_vector_two_dim_cyclic_t *dc = (parsec_vector_two_dim_cyclic_t *)desc;
    va_list ap;
    int m;

    va_start(ap, desc);
    m = vector_twoDBC_global_index(dc, ap);
    va_end(ap);
    return (parsec_data_key_t)m;
}
#else
/*
 * With PARSEC_64BIT_INDICES: the typed calls, on parsec_index_t segment
 * indices, and the variadic calls on top of them. A vector reads the first
 * index of a call only, as the variadic calls do, so that a vector can be
 * passed where a matrix is expected and called with (m, 0).
 */
static uint32_t vector_twoDBC_rank_of_global(const parsec_vector_two_dim_cyclic_t *dc,
                                             parsec_index_t m)
{
    int rr = 0;
    int cr = 0;

    /* P(rr, cr) has the tile, compute the rank*/
    if ( dc->distrib != PARSEC_VECTOR_DISTRIB_COL )
        rr = PARSEC_INDEX_MOD(m, dc->grid.rows);

    if ( dc->distrib != PARSEC_VECTOR_DISTRIB_ROW )
        cr = PARSEC_INDEX_MOD(m, dc->grid.cols);

    return rr * dc->grid.cols + cr;
}

static int32_t vector_twoDBC_vpid_of_global(const parsec_vector_two_dim_cyclic_t *dc, parsec_index_t m)
{
    int p, q, pq;
    int local_m = 0;
    int local_n = 0;
    int32_t vpid;

    /* If 1 VP, always return 0 */
    pq = parsec_vpmap_get_nb_vp();
    if ( pq == 1 )
        return 0;

    p = dc->grid.vp_p;
    q = dc->grid.vp_q;
    assert(p*q == pq);

#if defined(DISTRIBUTED)
    assert(dc->super.super.myrank == vector_twoDBC_rank_of_global(dc, m));
#endif

    /* Compute the local tile row */
    if ( dc->distrib != PARSEC_VECTOR_DISTRIB_COL )
        local_m = PARSEC_INDEX_MOD(PARSEC_INDEX_DIV(m, dc->grid.rows), p);

    if ( dc->distrib != PARSEC_VECTOR_DISTRIB_ROW )
        local_n = PARSEC_INDEX_MOD(PARSEC_INDEX_DIV(m, dc->grid.cols), q);

    vpid = local_m * q + local_n;

    assert( vpid < parsec_vpmap_get_nb_vp() );
    return vpid;
}

static parsec_data_t* vector_twoDBC_data_of_global(parsec_vector_two_dim_cyclic_t *dc, parsec_index_t m)
{
    size_t pos = 0;
    parsec_index_t local_m;

#if defined(DISTRIBUTED)
    assert(dc->super.super.myrank == vector_twoDBC_rank_of_global(dc, m));
#endif

    /* Compute the local tile row */
    assert( dc->super.bsiz == (size_t)dc->super.mb );

    local_m = PARSEC_INDEX_DIV(m, dc->lcm);

    /* If mat allocated, set pos to the right position for each tile */
    if( NULL != dc->mat ) {
        pos = (size_t)local_m * (size_t)dc->super.mb;
        pos *= parsec_datadist_getsizeoftype(dc->super.mtype);
    }

    return parsec_tiled_matrix_create_data(&dc->super,
                                    (char*)dc->mat + pos,
                                    local_m, (parsec_data_key_t)m);
}

/* The segment index of a call, with the offset of the sub-vector added */
static inline parsec_index_t vector_twoDBC_global_index_idx(const parsec_vector_two_dim_cyclic_t *dc,
                                                            int nb, const parsec_index_t *idx)
{
    assert(nb >= 1); (void)nb;
    return idx[0] + PARSEC_TILED_MATRIX_TILE_OF(dc->super.i, dc->super.mb);
}

static uint32_t vector_twoDBC_rank_of_idx(parsec_data_collection_t *desc, int nb, const parsec_index_t *idx)
{
    parsec_vector_two_dim_cyclic_t *dc = (parsec_vector_two_dim_cyclic_t *)desc;
    return vector_twoDBC_rank_of_global(dc, vector_twoDBC_global_index_idx(dc, nb, idx));
}

static int32_t vector_twoDBC_vpid_of_idx(parsec_data_collection_t *desc, int nb, const parsec_index_t *idx)
{
    parsec_vector_two_dim_cyclic_t *dc = (parsec_vector_two_dim_cyclic_t *)desc;

    /* If 1 VP, always return 0 */
    if( 1 == parsec_vpmap_get_nb_vp() )
        return 0;
    return vector_twoDBC_vpid_of_global(dc, vector_twoDBC_global_index_idx(dc, nb, idx));
}

static parsec_data_t* vector_twoDBC_data_of_idx(parsec_data_collection_t *desc, int nb, const parsec_index_t *idx)
{
    parsec_vector_two_dim_cyclic_t *dc = (parsec_vector_two_dim_cyclic_t *)desc;
    return vector_twoDBC_data_of_global(dc, vector_twoDBC_global_index_idx(dc, nb, idx));
}

/* return a unique key (unique only for the specified parsec_dc) associated to a data */
static parsec_data_key_t vector_twoDBC_data_key_idx(parsec_data_collection_t *desc, int nb, const parsec_index_t *idx)
{
    parsec_vector_two_dim_cyclic_t *dc = (parsec_vector_two_dim_cyclic_t *)desc;
    return (parsec_data_key_t)vector_twoDBC_global_index_idx(dc, nb, idx);
}

PARSEC_DC_VARIADIC_FROM_IDX(vector_twoDBC_rank_of, uint32_t, vector_twoDBC_rank_of_idx, 1)
PARSEC_DC_VARIADIC_FROM_IDX(vector_twoDBC_vpid_of, int32_t, vector_twoDBC_vpid_of_idx, 1)
PARSEC_DC_VARIADIC_FROM_IDX(vector_twoDBC_data_of, parsec_data_t*, vector_twoDBC_data_of_idx, 1)
PARSEC_DC_VARIADIC_FROM_IDX(vector_twoDBC_data_key, parsec_data_key_t, vector_twoDBC_data_key_idx, 1)
#endif  /* !defined(PARSEC_64BIT_INDICES) */

static uint32_t vector_twoDBC_rank_of_key(parsec_data_collection_t *desc, parsec_data_key_t key)
{
    parsec_vector_two_dim_cyclic_t *dc = (parsec_vector_two_dim_cyclic_t *)desc;
    assert(key < (parsec_data_key_t)dc->super.lmt);
#if defined(PARSEC_64BIT_INDICES)
    return vector_twoDBC_rank_of_global(dc, (parsec_index_t)key);
#else
    return vector_twoDBC_rank_of_global(dc, (unsigned int)key);
#endif  /* defined(PARSEC_64BIT_INDICES) */
}

static int32_t vector_twoDBC_vpid_of_key(parsec_data_collection_t *desc, parsec_data_key_t key)
{
    parsec_vector_two_dim_cyclic_t *dc = (parsec_vector_two_dim_cyclic_t *)desc;
    assert(key < (parsec_data_key_t)dc->super.lmt);
    return vector_twoDBC_vpid_of_global(dc, (parsec_index_t)key);
}

static parsec_data_t* vector_twoDBC_data_of_key(parsec_data_collection_t *desc, parsec_data_key_t key)
{
    parsec_vector_two_dim_cyclic_t *dc = (parsec_vector_two_dim_cyclic_t *)desc;
    assert(key < (parsec_data_key_t)dc->super.lmt);
    return vector_twoDBC_data_of_global(dc, (parsec_index_t)key);
}

/* return a string meaningful for profiling about data */
static int
vector_twoDBC_key_to_string(struct parsec_data_collection_s* desc, parsec_data_key_t datakey,
                            char * buffer, uint32_t buffer_size)
{
    int res;
    (void)desc;

    res = snprintf(buffer, buffer_size, "(%"PRIu64")", datakey);
    if (res < 0) {
        printf("error in key_to_string for data collection (%"PRIu64") key: %"PRIu64"\n", desc->dc_id, datakey);
    }
    return res;
}
