/*
 * Copyright (c) 2009-2023 The University of Tennessee and The University
 *                         of Tennessee Research Foundation.  All rights
 *                         reserved.
 */

#include "parsec/parsec_config.h"
#include "parsec/parsec_internal.h"
#include "parsec/utils/debug.h"
#include "parsec/data_dist/matrix/matrix.h"
#include "parsec/data_dist/matrix/two_dim_rectangle_cyclic.h"
#include "parsec/data_dist/matrix/matrix_internal.h"
#include "parsec/mca/device/device.h"
#include "parsec/vpmap.h"

static uint32_t twoDBC_rank_of(parsec_data_collection_t* dc, ...);
static int32_t twoDBC_vpid_of(parsec_data_collection_t* dc, ...);
static parsec_data_t* twoDBC_data_of(parsec_data_collection_t* dc, ...);
static uint32_t twoDBC_rank_of_key(parsec_data_collection_t* dc, parsec_data_key_t key);
static int32_t twoDBC_vpid_of_key(parsec_data_collection_t* dc, parsec_data_key_t key);
static parsec_data_t* twoDBC_data_of_key(parsec_data_collection_t* dc, parsec_data_key_t key);

static uint32_t twoDBC_kview_rank_of(parsec_data_collection_t* dc, ...);
static int32_t twoDBC_kview_vpid_of(parsec_data_collection_t* dc, ...);
static parsec_data_t* twoDBC_kview_data_of(parsec_data_collection_t* dc, ...);
static uint32_t twoDBC_kview_rank_of_key(parsec_data_collection_t* dc, parsec_data_key_t key);
static int32_t twoDBC_kview_vpid_of_key(parsec_data_collection_t* dc, parsec_data_key_t key);
static parsec_data_t* twoDBC_kview_data_of_key(parsec_data_collection_t* dc, parsec_data_key_t key);

#if !PARSEC_KCYCLIC_WITH_VIEW
static uint32_t twoDBC_kcyclic_rank_of(parsec_data_collection_t* dc, ...);
static int32_t twoDBC_kcyclic_vpid_of(parsec_data_collection_t* dc, ...);
static parsec_data_t* twoDBC_kcyclic_data_of(parsec_data_collection_t* dc, ...);
static uint32_t twoDBC_kcyclic_rank_of_key(parsec_data_collection_t* dc, parsec_data_key_t key);
static int32_t twoDBC_kcyclic_vpid_of_key(parsec_data_collection_t* dc, parsec_data_key_t key);
static parsec_data_t* twoDBC_kcyclic_data_of_key(parsec_data_collection_t* dc, parsec_data_key_t key);
#endif

#if defined(PARSEC_64BIT_INDICES)
static uint32_t twoDBC_rank_of_idx(parsec_data_collection_t* dc, int nb, const parsec_index_t *idx);
static int32_t twoDBC_vpid_of_idx(parsec_data_collection_t* dc, int nb, const parsec_index_t *idx);
static parsec_data_t* twoDBC_data_of_idx(parsec_data_collection_t* dc, int nb, const parsec_index_t *idx);
static uint32_t twoDBC_kview_rank_of_idx(parsec_data_collection_t* dc, int nb, const parsec_index_t *idx);
static int32_t twoDBC_kview_vpid_of_idx(parsec_data_collection_t* dc, int nb, const parsec_index_t *idx);
static parsec_data_t* twoDBC_kview_data_of_idx(parsec_data_collection_t* dc, int nb, const parsec_index_t *idx);
#if !PARSEC_KCYCLIC_WITH_VIEW
static uint32_t twoDBC_kcyclic_rank_of_idx(parsec_data_collection_t* dc, int nb, const parsec_index_t *idx);
static int32_t twoDBC_kcyclic_vpid_of_idx(parsec_data_collection_t* dc, int nb, const parsec_index_t *idx);
static parsec_data_t* twoDBC_kcyclic_data_of_idx(parsec_data_collection_t* dc, int nb, const parsec_index_t *idx);
#endif /* PARSEC_KCYCLIC_WITH_VIEW */
#endif  /* defined(PARSEC_64BIT_INDICES) */

static int twoDBC_memory_register(parsec_data_collection_t* desc, parsec_device_module_t* device)
{
    parsec_matrix_block_cyclic_t * twodbc = (parsec_matrix_block_cyclic_t *)desc;
    if( (NULL == twodbc->mat ) || (twodbc->super.nb_local_tiles == 0)) {
        return PARSEC_SUCCESS;
    }
    return device->memory_register(device, desc,
                                   twodbc->mat,
                                   ((size_t)twodbc->super.llm * (size_t)twodbc->super.lln *
                                   (size_t)parsec_datadist_getsizeoftype(twodbc->super.mtype)));
}

static int twoDBC_memory_unregister(parsec_data_collection_t* desc, parsec_device_module_t* device)
{
    parsec_matrix_block_cyclic_t * twodbc = (parsec_matrix_block_cyclic_t *)desc;
    if( (NULL == twodbc->mat ) || (twodbc->super.nb_local_tiles == 0)) {
        return PARSEC_SUCCESS;
    }
    return device->memory_unregister(device, desc, twodbc->mat);
}


void parsec_matrix_block_cyclic_lapack_init(parsec_matrix_block_cyclic_t * dc,
                               parsec_matrix_type_t mtype,
                               parsec_matrix_storage_t storage,
                               int myrank,
                               int mb,   int nb,   /* Tile size */
                               parsec_matrix_extent_t lm, parsec_matrix_extent_t ln, /* Global matrix size (what is stored)*/
                               parsec_matrix_extent_t i,  parsec_matrix_extent_t j,  /* Staring point in the global matrix */
                               parsec_matrix_extent_t m,  parsec_matrix_extent_t n,  /* Submatrix size (the one concerned by the computation */
                               int P,    int Q,    /* process process grid */
                               int kp,   int kq,   /* k-cyclicity */
                               int ip,   int jq,   /* starting point on the process grid */
                               parsec_matrix_extent_t mloc, parsec_matrix_extent_t nloc){/* number of local rows and cols of the matrix */

    assert(storage == PARSEC_MATRIX_LAPACK);
#if defined(PARSEC_64BIT_INDICES)
    /* mloc is the leading dimension of the local storage, an int below */
    parsec_tiled_matrix_check_int("the local leading dimension (mloc) of LAPACK storage", mloc);
#endif  /* defined(PARSEC_64BIT_INDICES) */

    parsec_matrix_block_cyclic_init(dc,
                              mtype,
                              storage,
                              myrank,
                              mb, nb,  /* Tile size */
                              lm, ln,  /* Global matrix size (what is stored)*/
                              i,  j,   /* Staring point in the global matrix */
                              m,  n,   /* Submatrix size (the one concerned by the computation */
                              P,  Q,   /* process process grid */
                              kp, kq,  /* k-cyclicity */
                              ip, jq); /* starting point on the process grid */

    parsec_tiled_matrix_t *tdesc = &(dc->super);
    tdesc->lln = nloc;
    tdesc->llm = mloc;

    /* Generate default dtt for LAPACK storage */
    parsec_data_collection_t *o = (parsec_data_collection_t*)tdesc;
    parsec_datatype_t elem_dt = PARSEC_DATATYPE_NULL;
    ptrdiff_t extent;
    parsec_translate_matrix_type( tdesc->mtype, &elem_dt );
    parsec_type_free(&o->default_dtt);
    /* Default type is MBxNB if we have enough rows&cols */
    if( PARSEC_SUCCESS != parsec_matrix_define_datatype(&o->default_dtt, elem_dt,
                                              PARSEC_MATRIX_FULL, 1 /*diag*/,
                                              (tdesc->mb > tdesc->m ? tdesc->m : tdesc->mb),
                                              (tdesc->nb > tdesc->n ? tdesc->n : tdesc->nb),
                                              (int)tdesc->llm/*ld*/,
                                              -1/*resized*/, &extent)){
        parsec_fatal("Unable to create a datatype for the data collection.");
    }
}

void parsec_matrix_block_cyclic_init(parsec_matrix_block_cyclic_t * dc,
                               parsec_matrix_type_t mtype,
                               parsec_matrix_storage_t storage,
                               int myrank,
                               int mb,    int nb,   /* Tile size */
                               parsec_matrix_extent_t lm, parsec_matrix_extent_t ln, /* Global matrix size (what is stored)*/
                               parsec_matrix_extent_t i,  parsec_matrix_extent_t j,  /* Staring point in the global matrix */
                               parsec_matrix_extent_t m,  parsec_matrix_extent_t n,  /* Submatrix size (the one concerned by the computation */
                               int P,     int Q,    /* process process grid */
                               int kp,    int kq,   /* k-cyclicity */
                               int ip,    int jq)   /* starting point on the process grid */
{
    int64_t temp;  /* steps past lmt (lnt) before the loops end */
    int nodes = P*Q;
    parsec_data_collection_t *o     = &(dc->super.super);
    parsec_tiled_matrix_t *tdesc = &(dc->super);

    /* Initialize the tiled_matrix descriptor */
    parsec_tiled_matrix_init( tdesc, mtype, storage, parsec_matrix_block_cyclic_type,
                                 nodes, myrank,
                                 mb, nb, lm, ln, i, j, m, n );
    dc->mat = NULL;  /* No data associated with the matrix yet */

#if !PARSEC_KCYCLIC_WITH_VIEW
    parsec_grid_2Dcyclic_init(&dc->grid, myrank, P, Q, kp, kq, ip, jq);
#else
    parsec_grid_2Dcyclic_init(&dc->grid, myrank, P, Q, 1, 1, ip, jq);
#endif /* PARSEC_KCYCLIC_WITH_VIEW */

    if(storage == PARSEC_MATRIX_LAPACK) {
        tdesc->slm = tdesc->sln = 0;
    }

    /* Compute the number of rows handled by the local process */
    dc->nb_elem_r = 0;
    temp = (int64_t)dc->grid.rrank * dc->grid.krows; /* row coordinate of the first tile to handle */
    while( temp < tdesc->lmt ) {
        if(storage == PARSEC_MATRIX_LAPACK) {
            tdesc->slm += temp == 0          ? ((i % mb) == 0 ? mb : mb - i) /* first row */
                        : temp == tdesc->lmt ? ( m % mb)                     /* last row */
                        : mb; /* middle row */
        }
        if( (temp + (dc->grid.krows)) < tdesc->lmt ) {
            dc->nb_elem_r += (dc->grid.krows);
            temp += ((int64_t)(dc->grid.rows) * (dc->grid.krows));
            continue;
        }
        dc->nb_elem_r += (parsec_index_t)((tdesc->lmt) - temp);
        break;
    }

    /* Compute the number of columns handled by the local process */
    dc->nb_elem_c = 0;
    temp = (int64_t)dc->grid.crank * dc->grid.kcols;
    while( temp < tdesc->lnt ) {
        if(storage == PARSEC_MATRIX_LAPACK) {
            tdesc->sln += temp == 0          ? ((j % nb) == 0 ? nb : nb - j) /* first col */
                        : temp == tdesc->lnt ? ( n % nb)                     /* last col*/
                        : nb; /* middle col*/
        }
        if( (temp + (dc->grid.kcols)) < tdesc->lnt ) {
            dc->nb_elem_c += (dc->grid.kcols);
            temp += (int64_t)(dc->grid.cols) * (dc->grid.kcols);
            continue;
        }
        dc->nb_elem_c += (parsec_index_t)((tdesc->lnt) - temp);
        break;
    }

    /* If rows or cols are 0, then no elements, set
     * both to 0.
     * */
    if(dc->nb_elem_r == 0) dc->nb_elem_c = 0;
    if(dc->nb_elem_c == 0) dc->nb_elem_r = 0;
    /* Total number of tiles stored locally */
    parsec_tiled_matrix_check_local_tiles((int64_t)dc->nb_elem_r * dc->nb_elem_c);
    tdesc->nb_local_tiles = (parsec_matrix_tile_count_t)dc->nb_elem_r * dc->nb_elem_c;
    tdesc->data_map = (parsec_data_t**)calloc(tdesc->nb_local_tiles, sizeof(parsec_data_t*));

    /* Update llm and lln */
    if(storage != PARSEC_MATRIX_LAPACK) {
        tdesc->slm = tdesc->llm = (parsec_matrix_extent_t)dc->nb_elem_r * mb;
        tdesc->sln = tdesc->lln = (parsec_matrix_extent_t)dc->nb_elem_c * nb;
    }

    /* set the methods */
    if( (kp == 1) && (kq == 1) ) {
        o->rank_of      = twoDBC_rank_of;
        o->vpid_of      = twoDBC_vpid_of;
        o->data_of      = twoDBC_data_of;
        o->rank_of_key  = twoDBC_rank_of_key;
        o->vpid_of_key  = twoDBC_vpid_of_key;
        o->data_of_key  = twoDBC_data_of_key;
#if defined(PARSEC_64BIT_INDICES)
        parsec_data_collection_set_idx(o, NULL, twoDBC_rank_of_idx, twoDBC_data_of_idx, twoDBC_vpid_of_idx);
#endif  /* defined(PARSEC_64BIT_INDICES) */
    } else {
#if !PARSEC_KCYCLIC_WITH_VIEW
        o->rank_of      = twoDBC_kcyclic_rank_of;
        o->vpid_of      = twoDBC_kcyclic_vpid_of;
        o->data_of      = twoDBC_kcyclic_data_of;
        o->rank_of_key  = twoDBC_kcyclic_rank_of_key;
        o->vpid_of_key  = twoDBC_kcyclic_vpid_of_key;
        o->data_of_key  = twoDBC_kcyclic_data_of_key;
#if defined(PARSEC_64BIT_INDICES)
        parsec_data_collection_set_idx(o, NULL, twoDBC_kcyclic_rank_of_idx, twoDBC_kcyclic_data_of_idx, twoDBC_kcyclic_vpid_of_idx);
#endif  /* defined(PARSEC_64BIT_INDICES) */
#else
        parsec_matrix_block_cyclic_kview(dc, dc, kp, kq);
#endif /* PARSEC_KCYCLIC_WITH_VIEW */
    }
    o->register_memory   = twoDBC_memory_register;
    o->unregister_memory = twoDBC_memory_unregister;

    PARSEC_DEBUG_VERBOSE(20, parsec_debug_output, "parsec_matrix_block_cyclic_init: \n"
           "      dc = %p, mtype = %d, nodes = %u, myrank = %d, \n"
           "      mb = %d, nb = %d, lm = %" PARSEC_MATRIX_EXTENT_PRI ", ln = %" PARSEC_MATRIX_EXTENT_PRI
           ", i = %" PARSEC_MATRIX_EXTENT_PRI ", j = %" PARSEC_MATRIX_EXTENT_PRI
           ", m = %" PARSEC_MATRIX_EXTENT_PRI ", n = %" PARSEC_MATRIX_EXTENT_PRI ", \n"
           "      mt = %d, nt = %d, lmt = %d, lnt = %d, llm = %" PARSEC_MATRIX_EXTENT_PRI ", lln = %" PARSEC_MATRIX_EXTENT_PRI
           ", slm = %" PARSEC_MATRIX_EXTENT_PRI ", sln = %" PARSEC_MATRIX_EXTENT_PRI ", nb_local_tile = %" PARSEC_MATRIX_TILE_COUNT_PRI " \n"
           "      kp = %d, kq = %d, ip = %d, jq = %d, P = %d, Q = %d, rowrank %d, colrank %d",
           dc, tdesc->mtype, tdesc->super.nodes,
           tdesc->super.myrank,
           tdesc->mb, tdesc->nb,
           tdesc->lm, tdesc->ln,
           tdesc->i,  tdesc->j,
           tdesc->m,  tdesc->n,
           tdesc->mt, tdesc->nt,
           tdesc->lmt, tdesc->lnt,
           tdesc->llm, tdesc->lln,
           tdesc->slm, tdesc->sln,
           tdesc->nb_local_tiles,
           dc->grid.krows, dc->grid.kcols,
           dc->grid.ip, dc->grid.jq,
           dc->grid.rows, dc->grid.cols,
           dc->grid.rrank, dc->grid.crank);
}

void parsec_matrix_block_cyclic_key2coords(parsec_data_collection_t *desc,
                                                   parsec_data_key_t key,
                                                   parsec_index_t *m, parsec_index_t *n)
{
    parsec_index_t _m, _n;
    parsec_tiled_matrix_t * dc;

    dc = (parsec_tiled_matrix_t *)desc;

    _m = key % dc->lmt;
    _n = key / dc->lmt;
    *m = _m - PARSEC_TILED_MATRIX_TILE_OF(dc->i, dc->mb);
    *n = _n - PARSEC_TILED_MATRIX_TILE_OF(dc->j, dc->nb);
}

/*
 *
 * Set of functions with no k-cyclicity support
 *
 */
#if !defined(PARSEC_64BIT_INDICES)
static uint32_t twoDBC_rank_of(parsec_data_collection_t * desc, ...)
{
    int cr, m, n;
    int rr;
    int res;
    va_list ap;
    parsec_matrix_block_cyclic_t * dc = (parsec_matrix_block_cyclic_t *)desc;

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

    /* P(rr, cr) has the tile, compute the mpi rank*/
    rr = (m % dc->grid.rows + dc->grid.ip) % dc->grid.rows;
    cr = (n % dc->grid.cols + dc->grid.jq) % dc->grid.cols;
    res = rr * dc->grid.cols + cr;

    return res;
}
#endif  /* !defined(PARSEC_64BIT_INDICES) */

static uint32_t twoDBC_rank_of_key(parsec_data_collection_t *desc, parsec_data_key_t key)
{
    PARSEC_DC_CALL_OF_KEY(parsec_matrix_block_cyclic_key2coords, twoDBC_rank_of_idx,
                          twoDBC_rank_of, desc, key);
}

#if !defined(PARSEC_64BIT_INDICES)
static int32_t twoDBC_vpid_of(parsec_data_collection_t *desc, ...)
{
    int m, n, p, q, pq;
    int local_m, local_n;
    parsec_matrix_block_cyclic_t * dc;
    va_list ap;
    int32_t vpid;
    dc = (parsec_matrix_block_cyclic_t *)desc;

    /* If 1 VP, always return 0 */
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

    /* Assert using local info */
    assert( m < dc->super.mt );
    assert( n < dc->super.nt );

#if defined(DISTRIBUTED)
    assert(desc->myrank == desc->rank_of(desc, m, n));
#endif

    /* Offset by (i,j) to translate (m,n) in the global matrix */
    m += PARSEC_TILED_MATRIX_TILE_OF(dc->super.i, dc->super.mb);
    n += PARSEC_TILED_MATRIX_TILE_OF(dc->super.j, dc->super.nb);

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

static int32_t twoDBC_vpid_of_key(parsec_data_collection_t *desc, parsec_data_key_t key)
{
    PARSEC_DC_CALL_OF_KEY(parsec_matrix_block_cyclic_key2coords, twoDBC_vpid_of_idx,
                          twoDBC_vpid_of, desc, key);
}

#if !defined(PARSEC_64BIT_INDICES)
static inline parsec_matrix_tile_count_t
twoDBC_coordinates_to_position(parsec_matrix_block_cyclic_t *dc, int m, int n){
    parsec_matrix_tile_count_t position;
    int local_m, local_n;

    /* Compute the local tile row */
    local_m = m / dc->grid.rows;
    assert( (m % dc->grid.rows) == dc->grid.rrank );

    /* Compute the local column */
    local_n = n / dc->grid.cols;
    assert( (n % dc->grid.cols) == dc->grid.crank );

    assert(dc->nb_elem_r <= dc->super.lmt);
    position = (parsec_matrix_tile_count_t)dc->nb_elem_r * local_n + local_m;

    return position;
}

static parsec_data_t* twoDBC_data_of(parsec_data_collection_t *desc, ...)
{
    int m, n;
    parsec_matrix_tile_count_t position;
    size_t pos = 0;
    va_list ap;
    parsec_matrix_block_cyclic_t * dc;
    dc = (parsec_matrix_block_cyclic_t *)desc;

    /* Get coordinates */
    va_start(ap, desc);
    m = (int)va_arg(ap, unsigned int);
    n = (int)va_arg(ap, unsigned int);
    va_end(ap);

    /* Assert using local info */
    assert( m < dc->super.mt );
    assert( n < dc->super.nt );

#if defined(DISTRIBUTED)
    assert(desc->myrank == desc->rank_of(desc, m, n));
#endif

    /* Offset by (i,j) to translate (m,n) in the global matrix */
    m += PARSEC_TILED_MATRIX_TILE_OF(dc->super.i, dc->super.mb);
    n += PARSEC_TILED_MATRIX_TILE_OF(dc->super.j, dc->super.nb);

    position = twoDBC_coordinates_to_position(dc, m, n);

    /* If mat allocated, set pos to the right position for each tile */
    if( NULL != dc->mat ) {
        if( dc->super.storage == PARSEC_MATRIX_TILE ) {
            pos = position;
            pos *= (size_t)dc->super.bsiz;
        } else {
            int local_m = m / dc->grid.rows;
            int local_n = n / dc->grid.cols;
            pos = (((size_t)local_n) * ((size_t)dc->super.nb)) * ((size_t)dc->super.llm)
                +  ((size_t)local_m) * ((size_t)dc->super.mb);
        }
    }

    return parsec_tiled_matrix_create_data( &dc->super,
                                     (char*)dc->mat + pos * parsec_datadist_getsizeoftype(dc->super.mtype),
                                     position, PARSEC_TILED_MATRIX_TILE_KEY(&dc->super, m, n) );
}
#endif  /* !defined(PARSEC_64BIT_INDICES) */

static parsec_data_t* twoDBC_data_of_key(parsec_data_collection_t *desc, parsec_data_key_t key)
{
    PARSEC_DC_CALL_OF_KEY(parsec_matrix_block_cyclic_key2coords, twoDBC_data_of_idx,
                          twoDBC_data_of, desc, key);
}

/****
 * Set of functions with a pseudo k-cyclic view of the distribution
 ****/

void parsec_matrix_block_cyclic_kview( parsec_matrix_block_cyclic_t* target,
                                           parsec_matrix_block_cyclic_t* origin,
                                           int kp, int kq )
{
    assert( (origin->grid.krows == 1) && (origin->grid.kcols == 1) );
    *target = *origin;
    target->grid.krows = kp;
    target->grid.kcols = kq;
    target->super.super.rank_of     = twoDBC_kview_rank_of;
    target->super.super.data_of     = twoDBC_kview_data_of;
    target->super.super.vpid_of     = twoDBC_kview_vpid_of;
    target->super.super.rank_of_key = twoDBC_kview_rank_of_key;
    target->super.super.data_of_key = twoDBC_kview_data_of_key;
    target->super.super.vpid_of_key = twoDBC_kview_vpid_of_key;
#if defined(PARSEC_64BIT_INDICES)
    parsec_data_collection_set_idx(&target->super.super, NULL, twoDBC_kview_rank_of_idx,
                                   twoDBC_kview_data_of_idx, twoDBC_kview_vpid_of_idx);
#endif  /* defined(PARSEC_64BIT_INDICES) */
}

#if !defined(PARSEC_64BIT_INDICES)
static inline unsigned int kview_compute_m(parsec_matrix_block_cyclic_t* desc, unsigned int m)
{
    unsigned int p, ps, mt;
    p = desc->grid.rows;
    ps = desc->grid.krows;
    mt = desc->super.mt;
    do {
        m = m-m%(p*ps) + (m%ps)*p + (m/ps)%p;
    } while(m >= mt);
    return m;
}

static inline unsigned int kview_compute_n(parsec_matrix_block_cyclic_t* desc, unsigned int n)
{
    unsigned int q, qs, nt;
    q = desc->grid.cols;
    qs = desc->grid.kcols;
    nt = desc->super.nt;
    do {
        n = n-n%(q*qs) + (n%qs)*q + (n/qs)%q;
    } while(n >= nt);
    return n;
}

static uint32_t twoDBC_kview_rank_of(parsec_data_collection_t* dc, ...)
{
    unsigned int m, n, sm, sn;
    parsec_matrix_block_cyclic_t* desc = (parsec_matrix_block_cyclic_t*)dc;
    va_list ap;
    va_start(ap, dc);
    m = va_arg(ap, unsigned int);
    n = va_arg(ap, unsigned int);
    va_end(ap);
    sm = kview_compute_m(desc, m);
    sn = kview_compute_n(desc, n);
    return twoDBC_rank_of(dc, sm, sn);
}

#endif  /* !defined(PARSEC_64BIT_INDICES) */

static uint32_t twoDBC_kview_rank_of_key(parsec_data_collection_t *desc, parsec_data_key_t key)
{
    PARSEC_DC_CALL_OF_KEY(parsec_matrix_block_cyclic_key2coords, twoDBC_kview_rank_of_idx,
                          twoDBC_kview_rank_of, desc, key);
}

#if !defined(PARSEC_64BIT_INDICES)
static int32_t twoDBC_kview_vpid_of(parsec_data_collection_t* dc, ...)
{
    unsigned int m, n;
    parsec_matrix_block_cyclic_t* desc = (parsec_matrix_block_cyclic_t*)dc;
    va_list ap;
    va_start(ap, dc);
    m = va_arg(ap, unsigned int);
    n = va_arg(ap, unsigned int);
    va_end(ap);
    m = kview_compute_m(desc, m);
    n = kview_compute_n(desc, n);
    return twoDBC_vpid_of(dc, m, n);
}
#endif  /* !defined(PARSEC_64BIT_INDICES) */

static int32_t twoDBC_kview_vpid_of_key(parsec_data_collection_t *desc, parsec_data_key_t key)
{
    PARSEC_DC_CALL_OF_KEY(parsec_matrix_block_cyclic_key2coords, twoDBC_kview_vpid_of_idx,
                          twoDBC_kview_vpid_of, desc, key);
}

#if !defined(PARSEC_64BIT_INDICES)
static parsec_data_t* twoDBC_kview_data_of(parsec_data_collection_t* dc, ...)
{
    unsigned int m, n;
    parsec_matrix_block_cyclic_t* desc = (parsec_matrix_block_cyclic_t*)dc;
    va_list ap;
    va_start(ap, dc);
    m = va_arg(ap, unsigned int);
    n = va_arg(ap, unsigned int);
    va_end(ap);
    m = kview_compute_m(desc, m);
    n = kview_compute_n(desc, n);
    return twoDBC_data_of(dc, m, n);
}
#endif  /* !defined(PARSEC_64BIT_INDICES) */

static parsec_data_t* twoDBC_kview_data_of_key(parsec_data_collection_t *desc, parsec_data_key_t key)
{
    PARSEC_DC_CALL_OF_KEY(parsec_matrix_block_cyclic_key2coords, twoDBC_kview_data_of_idx,
                          twoDBC_kview_data_of, desc, key);
}

#if !PARSEC_KCYCLIC_WITH_VIEW
/*
 *
 * Set of functions with k-cyclicity support
 *
 */
#if !defined(PARSEC_64BIT_INDICES)
static uint32_t twoDBC_kcyclic_rank_of(parsec_data_collection_t * desc, ...)
{
    unsigned int stc, cr, m, n;
    unsigned int str, rr;
    unsigned int res;
    va_list ap;
    parsec_matrix_block_cyclic_t * dc;
    dc = (parsec_matrix_block_cyclic_t *)desc;

    /* Get coordinates */
    va_start(ap, desc);
    m = va_arg(ap, unsigned int);
    n = va_arg(ap, unsigned int);
    va_end(ap);

    /* Offset by (i,j) to translate (m,n) in the global matrix */
    m += PARSEC_TILED_MATRIX_TILE_OF(dc->super.i, dc->super.mb);
    n += PARSEC_TILED_MATRIX_TILE_OF(dc->super.j, dc->super.nb);

    /* for tile (m,n), first find coordinate of process in
       process grid which possess the tile in block cyclic dist */
    /* (m,n) is in k-cyclic tile (str, stc)*/
    str = m / dc->grid.krows;
    stc = n / dc->grid.kcols;

    /* P(rr, cr) has the tile, compute the mpi rank*/
    rr = (str % dc->grid.rows + dc->grid.ip) % dc->grid.rows;
    cr = (stc % dc->grid.cols + dc->grid.jq) % dc->grid.cols;
    res = rr * dc->grid.cols + cr;

    /* printf("tile (%d, %d) belongs to process %d [%d,%d] in a grid of %dx%d\n", */
    /*            m, n, res, rr, cr, dc->grid.rows, dc->grid.cols); */
    return res;
}
#endif  /* !defined(PARSEC_64BIT_INDICES) */

static uint32_t twoDBC_kcyclic_rank_of_key(parsec_data_collection_t *desc, parsec_data_key_t key)
{
    PARSEC_DC_CALL_OF_KEY(parsec_matrix_block_cyclic_key2coords, twoDBC_kcyclic_rank_of_idx,
                          twoDBC_kcyclic_rank_of, desc, key);
}

#if !defined(PARSEC_64BIT_INDICES)
static int32_t twoDBC_kcyclic_vpid_of(parsec_data_collection_t *desc, ...)
{
    int m, n, p, q, pq;
    int local_m, local_n;
    parsec_matrix_block_cyclic_t * dc;
    va_list ap;
    int32_t vpid;
    dc = (parsec_matrix_block_cyclic_t *)desc;

    /* If no vp, always return 0 */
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

    /* Assert using local info */
#if defined(DISTRIBUTED)
    assert(desc->myrank == desc->rank_of(desc, m, n));
#endif

    /* Offset by (i,j) to translate (m,n) in the global matrix */
    m += PARSEC_TILED_MATRIX_TILE_OF(dc->super.i, dc->super.mb);
    n += PARSEC_TILED_MATRIX_TILE_OF(dc->super.j, dc->super.nb);

    /* Compute the local tile row */
    local_m = ( m / (dc->grid.krows * dc->grid.rows) ) * dc->grid.krows;
    m = m % (dc->grid.krows * dc->grid.rows);
    assert( m / dc->grid.krows == dc->grid.rrank);
    local_m += m % dc->grid.krows;

    /* Compute the local column */
    local_n = ( n / (dc->grid.kcols * dc->grid.cols) ) * dc->grid.kcols;
    n = n % (dc->grid.kcols * dc->grid.cols);
    assert( n / dc->grid.kcols == dc->grid.crank);
    local_n += n % dc->grid.kcols;

    vpid = (local_n % q) * p + (local_m % p);
    assert( vpid < parsec_vpmap_get_nb_vp() );
    return vpid;
}
#endif  /* !defined(PARSEC_64BIT_INDICES) */

static int32_t twoDBC_kcyclic_vpid_of_key(parsec_data_collection_t *desc, parsec_data_key_t key)
{
    PARSEC_DC_CALL_OF_KEY(parsec_matrix_block_cyclic_key2coords, twoDBC_kcyclic_vpid_of_idx,
                          twoDBC_kcyclic_vpid_of, desc, key);
}

#if !defined(PARSEC_64BIT_INDICES)
static parsec_data_t* twoDBC_kcyclic_data_of(parsec_data_collection_t *desc, ...)
{
    size_t pos = 0;
    int m, n, m_cycle, n_cycle, local_m, local_n;
    parsec_matrix_tile_count_t position;
    va_list ap;
    parsec_matrix_block_cyclic_t * dc;
    dc = (parsec_matrix_block_cyclic_t *)desc;

    /* Get coordinates */
    va_start(ap, desc);
    m = (int)va_arg(ap, unsigned int);
    n = (int)va_arg(ap, unsigned int);
    va_end(ap);

    /* Assert using local info */
#if defined(DISTRIBUTED)
    assert(desc->myrank == desc->rank_of(desc, m, n));
#endif

    /* Offset by (i,j) to translate (m,n) in the global matrix */
    m += PARSEC_TILED_MATRIX_TILE_OF(dc->super.i, dc->super.mb);
    n += PARSEC_TILED_MATRIX_TILE_OF(dc->super.j, dc->super.nb);

    /* Compute the local tile row. m keeps the global row: the key below
     * names the tile by its global coordinates, as data_key does. */
    local_m = ( m / (dc->grid.krows * dc->grid.rows) ) * dc->grid.krows;
    m_cycle = m % (dc->grid.krows * dc->grid.rows);
    assert( m_cycle / dc->grid.krows == dc->grid.rrank);
    local_m += m_cycle % dc->grid.krows;

    /* Compute the local column */
    local_n = ( n / (dc->grid.kcols * dc->grid.cols) ) * dc->grid.kcols;
    n_cycle = n % (dc->grid.kcols * dc->grid.cols);
    assert( n_cycle / dc->grid.kcols == dc->grid.crank);
    local_n += n_cycle % dc->grid.kcols;

    position = (parsec_matrix_tile_count_t)dc->nb_elem_r * local_n + local_m;

    /* If mat allocated, set pos to the right position for each tile */
    if( NULL != dc->mat ) {
        if( dc->super.storage == PARSEC_MATRIX_TILE ) {
            pos = position;
            pos *= (size_t)dc->super.bsiz;
        } else {
            pos = (((size_t)local_n) * ((size_t)dc->super.nb)) * ((size_t)dc->super.llm)
                +  ((size_t)local_m) * ((size_t)dc->super.mb);
        }
    }

    return parsec_tiled_matrix_create_data( &dc->super,
                                     (char*)dc->mat + pos * parsec_datadist_getsizeoftype(dc->super.mtype),
                                     position, PARSEC_TILED_MATRIX_TILE_KEY(&dc->super, m, n) );
}
#endif  /* !defined(PARSEC_64BIT_INDICES) */

static parsec_data_t* twoDBC_kcyclic_data_of_key(parsec_data_collection_t *desc, parsec_data_key_t key)
{
    PARSEC_DC_CALL_OF_KEY(parsec_matrix_block_cyclic_key2coords, twoDBC_kcyclic_data_of_idx,
                          twoDBC_kcyclic_data_of, desc, key);
}

#endif /* PARSEC_KCYCLIC_WITH_VIEW */

#if defined(PARSEC_64BIT_INDICES)
/*
 * With PARSEC_64BIT_INDICES: the typed calls, on parsec_index_t tile
 * indices, and the variadic calls on top of them.
 */
static uint32_t twoDBC_rank_of_idx(parsec_data_collection_t *desc, int nb, const parsec_index_t *idx)
{
    parsec_matrix_block_cyclic_t *dc = (parsec_matrix_block_cyclic_t *)desc;
    parsec_index_t m = idx[0], n = idx[1];
    int rr, cr;

    assert(2 == nb); (void)nb;
    /* Assert using local info */
    assert( m < dc->super.mt );
    assert( n < dc->super.nt );

    /* Offset by (i,j) to translate (m,n) in the global matrix */
    m += PARSEC_TILED_MATRIX_TILE_OF(dc->super.i, dc->super.mb);
    n += PARSEC_TILED_MATRIX_TILE_OF(dc->super.j, dc->super.nb);

    /* P(rr, cr) has the tile, compute the mpi rank*/
    rr = (PARSEC_INDEX_MOD(m, dc->grid.rows) + dc->grid.ip) % dc->grid.rows;
    cr = (PARSEC_INDEX_MOD(n, dc->grid.cols) + dc->grid.jq) % dc->grid.cols;
    return rr * dc->grid.cols + cr;
}

static int32_t twoDBC_vpid_of_idx(parsec_data_collection_t *desc, int nb, const parsec_index_t *idx)
{
    parsec_matrix_block_cyclic_t *dc = (parsec_matrix_block_cyclic_t *)desc;
    parsec_index_t m = idx[0], n = idx[1], local_m, local_n;
    int p, q, pq;
    int32_t vpid;

    assert(2 == nb); (void)nb;
    /* If 1 VP, always return 0 */
    pq = parsec_vpmap_get_nb_vp();
    if ( pq == 1 )
        return 0;

    q = dc->grid.vp_q;
    p = dc->grid.vp_p;
    assert(p*q == pq);

    /* Assert using local info */
    assert( m < dc->super.mt );
    assert( n < dc->super.nt );
#if defined(DISTRIBUTED)
    assert(desc->myrank == twoDBC_rank_of_idx(desc, 2, idx));
#endif

    /* Offset by (i,j) to translate (m,n) in the global matrix */
    m += PARSEC_TILED_MATRIX_TILE_OF(dc->super.i, dc->super.mb);
    n += PARSEC_TILED_MATRIX_TILE_OF(dc->super.j, dc->super.nb);

    /* Compute the local tile row and column */
    local_m = PARSEC_INDEX_DIV(m, dc->grid.rows);
    assert( PARSEC_INDEX_MOD(m, dc->grid.rows) == dc->grid.rrank );
    local_n = PARSEC_INDEX_DIV(n, dc->grid.cols);
    assert( PARSEC_INDEX_MOD(n, dc->grid.cols) == dc->grid.crank );

    vpid = PARSEC_INDEX_MOD(local_n, q) * p + PARSEC_INDEX_MOD(local_m, p);
    assert( vpid < parsec_vpmap_get_nb_vp() );
    return vpid;
}

static parsec_data_t* twoDBC_data_of_idx(parsec_data_collection_t *desc, int nb, const parsec_index_t *idx)
{
    parsec_matrix_block_cyclic_t *dc = (parsec_matrix_block_cyclic_t *)desc;
    parsec_index_t m = idx[0], n = idx[1], local_m, local_n;
    parsec_matrix_tile_count_t position;
    size_t pos = 0;

    assert(2 == nb); (void)nb;
    /* Assert using local info */
    assert( m < dc->super.mt );
    assert( n < dc->super.nt );
#if defined(DISTRIBUTED)
    assert(desc->myrank == twoDBC_rank_of_idx(desc, 2, idx));
#endif

    /* Offset by (i,j) to translate (m,n) in the global matrix */
    m += PARSEC_TILED_MATRIX_TILE_OF(dc->super.i, dc->super.mb);
    n += PARSEC_TILED_MATRIX_TILE_OF(dc->super.j, dc->super.nb);

    /* Compute the local tile row and column */
    local_m = PARSEC_INDEX_DIV(m, dc->grid.rows);
    assert( PARSEC_INDEX_MOD(m, dc->grid.rows) == dc->grid.rrank );
    local_n = PARSEC_INDEX_DIV(n, dc->grid.cols);
    assert( PARSEC_INDEX_MOD(n, dc->grid.cols) == dc->grid.crank );
    assert(dc->nb_elem_r <= dc->super.lmt);
    position = (parsec_matrix_tile_count_t)dc->nb_elem_r * local_n + local_m;

    /* If mat allocated, set pos to the right position for each tile */
    if( NULL != dc->mat ) {
        if( dc->super.storage == PARSEC_MATRIX_TILE ) {
            pos = position;
            pos *= (size_t)dc->super.bsiz;
        } else {
            pos = (((size_t)local_n) * ((size_t)dc->super.nb)) * ((size_t)dc->super.llm)
                +  ((size_t)local_m) * ((size_t)dc->super.mb);
        }
    }

    return parsec_tiled_matrix_create_data( &dc->super,
                                     (char*)dc->mat + pos * parsec_datadist_getsizeoftype(dc->super.mtype),
                                     position, PARSEC_TILED_MATRIX_TILE_KEY(&dc->super, m, n) );
}

PARSEC_DC_VARIADIC_FROM_IDX(twoDBC_rank_of, uint32_t, twoDBC_rank_of_idx, 2)
PARSEC_DC_VARIADIC_FROM_IDX(twoDBC_vpid_of, int32_t, twoDBC_vpid_of_idx, 2)
PARSEC_DC_VARIADIC_FROM_IDX(twoDBC_data_of, parsec_data_t*, twoDBC_data_of_idx, 2)

/* The tile of the block-cyclic distribution that the pseudo k-cyclic view
 * shows at (m, n) */
static inline parsec_index_t kview_compute_m(parsec_matrix_block_cyclic_t* desc, parsec_index_t m)
{
    int p = desc->grid.rows, ps = desc->grid.krows;
    do {
        m = m - PARSEC_INDEX_MOD(m, p*ps) + PARSEC_INDEX_MOD(m, ps)*p + PARSEC_INDEX_MOD(PARSEC_INDEX_DIV(m, ps), p);
    } while(m >= desc->super.mt);
    return m;
}

static inline parsec_index_t kview_compute_n(parsec_matrix_block_cyclic_t* desc, parsec_index_t n)
{
    int q = desc->grid.cols, qs = desc->grid.kcols;
    do {
        n = n - PARSEC_INDEX_MOD(n, q*qs) + PARSEC_INDEX_MOD(n, qs)*q + PARSEC_INDEX_MOD(PARSEC_INDEX_DIV(n, qs), q);
    } while(n >= desc->super.nt);
    return n;
}

static uint32_t twoDBC_kview_rank_of_idx(parsec_data_collection_t *dc, int nb, const parsec_index_t *idx)
{
    parsec_matrix_block_cyclic_t* desc = (parsec_matrix_block_cyclic_t*)dc;
    parsec_index_t s[2] = { kview_compute_m(desc, idx[0]), kview_compute_n(desc, idx[1]) };
    assert(2 == nb); (void)nb;
    return twoDBC_rank_of_idx(dc, 2, s);
}

static int32_t twoDBC_kview_vpid_of_idx(parsec_data_collection_t *dc, int nb, const parsec_index_t *idx)
{
    parsec_matrix_block_cyclic_t* desc = (parsec_matrix_block_cyclic_t*)dc;
    parsec_index_t s[2] = { kview_compute_m(desc, idx[0]), kview_compute_n(desc, idx[1]) };
    assert(2 == nb); (void)nb;
    return twoDBC_vpid_of_idx(dc, 2, s);
}

static parsec_data_t* twoDBC_kview_data_of_idx(parsec_data_collection_t *dc, int nb, const parsec_index_t *idx)
{
    parsec_matrix_block_cyclic_t* desc = (parsec_matrix_block_cyclic_t*)dc;
    parsec_index_t s[2] = { kview_compute_m(desc, idx[0]), kview_compute_n(desc, idx[1]) };
    assert(2 == nb); (void)nb;
    return twoDBC_data_of_idx(dc, 2, s);
}

PARSEC_DC_VARIADIC_FROM_IDX(twoDBC_kview_rank_of, uint32_t, twoDBC_kview_rank_of_idx, 2)
PARSEC_DC_VARIADIC_FROM_IDX(twoDBC_kview_vpid_of, int32_t, twoDBC_kview_vpid_of_idx, 2)
PARSEC_DC_VARIADIC_FROM_IDX(twoDBC_kview_data_of, parsec_data_t*, twoDBC_kview_data_of_idx, 2)

#if !PARSEC_KCYCLIC_WITH_VIEW
static uint32_t twoDBC_kcyclic_rank_of_idx(parsec_data_collection_t *desc, int nb, const parsec_index_t *idx)
{
    parsec_matrix_block_cyclic_t *dc = (parsec_matrix_block_cyclic_t *)desc;
    parsec_index_t m = idx[0], n = idx[1], str, stc;
    int rr, cr;

    assert(2 == nb); (void)nb;
    /* Offset by (i,j) to translate (m,n) in the global matrix */
    m += PARSEC_TILED_MATRIX_TILE_OF(dc->super.i, dc->super.mb);
    n += PARSEC_TILED_MATRIX_TILE_OF(dc->super.j, dc->super.nb);

    /* (m,n) is in k-cyclic tile (str, stc) */
    str = PARSEC_INDEX_DIV(m, dc->grid.krows);
    stc = PARSEC_INDEX_DIV(n, dc->grid.kcols);

    /* P(rr, cr) has the tile, compute the mpi rank*/
    rr = (PARSEC_INDEX_MOD(str, dc->grid.rows) + dc->grid.ip) % dc->grid.rows;
    cr = (PARSEC_INDEX_MOD(stc, dc->grid.cols) + dc->grid.jq) % dc->grid.cols;
    return rr * dc->grid.cols + cr;
}

/* The local tile row (column) of the global tile row (column) m of a
 * k-cyclic distribution: k = krows, procs = rows, me = rrank */
static inline parsec_index_t kcyclic_local(parsec_index_t m, int k, int procs, int me)
{
    int cycle = PARSEC_INDEX_MOD(m, k * procs);
    assert( cycle / k == me ); (void)me;
    return PARSEC_INDEX_DIV(m, k * procs) * k + cycle % k;
}

static int32_t twoDBC_kcyclic_vpid_of_idx(parsec_data_collection_t *desc, int nb, const parsec_index_t *idx)
{
    parsec_matrix_block_cyclic_t *dc = (parsec_matrix_block_cyclic_t *)desc;
    parsec_index_t m = idx[0], n = idx[1], local_m, local_n;
    int p, q, pq;
    int32_t vpid;

    assert(2 == nb); (void)nb;
    /* If no vp, always return 0 */
    pq = parsec_vpmap_get_nb_vp();
    if ( pq == 1 )
        return 0;

    q = dc->grid.vp_q;
    p = dc->grid.vp_p;
    assert(p*q == pq);

    /* Assert using local info */
#if defined(DISTRIBUTED)
    assert(desc->myrank == twoDBC_kcyclic_rank_of_idx(desc, 2, idx));
#endif

    /* Offset by (i,j) to translate (m,n) in the global matrix */
    m += PARSEC_TILED_MATRIX_TILE_OF(dc->super.i, dc->super.mb);
    n += PARSEC_TILED_MATRIX_TILE_OF(dc->super.j, dc->super.nb);

    local_m = kcyclic_local(m, dc->grid.krows, dc->grid.rows, dc->grid.rrank);
    local_n = kcyclic_local(n, dc->grid.kcols, dc->grid.cols, dc->grid.crank);

    vpid = PARSEC_INDEX_MOD(local_n, q) * p + PARSEC_INDEX_MOD(local_m, p);
    assert( vpid < parsec_vpmap_get_nb_vp() );
    return vpid;
}

static parsec_data_t* twoDBC_kcyclic_data_of_idx(parsec_data_collection_t *desc, int nb, const parsec_index_t *idx)
{
    parsec_matrix_block_cyclic_t *dc = (parsec_matrix_block_cyclic_t *)desc;
    parsec_index_t m = idx[0], n = idx[1], local_m, local_n;
    parsec_matrix_tile_count_t position;
    size_t pos = 0;

    assert(2 == nb); (void)nb;
    /* Assert using local info */
#if defined(DISTRIBUTED)
    assert(desc->myrank == twoDBC_kcyclic_rank_of_idx(desc, 2, idx));
#endif

    /* Offset by (i,j) to translate (m,n) in the global matrix */
    m += PARSEC_TILED_MATRIX_TILE_OF(dc->super.i, dc->super.mb);
    n += PARSEC_TILED_MATRIX_TILE_OF(dc->super.j, dc->super.nb);

    /* m and n keep the global tile: the key below names the tile by its
     * global coordinates, as data_key does. */
    local_m = kcyclic_local(m, dc->grid.krows, dc->grid.rows, dc->grid.rrank);
    local_n = kcyclic_local(n, dc->grid.kcols, dc->grid.cols, dc->grid.crank);

    position = (parsec_matrix_tile_count_t)dc->nb_elem_r * local_n + local_m;

    /* If mat allocated, set pos to the right position for each tile */
    if( NULL != dc->mat ) {
        if( dc->super.storage == PARSEC_MATRIX_TILE ) {
            pos = position;
            pos *= (size_t)dc->super.bsiz;
        } else {
            pos = (((size_t)local_n) * ((size_t)dc->super.nb)) * ((size_t)dc->super.llm)
                +  ((size_t)local_m) * ((size_t)dc->super.mb);
        }
    }

    return parsec_tiled_matrix_create_data( &dc->super,
                                     (char*)dc->mat + pos * parsec_datadist_getsizeoftype(dc->super.mtype),
                                     position, PARSEC_TILED_MATRIX_TILE_KEY(&dc->super, m, n) );
}

PARSEC_DC_VARIADIC_FROM_IDX(twoDBC_kcyclic_rank_of, uint32_t, twoDBC_kcyclic_rank_of_idx, 2)
PARSEC_DC_VARIADIC_FROM_IDX(twoDBC_kcyclic_vpid_of, int32_t, twoDBC_kcyclic_vpid_of_idx, 2)
PARSEC_DC_VARIADIC_FROM_IDX(twoDBC_kcyclic_data_of, parsec_data_t*, twoDBC_kcyclic_data_of_idx, 2)
#endif /* PARSEC_KCYCLIC_WITH_VIEW */
#endif  /* defined(PARSEC_64BIT_INDICES) */
