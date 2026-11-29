/*
 * Copyright (c) 2017-2023 The University of Tennessee and The University
 *                         of Tennessee Research Foundation.  All rights
 *                         reserved.
 */

#include "parsec/data_dist/matrix/two_dim_rectangle_cyclic_band.h"
#include "parsec/data_dist/matrix/matrix_internal.h"

#if !defined(PARSEC_64BIT_INDICES)
/* New rank_of for two dim block cyclic band */
static uint32_t twoDBC_band_rank_of(parsec_data_collection_t * desc, ...)
{
    unsigned int m, n;
    va_list ap;
    parsec_matrix_block_cyclic_band_t * dc = (parsec_matrix_block_cyclic_band_t *)desc;

    /* Get coordinates */
    va_start(ap, desc);
    m = va_arg(ap, unsigned int);
    n = va_arg(ap, unsigned int);
    va_end(ap);

    /* Check tile location within band_size */
    if( (unsigned int)abs((int)m - (int)n) < dc->band_size ){
        /* The new m in band
         * (int)m - n + dc->band_size - 1 will not be negative in this scenario */
        m = (unsigned int)((int)m - (int)n + dc->band_size - 1);
        return dc->band.super.super.rank_of(&dc->band.super.super, m, n);
    }

    return dc->off_band.super.super.rank_of(&dc->off_band.super.super, m, n);
}

/* New vpid_of for two dim block cyclic band */
static int32_t twoDBC_band_vpid_of(parsec_data_collection_t * desc, ...)
{
    unsigned int m, n;
    va_list ap;
    parsec_matrix_block_cyclic_band_t * dc = (parsec_matrix_block_cyclic_band_t *)desc;

    /* Get coordinates */
    va_start(ap, desc);
    m = va_arg(ap, unsigned int);
    n = va_arg(ap, unsigned int);
    va_end(ap);

    /* Check tile location within band_size */
    if( (unsigned int)abs((int)m - (int)n) < dc->band_size ){
        /* The new m in band
         * (int)m - n + dc->band_size - 1 will not be negative in this scenario */
        m = (unsigned int)((int)m - (int)n + dc->band_size - 1);
        return dc->band.super.super.vpid_of(&dc->band.super.super, m, n);
    }

    return dc->off_band.super.super.vpid_of(&dc->off_band.super.super, m, n);
}

/* New data_of for two dim block cyclic band */
static parsec_data_t* twoDBC_band_data_of(parsec_data_collection_t *desc, ...)
{
    unsigned int m, n;
    va_list ap;
    parsec_matrix_block_cyclic_band_t * dc;
    dc = (parsec_matrix_block_cyclic_band_t *)desc;

    /* Get coordinates */
    va_start(ap, desc);
    m = va_arg(ap, unsigned int);
    n = va_arg(ap, unsigned int);
    va_end(ap);

#if defined(DISTRIBUTED)
    assert(desc->myrank == desc->rank_of(desc, m, n));
#endif

    /* Check tile location within band_size */
    if( (unsigned int)abs((int)m - (int)n) < dc->band_size ) {
        /* The new m in band
         * (int)m - n + dc->band_size - 1 will not be negative in this scenario */
        m = (unsigned int)((int)m - (int)n + dc->band_size - 1);
        return dc->band.super.super.data_of(&dc->band.super.super, m, n);
    }

    return dc->off_band.super.super.data_of(&dc->off_band.super.super, m, n);
}
#else
/*
 * With PARSEC_64BIT_INDICES: the typed calls, on parsec_index_t tile
 * indices, and the variadic calls on top of them. They forward to the band
 * and off-band collections through the dispatchers, which use the typed
 * calls of those collections.
 */

/* Whether tile (idx[0], idx[1]) is within band_size; if so, s is the index
 * of the tile in the band collection */
static inline int twoDBC_band_in_band(const parsec_matrix_block_cyclic_band_t *dc,
                                      const parsec_index_t *idx, parsec_index_t *s)
{
    parsec_index_t m = idx[0], n = idx[1];
    parsec_index_t d = (m > n) ? (m - n) : (n - m);

    if( d >= (parsec_index_t)dc->band_size )
        return 0;
    /* The new m in band: m - n + band_size - 1 is not negative here */
    s[0] = m - n + (parsec_index_t)dc->band_size - 1;
    s[1] = n;
    return 1;
}

/* New rank_of for two dim block cyclic band */
static uint32_t twoDBC_band_rank_of_idx(parsec_data_collection_t *desc, int nb, const parsec_index_t *idx)
{
    parsec_matrix_block_cyclic_band_t *dc = (parsec_matrix_block_cyclic_band_t *)desc;
    parsec_index_t s[2];

    assert(2 == nb); (void)nb;
    if( twoDBC_band_in_band(dc, idx, s) ) {
        return parsec_dc_rank_of_idx(&dc->band.super.super, 2, s);
    }
    return parsec_dc_rank_of_idx(&dc->off_band.super.super, 2, idx);
}

/* New vpid_of for two dim block cyclic band */
static int32_t twoDBC_band_vpid_of_idx(parsec_data_collection_t *desc, int nb, const parsec_index_t *idx)
{
    parsec_matrix_block_cyclic_band_t *dc = (parsec_matrix_block_cyclic_band_t *)desc;
    parsec_index_t s[2];

    assert(2 == nb); (void)nb;
    if( twoDBC_band_in_band(dc, idx, s) ) {
        return parsec_dc_vpid_of_idx(&dc->band.super.super, 2, s);
    }
    return parsec_dc_vpid_of_idx(&dc->off_band.super.super, 2, idx);
}

/* New data_of for two dim block cyclic band */
static parsec_data_t* twoDBC_band_data_of_idx(parsec_data_collection_t *desc, int nb, const parsec_index_t *idx)
{
    parsec_matrix_block_cyclic_band_t *dc = (parsec_matrix_block_cyclic_band_t *)desc;
    parsec_index_t s[2];

    assert(2 == nb); (void)nb;
#if defined(DISTRIBUTED)
    assert(desc->myrank == twoDBC_band_rank_of_idx(desc, 2, idx));
#endif

    if( twoDBC_band_in_band(dc, idx, s) ) {
        return parsec_dc_data_of_idx(&dc->band.super.super, 2, s);
    }
    return parsec_dc_data_of_idx(&dc->off_band.super.super, 2, idx);
}

PARSEC_DC_VARIADIC_FROM_IDX(twoDBC_band_rank_of, uint32_t, twoDBC_band_rank_of_idx, 2)
PARSEC_DC_VARIADIC_FROM_IDX(twoDBC_band_vpid_of, int32_t, twoDBC_band_vpid_of_idx, 2)
PARSEC_DC_VARIADIC_FROM_IDX(twoDBC_band_data_of, parsec_data_t*, twoDBC_band_data_of_idx, 2)
#endif  /* !defined(PARSEC_64BIT_INDICES) */

/* New rank_of_key for two dim block cyclic band */
static uint32_t twoDBC_band_rank_of_key(parsec_data_collection_t *desc, parsec_data_key_t key)
{
    PARSEC_DC_CALL_OF_KEY(parsec_matrix_block_cyclic_key2coords, twoDBC_band_rank_of_idx,
                          twoDBC_band_rank_of, desc, key);
}

/* New vpid_of_key for two dim block cyclic band */
static int32_t twoDBC_band_vpid_of_key(parsec_data_collection_t *desc, parsec_data_key_t key)
{
    PARSEC_DC_CALL_OF_KEY(parsec_matrix_block_cyclic_key2coords, twoDBC_band_vpid_of_idx,
                          twoDBC_band_vpid_of, desc, key);
}

/* New data_of_key for two dim block cyclic band */
parsec_data_t* twoDBC_band_data_of_key(parsec_data_collection_t *desc, parsec_data_key_t key)
{
    PARSEC_DC_CALL_OF_KEY(parsec_matrix_block_cyclic_key2coords, twoDBC_band_data_of_idx,
                          twoDBC_band_data_of, desc, key);
}

/*
 * parsec_matrix_block_cyclic_band_t structure init
 * It inherits from off-band, so should be called after initialization of off_band
 */
void parsec_matrix_block_cyclic_band_init( parsec_matrix_block_cyclic_band_t *desc,
                                     int nodes, int myrank, int band_size ) {
    parsec_tiled_matrix_t *off_band = &desc->off_band.super;
    parsec_data_collection_t *dc = (parsec_data_collection_t*)desc;

    parsec_tiled_matrix_init( &desc->super, off_band->mtype, off_band->storage, off_band->dtype,
                                 nodes, myrank, off_band->mb, off_band->nb, off_band->lm, off_band->ln,
                                 off_band->i, off_band->j, off_band->m, off_band->n );

    desc->band_size  = band_size;
    dc->rank_of      = twoDBC_band_rank_of;
    dc->vpid_of      = twoDBC_band_vpid_of;
    dc->data_of      = twoDBC_band_data_of;
    dc->rank_of_key  = twoDBC_band_rank_of_key;
    dc->vpid_of_key  = twoDBC_band_vpid_of_key;
    dc->data_of_key  = twoDBC_band_data_of_key;
#if defined(PARSEC_64BIT_INDICES)
    parsec_data_collection_set_idx(dc, NULL, twoDBC_band_rank_of_idx, twoDBC_band_data_of_idx, twoDBC_band_vpid_of_idx);
#endif  /* defined(PARSEC_64BIT_INDICES) */
}
