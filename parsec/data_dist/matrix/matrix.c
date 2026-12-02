/*
 * Copyright (c) 2010-2024 The University of Tennessee and The University
 *                         of Tennessee Research Foundation.  All rights
 *                         reserved.
 * Copyright (c) 2026      NVIDIA Corporation.  All rights reserved.
 */
/************************************************************
 *distributed matrix generation
 ************************************************************/

#include "parsec/parsec_config.h"
#include "parsec/parsec_internal.h"
#include "parsec/utils/debug.h"
#include "parsec/data.h"
#include "parsec/data_distribution.h"
#include "parsec/data_dist/matrix/matrix.h"
#include "parsec/data_dist/matrix/two_dim_rectangle_cyclic.h"
#include "parsec/data_dist/matrix/sym_two_dim_rectangle_cyclic.h"
#include "parsec/data_dist/matrix/sbc.h"
#include "parsec/data_dist/matrix/two_dim_tabular.h"
#include "parsec/data_dist/matrix/matrix_internal.h"

#if defined(PARSEC_HAVE_MPI)
#include <mpi.h>
#endif
#include <string.h>

static parsec_data_key_t tiled_matrix_data_key(struct parsec_data_collection_s *desc, ...);
#if defined(PARSEC_64BIT_INDICES)
static parsec_data_key_t tiled_matrix_data_key_idx(parsec_data_collection_t *desc, int nb, const parsec_index_t *idx);
#endif  /* defined(PARSEC_64BIT_INDICES) */

static int      tiled_matrix_key_to_string(struct parsec_data_collection_s * desc, parsec_data_key_t datakey, char * buffer, uint32_t buffer_size);

parsec_data_t*
parsec_tiled_matrix_create_data(parsec_tiled_matrix_t* matrix,
                         void* ptr,
                         parsec_matrix_tile_count_t pos,
                         parsec_data_key_t key)
{
    assert( (pos >= 0) && (pos < matrix->nb_local_tiles) );
    return parsec_data_create( matrix->data_map + pos,
                              &(matrix->super), key, ptr,
                              matrix->bsiz * parsec_datadist_getsizeoftype(matrix->mtype),
                              PARSEC_DATA_FLAG_PARSEC_MANAGED);
}

void
parsec_tiled_matrix_destroy_data( parsec_tiled_matrix_t* matrix )
{
    if ( matrix->data_map != NULL ) {
        parsec_data_t **data = matrix->data_map;

        for(parsec_matrix_tile_count_t i = 0; i < matrix->nb_local_tiles; i++, data++) {
            if( NULL == *data ) continue;
            parsec_data_destroy( *data );
        }

        free( matrix->data_map );
        matrix->data_map = NULL;
    }
}

/***************************************************************************/
/**
 *  Internal static descriptor initializer
 **/
void parsec_tiled_matrix_init( parsec_tiled_matrix_t *tdesc,
                             parsec_matrix_type_t    mtyp,
                             parsec_matrix_storage_t storage,
                             int dtype, int nodes, int myrank,
                             int mb, int nb,
                             parsec_matrix_extent_t lm, parsec_matrix_extent_t ln,
                             parsec_matrix_extent_t i,  parsec_matrix_extent_t j,
                             parsec_matrix_extent_t m,  parsec_matrix_extent_t n)
{
    parsec_data_collection_t *o = (parsec_data_collection_t*)tdesc;

#if defined(PARSEC_64BIT_INDICES)
    /* The extents and tile counts are 64-bit, the leading dimension of
     * LAPACK storage is not. */
    if( PARSEC_MATRIX_LAPACK == storage ) {
        parsec_tiled_matrix_check_int("the leading dimension (lm) of LAPACK storage", lm);
    }
#endif  /* defined(PARSEC_64BIT_INDICES) */

    /* Super setup */
    parsec_data_collection_init( o, nodes, myrank );

    /* Change the common data_key */
    o->data_key = tiled_matrix_data_key;
#if defined(PARSEC_64BIT_INDICES)
    parsec_data_collection_set_idx(o, tiled_matrix_data_key_idx, NULL, NULL, NULL);
#endif  /* defined(PARSEC_64BIT_INDICES) */

    /**
     * Setup the tiled matrix properties
     */

    /* Matrix address */
    /* tdesc->mat = NULL; */
    /* tdesc->A21 = (lm - lm%mb)*(ln - ln%nb); */
    /* tdesc->A12 = (     lm%mb)*(ln - ln%nb) + tdesc->A21; */
    /* tdesc->A22 = (lm - lm%mb)*(     ln%nb) + tdesc->A12; */

    /* Matrix properties */
    tdesc->data_map = NULL;
    tdesc->mtype    = mtyp;
    tdesc->storage  = storage;
    tdesc->dtype    = parsec_matrix_type | dtype;
    tdesc->tileld   = (storage == PARSEC_MATRIX_TILE) ? mb : (int)lm;
    tdesc->mb       = mb;
    tdesc->nb       = nb;
    tdesc->bsiz     = (size_t)mb * nb;

    /* Large matrix parameters */
    tdesc->lm = lm;
    tdesc->ln = ln;

    /* Large matrix derived parameters */
    /* tdesc->lm1 = (lm/mb); */
    /* tdesc->ln1 = (ln/nb); */
    tdesc->lmt = (parsec_index_t)((lm%mb==0) ? (lm/mb) : (lm/mb+1));
    tdesc->lnt = (parsec_index_t)((ln%nb==0) ? (ln/nb) : (ln/nb+1));

    /* Update lm and ln to include the padding */
    if ( storage != PARSEC_MATRIX_LAPACK ) {
#if !defined(PARSEC_64BIT_INDICES)
        /* The padded sizes are kept in an int, like the extents */
        parsec_tiled_matrix_check_int("the number of rows with padding", (int64_t)tdesc->lmt * tdesc->mb);
        parsec_tiled_matrix_check_int("the number of columns with padding", (int64_t)tdesc->lnt * tdesc->nb);
#endif  /* !defined(PARSEC_64BIT_INDICES) */
        tdesc->lm = (parsec_matrix_extent_t)tdesc->lmt * tdesc->mb;
        tdesc->ln = (parsec_matrix_extent_t)tdesc->lnt * tdesc->nb;
    }

    /* Locally stored matrix dimensions */
    tdesc->llm = tdesc->lm;
    tdesc->lln = tdesc->ln;

    /* Submatrix parameters */
    tdesc->i = i;
    tdesc->j = j;
    tdesc->m = m;
    tdesc->n = n;

    /* Submatrix derived parameters */
    tdesc->mt = (parsec_index_t)((i+m-1)/mb - i/mb + 1);
    tdesc->nt = (parsec_index_t)((j+n-1)/nb - j/nb + 1);

    /* finish to update the main object properties */
    o->key_to_string = tiled_matrix_key_to_string;
    if( asprintf(&(o->key_dim), "(%" PARSEC_INDEX_PRI ", %" PARSEC_INDEX_PRI ")", tdesc->lmt, tdesc->lnt) <= 0 ) {
        o->key_dim = NULL;
    }

    /* Define the default datatype of the datacollection */
    parsec_datatype_t elem_dt = PARSEC_DATATYPE_NULL;
    ptrdiff_t extent;
    parsec_translate_matrix_type( tdesc->mtype, &elem_dt );
    if( PARSEC_SUCCESS != parsec_matrix_define_datatype(&o->default_dtt, elem_dt,
                                              PARSEC_MATRIX_FULL, 1 /*diag*/,
                                              tdesc->mb, tdesc->nb, tdesc->mb /*ld*/,
                                              -1/*resized*/, &extent)){
        parsec_fatal("Unable to create a datatype for the data collection.");
    }
}

void
parsec_tiled_matrix_destroy( parsec_tiled_matrix_t *tdesc )
{
    parsec_data_collection_t *dc = (parsec_data_collection_t*)tdesc;
    parsec_type_free(&dc->default_dtt);

    parsec_tiled_matrix_destroy_data( tdesc );
    parsec_data_collection_destroy( dc );
}

parsec_tiled_matrix_t *
parsec_tiled_matrix_submatrix( parsec_tiled_matrix_t *tdesc,
                        parsec_matrix_extent_t i, parsec_matrix_extent_t j,
                        parsec_matrix_extent_t m, parsec_matrix_extent_t n)
{
    int mb, nb;
    parsec_tiled_matrix_t *newdesc;

    mb = tdesc->mb;
    nb = tdesc->nb;

    if ( (i < 0) || ( (i%mb) != 0 ) ) {
        parsec_warning("Invalid value of i");
        return NULL;
    }
    if ( (j < 0) || ( (j%nb) != 0 ) ) {
        parsec_warning("Invalid value of j");
        return NULL;
    }
    if ( (m < 0) || ((m+i) > tdesc->lm) ) {
        parsec_warning("Invalid value of m");
        return NULL;
    }
    if ( (n < 0) || ((n+j) > tdesc->ln) ) {
        parsec_warning("Invalid value of n");
        return NULL;
    }

    if( tdesc->dtype & parsec_matrix_block_cyclic_type ) {
        newdesc = (parsec_tiled_matrix_t*) malloc ( sizeof(parsec_matrix_block_cyclic_t) );
        memcpy( newdesc, tdesc, sizeof(parsec_matrix_block_cyclic_t) );
    }
    else if( tdesc->dtype & parsec_matrix_sym_block_cyclic_type ) {
        newdesc = (parsec_tiled_matrix_t*) malloc ( sizeof(parsec_matrix_sym_block_cyclic_t) );
        memcpy( newdesc, tdesc, sizeof(parsec_matrix_sym_block_cyclic_t) );
    }
    else if( tdesc->dtype & parsec_matrix_sbc_type ) {
        newdesc = (parsec_tiled_matrix_t*) malloc ( sizeof(parsec_matrix_sbc_t) );
        memcpy( newdesc, tdesc, sizeof(parsec_matrix_sbc_t) );
    }
    else if( tdesc->dtype & parsec_matrix_tabular_type ) {
        newdesc = (parsec_tiled_matrix_t*) malloc ( sizeof(parsec_matrix_tabular_t) );
        memcpy( newdesc, tdesc, sizeof(parsec_matrix_tabular_t) );
    } else {
        parsec_warning("Type not completely defined");
        return NULL;
    }

    // Submatrix parameters
    newdesc->i = i;
    newdesc->j = j;
    newdesc->m = m;
    newdesc->n = n;
    // Submatrix derived parameters
    newdesc->mt = (parsec_index_t)((i+m-1)/mb - i/mb + 1);
    newdesc->nt = (parsec_index_t)((j+n-1)/nb - j/nb + 1);
    return newdesc;
}

#if defined(PARSEC_64BIT_INDICES)
/* return a unique key (unique only for the specified parsec_dc) associated to a data */
static parsec_data_key_t tiled_matrix_data_key_idx(parsec_data_collection_t *desc, int nb, const parsec_index_t *idx)
{
    parsec_tiled_matrix_t *dc = (parsec_tiled_matrix_t*)desc;
    /* Offset by (i,j) to translate (m,n) in the global matrix */
    parsec_index_t m = idx[0] + PARSEC_TILED_MATRIX_TILE_OF(dc->i, dc->mb);
    parsec_index_t n = idx[1] + PARSEC_TILED_MATRIX_TILE_OF(dc->j, dc->nb);

    assert(2 == nb); (void)nb;
    return PARSEC_TILED_MATRIX_TILE_KEY(dc, m, n);
}

PARSEC_DC_VARIADIC_FROM_IDX(tiled_matrix_data_key, parsec_data_key_t, tiled_matrix_data_key_idx, 2)
#else
/* return a unique key (unique only for the specified parsec_dc) associated to a data */
static parsec_data_key_t tiled_matrix_data_key(struct parsec_data_collection_s *desc, ...)
{
    parsec_tiled_matrix_t * dc;
    unsigned int m, n;
    va_list ap;
    dc = (parsec_tiled_matrix_t*)desc;

    /* Get coordinates */
    va_start(ap, desc);
    m = va_arg(ap, unsigned int);
    n = va_arg(ap, unsigned int);
    va_end(ap);

    /* Offset by (i,j) to translate (m,n) in the global matrix */
    m += PARSEC_TILED_MATRIX_TILE_OF(dc->i, dc->mb);
    n += PARSEC_TILED_MATRIX_TILE_OF(dc->j, dc->nb);

    return PARSEC_TILED_MATRIX_TILE_KEY(dc, m, n);
}
#endif  /* defined(PARSEC_64BIT_INDICES) */

#if defined(PARSEC_64BIT_INDICES)
static int  tiled_matrix_key_to_string(struct parsec_data_collection_s *desc, parsec_data_key_t datakey, char * buffer, uint32_t buffer_size)
/* return a string meaningful for profiling about data */
{
    parsec_tiled_matrix_t *dc = (parsec_tiled_matrix_t*)desc;
    parsec_index_t m = (parsec_index_t)(datakey % (parsec_data_key_t)dc->lmt);
    parsec_index_t n = (parsec_index_t)(datakey / (parsec_data_key_t)dc->lmt);
    int res = snprintf(buffer, buffer_size, "(%" PARSEC_INDEX_PRI ", %" PARSEC_INDEX_PRI ")", m, n);
    if (res < 0)
    {
        parsec_warning("Wrong key_to_string for tile (%" PARSEC_INDEX_PRI ", %" PARSEC_INDEX_PRI ") key: %" PRIu64, m, n, datakey);
    }
    return res;
}
#else
static int  tiled_matrix_key_to_string(struct parsec_data_collection_s *desc, parsec_data_key_t datakey, char * buffer, uint32_t buffer_size)
/* return a string meaningful for profiling about data */
{
    parsec_tiled_matrix_t * dc;
    unsigned int m, n;
    int res;
    dc = (parsec_tiled_matrix_t*)desc;
    m = datakey % dc->lmt;
    n = datakey / dc->lmt;
    res = snprintf(buffer, buffer_size, "(%u, %u)", m, n);
    if (res < 0)
    {
        parsec_warning("Wrong key_to_string for tile (%u, %u) key: %" PRIu64, m, n, datakey);
    }
    return res;
}
#endif  /* defined(PARSEC_64BIT_INDICES) */

/*
 * Writes the data into the file filename
 * Sequential function per node
 */
int parsec_tiled_matrix_data_write(parsec_tiled_matrix_t *tdesc, char *filename)
{
    parsec_data_collection_t *dc = &(tdesc->super);
    parsec_data_t* data;
    FILE *tmpf;
    char *buf;
    parsec_index_t i, j;
    int k;
    uint32_t myrank = tdesc->super.myrank;
    int eltsize =  parsec_datadist_getsizeoftype( tdesc->mtype );

    tmpf = fopen(filename, "w");
    if(NULL == tmpf) {
        parsec_warning("The file %s cannot be open", filename);
        return PARSEC_ERR_NOT_FOUND;
    }

    if ( tdesc->storage == PARSEC_MATRIX_TILE ) {
        for (i = 0 ; i < tdesc->mt ; i++)
            for ( j = 0 ; j< tdesc->nt ; j++) {
                if ( PARSEC_DC_RANK_OF( dc, i, j ) == myrank ) {
                    data = PARSEC_DC_DATA_OF( dc, i, j );
                    buf = parsec_data_get_ptr(data, 0);
                    fwrite(buf, eltsize, tdesc->bsiz, tmpf );
                }
            }
    } else {
        /* LAPACK storage: the columns of a tile are llm, the local
         * leading dimension, apart */
        for (i = 0 ; i < tdesc->mt ; i++)
            for ( j = 0 ; j< tdesc->nt ; j++) {
                if ( PARSEC_DC_RANK_OF( dc, i, j ) == myrank ) {
                    data = PARSEC_DC_DATA_OF( dc, i, j );
                    buf = parsec_data_get_ptr(data, 0);
                    for (k=0; k<tdesc->nb; k++) {
                        fwrite(buf, eltsize, tdesc->mb, tmpf );
                        buf += (size_t)eltsize * (size_t)tdesc->llm;
                    }
                }
            }
    }


    fclose(tmpf);
    return PARSEC_SUCCESS;
}

/*
 * Read the data from the file filename
 * Sequential function per node
 */
int parsec_tiled_matrix_data_read(parsec_tiled_matrix_t *tdesc, char *filename)
{
    parsec_data_collection_t *dc = &(tdesc->super);
    parsec_data_t* data;
    FILE *tmpf;
    char *buf;
    parsec_index_t i, j;
    int k;
    size_t ret;
    uint32_t myrank = tdesc->super.myrank;
    int eltsize =  parsec_datadist_getsizeoftype( tdesc->mtype );

    tmpf = fopen(filename, "r");
    if(NULL == tmpf) {
        parsec_warning("The file %s cannot be open", filename);
        return -1;
    }

    if ( tdesc->storage == PARSEC_MATRIX_TILE ) {
        for (i = 0 ; i < tdesc->mt ; i++)
            for ( j = 0 ; j< tdesc->nt ; j++) {
                if ( PARSEC_DC_RANK_OF( dc, i, j ) == myrank ) {
                    data = PARSEC_DC_DATA_OF( dc, i, j );
                    buf = parsec_data_get_ptr(data, 0);
                    ret = fread(buf, eltsize, tdesc->bsiz, tmpf );
                    if ( ret !=  tdesc->bsiz ) {
                        parsec_warning("The read on tile(%" PARSEC_INDEX_PRI ", %" PARSEC_INDEX_PRI ") read %zu elements instead of %zu",
                                i, j, ret, tdesc->bsiz);
                        fclose(tmpf);
                        return PARSEC_ERR_TRUNCATE;
                    }
                }
            }
    } else {
        for (i = 0 ; i < tdesc->mt ; i++)
            for ( j = 0 ; j< tdesc->nt ; j++) {
                if ( PARSEC_DC_RANK_OF( dc, i, j ) == myrank ) {
                    data = PARSEC_DC_DATA_OF( dc, i, j );
                    buf = parsec_data_get_ptr(data, 0);
                    for (k=0; k < tdesc->nb; k++) {
                        ret = fread(buf, eltsize, tdesc->mb, tmpf );
                        if ( ret !=  (size_t)tdesc->mb ) {
                            parsec_warning("The read on tile(%" PARSEC_INDEX_PRI ", %" PARSEC_INDEX_PRI ") read %zu elements instead of %d",
                                    i, j, ret, tdesc->mb);
                            fclose(tmpf);
                            return PARSEC_ERR_TRUNCATE;
                        }
                        buf += (size_t)eltsize * (size_t)tdesc->llm;
                    }
                }
            }
    }

    fclose(tmpf);
    return PARSEC_SUCCESS;
}
