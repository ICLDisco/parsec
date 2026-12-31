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

#include "parsec/mca/device/device_gpu.h"
#if defined(PARSEC_HAVE_DEV_CUDA_SUPPORT)
#include "parsec/mca/device/cuda/device_cuda.h"
#endif  /* defined(PARSEC_HAVE_DEV_CUDA_SUPPORT) */

#if defined(PARSEC_HAVE_MPI)
#include <mpi.h>
#endif
#include <string.h>

static parsec_data_key_t tiled_matrix_data_key(struct parsec_data_collection_s *desc, ...);

/* With PARSEC_MATRIX_LAPACK storage the host copy of a tile is a column-major
 * block with a leading dimension of llm, inside the matrix, while its device
 * copies are contiguous with a leading dimension of mb. Move only the rows and
 * columns of the tile: past the edge of the matrix there may be no memory, or
 * the memory of other tiles. */
static int
tiled_matrix_lapack_transfer(parsec_device_gpu_module_t        *gpu_device,
                             parsec_gpu_exec_stream_t          *gpu_stream,
                             parsec_data_copy_t                *dst,
                             parsec_data_copy_t                *src,
                             parsec_device_transfer_direction_t direction)
{
    const parsec_data_t *data = (parsec_device_gpu_transfer_direction_h2d == direction) ? src->original : dst->original;
    const parsec_tiled_matrix_t *tdesc = (const parsec_tiled_matrix_t*)data->dc;
    int m = data->key % tdesc->lmt;
    int n = data->key / tdesc->lmt;
    size_t elem_size = parsec_datadist_getsizeoftype(tdesc->mtype);
    size_t width  = (size_t)((tdesc->lm - m * tdesc->mb) < tdesc->mb ? (tdesc->lm - m * tdesc->mb) : tdesc->mb) * elem_size;
    size_t height = (size_t)((tdesc->ln - n * tdesc->nb) < tdesc->nb ? (tdesc->ln - n * tdesc->nb) : tdesc->nb);
    size_t host_pitch   = (size_t)tdesc->llm * elem_size;
    size_t device_pitch = (size_t)tdesc->mb * elem_size;
    size_t dst_pitch = (parsec_device_gpu_transfer_direction_h2d == direction) ? device_pitch : host_pitch;
    size_t src_pitch = (parsec_device_gpu_transfer_direction_h2d == direction) ? host_pitch : device_pitch;
    int rc;

#if defined(PARSEC_HAVE_DEV_CUDA_SUPPORT)
    if( PARSEC_DEV_CUDA & gpu_device->super.type ) {
        cudaError_t err = cudaMemcpy2DAsync(dst->device_private, dst_pitch,
                                            src->device_private, src_pitch, width, height,
                                            (parsec_device_gpu_transfer_direction_h2d == direction) ? cudaMemcpyHostToDevice
                                                                                                    : cudaMemcpyDeviceToHost,
                                            ((parsec_cuda_exec_stream_t*)gpu_stream)->cuda_stream);
        PARSEC_CUDA_CHECK_ERROR("cudaMemcpy2DAsync", err, { return PARSEC_ERROR; });
        return PARSEC_SUCCESS;
    }
#endif  /* defined(PARSEC_HAVE_DEV_CUDA_SUPPORT) */
    for( size_t col = 0; col < height; col++ ) {
        rc = gpu_device->memcpy_async(gpu_device, gpu_stream,
                                      (char*)dst->device_private + col * dst_pitch,
                                      (char*)src->device_private + col * src_pitch,
                                      width, direction);
        if( PARSEC_SUCCESS != rc ) return rc;
    }
    return PARSEC_SUCCESS;
}

static parsec_datatype_t
tiled_matrix_lapack_device_datatype(const parsec_data_t *data)
{
    const parsec_tiled_matrix_t *tdesc = (const parsec_tiled_matrix_t*)data->dc;
    return parsec_tiled_matrix_device_datatype(tdesc, data->key % tdesc->lmt, data->key / tdesc->lmt);
}

static const parsec_data_copy_ops_t tiled_matrix_lapack_copy_ops = {
    .transfer        = tiled_matrix_lapack_transfer,
    .device_datatype = tiled_matrix_lapack_device_datatype,
};

static int      tiled_matrix_key_to_string(struct parsec_data_collection_s * desc, parsec_data_key_t datakey, char * buffer, uint32_t buffer_size);

parsec_data_t*
parsec_tiled_matrix_create_data(parsec_tiled_matrix_t* matrix,
                         void* ptr,
                         int pos,
                         parsec_data_key_t key)
{
    parsec_tiled_matrix_t *owner = (NULL != matrix->owner) ? matrix->owner : matrix;
    assert( pos <= matrix->nb_local_tiles );
    parsec_data_t *data = parsec_data_create( matrix->data_map + pos,
                                              &(owner->super), key, ptr,
                                              matrix->bsiz * parsec_datadist_getsizeoftype(matrix->mtype),
                                              PARSEC_DATA_FLAG_PARSEC_MANAGED);
    /* Every caller sets the same datatype, before it uses the data */
    if( (PARSEC_MATRIX_LAPACK == matrix->storage) && (NULL != data->device_copies[0]) )
        data->device_copies[0]->dtt = parsec_tiled_matrix_tile_datatype(matrix, key % matrix->lmt, key / matrix->lmt);
    return data;
}

parsec_datatype_t
parsec_tiled_matrix_tile_datatype( const parsec_tiled_matrix_t *tdesc, int m, int n )
{
    int last_row = (m == tdesc->lmt - 1) && (PARSEC_DATATYPE_NULL != tdesc->bottom_dtt);
    int last_col = (n == tdesc->lnt - 1) && (PARSEC_DATATYPE_NULL != tdesc->right_dtt);
    if( last_row && last_col ) return tdesc->corner_dtt;
    if( last_row ) return tdesc->bottom_dtt;
    if( last_col ) return tdesc->right_dtt;
    return tdesc->super.default_dtt;
}

parsec_datatype_t
parsec_tiled_matrix_device_datatype( const parsec_tiled_matrix_t *tdesc, int m, int n )
{
    int last_row = (m == tdesc->lmt - 1) && (PARSEC_DATATYPE_NULL != tdesc->packed_bottom_dtt);
    int last_col = (n == tdesc->lnt - 1) && (PARSEC_DATATYPE_NULL != tdesc->packed_right_dtt);
    if( last_row && last_col ) return tdesc->packed_corner_dtt;
    if( last_row ) return tdesc->packed_bottom_dtt;
    if( last_col ) return tdesc->packed_right_dtt;
    return tdesc->packed_dtt;
}

static parsec_datatype_t
tiled_matrix_define_lapack_datatype( const parsec_tiled_matrix_t *tdesc, int rows, int cols, int ld )
{
    parsec_datatype_t elem_dt = PARSEC_DATATYPE_NULL, dtt = PARSEC_DATATYPE_NULL;
    ptrdiff_t extent;
    parsec_translate_matrix_type( tdesc->mtype, &elem_dt );
    if( PARSEC_SUCCESS != parsec_matrix_define_datatype(&dtt, elem_dt, PARSEC_MATRIX_FULL, 1 /*diag*/,
                                                        rows, cols, ld, -1 /*resized*/, &extent) ) {
        parsec_fatal("Unable to create a datatype for the edge tiles of the data collection.");
    }
    return dtt;
}

void parsec_tiled_matrix_define_edge_datatypes( parsec_tiled_matrix_t *tdesc, int default_rows, int default_cols )
{
    int last_rows = tdesc->lm - (tdesc->lmt - 1) * tdesc->mb;
    int last_cols = tdesc->ln - (tdesc->lnt - 1) * tdesc->nb;

    assert( PARSEC_MATRIX_LAPACK == tdesc->storage );
    if( (default_rows != tdesc->mb) || (default_cols != tdesc->nb) ) {
        parsec_type_free(&tdesc->packed_dtt);
        tdesc->packed_dtt = tiled_matrix_define_lapack_datatype(tdesc, default_rows, default_cols, tdesc->mb);
    }
    if( last_rows != default_rows ) {
        tdesc->bottom_dtt = tiled_matrix_define_lapack_datatype(tdesc, last_rows, default_cols, tdesc->llm);
        tdesc->packed_bottom_dtt = tiled_matrix_define_lapack_datatype(tdesc, last_rows, default_cols, tdesc->mb);
    }
    if( last_cols != default_cols ) {
        tdesc->right_dtt = tiled_matrix_define_lapack_datatype(tdesc, default_rows, last_cols, tdesc->llm);
        tdesc->packed_right_dtt = tiled_matrix_define_lapack_datatype(tdesc, default_rows, last_cols, tdesc->mb);
    }
    if( (last_rows != default_rows) && (last_cols != default_cols) ) {
        tdesc->corner_dtt = tiled_matrix_define_lapack_datatype(tdesc, last_rows, last_cols, tdesc->llm);
        tdesc->packed_corner_dtt = tiled_matrix_define_lapack_datatype(tdesc, last_rows, last_cols, tdesc->mb);
    }
}

void
parsec_tiled_matrix_destroy_data( parsec_tiled_matrix_t* matrix )
{
    if ( matrix->data_map != NULL ) {
        parsec_data_t **data = matrix->data_map;

        for(int i = 0; i < matrix->nb_local_tiles; i++, data++) {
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
                             int lm, int ln,
                             int i,  int j,
                             int m,  int n)
{
    parsec_data_collection_t *o = (parsec_data_collection_t*)tdesc;

    /* Super setup */
    parsec_data_collection_init( o, nodes, myrank );

    /* Change the common data_key */
    o->data_key = tiled_matrix_data_key;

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
    tdesc->owner    = tdesc;
    tdesc->mtype    = mtyp;
    tdesc->storage  = storage;
    tdesc->dtype    = parsec_matrix_type | dtype;
    tdesc->tileld   = (storage == PARSEC_MATRIX_TILE) ? mb : lm;
    tdesc->mb       = mb;
    tdesc->nb       = nb;
    tdesc->bsiz     = (size_t)mb * nb;

    /* Large matrix parameters */
    tdesc->lm = lm;
    tdesc->ln = ln;

    /* Large matrix derived parameters */
    /* tdesc->lm1 = (lm/mb); */
    /* tdesc->ln1 = (ln/nb); */
    tdesc->lmt = (lm%mb==0) ? (lm/mb) : (lm/mb+1);
    tdesc->lnt = (ln%nb==0) ? (ln/nb) : (ln/nb+1);

    /* Update lm and ln to include the padding */
    if ( storage != PARSEC_MATRIX_LAPACK ) {
        tdesc->lm = tdesc->lmt * tdesc->mb;
        tdesc->ln = tdesc->lnt * tdesc->nb;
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
    tdesc->mt = (i+m-1)/mb - i/mb + 1;
    tdesc->nt = (j+n-1)/nb - j/nb + 1;

    /* finish to update the main object properties */
    o->key_to_string = tiled_matrix_key_to_string;
    if( asprintf(&(o->key_dim), "(%d, %d)", tdesc->lmt, tdesc->lnt) <= 0 ) {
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

    tdesc->packed_dtt = PARSEC_DATATYPE_NULL;
    tdesc->bottom_dtt = tdesc->right_dtt = tdesc->corner_dtt = PARSEC_DATATYPE_NULL;
    tdesc->packed_bottom_dtt = tdesc->packed_right_dtt = tdesc->packed_corner_dtt = PARSEC_DATATYPE_NULL;
    if( storage == PARSEC_MATRIX_LAPACK ) {
        if( PARSEC_SUCCESS != parsec_matrix_define_datatype(&tdesc->packed_dtt, elem_dt,
                                                  PARSEC_MATRIX_FULL, 1 /*diag*/,
                                                  tdesc->mb, tdesc->nb, tdesc->mb /*ld*/,
                                                  -1/*resized*/, &extent)){
            parsec_fatal("Unable to create a datatype for the device copies of the data collection.");
        }
        o->copy_ops = &tiled_matrix_lapack_copy_ops;
    }
}

void
parsec_tiled_matrix_destroy( parsec_tiled_matrix_t *tdesc )
{
    parsec_data_collection_t *dc = (parsec_data_collection_t*)tdesc;
    parsec_type_free(&dc->default_dtt);
    if( PARSEC_DATATYPE_NULL != tdesc->packed_dtt ) {
        parsec_type_free(&tdesc->packed_dtt);
    }
    if( PARSEC_DATATYPE_NULL != tdesc->bottom_dtt ) parsec_type_free(&tdesc->bottom_dtt);
    if( PARSEC_DATATYPE_NULL != tdesc->right_dtt )  parsec_type_free(&tdesc->right_dtt);
    if( PARSEC_DATATYPE_NULL != tdesc->corner_dtt ) parsec_type_free(&tdesc->corner_dtt);
    if( PARSEC_DATATYPE_NULL != tdesc->packed_bottom_dtt ) parsec_type_free(&tdesc->packed_bottom_dtt);
    if( PARSEC_DATATYPE_NULL != tdesc->packed_right_dtt )  parsec_type_free(&tdesc->packed_right_dtt);
    if( PARSEC_DATATYPE_NULL != tdesc->packed_corner_dtt ) parsec_type_free(&tdesc->packed_corner_dtt);

    parsec_tiled_matrix_destroy_data( tdesc );
    parsec_data_collection_destroy( dc );
}

parsec_tiled_matrix_t *
parsec_tiled_matrix_submatrix( parsec_tiled_matrix_t *tdesc,
                        int i, int j, int m, int n)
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
    newdesc->mt = (i+m-1)/mb - i/mb + 1;
    newdesc->nt = (j+n-1)/nb - j/nb + 1;
    return newdesc;
}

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
    m += dc->i / dc->mb;
    n += dc->j / dc->nb;

    return ((n * dc->lmt) + m);
}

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
        parsec_warning("Wrong key_to_string for tile (%u, %u) key: %u", m, n, datakey);
    }
    return res;
}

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
    int i, j, k;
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
                if ( dc->rank_of( dc, i, j ) == myrank ) {
                    data = dc->data_of( dc, i, j );
                    buf = parsec_data_get_ptr(data, 0);
                    fwrite(buf, eltsize, tdesc->bsiz, tmpf );
                }
            }
    } else {
        for (i = 0 ; i < tdesc->mt ; i++)
            for ( j = 0 ; j< tdesc->nt ; j++) {
                if ( dc->rank_of( dc, i, j ) == myrank ) {
                    data = dc->data_of( dc, i, j );
                    buf = parsec_data_get_ptr(data, 0);
                    for (k=0; k<tdesc->nb; k++) {
                        fwrite(buf, eltsize, tdesc->mb, tmpf );
                        buf += eltsize * tdesc->lm;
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
    int i, j, k;
    size_t ret;
    uint32_t myrank = tdesc->super.myrank;
    int eltsize =  parsec_datadist_getsizeoftype( tdesc->mtype );

    tmpf = fopen(filename, "w");
    if(NULL == tmpf) {
        parsec_warning("The file %s cannot be open", filename);
        return -1;
    }

    if ( tdesc->storage == PARSEC_MATRIX_TILE ) {
        for (i = 0 ; i < tdesc->mt ; i++)
            for ( j = 0 ; j< tdesc->nt ; j++) {
                if ( dc->rank_of( dc, i, j ) == myrank ) {
                    data = dc->data_of( dc, i, j );
                    buf = parsec_data_get_ptr(data, 0);
                    ret = fread(buf, eltsize, tdesc->bsiz, tmpf );
                    if ( ret !=  tdesc->bsiz ) {
                        parsec_warning("The read on tile(%d, %d) read %zu elements instead of %zu",
                                i, j, ret, tdesc->bsiz);
                        fclose(tmpf);
                        return PARSEC_ERR_TRUNCATE;
                    }
                }
            }
    } else {
        for (i = 0 ; i < tdesc->mt ; i++)
            for ( j = 0 ; j< tdesc->nt ; j++) {
                if ( dc->rank_of( dc, i, j ) == myrank ) {
                    data = dc->data_of( dc, i, j );
                    buf = parsec_data_get_ptr(data, 0);
                    for (k=0; k < tdesc->nb; k++) {
                        ret = fread(buf, eltsize, tdesc->mb, tmpf );
                        if ( ret !=  (size_t)tdesc->mb ) {
                            parsec_warning("The read on tile(%d, %d) read %zu elements instead of %d",
                                    i, j, ret, tdesc->mb);
                            fclose(tmpf);
                            return PARSEC_ERR_TRUNCATE;
                        }
                        buf += eltsize * tdesc->lm;
                    }
                }
            }
    }

    fclose(tmpf);
    return PARSEC_SUCCESS;
}
