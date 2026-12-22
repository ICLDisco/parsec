/**
 * Copyright (c) 2019-2024 The University of Tennessee and The University
 *                         of Tennessee Research Foundation.  All rights
 *                         reserved.
 * Copyright (c) 2024-2026 NVIDIA Corporation.  All rights reserved.
 */

#include "parsec.h"
#include <unistd.h>
#include "parsec/data_distribution.h"
#include "parsec/data_dist/matrix/matrix.h"
#include "tests/tests_data.h"
#include "parsec/execution_stream.h"
#include "parsec/class/info.h"

#if defined(PARSEC_HAVE_DEV_CUDA_SUPPORT)
#include "parsec/mca/device/cuda/device_cuda_internal.h"
#include <cublas_v2.h>
#elif defined(PARSEC_HAVE_DEV_LEVEL_ZERO_SUPPORT)
#include "parsec/mca/device/level_zero/device_level_zero_internal.h"
#endif

#include "nvlink.h"
#include "nvlink_wrapper.h"

#if defined(PARSEC_HAVE_DEV_CUDA_SUPPORT)
static void destruct_cublas_handle(void *p)
{
    cublasHandle_t handle = (cublasHandle_t)p;
    cublasStatus_t status;
    if(NULL != handle) {
        status = cublasDestroy(handle);
        assert(status == CUBLAS_STATUS_SUCCESS);
        (void)status;
    }
}

static void *create_cublas_handle(void *obj, void *p)
{
    cublasHandle_t handle;
    cublasStatus_t status;
    parsec_cuda_exec_stream_t *stream = (parsec_cuda_exec_stream_t *)obj;
    (void)p;
    /* No need to call cudaSetDevice, as this has been done by PaRSEC before calling the task body */
    status = cublasCreate(&handle);
    assert(CUBLAS_STATUS_SUCCESS == status);
    status = cublasSetStream(handle, stream->cuda_stream);
    assert(CUBLAS_STATUS_SUCCESS == status);
    (void)status;
    return (void*)handle;
}

static void destroy_cublas_handle(void *_h, void *_n)
{
    cublasHandle_t cublas_handle = (cublasHandle_t)_h;
    cublasDestroy_v2(cublas_handle);
    (void)_n;
    (void)_h;
}
#endif

static void
__parsec_nvlink_destructor( parsec_nvlink_taskpool_t* nvlink_taskpool)
{
    int g, dev;
    parsec_matrix_block_cyclic_t *userM = nvlink_taskpool->_g_userM;
    parsec_matrix_block_cyclic_t *dcA = nvlink_taskpool->_g_descA;
    parsec_matrix_arena_datatype_destruct_free_type( & nvlink_taskpool->arenas_datatypes[PARSEC_nvlink_DEFAULT_ADT_IDX] );
    int rc = parsec_data_collection_unregister_memory(&dcA->super.super, PARSEC_DEVICES_ALL);
    PARSEC_CHECK_ERROR(rc, "unregister dcA");
    rc = parsec_data_collection_unregister_memory(&userM->super.super, PARSEC_DEVICES_ALL);
    PARSEC_CHECK_ERROR(rc, "unregister userM");
    parsec_data_free(dcA->mat);
#if defined(PARSEC_HAVE_DEV_CUDA_SUPPORT)
    /* Only CUDA/CUBLAS needs a handle per stream */
    parsec_info_unregister(&parsec_per_stream_infos, nvlink_taskpool->_g_CuHI, NULL);
#endif
    parsec_tiled_matrix_destroy( (parsec_tiled_matrix_t*)dcA );

    for(g = 0, dev = 0; dev < (int)parsec_nb_devices; dev++) {
        parsec_device_module_t *device = parsec_mca_device_get(dev);
        if( TARGET_DEVICE_TYPE & device->type ) {
            parsec_data_t *dta = ((parsec_dc_t*)userM)->data_of((parsec_dc_t*)userM, g, userM->super.super.myrank);
            parsec_data_copy_t *gpu_copy = parsec_data_get_copy(dta, device->device_index);
#if defined(PARSEC_HAVE_DEV_CUDA_SUPPORT)
            parsec_device_cuda_module_t *cuda_device = (parsec_device_cuda_module_t*)device;
            cudaError_t status = cudaSetDevice( cuda_device->cuda_index );
            PARSEC_CUDA_CHECK_ERROR( "(nvlink_wrapper) cudaSetDevice", status, {} );
            status = (cudaError_t)cudaFree( gpu_copy->device_private );
            PARSEC_CUDA_CHECK_ERROR( "(nvlink_wrapper) cudaFree", status, {} );
#elif defined(PARSEC_HAVE_DEV_LEVEL_ZERO_SUPPORT)
            parsec_device_level_zero_module_t *level_zero_device = (parsec_device_level_zero_module_t*)device;
            ze_result_t status = zeMemFree(level_zero_device->driver->ze_context, gpu_copy->device_private);
            PARSEC_LEVEL_ZERO_CHECK_ERROR( "(nvlink_wrapper) zeMemFree", status, {} );
#endif
            gpu_copy->device_private = NULL;
            parsec_data_copy_detach(dta, gpu_copy, device->device_index);
            PARSEC_DATA_COPY_RELEASE_NOCHECK(gpu_copy);
            g++;
        }
    }
    parsec_data_free(userM->mat);
    parsec_tiled_matrix_destroy( (parsec_tiled_matrix_t*)userM );

    free(dcA);
    free(userM);
}

PARSEC_OBJ_CLASS_INSTANCE(parsec_nvlink_taskpool_t, parsec_taskpool_t,
                          NULL, __parsec_nvlink_destructor);

parsec_taskpool_t* testing_nvlink_New( parsec_context_t *ctx, int depth, int mb )
{
    parsec_nvlink_taskpool_t* testing_handle = NULL;
    int *dev_index, nb, dev, i;
    parsec_matrix_block_cyclic_t *dcA;
    parsec_matrix_block_cyclic_t *userM;

    /** Find all GPU devices of the type this test targets */
    nb = parsec_context_query(ctx, PARSEC_CONTEXT_QUERY_DEVICES, TARGET_DEVICE_TYPE);
    assert(nb >= 0);
    dev_index = (int*)malloc(nb * sizeof(int));
    nb = 0;
    for(dev = 0; dev < (int)parsec_nb_devices; dev++) {
        parsec_device_module_t *device = parsec_mca_device_get(dev);
        if( TARGET_DEVICE_TYPE & device->type ) {
            dev_index[nb++] = device->device_index;
        }
    }

#if defined(PARSEC_HAVE_DEV_CUDA_SUPPORT)
    parsec_info_id_t CuHI = parsec_info_register(&parsec_per_stream_infos, "CUBLAS::HANDLE",
                                                 destroy_cublas_handle, NULL,
                                                 create_cublas_handle, NULL,
                                                 NULL);
    assert(CuHI != -1);
#else
    int CuHI = -1;
#endif

    /* A is used READ-ONLY by both GEMM1 and GEMM2 */
    dcA = (parsec_matrix_block_cyclic_t*)calloc(1, sizeof(parsec_matrix_block_cyclic_t));
    parsec_matrix_block_cyclic_init(dcA, PARSEC_MATRIX_DOUBLE, PARSEC_MATRIX_TILE,
                              ctx->my_rank,
                              mb, mb,
                              depth*mb, ctx->nb_nodes*mb,
                              0, 0,
                              depth*mb, ctx->nb_nodes*mb,
                              1, ctx->nb_nodes, 1, 1,
                              0, 0);
    const size_t mat_bytes = test_tile_storage_bytes(dcA);
    dcA->mat = parsec_data_allocate(mat_bytes);
    parsec_data_collection_set_key((parsec_data_collection_t*)dcA, "A");

    for(i = 0; i < dcA->super.nb_local_tiles * mb * mb; i++)
        ((double*)dcA->mat)[i] = (double)rand() / (double)RAND_MAX;

    /* GEMM1 tasks will create one data copy per GPU, and work on those.
     * see nvlink.jdf:MAKE_C tasks */


    /* userM is a user-managed matrix: the user creates the data copies
     * only on the GPU they want the GEMM2 to run. To simplify the code,
     * we use parsec_matrix_block_cyclic that requires to also have a CPU data
     * copy, then for each data, we allocate a GPU data copy */
    userM = (parsec_matrix_block_cyclic_t*)calloc(1, sizeof(parsec_matrix_block_cyclic_t));
    parsec_matrix_block_cyclic_init(userM, PARSEC_MATRIX_DOUBLE, PARSEC_MATRIX_TILE,
                              ctx->my_rank,
                              mb, mb,
                              nb*mb, ctx->nb_nodes*mb,
                              0, 0,
                              nb*mb, ctx->nb_nodes*mb,
                              1, 1,
                              1, 1,
                              0, 0);
    const size_t user_bytes = test_tile_storage_bytes(userM);
    userM->mat = parsec_data_allocate(user_bytes);
    memset(userM->mat, 0, user_bytes);
    int rc = parsec_data_collection_register_memory(&dcA->super.super, mat_bytes, PARSEC_DEVICES_ALL);
    PARSEC_CHECK_ERROR(rc, "register dcA");
    rc = parsec_data_collection_register_memory(&userM->super.super, user_bytes, PARSEC_DEVICES_ALL);
    PARSEC_CHECK_ERROR(rc, "register userM");

    /* Now, we create a GPU version of each tile. As these tiles will be accessed RW
     * in the JDF, this also pins the task on the GPU that we chose to host the tile */
    for(int g = 0, dev = 0; dev < (int)parsec_nb_devices; dev++) {
        parsec_device_module_t *device = parsec_mca_device_get(dev);
        if( TARGET_DEVICE_TYPE & device->type ) {
            /* We get the data from the data collection */
            parsec_data_t *dta = ((parsec_dc_t*)userM)->data_of((parsec_dc_t*)userM, g, ctx->my_rank);
            /* The corresponding data copy on CPU RAM */
            parsec_data_copy_t *cpu_copy = parsec_data_get_copy(dta, 0);
            /* And we create a new data copy on GPU */
            parsec_data_copy_t *gpu_copy = PARSEC_OBJ_NEW(parsec_data_copy_t);
#if defined(PARSEC_HAVE_DEV_CUDA_SUPPORT)
            /* We chose the GPU */
            parsec_device_cuda_module_t *cuda_device = (parsec_device_cuda_module_t*)device;
            cudaError_t status = cudaSetDevice( cuda_device->cuda_index );
            PARSEC_CUDA_CHECK_ERROR( "(nvlink_wrapper) cudaSetDevice", status, {return NULL;} );
            /* Allocate memory on it, for one tile */
            status = (cudaError_t)cudaMalloc( &gpu_copy->device_private, mb*mb*parsec_datadist_getsizeoftype(PARSEC_MATRIX_DOUBLE) );
            PARSEC_CUDA_CHECK_ERROR( "(nvlink_wrapper) cudaMalloc", status, {return NULL;} );
#elif defined(PARSEC_HAVE_DEV_LEVEL_ZERO_SUPPORT)
            parsec_device_level_zero_module_t *level_zero_device = (parsec_device_level_zero_module_t*)device;
            ze_device_mem_alloc_desc_t memAllocDesc = {
                .stype = ZE_STRUCTURE_TYPE_DEVICE_MEM_ALLOC_DESC,
                .pNext = NULL,
                .flags = ZE_DEVICE_MEM_ALLOC_FLAG_BIAS_UNCACHED,
                .ordinal = 0
            };
            /* Allocate memory on it, for one tile */
            ze_result_t status = zeMemAllocDevice(level_zero_device->driver->ze_context, &memAllocDesc,
                                                  mb*mb*parsec_datadist_getsizeoftype(PARSEC_MATRIX_DOUBLE), 128,
                                                  level_zero_device->ze_device, &gpu_copy->device_private);
            PARSEC_LEVEL_ZERO_CHECK_ERROR( "(nvlink_wrapper) zeMemAllocDevice", status, {return NULL;} );
#endif
            /* Attach this copy to the data, on the corresponding device */
            parsec_data_copy_attach(dta, gpu_copy, device->device_index);
            /* We also need to tell PaRSEC that the owner of this data is the GPU, or the
             * GPU might not be selected to work on that data */
            parsec_data_transfer_ownership_to_copy(dta, device->device_index, PARSEC_FLOW_ACCESS_RW);
            /* And copy the tile from CPU to GPU */
#if defined(PARSEC_HAVE_DEV_CUDA_SUPPORT)
            status = (cudaError_t)cudaMemcpy( gpu_copy->device_private,
                                              cpu_copy->device_private,
                                              dta->span,
                                              cudaMemcpyHostToDevice );
            PARSEC_CUDA_CHECK_ERROR( "(nvlink_wrapper) cudaMemcpy", status, {return NULL;} );
#elif defined(PARSEC_HAVE_DEV_LEVEL_ZERO_SUPPORT)
            /* Use the first stream of the device, the runtime has not started using it yet */
            parsec_level_zero_exec_stream_t *level_zero_stream = (parsec_level_zero_exec_stream_t*)level_zero_device->super.exec_stream[0];
            ze_fence_handle_t copy_fence = level_zero_stream->fences[0];
            status = zeFenceReset(copy_fence);
            PARSEC_LEVEL_ZERO_CHECK_ERROR( "(nvlink_wrapper) zeFenceReset", status, {return NULL;} );
            status = zeCommandListReset(level_zero_stream->command_lists[0]);
            PARSEC_LEVEL_ZERO_CHECK_ERROR( "(nvlink_wrapper) zeCommandListReset", status, {return NULL;} );
            status = zeCommandListAppendMemoryCopy(level_zero_stream->command_lists[0],
                                                   gpu_copy->device_private, cpu_copy->device_private,
                                                   dta->span, NULL, 0, NULL);
            PARSEC_LEVEL_ZERO_CHECK_ERROR( "(nvlink_wrapper) zeCommandListAppendMemoryCopy", status, {return NULL;} );
            status = zeCommandListClose(level_zero_stream->command_lists[0]);
            PARSEC_LEVEL_ZERO_CHECK_ERROR( "(nvlink_wrapper) zeCommandListClose", status, {return NULL;} );
            status = zeCommandQueueExecuteCommandLists(level_zero_stream->level_zero_cq, 1,
                                                       &level_zero_stream->command_lists[0], copy_fence);
            PARSEC_LEVEL_ZERO_CHECK_ERROR( "(nvlink_wrapper) zeCommandQueueExecuteCommandLists", status, {return NULL;} );
            while( 1 ) {
                status = zeFenceQueryStatus(copy_fence);
                if( ZE_RESULT_SUCCESS == status )
                    break;
                if( ZE_RESULT_NOT_READY != status ) {
                    PARSEC_LEVEL_ZERO_CHECK_ERROR( "(nvlink_wrapper) zeFenceQueryStatus", status, {return NULL;} );
                }
                usleep(1000);
            }
            /* Leave the stream as the runtime expects to find it: the runtime appends its first
             * copy to command_lists[0], which must not be closed, and executes it with this fence,
             * which must not be signaled. */
            status = zeCommandListReset(level_zero_stream->command_lists[0]);
            PARSEC_LEVEL_ZERO_CHECK_ERROR( "(nvlink_wrapper) zeCommandListReset", status, {return NULL;} );
            status = zeFenceReset(copy_fence);
            PARSEC_LEVEL_ZERO_CHECK_ERROR( "(nvlink_wrapper) zeFenceReset", status, {return NULL;} );
#endif
            g++;
        }
    }

    testing_handle = parsec_nvlink_new(dcA, userM, ctx->nb_nodes, CuHI, nb, dev_index);

    parsec_matrix_adt_define_square(&testing_handle->arenas_datatypes[PARSEC_nvlink_DEFAULT_ADT_IDX],
                                    parsec_datatype_double_complex_t, mb);

    return &testing_handle->super;
}

