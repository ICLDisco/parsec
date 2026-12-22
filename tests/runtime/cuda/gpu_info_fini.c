/*
 * Copyright (c) 2026 NVIDIA Corporation. All rights reserved.
 */
#include "parsec.h"
#include "parsec/mca/device/cuda/device_cuda.h"
#include "parsec/utils/zone_malloc.h"
#if defined(PARSEC_HAVE_MPI)
#include <mpi.h>
#endif

static int streams_released, allocations_released, errors;

static void sync_stream(void *object, void *data)
{
    parsec_cuda_exec_stream_t *stream = object;
    (void)data;
    if( cudaSuccess != cudaStreamSynchronize(stream->cuda_stream) )
        errors++;
    streams_released++;
}

static void free_allocation(void *object, void *data)
{
    parsec_device_gpu_module_t *gpu = data;
    if( streams_released != gpu->num_exec_streams || NULL == gpu->memory ) {
        errors++;
        return;
    }
    zone_free(gpu->memory, object);
    allocations_released++;
}

int main(int argc, char **argv)
{
    int expected_streams = 0;
#if defined(PARSEC_HAVE_MPI)
    int provided;
    MPI_Init_thread(NULL, NULL, MPI_THREAD_SERIALIZED, &provided);
#endif
    parsec_context_t *context = parsec_init(1, &argc, &argv);
    if( NULL == context )
        return 1;

    for( unsigned int i = 0; i < parsec_nb_devices; i++ ) {
        parsec_device_module_t *device = parsec_mca_device_get(i);
        if( PARSEC_DEV_CUDA != device->type )
            continue;

        parsec_device_gpu_module_t *gpu = (parsec_device_gpu_module_t *)device;
        parsec_info_id_t stream_id = parsec_info_register(&parsec_per_stream_infos, "sync_stream",
                                                          sync_stream, NULL, NULL, NULL, NULL);
        parsec_info_id_t device_id = parsec_info_register(&parsec_per_device_infos, "free_allocation",
                                                          free_allocation, gpu, NULL, NULL, NULL);
        expected_streams = gpu->num_exec_streams;
        for( int j = 0; j < expected_streams; j++ ) {
            if( NULL != parsec_info_set(&gpu->exec_stream[j]->infos, stream_id, gpu->exec_stream[j]) )
                errors++;
        }
        void *allocation = zone_malloc(gpu->memory, 1);
        if( NULL == allocation || NULL != parsec_info_set(&device->infos, device_id, allocation) )
            errors++;
        break;
    }

    /* Leave both keys registered: parsec_fini must run the callbacks. */
    parsec_fini(&context);
#if defined(PARSEC_HAVE_MPI)
    MPI_Finalize();
#endif
    if( 0 == expected_streams )
        return -PARSEC_ERR_DEVICE;
    if( 0 != errors || expected_streams != streams_released || 1 != allocations_released ) {
        fprintf(stderr, "Info teardown: %d/%d streams, %d/1 allocations, %d errors\n",
                streams_released, expected_streams, allocations_released, errors);
        return 1;
    }
    return 0;
}
