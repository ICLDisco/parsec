/*
 * Copyright (c) 2010-2025 The University of Tennessee and The University
 *                         of Tennessee Research Foundation.  All rights
 *                         reserved.
 * Copyright (c) 2024-2026 NVIDIA Corporation.  All rights reserved.
 * Copyright (c) 2026      Stony Brook University. All rights reserved.
 */

#include "parsec/parsec_config.h"
#include "parsec/parsec_internal.h"
#include "parsec/sys/atomic.h"

#include "parsec/utils/mca_param.h"
#include "parsec/constants.h"

#if defined(PARSEC_HAVE_DEV_CUDA_SUPPORT)
#include "parsec/runtime.h"
#include "parsec/data_internal.h"
#include "parsec/mca/device/cuda/device_cuda_internal.h"
#include "parsec/profiling.h"
#include "parsec/execution_stream.h"
#include "parsec/arena.h"
#include "parsec/scheduling.h"
#include "parsec/utils/debug.h"
#include "parsec/utils/argv.h"
#include "parsec/utils/zone_malloc.h"
#include "parsec/class/lifo.h"
#include "parsec/class/parsec_heap.h"
#include <stddef.h>

#include <cuda.h>
#include <cuda_runtime_api.h>
#if defined(PARSEC_HAVE_CUDA_GDRCOPY)
#include <gdrapi.h>
#endif  /* defined(PARSEC_HAVE_CUDA_GDRCOPY) */

/**
 * According to
 * https://docs.nvidia.com/cuda/cuda-compiler-driver-nvcc/index.html#gpu-feature-list
 * and
 * https://docs.nvidia.com/cuda/cuda-compiler-driver-nvcc/index.html#virtual-architecture-feature-list
 * we should limit the list of supported architectures to more recent setups.
 */
static int cuda_legal_compute_capabilities[] = {35, 37, 50, 52, 53, 60, 61, 62, 70, 72, 75, 80, 90};

/* look up how many FMA per cycle in single/double, per cuda MP
 * precision.
 * The following table provides updated values for future archs
 * http://docs.nvidia.com/cuda/cuda-c-programming-guide/index.html#arithmetic-instructions
 */
static int parsec_cuda_device_lookup_cudamp_floprate(const struct cudaDeviceProp* prop, int *drate, int *srate, int *trate, int *hrate)
{
    /* Some sane defaults for unknown architectures */
    *srate = 8;
    *drate = 1;
    *hrate = *trate = 0;  /* not supported */

#if !defined(PARSEC_HAVE_DEV_HIP_SUPPORT)
    int major = prop->major;
    int minor = prop->minor;
    if ((major == 3 && minor == 0) ||
        (major == 3 && minor == 2)) {
        *srate = 192;
        *drate = 8;
    } else if ((major == 3 && minor == 5) ||
               (major == 3 && minor == 7)) {
        *srate = 192;
        *drate = 64;
    } else if ((major == 5 && minor == 0) ||
               (major == 5 && minor == 2)) {
        *srate = 128;
        *drate = 4;
    } else if (major == 5 && minor == 3) {
        *hrate = 256;
        *srate = 128;
        *drate = 4;
    } else if (major == 6 && minor == 0) {
        *hrate = 128;
        *srate = 64;
        *drate = 32;
    } else if (major == 6 && minor == 1) {
        *hrate = 2;
        *srate = 128;
        *drate = 4;
    } else if (major == 6 && minor == 2) {
        *hrate = 256;
        *srate = 128;
        *drate = 4;
    } else if (major == 7 && minor == 0) {
        *hrate = 128;
        *trate = 512;
        *srate = 64;
        *drate = 32;
    } else if (major == 7 && minor == 5) {
        *hrate = 128;
        *trate = 512;
        *srate = 64;
        *drate = 2;
    } else if (major == 8 && minor == 0) {
        *hrate = 256;
        *trate = 512;
        *srate = 64;
        *drate = 32;
    } else if (major == 8 && minor == 6) {
        *hrate = 256;
        *trate = 512;
        *srate = 128;
        *drate = 2;
    } else if (major == 8 && minor == 9) {
        *hrate = 256;
        *trate = 512;
        *srate = 128;
        *drate = 2;
    } else if (major == 9 && minor == 0) {
        *hrate = 3712;
        *trate = 1856;
        *srate = 128;
        *drate = 64;
    } else { /* Unknown device */
        return PARSEC_ERR_NOT_IMPLEMENTED;
    }
#else
    /* AMD devices all report the same major/minor so we need to use the arch number
     * https://rocm.docs.amd.com/en/latest/release/gpu_os_support.html
     *
     * https://docs.amd.com/en/latest/understand/gpu_arch contains the FMA/cycle for
     * recent architectures. This list will assume MFMA if available for the type.
     * divide by 2 the numbers because they already double count FMAs in that source.
     */
    const char *name = prop->gcnArchName;
    if(0 == strncasecmp("gfx90a", name, 6)) {
        *hrate = 512;
        *srate = 128;
        *drate = 128;
    } else if(0 == strncasecmp("gfx908", name, 6)) {
        *hrate = 512;
        *srate = 128;
        *drate = 32;
    } else if(0 == strncasecmp("gfx906", name, 6)) {
        *hrate = 128;
        *srate = 64;
        *drate = 32;
    } else { /* unknown device */
        return PARSEC_ERR_NOT_IMPLEMENTED;
    }
#endif
    return PARSEC_SUCCESS;
}

static int parsec_cuda_all_devices_attached(parsec_device_module_t *device)
{
    parsec_device_cuda_module_t *source_gpu, *target_gpu;
    cudaError_t cudastatus;

    source_gpu = (parsec_device_cuda_module_t*)device;
    int i = device->device_index;
    int canAccessPeer;
    /* cudaHostRegisterPortable serves all CUDA devices, independently of peer access. */
    for( uint32_t j = 0; (j < parsec_nb_devices) && (j < 32); j++ ) {
        parsec_device_module_t *peer = parsec_mca_device_get(j);
        if( (NULL != peer) && (peer->component == device->component) )
            device->memory_registration_mask |= UINT32_C(1) << j;
    }

    /* A device always reaches its own memory, whatever it can do with its
     * peers. This bit has to be set before the mask can be abandoned below,
     * as the rest of the runtime reads it to tell a copy that is already
     * here from one that would have to be moved. */
    source_gpu->super.peer_access_mask = (int16_t)(1 << i);

    if( ! ( (1<<i) & parsec_cuda_nvlink_mask ) ) {
        /* The user disabled NVLINK for that GPU */
        parsec_device_gpu_discover_peer_mesh();
        return PARSEC_SUCCESS;
    }

    cudastatus = cudaSetDevice( source_gpu->cuda_index );
    PARSEC_CUDA_CHECK_ERROR( "(parsec_device_cuda_component_query) cudaSetDevice", cudastatus,
                            {return PARSEC_ERR_DEVICE;} );

    for( int j = 0; NULL != (target_gpu = (parsec_device_cuda_module_t*)parsec_device_cuda_component.modules[j]); j++ ) {
        if( target_gpu == source_gpu ) continue;  /* self-access is already set */
        /* Communication mask */
        cudastatus = cudaDeviceCanAccessPeer( &canAccessPeer, source_gpu->cuda_index, target_gpu->cuda_index );
        PARSEC_CUDA_CHECK_ERROR( "(parsec_device_cuda_component_query) cudaDeviceCanAccessPeer", cudastatus,
                                 {continue;} );
        if( 1 == canAccessPeer ) {
            cudastatus = cudaDeviceEnablePeerAccess( target_gpu->cuda_index, 0 );
            PARSEC_CUDA_CHECK_ERROR( "(parsec_device_cuda_component_query) cuCtxEnablePeerAccess", cudastatus,
                                     {continue;} );
            source_gpu->super.peer_access_mask = (int16_t)(source_gpu->super.peer_access_mask |
                (int16_t)(1 << target_gpu->super.super.device_index));
        }
    }
    parsec_device_gpu_discover_peer_mesh();
    return PARSEC_SUCCESS;
}

/**
 * Find the registration (or page-locked allocation) that contains ptr: 1 and its
 * range if there is one, 0 if ptr is pageable, a negative error code otherwise.
 * The address lookup needs a current context, so the primary context of the
 * device is made current for the call and the caller's device is restored.
 */
static int
parsec_cuda_memory_lookup(parsec_device_module_t* device, const void* ptr,
                          uintptr_t* base, size_t* size)
{
    parsec_device_cuda_module_t *cuda_device = (parsec_device_cuda_module_t*)device;
    CUdeviceptr range_base = 0;
    CUresult lookup_status;
    cudaError_t status;
    int caller_device, rc;

    status = cudaGetDevice(&caller_device);
    PARSEC_CUDA_CHECK_ERROR( "(parsec_cuda_memory_lookup) cudaGetDevice", status, {return PARSEC_ERROR;} );
    status = cudaSetDevice(cuda_device->cuda_index);
    PARSEC_CUDA_CHECK_ERROR( "(parsec_cuda_memory_lookup) cudaSetDevice", status, {return PARSEC_ERROR;} );

    lookup_status = cuMemGetAddressRange(&range_base, size, (CUdeviceptr)(uintptr_t)ptr);
    if( CUDA_SUCCESS == lookup_status ) {
        /* ROCm can return a valid size but a NULL base for hipHostRegister.
         * Keep the size_t extent: the HIP range-size attribute is only 32 bits. */
        if( 0 == range_base ) {
            lookup_status = cuPointerGetAttribute(&range_base, CU_POINTER_ATTRIBUTE_RANGE_START_ADDR,
                                                  (CUdeviceptr)(uintptr_t)ptr);
        }
        if( (CUDA_SUCCESS != lookup_status) || (0 == range_base) ) {
            /* A known range with an unknown base is not safe to register again. */
            parsec_warning("%s:%d (parsec_cuda_memory_lookup) cannot determine range start for %p (status %d)",
                           __FILE__, __LINE__, ptr, (int)lookup_status);
            rc = PARSEC_ERROR;
        } else {
            *base = (uintptr_t)range_base;
            rc = 1;
        }
    } else if( (CUDA_ERROR_NOT_FOUND == lookup_status) || (CUDA_ERROR_INVALID_VALUE == lookup_status) ) {
        rc = 0;
    } else {
        parsec_warning("%s:%d (parsec_cuda_memory_lookup) cuMemGetAddressRange on %p failed with error %d",
                       __FILE__, __LINE__, ptr, (int)lookup_status);
        rc = PARSEC_ERROR;
    }

    status = cudaSetDevice(caller_device);
    PARSEC_CUDA_CHECK_ERROR( "(parsec_cuda_memory_lookup) cudaSetDevice", status, {return PARSEC_ERROR;} );
    return rc;
}

static int
parsec_cuda_memory_is_registered(parsec_device_module_t* device, const void* ptr, size_t length)
{
    uintptr_t base;
    size_t size;
    int rc = parsec_cuda_memory_lookup(device, ptr, &base, &size);

    if( 1 != rc ) return rc;
    return ((uintptr_t)ptr + length) <= (base + size);
}

static int
parsec_cuda_memory_register(parsec_device_module_t* device, void* ptr, size_t length)
{
    cudaError_t status;
    (void)device;

    /*
     * We rely on the thread-safety of the CUDA interface to register the memory
     * as another thread might be submitting tasks at the same time
     * (cuda_scheduling.h), and we do not set a device since we register it for
     * all devices.
     */
    status = cudaHostRegister(ptr, length, cudaHostRegisterPortable );
    PARSEC_CUDA_CHECK_ERROR( "(parsec_cuda_memory_register) cudaHostRegister", status,
                            { return PARSEC_ERROR; } );
    return PARSEC_SUCCESS;
}

static int parsec_cuda_memory_unregister(parsec_device_module_t* device, void* ptr, size_t length)
{
    cudaError_t status;
    (void)device; (void)length;

    /*
     * We rely on the thread-safety of the CUDA interface to unregister the memory
     * as another thread might be submitting tasks at the same time (cuda_scheduling.h)
     */
    status = cudaHostUnregister(ptr);
    PARSEC_CUDA_CHECK_ERROR( "(parsec_cuda_memory_unregister) cudaHostUnregister", status,
                            { return PARSEC_ERROR; } );
    return PARSEC_SUCCESS;
}

static void* parsec_cuda_find_incarnation(parsec_device_gpu_module_t* gpu_device,
                                          const char* fname)
{
    char library_name[FILENAME_MAX], function_name[FILENAME_MAX], *env;
    parsec_device_cuda_module_t *cuda_device = (parsec_device_cuda_module_t*)gpu_device;
    int index, capability = cuda_device->major * 10 + cuda_device->minor;
    int rc;
    void *fn = NULL;
    char** argv = NULL;

    rc = gpu_device->set_device(gpu_device);
    if( PARSEC_SUCCESS != rc )
        return NULL;

    for( index = 0; index < (int)(sizeof(cuda_legal_compute_capabilities)/sizeof(int)); index++ ) {
        if(cuda_legal_compute_capabilities[index] >= capability) {
            break;
        }
    }
    /* Current position is either equal or larger than the current capability,
     * so we need to move one position back for the next iteration, such that
     * the first test is with the device capability and then we fall back on
     * the list of supported architectures.
     */
    index--;

    /**
     * Prepare the list of PATH or FILE to be searched for a CUDA shared library.
     * In any case this list might be a list of ; separated possible targets,
     * where each target can be either a directory or a specific file.
     */
    env = getenv("PARSEC_CUCORES_LIB");
    if( NULL != env ) {
        argv = parsec_argv_split(env, ';');
    } else if( NULL != parsec_cuda_lib_path ) {
        argv = parsec_argv_split(parsec_cuda_lib_path, ';');
    }

    snprintf(function_name, FILENAME_MAX, "%s_sm%2d", fname, capability);
  retry_lesser_sm_version:
    /* Try this by default, if not present its fine. CUCORES_LIB above can
     * contain a path to the fully named library if this default does not make
     * sense. */
    snprintf(library_name, FILENAME_MAX, "%s.so", fname);

    fn = parsec_device_find_function(function_name, library_name, (const char**)argv);
    if( NULL == fn ) {  /* look for the function with lesser capabilities */
        parsec_debug_verbose(10, parsec_gpu_output_stream,
                            "No function %s found for CUDA device %s",
                            function_name, gpu_device->super.name);
        if( -1 <= index ) {  /* we bail out at -2 */
            if( -1 == index ) {
                snprintf(function_name, FILENAME_MAX, "%s", fname);
            } else {
               capability = cuda_legal_compute_capabilities[index];
               snprintf(function_name, FILENAME_MAX, "%s_sm%2d", fname, capability);
            }
            index--;
            goto retry_lesser_sm_version;
        }
    }

    if( NULL != argv )
        parsec_argv_free(argv);

    return fn;
}

static int parsec_cuda_set_device(parsec_device_gpu_module_t *gpu)
{
    cudaError_t status;
    parsec_device_cuda_module_t *cuda_device = (parsec_device_cuda_module_t *)gpu;

    status = cudaSetDevice(cuda_device->cuda_index);
    PARSEC_CUDA_CHECK_ERROR( "cudaSetDevice", status, {return PARSEC_ERROR;} );
    return PARSEC_SUCCESS;
}

#if defined(PARSEC_HAVE_CUDA_GDRCOPY)
/**
 * GDRCopy maps device memory in the host address space through the BAR of the
 * GPU, which lets the CPU move short data with a plain memcpy, without the
 * latency of a copy on a stream and of the event that tracks it.
 *
 * Only the memory pool of the device is mapped: with PARSEC_GPU_ALLOC_PER_TILE
 * the device memory is allocated and released piecemeal, from any thread, and
 * GDRCopy is not used.
 */
struct parsec_cuda_gdr_region_s {
    uintptr_t  device_base;  /**< first device address of the allocation */
    size_t     size;         /**< size of the allocation */
    char      *host_base;    /**< host address of device_base */
    void      *map_base;     /**< mapping returned by gdr_map, aligned on a GPU page */
    size_t     map_size;
    gdr_mh_t   handle;
};
typedef struct parsec_cuda_gdr_region_s parsec_cuda_gdr_region_t;

/* Shared by all the devices, NULL when GDRCopy is not used */
static gdr_t parsec_cuda_gdr = NULL;

int parsec_cuda_gdrcopy_open(void)
{
    int major, minor, drv_major = -1, drv_minor = -1;

    if( parsec_cuda_gdrcopy_h2d_limit < 0 ) parsec_cuda_gdrcopy_h2d_limit = 0;
    if( parsec_cuda_gdrcopy_d2h_limit < 0 ) parsec_cuda_gdrcopy_d2h_limit = 0;
    if( !parsec_cuda_gdrcopy_enabled ||
        ((0 == parsec_cuda_gdrcopy_h2d_limit) && (0 == parsec_cuda_gdrcopy_d2h_limit)) )
        return PARSEC_SUCCESS;

    parsec_cuda_gdr = gdr_open();
    if( NULL == parsec_cuda_gdr ) {
        parsec_debug_verbose(3, parsec_gpu_output_stream,
                             "GDRCopy cannot be opened (is the gdrdrv module loaded?): all transfers use the CUDA streams");
        return PARSEC_ERR_NOT_FOUND;
    }
    /* A library that does not match the gdrdrv driver may pin but not map */
    gdr_runtime_get_version(&major, &minor);
    (void)gdr_driver_get_version(parsec_cuda_gdr, &drv_major, &drv_minor);
    parsec_debug_verbose(5, parsec_gpu_output_stream,
                         "GDRCopy %d.%d (gdrdrv %d.%d) moves the transfers of up to %d bytes to and %d bytes from the CUDA devices",
                         major, minor, drv_major, drv_minor, parsec_cuda_gdrcopy_h2d_limit, parsec_cuda_gdrcopy_d2h_limit);
    return PARSEC_SUCCESS;
}

void parsec_cuda_gdrcopy_close(void)
{
    if( NULL != parsec_cuda_gdr ) {
        (void)gdr_close(parsec_cuda_gdr);
        parsec_cuda_gdr = NULL;
    }
}

/* Map the memory pool of the device. Failing to do so is not an error (the BAR
 * may be too small to cover the pool): the transfers then use the streams. */
static void
parsec_cuda_gdr_map_pool(parsec_device_cuda_module_t *cuda_device, void *ptr, size_t bytes)
{
    parsec_cuda_gdr_region_t *region;
    unsigned int sync_memops = 1;
    gdr_info_t info;
    CUresult custatus;
    int rc;

    if( (NULL == parsec_cuda_gdr) || (NULL != cuda_device->gdr_pool) )
        return;
    region = (parsec_cuda_gdr_region_t*)calloc(1, sizeof(parsec_cuda_gdr_region_t));
    if( NULL == region ) return;

    /* Keep the synchronous CUDA operations on this memory ordered with the
     * accesses through the mapping, as required by GPUDirect RDMA */
    custatus = cuPointerSetAttribute(&sync_memops, CU_POINTER_ATTRIBUTE_SYNC_MEMOPS, (CUdeviceptr)(uintptr_t)ptr);
    if( CUDA_SUCCESS != custatus ) {
        parsec_debug_verbose(3, parsec_gpu_output_stream,
                             "GPU[%d:%s] cannot set SYNC_MEMOPS on the memory pool (error %d): GDRCopy disabled",
                             cuda_device->super.super.device_index, cuda_device->super.super.name, (int)custatus);
        goto release_region;
    }
    /* The driver aligns the pinned range on GPU pages, info tells where it starts */
    rc = gdr_pin_buffer(parsec_cuda_gdr, (unsigned long)(uintptr_t)ptr, bytes, 0, 0, &region->handle);
    if( 0 != rc ) {
        parsec_debug_verbose(3, parsec_gpu_output_stream,
                             "GPU[%d:%s] GDRCopy cannot pin the %zu bytes of the memory pool (error %d): GDRCopy disabled",
                             cuda_device->super.super.device_index, cuda_device->super.super.name, bytes, rc);
        goto release_region;
    }
    rc = gdr_get_info(parsec_cuda_gdr, region->handle, &info);
    if( 0 == rc ) {
        region->map_size = info.mapped_size;
        rc = gdr_map(parsec_cuda_gdr, region->handle, &region->map_base, region->map_size);
    }
    if( 0 != rc ) {
        parsec_debug_verbose(3, parsec_gpu_output_stream,
                             "GPU[%d:%s] GDRCopy cannot map the %zu bytes of the memory pool (error %d): GDRCopy disabled",
                             cuda_device->super.super.device_index, cuda_device->super.super.name, bytes, rc);
        (void)gdr_unpin_buffer(parsec_cuda_gdr, region->handle);
        goto release_region;
    }
    region->device_base = (uintptr_t)ptr;
    region->size        = bytes;
    region->host_base   = (char*)region->map_base + ((uintptr_t)ptr - (uintptr_t)info.va);
    cuda_device->gdr_pool = region;
    parsec_debug_verbose(5, parsec_gpu_output_stream,
                         "GPU[%d:%s] GDRCopy maps the %zu bytes of the memory pool",
                         cuda_device->super.super.device_index, cuda_device->super.super.name, bytes);
    return;

  release_region:
    free(region);
}

/* Must be called before the pool is released: the mapping pins its pages. */
static void
parsec_cuda_gdr_unmap_pool(parsec_device_cuda_module_t *cuda_device)
{
    parsec_cuda_gdr_region_t *region = cuda_device->gdr_pool;

    if( NULL == region ) return;
    cuda_device->gdr_pool = NULL;
    (void)gdr_unmap(parsec_cuda_gdr, region->handle, region->map_base, region->map_size);
    (void)gdr_unpin_buffer(parsec_cuda_gdr, region->handle);
    free(region);
}

/**
 * Move the data with the CPU if it is short enough and its device side is in
 * the mapped pool. Returns 1 if the data was moved, 0 if the transfer is left
 * to the stream.
 *
 * The data is in place on return, before any copy already queued on the stream
 * completes. That is safe because the runtime never relies on the order of the
 * copies of a stream: a copy to the device targets memory no device work is
 * using, and a copy from the device starts once the host has seen the event of
 * the work that produced its source. The store fence that ends
 * gdr_copy_to_mapping makes the data visible to the work submitted after it.
 */
static int
parsec_cuda_gdr_copy(parsec_device_cuda_module_t *cuda_device, void *dest, void *source,
                     size_t bytes, parsec_device_transfer_direction_t direction)
{
    parsec_cuda_gdr_region_t *region = cuda_device->gdr_pool;
    uintptr_t device_ptr;
    int rc;

    if( NULL == region ) return 0;
    if( parsec_device_gpu_transfer_direction_h2d == direction ) {
        if( bytes > (size_t)parsec_cuda_gdrcopy_h2d_limit ) return 0;
        device_ptr = (uintptr_t)dest;
    } else if( parsec_device_gpu_transfer_direction_d2h == direction ) {
        if( bytes > (size_t)parsec_cuda_gdrcopy_d2h_limit ) return 0;
        device_ptr = (uintptr_t)source;
    } else {
        return 0;
    }
    if( (device_ptr < region->device_base) ||
        ((device_ptr + bytes) > (region->device_base + region->size)) )
        return 0;

    if( parsec_device_gpu_transfer_direction_h2d == direction ) {
        rc = gdr_copy_to_mapping(region->handle, region->host_base + (device_ptr - region->device_base),
                                 source, bytes);
    } else {
        rc = gdr_copy_from_mapping(region->handle, dest,
                                   region->host_base + (device_ptr - region->device_base), bytes);
    }
    if( 0 != rc ) {
        parsec_warning("GPU[%d:%s] GDRCopy failed to move %zu bytes (error %d), using the stream instead",
                       cuda_device->super.super.device_index, cuda_device->super.super.name, bytes, rc);
        return 0;
    }
    return 1;
}
#endif  /* defined(PARSEC_HAVE_CUDA_GDRCOPY) */

static int parsec_cuda_memcpy_async(struct parsec_device_gpu_module_s *gpu, struct parsec_gpu_exec_stream_s *gpu_stream,
                                        void *dest, void *source, size_t bytes, parsec_device_transfer_direction_t direction)
{
    cudaError_t status;
    enum cudaMemcpyKind kind;
    parsec_cuda_exec_stream_t *cuda_stream = (parsec_cuda_exec_stream_t *)gpu_stream;

    (void)gpu;

#if defined(PARSEC_HAVE_CUDA_GDRCOPY)
    if( parsec_cuda_gdr_copy((parsec_device_cuda_module_t*)gpu, dest, source, bytes, direction) )
        return PARSEC_SUCCESS;
#endif  /* defined(PARSEC_HAVE_CUDA_GDRCOPY) */

    switch(direction) {
    case parsec_device_gpu_transfer_direction_d2d:
        kind = cudaMemcpyDeviceToDevice;
        break;
    case parsec_device_gpu_transfer_direction_d2h:
        kind = cudaMemcpyDeviceToHost;
        break;
    case parsec_device_gpu_transfer_direction_h2d:
        kind = cudaMemcpyHostToDevice;
        break;
    default:
        PARSEC_CUDA_CHECK_ERROR( "Translate parsec_device_transfer_direction_t to cudaMemcpyKind", cudaErrorInvalidValue, {return PARSEC_ERROR;} );
    }

    status =  cudaMemcpyAsync( dest, source, bytes, kind, cuda_stream->cuda_stream );
    PARSEC_CUDA_CHECK_ERROR( "cudaMemcpyAsync", status, {return PARSEC_ERROR;} );
    return PARSEC_SUCCESS;
}

#if CUDART_VERSION >= 12080
/**
 * @brief Native implementation of parsec_device_memcpy_multi_async_fn_t using
 *    cudaMemcpyBatchAsync (introduced in CUDA 12.8). @p dsts/@p srcs/@p sizes are
 *    forwarded to cudaMemcpyBatchAsync as-is -- no repacking -- since its parameter
 *    shape is exactly the parallel-array layout parsec_device_memcpy_multi_async_fn_t
 *    already uses. @p directions is unused here: cudaMemcpyBatchAsync infers each
 *    copy's kind from the pointers themselves (unified addressing), unlike the
 *    single-item cudaMemcpyAsync which needs an explicit cudaMemcpyKind.
 *    All items share the same cudaMemcpyAttributes (stream-ordered access, matching
 *    the semantics of the individual cudaMemcpyAsync calls this replaces); location
 *    hints are left unset since they only matter for managed memory, which PaRSEC
 *    does not use for these buffers. The cudaMemcpyBatchAsync signature dropped its
 *    failIdx parameter, and made its pointer arrays const (srcs is void ** in CUDA
 *    12.8 and 12.9), in CUDA 13.0; guard both forms. Neither form is asked to
 *    report failIdx: this function's signature (parsec_device_memcpy_multi_async_fn_t)
 *    has no partial-submission out-parameter, so there is nowhere to forward it to.
 */
static int parsec_cuda_memcpy_batch_async(struct parsec_device_gpu_module_s *gpu, struct parsec_gpu_exec_stream_s *gpu_stream,
                                          void **dsts, void **srcs, size_t *sizes,
                                          parsec_device_transfer_direction_t *directions, int nb_items)
{
    parsec_cuda_exec_stream_t *cuda_stream = (parsec_cuda_exec_stream_t *)gpu_stream;
    struct cudaMemcpyAttributes attrs = {0};
    size_t attrsIdx = 0;
    cudaError_t cudaStatus;

    (void)gpu;

    if( 0 == nb_items )
        return PARSEC_SUCCESS;

    if (1 == nb_items) {
        // short-cut to the single-item memcpy_async implementation, which takes
        // into account the direction parameter and is more efficient than cudaMemcpyBatchAsync for a single item.
        return parsec_cuda_memcpy_async(gpu, gpu_stream, dsts[0], srcs[0], sizes[0], directions[0]);
    }

    attrs.srcAccessOrder = cudaMemcpySrcAccessOrderStream;

#if CUDART_VERSION >= 13000
    cudaStatus = cudaMemcpyBatchAsync(dsts, (const void *const *)srcs, sizes, (size_t)nb_items,
                                      &attrs, &attrsIdx, 1 /* numAttrs */,
                                      cuda_stream->cuda_stream);
#else
    cudaStatus = cudaMemcpyBatchAsync(dsts, srcs, sizes, (size_t)nb_items,
                                      &attrs, &attrsIdx, 1 /* numAttrs */,
                                      NULL /* failIdx: unused, we don't need to know which item failed */,
                                      cuda_stream->cuda_stream);
#endif
    PARSEC_CUDA_CHECK_ERROR( "cudaMemcpyBatchAsync", cudaStatus, {return PARSEC_ERROR;} );
    return PARSEC_SUCCESS;
}

#if defined(PARSEC_HAVE_CUDA_GDRCOPY)
/**
 * @brief parsec_device_memcpy_multi_async_fn_t moving the short items with
 *    GDRCopy, and the others with a single cudaMemcpyBatchAsync. The items left
 *    to the stream are packed in place at the front of the arrays of the caller.
 */
static int parsec_cuda_memcpy_multi_async(struct parsec_device_gpu_module_s *gpu, struct parsec_gpu_exec_stream_s *gpu_stream,
                                          void **dsts, void **srcs, size_t *sizes,
                                          parsec_device_transfer_direction_t *directions, int nb_items)
{
    parsec_device_cuda_module_t *cuda_device = (parsec_device_cuda_module_t*)gpu;
    int nb_stream_items = 0;

    if( NULL == cuda_device->gdr_pool )
        return parsec_cuda_memcpy_batch_async(gpu, gpu_stream, dsts, srcs, sizes, directions, nb_items);

    for( int i = 0; i < nb_items; i++ ) {
        if( parsec_cuda_gdr_copy(cuda_device, dsts[i], srcs[i], sizes[i], directions[i]) )
            continue;
        if( i != nb_stream_items ) {
            dsts[nb_stream_items]       = dsts[i];
            srcs[nb_stream_items]       = srcs[i];
            sizes[nb_stream_items]      = sizes[i];
            directions[nb_stream_items] = directions[i];
        }
        nb_stream_items++;
    }
    return parsec_cuda_memcpy_batch_async(gpu, gpu_stream, dsts, srcs, sizes, directions, nb_stream_items);
}
#endif  /* defined(PARSEC_HAVE_CUDA_GDRCOPY) */
#endif /* CUDART_VERSION >= 12080 */

static int parsec_cuda_event_record(struct parsec_device_gpu_module_s *gpu, struct parsec_gpu_exec_stream_s *gpu_stream, int32_t event_idx)
{
    parsec_cuda_exec_stream_t *cuda_stream = (parsec_cuda_exec_stream_t*)gpu_stream;
    cudaError_t status;
    (void)gpu;

    status = cudaEventRecord(cuda_stream->events[event_idx], cuda_stream->cuda_stream);
    PARSEC_CUDA_CHECK_ERROR( "cudaEventRecord", status, {return PARSEC_ERROR;} );
    return PARSEC_SUCCESS;
}

static int parsec_cuda_event_query(struct parsec_device_gpu_module_s *gpu, struct parsec_gpu_exec_stream_s *gpu_stream, int32_t event_idx)
{
    parsec_cuda_exec_stream_t *cuda_stream = (parsec_cuda_exec_stream_t*)gpu_stream;
    cudaError_t status;
    (void)gpu;

    status = cudaEventQuery(cuda_stream->events[event_idx]);
    if(cudaSuccess == status) {
        return 1;
    }
    if(cudaErrorNotReady == status) {
        return 0;
    }
    PARSEC_CUDA_CHECK_ERROR( "cudaEventQuery", status, {return PARSEC_ERROR;} );
    return PARSEC_ERROR; /* should be unreachable */
}

static int parsec_cuda_memory_info(struct parsec_device_gpu_module_s *gpu, size_t *free_mem, size_t *total_mem)
{
    cudaError_t status;
    (void)gpu;
    status = cudaMemGetInfo(free_mem, total_mem);
    PARSEC_CUDA_CHECK_ERROR( "cudaMemGetInfo", status, {return PARSEC_ERROR;});
    /* sanity check: no more free memory than total memory
     * some hip devices on Frontier may report more free memory than is available */
    if (*free_mem > *total_mem) {
        *free_mem = *total_mem;
    }
    return PARSEC_SUCCESS;
}

static int parsec_cuda_memory_allocate(struct parsec_device_gpu_module_s *gpu, size_t bytes, void **addr)
{
    cudaError_t status;
    (void)gpu;
    status = cudaMalloc(addr, bytes);
    PARSEC_CUDA_CHECK_ERROR( "cudaMalloc", status, {return PARSEC_ERROR;});
#if defined(PARSEC_HAVE_CUDA_GDRCOPY)
    /* GDRCopy is only built without per tile allocations, where the only allocation is the memory pool */
    parsec_cuda_gdr_map_pool((parsec_device_cuda_module_t*)gpu, *addr, bytes);
#endif  /* defined(PARSEC_HAVE_CUDA_GDRCOPY) */
    return PARSEC_SUCCESS;
}

static int parsec_cuda_memory_free(struct parsec_device_gpu_module_s *gpu, void *addr)
{
    cudaError_t status;
#if defined(PARSEC_HAVE_CUDA_GDRCOPY)
    parsec_device_cuda_module_t *cuda_device = (parsec_device_cuda_module_t*)gpu;
    if( (NULL != cuda_device->gdr_pool) && ((uintptr_t)addr == cuda_device->gdr_pool->device_base) )
        parsec_cuda_gdr_unmap_pool(cuda_device);
#endif  /* defined(PARSEC_HAVE_CUDA_GDRCOPY) */
    (void)gpu;
    status = cudaFree(addr);
    PARSEC_CUDA_CHECK_ERROR( "cudaFree", status, {return PARSEC_ERROR;});
    return PARSEC_SUCCESS;
}

int
parsec_cuda_module_init( int dev_id, parsec_device_module_t** module )
{
    int major, minor, concurrency, computemode, streaming_multiprocessor, drate, srate, trate, hrate, len;
    parsec_device_cuda_module_t* cuda_device;
    parsec_device_gpu_module_t* gpu_device;
    parsec_device_module_t* device;
    cudaError_t cudastatus;
    int show_caps_index, show_caps = 0, j, k, freqHz;
    char *szName;
    double fp16, fp32, fp64, tf32;
    struct cudaDeviceProp prop;

    show_caps_index = parsec_mca_param_find("device", NULL, "show_capabilities");
    if(0 < show_caps_index) {
        parsec_mca_param_lookup_int(show_caps_index, &show_caps);
    }

    *module = NULL;
    cudastatus = cudaSetDevice( dev_id );
    PARSEC_CUDA_CHECK_ERROR( "cudaSetDevice", cudastatus, {return PARSEC_ERROR;} );
    cudastatus = cudaGetDeviceProperties( &prop, dev_id );
    PARSEC_CUDA_CHECK_ERROR( "cudaGetDeviceProperties", cudastatus, {return PARSEC_ERROR;} );

    szName    = prop.name;
    major     = prop.major;
    minor     = prop.minor;
    /* up to CUDA 12.3, clockRate is in KHz */
#if CUDART_VERSION >= 12030
    cudaDeviceGetAttribute(&freqHz, cudaDevAttrClockRate, dev_id);
    computemode = cudaComputeModeDefault;  /* default value until I figure out how to retrieve it */
#else
    freqHz    = (int)prop.clockRate * 1000;  /* clockRate is in KHz */
    computemode = prop.computeMode;
#endif
    concurrency = prop.concurrentKernels;
    streaming_multiprocessor = prop.multiProcessorCount;

    // We use calloc because we need some fields to be zero-initialized to ensure graceful handling of errors
    cuda_device = (parsec_device_cuda_module_t*)calloc(1, sizeof(parsec_device_cuda_module_t));
    gpu_device = &cuda_device->super;
    device = &gpu_device->super;
    PARSEC_OBJ_CONSTRUCT(cuda_device, parsec_device_cuda_module_t);
    cuda_device->cuda_index = (uint8_t)dev_id;
    cuda_device->major      = (uint8_t)major;
    cuda_device->minor      = (uint8_t)minor;
    len = asprintf(&gpu_device->super.name, "cuda(%d)", dev_id);
    if(-1 == len) { gpu_device->super.name = NULL; goto release_device; }
    gpu_device->data_avail_epoch = 0;

    gpu_device->max_exec_streams = parsec_cuda_max_streams;
    gpu_device->exec_stream =
        (parsec_gpu_exec_stream_t**)malloc(gpu_device->max_exec_streams * sizeof(parsec_gpu_exec_stream_t*));
    // To reduce the number of separate malloc, we allocate all the streams in a single block, stored in exec_stream[0]
    // Because the gpu_device structure does not know the size of cuda_stream or other GPU streams, it needs to keep
    // separate pointers for the beginning of each exec_stream
    // We use calloc because we need some fields to be zero-initialized to ensure graceful handling of errors
    gpu_device->exec_stream[0] = (parsec_gpu_exec_stream_t*)calloc(gpu_device->max_exec_streams,
                                                                   sizeof(parsec_cuda_exec_stream_t));
    for( j = 1; j < gpu_device->max_exec_streams; j++ ) {
        gpu_device->exec_stream[j] = (parsec_gpu_exec_stream_t*)(
                (parsec_cuda_exec_stream_t*)gpu_device->exec_stream[0] + j);
    }
    for( j = 0; j < gpu_device->max_exec_streams; j++ ) {
        parsec_cuda_exec_stream_t* cuda_stream = (parsec_cuda_exec_stream_t*)gpu_device->exec_stream[j];
        parsec_gpu_exec_stream_t* exec_stream = &cuda_stream->super;

        /* We will have to release up to this stream in case of error */
        gpu_device->num_exec_streams++;

        /* The info array links itself into parsec_per_stream_infos, so it must be
         * registered before anything that can fail: the error path releases every
         * stream counted above, and only those. */
        PARSEC_OBJ_CONSTRUCT(&exec_stream->infos, parsec_info_object_array_t);
        parsec_info_object_array_init(&exec_stream->infos, &parsec_per_stream_infos, exec_stream);

        /* Allocate the stream */
        cudastatus = cudaStreamCreate( &(cuda_stream->cuda_stream) );
        PARSEC_CUDA_CHECK_ERROR( "cudaStreamCreate", cudastatus,
                                 {goto release_device;} );
        exec_stream->workspace    = NULL;
        exec_stream->max_events   = PARSEC_MAX_EVENTS_PER_STREAM;
        exec_stream->executed     = 0;
        exec_stream->start        = 0;
        exec_stream->end          = 0;
        exec_stream->name         = NULL;
        exec_stream->fifo_pending = (parsec_list_t*)PARSEC_OBJ_NEW(parsec_list_t);
        PARSEC_OBJ_CONSTRUCT(exec_stream->fifo_pending, parsec_list_t);
        /* The execution streams keep their batchable tasks apart */
        exec_stream->fifo_batch   = (j >= 2) ? PARSEC_OBJ_NEW(parsec_list_t) : NULL;
        exec_stream->tasks    = (parsec_gpu_task_t**)malloc(exec_stream->max_events
                                                            * sizeof(parsec_gpu_task_t*));
        cuda_stream->events   = (cudaEvent_t*)malloc(exec_stream->max_events * sizeof(cudaEvent_t));
        /* and the corresponding events */
        for( k = 0; k < exec_stream->max_events; k++ ) {
            cuda_stream->events[k]   = NULL;
            exec_stream->tasks[k]    = NULL;
            cudastatus = cudaEventCreateWithFlags(&(cuda_stream->events[k]), cudaEventDisableTiming);
            PARSEC_CUDA_CHECK_ERROR( "(INIT) cudaEventCreateWithFlags", (cudaError_t)cudastatus,
                                     {goto release_device;} );
        }
        if(j == 0) {
            len = asprintf(&exec_stream->name, "h2d_cuda(%d)", j);
        } else if(j == 1) {
            len = asprintf(&exec_stream->name, "d2h_cuda(%d)", j);
        } else {
            len = asprintf(&exec_stream->name, "cuda(%d)", j);
        }
        if(-1 == len) { exec_stream->name = NULL; goto release_device; }
#if defined(PARSEC_PROF_TRACE)
        /* Each 'exec' stream gets its own profiling stream, except IN and OUT stream that share it.
         * It's good to separate the exec streams to know what was submitted to what stream
         * We don't have this issue for the IN and OUT streams because types of event discriminate
         * what happens where, and separating them consumes memory and increases the number of
         * events that needs to be matched between streams because we cannot differentiate some
         * ends between IN or OUT, so they are all logged on the same stream. */
        gpu_device->trackable_events = PARSEC_PROFILE_GPU_TRACK_EXEC | PARSEC_PROFILE_GPU_TRACK_DATA_OUT
                                    | PARSEC_PROFILE_GPU_TRACK_DATA_IN | PARSEC_PROFILE_GPU_TRACK_OWN | PARSEC_PROFILE_GPU_TRACK_MEM_USE
                                    | PARSEC_PROFILE_GPU_TRACK_PREFETCH;
        if(j == 0 || (parsec_device_cuda_one_profiling_stream_per_gpu_stream == 1 && j != 1))
            exec_stream->profiling = parsec_profiling_stream_init( 2*1024*1024, PARSEC_PROFILE_STREAM_STR, dev_id, j );
        else
            exec_stream->profiling = gpu_device->exec_stream[0]->profiling;
        if(j == 0) {
            exec_stream->prof_event_track_enable = gpu_device->trackable_events & ( PARSEC_PROFILE_GPU_TRACK_DATA_IN | PARSEC_PROFILE_GPU_TRACK_MEM_USE );
        } else if(j == 1) {
            exec_stream->prof_event_track_enable = gpu_device->trackable_events & ( PARSEC_PROFILE_GPU_TRACK_DATA_OUT | PARSEC_PROFILE_GPU_TRACK_MEM_USE );
        } else {
            exec_stream->prof_event_track_enable = gpu_device->trackable_events & ( PARSEC_PROFILE_GPU_TRACK_EXEC | PARSEC_PROFILE_GPU_TRACK_MEM_USE );
        }
#endif  /* defined(PARSEC_PROF_TRACE) */
    }

    device->type                 = PARSEC_DEV_CUDA;
    device->executed_tasks       = 0;
    device->data_in_array_size   = 0;     // We'll let the modules_attach allocate the array of the right size for us
    device->data_in_from_device  = NULL;
    device->data_out_to_host     = 0;
    device->required_data_in     = 0;
    device->required_data_out    = 0;
    device->nb_evictions         = 0;
    device->nb_rejected_tasks     = 0;

    device->attach              = parsec_device_attach;
    device->detach              = parsec_device_detach;
    device->taskpool_register   = parsec_device_taskpool_register;
    device->taskpool_unregister = parsec_device_taskpool_unregister;
    device->data_advise         = parsec_device_data_advise;
    device->memory_release      = parsec_device_flush_lru;
    device->kernel_scheduler    = parsec_device_kernel_scheduler;

    if (parsec_cuda_device_lookup_cudamp_floprate(&prop, &drate, &srate, &trate, &hrate) == PARSEC_ERR_NOT_IMPLEMENTED ) {
        parsec_debug_verbose(0, parsec_gpu_output_stream, "Unknown device %s (%s) [capabilities %d.%d]: Gflops rate is a random guess and load balancing (performance) may be reduced.",
                        szName, gpu_device->super.name, major, minor );
        device->gflops_guess = true;
    }
    /* We compute gflops based on FMA rate */
    device->gflops_fp16 = fp16 = 2.f * hrate * streaming_multiprocessor * freqHz * 1e-9f;
    device->gflops_tf32 = tf32 = 2.f * trate * streaming_multiprocessor * freqHz * 1e-9f;
    device->gflops_fp32 = fp32 = 2.f * srate * streaming_multiprocessor * freqHz * 1e-9f;
    device->gflops_fp64 = fp64 = 2.f * drate * streaming_multiprocessor * freqHz * 1e-9f;
    /* don't assert fp16, tf32, maybe they actually do not exist on the architecture */
    assert(device->gflops_fp32 > 0);
    assert(device->gflops_fp64 > 0);
    if(device->gflops_guess)
        fp16 = tf32 = fp32 = fp64 = 0; /* don't report anything if we don't know */
    device->device_load = 0;

    /* Initialize internal lists */
    PARSEC_OBJ_CONSTRUCT(&gpu_device->gpu_mem_lru,       parsec_list_t);
    PARSEC_OBJ_CONSTRUCT(&gpu_device->gpu_mem_owned_lru, parsec_list_t);
    PARSEC_OBJ_CONSTRUCT(&gpu_device->starved_tasks,   parsec_list_t);
    PARSEC_OBJ_CONSTRUCT(&gpu_device->pending, parsec_lifo_t);
    parsec_heap_init(&gpu_device->pending_heap, offsetof(parsec_gpu_task_t, priority),
                     offsetof(parsec_gpu_task_t, heap_seq));

    gpu_device->peer_access_mask = 0;  /* No GPU to GPU direct transfer by default */

    device->memory_register      = parsec_cuda_memory_register;
    device->memory_unregister    = parsec_cuda_memory_unregister;
    device->memory_is_registered = parsec_cuda_memory_is_registered;
    device->all_devices_attached = parsec_cuda_all_devices_attached;
    gpu_device->set_device       = parsec_cuda_set_device;
    gpu_device->memcpy_async     = parsec_cuda_memcpy_async;
#if CUDART_VERSION >= 12080
#if defined(PARSEC_HAVE_CUDA_GDRCOPY)
    gpu_device->memcpy_multi_async = parsec_cuda_memcpy_multi_async;
#else
    gpu_device->memcpy_multi_async = parsec_cuda_memcpy_batch_async;
#endif  /* defined(PARSEC_HAVE_CUDA_GDRCOPY) */
#else
    gpu_device->memcpy_multi_async = parsec_device_generic_memcpy_multi_async;
#endif
    gpu_device->event_record     = parsec_cuda_event_record;
    gpu_device->event_query      = parsec_cuda_event_query;
    gpu_device->memory_info      = parsec_cuda_memory_info;
    gpu_device->memory_allocate  = parsec_cuda_memory_allocate;
    gpu_device->memory_free      = parsec_cuda_memory_free;
    gpu_device->find_incarnation = parsec_cuda_find_incarnation;

    if( PARSEC_SUCCESS != parsec_device_memory_reserve(gpu_device,
                                                       parsec_cuda_memory_percentage,
                                                       parsec_cuda_memory_number_of_blocks,
                                                       parsec_cuda_memory_block_size) ) {
        goto release_device;
    }

    if( show_caps ) {
        int memoryClockRateKHz, memoryBusWidth;
#if CUDART_VERSION >= 12030
        cudaDeviceGetAttribute(&memoryClockRateKHz, cudaDevAttrMemoryClockRate, dev_id);
        cudaDeviceGetAttribute(&memoryBusWidth, cudaDevAttrGlobalMemoryBusWidth, dev_id);
#else
        memoryClockRateKHz = (int)prop.memoryClockRate;
        memoryBusWidth = prop.memoryBusWidth;
#endif
        parsec_inform("Dev GPU %10s : %s %.0fGB [pci %x:%x.%x]\n"
                      "\tFrequency (GHz)    : %.2f\t[SM: %d | Capabilities: %d.%d | Concurrency %s | ComputeMode %d]\n"
                      "\tPeak Tflop/s %-5s : fp64: %-8.3f fp32: %-8.3f fp16: %-8.3f tf32: %-8.3f\n"
                      "\tPeak Mem Bw (GB/s) : %.2f\t[Clock Rate (Ghz) %.2f | Bus Width (bits) %d]\tReserved Pool (GB): %.1f\n",
                      device->name, szName, prop.totalGlobalMem/1024.f/1024.f/1024.f, prop.pciBusID, prop.pciDeviceID, prop.pciDomainID,
                      freqHz*1e-9f, streaming_multiprocessor, cuda_device->major, cuda_device->minor,
                      (concurrency == 1)? "yes": "no", computemode,
                      device->gflops_guess? "GUESS": "", fp64*1e-3, fp32*1e-3, fp16*1e-3, tf32*1e-3,
                      2.0*memoryClockRateKHz*(memoryBusWidth/8)/1.0e6, memoryClockRateKHz*1e-6, memoryBusWidth, gpu_device->mem_block_size*gpu_device->mem_nb_blocks/1024.f/1024.f/1024.f);
    }

    *module = device;
    return PARSEC_SUCCESS;

 release_device:
    if( NULL != gpu_device->exec_stream) {
        for( j = 0; j < gpu_device->num_exec_streams; j++ ) {
            parsec_cuda_exec_stream_t *cuda_stream = (parsec_cuda_exec_stream_t*)gpu_device->exec_stream[j];
            if(NULL == cuda_stream) continue;
            parsec_gpu_exec_stream_t* exec_stream = &cuda_stream->super;

            if( NULL != exec_stream->fifo_pending ) {
                PARSEC_OBJ_RELEASE(exec_stream->fifo_pending);
            }
            if( NULL != exec_stream->fifo_batch ) {
                PARSEC_OBJ_RELEASE(exec_stream->fifo_batch);
            }
            if( NULL != exec_stream->tasks ) {
                free(exec_stream->tasks); exec_stream->tasks = NULL;
            }
            if( NULL != cuda_stream->events ) {
                for( k = 0; k < exec_stream->max_events; k++ ) {
                    if( NULL != cuda_stream->events[k] ) {
                        (void)cudaEventDestroy(cuda_stream->events[k]);
                    }
                }
                free(cuda_stream->events); cuda_stream->events = NULL;
            }
            if( NULL != exec_stream->name ) {
                free(exec_stream->name); exec_stream->name = NULL;
            }
#if defined(PARSEC_PROF_TRACE)
            if( NULL != exec_stream->profiling ) {
                /* No function to clean the profiling stream. If one is introduced
                 * some day, remember that exec streams 0 and 1 always share the same
                 * ->profiling stream, and that all of them share the same
                 * ->profiling stream if parsec_device_cuda_one_profiling_stream_per_cuda_stream == 0 */
            }
#endif  /* defined(PARSEC_PROF_TRACE) */

            /* Unregister from parsec_per_stream_infos before the streams are freed */
            PARSEC_OBJ_DESTRUCT(&exec_stream->infos);
        }
        // All exec streams are stored in a single malloc block at exec_stream[0]
        free(gpu_device->exec_stream[0]);
        free(gpu_device->exec_stream);
        gpu_device->exec_stream = NULL;
    }
#if defined(PARSEC_HAVE_CUDA_GDRCOPY)
    parsec_cuda_gdr_unmap_pool(cuda_device);
#endif  /* defined(PARSEC_HAVE_CUDA_GDRCOPY) */
    free(gpu_device);
    return PARSEC_ERROR;
}

int
parsec_cuda_module_fini(parsec_device_module_t* device)
{
    parsec_device_gpu_module_t* gpu_device = (parsec_device_gpu_module_t*)device;
    parsec_device_cuda_module_t* cuda_device = (parsec_device_cuda_module_t*)device;
    cudaError_t status;
    int j, k;

    status = cudaSetDevice( cuda_device->cuda_index );
    PARSEC_CUDA_CHECK_ERROR( "(parsec_cuda_device_fini) cudaSetDevice", status,
                            {continue;} );

    parsec_device_gpu_release_infos(gpu_device);
    parsec_device_memory_release(gpu_device);
#if defined(PARSEC_HAVE_CUDA_GDRCOPY)
    /* Left mapped if the release of the memory pool failed */
    parsec_cuda_gdr_unmap_pool(cuda_device);
#endif  /* defined(PARSEC_HAVE_CUDA_GDRCOPY) */

    /* Release pending queue and heap */
    PARSEC_OBJ_DESTRUCT(&gpu_device->pending);
    parsec_heap_fini(&gpu_device->pending_heap);

    /* Release all streams */
    for( j = 0; j < gpu_device->num_exec_streams; j++ ) {
        parsec_cuda_exec_stream_t* cuda_stream = (parsec_cuda_exec_stream_t*)gpu_device->exec_stream[j];
        parsec_gpu_exec_stream_t* exec_stream = &cuda_stream->super;

        exec_stream->executed = 0;
        exec_stream->start    = 0;
        exec_stream->end      = 0;

        for( k = 0; k < exec_stream->max_events; k++ ) {
            assert( NULL == exec_stream->tasks[k] );
            status = cudaEventDestroy(cuda_stream->events[k]);
            PARSEC_CUDA_CHECK_ERROR( "(parsec_cuda_device_fini) cudaEventDestroy", status,
                                    {continue;} );
        }
        exec_stream->max_events = 0;
        free(cuda_stream->events); cuda_stream->events = NULL;
        free(exec_stream->tasks); exec_stream->tasks = NULL;
        if( NULL != exec_stream->fifo_pending ) {
            PARSEC_OBJ_RELEASE(exec_stream->fifo_pending);
        }
        if( NULL != exec_stream->fifo_batch ) {
            PARSEC_OBJ_RELEASE(exec_stream->fifo_batch);
        }
        /* Release the stream */
        cudaStreamDestroy( cuda_stream->cuda_stream );
        free(exec_stream->name);
    }
    // All exec streams are stored in a single malloc block at exec_stream[0]
    free(gpu_device->exec_stream[0]);
    free(gpu_device->exec_stream);
    gpu_device->exec_stream = NULL;

    cuda_device->cuda_index = -1;

    /* Cleanup the GPU memory. */
    PARSEC_OBJ_DESTRUCT(&gpu_device->gpu_mem_lru);
    PARSEC_OBJ_DESTRUCT(&gpu_device->gpu_mem_owned_lru);
    PARSEC_OBJ_DESTRUCT(&gpu_device->starved_tasks);

    return PARSEC_SUCCESS;
}

#endif /* PARSEC_HAVE_DEV_CUDA_SUPPORT */
