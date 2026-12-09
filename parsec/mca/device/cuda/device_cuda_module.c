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
#include <pthread.h>

#include <cuda.h>
#include <cuda_runtime_api.h>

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

/*
 * The memory PaRSEC page-locked itself, for all the devices at once (with
 * cudaHostRegisterPortable), and the data collections that use each range.
 * Several collections can describe the same memory, a submatrix and the
 * matrix it was cut from for instance, and taskpools that use them can run at
 * the same time. So a collection whose memory lies inside a range PaRSEC
 * locked for another one uses that range too. The registrations of a
 * collection are counted: the startup of a taskpool registers each of its
 * collections with each of its devices, and undoes each of these
 * registrations once, when another collection is refused or when the
 * taskpool is destroyed (jdf2c). A collection stops using its range when the
 * last of its registrations is undone, so that a taskpool cannot unlock
 * memory that another taskpool still uses, and a range is unlocked when no
 * collection uses it any more. Memory the application locked is not in the
 * list: it is used as it is, and never unlocked here.
 */
typedef struct parsec_cuda_locked_range_user_s {
    parsec_data_collection_t *desc;
    void                     *ptr;    /* where the memory of desc starts */
    int                       count;  /* the registrations of desc not undone yet */
} parsec_cuda_locked_range_user_t;

typedef struct parsec_cuda_locked_range_s {
    uintptr_t                        start;
    size_t                           length;
    int                              nb_users;
    int                              max_users;
    parsec_cuda_locked_range_user_t *users;
} parsec_cuda_locked_range_t;

static parsec_cuda_locked_range_t *parsec_cuda_locked_ranges = NULL;
static int parsec_cuda_nb_locked_ranges = 0, parsec_cuda_max_locked_ranges = 0;
/* A mutex, not a spin lock: cudaHostRegister() and cudaHostUnregister() run
 * under it, and take seconds for large memory. */
static pthread_mutex_t parsec_cuda_locked_ranges_lock = PTHREAD_MUTEX_INITIALIZER;

/* The index of the range desc uses for its memory at ptr and its place among
 * the users, or -1. Called with the lock held. */
static int
parsec_cuda_locked_range_of(parsec_data_collection_t* desc, void* ptr, int* user)
{
    for( int r = 0; r < parsec_cuda_nb_locked_ranges; r++ ) {
        for( int u = 0; u < parsec_cuda_locked_ranges[r].nb_users; u++ ) {
            if( (desc == parsec_cuda_locked_ranges[r].users[u].desc) &&
                (ptr == parsec_cuda_locked_ranges[r].users[u].ptr) ) {
                *user = u;
                return r;
            }
        }
    }
    return -1;
}

/* Called with the lock held. */
static int
parsec_cuda_locked_range_add_user(parsec_cuda_locked_range_t* range, parsec_data_collection_t* desc, void* ptr)
{
    if( range->nb_users == range->max_users ) {
        int max = (0 == range->max_users) ? 4 : 2 * range->max_users;
        parsec_cuda_locked_range_user_t *users = realloc(range->users, max * sizeof(parsec_cuda_locked_range_user_t));
        if( NULL == users ) return PARSEC_ERR_OUT_OF_RESOURCE;
        range->users = users;
        range->max_users = max;
    }
    range->users[range->nb_users++] = (parsec_cuda_locked_range_user_t){ .desc = desc, .ptr = ptr, .count = 1 };
    return PARSEC_SUCCESS;
}

/*
 * How much of [ptr, ptr + length) is page-locked already: all of it (1), not
 * the byte at ptr (0), or the byte at ptr but not all that follows (-1). The
 * memory may have been locked in several pieces, so walk them: each lookup
 * gives the locked range that holds an address, and the walk goes on at its
 * end. The start of that range comes from the pointer attribute and its size
 * from cuMemGetAddressRange(), as HIP returns the attribute's size in 32 bits.
 */
static int
parsec_cuda_memory_page_locked(void* ptr, size_t length)
{
    uintptr_t addr = (uintptr_t)ptr, end = addr + length;

    while( addr < end ) {
        struct cudaPointerAttributes attr;
        CUdeviceptr start = 0, base = 0;
        size_t size = 0;

        /* The runtime call comes first: it makes a context current for the
         * driver calls. */
        if( (cudaSuccess != cudaPointerGetAttributes(&attr, (void*)addr)) ||
            (cudaMemoryTypeHost != attr.type) ||
            (CUDA_SUCCESS != cuPointerGetAttribute(&start, CU_POINTER_ATTRIBUTE_RANGE_START_ADDR, (CUdeviceptr)addr)) ||
            (CUDA_SUCCESS != cuMemGetAddressRange(&base, &size, (CUdeviceptr)addr)) ||
            ((uintptr_t)start > addr) || ((uintptr_t)start + size <= addr) ) {
            (void)cudaGetLastError();  /* HIP keeps the error of a failed lookup */
            return (addr == (uintptr_t)ptr) ? 0 : -1;
        }
        addr = (uintptr_t)start + size;
    }
    return 1;
}

static int
parsec_cuda_memory_register(parsec_device_module_t* device, parsec_data_collection_t* desc,
                            void* ptr, size_t length)
{
    uintptr_t start = (uintptr_t)ptr, end = start + length;
    parsec_cuda_locked_range_t* range;
    cudaError_t status;
    int rc = PARSEC_SUCCESS, r, user, locked;

    pthread_mutex_lock(&parsec_cuda_locked_ranges_lock);
    /* Registered already, for another device or by another taskpool: count
     * this registration too. The status cannot tell: a collection copied from
     * another one, as a submatrix is, has a copy of its status. Look for the
     * pointer too, as a collection may be described again at the same
     * address. */
    if( -1 != (r = parsec_cuda_locked_range_of(desc, ptr, &user)) ) {
        parsec_cuda_locked_ranges[r].users[user].count++;
        goto unlock_and_return;
    }
    /* Memory PaRSEC locked for another collection */
    for( r = 0; r < parsec_cuda_nb_locked_ranges; r++ ) {
        range = &parsec_cuda_locked_ranges[r];
        if( (range->start <= start) && (end <= range->start + range->length) ) {
            if( PARSEC_SUCCESS == (rc = parsec_cuda_locked_range_add_user(range, desc, ptr)) ) {
                desc->memory_registration_status = PARSEC_MEMORY_STATUS_REGISTERED;
            }
            goto unlock_and_return;
        }
        if( (range->start < end) && (start < range->start + range->length) ) {
            /* PaRSEC's ranges do not overlap, so none of the others covers it */
            uintptr_t other_start = range->start, other_end = range->start + range->length;
            pthread_mutex_unlock(&parsec_cuda_locked_ranges_lock);
            parsec_warning("Device %s: the memory of data collection %p, [%p, %p), overlaps memory page-locked "
                           "for another data collection, [%p, %p), without lying inside it. This device will not "
                           "run tasks on it.",
                           device->name, (void*)desc, ptr, (void*)end, (void*)other_start, (void*)other_end);
            return PARSEC_ERROR;
        }
    }

    /*
     * The application may have page-locked the memory itself, so that it does
     * not pay for it at every taskpool. If all of it is, use it as it is: it
     * is not in the list, so unregistering it is a no-op, and the application
     * unlocks it. Look before registering: some HIP versions register the
     * same memory twice without an error, and the taskpool would then unlock
     * it for the application.
     */
    locked = parsec_cuda_memory_page_locked(ptr, length);
    if( 1 == locked ) {
        goto unlock_and_return;
    }
    if( -1 == locked ) {
        goto partly_locked;
    }

    /*
     * We rely on the thread-safety of the CUDA interface to register the memory
     * as another thread might be submitting tasks at the same time
     * (cuda_scheduling.h), and we do not set a device since we register it for
     * all devices.
     */
    status = cudaHostRegister(ptr, length, cudaHostRegisterPortable );
    if( cudaErrorHostMemoryAlreadyRegistered == status ) {
        /* Locked memory further in the range: the lookup above starts at ptr.
         * Clear the error from the thread's state. */
        (void)cudaGetLastError();
        goto partly_locked;
    }
    PARSEC_CUDA_CHECK_ERROR( "(parsec_cuda_memory_register) cudaHostRegister", status,
                            { rc = PARSEC_ERROR; goto unlock_and_return; } );
    if( parsec_cuda_nb_locked_ranges == parsec_cuda_max_locked_ranges ) {
        int max = (0 == parsec_cuda_max_locked_ranges) ? 4 : 2 * parsec_cuda_max_locked_ranges;
        parsec_cuda_locked_range_t *ranges = realloc(parsec_cuda_locked_ranges, max * sizeof(parsec_cuda_locked_range_t));
        if( NULL == ranges ) {
            (void)cudaHostUnregister(ptr);
            rc = PARSEC_ERR_OUT_OF_RESOURCE;
            goto unlock_and_return;
        }
        parsec_cuda_locked_ranges = ranges;
        parsec_cuda_max_locked_ranges = max;
    }
    range = &parsec_cuda_locked_ranges[parsec_cuda_nb_locked_ranges];
    *range = (parsec_cuda_locked_range_t){ .start = start, .length = length, .nb_users = 0, .max_users = 0, .users = NULL };
    if( PARSEC_SUCCESS != (rc = parsec_cuda_locked_range_add_user(range, desc, ptr)) ) {
        (void)cudaHostUnregister(ptr);
        goto unlock_and_return;
    }
    parsec_cuda_nb_locked_ranges++;
    desc->memory_registration_status = PARSEC_MEMORY_STATUS_REGISTERED;

  unlock_and_return:
    pthread_mutex_unlock(&parsec_cuda_locked_ranges_lock);
    return rc;

  partly_locked:
    pthread_mutex_unlock(&parsec_cuda_locked_ranges_lock);
    /* Leave the device out, as when registering fails, rather than copy
     * from memory that is partly pageable. */
    parsec_warning("Device %s: only part of [%p, %p), the memory of data collection %p, is page-locked. "
                   "Page-lock all of it with cudaHostRegister(..., cudaHostRegisterPortable), or none of it, "
                   "for this device to run tasks on it.",
                   device->name, ptr, (void*)((char*)ptr + length), (void*)desc);
    return PARSEC_ERROR;
}

static int parsec_cuda_memory_unregister(parsec_device_module_t* device, parsec_data_collection_t* desc, void* ptr)
{
    parsec_cuda_locked_range_t* range;
    cudaError_t status;
    int rc = PARSEC_SUCCESS, r, user;

    pthread_mutex_lock(&parsec_cuda_locked_ranges_lock);
    /* Nothing to do for a collection that uses no memory PaRSEC locked: it
     * was not registered, or its memory belongs to the application. */
    if( -1 == (r = parsec_cuda_locked_range_of(desc, ptr, &user)) ) {
        goto unlock_and_return;
    }
    range = &parsec_cuda_locked_ranges[r];
    if( 0 < --range->users[user].count ) {  /* registered for another device or by another taskpool */
        goto unlock_and_return;
    }
    range->users[user] = range->users[--range->nb_users];
    desc->memory_registration_status = PARSEC_MEMORY_STATUS_UNREGISTERED;
    if( 0 < range->nb_users ) {  /* other collections still use it */
        goto unlock_and_return;
    }

    /*
     * We rely on the thread-safety of the CUDA interface to unregister the memory
     * as another thread might be submitting tasks at the same time (cuda_scheduling.h)
     */
    status = cudaHostUnregister((void*)range->start);
    PARSEC_CUDA_CHECK_ERROR( "(parsec_cuda_memory_unregister) cudaHostUnregister", status,
                            { rc = PARSEC_ERROR; } );
    free(range->users);
    *range = parsec_cuda_locked_ranges[--parsec_cuda_nb_locked_ranges];
    if( 0 == parsec_cuda_nb_locked_ranges ) {
        free(parsec_cuda_locked_ranges);
        parsec_cuda_locked_ranges = NULL;
        parsec_cuda_max_locked_ranges = 0;
    }

  unlock_and_return:
    pthread_mutex_unlock(&parsec_cuda_locked_ranges_lock);
    (void)device;
    return rc;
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

static int parsec_cuda_memcpy_async(struct parsec_device_gpu_module_s *gpu, struct parsec_gpu_exec_stream_s *gpu_stream,
                                        void *dest, void *source, size_t bytes, parsec_device_transfer_direction_t direction)
{
    cudaError_t status;
    enum cudaMemcpyKind kind;
    parsec_cuda_exec_stream_t *cuda_stream = (parsec_cuda_exec_stream_t *)gpu_stream;

    (void)gpu;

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
static int parsec_cuda_memcpy_multi_async(struct parsec_device_gpu_module_s *gpu, struct parsec_gpu_exec_stream_s *gpu_stream,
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
    return PARSEC_SUCCESS;
}

static int parsec_cuda_memory_free(struct parsec_device_gpu_module_s *gpu, void *addr)
{
    cudaError_t status;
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
    device->all_devices_attached = parsec_cuda_all_devices_attached;
    gpu_device->set_device       = parsec_cuda_set_device;
    gpu_device->memcpy_async     = parsec_cuda_memcpy_async;
#if CUDART_VERSION >= 12080
    gpu_device->memcpy_multi_async = parsec_cuda_memcpy_multi_async;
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

    /* Release the registered memory */
    parsec_device_memory_release(gpu_device);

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

        /* Release Info object array */
        PARSEC_OBJ_DESTRUCT(&exec_stream->infos);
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
