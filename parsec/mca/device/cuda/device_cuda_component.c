/*
 * Copyright (c) 2010-2024 The University of Tennessee and The University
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
#include "parsec/class/fifo.h"

#include <cuda.h>
#include <cuda_runtime_api.h>

PARSEC_OBJ_CLASS_INSTANCE(parsec_device_cuda_module_t, parsec_device_module_t, NULL, NULL);

static int device_cuda_component_open(void);
static int device_cuda_component_close(void);
static int device_cuda_component_query(mca_base_module_2_0_0_t **module, int *priority);
static int device_cuda_component_register(void);

/* mca params */
int parsec_device_cuda_enabled_index, parsec_device_cuda_enabled, parsec_cuda_nvlink_mask;
int parsec_cuda_max_streams = PARSEC_GPU_MAX_STREAMS;
int parsec_cuda_memory_block_size, parsec_cuda_memory_percentage, parsec_cuda_memory_number_of_blocks;
char* parsec_cuda_lib_path = NULL;
#if defined(PARSEC_HAVE_CUDA_GDRCOPY)
int parsec_cuda_gdrcopy_enabled = 1, parsec_cuda_gdrcopy_h2d_limit = 16384, parsec_cuda_gdrcopy_d2h_limit = 2048;
#endif  /* defined(PARSEC_HAVE_CUDA_GDRCOPY) */

static int cuda_mask;
/* How many devices the driver reports, as opposed to how many of them
 * parsec_device_cuda_enabled allows this process to use. */
static int parsec_device_cuda_avail = 0;

#if defined(PARSEC_PROF_TRACE)
int parsec_device_cuda_one_profiling_stream_per_gpu_stream = 0;
#endif
/*
 * Instantiate the public struct with all of our public information
 * and pointers to our public functions in it
 */
parsec_device_base_component_t parsec_device_cuda_component = {
    /* First, the mca_component_t struct containing meta information
       about the component itself */

    {
        PARSEC_DEVICE_BASE_VERSION_2_0_0,

        /* Component name and version */
        "cuda",
        /* Component options */
        "+peer_access"
        "",
        PARSEC_VERSION_MAJOR,
        PARSEC_VERSION_MINOR,

        /* Component open and close functions */
        device_cuda_component_open,
        device_cuda_component_close,
        device_cuda_component_query,
        /*< specific query to return the module and add it to the list of available modules */
        device_cuda_component_register,
        "", /*< no reserve */
    },
    {
        /* The component has no metadata */
        MCA_BASE_METADATA_PARAM_NONE,
        "", /*< no reserve */
    },
    NULL
};

mca_base_component_t * device_cuda_static_component(void)
{
    return (mca_base_component_t *)&parsec_device_cuda_component;
}

static int device_cuda_component_query(mca_base_module_t **module, int *priority)
{
    int i, j, rc;

    *module = NULL;
    *priority = 0;
    if( 0 == parsec_device_cuda_enabled ) {
        return MCA_SUCCESS;
    }
#if defined(PARSEC_PROF_TRACE)
    parsec_device_init_profiling();
#endif  /* defined(PROFILING) */

    if( parsec_device_cuda_enabled >= 1)
        parsec_device_cuda_component.modules = (parsec_device_module_t**)calloc(parsec_device_cuda_enabled + 1, sizeof(parsec_device_module_t*));
    else
        parsec_device_cuda_component.modules = NULL;

    /* Before the devices are initialized, so that what they report is not lost */
    parsec_device_enable_debug();

#if defined(PARSEC_HAVE_CUDA_GDRCOPY)
    /* Must be open before the devices allocate their memory pool */
    (void)parsec_cuda_gdrcopy_open();
#endif  /* defined(PARSEC_HAVE_CUDA_GDRCOPY) */

    /* Scan every device the driver reports, as the mask may select any of
     * them, and stop once enough of them have been taken. */
    for( i = j = 0; (i < parsec_device_cuda_avail) && (j < parsec_device_cuda_enabled); i++ ) {

        /* Allow fine grain selection of the GPU's */
        if( !((1 << i) & cuda_mask) ) continue;

        rc = parsec_cuda_module_init(i, &parsec_device_cuda_component.modules[j]);
        if( PARSEC_SUCCESS != rc ) {
            assert( NULL == parsec_device_cuda_component.modules[j] );
            continue;
        }
        parsec_device_cuda_component.modules[j]->component = &parsec_device_cuda_component;
        j++;  /* next available spot */
        parsec_device_cuda_component.modules[j] = NULL;
    }

    /* module type should be: const mca_base_module_t ** */
    void *ptr = parsec_device_cuda_component.modules;
    *priority = 10;
    *module = (mca_base_module_t *)ptr;

    return MCA_SUCCESS;
}

static int device_cuda_component_register(void)
{
    parsec_device_cuda_enabled_index = parsec_mca_param_reg_int_name("device_cuda", "enabled",
                                                   "The number of CUDA device to enable for the next PaRSEC context (-1 for all available)",
                                                   false, false, -1, &parsec_device_cuda_enabled);
    const int mask_index = parsec_mca_param_reg_int_name("device_cuda", "mask",
                                        "The bitwise mask of CUDA devices to be enabled (default all)",
                                        false, false, 0xffffffff, &cuda_mask);
    /* The configuration of the context that is being created can give both */
    (void)parsec_mca_device_lookup_int(parsec_device_cuda_enabled_index, &parsec_device_cuda_enabled);
    (void)parsec_mca_device_lookup_int(mask_index, &cuda_mask);
     (void)parsec_mca_param_reg_int_name("device_cuda", "nvlink_mask",
                                        "What devices are allowed to use NVLINK if available (default all)",
                                        false, false, 0xffffffff, &parsec_cuda_nvlink_mask);
    (void)parsec_mca_param_reg_int_name("device_cuda", "verbose",
                                        "Set the verbosity level of the CUDA device (negative value: use debug verbosity), higher is less verbose)\n",
                                        false, false, -1, &parsec_gpu_verbosity);
    (void)parsec_mca_param_reg_string_name("device_cuda", "path",
                                           "Path to the shared library files containing the CUDA version of the hooks. It is a ;-separated list of either directories or .so files.\n",
                                           false, false, PARSEC_LIB_CUDA_PREFIX, &parsec_cuda_lib_path);
    (void)parsec_mca_param_reg_int_name("device_cuda", "memory_block_size",
                                        "The CUDA memory page for PaRSEC internal management (in bytes).",
                                        false, false, 512*1024, &parsec_cuda_memory_block_size);
    (void)parsec_mca_param_reg_int_name("device_cuda", "memory_use",
                                        "The percentage of the total GPU memory to be used by this PaRSEC context",
                                        false, false, 95, &parsec_cuda_memory_percentage);
    (void)parsec_mca_param_reg_int_name("device_cuda", "memory_number_of_blocks",
                                        "Alternative to device_cuda_memory_use: sets exactly the number of blocks to allocate (-1 means to use a percentage of the available memory)",
                                        false, false, -1, &parsec_cuda_memory_number_of_blocks);
    (void)parsec_mca_param_reg_int_name("device_cuda", "max_number_of_ejected_data",
                                        "Sets up the maximum number of blocks that can be ejected from GPU memory",
                                        false, false, MAX_PARAM_COUNT, &parsec_gpu_d2h_max_flows);
    (void)parsec_mca_param_reg_int_name("device_cuda", "exec_delay_batch",
                                        "Boolean to delay the submission of batchable tasks on an execution stream until the work in flight on that stream completed, so they can be batched with the tasks arriving in the meantime",
                                        false, false, 1, &parsec_gpu_exec_delay_batch);
    (void)parsec_mca_param_reg_int_name("device_cuda", "again_warn_threshold",
                                        "Number of consecutive AGAIN continuations of a task or batch on an execution stream after which a warning is issued once, as the hook may be waiting for tasks to join its batch (0 disables the warning)",
                                        false, false, 1000, &parsec_gpu_again_warn_threshold);
    (void)parsec_mca_param_reg_int_name("device_cuda", "again_disable_threshold",
                                        "Number of consecutive AGAIN continuations of a task or batch on an execution stream after which its incarnation is retired for these tasks, if they all have another incarnation to fall back on (0 never retires it)",
                                        false, false, 100000, &parsec_gpu_again_disable_threshold);
    (void)parsec_mca_param_reg_int_name("device_cuda", "stall_warn_time",
                                        "Seconds the device manager may go with tasks to run and none completing before it reports what holds the device memory (0 disables the report)",
                                        false, false, 60, &parsec_gpu_stall_warn_time);
    (void)parsec_mca_param_reg_int_name("device_cuda", "stall_abort_time",
                                        "Seconds the device manager may go with tasks to run and none completing before the run is stopped (0 never stops it)",
                                        false, false, 0, &parsec_gpu_stall_abort_time);
    (void)parsec_mca_param_reg_int_name("device_cuda", "max_streams",
                                        "Maximum number of Streams to use for the GPU engine; 2 streams are used for communication between host and device, so the minimum is 3",
                                        false, false, PARSEC_GPU_MAX_STREAMS, &parsec_cuda_max_streams);
#if defined(PARSEC_HAVE_CUDA_GDRCOPY)
    (void)parsec_mca_param_reg_int_name("device_cuda", "gdrcopy",
                                        "Boolean to let the CPU move the short data between the host and the CUDA devices with GDRCopy, instead of copying it on a stream (needs the gdrdrv kernel module)",
                                        false, false, parsec_cuda_gdrcopy_enabled, &parsec_cuda_gdrcopy_enabled);
    (void)parsec_mca_param_reg_int_name("device_cuda", "gdrcopy_h2d_limit",
                                        "Largest transfer (in bytes) from the host to a CUDA device moved with GDRCopy (0 to never use it in that direction)",
                                        false, false, parsec_cuda_gdrcopy_h2d_limit, &parsec_cuda_gdrcopy_h2d_limit);
    (void)parsec_mca_param_reg_int_name("device_cuda", "gdrcopy_d2h_limit",
                                        "Largest transfer (in bytes) from a CUDA device to the host moved with GDRCopy (0 to never use it in that direction). Reads through the mapping are much slower than writes",
                                        false, false, parsec_cuda_gdrcopy_d2h_limit, &parsec_cuda_gdrcopy_d2h_limit);
#endif  /* defined(PARSEC_HAVE_CUDA_GDRCOPY) */
#if defined(PARSEC_PROF_TRACE)
    (void)parsec_mca_param_reg_int_name("device_cuda", "one_profiling_stream_per_cuda_stream",
                                        "Boolean to separate the profiling of each cuda stream into a single profiling stream",
                                        false, false, 0, &parsec_device_cuda_one_profiling_stream_per_gpu_stream);
#endif

    /* If CUDA was not requested avoid initializing the devices */
    return (0 == parsec_device_cuda_enabled ? MCA_ERROR : MCA_SUCCESS);
}

/**
 * Open CUDA and check that devices are available and ready to be used. This operation should
 * only be done once during the initialization, and the devices should from there on be managed
 * by PaRSEC.
 */
static int device_cuda_component_open(void)
{
    cudaError_t cudastatus;

    if( 0 == parsec_device_cuda_enabled ) {
        return MCA_ERROR;  /* Nothing to do around here */
    }

    cudastatus = cudaGetDeviceCount( &parsec_device_cuda_avail );
    if( cudaErrorNoDevice == (cudaError_t) cudastatus ) {
        parsec_device_cuda_avail = 0;
        /* This is normal on machines with no GPUs, let it flow
         * to do the normal checks vis-a-vis the number of requested
         * devices and issue a warning only when not fulfilling
         * the user demands
         */
    }
    else {
        PARSEC_CUDA_CHECK_ERROR( "cudaGetDeviceCount", cudastatus,
                             {
                                parsec_mca_param_set_int(parsec_device_cuda_enabled_index, 0);
                                return MCA_ERROR;
                             } );
    }

    if( parsec_device_cuda_avail < parsec_device_cuda_enabled ) {
        if( 0 == parsec_device_cuda_avail ) {
            parsec_warning("User requested %d CUDA devices, but none are available on %s."
                           " CUDA support will be therefore disabled.",
                           parsec_device_cuda_enabled, parsec_hostname);
        } else {
            parsec_warning("User requested %d CUDA devices, but only %d are available on %s.",
                           parsec_device_cuda_enabled, parsec_device_cuda_avail, parsec_hostname);
        }
    }

    /* Update the number of GPU for the upper layer. A negative request means
     * all of them. The MCA override does not write back into the variable, so
     * both must be set. */
    if( (0 > parsec_device_cuda_enabled) ||
        (parsec_device_cuda_avail < parsec_device_cuda_enabled) ) {
        parsec_device_cuda_enabled = parsec_device_cuda_avail;
        parsec_mca_param_set_int(parsec_device_cuda_enabled_index, parsec_device_cuda_avail);
    }

    return (0 == parsec_device_cuda_avail) ? MCA_ERROR : MCA_SUCCESS;
}

/**
 * Remove all CUDA devices from the PaRSEC available devices, and turn them off.
 * At the end of this function all CUDA initialization in the context of PaRSEC
 * should be undone, and pending tasks either completed or transferred to another
 * chore (if available), and all CUDA resources (events, streams and memory)
 * released.
 */
static int device_cuda_component_close(void)
{
    parsec_device_cuda_module_t* cdev;
    int i, rc;

    if( NULL == parsec_device_cuda_component.modules ) {  /* No devices */
        return MCA_SUCCESS;
    }

    for( i = 0; NULL != (cdev = (parsec_device_cuda_module_t*)parsec_device_cuda_component.modules[i]); i++ ) {
        parsec_device_cuda_component.modules[i] = NULL;

        rc = parsec_cuda_module_fini((parsec_device_module_t*)cdev);
        if( PARSEC_SUCCESS != rc ) {
            PARSEC_DEBUG_VERBOSE(0, parsec_gpu_output_stream,
                                 "GPU[%d:%s] Failed to release resources on CUDA device %d\n",
                                 cdev->super.super.device_index, cdev->super.super.name, cdev->cuda_index);
        }

        /* unregister the device from PaRSEC */
        rc = parsec_mca_device_remove((parsec_device_module_t*)cdev);
        if( PARSEC_SUCCESS != rc ) {
            PARSEC_DEBUG_VERBOSE(0, parsec_gpu_output_stream,
                                 "GPU[%d:%s] Failed to unregister CUDA device %d\n",
                                 cdev->super.super.device_index, cdev->super.super.name, cdev->cuda_index);
        }

        free(cdev);
    }

#if defined(PARSEC_DEBUG_NOISIER)
    /* Check that no CUDA devices are still registered with PaRSEC */
    for(i = 0; i < parsec_mca_device_enabled(); i++) {
        if( NULL == (cdev = (parsec_device_cuda_module_t*)parsec_mca_device_get(i)) ) continue;
        if( !(PARSEC_DEV_CUDA & cdev->super.super.type) ) continue;

        PARSEC_DEBUG_VERBOSE(0, parsec_gpu_output_stream,
                             "GPU[%d:%s] CUDA device %d still registered with PaRSEC at the end of CUDA finalize.\n"
                             " Please contact the developers or fill an issue.\n",
                             cdev->super.super.device_index, cdev->super.super.name, cdev->cuda_index);
    }
#endif  /* defined(PARSEC_DEBUG_NOISIER) */

#if defined(PARSEC_HAVE_CUDA_GDRCOPY)
    parsec_cuda_gdrcopy_close();
#endif  /* defined(PARSEC_HAVE_CUDA_GDRCOPY) */

    if( parsec_device_output != parsec_gpu_output_stream )
        parsec_output_close(parsec_gpu_output_stream);
    parsec_gpu_output_stream = parsec_device_output;

    if ( parsec_cuda_lib_path ) {
        free(parsec_cuda_lib_path);
    }

    return MCA_SUCCESS;
}
