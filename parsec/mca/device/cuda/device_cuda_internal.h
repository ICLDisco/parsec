/*
 * Copyright (c) 2010-2024 The University of Tennessee and The University
 *                         of Tennessee Research Foundation.  All rights
 *                         reserved.
 */

#ifndef PARSEC_DEVICE_CUDA_INTERNAL_H_HAS_BEEN_INCLUDED
#define PARSEC_DEVICE_CUDA_INTERNAL_H_HAS_BEEN_INCLUDED

#include "parsec/mca/device/cuda/device_cuda.h"

#if defined(PARSEC_HAVE_DEV_CUDA_SUPPORT)

BEGIN_C_DECLS

/* From MCA parameters */
extern int parsec_device_cuda_enabled_index, parsec_device_cuda_enabled, parsec_cuda_nvlink_mask;
extern int parsec_cuda_max_streams;
extern int parsec_cuda_memory_block_size, parsec_cuda_memory_percentage, parsec_cuda_memory_number_of_blocks;
extern char* parsec_cuda_lib_path;
#if defined(PARSEC_HAVE_CUDA_GDRCOPY)
extern int parsec_cuda_gdrcopy_enabled, parsec_cuda_gdrcopy_h2d_limit, parsec_cuda_gdrcopy_d2h_limit;

int parsec_cuda_gdrcopy_open(void);
void parsec_cuda_gdrcopy_close(void);
#endif  /* defined(PARSEC_HAVE_CUDA_GDRCOPY) */

PARSEC_DECLSPEC extern const parsec_device_module_t parsec_device_cuda_module;

int parsec_cuda_module_init( int device, parsec_device_module_t** module );
int parsec_cuda_module_fini(parsec_device_module_t* device);

#if defined(PARSEC_PROF_TRACE)
extern int parsec_device_cuda_one_profiling_stream_per_gpu_stream;
#endif

END_C_DECLS

#endif /* defined(PARSEC_HAVE_DEV_CUDA_SUPPORT) */

#endif  /* PARSEC_DEVICE_CUDA_INTERNAL_H_HAS_BEEN_INCLUDED */
