/**
 * Copyright (c) 2019-2023 The University of Tennessee and The University
 *                         of Tennessee Research Foundation.  All rights
 *                         reserved.
 */

#ifndef _NVLINK_WRAPPER_H
#define _NVLINK_WRAPPER_H

#include "parsec.h"
#include "parsec/mca/device/device.h"

/* The type of accelerator this test targets: it runs on CUDA when this build
 * supports it, on Level Zero otherwise. */
#if defined(PARSEC_HAVE_DEV_CUDA_SUPPORT)
#define TARGET_DEVICE_TYPE PARSEC_DEV_CUDA
#elif defined(PARSEC_HAVE_DEV_LEVEL_ZERO_SUPPORT)
#define TARGET_DEVICE_TYPE PARSEC_DEV_LEVEL_ZERO
#else
#define TARGET_DEVICE_TYPE PARSEC_DEV_CUDA
#endif

parsec_taskpool_t* testing_nvlink_New(parsec_context_t *ctx, int depth, int mb);

#endif /* _NVLINK_WRAPPER_H */
