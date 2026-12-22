/*
 * Copyright (c) 2026      NVIDIA Corporation.  All rights reserved.
 */
#ifndef PARSEC_TEST_GPU_BACKEND_H
#define PARSEC_TEST_GPU_BACKEND_H

#include "parsec/mca/device/device.h"
#include <string.h>

/* Consume -b before parsec_init(). Prefer CUDA in a dual-backend build. */
static uint8_t parse_backend(int *pargc, char **argv, const char **name)
{
#if defined(PARSEC_HAVE_DEV_CUDA_SUPPORT)
    const char *backend = "cuda";
#else
    const char *backend = "hip";
#endif
    int next = 1;

    for(int i = 1; i < *pargc; i++) {
        if((0 == strcmp(argv[i], "-b")) && (i + 1 < *pargc)) {
            backend = argv[++i];
            continue;
        }
        argv[next++] = argv[i];
    }
    argv[next] = NULL;
    *pargc = next;

    if(0 == strcmp(backend, "cuda")) {
        *name = "CUDA";
        return PARSEC_DEV_CUDA;
    }
    if(0 == strcmp(backend, "hip")) {
        *name = "HIP";
        return PARSEC_DEV_HIP;
    }
    *name = backend;
    return PARSEC_DEV_NONE;
}

#endif
