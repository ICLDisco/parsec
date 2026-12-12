/*
 * Copyright (c) 2026      NVIDIA Corporation.  All rights reserved.
 */
#include <stdint.h>
#include <cuda_runtime.h>

/* The same arithmetic as the CPU bodies of dtd_test_cuda_memory_pressure.c */
extern "C" {
void memory_pressure_cuda_mix(uint32_t *written, const uint32_t *first, const uint32_t *second, int salt, void *stream);
void memory_pressure_cuda_inc(uint32_t *written, int salt, void *stream);
}

__global__ void memory_pressure_mix_kernel(uint32_t *written, const uint32_t *first, const uint32_t *second, int salt)
{
    *written = *written * 31u + *first * 17u + *second * 13u + (uint32_t)salt;
}

__global__ void memory_pressure_inc_kernel(uint32_t *written, int salt)
{
    *written = *written * 3u + (uint32_t)salt;
}

void memory_pressure_cuda_mix(uint32_t *written, const uint32_t *first, const uint32_t *second, int salt, void *stream)
{
    memory_pressure_mix_kernel<<<1, 1, 0, (cudaStream_t)stream>>>(written, first, second, salt);
}

void memory_pressure_cuda_inc(uint32_t *written, int salt, void *stream)
{
    memory_pressure_inc_kernel<<<1, 1, 0, (cudaStream_t)stream>>>(written, salt);
}
