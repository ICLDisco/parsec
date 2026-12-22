/*
 * Copyright (c) 2026      The University of Tennessee and The University
 *                         of Tennessee Research Foundation.  All rights
 *                         reserved.
 */
#include <cuda_runtime.h>

extern "C" {
void dtd_test_cpu_writer_after_gpu_add_one(int *dev_data, int nb, void *stream);
}

__global__ void dtcwag_add_one(int *dev_data, int nb)
{
    for(int i = blockIdx.x * blockDim.x + threadIdx.x; i < nb; i += gridDim.x * blockDim.x)
        dev_data[i] += 1;
}

void dtd_test_cpu_writer_after_gpu_add_one(int *dev_data, int nb, void *stream)
{
    dtcwag_add_one<<<(nb + 255) / 256, 256, 0, (cudaStream_t)stream>>>(dev_data, nb);
}
