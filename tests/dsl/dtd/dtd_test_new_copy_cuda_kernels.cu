/*
 * Copyright (c) 2026      NVIDIA Corporation.  All rights reserved.
 */
#include <cuda_runtime.h>

extern "C" {
void dtd_test_new_copy_fill(int *dev_data, int nb, int scale, void *stream);
void dtd_test_new_copy_derive(const int *dev_src, int *dev_dst, int nb, int scale, void *stream);
}

__global__ void dtnc_fill(int *dev_data, int nb, int scale)
{
    for(int i = 0; i < nb; i++)
        dev_data[i] = scale * i;
}

void dtd_test_new_copy_fill(int *dev_data, int nb, int scale, void *stream)
{
    dtnc_fill<<<1, 1, 0, (cudaStream_t)stream>>>(dev_data, nb, scale);
}

__global__ void dtnc_derive(const int *dev_src, int *dev_dst, int nb, int scale)
{
    for(int i = 0; i < nb; i++)
        dev_dst[i] = scale * dev_src[i];
}

void dtd_test_new_copy_derive(const int *dev_src, int *dev_dst, int nb, int scale, void *stream)
{
    dtnc_derive<<<1, 1, 0, (cudaStream_t)stream>>>(dev_src, dev_dst, nb, scale);
}
