/*
 * Copyright (c) 2026      NVIDIA Corporation.  All rights reserved.
 */
#include <stdint.h>
#include <cuda_runtime.h>

extern "C" {
void graph_placement_cuda_spin(uint32_t *tile, int micros, void *stream);
}

/* Adds one to the tile, then keeps the device busy for a while: every block spins on the clock of
 * the device until the time is up. */
__global__ void graph_placement_spin_kernel(uint32_t *tile, unsigned long long nanoseconds)
{
    if( 0 == blockIdx.x && 0 == threadIdx.x ) {
        *tile += 1u;
    }
    unsigned long long start, now;
    asm volatile("mov.u64 %0, %%globaltimer;" : "=l"(start));
    do {
        asm volatile("mov.u64 %0, %%globaltimer;" : "=l"(now));
    } while( now - start < nanoseconds );
}

/* The kernel fills the device, two blocks of 1024 threads on every multiprocessor: two kernels sent to
 * the same device by different streams run one after the other, and ones sent to different devices
 * run together. */
void graph_placement_cuda_spin(uint32_t *tile, int micros, void *stream)
{
    int device = 0, nb_multiprocessors = 1;
    cudaGetDevice(&device);
    cudaDeviceGetAttribute(&nb_multiprocessors, cudaDevAttrMultiProcessorCount, device);
    graph_placement_spin_kernel<<<2 * nb_multiprocessors, 1024, 0, (cudaStream_t)stream>>>(
        tile, 1000ull * (unsigned long long)micros);
}
