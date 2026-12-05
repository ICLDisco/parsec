/*
 * Copyright (c) 2026      NVIDIA Corporation.  All rights reserved.
 */
#include <stdint.h>
#include <cuda_runtime.h>

extern "C" void gpu_manager_hold_spin(int32_t *state, long long timeout_ns, void *stream);

static __device__ inline unsigned long long gmh_now(void)
{
    unsigned long long t;
    asm volatile("mov.u64 %0, %%globaltimer;" : "=l"(t));
    return t;
}

/* state lives in host memory mapped into the device:
 *   state[0] set to 1 by the kernel once it runs,
 *   state[1] set to 1 by the host to let the kernel finish,
 *   state[2] the outcome: 1 the host let it finish, 2 it gave up after timeout_ns. */
__global__ void gmh_spin_kernel(volatile int32_t *state, long long timeout_ns)
{
    state[0] = 1;
    __threadfence_system();
    unsigned long long start = gmh_now();
    while( 0 == state[1] ) {
        if( (long long)(gmh_now() - start) > timeout_ns ) {
            state[2] = 2;
            __threadfence_system();
            return;
        }
    }
    state[2] = 1;
    __threadfence_system();
}

void gpu_manager_hold_spin(int32_t *state, long long timeout_ns, void *stream)
{
    gmh_spin_kernel<<<1, 1, 0, (cudaStream_t)stream>>>(state, timeout_ns);
}
