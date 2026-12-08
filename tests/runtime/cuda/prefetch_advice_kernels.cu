/*
 * Copyright (c) 2026      NVIDIA Corporation.  All rights reserved.
 */
#include <stdint.h>
#include <cuda_runtime.h>

extern "C" void prefetch_advice_spin(int32_t *state, long long timeout_ns, void *stream);

static __device__ inline unsigned long long pa_now(void)
{
    unsigned long long t;
    asm volatile("mov.u64 %0, %%globaltimer;" : "=l"(t));
    return t;
}

/* state lives in host memory mapped into the device:
 *   state[0] set to 1 by the kernel once it runs,
 *   state[1] set to 1 by the host to let the kernel finish,
 *   state[2] the outcome: 1 the host let it finish, 2 it gave up after timeout_ns. */
__global__ void pa_spin_kernel(volatile int32_t *state, long long timeout_ns)
{
    state[0] = 1;
    __threadfence_system();
    unsigned long long start = pa_now();
    while( 0 == state[1] ) {
        if( (long long)(pa_now() - start) > timeout_ns ) {
            state[2] = 2;
            __threadfence_system();
            return;
        }
    }
    state[2] = 1;
    __threadfence_system();
}

void prefetch_advice_spin(int32_t *state, long long timeout_ns, void *stream)
{
    pa_spin_kernel<<<1, 1, 0, (cudaStream_t)stream>>>(state, timeout_ns);
}
