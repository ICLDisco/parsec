/*
 * Copyright (c) 2021-2023 The University of Tennessee and The University
 *                         of Tennessee Research Foundation.  All rights
 *                         reserved.
 * Copyright (c) 2024-2026 NVIDIA Corporation.  All rights reserved.
 */

/* GEMM kernel of dtd_test_simple_gemm_lz.c, to be called as the Level Zero
 * chore of the GEMM task class. It is C++ code (DPC++ and oneMKL) and cannot
 * be part of the C file. */

#include "parsec/data_dist/matrix/two_dim_rectangle_cyclic.h"
#include "parsec/mca/device/level_zero/device_level_zero.h"
#include "parsec/interfaces/dtd/insert_function.h"
#include "parsec/runtime.h"
#include "parsec/execution_stream.h"

#include <oneapi/mkl.hpp>
#include <sys/time.h>
#include <stdio.h>

#if !defined(timersub)
#define timersub(a, b, result) do {                \
        (result)->tv_sec = (a)->tv_sec - (b)->tv_sec;       \
        (result)->tv_usec = (a)->tv_usec - (b)->tv_usec;    \
        if( (result)->tv_usec < 0 ) {                       \
            --(result)->tv_sec;                             \
            (result)->tv_usec += 1000000;                   \
        }                                                   \
    } while(0)
#endif

extern "C" {
    extern int gemm_lz_verbose;
    int gemm_kernel_lz(parsec_execution_stream_t *es, parsec_task_t *this_task,
                       parsec_body_args_t *args);
}

int gemm_kernel_lz(parsec_execution_stream_t *es, parsec_task_t *this_task,
                   parsec_body_args_t *args)
{
    parsec_device_gpu_module_t *gpu_device = args->gpu.device;
    parsec_gpu_exec_stream_t *gpu_stream = args->gpu.stream;
    (void)es;
    int m, n, k, mb, nb, kb;
    struct timeval start, end, diff;
    double delta;
    double *a_gpu, *b_gpu, *c_gpu;
    parsec_level_zero_exec_stream_t *level_zero_stream = (parsec_level_zero_exec_stream_t *)gpu_stream;
    sycl::event gemm_event;

    /* The flows are unpacked as the pointers to the copies on the device this task runs on */
    parsec_dtd_unpack_args(this_task,
                           &a_gpu, &b_gpu, &c_gpu,
                           &m, &n, &k,
                           &mb, &nb, &kb);

    if( gemm_lz_verbose ) {
        gettimeofday(&start, NULL);
    }

    const double alpha = 1.0;
    const double beta = 1.0;
    try {
        gemm_event = oneapi::mkl::blas::gemm(level_zero_stream->swq->queue,
                                             oneapi::mkl::transpose::N, oneapi::mkl::transpose::N,
                                             mb, nb, kb,
                                             alpha, static_cast<const double*>(a_gpu), mb,
                                             static_cast<const double*>(b_gpu), kb,
                                             beta, static_cast<double*>(c_gpu), mb);
        /* Work submitted by oneMKL to the queue can complete in parallel with
         * the command lists of other streams: wait for it before letting the
         * runtime consider the kernel done. */
        gemm_event.wait();
    } catch (const oneapi::mkl::invalid_argument &e) {
        parsec_warning("OneAPI MKL BLAS GEMM throws invalid argument exception");
        return PARSEC_HOOK_RETURN_ERROR;
    } catch (const oneapi::mkl::unsupported_device &e) {
        parsec_warning("OneAPI MKL BLAS GEMM throws unsupported device exception");
        return PARSEC_HOOK_RETURN_ERROR;
    } catch (const oneapi::mkl::host_bad_alloc &e) {
        parsec_warning("OneAPI MKL BLAS GEMM throws host bad allocation exception");
        return PARSEC_HOOK_RETURN_ERROR;
    } catch (const oneapi::mkl::device_bad_alloc &e) {
        parsec_warning("OneAPI MKL BLAS GEMM throws device bad allocation exception");
        return PARSEC_HOOK_RETURN_ERROR;
    } catch (const oneapi::mkl::unimplemented &e) {
        parsec_warning("OneAPI MKL BLAS GEMM throws unimplemented exception");
        return PARSEC_HOOK_RETURN_ERROR;
    } catch (const std::exception& e) {
        parsec_warning("OneAPI MKL BLAS GEMM throws unexpected exception: %s", e.what());
        return PARSEC_HOOK_RETURN_ERROR;
    } catch (...) {
        parsec_warning("OneAPI MKL BLAS GEMM throws unexpected exception that is also badly formatted...");
        return PARSEC_HOOK_RETURN_ERROR;
    }

    if( gemm_lz_verbose ) {
        gettimeofday(&end, NULL);
        timersub(&end, &start, &diff);
        delta = (double)diff.tv_sec + (double)diff.tv_usec/1e6;
        fprintf(stderr, "GEMM(%d, %d, %d) with tiles of %dx%d [%p], %dx%d [%p], %dx%d [%p] on node %d, Stream %s of GPU %s submitted in %g s\n",
                m, n, k, mb, kb, (void*)a_gpu, kb, nb, (void*)b_gpu, mb, nb, (void*)c_gpu,
                this_task->taskpool->context->my_rank,
                gpu_stream->name, gpu_device->super.name, delta);
    }

    return PARSEC_HOOK_RETURN_DONE;
}
