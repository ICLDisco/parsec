/*
 * Copyright (c) 2022-2024 The University of Tennessee and The University
 *                         of Tennessee Research Foundation.  All rights
 *                         reserved.
 * Copyright (c) 2024-2026 NVIDIA Corporation.  All rights reserved.
 */

/* parsec things */
#include "parsec/runtime.h"

/* system and io */
#include <stdlib.h>
#include <stdio.h>

#include "tests/tests_data.h"
#include "tests/tests_timing.h"
#include "parsec/interfaces/dtd/insert_function_internal.h"
#include "parsec/utils/debug.h"

#if defined(PARSEC_HAVE_STRING_H)
#include <string.h>
#endif  /* defined(PARSEC_HAVE_STRING_H) */

/* IDs for the Arena Datatypes */
static int TILE_FULL;
static int32_t nb_errors = 0;
static int verbose=0;

#if defined(PARSEC_HAVE_DEV_CUDA_SUPPORT) && defined(PARSEC_HAVE_CU_COMPILER)
extern void dtd_test_new_tile_init(int *dev_data, int nb, int idx, void *stream);
extern void dtd_test_new_tile_sum_add(int *dev_data, int nb, int idx, int *acc, int verbose, void *stream);
extern void dtd_test_new_tile_multiply_by_two(int *dev_data, int nb, int idx, void *stream);
#endif

#define NCASE 8
#define NB    8

static int64_t first_tc_time_estimate(const parsec_task_t *task, parsec_device_module_t *dev)
{
    int rank, idx, nb;
    int *data;
    parsec_task_t *this_task = (parsec_task_t *)task;
    parsec_dtd_unpack_args(this_task, &rank, &data, &nb, &idx);
    return (nb + dev->gflops_fp32 - 1) / dev->gflops_fp32;
}

int cpu_set_to_i( parsec_execution_stream_t *es,
                  parsec_task_t *this_task, parsec_body_args_t *args)
{
    (void)es; (void)args;
    int *data;
    int rank, idx, nb;
    parsec_dtd_unpack_args(this_task, &rank, &data, &nb, &idx);

    if(verbose)
      fprintf(stderr, "cpu_set_to_i(%d): on CPU of MPI rank %d\n", idx, es->virtual_process->parsec_context->my_rank);

    for(int i = 0; i < nb; i++)
        data[i] = i;

    return PARSEC_HOOK_RETURN_DONE;
}

#if defined(PARSEC_HAVE_DEV_CUDA_SUPPORT) && defined(PARSEC_HAVE_CU_COMPILER)
int cuda_set_to_i(parsec_execution_stream_t *es, parsec_task_t *this_task,
                  parsec_body_args_t *args)
{
    parsec_device_gpu_module_t *gpu_device = args->gpu.device;
    parsec_gpu_exec_stream_t *gpu_stream = args->gpu.stream;
    (void)es;
    (void)gpu_device;
    parsec_cuda_exec_stream_t *cuda_stream = (parsec_cuda_exec_stream_t*)gpu_stream;

    int *dev_data;
    int rank, nb, idx;

    parsec_dtd_unpack_args(this_task, &rank, &dev_data, &nb, &idx);

    if(verbose)
      fprintf(stderr, "cuda_set_to_i(%d): on GPU %s of MPI rank %d\n", idx, gpu_device->super.name, this_task->taskpool->context->my_rank);

    int devid;
    cudaError_t err = cudaGetDevice(&devid);
    assert(cudaSuccess == err); (void)err;

    dtd_test_new_tile_init(dev_data, nb, idx, cuda_stream->cuda_stream);

    return PARSEC_HOOK_RETURN_DONE;
}
#endif

static int64_t second_tc_time_estimate(const parsec_task_t *task, parsec_device_module_t *dev)
{
    int idx, nb;
    int *data;
    parsec_task_t *this_task = (parsec_task_t *)task;
    parsec_dtd_unpack_args(this_task, &data, &nb, &idx);
    return (nb + dev->gflops_fp32 - 1) / dev->gflops_fp32;
}

int cpu_multiply_by_2( parsec_execution_stream_t *es,
                       parsec_task_t *this_task, parsec_body_args_t *args)
{
    (void)es; (void)args;
    int *data;
    int nb, idx;
    parsec_dtd_unpack_args(this_task, &data, &nb, &idx);

    if(verbose)
      fprintf(stderr, "multiply_by_2(%d): on CPU of MPI rank %d\n", idx, es->virtual_process->parsec_context->my_rank);

    for(int i = 0; i < nb; i++) {
        if(i != data[i]) {
            fprintf(stderr, "Error in multiply_by_2(%d) on rank %d at index %d: expected %d, got %d\n",
                    idx, this_task->taskpool->context->my_rank, i, i, data[i]);
            parsec_atomic_fetch_inc_int32(&nb_errors);
        }
        data[i] *= 2;
    }

    return PARSEC_HOOK_RETURN_DONE;
}

#if defined(PARSEC_HAVE_DEV_CUDA_SUPPORT) && defined(PARSEC_HAVE_CU_COMPILER)
int cuda_multiply_by_2(parsec_execution_stream_t *es, parsec_task_t *this_task,
                       parsec_body_args_t *args)
{
    parsec_device_gpu_module_t *gpu_device = args->gpu.device;
    parsec_gpu_exec_stream_t *gpu_stream = args->gpu.stream;
    (void)es;
    (void)gpu_device;
    parsec_cuda_exec_stream_t *cuda_stream = (parsec_cuda_exec_stream_t*)gpu_stream;

    int *dev_data;
    int nb, idx;

    parsec_dtd_unpack_args(this_task, &dev_data, &nb, &idx);

    if(verbose)
      fprintf(stderr, "cuda_multiply_by_2(%d): on GPU %s of MPI rank %d\n", idx, gpu_device->super.name, this_task->taskpool->context->my_rank);

    // Call the asynchronous kernel (written in CUDA):
    dtd_test_new_tile_multiply_by_two(dev_data, nb, idx, cuda_stream->cuda_stream);

    return PARSEC_HOOK_RETURN_DONE;
}
#endif

static int64_t third_tc_time_estimate(const parsec_task_t *task, parsec_device_module_t *dev)
{
    int *data;
    int nb, idx;
    int32_t *acc, **gpu_accs;
    parsec_task_t *this_task = (parsec_task_t *)task;
    parsec_dtd_unpack_args(this_task, &data, &nb, &idx, &acc, &gpu_accs);
    return (nb + dev->gflops_fp32 - 1) / dev->gflops_fp32;
}

int cpu_accumulate( parsec_execution_stream_t *es,
                    parsec_task_t *this_task, parsec_body_args_t *args)
{
    (void)es; (void)args;
    int *data;
    int nb, idx;
    int32_t *acc, lacc, **gpu_accs;
    parsec_dtd_unpack_args(this_task, &data, &nb, &idx, &acc, &gpu_accs);

    if(verbose)
      fprintf(stderr, "cpu_accumulate(%d): on CPU of MPI rank %d\n", idx, es->virtual_process->parsec_context->my_rank);

    lacc = 0;
    for(int i = 0; i < nb; i++) {
        if(2*i != data[i]) {
            fprintf(stderr, "Error in cpu_accumulate(%d) on rank %d at index %d: expected %d, got %d\n",
                    idx, this_task->taskpool->context->my_rank, i, 2*i, data[i]);
            parsec_atomic_fetch_inc_int32(&nb_errors);
        }
        lacc += data[i];
    }
    if(verbose)
      printf("cpu_accumulate(%d) contributes with %d\n", idx, lacc);
    parsec_atomic_fetch_add_int32(acc, lacc);

    return PARSEC_HOOK_RETURN_DONE;
}

#if defined(PARSEC_HAVE_DEV_CUDA_SUPPORT) && defined(PARSEC_HAVE_CU_COMPILER)
int cuda_accumulate(parsec_execution_stream_t *es, parsec_task_t *this_task,
                    parsec_body_args_t *args)
{
    parsec_device_gpu_module_t *gpu_device = args->gpu.device;
    parsec_gpu_exec_stream_t *gpu_stream = args->gpu.stream;
    (void)es;
    parsec_device_cuda_module_t *cuda_device = (parsec_device_cuda_module_t*)gpu_device;
    parsec_cuda_exec_stream_t *cuda_stream = (parsec_cuda_exec_stream_t*)gpu_stream;

    int *dev_data;
    int nb, idx;
    int32_t *acc, **gpu_accs;

    parsec_dtd_unpack_args(this_task, &dev_data, &nb, &idx, &acc, &gpu_accs);

    if(verbose)
      fprintf(stderr, "cuda_accumulate(%d): on GPU %s of MPI rank %d\n", idx, gpu_device->super.name, this_task->taskpool->context->my_rank);

    // Call the asynchronous kernel (written in CUDA):
    dtd_test_new_tile_sum_add(dev_data, nb, idx, gpu_accs[cuda_device->cuda_index], verbose,
                              cuda_stream->cuda_stream);

    return PARSEC_HOOK_RETURN_DONE;
}
#endif

int cpu_reduce( parsec_execution_stream_t *es,
                parsec_task_t *this_task, parsec_body_args_t *args)
{
    (void)es; (void)args;
    int *dst_data;
    int *src_data;
    int nb, r, t, lacc;
    int32_t *acc;
    parsec_dtd_unpack_args(this_task, &dst_data, &src_data, &nb, &r, &t, &acc);

    if(verbose)
      fprintf(stderr, "cpu_reduce(%d): on CPU of MPI rank %d\n", t, es->virtual_process->parsec_context->my_rank);

    lacc = 0;
    assert(dst_data != src_data);
    for(int i =0; i < nb; i++) {
       dst_data[i] += src_data[i];
       lacc += src_data[i];
    }
    if(r != 0) {
       fprintf(stderr, "cpu_reduce(%d) contributes with %d\n", t, lacc);
       parsec_atomic_fetch_add_int32(acc, lacc);
    }

    return PARSEC_HOOK_RETURN_DONE;
}

int main(int argc, char **argv)
{
    parsec_context_t* parsec;
    int rank, world, cores = -1;
    int nb, rc, nb_gpus = 0;
    int32_t acc, expected = 0, *pacc = &acc, **gpu_accs = NULL;
    parsec_arena_datatype_t *adt;
#if defined(PARSEC_HAVE_DEV_CUDA_SUPPORT) && defined(PARSEC_HAVE_CU_COMPILER)
    parsec_device_cuda_module_t **gpu_devices = NULL;
#endif

    nb = NB; /* tile_size */

    /* The accelerator registration of this test passes --require-gpu; consume it
     * here so that parsec_init() only sees its own arguments. */
    int require_gpu = 0;
    for( int i = 1; i < argc; i++ ) {
        if( 0 != strcmp(argv[i], "--require-gpu") ) continue;
        require_gpu = 1;
        for( int j = i; j < argc; j++ ) argv[j] = argv[j+1];
        argc--;
        break;
    }

    rc = parsec_tests_context_init(cores, PARSEC_TEST_THREAD_MULTIPLE,
                                   &argc, &argv, &parsec, &rank, &world);
    PARSEC_CHECK_ERROR(rc, "parsec_tests_context_init");
#if defined(PARSEC_PROF_TRACE)
    parsec_profiling_start();
#endif

#if defined(PARSEC_HAVE_DEV_CUDA_SUPPORT) && defined(PARSEC_HAVE_CU_COMPILER)
    /* cuda_accumulate() selects its accumulator by the CUDA ordinal of the
     * device it runs on, which is not the rank of that device among the
     * enabled ones: with device_cuda_mask=0x2 the only device is cuda(1).
     * Index gpu_accs by cuda_index and size it to cover the largest one. */
    int nb_accs = 0;
    for(unsigned int i = 0; i < parsec_nb_devices; i++) {
        parsec_device_module_t *dev = parsec_mca_device_get(i);
        if( dev->type & PARSEC_DEV_CUDA ) {
            parsec_device_cuda_module_t *gpu_device = (parsec_device_cuda_module_t *)dev;
            if( gpu_device->cuda_index >= nb_accs )
                nb_accs = gpu_device->cuda_index + 1;
            nb_gpus++;
        }
    }
    if(nb_gpus > 0) {
        gpu_accs = (int **)calloc(nb_accs, sizeof(int *));
        gpu_devices = (parsec_device_cuda_module_t **)malloc(sizeof(parsec_device_cuda_module_t*)*nb_gpus);
        nb_gpus = 0;
        for(unsigned int i = 0; i < parsec_nb_devices; i++) {
            parsec_device_module_t *dev = parsec_mca_device_get(i);
            if( dev->type & PARSEC_DEV_CUDA) {
                cudaError_t status;
                parsec_device_cuda_module_t *gpu_device = (parsec_device_cuda_module_t *)dev;
                status = cudaSetDevice( gpu_device->cuda_index );
                if( cudaSuccess != status ) {
                    fprintf(stderr, "Unable to select CUDA device %d: %s -- device ignored\n", gpu_device->cuda_index,
                            cudaGetErrorString(status));
                } else {
                    status = cudaMalloc((void**)&gpu_accs[gpu_device->cuda_index], sizeof(int));
                    if( cudaSuccess != status ) {
                        fprintf(stderr, "Unable to allocate memory on CUDA device %d: %s -- device ignored\n",
                                gpu_device->cuda_index, cudaGetErrorString(status));
                    } else {
                        status = cudaMemset((void*)gpu_accs[gpu_device->cuda_index], 0, sizeof(int));
                        if( cudaSuccess != status ) {
                            fprintf(stderr, "Unable to initialize memory on CUDA device %d: %s -- device ignored\n",
                                    gpu_device->cuda_index, cudaGetErrorString(status));
                        } else {
                            gpu_devices[nb_gpus] = gpu_device;
                            nb_gpus++;
                        }
                    }
                }
            }
        }
    } else if( require_gpu ) {
        /* This test is also registered as a CPU-only case, so running without a
         * device is legitimate. Only report a skip when the caller asked for an
         * accelerator, rather than silently repeating the CPU-only case (see
         * SKIP_RETURN_CODE in tests/CMakeLists.txt). */
        parsec_warning("This run requires an accelerator but none is present");
        rc = parsec_tests_context_fini(&parsec);
        PARSEC_CHECK_ERROR(rc, "parsec_tests_context_fini");
        return -PARSEC_ERR_DEVICE;
    } else {
        gpu_accs = &pacc;
    }
#else
    gpu_accs = &pacc;
    nb_gpus = 0;
    (void)require_gpu;
#endif

    parsec_taskpool_t *dtd_tp = parsec_dtd_taskpool_new();

    adt = parsec_matrix_adt_new_rect(
            parsec_datatype_int32_t, nb, 1, nb);
    parsec_dtd_attach_arena_datatype(parsec, adt, &TILE_FULL);

    /* Registering the dtd_handle with PARSEC context */
    rc = parsec_context_add_taskpool( parsec, dtd_tp );
    PARSEC_CHECK_ERROR(rc, "parsec_context_add_taskpool");
    rc = parsec_context_start(parsec);
    PARSEC_CHECK_ERROR(rc, "parsec_context_start");

    parsec_task_class_t *first_tc = parsec_dtd_create_task_class(dtd_tp, "set_to_i",
                                                                 sizeof(int), PARSEC_VALUE,
                                                                 PASSED_BY_REF, PARSEC_OUTPUT | TILE_FULL,
                                                                 sizeof(int), PARSEC_VALUE | PARSEC_PROFILE_INFO, "nb",
                                                                 sizeof(int), PARSEC_VALUE | PARSEC_PROFILE_INFO, "idx",
                                                                 PARSEC_DTD_ARG_END);
#if defined(PARSEC_HAVE_DEV_CUDA_SUPPORT) && defined(PARSEC_HAVE_CU_COMPILER)
    parsec_dtd_task_class_add_chore(dtd_tp, first_tc, PARSEC_DEV_CUDA, cuda_set_to_i);
#endif
    parsec_dtd_task_class_add_chore(dtd_tp, first_tc, PARSEC_DEV_CPU, cpu_set_to_i);
    first_tc->time_estimate = first_tc_time_estimate;

    parsec_task_class_t *second_tc = parsec_dtd_create_task_class(dtd_tp, "multiply_by_2",
                                                                  PASSED_BY_REF, PARSEC_INOUT | TILE_FULL | PARSEC_AFFINITY,
                                                                  sizeof(int), PARSEC_VALUE | PARSEC_PROFILE_INFO, "nb",
                                                                  sizeof(int), PARSEC_VALUE | PARSEC_PROFILE_INFO, "idx",
                                                                  PARSEC_DTD_ARG_END);
#if defined(PARSEC_HAVE_DEV_CUDA_SUPPORT) && defined(PARSEC_HAVE_CU_COMPILER)
    parsec_dtd_task_class_add_chore(dtd_tp, second_tc, PARSEC_DEV_CUDA, cuda_multiply_by_2);
#endif
    parsec_dtd_task_class_add_chore(dtd_tp, second_tc, PARSEC_DEV_CPU, cpu_multiply_by_2);
    second_tc->time_estimate = second_tc_time_estimate;

    parsec_task_class_t *third_tc = parsec_dtd_create_task_class(dtd_tp, "accumulate",
                                                                  PASSED_BY_REF, PARSEC_INOUT | TILE_FULL | PARSEC_AFFINITY,
                                                                  sizeof(int), PARSEC_VALUE | PARSEC_PROFILE_INFO, "nb",
                                                                  sizeof(int), PARSEC_VALUE | PARSEC_PROFILE_INFO, "idx",
                                                                  sizeof(int), PARSEC_REF,
                                                                  sizeof(int*), PARSEC_REF,
                                                                  PARSEC_DTD_ARG_END);
#if defined(PARSEC_HAVE_DEV_CUDA_SUPPORT) && defined(PARSEC_HAVE_CU_COMPILER)
    parsec_dtd_task_class_add_chore(dtd_tp, third_tc, PARSEC_DEV_CUDA, cuda_accumulate);
#endif
    parsec_dtd_task_class_add_chore(dtd_tp, third_tc, PARSEC_DEV_CPU, cpu_accumulate);
    third_tc->time_estimate = third_tc_time_estimate;

    parsec_task_class_t *fourth_tc = parsec_dtd_create_task_class(dtd_tp, "reduce",
                                                                 PASSED_BY_REF, PARSEC_OUTPUT | TILE_FULL | PARSEC_AFFINITY,
                                                                 PASSED_BY_REF, PARSEC_INPUT | TILE_FULL,
                                                                 sizeof(int), PARSEC_VALUE | PARSEC_PROFILE_INFO, "nb",
                                                                 sizeof(int), PARSEC_VALUE,
                                                                 sizeof(int), PARSEC_VALUE | PARSEC_PROFILE_INFO, "t",
                                                                 sizeof(int), PARSEC_REF,
                                                                 PARSEC_DTD_ARG_END);
    parsec_dtd_task_class_add_chore(dtd_tp, fourth_tc, PARSEC_DEV_CPU, cpu_reduce);

    parsec_dtd_tile_t **new_tiles;
    new_tiles = (parsec_dtd_tile_t**)calloc(NCASE*world, sizeof(parsec_dtd_tile_t *));

    acc = 0;

    for(int t = 0; t < NCASE*world; t++) {
        int r = t % world;
        int tcase = t / world;

        if(0 == rank || r == rank)
            expected += 2 * (NB * (NB-1))/2;

        // tile is a new unique tile, without a backend data until it is
        // written upon by the first task
        parsec_dtd_tile_t *tile = parsec_dtd_tile_new(dtd_tp, r);
        new_tiles[t] = tile;

        int first_on_gpu = (nb_gpus > 0) && !(tcase & 1);
        int second_on_gpu = (nb_gpus > 0) && !(tcase & 2);
        int third_on_gpu = (nb_gpus > 0) && !(tcase & 4);
        int first_pushout = PARSEC_DTD_EMPTY_FLAG;
        int second_pushout = PARSEC_DTD_EMPTY_FLAG;
        int third_pushout = PARSEC_DTD_EMPTY_FLAG;
#if defined(PARSEC_HAVE_DEV_CUDA_SUPPORT) && defined(PARSEC_HAVE_CU_COMPILER)
        if(first_on_gpu && !second_on_gpu) first_pushout = PARSEC_PUSHOUT;
        if(second_on_gpu && !third_on_gpu) second_pushout = PARSEC_PUSHOUT;
        if(third_on_gpu) third_pushout = PARSEC_PUSHOUT;
#endif

        parsec_dtd_insert_task_with_task_class(dtd_tp, first_tc, 0,
                                               first_on_gpu ? PARSEC_DEV_CUDA : PARSEC_DEV_CPU,
                                               PARSEC_AFFINITY, &r,
                                               first_pushout, tile,
                                               PARSEC_DTD_EMPTY_FLAG, &nb,
                                               PARSEC_DTD_EMPTY_FLAG, &t,
                                               PARSEC_DTD_ARG_END);
        parsec_dtd_insert_task_with_task_class(dtd_tp, second_tc, 0,
                                               second_on_gpu ?  PARSEC_DEV_CUDA : PARSEC_DEV_CPU,
                                               second_pushout, tile,
                                               PARSEC_DTD_EMPTY_FLAG, &nb,
                                               PARSEC_DTD_EMPTY_FLAG, &t,
                                               PARSEC_DTD_ARG_END);
        parsec_dtd_insert_task_with_task_class(dtd_tp, third_tc, 0,
                                               third_on_gpu ? PARSEC_DEV_CUDA : PARSEC_DEV_CPU,
                                               third_pushout, tile,
                                               PARSEC_DTD_EMPTY_FLAG, &nb,
                                               PARSEC_DTD_EMPTY_FLAG, &t,
                                               PARSEC_DTD_EMPTY_FLAG, &acc,
                                               PARSEC_DTD_EMPTY_FLAG, gpu_accs,
                                               PARSEC_DTD_ARG_END);
    }
    for(int t = 1; t < NCASE*world; t++) {
        /* We now reduce everything on tile 0 */
        int r = t % world;
        parsec_dtd_insert_task_with_task_class(dtd_tp, fourth_tc, 0, PARSEC_DEV_CPU,
                                               PARSEC_DTD_EMPTY_FLAG, new_tiles[0],
                                               PARSEC_DTD_EMPTY_FLAG, new_tiles[t],
                                               PARSEC_DTD_EMPTY_FLAG, &nb,
                                               PARSEC_DTD_EMPTY_FLAG, &r,
                                               PARSEC_DTD_EMPTY_FLAG, &t,
                                               PARSEC_DTD_EMPTY_FLAG, &acc,
                                               PARSEC_DTD_ARG_END);
    }

    /* The tiles go away once flushed, except the one that rank 0 keeps for checking */
    parsec_dtd_tile_t *tile0 = new_tiles[0];
    if(0 == rank) {
        parsec_dtd_tile_retain(tile0);
    }

    for(int r = 0; r < NCASE*world; r++) {
        parsec_dtd_data_flush(dtd_tp, new_tiles[r]);
    }

    rc = parsec_taskpool_wait( dtd_tp );
    PARSEC_CHECK_ERROR(rc, "parsec_taskpool_wait");
    rc = parsec_context_wait(parsec);
    PARSEC_CHECK_ERROR(rc, "parsec_context_wait");

#if defined(PARSEC_HAVE_DEV_CUDA_SUPPORT) && defined(PARSEC_HAVE_CU_COMPILER)
    for(int i = 0; i < nb_gpus; i++) {
        cudaError_t status;
        parsec_device_cuda_module_t *gpu_device = gpu_devices[i];
        int gpu_acc = 0;
        status = cudaSetDevice( gpu_device->cuda_index );
        if(cudaSuccess != status) {
            fprintf(stderr, "Unable to re-select CUDA device %d: %s -- fatal error\n", gpu_device->cuda_index,
                    cudaGetErrorString(status));
            nb_errors++;
        }
        status = cudaMemcpy(&gpu_acc, gpu_accs[gpu_device->cuda_index], sizeof(int), cudaMemcpyDeviceToHost);
        if( cudaSuccess != status ) {
            fprintf(stderr, "Unable to copy back accumulator from CUDA device %d: %s -- fatal error\n",
                    gpu_device->cuda_index, cudaGetErrorString(status));
            nb_errors++;
        }
        acc += gpu_acc;
        status = cudaFree(gpu_accs[gpu_device->cuda_index]);
        if( cudaSuccess != status ) {
            fprintf(stderr, "Unable to free memory on CUDA device %d: %s -- fatal error\n",
                    gpu_device->cuda_index, cudaGetErrorString(status));
            nb_errors++;
        }
    }
#endif

    if(0 == rank) {
        int32_t *data = parsec_data_copy_get_ptr(tile0->data_copy);
        for(int n = 0; n < nb; n++) {
            if(2*NCASE*world*n != data[n]) {
                printf("Rank 0: reduced value at index %d is %d, expected %d\n", n, data[n], 2*NCASE*world*n);
                nb_errors++;
            }
        }
        parsec_dtd_tile_release(tile0);
    }
    free(new_tiles);

    if(acc != expected) {
        fprintf(stderr, "Rank %d failure: acc = %d, expected %d\n", rank, acc, expected);
        nb_errors++;
    } else {
        printf("Rank %d success: acc = %d, which is the expected value\n", rank, acc);
    }

    parsec_dtd_task_class_release(dtd_tp, first_tc);
    parsec_dtd_task_class_release(dtd_tp, second_tc);
    parsec_dtd_task_class_release(dtd_tp, third_tc);
    parsec_dtd_task_class_release(dtd_tp, fourth_tc);

    parsec_dtd_free_arena_datatype(parsec, TILE_FULL);

    parsec_taskpool_free( dtd_tp );
    rc = parsec_tests_context_fini(&parsec);
    PARSEC_CHECK_ERROR(rc, "parsec_tests_context_fini");

    if(nb_errors > 0)
        return EXIT_FAILURE;
    return EXIT_SUCCESS;
}
