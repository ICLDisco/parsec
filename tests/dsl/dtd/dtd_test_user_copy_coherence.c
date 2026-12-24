/*
 * Copyright (c) 2026      NVIDIA Corporation.  All rights reserved.
 */

/* A single tile on rank zero has permanent homes in the matrix and on
 * each CUDA device. Check them all immediately after each DTD
 * flush and wait, without a subsequent task or a forced pushout. */
#include "parsec.h"
#include "parsec/data_internal.h"
#include "parsec/interfaces/dtd/insert_function.h"
#include "parsec/mca/device/cuda/device_cuda.h"
#include "tests/tests_data.h"
#include "tests/tests_runtime.h"

#include <stdio.h>
#include <stdlib.h>

extern void dtd_test_cpu_writer_after_gpu_add_one(int *dev_data, int count, void *stream);

#define CHECK_CUDA(call) PARSEC_CUDA_CHECK_ERROR(#call, (call), { parsec_fatal("CUDA operation failed"); })

static struct user_allocation {
    parsec_data_copy_t *copy;
    void *buffer;
} *allocations;
static int cpu_observed = -1;

static int cpu_increment(parsec_execution_stream_t *stream, parsec_task_t *task,
                         parsec_body_args_t *args)
{
    int *value, writer;
    (void)stream; (void)args;
    parsec_dtd_unpack_args(task, &writer, &value);
    if( task->taskpool->context->my_rank != writer )
        parsec_fatal("CPU increment ran on the wrong rank (expected %d)", writer);
    (*value)++;
    return PARSEC_HOOK_RETURN_DONE;
}

static int cpu_read(parsec_execution_stream_t *stream, parsec_task_t *task,
                    parsec_body_args_t *args)
{
    int *value;
    (void)stream; (void)args;
    parsec_dtd_unpack_args(task, &value);
    cpu_observed = *value;
    return PARSEC_HOOK_RETURN_DONE;
}

static int fallback_runs = 0;

static int cpu_fallback_increment(parsec_execution_stream_t *stream, parsec_task_t *task,
                                  parsec_body_args_t *args)
{
    int *value;
    (void)stream; (void)args;
    parsec_dtd_unpack_args(task, &value);
    (*value)++;
    fallback_runs++;
    return PARSEC_HOOK_RETURN_DONE;
}

static int cuda_decline(parsec_execution_stream_t *es, parsec_task_t *this_task,
                        parsec_body_args_t *args)
{
    (void)es; (void)args;
    return PARSEC_HOOK_RETURN_DISABLE;
}

static int cuda_increment(parsec_execution_stream_t *es, parsec_task_t *this_task,
                          parsec_body_args_t *args)
{
    parsec_device_gpu_module_t *device = args->gpu.device;
    parsec_gpu_exec_stream_t *stream = args->gpu.stream;
    parsec_gpu_task_t *task = args->gpu.gpu_task;
    (void)es;
    int *value;
    void *user_buffer = allocations[device->super.device_index].buffer;
    parsec_dtd_unpack_args(this_task, &value);
    if( value != user_buffer )
        parsec_fatal("CUDA task received %p instead of the user allocation %p", (void *)value, user_buffer);
    dtd_test_cpu_writer_after_gpu_add_one(value, 1, ((parsec_cuda_exec_stream_t *)stream)->cuda_stream);
    return PARSEC_HOOK_RETURN_DONE;
}

/* The runtime's streams are only ordered after the default stream of their own
 * device, and a copy from pageable memory may return before its bytes land:
 * the value must be on the device before parsec_data_mark_modified() says so. */
static void write_user_allocation(unsigned int gpu_index, int value)
{
    parsec_device_cuda_module_t *gpu = (parsec_device_cuda_module_t *)parsec_mca_device_get(gpu_index);
    CHECK_CUDA(cudaSetDevice(gpu->cuda_index));
    CHECK_CUDA(cudaMemcpy(allocations[gpu_index].buffer, &value, sizeof(int), cudaMemcpyHostToDevice));
    CHECK_CUDA(cudaDeviceSynchronize());
}

static int check_copy(parsec_data_t *data, unsigned int gpu_index, int expected, const char *phase)
{
    parsec_data_copy_t *user_copy = allocations[gpu_index].copy;
    void *user_buffer = allocations[gpu_index].buffer;
    if( parsec_data_get_copy(data, gpu_index) != user_copy ||
        user_copy->device_private != user_buffer || (user_copy->flags & PARSEC_DATA_FLAG_PARSEC_OWNED) )
        parsec_fatal("%s: user CUDA copy was replaced or taken over by PaRSEC", phase);
    if( user_copy->version != parsec_data_get_copy(data, 0)->version ||
        PARSEC_DATA_COHERENCY_INVALID == user_copy->coherency_state ||
        PARSEC_DATA_STATUS_UNDER_TRANSFER == user_copy->data_transfer_status )
        parsec_fatal("%s: user CUDA copy not current at taskpool completion", phase);
    /* The copy's intrusive links must still form a singleton, off both device LRUs. */
    if( user_copy->super.list_next != &user_copy->super || user_copy->super.list_prev != &user_copy->super )
        parsec_fatal("%s: user CUDA copy is linked on a device list", phase);

    int gpu_value, host_value = *(int *)parsec_data_get_ptr(data, 0);
    CHECK_CUDA(cudaMemcpy(&gpu_value, user_buffer, sizeof(int), cudaMemcpyDeviceToHost));
    if( host_value == expected && gpu_value == expected ) return 0;
    fprintf(stderr, "%s: host %d, user CUDA allocation %d, expected %d\n",
            phase, host_value, gpu_value, expected);
    return 1;
}

static int flush_and_check(parsec_taskpool_t *taskpool, parsec_dtd_tile_t *tile,
                           parsec_data_t *data, int expected, const char *phase)
{
    parsec_dtd_data_flush(taskpool, tile);
    int status = parsec_taskpool_wait(taskpool);
    PARSEC_CHECK_ERROR(status, "parsec_taskpool_wait");
    if( NULL == data ) return 0;  /* Only the owner has the permanent copies. */
    int errors = 0;
    for( unsigned int i = 1; i < parsec_nb_devices; ++i )
        if( NULL != allocations[i].copy ) errors += check_copy(data, i, expected, phase);
    return errors;
}

int main(int argc, char **argv)
{
    parsec_context_t *context;
    int rank, world, arena, errors = 0;
    int status = parsec_tests_context_init(-1, PARSEC_TEST_THREAD_SERIALIZED, &argc, &argv,
                                           &context, &rank, &world);
    PARSEC_CHECK_ERROR(status, "parsec_tests_context_init");

    parsec_device_module_t *device = NULL;
    for( unsigned int i = 0; i < parsec_nb_devices; ++i ) {
        if( PARSEC_DEV_CUDA == parsec_mca_device_get(i)->type ) {
            device = parsec_mca_device_get(i);
            break;
        }
    }
    int has_device = (NULL != device), ranks_with_device;
    status = parsec_tests_allreduce(context, &has_device, &ranks_with_device, 1,
                                   parsec_datatype_int_t, PARSEC_TESTS_REDUCE_SUM);
    PARSEC_CHECK_ERROR(status, "parsec_tests_allreduce");
    if( ranks_with_device != world ) {
        status = parsec_tests_context_fini(&context);
        PARSEC_CHECK_ERROR(status, "parsec_tests_context_fini");
        return -PARSEC_ERR_DEVICE;
    }

    parsec_matrix_block_cyclic_t matrix;
    parsec_matrix_block_cyclic_init(&matrix, PARSEC_MATRIX_INTEGER, PARSEC_MATRIX_TILE, rank,
                                    1, 1, world, 1, 0, 0, world, 1, world, 1, 1, 1, 0, 0);
    parsec_data_collection_t *collection = &matrix.super.super;
    matrix.mat = parsec_data_allocate(sizeof(int));
    status = parsec_data_collection_register_memory(collection, sizeof(int), PARSEC_DEVICES_ALL);
    PARSEC_CHECK_ERROR(status, "parsec_data_collection_register_memory");
    parsec_data_collection_set_key(collection, "A");
    parsec_dtd_data_collection_init(collection);
    parsec_arena_datatype_t *datatype = parsec_matrix_adt_new_rect(parsec_datatype_int32_t, 1, 1, 1);
    parsec_dtd_attach_arena_datatype(context, datatype, &arena);

    parsec_data_key_t key = collection->data_key(collection, 0, 0);
    parsec_data_t *data = NULL;
    int gpu_index = device->device_index;
    if( 0 == rank ) {
        data = collection->data_of_key(collection, key);
        *(int *)matrix.mat = 10;
        allocations = calloc(parsec_nb_devices, sizeof(*allocations));
        for( unsigned int i = 1; i < parsec_nb_devices; ++i ) {
            parsec_device_module_t *gpu = parsec_mca_device_get(i);
            if( PARSEC_DEV_CUDA != gpu->type ) continue;
            CHECK_CUDA(cudaSetDevice(((parsec_device_cuda_module_t *)gpu)->cuda_index));
            CHECK_CUDA(cudaMalloc(&allocations[i].buffer, sizeof(int)));
            allocations[i].copy = parsec_data_copy_new(data, i, collection->default_dtt, 0);
            if( NULL == allocations[i].copy ) parsec_fatal("Could not attach the user CUDA copy");
            allocations[i].copy->device_private = allocations[i].buffer;
        }
    }

    parsec_taskpool_t *taskpool = parsec_dtd_taskpool_new();
    status = parsec_context_add_taskpool(context, taskpool);
    PARSEC_CHECK_ERROR(status, "parsec_context_add_taskpool");
    status = parsec_context_start(context);
    PARSEC_CHECK_ERROR(status, "parsec_context_start");

    int writer = 0;
    parsec_dtd_tile_t *tile = parsec_dtd_tile_of(collection, key);
    parsec_dtd_insert_task(taskpool, cpu_increment, 0, PARSEC_DEV_CPU, "cpu_increment",
                           sizeof(int), &writer, PARSEC_VALUE | PARSEC_AFFINITY,
                           PASSED_BY_REF, tile, PARSEC_INOUT | arena,
                           PARSEC_DTD_ARG_END);
    errors += flush_and_check(taskpool, tile, data, 11, "CPU writer");

    /* Neither of these flushes has a predecessor in the DTD graph. */
    if( 0 == rank ) {
        *(int *)matrix.mat = 12;
        status = parsec_data_mark_modified(data, 0);
        PARSEC_CHECK_ERROR(status, "parsec_data_mark_modified(host)");
    }
    tile = parsec_dtd_tile_of(collection, key);
    errors += flush_and_check(taskpool, tile, data, 12, "host edit alone");
    if( 0 == rank ) {
        write_user_allocation(gpu_index, 13);
        status = parsec_data_mark_modified(data, gpu_index);
        PARSEC_CHECK_ERROR(status, "parsec_data_mark_modified(CUDA)");
    }
    tile = parsec_dtd_tile_of(collection, key);
    errors += flush_and_check(taskpool, tile, data, 13, "CUDA edit alone");

    /* The GPU must stage in 20, not reuse the 13 in the user allocation. */
    if( 0 == rank ) {
        *(int *)matrix.mat = 20;
        status = parsec_data_mark_modified(data, 0);
        PARSEC_CHECK_ERROR(status, "parsec_data_mark_modified(host)");
    }
    parsec_task_class_t *increment = parsec_dtd_create_task_class(taskpool, "cuda_increment",
            PASSED_BY_REF, PARSEC_INOUT | arena | PARSEC_AFFINITY, PARSEC_DTD_ARG_END);
    status = parsec_dtd_task_class_add_chore(taskpool, increment, PARSEC_DEV_CUDA, cuda_increment);
    PARSEC_CHECK_ERROR(status, "parsec_dtd_task_class_add_chore");
    tile = parsec_dtd_tile_of(collection, key);
    parsec_dtd_insert_task_with_task_class(taskpool, increment, 0, PARSEC_DEV_CUDA,
                                          PARSEC_DTD_EMPTY_FLAG, tile, PARSEC_DTD_ARG_END);
    errors += flush_and_check(taskpool, tile, data, 21, "CUDA writer after host edit");

    if( 0 == rank ) {
        write_user_allocation(gpu_index, 30);
        status = parsec_data_mark_modified(data, gpu_index);
        PARSEC_CHECK_ERROR(status, "parsec_data_mark_modified(CUDA)");
    }
    tile = parsec_dtd_tile_of(collection, key);
    parsec_dtd_insert_task(taskpool, cpu_read, 0, PARSEC_DEV_CPU, "cpu_read",
                           PASSED_BY_REF, tile, PARSEC_INPUT | arena | PARSEC_AFFINITY,
                           PARSEC_DTD_ARG_END);
    errors += flush_and_check(taskpool, tile, data, 30, "CPU reader after CUDA edit");
    if( 0 == rank && 30 != cpu_observed ) {
        fprintf(stderr, "CPU reader saw %d instead of 30\n", cpu_observed);
        ++errors;
    }

    /* The second GPU stages the first GPU's 40 in, declines, and falls back to
     * the CPU. The host still has 30: the CPU must wait for the 40 to come back. */
    unsigned int fallback_gpu = 0;
    if( 0 == rank ) {
        for( unsigned int i = gpu_index + 1; i < parsec_nb_devices && 0 == fallback_gpu; ++i )
            if( NULL != allocations[i].copy ) fallback_gpu = i;
    }
    int two_gpus_on_owner = (0 != fallback_gpu), run_fallback;
    status = parsec_tests_allreduce(context, &two_gpus_on_owner, &run_fallback, 1,
                                   parsec_datatype_int_t, PARSEC_TESTS_REDUCE_SUM);
    PARSEC_CHECK_ERROR(status, "parsec_tests_allreduce");
    parsec_task_class_t *declining = NULL;
    if( run_fallback ) {
        if( 0 == rank ) {
            write_user_allocation(gpu_index, 40);
            status = parsec_data_mark_modified(data, gpu_index);
            PARSEC_CHECK_ERROR(status, "parsec_data_mark_modified(CUDA)");
            data->preferred_device = fallback_gpu;
        }
        declining = parsec_dtd_create_task_class(taskpool, "declining_increment",
                PASSED_BY_REF, PARSEC_INOUT | arena | PARSEC_AFFINITY, PARSEC_DTD_ARG_END);
        status = parsec_dtd_task_class_add_chore(taskpool, declining, PARSEC_DEV_CUDA, cuda_decline);
        PARSEC_CHECK_ERROR(status, "parsec_dtd_task_class_add_chore(CUDA)");
        status = parsec_dtd_task_class_add_chore(taskpool, declining, PARSEC_DEV_CPU, cpu_fallback_increment);
        PARSEC_CHECK_ERROR(status, "parsec_dtd_task_class_add_chore(CPU)");
        tile = parsec_dtd_tile_of(collection, key);
        parsec_dtd_insert_task_with_task_class(taskpool, declining, 0, PARSEC_DEV_ALL,
                                              PARSEC_DTD_EMPTY_FLAG, tile, PARSEC_DTD_ARG_END);
        errors += flush_and_check(taskpool, tile, data, 41, "CPU fallback after declined GPU");
        if( 0 == rank ) {
            data->preferred_device = -1;
            if( 1 != fallback_runs ) {
                fprintf(stderr, "CPU fallback ran %d times instead of once\n", fallback_runs);
                ++errors;
            }
        }
    }

    if( world > 1 ) {
        writer = world - 1;
        tile = parsec_dtd_tile_of(collection, key);
        parsec_dtd_insert_task(taskpool, cpu_increment, 0, PARSEC_DEV_CPU, "cpu_increment",
                               sizeof(int), &writer, PARSEC_VALUE | PARSEC_AFFINITY,
                               PASSED_BY_REF, tile, PARSEC_INOUT | arena,
                               PARSEC_DTD_ARG_END);
        errors += flush_and_check(taskpool, tile, data, run_fallback ? 42 : 31, "remote CPU writer");
    }

    status = parsec_context_wait(context);
    PARSEC_CHECK_ERROR(status, "parsec_context_wait");
    parsec_dtd_task_class_release(taskpool, increment);
    if( NULL != declining ) parsec_dtd_task_class_release(taskpool, declining);
    parsec_taskpool_free(taskpool);
    parsec_dtd_data_collection_fini(collection);
    if( 0 == rank ) {
        for( unsigned int i = 1; i < parsec_nb_devices; ++i ) {
            if( NULL == allocations[i].copy ) continue;
            status = parsec_data_copy_detach(data, allocations[i].copy, i);
            PARSEC_CHECK_ERROR(status, "parsec_data_copy_detach");
            parsec_data_copy_release(allocations[i].copy);
            CHECK_CUDA(cudaFree(allocations[i].buffer));
        }
        free(allocations);
    }
    status = parsec_data_collection_unregister_memory(collection, PARSEC_DEVICES_ALL);
    PARSEC_CHECK_ERROR(status, "parsec_data_collection_unregister_memory");
    parsec_data_free(matrix.mat);
    parsec_tiled_matrix_destroy(&matrix.super);
    parsec_dtd_free_arena_datatype(context, arena);
    status = parsec_tests_context_fini(&context);
    PARSEC_CHECK_ERROR(status, "parsec_tests_context_fini");
    return errors ? EXIT_FAILURE : EXIT_SUCCESS;
}
