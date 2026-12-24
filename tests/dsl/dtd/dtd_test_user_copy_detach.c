/*
 * Copyright (c) 2026      NVIDIA Corporation.  All rights reserved.
 */

/* An application attaches a fresh CUDA allocation to a tile, writes it on
 * the device, has a CPU task read it, and detaches and frees the allocation
 * as soon as the taskpool is idle. The CPU reader asks the device to write
 * the value back; once the host has it, nothing in the runtime may touch the
 * device copy any longer. Repeat so that the detach races with the end of
 * the write-back.
 *
 * The thread that asks for the write-back would manage an idle device itself,
 * and finish the write-back before going on. Tasks of another taskpool, which
 * nobody waits for in the loop, keep each device busy so that another thread
 * manages it. */
#include "parsec.h"
#include "parsec/data_internal.h"
#include "parsec/interfaces/dtd/insert_function.h"
#include "parsec/mca/device/cuda/device_cuda.h"
#include "tests/tests_data.h"
#include "tests/tests_runtime.h"

#include <stdio.h>
#include <stdlib.h>
#include <string.h>
#include <unistd.h>

#define CHECK_CUDA(call) PARSEC_CUDA_CHECK_ERROR(#call, (call), { parsec_fatal("CUDA operation failed"); })
#define BUSY_TASKS_PER_ITERATION 4

static int cpu_observed = -1;

static void CUDART_CB stall_stream(void *unused)
{
    (void)unused;
    usleep(200);
}

static int cuda_busy(parsec_execution_stream_t *es, parsec_task_t *this_task,
                     parsec_body_args_t *args)
{
    parsec_gpu_exec_stream_t *stream = args->gpu.stream;
    (void)es;
    CHECK_CUDA(cudaLaunchHostFunc(((parsec_cuda_exec_stream_t *)stream)->cuda_stream, stall_stream, NULL));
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

/* Remove a flag and its value from the command line, and return the value */
static int consume_value(int *argc, char **argv, const char *flag, int default_value)
{
    for( int i = 1; i < *argc - 1; i++ ) {
        if( 0 != strcmp(argv[i], flag) ) continue;
        int value = atoi(argv[i+1]);
        for( int j = i; j < *argc - 1; j++ ) argv[j] = argv[j+2];
        (*argc) -= 2;
        return value;
    }
    return default_value;
}

int main(int argc, char **argv)
{
    parsec_context_t *context;
    int rank, world, arena, errors = 0;
    int iterations = consume_value(&argc, argv, "--iterations", 500);
    int status = parsec_tests_context_init(-1, PARSEC_TEST_THREAD_SERIALIZED, &argc, &argv,
                                           &context, &rank, &world);
    PARSEC_CHECK_ERROR(status, "parsec_tests_context_init");
    if( 1 != world ) parsec_fatal("This test runs on a single process");

    int nb_gpus = 0;
    unsigned int *gpus = calloc(parsec_nb_devices, sizeof(*gpus));
    for( unsigned int i = 1; i < parsec_nb_devices; ++i )
        if( PARSEC_DEV_CUDA == parsec_mca_device_get(i)->type ) gpus[nb_gpus++] = i;
    if( 0 == nb_gpus ) {
        free(gpus);
        status = parsec_tests_context_fini(&context);
        PARSEC_CHECK_ERROR(status, "parsec_tests_context_fini");
        return -PARSEC_ERR_DEVICE;
    }

    parsec_matrix_block_cyclic_t matrix;
    parsec_matrix_block_cyclic_init(&matrix, PARSEC_MATRIX_INTEGER, PARSEC_MATRIX_TILE, rank,
                                    1, 1, 1, 1, 0, 0, 1, 1, 1, 1, 1, 1, 0, 0);
    parsec_data_collection_t *collection = &matrix.super.super;
    matrix.mat = parsec_data_allocate(sizeof(int));
    *(int *)matrix.mat = -1;
    status = parsec_data_collection_register_memory(collection, sizeof(int), PARSEC_DEVICES_ALL);
    PARSEC_CHECK_ERROR(status, "parsec_data_collection_register_memory");
    parsec_data_collection_set_key(collection, "A");
    parsec_dtd_data_collection_init(collection);
    parsec_arena_datatype_t *datatype = parsec_matrix_adt_new_rect(parsec_datatype_int32_t, 1, 1, 1);
    parsec_dtd_attach_arena_datatype(context, datatype, &arena);

    parsec_data_key_t key = collection->data_key(collection, 0, 0);
    parsec_data_t *data = collection->data_of_key(collection, key);

    /* One tile per device for the tasks that keep it busy */
    parsec_matrix_block_cyclic_t busy_matrix;
    parsec_matrix_block_cyclic_init(&busy_matrix, PARSEC_MATRIX_INTEGER, PARSEC_MATRIX_TILE, rank,
                                    1, 1, 1, nb_gpus, 0, 0, 1, nb_gpus, 1, 1, 1, 1, 0, 0);
    parsec_data_collection_t *busy_collection = &busy_matrix.super.super;
    busy_matrix.mat = parsec_data_allocate(nb_gpus * sizeof(int));
    status = parsec_data_collection_register_memory(busy_collection, nb_gpus * sizeof(int), PARSEC_DEVICES_ALL);
    PARSEC_CHECK_ERROR(status, "parsec_data_collection_register_memory");
    parsec_data_collection_set_key(busy_collection, "B");
    parsec_dtd_data_collection_init(busy_collection);
    for( int k = 0; k < nb_gpus; k++ )
        busy_collection->data_of(busy_collection, 0, k)->preferred_device = gpus[k];

    parsec_taskpool_t *taskpool = parsec_dtd_taskpool_new();
    parsec_taskpool_t *busy_taskpool = parsec_dtd_taskpool_new();
    status = parsec_context_add_taskpool(context, taskpool);
    PARSEC_CHECK_ERROR(status, "parsec_context_add_taskpool");
    status = parsec_context_add_taskpool(context, busy_taskpool);
    PARSEC_CHECK_ERROR(status, "parsec_context_add_taskpool");
    status = parsec_context_start(context);
    PARSEC_CHECK_ERROR(status, "parsec_context_start");
    parsec_task_class_t *busy = parsec_dtd_create_task_class(busy_taskpool, "cuda_busy",
            PASSED_BY_REF, PARSEC_INOUT | arena | PARSEC_AFFINITY, PARSEC_DTD_ARG_END);
    status = parsec_dtd_task_class_add_chore(busy_taskpool, busy, PARSEC_DEV_CUDA, cuda_busy);
    PARSEC_CHECK_ERROR(status, "parsec_dtd_task_class_add_chore");

    for( int iteration = 0; iteration < iterations && 0 == errors; iteration++ ) {
        unsigned int gpu_index = gpus[iteration % nb_gpus];
        parsec_device_module_t *gpu = parsec_mca_device_get(gpu_index);
        int expected = 1000 + iteration;
        void *buffer;

        parsec_dtd_tile_t *busy_tile = parsec_dtd_tile_of(busy_collection,
                busy_collection->data_key(busy_collection, 0, iteration % nb_gpus));
        for( int k = 0; k < BUSY_TASKS_PER_ITERATION; k++ )
            parsec_dtd_insert_task_with_task_class(busy_taskpool, busy, 0, PARSEC_DEV_CUDA,
                                                  PARSEC_DTD_EMPTY_FLAG, busy_tile, PARSEC_DTD_ARG_END);

        CHECK_CUDA(cudaSetDevice(((parsec_device_cuda_module_t *)gpu)->cuda_index));
        CHECK_CUDA(cudaMalloc(&buffer, sizeof(int)));
        CHECK_CUDA(cudaMemcpy(buffer, &expected, sizeof(int), cudaMemcpyHostToDevice));
        parsec_data_copy_t *user_copy = parsec_data_copy_new(data, gpu_index, collection->default_dtt, 0);
        if( NULL == user_copy ) parsec_fatal("Could not attach the user CUDA copy");
        user_copy->device_private = buffer;
        status = parsec_data_mark_modified(data, gpu_index);
        PARSEC_CHECK_ERROR(status, "parsec_data_mark_modified(CUDA)");

        parsec_dtd_tile_t *tile = parsec_dtd_tile_of(collection, key);
        parsec_dtd_insert_task(taskpool, cpu_read, 0, PARSEC_DEV_CPU, "cpu_read",
                               PASSED_BY_REF, tile, PARSEC_INPUT | arena | PARSEC_AFFINITY,
                               PARSEC_DTD_ARG_END);
        parsec_dtd_data_flush(taskpool, tile);
        status = parsec_taskpool_wait(taskpool);
        PARSEC_CHECK_ERROR(status, "parsec_taskpool_wait");

        status = parsec_data_copy_detach(data, user_copy, gpu_index);
        PARSEC_CHECK_ERROR(status, "parsec_data_copy_detach");
        parsec_data_copy_release(user_copy);
        CHECK_CUDA(cudaFree(buffer));

        int host_value = *(int *)matrix.mat;
        if( expected != cpu_observed || expected != host_value ) {
            fprintf(stderr, "iteration %d on device %u: CPU reader saw %d, host has %d, expected %d\n",
                    iteration, gpu_index, cpu_observed, host_value, expected);
            ++errors;
        }
    }

    parsec_dtd_data_flush_all(busy_taskpool, busy_collection);
    status = parsec_taskpool_wait(busy_taskpool);
    PARSEC_CHECK_ERROR(status, "parsec_taskpool_wait");
    status = parsec_context_wait(context);
    PARSEC_CHECK_ERROR(status, "parsec_context_wait");
    parsec_dtd_task_class_release(busy_taskpool, busy);
    parsec_taskpool_free(busy_taskpool);
    parsec_taskpool_free(taskpool);
    parsec_dtd_data_collection_fini(busy_collection);
    status = parsec_data_collection_unregister_memory(busy_collection, PARSEC_DEVICES_ALL);
    PARSEC_CHECK_ERROR(status, "parsec_data_collection_unregister_memory");
    parsec_data_free(busy_matrix.mat);
    parsec_tiled_matrix_destroy(&busy_matrix.super);
    parsec_dtd_data_collection_fini(collection);
    status = parsec_data_collection_unregister_memory(collection, PARSEC_DEVICES_ALL);
    PARSEC_CHECK_ERROR(status, "parsec_data_collection_unregister_memory");
    parsec_data_free(matrix.mat);
    parsec_tiled_matrix_destroy(&matrix.super);
    parsec_dtd_free_arena_datatype(context, arena);
    free(gpus);
    status = parsec_tests_context_fini(&context);
    PARSEC_CHECK_ERROR(status, "parsec_tests_context_fini");
    if( 0 == errors ) printf("TEST PASSED: %d detaches\n", iterations);
    return errors ? EXIT_FAILURE : EXIT_SUCCESS;
}
