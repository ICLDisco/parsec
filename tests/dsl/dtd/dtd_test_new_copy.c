/*
 * Copyright (c) 2026      NVIDIA Corporation.  All rights reserved.
 */

/**
 * The DTD counterpart of dsl/ptg/ptgpp/new_copy and runtime/cuda/new_staging.
 *
 * A tile made by parsec_dtd_tile_new() has no memory until the first task
 * writes it: the runtime then allocates a copy for it, from the arena of the
 * flow. Here the tiles are written by tasks that run on the CPU or on a GPU,
 * one of them from the content of another new tile, and read on another
 * process than the one that wrote them, so that the buffers also travel as
 * receive buffers. A tile goes away once it is flushed, unless its user keeps
 * it with parsec_dtd_tile_retain(): that memory must go back to its arena
 * with the tile, and what the device holds for it must go away too. The first
 * tile of every round is kept by rank 0, which checks that it survives its
 * flush, then lets it go.
 *
 * The arena of the tiles counts the chunks it hands out and takes back: after
 * each round, whatever the tasks have written must have been returned. The
 * drain of the devices at the end warns about every buffer a device still
 * holds ("still OWNS"), which the registration of the test turns into a
 * failure.
 */

/* parsec things */
#include "parsec/runtime.h"

/* system and io */
#include <stdlib.h>
#include <stdio.h>
#include <string.h>

#include "tests/tests_data.h"
#include "tests/tests_runtime.h"
#include "parsec/interfaces/dtd/insert_function_internal.h"
#include "parsec/utils/debug.h"
#include "parsec/arena.h"
#include "parsec/sys/atomic.h"

#define NB_ELEMENTS    8
#define DERIVE_SCALE  (-2)

static int TILE_FULL;
static int32_t nb_errors = 0;
static int32_t nb_checked = 0;       /* pairs of tiles read in this process */
static int32_t nb_live_chunks = 0;   /* chunks taken from the arena and not yet returned */
static int verbose = 0;

#if defined(PARSEC_HAVE_DEV_CUDA_SUPPORT) && defined(PARSEC_HAVE_CU_COMPILER)
extern void dtd_test_new_copy_fill(int *dev_data, int nb, int scale, void *stream);
extern void dtd_test_new_copy_derive(const int *dev_src, int *dev_dst, int nb, int scale, void *stream);
#endif

/* The memory of the tiles comes from the arena, which calls these */
static void *counting_malloc(size_t size)
{
    void *ptr = parsec_data_allocate(size);
    if( NULL != ptr )
        (void)parsec_atomic_fetch_inc_int32(&nb_live_chunks);
    return ptr;
}

static void counting_free(void *ptr)
{
    (void)parsec_atomic_fetch_dec_int32(&nb_live_chunks);
    parsec_data_free(ptr);
}

/* A new tile that a task writes: data[i] = scale * i */
static int cpu_fill(parsec_execution_stream_t *es, parsec_task_t *this_task,
                    parsec_body_args_t *args)
{
    int rank, nb, scale;
    int *data;
    (void)es; (void)args;
    parsec_dtd_unpack_args(this_task, &rank, &data, &nb, &scale);

    if( verbose )
        fprintf(stderr, "cpu_fill: on CPU of MPI rank %d\n", this_task->taskpool->context->my_rank);
    for( int i = 0; i < nb; i++ )
        data[i] = scale * i;
    return PARSEC_HOOK_RETURN_DONE;
}

/* A new tile that a task writes from the content of another one */
static int cpu_derive(parsec_execution_stream_t *es, parsec_task_t *this_task,
                      parsec_body_args_t *args)
{
    int rank, nb, scale;
    int *src, *dst;
    (void)es; (void)args;
    parsec_dtd_unpack_args(this_task, &rank, &src, &dst, &nb, &scale);

    if( verbose )
        fprintf(stderr, "cpu_derive: on CPU of MPI rank %d\n", this_task->taskpool->context->my_rank);
    for( int i = 0; i < nb; i++ )
        dst[i] = scale * src[i];
    return PARSEC_HOOK_RETURN_DONE;
}

#if defined(PARSEC_HAVE_DEV_CUDA_SUPPORT) && defined(PARSEC_HAVE_CU_COMPILER)
static int cuda_fill(parsec_execution_stream_t *es, parsec_task_t *this_task,
                     parsec_body_args_t *args)
{
    parsec_device_gpu_module_t *gpu_device = args->gpu.device;
    parsec_gpu_exec_stream_t *gpu_stream = args->gpu.stream;
    (void)es;
    parsec_cuda_exec_stream_t *cuda_stream = (parsec_cuda_exec_stream_t*)gpu_stream;
    int rank, nb, scale;
    int *dev_data;
    (void)gpu_device;
    parsec_dtd_unpack_args(this_task, &rank, &dev_data, &nb, &scale);

    if( verbose )
        fprintf(stderr, "cuda_fill: on GPU %s of MPI rank %d\n", gpu_device->super.name,
                this_task->taskpool->context->my_rank);
    dtd_test_new_copy_fill(dev_data, nb, scale, cuda_stream->cuda_stream);
    return PARSEC_HOOK_RETURN_DONE;
}

static int cuda_derive(parsec_execution_stream_t *es, parsec_task_t *this_task,
                       parsec_body_args_t *args)
{
    parsec_device_gpu_module_t *gpu_device = args->gpu.device;
    parsec_gpu_exec_stream_t *gpu_stream = args->gpu.stream;
    (void)es;
    parsec_cuda_exec_stream_t *cuda_stream = (parsec_cuda_exec_stream_t*)gpu_stream;
    int rank, nb, scale;
    int *dev_src, *dev_dst;
    (void)gpu_device;
    parsec_dtd_unpack_args(this_task, &rank, &dev_src, &dev_dst, &nb, &scale);

    if( verbose )
        fprintf(stderr, "cuda_derive: on GPU %s of MPI rank %d\n", gpu_device->super.name,
                this_task->taskpool->context->my_rank);
    dtd_test_new_copy_derive(dev_src, dev_dst, nb, scale, cuda_stream->cuda_stream);
    return PARSEC_HOOK_RETURN_DONE;
}
#endif

/* Reads both tiles, on a process that did not write them */
static int cpu_check(parsec_execution_stream_t *es, parsec_task_t *this_task,
                     parsec_body_args_t *args)
{
    int rank, nb, idx;
    int *written, *derived;
    (void)es; (void)args;
    parsec_dtd_unpack_args(this_task, &rank, &written, &derived, &nb, &idx);

    (void)parsec_atomic_fetch_inc_int32(&nb_checked);
    for( int i = 0; i < nb; i++ ) {
        if( (i != written[i]) || (DERIVE_SCALE * i != derived[i]) ) {
            fprintf(stderr, "cpu_check(%d) on rank %d: at index %d read %d and %d instead of %d and %d\n",
                    idx, this_task->taskpool->context->my_rank, i, written[i], derived[i],
                    i, DERIVE_SCALE * i);
            (void)parsec_atomic_fetch_inc_int32(&nb_errors);
            break;
        }
    }
    return PARSEC_HOOK_RETURN_DONE;
}

/* Remove a flag from the command line, and tell whether it was there */
static int consume_flag(int *argc, char **argv, const char *flag)
{
    for( int i = 1; i < *argc; i++ ) {
        if( 0 != strcmp(argv[i], flag) ) continue;
        for( int j = i; j < *argc; j++ ) argv[j] = argv[j+1];
        (*argc)--;
        return 1;
    }
    return 0;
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
    parsec_context_t *parsec;
    parsec_arena_datatype_t *adt;
    int rank, world, rc, nb_gpus = 0;
    int nb = NB_ELEMENTS;

    int require_gpu = consume_flag(&argc, argv, "--require-gpu");
    int gpu_writer = consume_flag(&argc, argv, "--gpu-writer");
    int nb_rounds = consume_value(&argc, argv, "--rounds", 3);
    int tiles_per_process = consume_value(&argc, argv, "--tiles", 16);
    verbose = consume_flag(&argc, argv, "--verbose");

    rc = parsec_tests_context_init(-1, PARSEC_TEST_THREAD_MULTIPLE,
                                   &argc, &argv, &parsec, &rank, &world);
    PARSEC_CHECK_ERROR(rc, "parsec_tests_context_init");

#if defined(PARSEC_HAVE_DEV_CUDA_SUPPORT) && defined(PARSEC_HAVE_CU_COMPILER)
    for( unsigned int i = 0; i < parsec_nb_devices; i++ ) {
        if( parsec_mca_device_get(i)->type & PARSEC_DEV_CUDA )
            nb_gpus++;
    }
#endif
    if( 0 == nb_gpus && require_gpu ) {
        /* This test is also registered as a CPU-only case, so running without a
         * device is legitimate. Only report a skip when the caller asked for an
         * accelerator (see SKIP_RETURN_CODE in tests/CMakeLists.txt). */
        parsec_warning("This run requires an accelerator but none is present");
        rc = parsec_tests_context_fini(&parsec);
        PARSEC_CHECK_ERROR(rc, "parsec_tests_context_fini");
        return -PARSEC_ERR_DEVICE;
    }
    int on_gpu = gpu_writer && (nb_gpus > 0);

    /* Every chunk of the arena is counted when it is taken and when it is
     * given back, and none is kept for later in between. */
    adt = parsec_matrix_adt_new_rect(parsec_datatype_int32_t, nb, 1, nb);
    adt->arena->data_malloc = counting_malloc;
    adt->arena->data_free = counting_free;
    adt->arena->max_released = 0;
    parsec_dtd_attach_arena_datatype(parsec, adt, &TILE_FULL);

    rc = parsec_context_start(parsec);
    PARSEC_CHECK_ERROR(rc, "parsec_context_start");

    int tiles = tiles_per_process * world;
    parsec_dtd_tile_t **written = (parsec_dtd_tile_t**)calloc(tiles, sizeof(parsec_dtd_tile_t*));
    parsec_dtd_tile_t **derived = (parsec_dtd_tile_t**)calloc(tiles, sizeof(parsec_dtd_tile_t*));
    /* Chunks found missing in the rounds before: a round counts only its own */
    int32_t missing = 0;

    for( int round = 0; round < nb_rounds; round++ ) {
        parsec_taskpool_t *dtd_tp = parsec_dtd_taskpool_new();
        rc = parsec_context_add_taskpool(parsec, dtd_tp);
        PARSEC_CHECK_ERROR(rc, "parsec_context_add_taskpool");

        parsec_task_class_t *fill_tc = parsec_dtd_create_task_class(dtd_tp, "fill",
                                           sizeof(int), PARSEC_VALUE,
                                           PASSED_BY_REF, PARSEC_OUTPUT | TILE_FULL,
                                           sizeof(int), PARSEC_VALUE | PARSEC_PROFILE_INFO, "nb",
                                           sizeof(int), PARSEC_VALUE,
                                           PARSEC_DTD_ARG_END);
        parsec_task_class_t *derive_tc = parsec_dtd_create_task_class(dtd_tp, "derive",
                                           sizeof(int), PARSEC_VALUE,
                                           PASSED_BY_REF, PARSEC_INPUT | TILE_FULL,
                                           PASSED_BY_REF, PARSEC_OUTPUT | TILE_FULL,
                                           sizeof(int), PARSEC_VALUE | PARSEC_PROFILE_INFO, "nb",
                                           sizeof(int), PARSEC_VALUE,
                                           PARSEC_DTD_ARG_END);
        parsec_task_class_t *check_tc = parsec_dtd_create_task_class(dtd_tp, "check",
                                           sizeof(int), PARSEC_VALUE,
                                           PASSED_BY_REF, PARSEC_INPUT | TILE_FULL,
                                           PASSED_BY_REF, PARSEC_INPUT | TILE_FULL,
                                           sizeof(int), PARSEC_VALUE | PARSEC_PROFILE_INFO, "nb",
                                           sizeof(int), PARSEC_VALUE | PARSEC_PROFILE_INFO, "idx",
                                           PARSEC_DTD_ARG_END);
#if defined(PARSEC_HAVE_DEV_CUDA_SUPPORT) && defined(PARSEC_HAVE_CU_COMPILER)
        parsec_dtd_task_class_add_chore(dtd_tp, fill_tc, PARSEC_DEV_CUDA, cuda_fill);
        parsec_dtd_task_class_add_chore(dtd_tp, derive_tc, PARSEC_DEV_CUDA, cuda_derive);
#endif
        parsec_dtd_task_class_add_chore(dtd_tp, fill_tc, PARSEC_DEV_CPU, cpu_fill);
        parsec_dtd_task_class_add_chore(dtd_tp, derive_tc, PARSEC_DEV_CPU, cpu_derive);
        parsec_dtd_task_class_add_chore(dtd_tp, check_tc, PARSEC_DEV_CPU, cpu_check);

        int fill_scale = 1, derive_scale = DERIVE_SCALE;
        /* The check runs on the CPU, so the GPU tasks push their output out */
        int pushout = on_gpu ? PARSEC_PUSHOUT : PARSEC_DTD_EMPTY_FLAG;

        for( int t = 0; t < tiles; t++ ) {
            int owner = t % world;                /* where the tiles are written */
            int reader = (owner + 1) % world;     /* and where they are read */
            int idx = round * tiles + t;

            written[t] = parsec_dtd_tile_new(dtd_tp, owner);
            derived[t] = parsec_dtd_tile_new(dtd_tp, owner);

            parsec_dtd_insert_task_with_task_class(dtd_tp, fill_tc, 0,
                                                   on_gpu ? PARSEC_DEV_CUDA : PARSEC_DEV_CPU,
                                                   PARSEC_AFFINITY, &owner,
                                                   pushout, written[t],
                                                   PARSEC_DTD_EMPTY_FLAG, &nb,
                                                   PARSEC_DTD_EMPTY_FLAG, &fill_scale,
                                                   PARSEC_DTD_ARG_END);
            parsec_dtd_insert_task_with_task_class(dtd_tp, derive_tc, 0,
                                                   on_gpu ? PARSEC_DEV_CUDA : PARSEC_DEV_CPU,
                                                   PARSEC_AFFINITY, &owner,
                                                   PARSEC_DTD_EMPTY_FLAG, written[t],
                                                   pushout, derived[t],
                                                   PARSEC_DTD_EMPTY_FLAG, &nb,
                                                   PARSEC_DTD_EMPTY_FLAG, &derive_scale,
                                                   PARSEC_DTD_ARG_END);
            parsec_dtd_insert_task_with_task_class(dtd_tp, check_tc, 0, PARSEC_DEV_CPU,
                                                   PARSEC_AFFINITY, &reader,
                                                   PARSEC_DTD_EMPTY_FLAG, written[t],
                                                   PARSEC_DTD_EMPTY_FLAG, derived[t],
                                                   PARSEC_DTD_EMPTY_FLAG, &nb,
                                                   PARSEC_DTD_EMPTY_FLAG, &idx,
                                                   PARSEC_DTD_ARG_END);
        }

        /* Rank 0 keeps the first tile past its flush */
        if( 0 == rank )
            parsec_dtd_tile_retain(written[0]);

        for( int t = 0; t < tiles; t++ ) {
            parsec_dtd_data_flush(dtd_tp, written[t]);
            parsec_dtd_data_flush(dtd_tp, derived[t]);
        }
        rc = parsec_taskpool_wait(dtd_tp);
        PARSEC_CHECK_ERROR(rc, "parsec_taskpool_wait");

        /* The tiles went away with their flush, but the one that was kept: it
         * still has its content, and the memory of nothing else. */
        if( 0 == rank ) {
            int *kept = (int*)parsec_data_copy_get_ptr(written[0]->data_copy);
            int32_t held = nb_live_chunks - missing;
            if( held < 1 ) {
                /* Reported missing in an earlier round, and returned since */
                fprintf(stderr, "Rank 0, round %d: %d chunks found missing before came back late\n",
                        round, (int)(1 - held));
                missing = nb_live_chunks - 1;
            } else if( 1 != held ) {
                fprintf(stderr, "Rank 0, round %d: %d chunks are held while the kept tile is the only one left\n",
                        round, (int)held);
                (void)parsec_atomic_fetch_inc_int32(&nb_errors);
            }
            for( int i = 0; i < nb; i++ ) {
                if( i != kept[i] ) {
                    fprintf(stderr, "Rank 0, round %d: the kept tile holds %d at index %d instead of %d\n",
                            round, kept[i], i, i);
                    (void)parsec_atomic_fetch_inc_int32(&nb_errors);
                    break;
                }
            }
            parsec_dtd_tile_release(written[0]);
        }

        parsec_dtd_task_class_release(dtd_tp, fill_tc);
        parsec_dtd_task_class_release(dtd_tp, derive_tc);
        parsec_dtd_task_class_release(dtd_tp, check_tc);
        parsec_taskpool_free(dtd_tp);

        /* Every tile of the round is gone: so is the memory the tasks wrote into.
         * Go on with the next round all the same: the other processes take part
         * in it, and one that left the loop alone would leave them waiting for
         * it in parsec_taskpool_wait() forever. */
        int32_t lost = nb_live_chunks - missing;
        if( lost < 0 ) {
            /* Reported missing in an earlier round, and returned since */
            fprintf(stderr, "Rank %d, round %d: %d chunks found missing before came back late\n",
                    rank, round, (int)-lost);
        } else if( 0 != lost ) {
            fprintf(stderr, "Rank %d, round %d: %d chunks of the new tiles were never returned to their arena\n",
                    rank, round, (int)lost);
            (void)parsec_atomic_fetch_inc_int32(&nb_errors);
        }
        missing = nb_live_chunks;
    }
    free(written);
    free(derived);

    rc = parsec_context_wait(parsec);
    PARSEC_CHECK_ERROR(rc, "parsec_context_wait");

    if( nb_checked != nb_rounds * tiles_per_process && 0 == nb_errors ) {
        fprintf(stderr, "Rank %d: %d tiles were read instead of %d\n", rank, (int)nb_checked,
                nb_rounds * tiles_per_process);
        nb_errors++;
    }
    if( 0 == nb_errors ) {
        printf("Rank %d: %d new tiles written %s and read, and their memory went back to its arena\n",
               rank, 2 * nb_rounds * tiles, on_gpu ? "on a GPU" : "on the CPU");
    }

    parsec_dtd_free_arena_datatype(parsec, TILE_FULL);

    rc = parsec_tests_context_fini(&parsec);
    PARSEC_CHECK_ERROR(rc, "parsec_tests_context_fini");

    return (nb_errors > 0) ? EXIT_FAILURE : EXIT_SUCCESS;
}
