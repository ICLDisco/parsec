/*
 * Copyright (c) 2026      The University of Tennessee and The University
 *                         of Tennessee Research Foundation.  All rights
 *                         reserved.
 */

/*
 * Several PTG taskpools working on the same tiles of one block-cyclic matrix,
 * all given to one context before a single parsec_context_wait():
 *
 *     M  am_map:   RW A <- descA(m, n) -> descA(m, n)          (CPU and CUDA)
 *     C  am_chain: K in-place updates per tile, read from and written back
 *                  to descA(m, n) by the first and last              (CPU)
 *     B  am_bcast: descA(m, n) read once, forwarded read only to J users,
 *                  some of them on other ranks                       (CPU)
 *     S  am_save:  RW A <- descA(m, n) -> descS(m, n), changed in place and
 *                  copied into a second matrix by the runtime after the
 *                  task is complete                                  (CPU)
 *     L  am_local: like M, over local-indexed definitions, with a second
 *                  flow on the same tile, a control flow, NEW and NULL (CPU)
 *
 * The sequence of taskpools (-s, "MCBM" by default) is meant to run in that
 * order on every tile. Without automatic merging (-o 0) nothing orders them,
 * and the bodies that see a tile out of order are counted as violations. With
 * it (-o 1, the default) there must be none, and every tile must end up with
 * the value the sequence gives it.
 *
 * With -c n, the first n taskpools are composed (parsec_compose()) into one
 * compound taskpool, given to the context before the others: its taskpools
 * come first all the same, though the context only sees each of them once
 * the one before it is complete.
 *
 * With -p, the main thread does not enter parsec_context_wait() before a task
 * has run: the other threads must start the taskpools without it.
 *
 * With -n, only the first taskpool is given to the context here: each one gives
 * it the next from a completion callback that never blocks, which the runtime
 * may call from its communication thread.
 */

#include "parsec/runtime.h"
#include "parsec/utils/debug.h"
#include "parsec/sys/atomic.h"
#include "parsec/data_dist/matrix/two_dim_rectangle_cyclic.h"
#include "parsec/mca/device/device.h"
#include "tests/tests_runtime.h"

#include "auto_merge_ops.h"
#include "am_map.h"
#include "am_chain.h"
#include "am_bcast.h"
#include "am_save.h"
#include "am_local.h"

#include <getopt.h>
#include <stdio.h>
#include <stdlib.h>
#include <string.h>
#include <sys/time.h>

static double am_wtime(void)
{
    struct timeval tv;
    gettimeofday(&tv, NULL);
    return (double)tv.tv_sec + 1e-6 * (double)tv.tv_usec;
}

static parsec_context_t *am_context = NULL;

/* Completion callback: data is the place of the next taskpool in a list that
 * ends with NULL */
static int am_add_next(parsec_taskpool_t *tp, void *data)
{
    parsec_taskpool_t *next = *(parsec_taskpool_t**)data;
    (void)tp;
    return (NULL == next) ? PARSEC_SUCCESS : parsec_context_add_taskpool(am_context, next);
}

static void usage(const char *name)
{
    fprintf(stderr,
            "Usage: %s [options] [-- parsec options]\n"
            "  -M mt    tiles per column (default 8)\n"
            "  -N nt    tiles per row (default 8)\n"
            "  -b nb    tile size, nb x nb integers (default 16)\n"
            "  -P p     rows of the process grid (default: number of ranks)\n"
            "  -s seq   taskpools to run, in order: M (map), C (chain), B (broadcast), S (save),\n"
            "           L (map over local-indexed definitions) (default MCBM)\n"
            "  -k K     tasks per tile of a chain (default 3)\n"
            "  -j J     users per tile of a broadcast (default 3)\n"
            "  -d us    delay of the slow bodies, in microseconds (default 2000)\n"
            "  -r R     run the sequence R times (default 1)\n"
            "  -o 0|1   automatic merging off or on (default 1)\n"
            "  -g 0|1   let the map run on GPUs (default 1)\n"
            "  -a       add the taskpools before starting the context (default: after)\n"
            "  -w       wait for each taskpool before adding the next (the barrier baseline)\n"
            "  -c n     compose the first n taskpools into one, added first (default 0: none)\n"
            "  -p       wait until a task has run before calling parsec_context_wait()\n"
            "           (needs two threads or more, and local tiles on every rank)\n"
            "  -n       each taskpool gives the next one to the context when it completes\n"
            "  -v       report the counts of automatic merging\n",
            name);
}

int main(int argc, char *argv[])
{
    parsec_context_t *parsec;
    parsec_matrix_block_cyclic_t dcA, dcS;
    parsec_arena_datatype_t adt;
    parsec_datatype_t dt;
    int rank = 0, world = 1, rc, ch;
    int mt = 8, nt = 8, nb = 16, P = -1, K = 3, J = 3, delay = 2000, repeat = 1;
    int merge = 1, use_gpu = 1, add_first = 0, barrier = 0, verbose = 0, nb_composed = 0;
    int watch = 0, stalled = 0, chained = 0;
    const char *seq = "MCBM";
    int32_t nb_viol = 0;

    while( -1 != (ch = getopt(argc, argv, "M:N:b:P:s:k:j:d:r:o:g:c:awpnvh")) ) {
        switch(ch) {
        case 'M': mt = atoi(optarg); break;
        case 'N': nt = atoi(optarg); break;
        case 'b': nb = atoi(optarg); break;
        case 'P': P = atoi(optarg); break;
        case 's': seq = optarg; break;
        case 'k': K = atoi(optarg); break;
        case 'j': J = atoi(optarg); break;
        case 'd': delay = atoi(optarg); break;
        case 'r': repeat = atoi(optarg); break;
        case 'o': merge = atoi(optarg); break;
        case 'g': use_gpu = atoi(optarg); break;
        case 'a': add_first = 1; break;
        case 'w': barrier = 1; break;
        case 'c': nb_composed = atoi(optarg); break;
        case 'p': watch = 1; break;
        case 'n': chained = 1; break;
        case 'v': verbose = 1; break;
        case 'h': default: usage(argv[0]); exit(1);
        }
    }
    for( int i = 1; i <= argc - optind; i++ ) argv[i] = argv[optind + i - 1];
    argc = argc - optind + 1;
    if( (mt < 1) || (nt < 1) || (nb < 1) || (K < 1) || (J < 1) || (repeat < 1) ||
        (nb_composed < 0) || (nb_composed > (int)strlen(seq) * repeat) || ((barrier || chained) && (nb_composed > 1)) || (barrier && (watch || chained)) ) {
        usage(argv[0]);
        exit(1);
    }
    for( const char *c = seq; '\0' != *c; c++ ) {
        if( (*c != 'M') && (*c != 'C') && (*c != 'B') && (*c != 'S') && (*c != 'L') ) {
            fprintf(stderr, "Unknown taskpool '%c' in -s %s\n", *c, seq);
            exit(1);
        }
    }

    if( verbose ) setenv("PARSEC_MCA_runtime_auto_merge_verbose", "1", 1);
    /* A CPU-only run has no business reserving device memory: several ranks
     * of it on one node would share, and exhaust, the same GPU */
    if( !use_gpu || !am_have_cuda_kernels ) {
        setenv("PARSEC_MCA_device_cuda_enabled", "0", 0);
        setenv("PARSEC_MCA_device_hip_enabled", "0", 0);
    }
    rc = parsec_tests_context_init(-1, PARSEC_TEST_THREAD_SERIALIZED,
                                   &argc, &argv, &parsec, &rank, &world);
    PARSEC_CHECK_ERROR(rc, "parsec_tests_context_init");

    rc = parsec_context_set_auto_merge(parsec, merge ? PARSEC_AUTO_MERGE_ON : PARSEC_AUTO_MERGE_OFF);
    PARSEC_CHECK_ERROR(rc, "parsec_context_set_auto_merge");

    int nb_gpus = 0;
    for( unsigned int i = 0; i < parsec_nb_devices; i++ ) {
        parsec_device_module_t *dev = parsec_mca_device_get(i);
        if( PARSEC_DEV_IS_GPU(dev->type) ) nb_gpus++;
    }
    /* Without kernels, a CUDA body must never be picked */
    if( !am_have_cuda_kernels ) use_gpu = 0;

    /* One column of ranks: the users of a broadcast live on other ranks */
    if( P < 1 ) P = world;
    if( world % P ) {
        if( 0 == rank ) fprintf(stderr, "-P %d does not divide %d ranks\n", P, world);
        parsec_tests_context_fini(&parsec);
        exit(1);
    }
    parsec_matrix_block_cyclic_init(&dcA, PARSEC_MATRIX_INTEGER, PARSEC_MATRIX_TILE,
                                    rank, nb, nb, mt * nb, nt * nb, 0, 0, mt * nb, nt * nb,
                                    P, world / P, 1, 1, 0, 0);
    size_t bytes = (size_t)dcA.super.nb_local_tiles * (size_t)dcA.super.bsiz *
                   (size_t)parsec_datadist_getsizeoftype(dcA.super.mtype);
    dcA.mat = parsec_data_allocate(bytes > 0 ? bytes : 1);
    parsec_data_collection_set_key((parsec_data_collection_t*)&dcA, "A");
    /* Where S saves the tiles of A */
    parsec_matrix_block_cyclic_init(&dcS, PARSEC_MATRIX_INTEGER, PARSEC_MATRIX_TILE,
                                    rank, nb, nb, mt * nb, nt * nb, 0, 0, mt * nb, nt * nb,
                                    P, world / P, 1, 1, 0, 0);
    dcS.mat = parsec_data_allocate(bytes > 0 ? bytes : 1);
    memset(dcS.mat, 0, bytes);
    parsec_data_collection_set_key((parsec_data_collection_t*)&dcS, "S");
    for( int m = 0; m < mt; m++ ) {
        for( int n = 0; n < nt; n++ ) {
            if( dcA.super.super.rank_of(&dcA.super.super, m, n) != (uint32_t)rank ) continue;
            parsec_data_t *data = dcA.super.super.data_of(&dcA.super.super, m, n);
            int *tile = (int*)parsec_data_copy_get_ptr(parsec_data_get_copy(data, 0));
            for( int i = 0; i < nb * nb; i++ ) tile[i] = (int)am_init_value(m, n, i);
        }
    }
    parsec_translate_matrix_type(PARSEC_MATRIX_INTEGER, &dt);
    PARSEC_OBJ_CONSTRUCT(&adt, parsec_arena_datatype_t);
    parsec_matrix_adt_define_rect(&adt, dt, nb, nb, nb);

    /* Build every taskpool, numbering the operations they apply in order */
    int nb_tp = (int)strlen(seq) * repeat;
    parsec_taskpool_t **tps = (parsec_taskpool_t**)calloc(nb_tp, sizeof(parsec_taskpool_t*));
    int nb_ops = 0, saved_ops = -1;  /* operations the last S saved, -1 without S */
    for( int t = 0; t < nb_tp; t++ ) {
        switch( seq[t % strlen(seq)] ) {
        case 'M': {
            parsec_am_map_taskpool_t *tp = parsec_am_map_new((parsec_tiled_matrix_t*)&dcA, nb_ops, delay, &nb_viol);
            tp->arenas_datatypes[PARSEC_am_map_DEFAULT_ADT_IDX] = adt;
            tps[t] = &tp->super;
            nb_ops += 1;
            break;
        }
        case 'C': {
            parsec_am_chain_taskpool_t *tp = parsec_am_chain_new((parsec_tiled_matrix_t*)&dcA, nb_ops, K, &nb_viol);
            tp->arenas_datatypes[PARSEC_am_chain_DEFAULT_ADT_IDX] = adt;
            tps[t] = &tp->super;
            nb_ops += K;
            break;
        }
        case 'B': {
            parsec_am_bcast_taskpool_t *tp = parsec_am_bcast_new((parsec_tiled_matrix_t*)&dcA, nb_ops, J, delay, &nb_viol);
            tp->arenas_datatypes[PARSEC_am_bcast_DEFAULT_ADT_IDX] = adt;
            tps[t] = &tp->super;
            break;
        }
        case 'S': {
            parsec_am_save_taskpool_t *tp = parsec_am_save_new((parsec_tiled_matrix_t*)&dcA, (parsec_tiled_matrix_t*)&dcS,
                                                               nb_ops, &nb_viol);
            tp->arenas_datatypes[PARSEC_am_save_DEFAULT_ADT_IDX] = adt;
            tps[t] = &tp->super;
            nb_ops += 1;
            saved_ops = nb_ops;
            break;
        }
        case 'L': {
            parsec_am_local_taskpool_t *tp = parsec_am_local_new((parsec_tiled_matrix_t*)&dcA, nb_ops, delay, &nb_viol);
            tp->arenas_datatypes[PARSEC_am_local_DEFAULT_ADT_IDX] = adt;
            tps[t] = &tp->super;
            nb_ops += 1;
            break;
        }
        }
        PARSEC_OBJ_RETAIN(adt.arena);
        if( !use_gpu ) parsec_mca_device_taskpool_restrict(tps[t], PARSEC_DEV_CPU);
    }

    /* The context is given the compound in place of the taskpools it holds */
    parsec_taskpool_t *compound = NULL;
    parsec_taskpool_t **added = (parsec_taskpool_t**)calloc(nb_tp + 1, sizeof(parsec_taskpool_t*));
    int nb_added = 0;
    if( nb_composed > 1 ) {
        compound = tps[0];
        for( int t = 1; t < nb_composed; t++ ) compound = parsec_compose(compound, tps[t]);
        added[nb_added++] = compound;
    }
    for( int t = (nb_composed > 1) ? nb_composed : 0; t < nb_tp; t++ ) added[nb_added++] = tps[t];
    if( chained ) {
        am_context = parsec;
        for( int t = 0; t < nb_added; t++ ) {
            rc = parsec_taskpool_set_complete_callback_ex(added[t], am_add_next, &added[t + 1],
                                                          PARSEC_TASKPOOL_CB_NONBLOCKING);
            PARSEC_CHECK_ERROR(rc, "parsec_taskpool_set_complete_callback_ex");
        }
        nb_added = 1;
    }

    parsec_tests_barrier(parsec);
    double start = am_wtime();
    if( barrier ) {
        /* One context_wait per taskpool: ordered, but nothing overlaps */
        for( int t = 0; t < nb_added; t++ ) {
            rc = parsec_context_add_taskpool(parsec, added[t]);
            PARSEC_CHECK_ERROR(rc, "parsec_context_add_taskpool");
            rc = parsec_context_start(parsec);
            PARSEC_CHECK_ERROR(rc, "parsec_context_start");
            rc = parsec_context_wait(parsec);
            PARSEC_CHECK_ERROR(rc, "parsec_context_wait");
        }
    } else {
        if( !add_first ) {
            rc = parsec_context_start(parsec);
            PARSEC_CHECK_ERROR(rc, "parsec_context_start");
        }
        for( int t = 0; t < nb_added; t++ ) {
            rc = parsec_context_add_taskpool(parsec, added[t]);
            PARSEC_CHECK_ERROR(rc, "parsec_context_add_taskpool");
        }
        if( add_first ) {
            rc = parsec_context_start(parsec);
            PARSEC_CHECK_ERROR(rc, "parsec_context_start");
        }
        if( watch ) {
            /* Far longer than any thread needs to start a task */
            double limit = am_wtime() + 20.0;
            while( (0 == parsec_atomic_fetch_add_int32(&am_nb_stages, 0)) && !stalled ) {
                am_delay(1000);
                stalled = (am_wtime() > limit);
            }
            if( stalled ) fprintf(stderr, "[%d] no task ran before the main thread waited\n", rank);
        }
        rc = parsec_context_wait(parsec);
        PARSEC_CHECK_ERROR(rc, "parsec_context_wait");
    }
    double elapsed = am_wtime() - start;

    /* Every tile must have gone through every operation, in order */
    int32_t nb_wrong = 0;
    for( int m = 0; m < mt; m++ ) {
        for( int n = 0; n < nt; n++ ) {
            if( dcA.super.super.rank_of(&dcA.super.super, m, n) != (uint32_t)rank ) continue;
            parsec_data_t *data = dcA.super.super.data_of(&dcA.super.super, m, n);
            const int *tile = (const int*)parsec_data_copy_get_ptr(parsec_data_get_copy(data, 0));
            if( am_check_tile(tile, nb * nb, m, n, nb_ops) ) {
                if( nb_wrong < 4 ) {
                    fprintf(stderr, "[%d] tile (%d, %d) holds %u, expected %u after %d operations\n",
                            rank, m, n, (uint32_t)tile[0], am_expected(m, n, 0, nb_ops), nb_ops);
                }
                nb_wrong++;
            }
            if( saved_ops < 0 ) continue;
            /* The copy S made must hold the tile as it was when S was done */
            data = dcS.super.super.data_of(&dcS.super.super, m, n);
            tile = (const int*)parsec_data_copy_get_ptr(parsec_data_get_copy(data, 0));
            if( am_check_tile(tile, nb * nb, m, n, saved_ops) ) {
                if( nb_wrong < 4 ) {
                    fprintf(stderr, "[%d] saved tile (%d, %d) holds %u, expected %u after %d operations\n",
                            rank, m, n, (uint32_t)tile[0], am_expected(m, n, 0, saved_ops), saved_ops);
                }
                nb_wrong++;
            }
        }
    }

    int32_t counts[3] = { nb_viol, nb_wrong, stalled };
    rc = parsec_tests_allreduce(parsec, NULL, counts, 3, parsec_datatype_int32_t, PARSEC_TESTS_REDUCE_SUM);
    PARSEC_CHECK_ERROR(rc, "parsec_tests_allreduce");
    if( 0 == rank ) {
        printf("auto_merge %s%s: sequence %s x%d (%d taskpools, %d composed, %d operations) on %dx%d tiles of %dx%d, "
               "%d rank(s), %d GPU(s) %s: %d violations, %d wrong tiles, %.3f s\n",
               merge ? "on" : "off", barrier ? " (one wait per taskpool)" : "",
               seq, repeat, nb_tp, (nb_composed > 1) ? nb_composed : 0, nb_ops, mt, nt, nb, nb, world,
               nb_gpus, use_gpu ? "used" : "unused", counts[0], counts[1], elapsed);
    }

    for( int t = 0; t < nb_tp; t++ ) parsec_taskpool_free(tps[t]);
    if( NULL != compound ) parsec_taskpool_free(compound);
    free(added);
    free(tps);
    parsec_data_free(dcA.mat);
    parsec_tiled_matrix_destroy((parsec_tiled_matrix_t*)&dcA);
    parsec_data_free(dcS.mat);
    parsec_tiled_matrix_destroy((parsec_tiled_matrix_t*)&dcS);
    for( int t = 0; t < nb_tp; t++ ) PARSEC_OBJ_RELEASE(adt.arena);
    parsec_matrix_arena_datatype_destruct_free_type(&adt);
    parsec_tests_context_fini(&parsec);

    /* Without merging, the violations are the point of the run, not a failure */
    if( merge && (counts[0] || counts[1]) ) return 1;
    return (0 != counts[2]);
}
