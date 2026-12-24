/*
 * Copyright (c) 2026      The University of Tennessee and The University
 *                         of Tennessee Research Foundation.  All rights
 *                         reserved.
 */

/*
 * The main thread inserts into two DTD taskpools in turn, A, B, A, B, ...
 * Each taskpool must still see its insertion window checked every window of
 * its own insertions, so the window of each must grow to
 * parsec_dtd_window_size. When a stream counted its insertions into all
 * taskpools together, A's insertions all fell between two checks after the
 * first one, and A's window stayed at 2 (A was never throttled).
 *
 *   dtd_test_insert_window_two_taskpools [-n pairs] [-w window] [-t threshold]
 */

#include "parsec/runtime.h"

#include <stdlib.h>
#include <stdio.h>
#include <string.h>

#include "tests/tests_runtime.h"
#include "parsec/interfaces/dtd/insert_function_internal.h"

static volatile int32_t ran[2] = { 0, 0 };

static int
count_task( parsec_execution_stream_t *es, parsec_task_exec_t *exec)
{
    parsec_task_t *this_task = exec->task;
    int which;
    (void)es;

    parsec_dtd_unpack_args(this_task, &which);
    (void)parsec_atomic_fetch_inc_int32(&ran[which]);
    return PARSEC_HOOK_RETURN_DONE;
}

int main(int argc, char **argv)
{
    parsec_context_t *parsec;
    parsec_taskpool_t *tp[2];
    int32_t window_of[2];
    int rank, world, rc, i, j, k, errors = 0;
    int nb_pairs = 4096, window = 64, threshold = 32;

    /* Take our options out of argv before parsec_init() parses it: its parser
     * stops at the first option it does not know, and would then ignore a
     * --mca given after ours. */
    for( i = j = 1; i < argc; i++ ) {
        if( i + 1 < argc ) {
            if(      0 == strcmp(argv[i], "-n") ) { nb_pairs  = atoi(argv[++i]); continue; }
            else if( 0 == strcmp(argv[i], "-w") ) { window    = atoi(argv[++i]); continue; }
            else if( 0 == strcmp(argv[i], "-t") ) { threshold = atoi(argv[++i]); continue; }
        }
        argv[j++] = argv[i];
    }
    argc = j;
    argv[argc] = NULL;

    rc = parsec_tests_context_init(-1, PARSEC_TEST_THREAD_SERIALIZED,
                                   &argc, &argv, &parsec, &rank, &world);
    PARSEC_CHECK_ERROR(rc, "parsec_tests_context_init");

    parsec_dtd_window_size = window;
    parsec_dtd_threshold_size = threshold;
    for( k = 0; k < 2; k++ ) {
        tp[k] = parsec_dtd_taskpool_new();
        rc = parsec_context_add_taskpool(parsec, tp[k]);
        PARSEC_CHECK_ERROR(rc, "parsec_context_add_taskpool");
    }
    rc = parsec_context_start(parsec);
    PARSEC_CHECK_ERROR(rc, "parsec_context_start");

    for( i = 0; i < nb_pairs; i++ ) {
        for( k = 0; k < 2; k++ ) {
            parsec_dtd_insert_task(tp[k], count_task, 0, PARSEC_DEV_CPU, "count",
                                   sizeof(int), &k, PARSEC_VALUE,
                                   PARSEC_DTD_ARG_END);
        }
    }
    for( k = 0; k < 2; k++ )
        window_of[k] = ((parsec_dtd_taskpool_t *)tp[k])->task_window_size;

    for( k = 0; k < 2; k++ ) {
        rc = parsec_taskpool_wait(tp[k]);
        PARSEC_CHECK_ERROR(rc, "parsec_taskpool_wait");
    }
    rc = parsec_context_wait(parsec);
    PARSEC_CHECK_ERROR(rc, "parsec_context_wait");

    for( k = 0; k < 2; k++ ) {
        if( window_of[k] < window ) {
            fprintf(stderr, "taskpool %c: insertion window %d after %d insertions, expected %d\n",
                    'A' + k, (int)window_of[k], nb_pairs, window);
            errors++;
        }
        if( ran[k] != nb_pairs ) {
            fprintf(stderr, "taskpool %c: %d tasks ran, expected %d\n", 'A' + k, (int)ran[k], nb_pairs);
            errors++;
        }
        parsec_taskpool_free(tp[k]);
    }
    if( 0 == errors )
        printf("insert_window_two_taskpools: %d pairs, both windows reached %d: passed\n",
               nb_pairs, window);

    parsec_tests_context_fini(&parsec);
    return 0 == errors ? EXIT_SUCCESS : EXIT_FAILURE;
}
