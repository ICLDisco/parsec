/*
 * Copyright (c) 2026      The University of Tennessee and The University
 *                         of Tennessee Research Foundation.  All rights
 *                         reserved.
 */

/*
 * One execution stream, the main thread, inserts into one DTD taskpool with a
 * window of W tasks (a power of two) and a threshold of 0. Its window must be
 * checked at the same insertions as with the one count per taskpool that the
 * per-stream counts replaced: the window doubles at insertions 1, 2, 4, ...,
 * so it is full from insertion W/2 on, and the thread stops inserting to run
 * tasks at insertions W, 2W, 3W, ... With one stream, tasks run only when the
 * inserting thread stops, so the test sees each stop as an insertion after
 * which more tasks had run. A count that restarted at each check stopped the
 * thread first at insertion 2W - 1.
 *
 *   dtd_test_insert_window_one_thread [-w window] [-n windows]
 */

#include "parsec/runtime.h"

#include <stdlib.h>
#include <stdio.h>
#include <string.h>

#include "tests/tests_runtime.h"
#include "parsec/interfaces/dtd/insert_function_internal.h"

static volatile int32_t ran = 0;

static int
count_task( parsec_execution_stream_t *es, parsec_task_t *this_task, parsec_body_args_t *args)
{
    (void)es; (void)args; (void)this_task;
    (void)parsec_atomic_fetch_inc_int32(&ran);
    return PARSEC_HOOK_RETURN_DONE;
}

int main(int argc, char **argv)
{
    parsec_context_t *parsec;
    parsec_taskpool_t *tp;
    int rank, world, rc, i, j, errors = 0;
    int window = 64, nb_windows = 4, full_at = -1, nb_stops = 0;
    int32_t before;

    /* Take our options out of argv before parsec_init() parses it: its parser
     * stops at the first option it does not know, and would then ignore a
     * --mca given after ours. */
    for( i = j = 1; i < argc; i++ ) {
        if( i + 1 < argc ) {
            if(      0 == strcmp(argv[i], "-w") ) { window     = atoi(argv[++i]); continue; }
            else if( 0 == strcmp(argv[i], "-n") ) { nb_windows = atoi(argv[++i]); continue; }
        }
        argv[j++] = argv[i];
    }
    argc = j;
    argv[argc] = NULL;
    if( window < 2 || 0 != (window & (window - 1)) || nb_windows < 1 ) {
        fprintf(stderr, "the window must be a power of two of at least 2, and -n at least 1\n");
        return EXIT_FAILURE;
    }

    /* one execution stream: the main thread */
    rc = parsec_tests_context_init(1, PARSEC_TEST_THREAD_SERIALIZED,
                                   &argc, &argv, &parsec, &rank, &world);
    PARSEC_CHECK_ERROR(rc, "parsec_tests_context_init");

    /* A context wait with nothing to run readies the communication engine of a
     * single process before parsec_taskpool_wait() progresses it. */
    rc = parsec_context_start(parsec);
    PARSEC_CHECK_ERROR(rc, "parsec_context_start");
    rc = parsec_context_wait(parsec);
    PARSEC_CHECK_ERROR(rc, "parsec_context_wait");

    parsec_dtd_window_size = window;
    parsec_dtd_threshold_size = 0;
    tp = parsec_dtd_taskpool_new();
    if( parsec_dtd_window_size != window || 0 != parsec_dtd_threshold_size ) {
        fprintf(stderr, "window %d and threshold %d set by MCA parameters; this test sets its own\n",
                parsec_dtd_window_size, parsec_dtd_threshold_size);
        return EXIT_FAILURE;
    }
    rc = parsec_context_add_taskpool(parsec, tp);
    PARSEC_CHECK_ERROR(rc, "parsec_context_add_taskpool");
    rc = parsec_context_start(parsec);
    PARSEC_CHECK_ERROR(rc, "parsec_context_start");

    for( i = 1; i <= nb_windows * window; i++ ) {
        before = ran;
        parsec_dtd_insert_task(tp, count_task, 0, PARSEC_DEV_CPU, "count", PARSEC_DTD_ARG_END);
        if( full_at < 0 && ((parsec_dtd_taskpool_t *)tp)->task_window_size >= window )
            full_at = i;
        if( ran != before ) {
            nb_stops++;
            if( i != nb_stops * window ) {
                fprintf(stderr, "stop %d at insertion %d, expected %d\n", nb_stops, i, nb_stops * window);
                errors++;
            }
        }
    }
    if( full_at != window / 2 ) {
        fprintf(stderr, "window full at insertion %d, expected %d\n", full_at, window / 2);
        errors++;
    }
    if( nb_stops != nb_windows ) {
        fprintf(stderr, "%d stops in %d insertions, expected %d\n", nb_stops, nb_windows * window, nb_windows);
        errors++;
    }

    rc = parsec_taskpool_wait(tp);
    PARSEC_CHECK_ERROR(rc, "parsec_taskpool_wait");
    rc = parsec_context_wait(parsec);
    PARSEC_CHECK_ERROR(rc, "parsec_context_wait");
    if( ran != nb_windows * window ) {
        fprintf(stderr, "%d tasks ran, expected %d\n", (int)ran, nb_windows * window);
        errors++;
    }
    parsec_taskpool_free(tp);
    if( 0 == errors )
        printf("insert_window_one_thread: window %d, stops at every multiple of it in %d insertions: passed\n",
               window, nb_windows * window);

    parsec_tests_context_fini(&parsec);
    return 0 == errors ? EXIT_SUCCESS : EXIT_FAILURE;
}
