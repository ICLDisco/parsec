/*
 * Copyright (c) 2026      Stony Brook University.  All rights reserved.
 */

/*
 * Registers many dictionary keys while other threads trace events with
 * the keys already registered, so that the substrates grow their per-key
 * tables under concurrent tracing. Run it with several profile_format
 * values and compare the event counts of the resulting traces with
 * check_multi_format.
 */

#include "parsec/runtime.h"
#include "parsec/profiling.h"
#include "parsec/sys/atomic.h"
#include "tests/tests_runtime.h"

#include <pthread.h>
#include <stdio.h>
#include <stdlib.h>
#include <string.h>

#define NB_KEYS          600  /* more than a chunk of any substrate table */
#define NB_TRACERS       4
#define MIN_EVENTS       1000 /* event pairs per tracer, at least */
#define MAX_EVENTS       50000

static int keys_start[NB_KEYS];
static int keys_end[NB_KEYS];
static volatile int32_t nb_published = 0;
static volatile int32_t registration_done = 0;

static void *tracer(void *arg)
{
    int id = (int)(intptr_t)arg;
    unsigned int seed = 42 + id;
    parsec_profiling_stream_t *stream;
    int32_t value;
    long n;

    stream = parsec_profiling_stream_init(2*1024*1024, "multi_format tracer %d", id);
    if( NULL == stream ) {
        fprintf(stderr, "tracer %d: parsec_profiling_stream_init failed\n", id);
        return (void*)1;
    }
    for( n = 0; n < MAX_EVENTS; n++ ) {
        int published = nb_published;
        parsec_mfence();
        if( registration_done && n >= MIN_EVENTS ) {
            break;
        }
        if( 0 == published ) {
            n--;
            continue;
        }
        int k = rand_r(&seed) % published;
        value = (int32_t)n;
        parsec_profiling_trace_flags(stream, keys_start[k], n, id, &value, 0);
        parsec_profiling_trace_flags(stream, keys_end[k], n, id, &value, 0);
    }
    return (void*)0;
}

int main(int argc, char *argv[])
{
    parsec_context_t *parsec = NULL;
    pthread_t threads[NB_TRACERS];
    char name[64];
    int rc, ret = 0;
    int pargc = 0; char **pargv = NULL;

    for( int i = 1; i < argc; i++ ) {
        if( 0 == strcmp(argv[i], "--") ) {
            pargc = argc - i;
            pargv = argv + i;
            break;
        }
    }
    rc = parsec_tests_context_init(1, PARSEC_TEST_THREAD_SERIALIZED,
                                   &pargc, &pargv, &parsec, NULL, NULL);
    PARSEC_CHECK_ERROR(rc, "parsec_tests_context_init");

    for( int t = 0; t < NB_TRACERS; t++ ) {
        pthread_create(&threads[t], NULL, tracer, (void*)(intptr_t)t);
    }
    for( int k = 0; k < NB_KEYS; k++ ) {
        snprintf(name, sizeof(name), "multi_format key %d", k);
        rc = parsec_profiling_add_dictionary_keyword(name, "fill:#00FF00", sizeof(int32_t),
                                                     "value{int32_t}",
                                                     &keys_start[k], &keys_end[k]);
        if( 0 != rc ) {
            fprintf(stderr, "registration of key %d failed: %s\n", k, parsec_profiling_strerror());
            ret = 1;
            break;
        }
        parsec_mfence();
        nb_published = k + 1;
    }
    parsec_mfence();
    registration_done = 1;
    for( int t = 0; t < NB_TRACERS; t++ ) {
        void *tret;
        pthread_join(threads[t], &tret);
        if( NULL != tret ) {
            ret = 1;
        }
    }

    parsec_tests_context_fini(&parsec);
    return ret;
}
