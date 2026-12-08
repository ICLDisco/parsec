/*
 * Copyright (c) 2026      NVIDIA Corporation.  All rights reserved.
 */

/* Coverage for parsec_config_t and the two forms of parsec_init().
 *
 * The store is tested alone first: copy-on-write, and that a handle copies
 * no key until it is modified. Then one context is created, as selected by the
 * mode (the runtime can only be initialized once per process):
 *
 *   config    the key of the configuration wins over the MCA parameter
 *   fallback  a configuration without the key leaves the MCA parameter alone
 *   nullcfg   no configuration
 *   badvalue  a key that is not an integer is ignored, with a warning
 *   nowarn    keys that name registered MCA parameters (a DTD one too) raise no warning
 *   warnkey   a key that is not an MCA parameter is reported, and kept
 *   warnvalue a value that does not fit the MCA parameter is reported, and kept
 *   legacy    parsec_init(nb_cores, ...): the argument wins over the MCA parameter
 *   symbol    the function parsec_init, reached without the macro
 *
 * The warnings are on the output: the tests that look for them are in Testings.cmake.
 *
 * Usage: kv_config <mode> [-- <parsec parameters>]
 */

#include "parsec/runtime.h"
#undef NDEBUG
#include <stdio.h>
#include <stdlib.h>
#include <stdint.h>
#include <string.h>
#include <pthread.h>

#include "parsec/utils/debug.h"

#define CHECK(condition)                                                    \
    do {                                                                    \
        if( !(condition) ) {                                                \
            fprintf(stderr, "%s:%d: check failed: %s\n",                    \
                    __FILE__, __LINE__, #condition);                        \
            exit(EXIT_FAILURE);                                             \
        }                                                                   \
    } while(0)

static const char *value_of(const parsec_config_t *config, const char *key)
{
    const char *value = NULL;
    if( PARSEC_SUCCESS != parsec_config_get(config, key, &value) ) {
        return NULL;
    }
    return value;
}

static int count_of(const parsec_config_t *config)
{
    int nkeys = -1;
    CHECK(PARSEC_SUCCESS == parsec_config_get_nkeys(config, &nkeys));
    return nkeys;
}

/* A value as wide as a pointer, like the handle of a communicator, is kept as its text */
static void test_intptr(void)
{
    parsec_config_t *config = NULL;
    intptr_t value = 1;

    CHECK(PARSEC_SUCCESS == parsec_config_create(&config));
    CHECK(PARSEC_ERR_NOT_FOUND == parsec_config_get_intptr(config, "handle", &value));
    CHECK(1 == value);
    CHECK(PARSEC_ERR_BAD_PARAM == parsec_config_get_intptr(config, "handle", NULL));
    CHECK(PARSEC_ERR_BAD_PARAM == parsec_config_set_intptr(config, NULL, 1));
    CHECK(PARSEC_ERR_BAD_PARAM == parsec_config_set_intptr(NULL, "handle", 1));

    CHECK(PARSEC_SUCCESS == parsec_config_set_intptr(config, "handle", (intptr_t)-42));
    CHECK(0 == strcmp("-42", value_of(config, "handle")));
    CHECK(PARSEC_SUCCESS == parsec_config_get_intptr(config, "handle", &value));
    CHECK(-42 == value);
    CHECK(PARSEC_SUCCESS == parsec_config_set_intptr(config, "handle", INTPTR_MAX));
    CHECK(PARSEC_SUCCESS == parsec_config_get_intptr(config, "handle", &value));
    CHECK(INTPTR_MAX == value);
    CHECK(PARSEC_SUCCESS == parsec_config_set_intptr(config, "handle", INTPTR_MIN));
    CHECK(PARSEC_SUCCESS == parsec_config_get_intptr(config, "handle", &value));
    CHECK(INTPTR_MIN == value);
    CHECK(1 == count_of(config));  /* the same key */

    /* Text that was set as text is read too, in hexadecimal as well; what is not a number is refused */
    CHECK(PARSEC_SUCCESS == parsec_config_set(config, "handle", "0x44000000"));
    CHECK(PARSEC_SUCCESS == parsec_config_get_intptr(config, "handle", &value));
    CHECK(0x44000000 == value);
    value = 5;
    CHECK(PARSEC_SUCCESS == parsec_config_set(config, "handle", "oops"));
    CHECK(PARSEC_ERR_BAD_PARAM == parsec_config_get_intptr(config, "handle", &value));
    CHECK(PARSEC_SUCCESS == parsec_config_set(config, "handle", "12 and more"));
    CHECK(PARSEC_ERR_BAD_PARAM == parsec_config_get_intptr(config, "handle", &value));
    CHECK(PARSEC_SUCCESS == parsec_config_set(config, "handle", "99999999999999999999999"));
    CHECK(PARSEC_ERR_BAD_PARAM == parsec_config_get_intptr(config, "handle", &value));
    CHECK(5 == value);
    CHECK(PARSEC_SUCCESS == parsec_config_free(&config));
}

static void test_store(void)
{
    parsec_config_t *config = NULL, *shared = NULL, *later = NULL;
    const char *key = NULL;
    const char *shared_before, *config_after;

    CHECK(PARSEC_ERR_BAD_PARAM == parsec_config_create(NULL));
    test_intptr();
    CHECK(PARSEC_SUCCESS == parsec_config_create(&config));
    CHECK(0 == count_of(config));
    CHECK(NULL == value_of(config, "a"));

    /* arguments */
    CHECK(PARSEC_ERR_BAD_PARAM == parsec_config_set(config, NULL, "1"));
    CHECK(PARSEC_ERR_BAD_PARAM == parsec_config_set(config, "", "1"));
    CHECK(PARSEC_ERR_BAD_PARAM == parsec_config_set(config, "a", NULL));
    CHECK(PARSEC_ERR_BAD_PARAM == parsec_config_set(NULL, "a", "1"));
    CHECK(PARSEC_ERR_NOT_FOUND == parsec_config_delete(config, "a"));
    CHECK(0 == count_of(config));

    /* set, replace, and the order of the keys */
    CHECK(PARSEC_SUCCESS == parsec_config_set(config, "a", "1"));
    CHECK(PARSEC_SUCCESS == parsec_config_set(config, "b", "2"));
    CHECK(PARSEC_SUCCESS == parsec_config_set(config, "a", "3"));
    CHECK(2 == count_of(config));
    CHECK(0 == strcmp("3", value_of(config, "a")));
    CHECK(0 == strcmp("2", value_of(config, "b")));
    CHECK(PARSEC_SUCCESS == parsec_config_get_nthkey(config, 0, &key));
    CHECK(0 == strcmp("a", key));
    CHECK(PARSEC_SUCCESS == parsec_config_get_nthkey(config, 1, &key));
    CHECK(0 == strcmp("b", key));
    CHECK(PARSEC_ERR_VALUE_OUT_OF_BOUNDS == parsec_config_get_nthkey(config, 2, &key));
    CHECK(PARSEC_ERR_VALUE_OUT_OF_BOUNDS == parsec_config_get_nthkey(config, -1, &key));

    /* more keys than the initial room */
    for( int i = 0; i < 40; i++ ) {
        char name[16];
        snprintf(name, sizeof(name), "key%d", i);
        CHECK(PARSEC_SUCCESS == parsec_config_set(config, name, "x"));
    }
    CHECK(42 == count_of(config));
    for( int i = 0; i < 40; i++ ) {
        char name[16];
        snprintf(name, sizeof(name), "key%d", i);
        CHECK(PARSEC_SUCCESS == parsec_config_delete(config, name));
    }
    CHECK(2 == count_of(config));

    /* dup copies nothing: both handles see the same strings */
    CHECK(PARSEC_ERR_BAD_PARAM == parsec_config_dup(NULL, &shared));
    CHECK(PARSEC_SUCCESS == parsec_config_dup(config, &shared));
    CHECK(value_of(config, "b") == value_of(shared, "b"));
    shared_before = value_of(shared, "b");

    /* a handle alone on its store modifies it in place */
    {
        parsec_config_t *alone = NULL;
        const char *before;
        CHECK(PARSEC_SUCCESS == parsec_config_create(&alone));
        CHECK(PARSEC_SUCCESS == parsec_config_set(alone, "k", "v"));
        before = value_of(alone, "k");
        CHECK(PARSEC_SUCCESS == parsec_config_set(alone, "other", "w"));
        CHECK(before == value_of(alone, "k"));
        CHECK(PARSEC_SUCCESS == parsec_config_free(&alone));
        CHECK(NULL == alone);
    }

    /* the first modification of a shared handle copies; the other does not see it */
    CHECK(PARSEC_SUCCESS == parsec_config_set(config, "a", "9"));
    CHECK(PARSEC_SUCCESS == parsec_config_set(config, "new", "n"));
    config_after = value_of(config, "b");
    CHECK(config_after != shared_before);          /* copied */
    CHECK(0 == strcmp("2", config_after));
    CHECK(shared_before == value_of(shared, "b")); /* untouched */
    CHECK(0 == strcmp("3", value_of(shared, "a")));
    CHECK(NULL == value_of(shared, "new"));
    CHECK(2 == count_of(shared));
    CHECK(3 == count_of(config));
    CHECK(0 == strcmp("9", value_of(config, "a")));

    /* delete copies too, unless the key is absent */
    CHECK(PARSEC_SUCCESS == parsec_config_dup(shared, &later));
    CHECK(value_of(later, "b") == value_of(shared, "b"));
    CHECK(PARSEC_ERR_NOT_FOUND == parsec_config_delete(later, "absent"));
    CHECK(value_of(later, "b") == value_of(shared, "b"));
    CHECK(PARSEC_SUCCESS == parsec_config_delete(later, "a"));
    CHECK(NULL == value_of(later, "a"));
    CHECK(1 == count_of(later));
    CHECK(0 == strcmp("3", value_of(shared, "a")));
    CHECK(2 == count_of(shared));

    /* freeing a handle leaves the others alone */
    CHECK(PARSEC_SUCCESS == parsec_config_free(&config));
    CHECK(NULL == config);
    CHECK(PARSEC_SUCCESS == parsec_config_free(&config));  /* NULL handle: nothing to do */
    CHECK(0 == strcmp("2", value_of(shared, "b")));
    CHECK(PARSEC_SUCCESS == parsec_config_free(&shared));
    CHECK(1 == count_of(later));
    CHECK(PARSEC_SUCCESS == parsec_config_free(&later));
    CHECK(PARSEC_ERR_BAD_PARAM == parsec_config_free(NULL));
}

/* Handles that share a store can be modified from different threads */
#define NB_THREADS 8
#define NB_ROUNDS  200

typedef struct {
    parsec_config_t *config;  /* a private handle on the shared keys */
    int              id;
} thread_arg_t;

static void *modify_handle(void *argument)
{
    thread_arg_t *arg = (thread_arg_t*)argument;
    char key[32], value[32];

    for( int round = 0; round < NB_ROUNDS; round++ ) {
        snprintf(key, sizeof(key), "thread%d_key%d", arg->id, round % 7);
        snprintf(value, sizeof(value), "%d", round);
        CHECK(PARSEC_SUCCESS == parsec_config_set(arg->config, key, value));
        CHECK(PARSEC_SUCCESS == parsec_config_set(arg->config, "shared0", value));
        CHECK(0 == strcmp(value, value_of(arg->config, key)));
        if( 0 == (round % 5) ) {
            CHECK(PARSEC_SUCCESS == parsec_config_delete(arg->config, key));
        }
    }
    return NULL;
}

static void test_threads(void)
{
    parsec_config_t *config = NULL;
    thread_arg_t args[NB_THREADS];
    pthread_t threads[NB_THREADS];

    CHECK(PARSEC_SUCCESS == parsec_config_create(&config));
    for( int i = 0; i < 4; i++ ) {
        char key[16];
        snprintf(key, sizeof(key), "shared%d", i);
        CHECK(PARSEC_SUCCESS == parsec_config_set(config, key, "initial"));
    }
    for( int t = 0; t < NB_THREADS; t++ ) {
        args[t].id = t;
        CHECK(PARSEC_SUCCESS == parsec_config_dup(config, &args[t].config));
    }
    for( int t = 0; t < NB_THREADS; t++ ) {
        CHECK(0 == pthread_create(&threads[t], NULL, modify_handle, &args[t]));
    }
    /* the original handle is read meanwhile */
    for( int round = 0; round < NB_ROUNDS; round++ ) {
        CHECK(4 == count_of(config));
        CHECK(0 == strcmp("initial", value_of(config, "shared0")));
    }
    for( int t = 0; t < NB_THREADS; t++ ) {
        CHECK(0 == pthread_join(threads[t], NULL));
    }
    CHECK(4 == count_of(config));
    for( int i = 0; i < 4; i++ ) {
        char key[16];
        snprintf(key, sizeof(key), "shared%d", i);
        CHECK(0 == strcmp("initial", value_of(config, key)));
    }
    for( int t = 0; t < NB_THREADS; t++ ) {
        CHECK(4 < count_of(args[t].config));
        CHECK(PARSEC_SUCCESS == parsec_config_free(&args[t].config));
    }
    CHECK(PARSEC_SUCCESS == parsec_config_free(&config));
}

/* The configuration of a context is independent of the handles given out */
static void check_context_config(parsec_context_t *context, int expected_nkeys, const char *expected_cores)
{
    parsec_config_t *seen = NULL, *again = NULL;

    CHECK(PARSEC_ERR_BAD_PARAM == parsec_context_get_config(NULL, &seen));
    CHECK(PARSEC_ERR_BAD_PARAM == parsec_context_get_config(context, NULL));
    CHECK(PARSEC_SUCCESS == parsec_context_get_config(context, &seen));
    CHECK(expected_nkeys == count_of(seen));
    if( NULL != expected_cores ) {
        CHECK(NULL != value_of(seen, "runtime_num_cores"));
        CHECK(0 == strcmp(expected_cores, value_of(seen, "runtime_num_cores")));
    } else {
        CHECK(NULL == value_of(seen, "runtime_num_cores"));
    }

    /* modifying the handle never reaches the context */
    CHECK(PARSEC_SUCCESS == parsec_config_set(seen, "runtime_num_cores", "17"));
    CHECK(PARSEC_SUCCESS == parsec_config_set(seen, "added_by_the_user", "yes"));
    CHECK(PARSEC_SUCCESS == parsec_context_get_config(context, &again));
    CHECK(expected_nkeys == count_of(again));
    CHECK(NULL == value_of(again, "added_by_the_user"));
    if( NULL != expected_cores ) {
        CHECK(0 == strcmp(expected_cores, value_of(again, "runtime_num_cores")));
    }
    CHECK(PARSEC_SUCCESS == parsec_config_free(&seen));
    CHECK(PARSEC_SUCCESS == parsec_config_free(&again));
}

int main(int argc, char *argv[])
{
    parsec_context_t *context = NULL;
    parsec_config_t *config = NULL;
    const char *mode = (argc > 1) ? argv[1] : "";
    int pargc = 0;
    char **pargv = NULL;
    int expected_cores, expected_nkeys = 0;
    const char *expected_cores_key = NULL;

    for( int a = 1; a < argc; a++ ) {
        if( 0 == strcmp(argv[a], "--") ) {
            pargc = argc - a;
            pargv = &argv[a];
            break;
        }
    }

    test_store();
    test_threads();

    CHECK(PARSEC_SUCCESS == parsec_config_create(&config));

    if( 0 == strcmp(mode, "config") ) {
        /* the command line asks for 2 cores, the configuration for 3 */
        CHECK(PARSEC_SUCCESS == parsec_config_set(config, "runtime_num_cores", "3"));
        CHECK(PARSEC_SUCCESS == parsec_config_set(config, "some_other_key", "kept"));
        context = parsec_init(&pargc, &pargv, config);
        CHECK(NULL != context);
        /* the handle can be changed after init */
        CHECK(PARSEC_SUCCESS == parsec_config_set(config, "runtime_num_cores", "5"));
        expected_cores = 3; expected_nkeys = 2; expected_cores_key = "3";
    } else if( 0 == strcmp(mode, "fallback") ) {
        /* no key for the number of cores: the command line decides */
        CHECK(PARSEC_SUCCESS == parsec_config_set(config, "some_other_key", "kept"));
        context = parsec_init(&pargc, &pargv, config);
        expected_cores = 2; expected_nkeys = 1;
    } else if( 0 == strcmp(mode, "nullcfg") ) {
        context = parsec_init(&pargc, &pargv, NULL);
        expected_cores = 2;
    } else if( 0 == strcmp(mode, "badvalue") ) {
        CHECK(PARSEC_SUCCESS == parsec_config_set(config, "runtime_num_cores", "many"));
        context = parsec_init(&pargc, &pargv, config);
        expected_cores = 2; expected_nkeys = 1; expected_cores_key = "many";
    } else if( 0 == strcmp(mode, "nowarn") ) {
        CHECK(PARSEC_SUCCESS == parsec_config_set(config, "runtime_num_cores", "3"));
        CHECK(PARSEC_SUCCESS == parsec_config_set(config, "dtd_window_size", "64"));
        context = parsec_init(&pargc, &pargv, config);
        expected_cores = 3; expected_nkeys = 2; expected_cores_key = "3";
    } else if( 0 == strcmp(mode, "warnkey") ) {
        CHECK(PARSEC_SUCCESS == parsec_config_set(config, "runtime_num_cores", "3"));
        CHECK(PARSEC_SUCCESS == parsec_config_set(config, "no_such_parameter", "1"));
        context = parsec_init(&pargc, &pargv, config);
        expected_cores = 3; expected_nkeys = 2; expected_cores_key = "3";
    } else if( 0 == strcmp(mode, "warnvalue") ) {
        /* an integer parameter that has nothing to do with the number of cores */
        CHECK(PARSEC_SUCCESS == parsec_config_set(config, "runtime_warn_slow_binding", "many"));
        context = parsec_init(&pargc, &pargv, config);
        expected_cores = 2; expected_nkeys = 1;
    } else if( 0 == strcmp(mode, "legacy") ) {
        /* the command line asks for 3 cores, the argument for 2: the argument wins */
        int nb_cores = 2;
        context = parsec_init(nb_cores, &pargc, &pargv);
        expected_cores = 2;
    } else if( 0 == strcmp(mode, "symbol") ) {
        parsec_context_t *(*init)(int, int*, char***) = parsec_init;
        context = init(2, &pargc, &pargv);
        expected_cores = 2;
    } else {
        fprintf(stderr, "Usage: %s config|fallback|nullcfg|badvalue|nowarn|warnkey|warnvalue|legacy|symbol [-- <parsec parameters>]\n", argv[0]);
        (void)parsec_config_free(&config);
        return EXIT_FAILURE;
    }
    CHECK(NULL != context);

    CHECK(expected_cores == parsec_context_query(context, PARSEC_CONTEXT_QUERY_CORES));
    check_context_config(context, expected_nkeys, expected_cores_key);

    CHECK(PARSEC_SUCCESS == parsec_fini(&context));
    CHECK(PARSEC_SUCCESS == parsec_config_free(&config));
    return EXIT_SUCCESS;
}
