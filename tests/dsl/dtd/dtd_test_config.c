/*
 * Copyright (c) 2026      NVIDIA Corporation.  All rights reserved.
 */

/* Coverage for the configuration of a DTD taskpool, with
 * parsec_taskpool_set_config() and parsec_init_config(): what each key sets, what is
 * ignored, the global parameters as the default, the keys of the context for the
 * taskpools that do not set them, and that tasks are still inserted and executed with a
 * small window and a small threshold.
 *
 * What the keys give is taken when the taskpool is added to its context, so each
 * configuration is checked on a taskpool of its own.
 *
 * Usage: dtd_test_config [context] [-- <parsec parameters>]
 *
 *   (no mode)  the keys of the taskpools
 *   context    the keys of the context, and of the taskpools over them
 */

#include "parsec/runtime.h"
#undef NDEBUG
#include <stdio.h>
#include <stdlib.h>
#include <string.h>

#include "parsec/interfaces/dtd/insert_function_internal.h"
#include "parsec/utils/debug.h"
#include "tests/tests_runtime.h"

#define CHECK(condition)                                                    \
    do {                                                                    \
        if( !(condition) ) {                                                \
            fprintf(stderr, "%s:%d: check failed: %s\n",                    \
                    __FILE__, __LINE__, #condition);                        \
            exit(EXIT_FAILURE);                                             \
        }                                                                   \
    } while(0)

#define NB_TASKS 500

static int32_t executed = 0;

static int count_task(parsec_execution_stream_t *es, parsec_task_t *this_task,
                      parsec_body_args_t *args)
{
    (void)es; (void)args; (void)this_task;
    (void)parsec_atomic_fetch_inc_int32(&executed);
    return PARSEC_HOOK_RETURN_DONE;
}

static parsec_config_t *config_of(const char *window, const char *threshold,
                                  const char *task_hash, const char *tile_hash)
{
    parsec_config_t *config = NULL;
    CHECK(PARSEC_SUCCESS == parsec_config_create(&config));
    if( window )    CHECK(PARSEC_SUCCESS == parsec_config_set(config, "dtd_window_size", window));
    if( threshold ) CHECK(PARSEC_SUCCESS == parsec_config_set(config, "dtd_threshold_size", threshold));
    if( task_hash ) CHECK(PARSEC_SUCCESS == parsec_config_set(config, "dtd_task_hash_size", task_hash));
    if( tile_hash ) CHECK(PARSEC_SUCCESS == parsec_config_set(config, "dtd_tile_hash_size", tile_hash));
    return config;
}

static int count_keys(const parsec_config_t *config)
{
    int nkeys = -1;
    CHECK(PARSEC_SUCCESS == parsec_config_get_nkeys(config, &nkeys));
    return nkeys;
}

/* Gives the configuration to a new taskpool, if there is one, and adds it to the context */
static parsec_dtd_taskpool_t *add_taskpool(parsec_context_t *parsec, const parsec_config_t *config)
{
    parsec_taskpool_t *tp = parsec_dtd_taskpool_new();
    if( NULL != config ) {
        CHECK(PARSEC_SUCCESS == parsec_taskpool_set_config(tp, config));
    }
    CHECK(PARSEC_SUCCESS == parsec_context_add_taskpool(parsec, tp));
    return (parsec_dtd_taskpool_t *)tp;
}

/* The tasks execute, with the window and the threshold of the taskpool; then it goes away */
static void run_and_free(parsec_context_t *parsec, parsec_dtd_taskpool_t *dtd_tp)
{
    parsec_taskpool_t *tp = &dtd_tp->super;

    executed = 0;
    CHECK(PARSEC_SUCCESS == parsec_context_start(parsec));
    for( int i = 0; i < NB_TASKS; i++ ) {
        parsec_dtd_insert_task(tp, count_task, 0, PARSEC_DEV_CPU, "count_task",
                               PARSEC_DTD_ARG_END);
    }
    CHECK(0 <= parsec_taskpool_wait(tp)); /* negative: error; otherwise a count of tasks */
    CHECK(NB_TASKS == executed);
    CHECK(PARSEC_SUCCESS == parsec_context_wait(parsec));
    parsec_taskpool_free(tp);
}

static void test_taskpool_keys(parsec_context_t *parsec)
{
    parsec_dtd_taskpool_t *dtd_tp;
    parsec_config_t *config, *copy;
    const int default_window = parsec_dtd_window_size, default_threshold = parsec_dtd_threshold_size;

    /* Without configuration the global parameters apply, also when changed after the creation */
    dtd_tp = (parsec_dtd_taskpool_t *)parsec_dtd_taskpool_new();
    CHECK(default_window == parsec_dtd_taskpool_window_max(dtd_tp));
    CHECK(default_threshold == parsec_dtd_taskpool_threshold(dtd_tp));
    parsec_dtd_window_size = 7;
    parsec_dtd_threshold_size = 3;
    CHECK(7 == parsec_dtd_taskpool_window_max(dtd_tp));
    CHECK(3 == parsec_dtd_taskpool_threshold(dtd_tp));
    CHECK(PARSEC_SUCCESS == parsec_taskpool_get_config(&dtd_tp->super, &copy));
    CHECK(0 == count_keys(copy));
    CHECK(PARSEC_SUCCESS == parsec_config_free(&copy));
    CHECK(PARSEC_SUCCESS == parsec_context_add_taskpool(parsec, &dtd_tp->super));
    CHECK(7 == parsec_dtd_taskpool_window_max(dtd_tp));
    CHECK(3 == parsec_dtd_taskpool_threshold(dtd_tp));
    run_and_free(parsec, dtd_tp);

    /* The keys win over the global parameters, which are not changed; they are taken when the
     * taskpool is added to its context */
    config = config_of("4", "1", "64", "32");
    dtd_tp = (parsec_dtd_taskpool_t *)parsec_dtd_taskpool_new();
    CHECK(PARSEC_SUCCESS == parsec_taskpool_set_config(&dtd_tp->super, config));
    CHECK(7 == parsec_dtd_taskpool_window_max(dtd_tp));  /* not yet */
    CHECK(PARSEC_SUCCESS == parsec_context_add_taskpool(parsec, &dtd_tp->super));
    CHECK(4 == parsec_dtd_taskpool_window_max(dtd_tp));
    CHECK(1 == parsec_dtd_taskpool_threshold(dtd_tp));
    CHECK(32 == dtd_tp->tile_hash_size);
    CHECK(5 == dtd_tp->new_tile_dc.tile_h_table->rw_hash->nb_bits);
    CHECK(64 == dtd_tp->task_hash_size);
    CHECK(6 == dtd_tp->task_hash_table->rw_hash->nb_bits);
    CHECK(7 == parsec_dtd_window_size);
    CHECK(3 == parsec_dtd_threshold_size);
    CHECK(PARSEC_SUCCESS == parsec_taskpool_get_config(&dtd_tp->super, &copy));
    CHECK(4 == count_keys(copy));
    CHECK(PARSEC_SUCCESS == parsec_config_free(&copy));
    /* Too late: nothing changes, and the keys are still there */
    {
        parsec_config_t *late = config_of("8", "9", "128", "256");
        CHECK(PARSEC_ERR_NOT_SUPPORTED == parsec_taskpool_set_config(&dtd_tp->super, late));
        CHECK(PARSEC_SUCCESS == parsec_config_free(&late));
    }
    CHECK(4 == parsec_dtd_taskpool_window_max(dtd_tp));
    CHECK(PARSEC_SUCCESS == parsec_taskpool_get_config(&dtd_tp->super, &copy));
    CHECK(4 == count_keys(copy));
    CHECK(PARSEC_SUCCESS == parsec_config_free(&copy));
    run_and_free(parsec, dtd_tp);
    CHECK(PARSEC_SUCCESS == parsec_config_free(&config));

    /* A key that is invalid or out of range is ignored; the others apply */
    config = config_of("0", "-1", "abc", "16");
    dtd_tp = add_taskpool(parsec, config);
    CHECK(7 == parsec_dtd_taskpool_window_max(dtd_tp));
    CHECK(3 == parsec_dtd_taskpool_threshold(dtd_tp));
    CHECK(16 == dtd_tp->tile_hash_size);
    CHECK(4 == dtd_tp->new_tile_dc.tile_h_table->rw_hash->nb_bits);
    CHECK(0 != dtd_tp->task_hash_size);
    CHECK(64 != dtd_tp->task_hash_size);
    run_and_free(parsec, dtd_tp);
    CHECK(PARSEC_SUCCESS == parsec_config_free(&config));

    /* A new configuration replaces the previous one as a whole: what it does not have is not kept */
    dtd_tp = (parsec_dtd_taskpool_t *)parsec_dtd_taskpool_new();
    config = config_of("4", "1", NULL, "32");
    CHECK(PARSEC_SUCCESS == parsec_taskpool_set_config(&dtd_tp->super, config));
    CHECK(PARSEC_SUCCESS == parsec_config_free(&config));
    config = config_of("5", NULL, NULL, NULL);
    CHECK(PARSEC_SUCCESS == parsec_taskpool_set_config(&dtd_tp->super, config));
    CHECK(PARSEC_SUCCESS == parsec_config_free(&config));
    CHECK(PARSEC_SUCCESS == parsec_context_add_taskpool(parsec, &dtd_tp->super));
    CHECK(5 == parsec_dtd_taskpool_window_max(dtd_tp));
    CHECK(3 == parsec_dtd_taskpool_threshold(dtd_tp));   /* the global parameter */
    CHECK(0 == dtd_tp->tile_hash_size);
    run_and_free(parsec, dtd_tp);

    parsec_dtd_window_size = default_window;
    parsec_dtd_threshold_size = default_threshold;
}

static void test_context_keys(parsec_context_t *parsec)
{
    parsec_dtd_taskpool_t *dtd_tp;
    parsec_config_t *config;

    /* The taskpool that sets nothing gets the keys of its context */
    dtd_tp = add_taskpool(parsec, NULL);
    CHECK(6 == parsec_dtd_taskpool_window_max(dtd_tp));
    CHECK(2 == parsec_dtd_taskpool_threshold(dtd_tp));
    CHECK(64 == dtd_tp->task_hash_size);
    CHECK(6 == dtd_tp->task_hash_table->rw_hash->nb_bits);
    run_and_free(parsec, dtd_tp);

    /* The keys of a taskpool win over the ones of the context, which it keeps for the others */
    config = config_of("3", NULL, NULL, "16");
    dtd_tp = add_taskpool(parsec, config);
    CHECK(PARSEC_SUCCESS == parsec_config_free(&config));
    CHECK(3 == parsec_dtd_taskpool_window_max(dtd_tp));
    CHECK(2 == parsec_dtd_taskpool_threshold(dtd_tp));
    CHECK(16 == dtd_tp->tile_hash_size);
    CHECK(64 == dtd_tp->task_hash_size);
    run_and_free(parsec, dtd_tp);

    /* The configuration of the context did not become the one of the taskpools */
    dtd_tp = add_taskpool(parsec, NULL);
    CHECK(PARSEC_SUCCESS == parsec_taskpool_get_config(&dtd_tp->super, &config));
    CHECK(0 == count_keys(config));
    CHECK(PARSEC_SUCCESS == parsec_config_free(&config));
    CHECK(6 == parsec_dtd_taskpool_window_max(dtd_tp));
    run_and_free(parsec, dtd_tp);
}

int main(int argc, char **argv)
{
    parsec_context_t *parsec = NULL;
    int pargc = 0; char **pargv = NULL;
    int context_mode = (argc > 1) && (0 == strcmp(argv[1], "context"));

    for( int i = 1; i < argc; i++ ) {
        if( 0 == strcmp(argv[i], "--") ) {
            pargc = argc - i;
            pargv = argv + i;
            break;
        }
    }
    if( context_mode ) {
        parsec_config_t *config = config_of("6", "2", "64", NULL);
        CHECK(NULL != (parsec = parsec_init_config(&pargc, &pargv, config)));
        CHECK(PARSEC_SUCCESS == parsec_config_free(&config));
        test_context_keys(parsec);
        CHECK(PARSEC_SUCCESS == parsec_fini(&parsec));
        return EXIT_SUCCESS;
    }

    CHECK(PARSEC_SUCCESS == parsec_tests_context_init(2, PARSEC_TEST_THREAD_SERIALIZED,
                                                      &pargc, &pargv, &parsec, NULL, NULL));
    test_taskpool_keys(parsec);
    CHECK(PARSEC_SUCCESS == parsec_tests_context_fini(&parsec));
    return EXIT_SUCCESS;
}
