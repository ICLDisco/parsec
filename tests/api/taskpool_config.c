/*
 * Copyright (c) 2026      NVIDIA Corporation.  All rights reserved.
 */

/* Coverage for parsec_taskpool_set_config() and parsec_taskpool_get_config(),
 * on a PTG taskpool: what the keys give to the MCA parameters when the taskpool is
 * added to its context, that the taskpool owns its copy, and that it can not change
 * once the taskpool is in a context.
 *
 * The parameter the tests give a value to is dtd_window_size: registered by every
 * context, and no PTG taskpool reads it, so what is looked at is what the overlay of
 * the taskpool holds, as the code that reads a parameter sees it. The one that a PTG
 * taskpool does read, runtime_comm_coll_bcast, is only there in a build that
 * distributes the taskpools.
 *
 * Usage: taskpool_config [nowarn|warnkey|warnvalue|scheduler|context] [-- <parsec parameters>]
 *
 *   (no mode)  the keys of the taskpools
 *   scheduler  the scheduler is the one the MCA parameter mca_sched selects (run with
 *              "-- --mca mca_sched lfq")
 *   nowarn     keys that name registered MCA parameters raise no warning
 *   warnkey    a key that is not an MCA parameter is reported, and kept
 *   warnvalue  a value that does not fit the MCA parameter is reported, and kept
 *   context    the keys of the context, and of the taskpools over them; its key
 *              mca_sched selects the scheduler, over the MCA parameter (run with
 *              "-- --mca mca_sched lfq", the key is gd)
 *
 * The warnings are on the output: the tests that look for them are in Testings.cmake.
 */

#include "parsec/runtime.h"
#undef NDEBUG
#include <stdio.h>
#include <stdlib.h>
#include <string.h>

#include "parsec/parsec_internal.h"
#include "parsec/data_distribution.h"
#include "parsec/data_dist/matrix/two_dim_rectangle_cyclic.h"
#include "parsec/utils/mca_param.h"
#include "parsec/utils/mca_overlay.h"
#include "parsec/scheduling.h"
#include "parsec/mca/sched/sched.h"
#include "tests/tests_runtime.h"
#include "touch.h"

#define CHECK(condition)                                                    \
    do {                                                                    \
        if( !(condition) ) {                                                \
            fprintf(stderr, "%s:%d: check failed: %s\n",                    \
                    __FILE__, __LINE__, #condition);                        \
            exit(EXIT_FAILURE);                                             \
        }                                                                   \
    } while(0)

#define KEY "dtd_window_size"

extern int touch_finalize(void);
extern parsec_taskpool_t* touch_initialize(int block, int n);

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

static parsec_config_t *config_with(const char *key, const char *value)
{
    parsec_config_t *config = NULL;
    CHECK(PARSEC_SUCCESS == parsec_config_create(&config));
    CHECK(PARSEC_SUCCESS == parsec_config_set(config, key, value));
    return config;
}

/* What the taskpool gives to the parameter, as the code that reads it sees it, or -1 if it gives
 * nothing: the value is then the one of the MCA parameter */
static int given(parsec_taskpool_t *tp, const char *name)
{
    const parsec_mca_overlay_t *overlay = parsec_taskpool_get_overlay(tp);
    int index = parsec_mca_param_find_full_name(name, NULL), value = -1;

    CHECK(index >= 0);
    if( !parsec_mca_overlay_is_set(overlay, index) ) {
        return -1;
    }
    CHECK(PARSEC_SUCCESS == parsec_mca_overlay_lookup_int(overlay, index, &value));
    return value;
}

static void taskpool_release(parsec_taskpool_t *tp)
{
    touch_finalize();
    parsec_taskpool_free(tp);
}

/* Runs the taskpool, which is in the context, and releases it */
static void taskpool_run_and_release(parsec_context_t *parsec, parsec_taskpool_t *tp)
{
    CHECK(PARSEC_SUCCESS == parsec_context_start(parsec));
    CHECK(PARSEC_SUCCESS == parsec_context_wait(parsec));
    CHECK(PARSEC_SUCCESS == parsec_context_remove_taskpool(tp));
    taskpool_release(tp);
}

static void test_warnings(const char *mode)
{
    parsec_taskpool_t *tp;
    parsec_config_t *config, *copy;
    const char *key, *value;

    if( 0 == strcmp(mode, "nowarn") ) {
        key = KEY; value = "64";                          /* a parameter, not one of a PTG taskpool */
    } else if( 0 == strcmp(mode, "warnkey") ) {
        key = "no_such_parameter"; value = "1";           /* not a parameter */
    } else {
        key = KEY; value = "wide";                        /* an integer parameter */
    }
    tp = touch_initialize(10, 100);
    config = config_with(key, value);
    CHECK(PARSEC_SUCCESS == parsec_taskpool_set_config(tp, config));
    CHECK(PARSEC_SUCCESS == parsec_config_free(&config));
    CHECK(PARSEC_SUCCESS == parsec_taskpool_get_config(tp, &copy));
    CHECK(1 == count_of(copy));
    CHECK(0 == strcmp(value, value_of(copy, key)));
    CHECK(PARSEC_SUCCESS == parsec_config_free(&copy));
    taskpool_release(tp);
}

static void test_taskpool_keys(parsec_context_t *parsec)
{
    parsec_taskpool_t *tp;
    parsec_config_t *config, *copy;

    /* Nothing attached: an empty configuration; bad arguments are refused */
    tp = touch_initialize(10, 100);
    CHECK(PARSEC_SUCCESS == parsec_taskpool_get_config(tp, &copy));
    CHECK(0 == count_of(copy));
    CHECK(PARSEC_SUCCESS == parsec_config_free(&copy));
    CHECK(PARSEC_ERR_BAD_PARAM == parsec_taskpool_get_config(tp, NULL));
    CHECK(PARSEC_ERR_BAD_PARAM == parsec_taskpool_get_config(NULL, &copy));
    CHECK(PARSEC_ERR_BAD_PARAM == parsec_taskpool_set_config(tp, NULL));
    config = config_with(KEY, "1");
    CHECK(PARSEC_ERR_BAD_PARAM == parsec_taskpool_set_config(NULL, config));
    CHECK(PARSEC_SUCCESS == parsec_config_free(&config));
    CHECK(PARSEC_SUCCESS == parsec_context_add_taskpool(parsec, tp));
    CHECK(-1 == given(tp, KEY));
    taskpool_run_and_release(parsec, tp);

    /* The keys give their values when the taskpool is added, and the taskpool owns what it was given */
    tp = touch_initialize(10, 100);
    config = config_with(KEY, "2");
    CHECK(PARSEC_SUCCESS == parsec_config_set(config, "other", "value"));
    CHECK(PARSEC_SUCCESS == parsec_taskpool_set_config(tp, config));
    CHECK(PARSEC_SUCCESS == parsec_config_set(config, KEY, "0"));
    CHECK(PARSEC_SUCCESS == parsec_config_free(&config));
    CHECK(PARSEC_SUCCESS == parsec_taskpool_get_config(tp, &copy));
    CHECK(2 == count_of(copy));
    CHECK(0 == strcmp("2", value_of(copy, KEY)));
    CHECK(0 == strcmp("value", value_of(copy, "other")));
    CHECK(PARSEC_SUCCESS == parsec_config_set(copy, KEY, "1"));
    CHECK(PARSEC_SUCCESS == parsec_config_free(&copy));
    CHECK(PARSEC_SUCCESS == parsec_taskpool_get_config(tp, &copy));
    CHECK(0 == strcmp("2", value_of(copy, KEY)));
    CHECK(PARSEC_SUCCESS == parsec_config_free(&copy));
    CHECK(PARSEC_SUCCESS == parsec_context_add_taskpool(parsec, tp));
    CHECK(2 == given(tp, KEY));
    taskpool_run_and_release(parsec, tp);

    /* A new configuration replaces the previous one as a whole: a key it does not have gives nothing */
    tp = touch_initialize(10, 100);
    config = config_with(KEY, "3");
    CHECK(PARSEC_SUCCESS == parsec_taskpool_set_config(tp, config));
    CHECK(PARSEC_SUCCESS == parsec_config_free(&config));
    config = config_with("other", "value");
    CHECK(PARSEC_SUCCESS == parsec_taskpool_set_config(tp, config));
    CHECK(PARSEC_SUCCESS == parsec_config_free(&config));
    CHECK(PARSEC_SUCCESS == parsec_taskpool_get_config(tp, &copy));
    CHECK(1 == count_of(copy));
    CHECK(NULL == value_of(copy, KEY));
    CHECK(PARSEC_SUCCESS == parsec_config_free(&copy));
    CHECK(PARSEC_SUCCESS == parsec_context_add_taskpool(parsec, tp));
    CHECK(-1 == given(tp, KEY));
    taskpool_run_and_release(parsec, tp);

    /* An invalid value is ignored */
    tp = touch_initialize(10, 100);
    config = config_with(KEY, "wide");
    CHECK(PARSEC_SUCCESS == parsec_taskpool_set_config(tp, config));
    CHECK(PARSEC_SUCCESS == parsec_config_free(&config));
    CHECK(PARSEC_SUCCESS == parsec_context_add_taskpool(parsec, tp));
    CHECK(-1 == given(tp, KEY));
    taskpool_run_and_release(parsec, tp);

    /* What the runtime decides for every taskpool, if it distributes them: the broadcasts. What the
     * owner of the taskpool set in the field wins over the keys. */
    if( parsec_mca_param_find_full_name("runtime_comm_coll_bcast", NULL) >= 0 ) {
        static const struct { const char *value; int topology; } cases[] = {
            { "0", PARSEC_BCAST_TOPOLOGY_STAR }, { "1", PARSEC_BCAST_TOPOLOGY_CHAIN },
            { "2", PARSEC_BCAST_TOPOLOGY_BINOMIAL }, { "7", PARSEC_BCAST_TOPOLOGY_DEFAULT },
            { "star", PARSEC_BCAST_TOPOLOGY_DEFAULT }
        };
        for( size_t i = 0; i < sizeof(cases) / sizeof(cases[0]); i++ ) {
            tp = touch_initialize(10, 100);
            config = config_with("runtime_comm_coll_bcast", cases[i].value);
            CHECK(PARSEC_SUCCESS == parsec_taskpool_set_config(tp, config));
            CHECK(PARSEC_SUCCESS == parsec_config_free(&config));
            CHECK(PARSEC_BCAST_TOPOLOGY_DEFAULT == tp->bcast_topology);  /* not before */
            CHECK(PARSEC_SUCCESS == parsec_context_add_taskpool(parsec, tp));
            CHECK(cases[i].topology == tp->bcast_topology);
            taskpool_run_and_release(parsec, tp);
        }
        tp = touch_initialize(10, 100);
        tp->bcast_topology = PARSEC_BCAST_TOPOLOGY_STAR;
        config = config_with("runtime_comm_coll_bcast", "2");
        CHECK(PARSEC_SUCCESS == parsec_taskpool_set_config(tp, config));
        CHECK(PARSEC_SUCCESS == parsec_config_free(&config));
        CHECK(PARSEC_SUCCESS == parsec_context_add_taskpool(parsec, tp));
        CHECK(PARSEC_BCAST_TOPOLOGY_STAR == tp->bcast_topology);
        taskpool_run_and_release(parsec, tp);
    }

    /* Too late once the taskpool is started, which is for good; a refused call changes nothing,
     * and the keys can still be read */
    tp = touch_initialize(10, 100);
    CHECK(0 == (tp->flags & PARSEC_TASKPOOL_FLAG_STARTED));
    config = config_with(KEY, "1");
    CHECK(PARSEC_SUCCESS == parsec_taskpool_set_config(tp, config));
    CHECK(0 == (tp->flags & PARSEC_TASKPOOL_FLAG_STARTED));  /* configuring does not start it */
    CHECK(PARSEC_SUCCESS == parsec_context_add_taskpool(parsec, tp));
    CHECK(tp->flags & PARSEC_TASKPOOL_FLAG_STARTED);
    CHECK(PARSEC_SUCCESS == parsec_config_set(config, KEY, "2"));
    CHECK(PARSEC_SUCCESS == parsec_config_set(config, "added_too_late", "yes"));
    CHECK(PARSEC_ERR_NOT_SUPPORTED == parsec_taskpool_set_config(tp, config));
    CHECK(1 == given(tp, KEY));
    CHECK(PARSEC_SUCCESS == parsec_taskpool_get_config(tp, &copy));
    CHECK(1 == count_of(copy));
    CHECK(0 == strcmp("1", value_of(copy, KEY)));
    CHECK(PARSEC_SUCCESS == parsec_config_free(&copy));
    CHECK(PARSEC_SUCCESS == parsec_context_start(parsec));
    CHECK(PARSEC_SUCCESS == parsec_context_wait(parsec));

    /* Still closed once the taskpool completed, and once it left its context */
    CHECK(PARSEC_ERR_NOT_SUPPORTED == parsec_taskpool_set_config(tp, config));
    CHECK(PARSEC_SUCCESS == parsec_context_remove_taskpool(tp));
    CHECK(tp->flags & PARSEC_TASKPOOL_FLAG_STARTED);
    CHECK(PARSEC_ERR_NOT_SUPPORTED == parsec_taskpool_set_config(tp, config));
    CHECK(1 == given(tp, KEY));
    CHECK(PARSEC_SUCCESS == parsec_taskpool_get_config(tp, &copy));
    CHECK(1 == count_of(copy));
    CHECK(0 == strcmp("1", value_of(copy, KEY)));
    CHECK(PARSEC_SUCCESS == parsec_config_free(&copy));
    CHECK(PARSEC_SUCCESS == parsec_config_free(&config));
    taskpool_release(tp);
}

static const char *scheduler_name(void)
{
    CHECK(NULL != parsec_current_scheduler);
    return parsec_current_scheduler->component->base_version.mca_component_name;
}

/* The context was given KEY = 6, and mca_sched = gd */
static void test_context_keys(parsec_context_t *parsec)
{
    parsec_taskpool_t *tp;
    parsec_config_t *config, *copy;

    /* The scheduler is selected by the key of the context, not by the MCA parameter */
    CHECK(0 == strcmp("gd", scheduler_name()));

    /* A taskpool with no key of its own: the keys of its context */
    tp = touch_initialize(10, 100);
    CHECK(PARSEC_SUCCESS == parsec_context_add_taskpool(parsec, tp));
    CHECK(6 == given(tp, KEY));
    CHECK(PARSEC_SUCCESS == parsec_taskpool_get_config(tp, &copy));  /* but not as its own keys */
    CHECK(0 == count_of(copy));
    CHECK(PARSEC_SUCCESS == parsec_config_free(&copy));
    taskpool_run_and_release(parsec, tp);

    /* Its own keys win, the others of the context are still there */
    tp = touch_initialize(10, 100);
    config = config_with(KEY, "3");
    CHECK(PARSEC_SUCCESS == parsec_taskpool_set_config(tp, config));
    CHECK(PARSEC_SUCCESS == parsec_config_free(&config));
    CHECK(PARSEC_SUCCESS == parsec_context_add_taskpool(parsec, tp));
    CHECK(3 == given(tp, KEY));
    CHECK(2 == given(tp, "dtd_threshold_size"));
    taskpool_run_and_release(parsec, tp);

    /* Keys that give nothing to the parameters of the context leave them */
    tp = touch_initialize(10, 100);
    config = config_with("other", "value");
    CHECK(PARSEC_SUCCESS == parsec_taskpool_set_config(tp, config));
    CHECK(PARSEC_SUCCESS == parsec_config_free(&config));
    CHECK(PARSEC_SUCCESS == parsec_context_add_taskpool(parsec, tp));
    CHECK(6 == given(tp, KEY));
    taskpool_run_and_release(parsec, tp);

    /* The keys of a taskpool are not left behind for the next one */
    tp = touch_initialize(10, 100);
    config = config_with(KEY, "3");
    CHECK(PARSEC_SUCCESS == parsec_taskpool_set_config(tp, config));
    CHECK(PARSEC_SUCCESS == parsec_config_free(&config));
    CHECK(PARSEC_SUCCESS == parsec_context_add_taskpool(parsec, tp));
    taskpool_run_and_release(parsec, tp);
    tp = touch_initialize(10, 100);
    CHECK(PARSEC_SUCCESS == parsec_context_add_taskpool(parsec, tp));
    CHECK(6 == given(tp, KEY));
    taskpool_run_and_release(parsec, tp);
}

int main(int argc, char **argv)
{
    parsec_context_t *parsec = NULL;
    int pargc = 0; char **pargv = NULL;
    const char *mode = ((argc > 1) && (0 != strcmp(argv[1], "--"))) ? argv[1] : NULL;

    for( int i = 1; i < argc; i++ ) {
        if( 0 == strcmp(argv[i], "--") ) {
            pargc = argc - i;
            pargv = argv + i;
            break;
        }
    }
    if( (NULL != mode) && (0 != strcmp(mode, "nowarn")) && (0 != strcmp(mode, "warnkey")) &&
        (0 != strcmp(mode, "warnvalue")) && (0 != strcmp(mode, "context")) && (0 != strcmp(mode, "scheduler")) ) {
        fprintf(stderr, "Usage: %s [nowarn|warnkey|warnvalue|scheduler|context] [-- <parsec parameters>]\n", argv[0]);
        return EXIT_FAILURE;
    }

    if( (NULL != mode) && (0 == strcmp(mode, "context")) ) {
        parsec_config_t *config = config_with(KEY, "6");
        CHECK(PARSEC_SUCCESS == parsec_config_set(config, "dtd_threshold_size", "2"));
        CHECK(PARSEC_SUCCESS == parsec_config_set(config, "mca_sched", "gd"));
        CHECK(NULL != (parsec = parsec_init_config(&pargc, &pargv, config)));
        CHECK(PARSEC_SUCCESS == parsec_config_free(&config));
        test_context_keys(parsec);
        CHECK(PARSEC_SUCCESS == parsec_fini(&parsec));
        return EXIT_SUCCESS;
    }

    CHECK(PARSEC_SUCCESS == parsec_tests_context_init(1, PARSEC_TEST_THREAD_SERIALIZED,
                                                      &pargc, &pargv, &parsec, NULL, NULL));
    if( (NULL != mode) && (0 == strcmp(mode, "scheduler")) ) {
        CHECK(0 == strcmp("lfq", scheduler_name()));
    } else if( NULL != mode ) {
        test_warnings(mode);
    } else {
        test_taskpool_keys(parsec);
    }
    CHECK(PARSEC_SUCCESS == parsec_tests_context_fini(&parsec));
    return EXIT_SUCCESS;
}
