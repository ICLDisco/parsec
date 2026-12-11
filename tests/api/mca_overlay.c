/*
 * Copyright (c) 2026      NVIDIA Corporation.  All rights reserved.
 */

/* Coverage for the overlay a configuration makes over the MCA parameters: what a
 * lookup returns from the overlay, from its parent and from the parameter itself, how
 * the values are parsed, what is left out, and that the indices of the parameters are
 * packed. It registers four parameters of its own, one of each type.
 *
 * Usage: mca_overlay [nowarn|warnkey|warnvalue]
 *
 *   (no mode)  everything above, the overlays are built without warnings
 *   nowarn     keys and values that fit raise no warning
 *   warnkey    a key that is not an MCA parameter is reported
 *   warnvalue  a value that does not fit the type of its parameter is reported
 *
 * The warnings are on the output: the tests that look for them are in Testings.cmake.
 */

#include "parsec/runtime.h"
#undef NDEBUG
#include <stdio.h>
#include <stdlib.h>
#include <string.h>

#include "parsec/utils/mca_param.h"
#include "parsec/utils/mca_overlay.h"

#define CHECK(condition)                                                    \
    do {                                                                    \
        if( !(condition) ) {                                                \
            fprintf(stderr, "%s:%d: check failed: %s\n",                    \
                    __FILE__, __LINE__, #condition);                        \
            exit(EXIT_FAILURE);                                             \
        }                                                                   \
    } while(0)

static int default_int = 5;
static int register_int(void)
{
    return parsec_mca_param_reg_int_name("test", "overlay_int", "An integer of the overlay test",
                                         false, false, 5, &default_int);
}

static size_t default_sizet = 7;
static int register_sizet(void)
{
    return parsec_mca_param_reg_sizet_name("test", "overlay_sizet", "An unsigned integer of the overlay test",
                                           false, false, 7, &default_sizet);
}

static char *default_string = NULL;
static int register_string(void)
{
    return parsec_mca_param_reg_string_name("test", "overlay_string", "A string of the overlay test",
                                            false, false, "default", &default_string);
}

static intptr_t default_intptr = 11;
static int register_intptr(void)
{
    return parsec_mca_param_reg_intptr_name("test", "overlay_intptr", "A handle-sized integer of the overlay test",
                                            false, false, 11, &default_intptr);
}

static parsec_config_t *config_with(const char *key, const char *value)
{
    parsec_config_t *config = NULL;
    CHECK(PARSEC_SUCCESS == parsec_config_create(&config));
    CHECK(PARSEC_SUCCESS == parsec_config_set(config, key, value));
    return config;
}

static int int_of(const parsec_mca_overlay_t *overlay, int index)
{
    int value = -1;
    CHECK(PARSEC_SUCCESS == parsec_mca_overlay_lookup_int(overlay, index, &value));
    return value;
}

static size_t sizet_of(const parsec_mca_overlay_t *overlay, int index)
{
    size_t value = 0;
    CHECK(PARSEC_SUCCESS == parsec_mca_overlay_lookup_sizet(overlay, index, &value));
    return value;
}

static intptr_t intptr_of(const parsec_mca_overlay_t *overlay, int index)
{
    intptr_t value = 0;
    CHECK(PARSEC_SUCCESS == parsec_mca_overlay_lookup_intptr(overlay, index, &value));
    return value;
}

/* Compares the string, and frees it */
static int string_is(const parsec_mca_overlay_t *overlay, int index, const char *expected)
{
    char *value = NULL;
    int same;
    CHECK(PARSEC_SUCCESS == parsec_mca_overlay_lookup_string(overlay, index, &value));
    same = (NULL != value) && (0 == strcmp(expected, value));
    free(value);
    return same;
}

int main(int argc, char **argv)
{
    parsec_context_t *parsec;
    parsec_mca_overlay_t *overlay = NULL, *parent = NULL;
    parsec_config_t *config;
    int index_int, index_sizet, index_string, index_intptr, count;

    CHECK(NULL != (parsec = parsec_init(1, NULL, NULL)));
    index_int = register_int();
    index_sizet = register_sizet();
    index_string = register_string();
    index_intptr = register_intptr();
    CHECK((index_int >= 0) && (index_sizet >= 0) && (index_string >= 0) && (index_intptr >= 0));

    if( argc > 1 ) {
        const char *key, *value;
        if( 0 == strcmp(argv[1], "nowarn") ) {
            key = "test_overlay_int"; value = "9";
        } else if( 0 == strcmp(argv[1], "warnkey") ) {
            key = "no_such_parameter"; value = "1";
        } else if( 0 == strcmp(argv[1], "warnvalue") ) {
            key = "test_overlay_int"; value = "wide";
        } else {
            fprintf(stderr, "Usage: %s [nowarn|warnkey|warnvalue]\n", argv[0]);
            return EXIT_FAILURE;
        }
        config = config_with(key, value);
        CHECK(PARSEC_SUCCESS == parsec_mca_overlay_create(config, "the test", 1, &overlay));
        CHECK(PARSEC_SUCCESS == parsec_config_free(&config));
        parsec_mca_overlay_destroy(&overlay);
        CHECK(PARSEC_SUCCESS == parsec_fini(&parsec));
        return EXIT_SUCCESS;
    }

    /* The indices are packed: the parameters of a registry are in an array of its size, and
     * registering again does not move them */
    count = parsec_mca_param_count();
    CHECK((index_int < count) && (index_sizet < count) && (index_string < count) && (index_intptr < count));
    CHECK(index_int + 1 == index_sizet);
    CHECK(index_sizet + 1 == index_string);
    CHECK(index_string + 1 == index_intptr);
    CHECK(index_int == register_int());
    CHECK(count == parsec_mca_param_count());

    /* No overlay, no value: the MCA parameter */
    CHECK(5 == int_of(NULL, index_int));
    CHECK(7 == sizet_of(NULL, index_sizet));
    CHECK(string_is(NULL, index_string, "default"));
    CHECK(11 == intptr_of(NULL, index_intptr));
    CHECK(!parsec_mca_overlay_is_set(NULL, index_int));
    CHECK(PARSEC_SUCCESS == parsec_mca_overlay_create(NULL, "the test", 0, &overlay));
    CHECK(NULL == overlay);

    /* The values of a configuration, with what is wrong with some of them left out */
    CHECK(PARSEC_SUCCESS == parsec_config_create(&config));
    CHECK(PARSEC_SUCCESS == parsec_mca_overlay_create(config, "the test", 0, &overlay));
    CHECK(NULL == overlay);  /* nothing in it */
    CHECK(PARSEC_SUCCESS == parsec_config_set(config, "test_overlay_int", "0x10"));
    CHECK(PARSEC_SUCCESS == parsec_config_set(config, "test_overlay_sizet", "4096"));
    CHECK(PARSEC_SUCCESS == parsec_config_set(config, "test_overlay_string", "from the object"));
    CHECK(PARSEC_SUCCESS == parsec_config_set_intptr(config, "test_overlay_intptr", (intptr_t)-3));
    CHECK(PARSEC_SUCCESS == parsec_config_set(config, "no_such_parameter", "1"));
    CHECK(PARSEC_SUCCESS == parsec_mca_overlay_create(config, "the test", 0, &overlay));
    CHECK(NULL != overlay);
    CHECK(16 == int_of(overlay, index_int));
    CHECK(4096 == sizet_of(overlay, index_sizet));
    CHECK(string_is(overlay, index_string, "from the object"));
    CHECK(-3 == intptr_of(overlay, index_intptr));
    CHECK(parsec_mca_overlay_is_set(overlay, index_int));
    /* The parameters are not touched */
    CHECK(5 == int_of(NULL, index_int));
    CHECK(string_is(NULL, index_string, "default"));
    /* What is not a parameter has no index: out of the overlay, or out of the registry */
    CHECK(!parsec_mca_overlay_is_set(overlay, -1));
    CHECK(!parsec_mca_overlay_is_set(overlay, count + 100));
    /* A lookup for another type than the parameter's fails */
    {
        char *text = NULL;
        size_t number = 0;
        CHECK(PARSEC_SUCCESS != parsec_mca_overlay_lookup_string(overlay, index_int, &text));
        CHECK(PARSEC_SUCCESS != parsec_mca_overlay_lookup_sizet(overlay, index_string, &number));
        CHECK(PARSEC_SUCCESS != parsec_mca_overlay_lookup_intptr(overlay, index_int, &(intptr_t){0}));
        CHECK(PARSEC_SUCCESS != parsec_mca_overlay_lookup_int(overlay, index_intptr, &(int){0}));
    }
    parsec_mca_overlay_destroy(&overlay);
    CHECK(NULL == overlay);
    parsec_mca_overlay_destroy(&overlay);  /* twice is fine */

    /* A value that does not fit the type is left out: the parameter keeps its value */
    CHECK(PARSEC_SUCCESS == parsec_config_set(config, "test_overlay_int", "wide"));
    CHECK(PARSEC_SUCCESS == parsec_config_set(config, "test_overlay_sizet", "-1"));
    CHECK(PARSEC_SUCCESS == parsec_mca_overlay_create(config, "the test", 0, &overlay));
    CHECK(5 == int_of(overlay, index_int));
    CHECK(7 == sizet_of(overlay, index_sizet));
    CHECK(!parsec_mca_overlay_is_set(overlay, index_int));
    CHECK(!parsec_mca_overlay_is_set(overlay, index_sizet));
    CHECK(string_is(overlay, index_string, "from the object"));
    parsec_mca_overlay_destroy(&overlay);
    CHECK(PARSEC_SUCCESS == parsec_config_set(config, "test_overlay_int", "99999999999"));
    CHECK(PARSEC_SUCCESS == parsec_config_set(config, "test_overlay_sizet", "12 and more"));
    CHECK(PARSEC_SUCCESS == parsec_mca_overlay_create(config, "the test", 0, &overlay));
    CHECK(5 == int_of(overlay, index_int));
    CHECK(7 == sizet_of(overlay, index_sizet));
    parsec_mca_overlay_destroy(&overlay);
    /* An integer as wide as a pointer: decimal or hexadecimal, negative or not; what does not fit is left out */
    CHECK(PARSEC_SUCCESS == parsec_config_set(config, "test_overlay_intptr", "0x7fffffff"));
    CHECK(PARSEC_SUCCESS == parsec_mca_overlay_create(config, "the test", 0, &overlay));
    CHECK(0x7fffffff == intptr_of(overlay, index_intptr));
    parsec_mca_overlay_destroy(&overlay);
    CHECK(PARSEC_SUCCESS == parsec_config_set(config, "test_overlay_intptr", "12 and more"));
    CHECK(PARSEC_SUCCESS == parsec_mca_overlay_create(config, "the test", 0, &overlay));
    CHECK(11 == intptr_of(overlay, index_intptr));
    CHECK(!parsec_mca_overlay_is_set(overlay, index_intptr));
    parsec_mca_overlay_destroy(&overlay);
    CHECK(PARSEC_SUCCESS == parsec_config_set(config, "test_overlay_intptr", "99999999999999999999999"));
    CHECK(PARSEC_SUCCESS == parsec_mca_overlay_create(config, "the test", 0, &overlay));
    CHECK(11 == intptr_of(overlay, index_intptr));
    parsec_mca_overlay_destroy(&overlay);
    CHECK(PARSEC_SUCCESS == parsec_config_free(&config));

    /* The parameter itself: set and unset, and the value an environment variable gives */
    CHECK(PARSEC_SUCCESS == parsec_mca_param_set_intptr(index_intptr, (intptr_t)-7));
    CHECK(-7 == intptr_of(NULL, index_intptr));
    CHECK(PARSEC_SUCCESS == parsec_mca_param_unset(index_intptr));
    CHECK(11 == intptr_of(NULL, index_intptr));
    {
        intptr_t from_env = 0;
        CHECK(0 == setenv("PARSEC_MCA_test_overlay_envptr", "0x20", 1));
        CHECK(parsec_mca_param_reg_intptr_name("test", "overlay_envptr", "Given by the environment",
                                               false, false, 1, &from_env) >= 0);
        CHECK(0x20 == from_env);
        unsetenv("PARSEC_MCA_test_overlay_envptr");
    }

    /* The lookup goes from the overlay to its parent, then to the parameter */
    config = config_with("test_overlay_int", "1");
    CHECK(PARSEC_SUCCESS == parsec_config_set(config, "test_overlay_string", "from the parent"));
    CHECK(PARSEC_SUCCESS == parsec_mca_overlay_create(config, "the parent", 0, &parent));
    CHECK(PARSEC_SUCCESS == parsec_config_free(&config));
    config = config_with("test_overlay_int", "2");
    CHECK(PARSEC_SUCCESS == parsec_mca_overlay_create(config, "the child", 0, &overlay));
    CHECK(PARSEC_SUCCESS == parsec_config_free(&config));
    CHECK(2 == int_of(overlay, index_int));
    CHECK(string_is(overlay, index_string, "default"));     /* not linked yet */
    parsec_mca_overlay_set_parent(overlay, parent);
    CHECK(2 == int_of(overlay, index_int));                 /* the child first */
    CHECK(1 == int_of(parent, index_int));
    CHECK(string_is(overlay, index_string, "from the parent"));
    CHECK(7 == sizet_of(overlay, index_sizet));             /* nobody: the parameter */
    CHECK(parsec_mca_overlay_is_set(overlay, index_string));
    CHECK(!parsec_mca_overlay_is_set(overlay, index_sizet));
    CHECK(!parsec_mca_overlay_is_set(parent, index_sizet));
    parsec_mca_overlay_set_parent(overlay, NULL);
    CHECK(string_is(overlay, index_string, "default"));
    parsec_mca_overlay_destroy(&overlay);
    parsec_mca_overlay_destroy(&parent);

    /* What a parameter registered after the overlay was built does not get from it */
    config = config_with("test_overlay_late", "3");
    CHECK(PARSEC_SUCCESS == parsec_mca_overlay_create(config, "the test", 0, &overlay));
    CHECK(NULL != overlay);
    {
        int late_default = 4;
        int index_late = parsec_mca_param_reg_int_name("test", "overlay_late", "Registered late",
                                                       false, false, 4, &late_default);
        CHECK(index_late >= 0);
        CHECK(4 == int_of(overlay, index_late));
        CHECK(!parsec_mca_overlay_is_set(overlay, index_late));
        parsec_mca_overlay_destroy(&overlay);
        /* a new overlay does */
        CHECK(PARSEC_SUCCESS == parsec_mca_overlay_create(config, "the test", 0, &overlay));
        CHECK(3 == int_of(overlay, index_late));
        CHECK(!parsec_mca_overlay_is_set(overlay, index_int));
    }
    parsec_mca_overlay_destroy(&overlay);
    CHECK(PARSEC_SUCCESS == parsec_config_free(&config));

    /* A parameter that is deregistered keeps its slot: the others do not move, nothing finds it,
     * and registering the name again gives a new slot */
    {
        int late_default = 4, again_default = 0, before = parsec_mca_param_count();
        int index_gone = parsec_mca_param_reg_int_name("test", "overlay_gone", "Deregistered",
                                                       false, false, 4, &late_default);
        int index_again, value = -1;
        parsec_list_t *info = NULL;
        parsec_mca_param_type_t type;

        CHECK(index_gone == before);
        CHECK(before + 1 == parsec_mca_param_count());
        CHECK(index_gone == parsec_mca_param_find_full_name("test_overlay_gone", &type));
        CHECK(PARSEC_SUCCESS == parsec_mca_param_deregister(index_gone));
        CHECK(before + 1 == parsec_mca_param_count());
        CHECK(PARSEC_ERR_NOT_FOUND == parsec_mca_param_find_full_name("test_overlay_gone", NULL));
        CHECK(PARSEC_ERROR == parsec_mca_param_find("test", "overlay", "gone"));
        CHECK(PARSEC_SUCCESS != parsec_mca_param_lookup_int(index_gone, &value));
        CHECK(PARSEC_ERROR == parsec_mca_param_deregister(index_gone));  /* once */
        CHECK(PARSEC_ERROR == parsec_mca_param_deregister(-1));
        CHECK(PARSEC_ERROR == parsec_mca_param_deregister(parsec_mca_param_count()));
        CHECK(PARSEC_ERROR == parsec_mca_param_unset(index_gone));
        /* the ones around it are untouched, and the registry can still be walked */
        CHECK(index_int == register_int());
        CHECK(5 == int_of(NULL, index_int));
        CHECK(PARSEC_SUCCESS == parsec_mca_param_dump(&info, true));
        parsec_mca_param_dump_release(info);
        config = config_with("test_overlay_gone", "3");
        CHECK(PARSEC_SUCCESS == parsec_mca_overlay_create(config, "the test", 0, &overlay));
        CHECK(!parsec_mca_overlay_is_set(overlay, index_gone));
        parsec_mca_overlay_destroy(&overlay);
        CHECK(PARSEC_SUCCESS == parsec_config_free(&config));
        index_again = parsec_mca_param_reg_int_name("test", "overlay_gone", "Registered again",
                                                    false, false, 6, &again_default);
        CHECK(index_again == before + 1);
        CHECK(6 == again_default);
        CHECK(index_again == parsec_mca_param_find_full_name("test_overlay_gone", NULL));
    }

    /* Which parameters exist depends on the registry: once it is down, there is nothing to
     * compare with, hence no overlay and no warning */
    CHECK(PARSEC_SUCCESS == parsec_fini(&parsec));
    config = config_with("test_overlay_int", "3");
    CHECK(PARSEC_SUCCESS == parsec_mca_overlay_create(config, "the test", 1, &overlay));
    CHECK(NULL == overlay);
    CHECK(PARSEC_SUCCESS == parsec_config_free(&config));
    return EXIT_SUCCESS;
}
