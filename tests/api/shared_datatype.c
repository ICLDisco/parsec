/*
 * Copyright (c) 2026      NVIDIA Corporation.  All rights reserved.
 */

/* parsec_type_get_shared(), parsec_type_retain() and parsec_type_free():
 * a datatype is freed only when its last owner frees it, and the matrix
 * datatypes of the same layout are the same datatype.
 */

#include "parsec.h"
#include "parsec/datatype.h"
#include "parsec/data_dist/matrix/matrix.h"
#include "tests/tests_runtime.h"
#include <stdio.h>

static int failures = 0;
static int creations = 0;

static void check(int condition, const char *what)
{
    if( !condition ) {
        fprintf(stderr, "FAILED: %s\n", what);
        failures++;
    }
}

static int create_contiguous(parsec_datatype_t *type, const void *key)
{
    creations++;
    return parsec_type_create_contiguous(*(const int*)key, parsec_datatype_double_t, type);
}

static int alive(parsec_datatype_t type, int expected_size)
{
    int size = -1;
    return (PARSEC_SUCCESS == parsec_type_size(type, &size)) && (expected_size == size);
}

static void test_keyed(void)
{
    parsec_datatype_t first, second, other;
    int four = 4, eight = 8;

    check(PARSEC_SUCCESS == parsec_type_get_shared(&first, &four, sizeof(four), create_contiguous),
          "create a keyed datatype");
    check(PARSEC_SUCCESS == parsec_type_get_shared(&second, &four, sizeof(four), create_contiguous),
          "find a keyed datatype");
    check(first == second && 1 == creations, "the same key gives the same datatype");
    check(PARSEC_SUCCESS == parsec_type_get_shared(&other, &eight, sizeof(eight), create_contiguous),
          "create another keyed datatype");
    check(first != other, "another key gives another datatype");

    parsec_type_free(&second);
    check(PARSEC_DATATYPE_NULL == second, "free resets the handle of its owner");
    check(alive(first, 4 * sizeof(double)), "a datatype with an owner left is not freed");
    parsec_type_free(&first);
    parsec_type_free(&other);

    /* the key was unregistered with its last owner */
    check(PARSEC_SUCCESS == parsec_type_get_shared(&first, &four, sizeof(four), create_contiguous),
          "create a keyed datatype again");
    check(3 == creations, "a freed key is created again");
    parsec_type_free(&first);
}

static void test_retain(void)
{
    parsec_datatype_t type, copy;

    check(PARSEC_SUCCESS == parsec_type_create_contiguous(3, parsec_datatype_double_t, &type),
          "create a datatype");
    copy = type;
    parsec_type_retain(type);
    parsec_type_retain(type);
    parsec_type_free(&copy);
    copy = type;
    parsec_type_free(&copy);
    check(alive(type, 3 * sizeof(double)), "a retained datatype is freed by its last owner only");
    parsec_type_free(&type);
}

static void test_matrix_layouts(void)
{
    parsec_datatype_t full, full_resized, full_diag, lower, lower_diag, wide;
    ptrdiff_t extent;

    parsec_matrix_shared_datatype(&full, parsec_datatype_double_t, PARSEC_MATRIX_FULL, 1, 4, 3, 10, -1, &extent);
    check(((3 - 1) * 10 + 4) * (ptrdiff_t)sizeof(double) == extent, "the extent of a shared datatype");
    parsec_matrix_shared_datatype(&full_diag, parsec_datatype_double_t, PARSEC_MATRIX_FULL, 0, 4, 3, 10, -1, &extent);
    parsec_matrix_shared_datatype(&full_resized, parsec_datatype_double_t, PARSEC_MATRIX_FULL, 1, 4, 3, 10, 7, &extent);
    parsec_matrix_shared_datatype(&lower, parsec_datatype_double_t, PARSEC_MATRIX_LOWER, 1, 4, 3, 10, -1, &extent);
    parsec_matrix_shared_datatype(&lower_diag, parsec_datatype_double_t, PARSEC_MATRIX_LOWER, 0, 4, 3, 10, -1, &extent);
    parsec_matrix_shared_datatype(&wide, parsec_datatype_double_t, PARSEC_MATRIX_FULL, 1, 4, 3, 11, -1, &extent);
    check(full == full_diag, "diag does not change a full datatype");
    check(full != full_resized, "resized changes a full datatype");
    check(full != lower && lower != lower_diag, "uplo and diag change a triangular datatype");
    check(full != wide, "ld changes a datatype");
    parsec_type_free(&full);
    parsec_type_free(&full_diag);
    parsec_type_free(&full_resized);
    parsec_type_free(&lower);
    parsec_type_free(&lower_diag);
    parsec_type_free(&wide);
}

int main(int argc, char **argv)
{
    parsec_context_t *context;
    int rank, world, rc;

    rc = parsec_tests_context_init(1, PARSEC_TEST_THREAD_SERIALIZED, &argc, &argv, &context, &rank, &world);
    PARSEC_CHECK_ERROR(rc, "parsec_tests_context_init");
    test_keyed();
    test_retain();
    test_matrix_layouts();
    rc = parsec_tests_context_fini(&context);
    PARSEC_CHECK_ERROR(rc, "parsec_tests_context_fini");
    return 0 != failures;
}
