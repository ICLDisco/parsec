/*
 * Copyright (c) 2026      NVIDIA Corporation.  All rights reserved.
 */

/* A datatype is freed by its last owner (parsec_type_retain(),
 * parsec_type_free()), the predefined datatypes are never freed, and in MPI
 * builds a datatype goes to and from MPI (parsec_type_to_mpi(),
 * parsec_type_from_mpi()).
 */

#include "parsec.h"
#include "parsec/datatype.h"
#include "tests/tests_runtime.h"
#include <stdio.h>

static int failures = 0;

static void check(int condition, const char *what)
{
    if( !condition ) {
        fprintf(stderr, "FAILED: %s\n", what);
        failures++;
    }
}

static int has_size(parsec_datatype_t type, int expected)
{
    int size = -1;
    return (PARSEC_SUCCESS == parsec_type_size(type, &size)) && (expected == size);
}

static void test_predefined(void)
{
    parsec_datatype_t type = parsec_datatype_double_t;

    check(has_size(parsec_datatype_double_t, (int)sizeof(double)), "the size of a predefined datatype");
    check(PARSEC_SUCCESS == parsec_type_retain(type), "retain a predefined datatype");
    check(PARSEC_SUCCESS == parsec_type_free(&type), "free a predefined datatype");
    check(PARSEC_DATATYPE_NULL == type, "free resets the handle of a predefined datatype");
    check(has_size(parsec_datatype_double_t, (int)sizeof(double)), "a predefined datatype is never freed");

    type = PARSEC_DATATYPE_NULL;
    check(PARSEC_SUCCESS == parsec_type_free(&type), "free PARSEC_DATATYPE_NULL");
    check(PARSEC_DATATYPE_NULL != PARSEC_DATATYPE_PACKED, "PARSEC_DATATYPE_PACKED is a datatype");
}

static void test_references(void)
{
    parsec_datatype_t type, copy;

    check(PARSEC_SUCCESS == parsec_type_create_contiguous(4, parsec_datatype_double_t, &type),
          "create a datatype");
    check(PARSEC_DATATYPE_NULL != type, "the backend builds derived datatypes");
    copy = type;
    parsec_type_retain(type);
    check(PARSEC_SUCCESS == parsec_type_free(&copy), "drop one of two references");
    check(PARSEC_DATATYPE_NULL == copy, "free resets the handle of its caller");
    check(has_size(type, 4 * (int)sizeof(double)), "a datatype with an owner left is not freed");
    check(PARSEC_SUCCESS == parsec_type_free(&type), "drop the last reference");
    check(PARSEC_DATATYPE_NULL == type, "free resets the handle of the last owner");
}

#if defined(PARSEC_HAVE_MPI)
static void test_mpi(void)
{
    parsec_datatype_t type;
    MPI_Datatype mpi_type;

    check(MPI_DOUBLE == parsec_type_to_mpi(parsec_datatype_double_t), "to_mpi of a predefined datatype");
    check(MPI_DATATYPE_NULL == parsec_type_to_mpi(PARSEC_DATATYPE_NULL), "to_mpi of PARSEC_DATATYPE_NULL");
    check((PARSEC_SUCCESS == parsec_type_from_mpi(MPI_DOUBLE, &type)) && (parsec_datatype_double_t == type),
          "from_mpi of an MPI predefined datatype gives its PaRSEC counterpart");

    MPI_Type_contiguous(3, MPI_INT, &mpi_type);
    MPI_Type_commit(&mpi_type);
    check(PARSEC_SUCCESS == parsec_type_from_mpi(mpi_type, &type), "from_mpi of a derived datatype");
    check(mpi_type != parsec_type_to_mpi(type), "from_mpi keeps a duplicate");
    MPI_Type_free(&mpi_type);
    check(has_size(type, 3 * (int)sizeof(int)), "the duplicate outlives the datatype of the caller");
    parsec_type_free(&type);
}
#endif  /* defined(PARSEC_HAVE_MPI) */

int main(int argc, char **argv)
{
    parsec_context_t *context;
    int rank, world, rc;

    rc = parsec_tests_context_init(1, PARSEC_TEST_THREAD_SERIALIZED, &argc, &argv, &context, &rank, &world);
    PARSEC_CHECK_ERROR(rc, "parsec_tests_context_init");
    test_predefined();
    test_references();
#if defined(PARSEC_HAVE_MPI)
    test_mpi();
#endif  /* defined(PARSEC_HAVE_MPI) */
    rc = parsec_tests_context_fini(&context);
    PARSEC_CHECK_ERROR(rc, "parsec_tests_context_fini");
    return 0 != failures;
}
