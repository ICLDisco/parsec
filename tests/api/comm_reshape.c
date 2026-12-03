/*
 * Copyright (c) 2026      NVIDIA Corporation.  All rights reserved.
 */

/* Coverage of the datatypes and of the copies between two layouts that the
 * communication engine provides, through the entry points the runtime uses:
 * parsec_type_*() and parsec_ce.reshape()/pack()/unpack(). Whichever engine is
 * selected (the MPI one, or the local one of a build without MPI) must give
 * the same answers, so this runs in every build.
 */

#include "parsec/runtime.h"
#undef NDEBUG
#include <stdio.h>
#include <stdlib.h>
#include <string.h>

#include "parsec/parsec_internal.h"
#include "parsec/data_internal.h"
#include "parsec/execution_stream.h"
#include "parsec/datatype.h"
#include "parsec/parsec_comm_engine.h"
#include "tests/tests_runtime.h"

#define LD 4         /* rows of the tile */
#define NB 3         /* columns of the tile */
#define TILE (LD * NB)

static int failures = 0;

static void check(int condition, const char *what)
{
    if( !condition ) {
        fprintf(stderr, "FAILED: %s\n", what);
        failures++;
    }
}

static void fill_tile(int32_t *tile, int value)
{
    for( int index = 0; index < TILE; index++ ) tile[index] = value;
}

static int reshape(parsec_datatype_t type_dst, uint64_t count_dst, int32_t *dst,
                   parsec_datatype_t type_src, uint64_t count_src, int32_t *src)
{
    parsec_data_copy_t copy_dst, copy_src;
    parsec_execution_stream_t stream;  /* the MPI engine tags its self-message with the thread id */

    memset(&stream, 0, sizeof(stream));
    memset(&copy_dst, 0, sizeof(copy_dst));
    memset(&copy_src, 0, sizeof(copy_src));
    copy_dst.device_private = dst;
    copy_src.device_private = src;
    return parsec_ce.reshape(&parsec_ce, &stream,
                             &copy_dst, 0, type_dst, count_dst,
                             &copy_src, 0, type_src, count_src);
}

/* The first two rows of every column of the tile */
static int make_two_rows(parsec_datatype_t *type)
{
    return parsec_type_create_vector(NB, 2, LD, parsec_datatype_int32_t, type);
}

static void test_sizes(void)
{
    parsec_datatype_t two_rows = PARSEC_DATATYPE_NULL, resized = PARSEC_DATATYPE_NULL;
    parsec_datatype_t tile = PARSEC_DATATYPE_NULL;
    ptrdiff_t lower_bound, extent;
    int size;

    check(PARSEC_SUCCESS == make_two_rows(&two_rows), "create the vector");
    check(PARSEC_SUCCESS == parsec_type_size(two_rows, &size) && (6 * (int)sizeof(int32_t) == size),
          "the size of a vector counts the data, not the holes");
    check(PARSEC_SUCCESS == parsec_type_extent(two_rows, &lower_bound, &extent) &&
          (0 == lower_bound) && (((NB - 1) * LD + 2) * (ptrdiff_t)sizeof(int32_t) == extent),
          "the extent of a vector runs to the end of its last block");
    check(PARSEC_SUCCESS != parsec_type_contiguous(two_rows), "a vector with holes is not contiguous");

    check(PARSEC_SUCCESS == parsec_type_create_resized(two_rows, 0, TILE * sizeof(int32_t), &resized),
          "resize the vector");
    check(PARSEC_SUCCESS == parsec_type_free(&two_rows), "the old type can be freed once resized");
    check(PARSEC_SUCCESS == parsec_type_extent(resized, &lower_bound, &extent) &&
          (TILE * (ptrdiff_t)sizeof(int32_t) == extent),
          "the extent of a resized type is the one asked for");
    check(PARSEC_SUCCESS == parsec_type_size(resized, &size) && (6 * (int)sizeof(int32_t) == size),
          "resizing does not change what the type holds, after the old type is gone");
    parsec_type_free(&resized);

    check(PARSEC_SUCCESS == parsec_type_create_contiguous(TILE, parsec_datatype_int32_t, &tile),
          "create the contiguous type");
    check(PARSEC_SUCCESS == parsec_type_contiguous(tile), "a contiguous type is contiguous");
    check(PARSEC_SUCCESS == parsec_type_size(tile, &size) && (TILE * (int)sizeof(int32_t) == size),
          "the size of a contiguous type");
    parsec_type_free(&tile);
}

/* Gather the two first rows into a dense buffer, and scatter them back. */
static void test_gather_scatter(void)
{
    parsec_datatype_t two_rows = PARSEC_DATATYPE_NULL, dense = PARSEC_DATATYPE_NULL;
    int32_t tile[TILE], packed[6], expected[6] = { 0, 1, 4, 5, 8, 9 };
    int32_t back[TILE];

    check(PARSEC_SUCCESS == make_two_rows(&two_rows), "create the vector");
    check(PARSEC_SUCCESS == parsec_type_create_contiguous(6, parsec_datatype_int32_t, &dense),
          "create the dense type");
    for( int index = 0; index < TILE; index++ ) tile[index] = index;

    memset(packed, 0xff, sizeof(packed));
    check(0 == reshape(dense, 1, packed, two_rows, 1, tile), "gather the rows");
    check(0 == memcmp(packed, expected, sizeof(packed)), "the rows land in order in the dense buffer");

    fill_tile(back, -1);
    check(0 == reshape(two_rows, 1, back, dense, 1, packed), "scatter the rows");
    for( int index = 0; index < TILE; index++ ) {
        int in_rows = (index % LD) < 2;
        check(back[index] == (in_rows ? index : -1), "the rows come back where they were and nowhere else");
    }

    /* Layouts of the same shape on both sides: only the shape moves. */
    fill_tile(back, -1);
    check(0 == reshape(two_rows, 1, back, two_rows, 1, tile), "copy shape to the same shape");
    for( int index = 0; index < TILE; index++ ) {
        int in_rows = (index % LD) < 2;
        check(back[index] == (in_rows ? index : -1), "a copy through the same shape leaves the holes alone");
    }

    parsec_type_free(&two_rows);
    parsec_type_free(&dense);
}

/* The lower triangle of a 3x3 column-major tile, the way the matrix code builds it */
static void test_triangle(void)
{
    parsec_datatype_t lower = PARSEC_DATATYPE_NULL, resized = PARSEC_DATATYPE_NULL;
    int blocklengths[3] = { 3, 2, 1 }, displacements[3] = { 0, 4, 8 };
    int32_t source[9], target[9];
    ptrdiff_t lower_bound, extent;

    check(PARSEC_SUCCESS == parsec_type_create_indexed(3, blocklengths, displacements,
                                                       parsec_datatype_int32_t, &lower),
          "create the lower triangle");
    check(PARSEC_SUCCESS == parsec_type_create_resized(lower, 0, 9 * sizeof(int32_t), &resized),
          "resize the lower triangle to the tile");
    parsec_type_free(&lower);
    check(PARSEC_SUCCESS == parsec_type_extent(resized, &lower_bound, &extent) &&
          (9 * (ptrdiff_t)sizeof(int32_t) == extent), "the triangle spans the tile");

    for( int index = 0; index < 9; index++ ) { source[index] = index + 1; target[index] = 0; }
    check(0 == reshape(resized, 1, target, resized, 1, source), "copy the lower triangle");
    for( int column = 0; column < 3; column++ ) {
        for( int row = 0; row < 3; row++ ) {
            int index = column * 3 + row;
            check(target[index] == ((row >= column) ? source[index] : 0),
                  "only the lower triangle is copied");
        }
    }

    /* Two tiles in a row: elements follow each other an extent apart. */
    {
        int32_t two_sources[18], two_targets[18];
        for( int index = 0; index < 18; index++ ) { two_sources[index] = index + 1; two_targets[index] = 0; }
        check(0 == reshape(resized, 2, two_targets, resized, 2, two_sources), "copy two lower triangles");
        for( int tile = 0; tile < 2; tile++ ) {
            for( int column = 0; column < 3; column++ ) {
                for( int row = 0; row < 3; row++ ) {
                    int index = tile * 9 + column * 3 + row;
                    check(two_targets[index] == ((row >= column) ? two_sources[index] : 0),
                          "every element of an array follows the layout");
                }
            }
        }
    }
    parsec_type_free(&resized);
}

static void test_truncation(void)
{
    parsec_datatype_t small = PARSEC_DATATYPE_NULL, large = PARSEC_DATATYPE_NULL;
    int32_t source[TILE], target[TILE];

    check(PARSEC_SUCCESS == parsec_type_create_contiguous(4, parsec_datatype_int32_t, &small), "small");
    check(PARSEC_SUCCESS == parsec_type_create_contiguous(8, parsec_datatype_int32_t, &large), "large");
    for( int index = 0; index < TILE; index++ ) source[index] = index;
    fill_tile(target, -1);

#if !defined(PARSEC_HAVE_MPI)
    /* MPI turns a truncated receive into an abort of the whole job. */
    check(0 != reshape(small, 1, target, large, 1, source), "a source too large for the destination is refused");
#endif  /* !defined(PARSEC_HAVE_MPI) */
    check(0 == reshape(large, 1, target, small, 1, source), "a source that fits is accepted");
    check((0 == target[0]) && (3 == target[3]) && (-1 == target[4]), "it fills the front of the destination");
    parsec_type_free(&small);
    parsec_type_free(&large);
}

static void test_pack_unpack(void)
{
    parsec_datatype_t two_rows = PARSEC_DATATYPE_NULL;
    int32_t tile[TILE], back[TILE], expected[6] = { 0, 1, 4, 5, 8, 9 };
    int32_t packed[8];
    int size = 0, position;

    if( (NULL == parsec_ce.pack) || (NULL == parsec_ce.unpack) || (NULL == parsec_ce.pack_size) ) {
        return;
    }
    check(PARSEC_SUCCESS == make_two_rows(&two_rows), "create the vector");
    for( int index = 0; index < TILE; index++ ) tile[index] = index;

    check(PARSEC_SUCCESS == parsec_ce.pack_size(&parsec_ce, 1, two_rows, &size) &&
          (size >= 6 * (int)sizeof(int32_t)), "the packed size holds the data");

    memset(packed, 0xff, sizeof(packed));
    position = 0;
    check(PARSEC_SUCCESS == parsec_ce.pack(&parsec_ce, tile, 1, two_rows, packed, sizeof(packed), &position),
          "pack");
    check(position >= (int)sizeof(expected), "packing moves the position");
    check(0 == memcmp(packed, expected, sizeof(expected)), "the packed bytes are the data in order");

    fill_tile(back, -1);
    position = 0;
    check(PARSEC_SUCCESS == parsec_ce.unpack(&parsec_ce, packed, sizeof(packed), &position, back, 1, two_rows),
          "unpack");
    for( int index = 0; index < TILE; index++ ) {
        int in_rows = (index % LD) < 2;
        check(back[index] == (in_rows ? index : -1), "unpacking restores the rows and nothing else");
    }
    parsec_type_free(&two_rows);
}

int main(int argc, char *argv[])
{
    parsec_context_t *parsec;
    int rank, world, rc;

    rc = parsec_tests_context_init(1, PARSEC_TEST_THREAD_SERIALIZED, &argc, &argv, &parsec, &rank, &world);
    if( PARSEC_SUCCESS != rc ) {
        return 1;
    }

    /* An engine that completes its function table when it is enabled (the MPI
     * one) is only enabled once a taskpool has something to communicate; this
     * test has none, so it does the enabling the runtime would do. */
    if( (NULL == parsec_ce.reshape) && (NULL != parsec_ce.enable) ) {
        parsec_ce.enable(&parsec_ce);
    }
    if( NULL == parsec_ce.reshape ) {
        fprintf(stderr, "FAILED: the communication engine cannot reshape\n");
        return 1;
    }

    /* The copies are local to this process: every process checks its own. */
    test_sizes();
    test_gather_scatter();
    test_triangle();
    test_truncation();
    test_pack_unpack();

    parsec_tests_context_fini(&parsec);
    if( 0 != failures ) {
        fprintf(stderr, "%d checks failed\n", failures);
        return 1;
    }
    printf("Rank %d: datatypes and reshaping behave\n", rank);
    return 0;
}
