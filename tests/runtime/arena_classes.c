/*
 * Copyright (c) 2026      The University of Tennessee and The University
 *                         of Tennessee Research Foundation.  All rights
 *                         reserved.
 */

/**
 * parsec_arena_set_count_classes(): an arena caches the chunks of several
 * elements it hands out by power-of-two class. Checks, on an arena of 8-byte
 * elements:
 *  - a request for n > 1 elements gets a chunk of the smallest power of two
 *    >= n, and a copy spanning exactly n elements;
 *  - a released chunk is handed out again to the next request of its class,
 *    and not to a request of another class;
 *  - above the largest class the request is served as is, and not cached;
 *  - the arena is destructed with chunks still cached, its max_used bounded,
 *    which checks that cached chunks stay counted as used;
 *  - on an arena whose max_used is reached by cached chunks alone, a request
 *    of another class, or of one element, is served (the cached chunks are
 *    freed), and a request that the chunks in use leave no room for fails;
 *  - threads releasing single elements and chunks of two classes at once
 *    never leave more than max_released elements cached in all.
 * And parsec_dep_type_arena_count(), the number of elements of an arena a
 * receive takes, for a datatype resized below its data: its last element ends
 * past count * extent.
 */

#include <pthread.h>
#include <stdint.h>
#include <stdio.h>
#include <stdlib.h>
#include <string.h>

#include "parsec.h"
#include "parsec/arena.h"
#include "parsec/class/barrier.h"
#include "parsec/data_internal.h"
#include "parsec/remote_dep.h"
#include "tests/tests_runtime.h"

#define ELEM sizeof(double)
#define MAX_COUNT 4096

static int errors = 0;

#define EXPECT(cond, ...)                                       \
    do {                                                        \
        if( !(cond) ) {                                         \
            errors++;                                           \
            fprintf(stderr, "arena_classes: " __VA_ARGS__);     \
            fputc('\n', stderr);                                \
        }                                                       \
    } while(0)

static size_t class_of(size_t count)
{
    size_t c = 2;
    while( c < count ) c <<= 1;
    return c;
}

/* Allocate count elements, check the chunk and the span, release; returns the buffer */
static void *request(parsec_arena_t *arena, size_t count)
{
    parsec_data_copy_t *copy = parsec_arena_get_new_copy(arena, count, 0, parsec_datatype_double_t);
    size_t expected = ((count > 1) && (count <= MAX_COUNT)) ? class_of(count) : count;
    void *ptr;

    EXPECT(NULL != copy, "no copy for %zu elements", count);
    if( NULL == copy ) return NULL;
    EXPECT(count * ELEM == copy->original->span, "%zu elements span %zu bytes", count, copy->original->span);
    EXPECT(expected == copy->arena_chunk->count, "%zu elements served as a chunk of %u, expected %zu",
           count, copy->arena_chunk->count, expected);
    memset(copy->device_private, 0x5a, count * ELEM);  /* all of the request is writable */
    ptr = copy->device_private;
    /* The copy holds the only reference to its data: releasing it lets both
     * go and returns the chunk to the arena, as for a receive buffer. */
    PARSEC_DATA_COPY_RELEASE(copy);
    return ptr;
}

/* The elements an arena caches, single and in its classes; the arena must be quiet */
static int32_t cached_elements(parsec_arena_t *arena)
{
    parsec_list_item_t *items[256], *item;
    int32_t total = 0;
    for( int c = -1; c < arena->nb_classes; c++ ) {
        parsec_lifo_t *lifo = (c < 0) ? &arena->area_lifo : &arena->class_lifo[c];
        int n = 0;
        while( (n < 256) && (NULL != (item = parsec_lifo_pop(lifo))) ) {
            total += (int32_t)((parsec_arena_chunk_t*)item)->count;
            items[n++] = item;
        }
        while( n > 0 ) parsec_lifo_push(lifo, items[--n]);
    }
    return total;
}

#define STRESS_THREADS 8
#define STRESS_ROUNDS  500

typedef struct {
    parsec_arena_t   *arena;
    parsec_barrier_t *barrier;
} stress_t;

/* Each round, every thread takes 2 single elements and chunks of 2 and 4
 * elements, and all of them release theirs at once; the main thread counts
 * what the arena cached in between. */
static void *stress_release(void *arg)
{
    stress_t *st = (stress_t*)arg;
    const size_t counts[] = { 1, 2, 1, 4 };
    parsec_data_copy_t *copies[4];
    for( int r = 0; r < STRESS_ROUNDS; r++ ) {
        for( int i = 0; i < 4; i++ ) {
            copies[i] = parsec_arena_get_new_copy(st->arena, counts[i], 0, parsec_datatype_double_t);
        }
        parsec_barrier_wait(st->barrier);
        for( int i = 0; i < 4; i++ ) {
            if( NULL != copies[i] ) PARSEC_DATA_COPY_RELEASE(copies[i]);
        }
        parsec_barrier_wait(st->barrier);  /* released */
        parsec_barrier_wait(st->barrier);  /* counted */
    }
    return NULL;
}

int main(int argc, char **argv)
{
    parsec_context_t *parsec = NULL;
    parsec_arena_t *arena;
    size_t edges[] = { 2, 3, 4, 5, 7, 8, 9, 100, 1023, 1024, 1025, MAX_COUNT - 1, MAX_COUNT };
    int rank, world, rc;
    void *p;

    rc = parsec_tests_context_init(1, PARSEC_TEST_THREAD_SERIALIZED, &argc, &argv,
                                   &parsec, &rank, &world);
    PARSEC_CHECK_ERROR(rc, "parsec_tests_context_init");

    /* bounded max_used, so that the destructor checks used == released */
    arena = PARSEC_OBJ_NEW(parsec_arena_t);
    rc = parsec_arena_construct_ex(arena, ELEM, PARSEC_ARENA_ALIGNMENT_SSE,
                                   (size_t)64 * MAX_COUNT * ELEM, (size_t)16 * MAX_COUNT * ELEM);
    PARSEC_CHECK_ERROR(rc, "parsec_arena_construct_ex");
    rc = parsec_arena_set_count_classes(arena, MAX_COUNT);
    PARSEC_CHECK_ERROR(rc, "parsec_arena_set_count_classes");

    for( size_t i = 0; i < sizeof(edges) / sizeof(edges[0]); i++ ) {
        size_t n = edges[i], c = class_of(n);
        p = request(arena, n);
        EXPECT(p == request(arena, c), "%zu elements: chunk not reused by a request of %zu", n, c);
        if( 2 * c <= MAX_COUNT ) {
            EXPECT(p != request(arena, 2 * c), "%zu elements: chunk of class %zu handed to a request of %zu",
                   n, c, 2 * c);
        }
    }
    /* single elements keep their own cache */
    p = request(arena, 1);
    EXPECT(p == request(arena, 1), "a single element was not reused");
    /* above the largest class: served as is */
    (void)request(arena, MAX_COUNT + 1);
    (void)request(arena, 3 * MAX_COUNT);

    /* several chunks of one class alive at once, then all cached */
    {
        parsec_data_copy_t *copies[8];
        for( int i = 0; i < 8; i++ ) {
            copies[i] = parsec_arena_get_new_copy(arena, 300, 0, parsec_datatype_double_t);
            EXPECT(NULL != copies[i], "no copy %d of 300 elements", i);
        }
        for( int i = 0; i < 8; i++ ) {
            if( NULL == copies[i] ) continue;
            PARSEC_DATA_COPY_RELEASE(copies[i]);
        }
    }

    PARSEC_OBJ_RELEASE(arena);  /* with chunks cached in several classes */

    /* max_used and the cache both hold bound elements: whatever is cached
     * fills the arena, and only freeing it makes room for another size */
    {
        const size_t bound = 64;
        parsec_data_copy_t *live, *none;
        arena = PARSEC_OBJ_NEW(parsec_arena_t);
        rc = parsec_arena_construct_ex(arena, ELEM, PARSEC_ARENA_ALIGNMENT_SSE, bound * ELEM, bound * ELEM);
        PARSEC_CHECK_ERROR(rc, "parsec_arena_construct_ex");
        rc = parsec_arena_set_count_classes(arena, bound);
        PARSEC_CHECK_ERROR(rc, "parsec_arena_set_count_classes");

        (void)request(arena, bound);      /* cached: used is at max_used */
        (void)request(arena, bound / 2);  /* another class: frees the cached chunk */
        (void)request(arena, bound);      /* and back */
        (void)request(arena, 1);          /* one element next to a cached chunk */
        (void)request(arena, bound);      /* a chunk next to a cached element */

        live = parsec_arena_get_new_copy(arena, bound, 0, parsec_datatype_double_t);
        EXPECT(NULL != live, "no copy of %zu elements on an arena of %zu", bound, bound);
        none = parsec_arena_get_new_copy(arena, 2, 0, parsec_datatype_double_t);
        EXPECT(NULL == none, "a request of 2 elements was served past max_used with %zu elements in use", bound);
        if( NULL != none ) {
            PARSEC_DATA_COPY_RELEASE(none);
        }
        if( NULL != live ) {
            PARSEC_DATA_COPY_RELEASE(live);
        }
        PARSEC_OBJ_RELEASE(arena);
    }

    /* One budget for the single elements and the classes, under contention */
    {
        const int32_t max_cached = 6;
        pthread_t threads[STRESS_THREADS];
        parsec_barrier_t barrier;
        stress_t st;
        int32_t worst = 0;
        arena = PARSEC_OBJ_NEW(parsec_arena_t);
        rc = parsec_arena_construct_ex(arena, ELEM, PARSEC_ARENA_ALIGNMENT_SSE, SIZE_MAX, (size_t)max_cached * ELEM);
        PARSEC_CHECK_ERROR(rc, "parsec_arena_construct_ex");
        rc = parsec_arena_set_count_classes(arena, 4);
        PARSEC_CHECK_ERROR(rc, "parsec_arena_set_count_classes");
        parsec_barrier_init(&barrier, NULL, STRESS_THREADS + 1);
        st.arena = arena;
        st.barrier = &barrier;
        for( int t = 0; t < STRESS_THREADS; t++ ) {
            pthread_create(&threads[t], NULL, stress_release, &st);
        }
        for( int r = 0; r < STRESS_ROUNDS; r++ ) {
            int32_t cached;
            parsec_barrier_wait(&barrier);
            parsec_barrier_wait(&barrier);
            cached = cached_elements(arena);
            if( cached > worst ) worst = cached;
            parsec_barrier_wait(&barrier);
        }
        for( int t = 0; t < STRESS_THREADS; t++ ) {
            pthread_join(threads[t], NULL);
        }
        parsec_barrier_destroy(&barrier);
        EXPECT(worst <= max_cached, "%d elements cached at once, at most %d expected", worst, max_cached);
        PARSEC_OBJ_RELEASE(arena);
    }

    /* A column of an NB x NB tile, resized to one double so that columns
     * interleave: column j starts at j doubles and spans (NB-1)*NB+1. NB
     * columns end exactly at the end of the tile, NB+1 one double past it.
     * Only a backend that builds derived datatypes can check this. */
    {
        const int nb = 16;
        parsec_datatype_t col = PARSEC_DATATYPE_NULL, rcol = PARSEC_DATATYPE_NULL;
        if( (PARSEC_SUCCESS == parsec_type_create_vector(nb, 1, nb, parsec_datatype_double_t, &col)) &&
            (PARSEC_DATATYPE_NULL != col) &&
            (PARSEC_SUCCESS == parsec_type_create_resized(col, 0, (ptrdiff_t)sizeof(double), &rcol)) &&
            (PARSEC_DATATYPE_NULL != rcol) ) {
            parsec_arena_t *tile = PARSEC_OBJ_NEW(parsec_arena_t);
            parsec_dep_layout_t layout;
            rc = parsec_arena_construct(tile, (size_t)nb * nb * sizeof(double), PARSEC_ARENA_ALIGNMENT_SSE);
            PARSEC_CHECK_ERROR(rc, "parsec_arena_construct");
            memset(&layout, 0, sizeof(layout));
            layout.datatype = rcol;
            layout.count = (uint64_t)nb;
            EXPECT(1 == parsec_dep_type_arena_count(tile, &layout), "%d interleaved columns take %zu tiles, expected 1",
                   nb, parsec_dep_type_arena_count(tile, &layout));
            layout.count = (uint64_t)nb + 1;
            EXPECT(2 == parsec_dep_type_arena_count(tile, &layout), "%d interleaved columns take %zu tiles, expected 2",
                   nb + 1, parsec_dep_type_arena_count(tile, &layout));
            PARSEC_OBJ_RELEASE(tile);
        }
        if( PARSEC_DATATYPE_NULL != rcol ) parsec_type_free(&rcol);
        if( PARSEC_DATATYPE_NULL != col ) parsec_type_free(&col);
    }

    rc = parsec_tests_context_fini(&parsec);
    PARSEC_CHECK_ERROR(rc, "parsec_tests_context_fini");
    if( 0 != errors ) {
        fprintf(stderr, "arena_classes: FAILED (%d errors)\n", errors);
        return EXIT_FAILURE;
    }
    printf("arena_classes: PASS\n");
    return EXIT_SUCCESS;
}
