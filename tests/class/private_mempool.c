/*
 * Copyright (c) 2026      NVIDIA Corporation.  All rights reserved.
 */

/* Test for the private memory pool (parsec/private_mempool.h)
 *
 * The items of the pool are plain aligned storage with no allocator hook, so
 * the only way to see whether parsec_private_memory_fini() gives them back is
 * to look at what the C library thinks is still in use. That is only done
 * with the glibc (mallinfo2), the test is skipped elsewhere.
 */

#include "parsec/parsec_config.h"
#include "parsec/runtime.h"
#include "parsec/constants.h"
#include <stdio.h>
#include <stdlib.h>
#include <stdint.h>
#include <string.h>
#include "parsec/private_mempool.h"

#if defined(__GLIBC__) && ((__GLIBC__ > 2) || ((__GLIBC__ == 2) && (__GLIBC_MINOR__ >= 33)))
#include <malloc.h>
#define HAVE_MALLOC_ACCOUNTING 1
#endif

#define ITEM_SIZE 256   /* well below the threshold above which the glibc uses mmap */
#define NB_ITEMS  1000

#if defined(HAVE_MALLOC_ACCOUNTING)
static size_t bytes_in_use(void)
{
    struct mallinfo2 info = mallinfo2();
    return info.uordblks + info.hblkhd;
}

/* Take nb items out of a pool, give them back, and finalize the pool.
 * The array of items is the caller's, so that it is not part of what
 * is measured. */
static int round_trip(void **items, int nb)
{
    parsec_memory_pool_t pool;
    int rc = parsec_private_memory_init(&pool, ITEM_SIZE);
    if( PARSEC_SUCCESS != rc ) return rc;

    for(int i = 0; i < nb; i++) {
        items[i] = parsec_private_memory_pop(&pool);
        memset(items[i], i, ITEM_SIZE);  /* the whole payload is usable */
    }
    for(int i = 0; i < nb; i++) {
        parsec_private_memory_push(&pool, items[i]);
    }
    /* All the items are now in the pool: fini must free them */
    return parsec_private_memory_fini(&pool);
}
#endif  /* defined(HAVE_MALLOC_ACCOUNTING) */

int main(void)
{
#if defined(HAVE_MALLOC_ACCOUNTING)
    void **items = malloc(NB_ITEMS * sizeof(void*));
    size_t before, after;

    if( NULL == items ) return 1;

    /* One round to get the lazy initializations (classes, ...) out of the way */
    if( PARSEC_SUCCESS != round_trip(items, NB_ITEMS) ) return 1;

    before = bytes_in_use();
    if( PARSEC_SUCCESS != round_trip(items, NB_ITEMS) ) return 1;
    after = bytes_in_use();

    free(items);
    if( after != before ) {
        printf("parsec_private_memory_fini leaks: %zu bytes in use before a pool of %d items, %zu after\n",
               before, NB_ITEMS, after);
        return 1;
    }
    printf("parsec_private_memory_fini gave back all the %d items\n", NB_ITEMS);
    return 0;
#else
    printf("No malloc accounting on this C library, test skipped\n");
    return 10;  /* the code used by the test suite for a skipped test */
#endif  /* defined(HAVE_MALLOC_ACCOUNTING) */
}
