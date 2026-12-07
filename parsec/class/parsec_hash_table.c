/*
 * Copyright (c) 2009-2023 The University of Tennessee and The University
 *                         of Tennessee Research Foundation.  All rights
 *                         reserved.
 */

#include <assert.h>
#include "parsec/parsec_config.h"
#include "parsec/class/parsec_hash_table.h"
#include "parsec/class/list.h"
#include "parsec/sys/cpu_relax.h"
#include "parsec/utils/mca_param.h"
#include "parsec/utils/debug.h"
#include <stdio.h>
#include <sched.h>
#include <stdlib.h>

#undef HELPFIRST

/**
 * @brief Bucket for hash tables. There is no need to have this structure public, it
 *        should only be used in this file.
 */
struct parsec_hash_table_bucket_s {
    parsec_atomic_lock_t      lock;             /**< Buckets are lockable for multithread access
                                                 *   We also use this lock to atomically update the
                                                 *   list of elements when needed. */
    int32_t                   cur_len;          /**< Number of elements currently in this bucket */
    parsec_hash_table_item_t *first_item;       /**< Otherwise they are simply chained lists */
};

/*
 * Readers and resizers.
 *
 * Threads that add, remove or find elements ("readers") only need rw_hash not
 * to be replaced under them, and resizing it is rare. Readers used to take a
 * table-wide rwlock in read mode: an atomic operation on one cache line that
 * every thread using the table shares, which all workers contend on when tasks
 * are small. Instead, each table has an array with one counter per thread the
 * runtime runs, each on a cache line no other thread writes, indexed by an
 * identifier the runtime gave to the thread
 * (parsec_hash_tables_set_thread_id). A reader increments its counter, then
 * reads ht->resizing, both sequentially consistent, and backs off while a
 * resize is under way. A resizer sets ht->resizing, then waits until all the
 * counters are zero: either the reader sees ht->resizing set, or the resizer
 * sees the reader's counter. A counter is only written by the one thread that
 * owns it, so nested reads of the same table just count up.
 *
 * The array is sized when the table is created, from the number of threads the
 * runtime announced (parsec_hash_tables_set_nb_threads). Threads that have no
 * counter of their own count themselves in a shared counter instead, which the
 * resizer also waits for: the communication thread, threads that PaRSEC did not
 * create, and every thread when the table is created before the runtime knows
 * its threads, or on a platform without thread-local storage. As before, a
 * thread must not resize a table it is reading.
 *
 * The array holds one cache line per counter. The shared counter, which many
 * threads may write, comes first: it is thus never on a cache line with the
 * fields of the table that every operation reads, nor with the counter of a
 * thread, without padding the table itself, which is not guaranteed to be
 * cache-line aligned.
 */
typedef struct parsec_ht_reader_s {
    volatile int32_t count;     /**< Number of reads of the table in progress by this thread */
    char             pad[PARSEC_CACHE_LINE_SIZE - sizeof(int32_t)];
} parsec_ht_reader_t;

#if defined(__GNUC__)
#define HT_STORE_SC(p, v)      __atomic_store_n((p), (v), __ATOMIC_SEQ_CST)
#define HT_LOAD_SC(p)          __atomic_load_n((p), __ATOMIC_SEQ_CST)
#define HT_STORE_RELEASE(p, v) __atomic_store_n((p), (v), __ATOMIC_RELEASE)
#else
#define HT_STORE_SC(p, v)      do { *(p) = (v); parsec_mfence(); } while(0)
#define HT_LOAD_SC(p)          (*(p))
#define HT_STORE_RELEASE(p, v) do { parsec_atomic_wmb(); *(p) = (v); } while(0)
#endif

/* Waiting for a reader to leave, or for a resize to end, can take as long as the
 * other thread needs to run, which is unbounded if it was descheduled (more threads
 * than cores). Relax the CPU for a while, then give it up. */
#define PARSEC_HT_SPINS_BEFORE_YIELD 1024

/* Wait until the counter at location is zero. Spin at most max_spins times, then
 * give up the CPU between the checks. */
static inline void parsec_ht_wait_for_zero(volatile int32_t *location, unsigned int max_spins)
{
    unsigned int spins = 0;
    while( 0 != HT_LOAD_SC(location) ) {
        if( spins < max_spins ) {
            spins++;
            parsec_cpu_relax();
        } else {
            sched_yield();
        }
    }
}

/* Threads that use hash tables, as told by the runtime */
static int parsec_ht_nb_threads = 0;

#if defined(PARSEC_HAVE_THREAD_LOCAL)
static __thread int parsec_ht_my_thread_id = -1;
#endif

void parsec_hash_tables_set_nb_threads(int nb_threads)
{
    parsec_ht_nb_threads = nb_threads;
}

void parsec_hash_tables_set_thread_id(int thread_id)
{
#if defined(PARSEC_HAVE_THREAD_LOCAL)
    parsec_ht_my_thread_id = thread_id;
#else
    (void)thread_id;
#endif
}

/* The counter shared by the readers that have none of their own */
static inline volatile int32_t *parsec_ht_overflow_readers(const parsec_hash_table_t *ht)
{
    return &((parsec_ht_reader_t*)ht->readers)[0].count;
}

/* The counter of the calling thread in this table, or NULL if it has none */
static inline parsec_ht_reader_t *parsec_ht_my_reader(const parsec_hash_table_t *ht)
{
#if defined(PARSEC_HAVE_THREAD_LOCAL)
    if( (uint32_t)parsec_ht_my_thread_id < (uint32_t)ht->nb_readers )
        return (parsec_ht_reader_t*)ht->readers + 1 + parsec_ht_my_thread_id;
#else
    (void)ht;
#endif
    return NULL;
}

static inline void parsec_ht_read_enter(parsec_hash_table_t *ht)
{
    parsec_ht_reader_t *me = parsec_ht_my_reader(ht);
    for(;;) {
        if( NULL != me ) {
            int32_t nested = me->count;
            HT_STORE_SC(&me->count, nested + 1);
            if( 0 == HT_LOAD_SC(&ht->resizing) ) return;
            HT_STORE_RELEASE(&me->count, nested);
        } else {
            parsec_atomic_fetch_inc_int32(parsec_ht_overflow_readers(ht));
            parsec_mfence();
            if( 0 == HT_LOAD_SC(&ht->resizing) ) return;
            parsec_atomic_fetch_dec_int32(parsec_ht_overflow_readers(ht));
        }
        parsec_ht_wait_for_zero(&ht->resizing, PARSEC_HT_SPINS_BEFORE_YIELD);  /* wait for the resize to end */
    }
}

static inline void parsec_ht_read_leave(parsec_hash_table_t *ht)
{
    parsec_ht_reader_t *me = parsec_ht_my_reader(ht);
    if( NULL != me ) {
        assert( me->count > 0 );
        HT_STORE_RELEASE(&me->count, me->count - 1);
    } else {
        parsec_atomic_wmb();
        parsec_atomic_fetch_dec_int32(parsec_ht_overflow_readers(ht));
    }
}

static void parsec_ht_resize_enter(parsec_hash_table_t *ht)
{
    for(;;) {
        parsec_ht_wait_for_zero(&ht->resizing, PARSEC_HT_SPINS_BEFORE_YIELD);
        if( parsec_atomic_cas_int32(&ht->resizing, 0, 1) ) break;
    }
    parsec_mfence();
    for( int32_t t = 0; t < ht->nb_readers; t++ )
        parsec_ht_wait_for_zero(&((parsec_ht_reader_t*)ht->readers)[1 + t].count, PARSEC_HT_SPINS_BEFORE_YIELD);
    parsec_ht_wait_for_zero(parsec_ht_overflow_readers(ht), PARSEC_HT_SPINS_BEFORE_YIELD);
}

static void parsec_ht_resize_leave(parsec_hash_table_t *ht)
{
    HT_STORE_RELEASE(&ht->resizing, 0);
}

#define BASEADDROF(item, ht)  (void*)(  ( (char*)(item) ) - ( (ht)->elt_hashitem_offset ) )
#define ITEMADDROF(ptr, ht)   (parsec_hash_table_item_t*)( ((char*)(ptr)) + ( (ht)->elt_hashitem_offset ) )

static int      parsec_hash_table_mca_param_mch_index = -1;
static int32_t  parsec_hash_table_max_collisions_hint = 16; /* We resize if there are that many collisions */
static int      parsec_hash_table_mca_param_mnb_index = -1;
static int32_t  parsec_hash_table_max_table_nb_bits   = 24; /* We will never create a sub-table with more than 1<<parsec_hash_table_max_table_nb_bits buckets
                                                             * NB: if the user calls parsec_hash_table_init with nb_bits > parsec_hash_table_max_table_nb_bits,
                                                             *     we *will* create the first-level table with 1<<nb_bits buckets, despite this value. */

void *parsec_hash_table_item_lookup(parsec_hash_table_t *ht, parsec_hash_table_item_t *item)
{
    return BASEADDROF(item, ht);
}

/* To create object of class parsec_hash_table that inherits parsec_object_t class */
PARSEC_OBJ_CLASS_INSTANCE(parsec_hash_table_t, parsec_object_t, NULL, parsec_hash_table_fini);

/* If the keys are equal in value, then the item is the right one.
 * This will work for all keys that fit directly in the 64 bits of the
 * parsec_key_t.
 * For keys that are more complex than 64 bits, we first test for
 * the 64 bits hash of the keys, and if these are equal, we take the
 * time to call the actual key_equal function */
#define OPTIMIZED_EQUAL_TEST(_ITEM, _KEY, _HASH64, _HT)                 \
    ( (_ITEM)->key == (_KEY) ||                                         \
      ((_ITEM)->hash64 == (_HASH64) &&                                  \
       (_HT)->key_functions.key_equal((_ITEM)->key,                     \
                                      (_KEY), (_HT)->hash_data)) )


int parsec_hash_tables_init(void)
{
    int v = parsec_hash_table_max_collisions_hint;

    parsec_hash_table_mca_param_mch_index =
        parsec_mca_param_reg_int_name("parsec", "hash_table_max_collisions_hint",
                                      "Sets a hint for the dynamic hash tables implementation: "
                                      "Hash-tables will be resized if a bucket reaches this number of collisions.\n",
                                      false, false, v, &v);
    parsec_hash_table_max_collisions_hint = v;
    if( PARSEC_ERROR == parsec_hash_table_mca_param_mch_index ) {
        return PARSEC_ERROR;
    }

    v = parsec_hash_table_max_table_nb_bits;
    parsec_hash_table_mca_param_mnb_index =
        parsec_mca_param_reg_int_name("parsec", "hash_table_max_table_nb_bits",
                                      "Sets a limit on the maximum number of buckets in a resized table: "
                                      "if a hash table needs to be resized, it will never grow bigger than "
                                      "1<<parsec_hash_table_max_table_nb_bits buckets, even if this creates "
                                      "more than parsec_hash_table_max_collisions_hint collisions.\n",
                                      false, false, v, &v);
    parsec_hash_table_max_table_nb_bits = v;
    if( PARSEC_ERROR == parsec_hash_table_mca_param_mnb_index ) {
        return PARSEC_ERROR;
    }

    return PARSEC_SUCCESS;
}

void parsec_hash_table_init(parsec_hash_table_t *ht, int64_t offset, int nb_bits, parsec_key_fn_t key_functions, void *data)
{
    parsec_hash_table_head_t *head;
    size_t i;
    int v;

    if( parsec_hash_table_mca_param_mch_index != PARSEC_ERROR ) {
        if( parsec_mca_param_lookup_int(parsec_hash_table_mca_param_mch_index, &v) != PARSEC_ERROR ) {
            ht->max_collisions_hint = v;
        }
    }

    if( parsec_hash_table_mca_param_mnb_index != PARSEC_ERROR ) {
        if( parsec_mca_param_lookup_int(parsec_hash_table_mca_param_mnb_index, &v) != PARSEC_ERROR ) {
            ht->max_table_nb_bits = v;
        }
    }

    assert( nb_bits >= 1 && nb_bits <= 16);

    ht->key_functions = key_functions;
    ht->hash_data = data;
    ht->elt_hashitem_offset = offset;
    ht->warning_issued = 0;

    head = malloc(sizeof(parsec_hash_table_head_t));
    head->buckets      = malloc( (1ULL<<nb_bits) * sizeof(parsec_hash_table_bucket_t));
    head->nb_bits      = nb_bits;
    head->used_buckets = 0;
    head->next         = NULL;
    head->next_to_free = NULL;
    ht->rw_hash        = head;
    ht->resizing         = 0;
    {   /* One counter for the readers without one of their own, then one per thread the
         * runtime runs, if it already knows; otherwise everybody uses the first. */
        size_t nb_readers = 0;
#if defined(PARSEC_HAVE_THREAD_LOCAL)
        if( parsec_ht_nb_threads > 0 )
            nb_readers = (size_t)parsec_ht_nb_threads;
#endif
        ht->readers_alloc = calloc(1 + nb_readers + 1, PARSEC_CACHE_LINE_SIZE);  /* + 1: alignment */
        assert( NULL != ht->readers_alloc );
        ht->readers = (void*)(((uintptr_t)ht->readers_alloc + PARSEC_CACHE_LINE_SIZE - 1) &
                              ~(uintptr_t)(PARSEC_CACHE_LINE_SIZE - 1));
        ht->nb_readers = (int32_t)nb_readers;
    }

    for( i = 0; i < (1ULL<<nb_bits); i++) {
        parsec_atomic_lock_init(&head->buckets[i].lock);
        head->buckets[i].cur_len = 0;
        head->buckets[i].first_item = NULL;
    }
}

static uint64_t parsec_hash_table_universal_rehash(parsec_key_t key, int nb_bits) {
    /* Scramble the bits using a universal hash function, implementing
     * the universal hash function described in
     * https://en.wikipedia.org/wiki/Universal_hashing#Avoiding_modular_arithmetic.
     * The 64bit key is mapped into 32bit, expanded back into 64bit using two random
     * 64bit integers, and then contracted into nb_bits bits, i.e.,
     * h(x) = ((a*x+b) mod 2^(w+M)) div 2^w), with w being the word size (32 in our case)
     * and M being the number of bits for the hash (nb_bits).
     * This scheme requires arithmetic in 2w bits, which is why we first fold k into 32bit.
     * Thus, we can remain in 2w = 64bit, instead of using non-standardized 128bit integer
     * arithmetic.
     * The div and mod operations use powers-of-2 so compilers are able to optimize them.
     */

    const uint64_t k = (uint64_t)(uintptr_t)key;
    /* randomly chosen integers (max 48 bits) */
    const uint64_t a = 0xaa88564915aULL;
    const uint64_t b = 0x165e44f1fc94ULL;
    /* 2^(w+M) */
    const uint64_t wm2 = ((uint64_t)1)<<(32+nb_bits);
    /* 2^(w) */
    const uint64_t w2 = ((uint64_t)1)<<32;
    /* fold k into lower 32bit but leave upper bits intact, they may flow out anyway */
    const uint64_t k32 = (k>>32) ^ k;
    /* (a*x+b) mod 2^(w+M)) div 2^w */
    return (((a*k32)+b)%wm2)/w2;
}

void parsec_hash_table_lock_bucket(parsec_hash_table_t *ht, parsec_key_t key )
{
    uint64_t hash;

    parsec_ht_read_enter(ht);
    hash = parsec_hash_table_universal_rehash(ht->key_functions.key_hash(key, ht->hash_data), ht->rw_hash->nb_bits);
    assert( hash < (1ULL<<ht->rw_hash->nb_bits) );
    parsec_atomic_lock(&ht->rw_hash->buckets[hash].lock);
}

void parsec_hash_table_lock_bucket_handle(parsec_hash_table_t *ht,
                                          parsec_key_t key,
                                          parsec_key_handle_t* handle)
{
    uint64_t hash64, hash;

    parsec_ht_read_enter(ht);
    hash64 = ht->key_functions.key_hash(key, ht->hash_data);
    hash = parsec_hash_table_universal_rehash(hash64, ht->rw_hash->nb_bits);
    assert( hash < (1ULL<<ht->rw_hash->nb_bits) );
    parsec_atomic_lock(&ht->rw_hash->buckets[hash].lock);
    handle->key = key;
    handle->hash64 = hash64;
    handle->hash = hash;
}

static void parsec_hash_table_resize(parsec_hash_table_t *ht)
{
    parsec_atomic_lock_t unlocked = PARSEC_ATOMIC_UNLOCKED;
    parsec_hash_table_head_t *head;
    parsec_hash_table_head_t *old_head = ht->rw_hash;
    int nb_bits = old_head->nb_bits + 1;
    assert(nb_bits < 32);

    /* count the number of used buckets */
    int32_t used_buckets = 0;
    for (size_t i = 0; i < (1ULL << old_head->nb_bits); ++i) {
        if (NULL != old_head->buckets[i].first_item) {
            ++used_buckets;
        }
    }
    old_head->used_buckets = used_buckets;

    head = malloc(sizeof(parsec_hash_table_head_t));
    head->buckets      = malloc((1ULL<<nb_bits) * sizeof(parsec_hash_table_bucket_t));
    head->nb_bits      = nb_bits;
    head->used_buckets = 0;
    head->next         = old_head;
    head->next_to_free = old_head;
    ht->rw_hash        = head;

    for( size_t i = 0; i < (1ULL<<nb_bits); i++) {
        head->buckets[i].lock = unlocked;
        head->buckets[i].cur_len = 0;
        head->buckets[i].first_item = NULL;
    }
}

void parsec_hash_table_unlock_bucket_impl(parsec_hash_table_t *ht, parsec_key_t key, const char *file, int line)
{
    uint64_t hash64 = ht->key_functions.key_hash(key, ht->hash_data);
    uint64_t hash = parsec_hash_table_universal_rehash(hash64, ht->rw_hash->nb_bits);
    parsec_key_handle_t handle = {.key = key, .hash64 = hash64, .hash = hash};
    parsec_hash_table_unlock_bucket_handle_impl(ht, &handle, file, line);
}


void parsec_hash_table_unlock_bucket_handle_impl(parsec_hash_table_t *ht,
                                                 const parsec_key_handle_t* handle,
                                                 const char *file, int line)
{
    int resize = 0;
    parsec_hash_table_head_t *cur_head;
    uint64_t hash = handle->hash;

    assert( hash < (1ULL<<ht->rw_hash->nb_bits) );
    if( ht->rw_hash->buckets[hash].cur_len > ht->max_collisions_hint ) {
        if( (int)ht->rw_hash->nb_bits + 1 < ht->max_table_nb_bits )
            resize = 1;
        else {
            if( !ht->warning_issued ) {
                parsec_warning("%s:%d -- Hash table has %d collisions in bucket %lu, but it already spans over %lu buckets. Performance might get very bad if more elements continue to stack in this bucket. Consider allowing larger resize with the MCA parameter parsec_hash_table_max_table_nb_bits",
                               file, line, ht->rw_hash->buckets[hash].cur_len, hash, (1UL<<ht->rw_hash->nb_bits));
                ht->warning_issued = 1;
            }
        }
    }
    cur_head = ht->rw_hash;
    parsec_atomic_unlock(&ht->rw_hash->buckets[hash].lock);
    parsec_ht_read_leave(ht);

    if( resize ) {
        parsec_ht_resize_enter(ht);
        if( cur_head == ht->rw_hash ) {
            /* Barring ABA problems, nobody resized the hash table;
             * Good enough hint that it's our role to do so */
            parsec_hash_table_resize(ht);
        }
        /* Otherwise, let's assume somebody resized already */
        parsec_ht_resize_leave(ht);
    }
}


void parsec_hash_table_fini(parsec_hash_table_t *ht)
{
    parsec_hash_table_head_t *head, *next;
    head = ht->rw_hash;
    while( NULL != head ) {
        if(NULL != head->buckets) {
            for(size_t i = 0; i < (1ULL<<head->nb_bits); i++) {
                assert(NULL == head->buckets[i].first_item);
            }
            free(head->buckets);
            head->buckets = NULL;
        }
        next = head->next_to_free;
        head->next_to_free = NULL;
        free(head);
        head = next;
    }
    ht->rw_hash = NULL;
    free(ht->readers_alloc);
    ht->readers_alloc = NULL;
    ht->readers       = NULL;
    ht->nb_readers    = 0;
}

void parsec_hash_table_nolock_insert(parsec_hash_table_t *ht, parsec_hash_table_item_t *item)
{
    uint64_t hash, hash64;
    parsec_key_t key = item->key;
    hash64 = ht->key_functions.key_hash(key, ht->hash_data);
    hash = parsec_hash_table_universal_rehash(hash64, ht->rw_hash->nb_bits);
    parsec_key_handle_t handle = {.key = key, .hash64 = hash64, .hash = hash};
    parsec_hash_table_nolock_insert_handle(ht, &handle, item);
}


void parsec_hash_table_nolock_insert_handle(parsec_hash_table_t *ht,
                                            const parsec_key_handle_t *handle,
                                            parsec_hash_table_item_t *item)
{
    uint64_t hash;
    hash = handle->hash;
    item->next_item = ht->rw_hash->buckets[hash].first_item;
    item->hash64 = handle->hash64;
    ht->rw_hash->buckets[hash].first_item = item;
    ht->rw_hash->buckets[hash].cur_len++;
#if defined(PARSEC_DEBUG_NOISIER)
    {
        char estr[64];
        PARSEC_DEBUG_VERBOSE(20, parsec_debug_output, "Added item %p/%s into hash table %p in bucket %d",
                             item, ht->key_functions.key_print(estr, 64, item->key, ht->hash_data), ht, hash);
    }
#endif
}


static void *parsec_hash_table_nolock_remove_from_old_tables(parsec_hash_table_t *ht, parsec_key_t key)
{
    parsec_hash_table_head_t *head, *prev_head;
    parsec_hash_table_item_t *current_item, *prev_item;
    int32_t res;
    uint64_t hash;
    uint64_t hash64 = ht->key_functions.key_hash(key, ht->hash_data);
#if defined(HELPFIRST)
    uint64_t hash_main_bucket = parsec_hash_table_universal_rehash(hash64, ht->rw_hash->nb_bits);
#endif
    prev_head = ht->rw_hash;
    for(head = ht->rw_hash->next; NULL != head; head = head->next) {
        hash = parsec_hash_table_universal_rehash(ht->key_functions.key_hash(key, ht->hash_data), head->nb_bits);
        prev_item = NULL;
        parsec_atomic_lock(&head->buckets[hash].lock );
        current_item = head->buckets[hash].first_item;
        while( NULL != current_item ) {
            if( OPTIMIZED_EQUAL_TEST(current_item, key, hash64, ht) ) {
#if defined(PARSEC_DEBUG_NOISIER)
                char estr[64];
                PARSEC_DEBUG_VERBOSE(20, parsec_debug_output, "Removed item %p/%s from (old) hash table %p/%p in bucket %d",
                                     BASEADDROF(current_item, ht), ht->key_functions.key_print(estr, 64, key, ht->hash_data), ht, head, hash);
#endif
                if( NULL == prev_item ) {
                    head->buckets[hash].first_item = current_item->next_item;
                } else {
                    prev_item->next_item = current_item->next_item;
                }
                res = --(head->buckets[hash].cur_len);
                if( 0 == res ) {
                    res = parsec_atomic_fetch_dec_int32(&head->used_buckets);
                    if( 1 == res ) {
                        parsec_atomic_cas_ptr(&prev_head->next, head, head->next);
                    }
                }
                parsec_atomic_unlock(&head->buckets[hash].lock );
                return BASEADDROF(current_item, ht);
            }
#if defined(HELPFIRST)
            if( ht->key_functions.key_hash(current_item->key, ht->rw_hash->nb_bits, ht->hash_data) == hash_main_bucket ) {
                /* It's not the target item, but it's an item that goes in the
                 * same bucket as the target item, so we already have the lock
                 * on that bucket in the main table: insert it there costs not
                 * much and would help getting rid of old tables */
                 if( NULL == prev_item ) {
                     head->buckets[hash].first_item = current_item->next_item;
                 } else {
                     prev_item->next_item = current_item->next_item;
                 }
                 res = --(head->buckets[hash].cur_len);
                 if( 0 == res ) {
                     res = parsec_atomic_fetch_dec_int32(&head->used_buckets);
                     if( 1 == res ) {
                         parsec_atomic_cas_ptr(&prev_head->next, head, head->next);
                     }
                 }
                 parsec_hash_table_nolock_insert(ht, current_item);
                 if( NULL == prev_item )
                     current_item = head->buckets[hash].first_item;
                 else
                     current_item = prev_item->next_item;
            } else
#endif
            {
                prev_item = current_item;
                current_item = prev_item->next_item;
            }
        }
        parsec_atomic_unlock(&head->buckets[hash].lock );
        prev_head = head;
    }
    return NULL;
}

#if !defined(HELPFIRST)
static void *parsec_hash_table_nolock_find_in_old_tables(parsec_hash_table_t *ht, parsec_key_t key)
{
    parsec_hash_table_head_t *head, *prev_head = ht->rw_hash;
    parsec_hash_table_item_t *current_item, *prev_item = NULL;
    int res = 0;
    uint64_t hash, hash64 = ht->key_functions.key_hash(key, ht->hash_data);
    for(head = ht->rw_hash->next; NULL != head; head = head->next) {
        prev_item = NULL;
        hash = parsec_hash_table_universal_rehash(hash64, head->nb_bits);
        // We need the lock on the old tables, as some other thread might
        // be removing elements in this bucket, through remove_from_old_tables
        // and that thread relies on the low-level table locks
        parsec_atomic_lock( &head->buckets[hash].lock );
        for(current_item = head->buckets[hash].first_item;
            NULL != current_item;
            current_item = current_item->next_item) {
            if( OPTIMIZED_EQUAL_TEST(current_item, key, hash64, ht) ) {
#if defined(PARSEC_DEBUG_NOISIER)
                char estr[64];
                PARSEC_DEBUG_VERBOSE(20, parsec_debug_output, "Found item %p/%s into (old) hash table %p/%p in bucket %d",
                                     BASEADDROF(current_item, ht), ht->key_functions.key_print(estr, 64, key, ht->hash_data), ht, head, hash);
#endif
                // We already have the lock on the toplevel table bucket,
                // and we have the lock on the low-level table bucket... So
                // use the opportunity to move the element in the toplevel
                if(NULL == prev_item) {
                    head->buckets[hash].first_item = current_item->next_item;
                } else {
                    prev_item->next_item = current_item->next_item;
                }
                current_item->next_item = NULL;
                res = --(head->buckets[hash].cur_len);
                if( 0 == res ) {
                    res = parsec_atomic_fetch_dec_int32(&head->used_buckets);
                    if( 1 == res ) {
                        parsec_atomic_cas_ptr(&prev_head->next, head, head->next);
                    }
                }
                parsec_hash_table_nolock_insert(ht, current_item);
                parsec_atomic_unlock( &head->buckets[hash].lock );
                return BASEADDROF(current_item, ht);
            }
            prev_item = current_item;
        }
        parsec_atomic_unlock( &head->buckets[hash].lock );
        prev_head = head;
    }
    return NULL;
}
#endif

void *parsec_hash_table_nolock_find(parsec_hash_table_t *ht, parsec_key_t key)
{
    uint64_t hash;
    uint64_t hash64 = ht->key_functions.key_hash(key, ht->hash_data);
    hash = parsec_hash_table_universal_rehash(hash64, ht->rw_hash->nb_bits);
    parsec_key_handle_t handle = {.key = key, .hash64 = hash64, .hash = hash};
    return parsec_hash_table_nolock_find_handle(ht, &handle);
}


void *parsec_hash_table_nolock_find_handle(parsec_hash_table_t *ht,
                                           const parsec_key_handle_t* handle)
{
    parsec_hash_table_item_t *current_item;
    uint64_t hash;
    void *item;
    uint64_t hash64 = handle->hash64;
    hash = handle->hash;
    for(current_item = ht->rw_hash->buckets[hash].first_item;
        NULL != current_item;
        current_item = current_item->next_item) {
        if( OPTIMIZED_EQUAL_TEST(current_item, handle->key, hash64, ht) ) {
#if defined(PARSEC_DEBUG_NOISIER)
            char estr[64];
            PARSEC_DEBUG_VERBOSE(20, parsec_debug_output, "Found item %p/%s into hash table %p in bucket %d",
                                 BASEADDROF(current_item, ht),
                                 ht->key_functions.key_print(estr, 64, handle->key, ht->hash_data), ht, hash);
#endif
            return BASEADDROF(current_item, ht);
        }
    }
#if defined(HELPFIRST)
    item = parsec_hash_table_nolock_remove_from_old_tables(ht, key);
    if( NULL != item ) {
        current_item = ITEMADDROF(item, ht);
        parsec_hash_table_nolock_insert(ht, current_item);
    }
#else
    item = parsec_hash_table_nolock_find_in_old_tables(ht, handle->key);
#endif
    return item;
}

void *parsec_hash_table_nolock_remove(parsec_hash_table_t *ht, parsec_key_t key)
{
    uint64_t hash64 = ht->key_functions.key_hash(key, ht->hash_data);
    uint64_t hash = parsec_hash_table_universal_rehash(hash64, ht->rw_hash->nb_bits);
    parsec_key_handle_t handle = {.key = key, .hash64 = hash64, .hash = hash};
    return parsec_hash_table_nolock_remove_handle(ht, &handle);
}


void *parsec_hash_table_nolock_remove_handle(parsec_hash_table_t *ht,
                                             const parsec_key_handle_t* handle)
{
    parsec_hash_table_item_t *current_item, *prev_item;
    uint64_t hash64 = handle->hash64;
    uint64_t hash = handle->hash;
    prev_item = NULL;
    for(current_item = ht->rw_hash->buckets[hash].first_item;
        NULL != current_item;
        current_item = prev_item->next_item) {
        if( OPTIMIZED_EQUAL_TEST(current_item, handle->key, hash64, ht) ) {
            if( NULL == prev_item ) {
                ht->rw_hash->buckets[hash].first_item = current_item->next_item;
            } else {
                prev_item->next_item = current_item->next_item;
            }
            --(ht->rw_hash->buckets[hash].cur_len);
#if defined(PARSEC_DEBUG_NOISIER)
            char estr[64];
            PARSEC_DEBUG_VERBOSE(20, parsec_debug_output, "Removed item %p/%s from hash table %p in bucket %d",
                                 BASEADDROF(current_item, ht),
                                 ht->key_functions.key_print(estr, 64, handle->key, ht->hash_data), ht, hash);
#endif
            return BASEADDROF(current_item, ht);
        }
        prev_item = current_item;
    }
    return parsec_hash_table_nolock_remove_from_old_tables(ht, handle->key);
}


void parsec_hash_table_insert_impl(parsec_hash_table_t *ht, parsec_hash_table_item_t *item, const char *file, int line)
{
    uint64_t hash;
    parsec_hash_table_head_t *cur_head;
    int resize = 0;
    parsec_ht_read_enter(ht);
    cur_head = ht->rw_hash;
    hash = parsec_hash_table_universal_rehash(ht->key_functions.key_hash(item->key, ht->hash_data), ht->rw_hash->nb_bits);
    assert( hash < (1ULL<<ht->rw_hash->nb_bits) );
    parsec_atomic_lock(&ht->rw_hash->buckets[hash].lock);
    parsec_hash_table_nolock_insert(ht, item);
    if( ht->rw_hash->buckets[hash].cur_len > ht->max_collisions_hint ) {
        if( (int)ht->rw_hash->nb_bits + 1 < ht->max_table_nb_bits )
            resize = 1;
        else {
            if( !ht->warning_issued ) {
                parsec_warning("%s:%d -- Hash table has %d collisions in bucket %lu, but it already spans over %lu buckets. Performance might get very bad if more elements continue to stack in this bucket. Consider allowing larger resize with the MCA parameter parsec_hash_table_max_table_nb_bits",
                               file, line, ht->rw_hash->buckets[hash].cur_len, hash, (1UL<<ht->rw_hash->nb_bits));
                ht->warning_issued = 1;
            }
        }
    }
    parsec_atomic_unlock(&ht->rw_hash->buckets[hash].lock);
    parsec_ht_read_leave(ht);

    if( resize ) {
        parsec_ht_resize_enter(ht);
        if( cur_head == ht->rw_hash ) {
            /* Barring ABA problems, nobody resized the hash table;
             * Good enough hint that it's our role to do so */
            parsec_hash_table_resize(ht);
        }
            /* Otherwise, let's assume somebody resized already */
        parsec_ht_resize_leave(ht);
    }
}

void *parsec_hash_table_find(parsec_hash_table_t *ht, parsec_key_t key)
{
    uint64_t hash;
    void *ret;
    parsec_ht_read_enter(ht);
    hash = parsec_hash_table_universal_rehash(ht->key_functions.key_hash(key, ht->hash_data), ht->rw_hash->nb_bits);
    assert( hash < (1ULL<<ht->rw_hash->nb_bits) );
    parsec_atomic_lock(&ht->rw_hash->buckets[hash].lock);
    ret = parsec_hash_table_nolock_find(ht, key);
    parsec_atomic_unlock(&ht->rw_hash->buckets[hash].lock);
    parsec_ht_read_leave(ht);
    return ret;
}

void *parsec_hash_table_remove(parsec_hash_table_t *ht, parsec_key_t key)
{
    uint64_t hash;
    void *ret;
    parsec_ht_read_enter(ht);
    hash = parsec_hash_table_universal_rehash(ht->key_functions.key_hash(key, ht->hash_data), ht->rw_hash->nb_bits);
    assert( hash < (1ULL<<ht->rw_hash->nb_bits) );
    parsec_atomic_lock(&ht->rw_hash->buckets[hash].lock);
    ret = parsec_hash_table_nolock_remove(ht, key);
    parsec_atomic_unlock(&ht->rw_hash->buckets[hash].lock);
    parsec_ht_read_leave(ht);
    return ret;
}

void parsec_hash_table_stat(parsec_hash_table_t *ht)
{
    parsec_hash_table_head_t *head;
    double mean, M2, delta, delta2;
    int n, min, max;
    int nb;
    uint32_t i, j;
    parsec_hash_table_item_t *current_item;

    for(head = ht->rw_hash, j=0; NULL != head; head = head->next, j++) {
        n = 0;
        min = -1;
        max = -1;
        mean = 0.0;
        M2 = 0.0;
        for(i = 0; i < (1ULL<<head->nb_bits); i++) {
            nb = 0;
            for(current_item = head->buckets[i].first_item;
                current_item != NULL;
                current_item = current_item->next_item) {
                nb++;
            }

            n++;
            delta = (double)nb - mean;
            mean += delta/n;
            delta2 = (double)nb - mean;
            M2 += delta*delta2;

            if( min == -1 || nb < min )
                min = nb;
            if( max == -1 || nb > max )
                max = nb;
        }
        printf("table %p level %d: %d lists, of length %d to %d average length: %g and variance %g\n",
               ht, j, n, min, max, mean, M2/(n-1));
    }
}

void parsec_hash_table_for_all(parsec_hash_table_t* ht, parsec_hash_elem_fct_t fct, void* cb_data)
{
    parsec_hash_table_head_t *head;
    parsec_hash_table_item_t *current_item;
    void* user_item;

    for( head = ht->rw_hash; NULL != head; head = head->next ) {
        for( size_t i = 0; i < (1ULL<<head->nb_bits); i++ ) {
            current_item = head->buckets[i].first_item;
            /* Iterating the list to check if we have the element */
            while( NULL != current_item ) {
                user_item = parsec_hash_table_item_lookup(ht, current_item);
                current_item = current_item->next_item;
                fct( user_item, cb_data );
            }
        }
    }
}

char *parsec_hash_table_generic_64bits_key_print(char *buffer, size_t buffer_size, parsec_key_t k, void *user_data)
{
    (void)user_data;
    snprintf(buffer, buffer_size, "%016"PRIu64, (uint64_t)(uintptr_t)k);
    return buffer;
}

uint64_t parsec_hash_table_generic_64bits_key_hash(parsec_key_t key, void *user_data)
{
    (void)user_data;
    return (uint64_t)key;
}

parsec_key_fn_t parsec_hash_table_generic_key_fn = {
        .key_equal = parsec_hash_table_generic_64bits_key_equal,
        .key_hash  = parsec_hash_table_generic_64bits_key_hash,
        .key_print = parsec_hash_table_generic_64bits_key_print
};
