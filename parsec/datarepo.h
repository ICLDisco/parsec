/*
 * Copyright (c) 2009-2020 The University of Tennessee and The University
 *                         of Tennessee Research Foundation.  All rights
 *                         reserved.
 */

#ifndef PARSEC_DATAREPO_H_HAS_BEEN_INCLUDED
#define PARSEC_DATAREPO_H_HAS_BEEN_INCLUDED

#include "parsec/runtime.h"
#include "parsec/sys/atomic.h"
#include "parsec/class/parsec_hash_table.h"
#include <assert.h>
#include <stdint.h>

/** @defgroup parsec_internal_datarepo Data Repositories
 *  @ingroup parsec_internal
 *    Data Repositories store data objects into hash tables
 *    for tasks to retrieve them when they become schedulable.
 *  @addtogroup parsec_internal_datarepo
 *  @{
 */

typedef struct data_repo_entry_s data_repo_entry_t;
typedef struct data_repo_head_s  data_repo_head_t;

struct parsec_data_copy_s;
struct parsec_datacopy_future_t;

/**
 * Hash table:
 *  Because threads are allowed to use elements deposited in the hash table
 *  while we are still discovering how many times these elements will be used,
 *  it is necessary to
 *     - use a positive reference counting method only.
 *       Think for example if 10 threads decrement the reference counter, while
 *       the thread that pushes the element is still counting. The reference counter
 *       goes negative. Bad.
 *     - use a retaining facility.
 *       Think for example that the thread that pushes the element computed for now that
 *       the limit is going to be 3. While it's still exploring the dependencies, other
 *       threads use this element 3 times. The element is going to be removed while the
 *       pushing thread is still exploring, and SEGFAULT will occur.
 *
 *  An alternative solution consisted in having a function that will compute how many
 *  times the element will be used at creation time, and keep this for the whole life
 *  of the entry without changing it. But this requires to write a specialized function
 *  dumped by the precompiler, that will do a loop on the predicates. This was ruled out.
 *
 *  The element can still be inserted in the table, counted for some data (not all),
 *  used by some tasks (not all), removed from the table, then re-inserted when a
 *  new data arrives that the previous tasks did not depend upon.
 *
 *  Here is how it is used:
 *    the table is created with data_repo_create_nothreadsafe
 *    entries can be looked up with data_repo_lookup_entry (no side effect on the counters)
 *    entries are created using data_repo_lookup_entry_and_create. This turns the retained flag on.
 *    The same thread that called data_repo_lookup_entry_and_create must eventually call
 *    data_repo_entry_addto_usage_limit to set the usage limit and remove the retained flag.
 *    Between the two calls, any thread can call data_repo_lookup_entry and
 *    data_repo_entry_used_once if the entry has been "used". When data_repo_entry_addto_usage_limit
 *    has been called the same number of times as data_repo_lookup_entry_and_create and data_repo_entry_used_once
 *    has been called N times where N is the sum of the usagelmt parameters of data_repo_lookup_entry_and_create,
 *    the entry is garbage collected from the hash table. Notice that the values pointed by the entry
 *    are not collected.
 */

/**
 * data_repo_entries as mempool manageable elements:
 *  a mempool manageable element must be a parsec_list_item_t,
 *  and it must have a pointer to it's own mempool_thread_t.
 * Thus, we use the parsec_list_item_t to point to the next fields,
 * although this is not done atomically at the datarepo level (not
 * needed).
 */

#define PARSEC_DEFAULT_DATAREPO_HASH_LENGTH 4096

/*
 * A slot of an entry, data[flow], holds either a copy or a promise of one, a
 * datacopy future, told apart by the low bit of the pointer. Whoever stores a
 * copy takes a reference for each task that will take the copy out.
 */
static inline int parsec_repo_slot_is_promise(const struct parsec_data_copy_s *slot)
{
    return (int)((uintptr_t)slot & 1);
}

static inline struct parsec_data_copy_s *
parsec_repo_slot_of_promise(struct parsec_datacopy_future_t *promise)
{
    return (struct parsec_data_copy_s*)((uintptr_t)promise | 1);
}

static inline struct parsec_datacopy_future_t *
parsec_repo_slot_promise(const struct parsec_data_copy_s *slot)
{
    assert(parsec_repo_slot_is_promise(slot));
    return (struct parsec_datacopy_future_t*)((uintptr_t)slot - 1);
}

struct data_repo_entry_s {
    parsec_list_item_t         data_repo_next_item;
    parsec_thread_mempool_t   *data_repo_mempool_owner;
    void*                      generator;
    parsec_hash_table_item_t   ht_item;
    volatile int32_t           usagecnt;
    volatile int32_t           usagelmt;
    volatile int32_t           retained;
#if defined(PARSEC_SIM)
    int                        sim_exec_date;
#endif
#if defined(PARSEC_DEBUG_PARANOID)
    volatile int32_t           refs_handed;  /**< references taken for the copies held in data[] */
    volatile int32_t           refs_taken;   /**< references the successors took out */
#endif
    struct parsec_data_copy_s *data[1];
};

/* Debug builds count the references handed over through the copies of an entry:
 * every one must have been taken out when the entry is freed. */
static inline void parsec_repo_entry_refs_handed(data_repo_entry_t *entry, int32_t refs)
{
#if defined(PARSEC_DEBUG_PARANOID)
    (void)parsec_atomic_fetch_add_int32(&entry->refs_handed, refs);
#else
    (void)entry; (void)refs;
#endif
}

static inline void parsec_repo_entry_ref_taken(data_repo_entry_t *entry)
{
#if defined(PARSEC_DEBUG_PARANOID)
    (void)parsec_atomic_fetch_inc_int32(&entry->refs_taken);
#else
    (void)entry;
#endif
}

struct data_repo_s {
    parsec_hash_table_t table;
    unsigned int       nbdata;
};
typedef struct data_repo_s data_repo_t;

BEGIN_C_DECLS

data_repo_t*
data_repo_create_nothreadsafe(unsigned int hashsize_hint, parsec_key_fn_t key_functions, void *key_hash_data, unsigned int nbdata);

data_repo_entry_t*
data_repo_lookup_entry(data_repo_t *repo, parsec_key_t key);

/* If using lookup_and_create, don't forget to call add_to_usage_limit on the same entry when
 * you're done counting the number of references, otherwise the entry is non erasable.
 * See comment near the structure definition.
 */
#if defined(PARSEC_DEBUG_NOISIER)

# define data_repo_lookup_entry_and_create(eu, repo, key)               \
    __data_repo_lookup_entry_and_create(eu, repo, key, #repo, __FILE__, __LINE__)
data_repo_entry_t*
__data_repo_lookup_entry_and_create(parsec_execution_stream_t *eu, data_repo_t *repo, parsec_key_t key,
                                    const char *tablename, const char *file, int line);

# define data_repo_entry_used_once(repo, key)                       \
    __data_repo_entry_used_once(repo, key, #repo, __FILE__, __LINE__)
void
__data_repo_entry_used_once(data_repo_t *repo, parsec_key_t key,
                            const char *tablename, const char *file, int line);

# define data_repo_entry_addto_usage_limit(repo, key, usagelmt)         \
    __data_repo_entry_addto_usage_limit(repo, key, usagelmt, #repo, __FILE__, __LINE__)
void
__data_repo_entry_addto_usage_limit(data_repo_t *repo, parsec_key_t key, uint32_t usagelmt,
                                    const char *tablename, const char *file, int line);

#else

# define data_repo_lookup_entry_and_create(eu, repo, key)   \
    __data_repo_lookup_entry_and_create(eu, repo, key)
data_repo_entry_t*
__data_repo_lookup_entry_and_create(parsec_execution_stream_t *es, data_repo_t *repo, parsec_key_t key);

# define data_repo_entry_used_once(repo, key) __data_repo_entry_used_once(repo, key)
void
__data_repo_entry_used_once(data_repo_t *repo, parsec_key_t key);

# define data_repo_entry_addto_usage_limit(repo, key, usagelmt) \
    __data_repo_entry_addto_usage_limit(repo, key, usagelmt)
void
__data_repo_entry_addto_usage_limit(data_repo_t *repo, parsec_key_t key, uint32_t usagelmt);

#endif

void data_repo_destroy_nothreadsafe(data_repo_t *repo);

/** @} */

END_C_DECLS

#endif  /* PARSEC_DATAREPO_H_HAS_BEEN_INCLUDED */
