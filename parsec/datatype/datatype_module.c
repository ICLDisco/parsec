/*
 * Copyright (c) 2026      NVIDIA Corporation.  All rights reserved.
 */

#include "parsec/parsec_config.h"
#include "parsec/datatype_module.h"
#include "parsec/utils/debug.h"
#include "parsec/sys/atomic.h"
#include "parsec/class/parsec_hash_table.h"

#include <inttypes.h>
#include <stdio.h>
#include <stdlib.h>
#include <string.h>

#if !defined(PARSEC_HAVE_MPI)
extern const parsec_datatype_module_t parsec_datatype_basic_module;
#define PARSEC_DATATYPE_DEFAULT_MODULE (&parsec_datatype_basic_module)
static const parsec_datatype_module_t *parsec_datatype_selected_module = PARSEC_DATATYPE_DEFAULT_MODULE;
#else
#define PARSEC_DATATYPE_DEFAULT_MODULE NULL
/*
 * MPI-enabled builds start without a datatype backend on purpose: the selected
 * communication component owns the datatype representation and installs the
 * matching module during parsec_comm_engine_init().
 */
static const parsec_datatype_module_t *parsec_datatype_selected_module = NULL;
#endif

static int
parsec_datatype_module_ready(void)
{
    if( NULL != parsec_datatype_selected_module ) {
        return 1;
    }

    parsec_warning("No datatype backend has been installed");
    return 0;
}

int
parsec_datatype_module_install(const parsec_datatype_module_t *module)
{
    if( NULL == module ) {
        return PARSEC_ERR_BAD_PARAM;
    }
    if( (NULL == module->size) ||
        (NULL == module->extent) ||
        (NULL == module->free) ||
        (NULL == module->create_contiguous) ||
        (NULL == module->create_vector) ||
        (NULL == module->create_hvector) ||
        (NULL == module->create_indexed) ||
        (NULL == module->create_indexed_block) ||
        (NULL == module->create_struct) ||
        (NULL == module->create_resized) ||
        (NULL == module->contiguous) ) {
        return PARSEC_ERR_BAD_PARAM;
    }

    parsec_datatype_selected_module = module;
    return PARSEC_SUCCESS;
}

int
parsec_datatype_module_uninstall(void)
{
    parsec_datatype_selected_module = PARSEC_DATATYPE_DEFAULT_MODULE;
    return PARSEC_SUCCESS;
}

int
parsec_type_size(parsec_datatype_t type, int *size)
{
    if( !parsec_datatype_module_ready() ) {
        return PARSEC_ERR_NOT_FOUND;
    }
    return parsec_datatype_selected_module->size(type, size);
}

int
parsec_type_extent(parsec_datatype_t type, ptrdiff_t *lb, ptrdiff_t *extent)
{
    if( !parsec_datatype_module_ready() ) {
        return PARSEC_ERR_NOT_FOUND;
    }
    return parsec_datatype_selected_module->extent(type, lb, extent);
}

int
parsec_type_true_extent(parsec_datatype_t type, ptrdiff_t *true_lb, ptrdiff_t *true_extent)
{
    if( !parsec_datatype_module_ready() ) {
        return PARSEC_ERR_NOT_FOUND;
    }
    /* Optional: without it, the type touches what its extent says. */
    if( NULL == parsec_datatype_selected_module->true_extent ) {
        return parsec_datatype_selected_module->extent(type, true_lb, true_extent);
    }
    return parsec_datatype_selected_module->true_extent(type, true_lb, true_extent);
}

/*
 * The datatypes with more than one owner, or registered under a key. Each is
 * in a table indexed by datatype, and the keyed ones in a table indexed by
 * key. The references of a keyed datatype change under the lock of the
 * bucket of its key, so that a lookup cannot find a datatype being freed;
 * the bucket of a key is locked before the bucket of a datatype.
 */
typedef struct shared_key_s {
    size_t size;
    const void *bytes;
} shared_key_t;

typedef struct shared_datatype_s {
    parsec_hash_table_item_t by_type;
    parsec_hash_table_item_t by_key;
    parsec_datatype_t type;
    int32_t references;
    shared_key_t key;  /* size 0: found only through the datatype */
    char key_bytes[];
} shared_datatype_t;

static parsec_hash_table_t *shared_by_type = NULL;
static parsec_hash_table_t *shared_by_key = NULL;
static parsec_atomic_lock_t shared_tables_lock = PARSEC_ATOMIC_UNLOCKED;

static uint64_t type_hash(parsec_key_t k, void *data)
{
    (void)data;
    /* the handles can be aligned pointers: mix the low bits */
    uint64_t h = (uint64_t)k * 0x9e3779b97f4a7c15ULL;
    return h ^ (h >> 32);
}

static uint64_t key_hash(parsec_key_t k, void *data)
{
    const shared_key_t *key = (const shared_key_t*)k;
    const unsigned char *bytes = key->bytes;
    uint64_t h = 0xcbf29ce484222325ULL;  /* FNV-1a */
    (void)data;
    for( size_t i = 0; i < key->size; i++ ) {
        h = (h ^ bytes[i]) * 0x100000001b3ULL;
    }
    return h;
}

static int key_equal(parsec_key_t a, parsec_key_t b, void *data)
{
    const shared_key_t *ka = (const shared_key_t*)a, *kb = (const shared_key_t*)b;
    (void)data;
    return (ka->size == kb->size) && (0 == memcmp(ka->bytes, kb->bytes, ka->size));
}

static char *key_print(char *buffer, size_t buffer_size, parsec_key_t k, void *data)
{
    const shared_key_t *key = (const shared_key_t*)k;
    snprintf(buffer, buffer_size, "<%zu bytes, hash %" PRIx64 ">", key->size, key_hash(k, data));
    return buffer;
}

static parsec_key_fn_t type_key_fns = {
    .key_equal = parsec_hash_table_generic_64bits_key_equal,
    .key_print = parsec_hash_table_generic_64bits_key_print,
    .key_hash  = type_hash
};

static parsec_key_fn_t shared_key_fns = {
    .key_equal = key_equal,
    .key_print = key_print,
    .key_hash  = key_hash
};

static void shared_tables_init(void)
{
    parsec_atomic_lock(&shared_tables_lock);
    if( NULL == shared_by_key ) {
        parsec_hash_table_t *by_type = PARSEC_OBJ_NEW(parsec_hash_table_t);
        parsec_hash_table_t *by_key = PARSEC_OBJ_NEW(parsec_hash_table_t);
        parsec_hash_table_init(by_type, offsetof(shared_datatype_t, by_type), 6, type_key_fns, NULL);
        parsec_hash_table_init(by_key, offsetof(shared_datatype_t, by_key), 6, shared_key_fns, NULL);
        shared_by_type = by_type;
        parsec_atomic_wmb();
        shared_by_key = by_key;
    }
    parsec_atomic_unlock(&shared_tables_lock);
}

static void shared_entry_drop(void *item, void *data)
{
    shared_datatype_t *entry = item;
    (void)data;
    parsec_hash_table_nolock_remove(shared_by_type, entry->by_type.key);
    if( 0 != entry->key.size ) {
        parsec_hash_table_nolock_remove(shared_by_key, entry->by_key.key);
    }
    free(entry);
}

void
parsec_datatype_shared_fini(void)
{
    parsec_atomic_lock(&shared_tables_lock);
    if( NULL != shared_by_key ) {
        /* The datatypes left belong to owners that did not free them */
        parsec_hash_table_for_all(shared_by_type, shared_entry_drop, NULL);
        parsec_hash_table_fini(shared_by_type);
        parsec_hash_table_fini(shared_by_key);
        PARSEC_OBJ_RELEASE(shared_by_type);
        PARSEC_OBJ_RELEASE(shared_by_key);
        shared_by_type = NULL;
        shared_by_key = NULL;
    }
    parsec_atomic_unlock(&shared_tables_lock);
}

static shared_datatype_t *find_by_type(parsec_datatype_t type)
{
    parsec_key_t k = (parsec_key_t)type;
    shared_datatype_t *entry;
    parsec_hash_table_lock_bucket(shared_by_type, k);
    entry = parsec_hash_table_nolock_find(shared_by_type, k);
    parsec_hash_table_unlock_bucket(shared_by_type, k);
    return entry;
}

int
parsec_type_free(parsec_datatype_t *type)
{
    shared_datatype_t *entry = NULL;

    if( !parsec_datatype_module_ready() ) {
        return PARSEC_ERR_NOT_FOUND;
    }
    /* The caller owns a reference: the entry stays until it releases it */
    if( (NULL != shared_by_key) && (NULL != (entry = find_by_type(*type))) ) {
        parsec_key_t tk = entry->by_type.key;
        int last;
        if( 0 != entry->key.size ) {
            parsec_key_t kk = entry->by_key.key;
            parsec_hash_table_lock_bucket(shared_by_key, kk);
            last = (1 == parsec_atomic_fetch_dec_int32(&entry->references));
            if( last ) parsec_hash_table_nolock_remove(shared_by_key, kk);
            parsec_hash_table_unlock_bucket(shared_by_key, kk);
            if( last ) parsec_hash_table_remove(shared_by_type, tk);
        } else {
            parsec_hash_table_lock_bucket(shared_by_type, tk);
            last = (1 == parsec_atomic_fetch_dec_int32(&entry->references));
            if( last ) parsec_hash_table_nolock_remove(shared_by_type, tk);
            parsec_hash_table_unlock_bucket(shared_by_type, tk);
        }
        if( !last ) {
            *type = PARSEC_DATATYPE_NULL;
            return PARSEC_SUCCESS;
        }
        free(entry);
    }
    return parsec_datatype_selected_module->free(type);
}

int
parsec_type_retain(parsec_datatype_t type)
{
    parsec_key_t k = (parsec_key_t)type;
    shared_datatype_t *entry;

    if( PARSEC_DATATYPE_NULL == type ) return PARSEC_ERR_BAD_PARAM;
    if( NULL == shared_by_key ) shared_tables_init();
    parsec_hash_table_lock_bucket(shared_by_type, k);
    entry = parsec_hash_table_nolock_find(shared_by_type, k);
    if( NULL != entry ) {
        /* The caller owns a reference: this one cannot be the last */
        parsec_atomic_fetch_inc_int32(&entry->references);
    } else {
        entry = malloc(sizeof(shared_datatype_t));
        entry->type = type;
        entry->references = 2;  /* the owner it had so far, and the new one */
        entry->key = (shared_key_t){ .size = 0, .bytes = NULL };
        entry->by_type.key = k;
        parsec_hash_table_nolock_insert(shared_by_type, &entry->by_type);
    }
    parsec_hash_table_unlock_bucket(shared_by_type, k);
    return PARSEC_SUCCESS;
}

/* With the bucket of the key locked */
static int find_by_key(parsec_datatype_t *type, parsec_key_t k)
{
    shared_datatype_t *entry = parsec_hash_table_nolock_find(shared_by_key, k);
    if( NULL == entry ) return 0;
    parsec_atomic_fetch_inc_int32(&entry->references);
    *type = entry->type;
    return 1;
}

int
parsec_type_get_shared(parsec_datatype_t *type, const void *key, size_t key_size,
                       int (*create)(parsec_datatype_t *type, const void *key))
{
    shared_key_t lookup = { .size = key_size, .bytes = key };
    parsec_key_t k = (parsec_key_t)&lookup;
    shared_datatype_t *entry;
    parsec_datatype_t created;
    int rc;

    if( 0 == key_size ) return PARSEC_ERR_BAD_PARAM;
    if( NULL == shared_by_key ) shared_tables_init();
    parsec_hash_table_lock_bucket(shared_by_key, k);
    rc = find_by_key(type, k);
    parsec_hash_table_unlock_bucket(shared_by_key, k);
    if( rc ) return PARSEC_SUCCESS;

    /* Without a lock: create may build and free intermediate datatypes */
    rc = create(&created, key);
    if( PARSEC_SUCCESS != rc ) return rc;
    entry = malloc(sizeof(shared_datatype_t) + key_size);
    entry->type = created;
    entry->references = 1;
    memcpy(entry->key_bytes, key, key_size);
    entry->key = (shared_key_t){ .size = key_size, .bytes = entry->key_bytes };
    entry->by_key.key = (parsec_key_t)&entry->key;
    entry->by_type.key = (parsec_key_t)created;

    parsec_hash_table_lock_bucket(shared_by_key, k);
    if( find_by_key(type, k) ) {
        /* Another thread registered the same key in the meantime */
        parsec_hash_table_unlock_bucket(shared_by_key, k);
        free(entry);
        (void)parsec_datatype_selected_module->free(&created);
        return PARSEC_SUCCESS;
    }
    parsec_hash_table_nolock_insert(shared_by_key, &entry->by_key);
    parsec_hash_table_insert(shared_by_type, &entry->by_type);
    *type = created;
    parsec_hash_table_unlock_bucket(shared_by_key, k);
    return PARSEC_SUCCESS;
}

int
parsec_type_create_contiguous(int count,
                              parsec_datatype_t oldtype,
                              parsec_datatype_t *newtype)
{
    if( !parsec_datatype_module_ready() ) {
        return PARSEC_ERR_NOT_FOUND;
    }
    return parsec_datatype_selected_module->create_contiguous(count, oldtype, newtype);
}

int
parsec_type_create_vector(int count,
                          int blocklength,
                          int stride,
                          parsec_datatype_t oldtype,
                          parsec_datatype_t *newtype)
{
    if( !parsec_datatype_module_ready() ) {
        return PARSEC_ERR_NOT_FOUND;
    }
    return parsec_datatype_selected_module->create_vector(count, blocklength, stride,
                                                          oldtype, newtype);
}

int
parsec_type_create_hvector(int count,
                           int blocklength,
                           ptrdiff_t stride,
                           parsec_datatype_t oldtype,
                           parsec_datatype_t *newtype)
{
    if( !parsec_datatype_module_ready() ) {
        return PARSEC_ERR_NOT_FOUND;
    }
    return parsec_datatype_selected_module->create_hvector(count, blocklength, stride,
                                                           oldtype, newtype);
}

int
parsec_type_create_indexed(int count,
                           const int array_of_blocklengths[],
                           const int array_of_displacements[],
                           parsec_datatype_t oldtype,
                           parsec_datatype_t *newtype)
{
    if( !parsec_datatype_module_ready() ) {
        return PARSEC_ERR_NOT_FOUND;
    }
    return parsec_datatype_selected_module->create_indexed(count, array_of_blocklengths,
                                                           array_of_displacements,
                                                           oldtype, newtype);
}

int
parsec_type_create_indexed_block(int count,
                                 int blocklength,
                                 const int array_of_displacements[],
                                 parsec_datatype_t oldtype,
                                 parsec_datatype_t *newtype)
{
    if( !parsec_datatype_module_ready() ) {
        return PARSEC_ERR_NOT_FOUND;
    }
    return parsec_datatype_selected_module->create_indexed_block(count, blocklength,
                                                                 array_of_displacements,
                                                                 oldtype, newtype);
}

int
parsec_type_create_struct(int count,
                          const int array_of_blocklengths[],
                          const ptrdiff_t array_of_displacements[],
                          const parsec_datatype_t array_of_types[],
                          parsec_datatype_t *newtype)
{
    if( !parsec_datatype_module_ready() ) {
        return PARSEC_ERR_NOT_FOUND;
    }
    return parsec_datatype_selected_module->create_struct(count, array_of_blocklengths,
                                                          array_of_displacements,
                                                          array_of_types, newtype);
}

int
parsec_type_create_resized(parsec_datatype_t oldtype,
                           ptrdiff_t lb,
                           ptrdiff_t extent,
                           parsec_datatype_t *newtype)
{
    if( !parsec_datatype_module_ready() ) {
        return PARSEC_ERR_NOT_FOUND;
    }
    return parsec_datatype_selected_module->create_resized(oldtype, lb, extent, newtype);
}

int
parsec_type_match(parsec_datatype_t dtt1, parsec_datatype_t dtt2)
{
    return (dtt1 == dtt2 ? PARSEC_SUCCESS : PARSEC_ERROR);
}

int
parsec_type_contiguous(parsec_datatype_t dtt)
{
    if( !parsec_datatype_module_ready() ) {
        return PARSEC_ERR_NOT_FOUND;
    }
    return parsec_datatype_selected_module->contiguous(dtt);
}

int
parsec_type_contiguous_in_order(parsec_datatype_t dtt)
{
    if( !parsec_datatype_module_ready() ) {
        return PARSEC_ERR_NOT_FOUND;
    }
    /* Optional: a backend without it cannot tell. */
    if( NULL == parsec_datatype_selected_module->contiguous_in_order ) {
        return PARSEC_ERR_NOT_SUPPORTED;
    }
    return parsec_datatype_selected_module->contiguous_in_order(dtt);
}

int
parsec_type_get_name(parsec_datatype_t type, char *name, size_t size)
{
    /* No warning when the backend is missing: this is for traces, which may
     * come before it is installed or after it is gone. */
    if( (NULL != parsec_datatype_selected_module) &&
        (NULL != parsec_datatype_selected_module->get_name) &&
        (PARSEC_SUCCESS == parsec_datatype_selected_module->get_name(type, name, size)) ) {
        return PARSEC_SUCCESS;
    }
    snprintf(name, size, "0x%" PRIxPTR, (uintptr_t)type);
    return PARSEC_ERR_NOT_SUPPORTED;
}

int
parsec_type_set_name(parsec_datatype_t type, const char *name)
{
    if( (NULL == parsec_datatype_selected_module) ||
        (NULL == parsec_datatype_selected_module->set_name) ) {
        return PARSEC_ERR_NOT_SUPPORTED;
    }
    return parsec_datatype_selected_module->set_name(type, name);
}
