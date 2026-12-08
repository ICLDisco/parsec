/*
 * Copyright (c) 2026      NVIDIA Corporation.  All rights reserved.
 */

#include "parsec/parsec_config.h"
#include "parsec/constants.h"
#include "parsec/utils/kv_config.h"

#include <errno.h>
#include <inttypes.h>
#include <stdint.h>
#include <stdio.h>
#include <stdlib.h>
#include <string.h>

/* Independent from the rest of the runtime: usable before parsec_init() and after parsec_fini().
 * The keys are strings, nothing tells yet what they are for: parsec_mca_overlay_create() makes
 * of them what the MCA parameters, registered by then, say. */

typedef struct parsec_config_entry_s {
    char *key;
    char *value;
} parsec_config_entry_t;

/** The shared part: only modified by a handle that is alone on it. */
typedef struct parsec_config_store_s {
    int32_t                refcount;  /**< number of handles that use this store */
    int                    count;     /**< number of entries in use */
    int                    capacity;  /**< number of entries allocated */
    parsec_config_entry_t *entries;
} parsec_config_store_t;

struct parsec_config_s {
    parsec_config_store_t *store;
};

static parsec_config_store_t *config_store_new(int capacity)
{
    parsec_config_store_t *store = (parsec_config_store_t*)calloc(1, sizeof(*store));
    if( NULL == store ) {
        return NULL;
    }
    if( capacity > 0 ) {
        store->entries = (parsec_config_entry_t*)calloc((size_t)capacity, sizeof(parsec_config_entry_t));
        if( NULL == store->entries ) {
            free(store);
            return NULL;
        }
        store->capacity = capacity;
    }
    store->refcount = 1;
    return store;
}

static void config_store_release(parsec_config_store_t *store)
{
    /* The thread that frees must see what the others did */
    if( 1 != __atomic_fetch_sub(&store->refcount, 1, __ATOMIC_ACQ_REL) ) {
        return;
    }
    for( int i = 0; i < store->count; i++ ) {
        free(store->entries[i].key);
        free(store->entries[i].value);
    }
    free(store->entries);
    free(store);
}

static parsec_config_store_t *config_store_clone(const parsec_config_store_t *store)
{
    /* Room for the first sets after the copy */
    parsec_config_store_t *copy = config_store_new(store->count + 4);
    if( NULL == copy ) {
        return NULL;
    }
    for( int i = 0; i < store->count; i++ ) {
        copy->entries[i].key   = strdup(store->entries[i].key);
        copy->entries[i].value = strdup(store->entries[i].value);
        copy->count = i + 1;
        if( (NULL == copy->entries[i].key) || (NULL == copy->entries[i].value) ) {
            config_store_release(copy);
            return NULL;
        }
    }
    return copy;
}

static int config_store_find(const parsec_config_store_t *store, const char *key)
{
    for( int i = 0; i < store->count; i++ ) {
        if( 0 == strcmp(store->entries[i].key, key) ) {
            return i;
        }
    }
    return -1;
}

/** Copy the store if shared. A store seen as shared may stop being so meanwhile (an extra copy, harmless). */
static int config_detach(parsec_config_t *config)
{
    parsec_config_store_t *copy;

    if( 1 == __atomic_load_n(&config->store->refcount, __ATOMIC_ACQUIRE) ) {
        return PARSEC_SUCCESS;
    }
    copy = config_store_clone(config->store);
    if( NULL == copy ) {
        return PARSEC_ERR_OUT_OF_RESOURCE;
    }
    config_store_release(config->store);
    config->store = copy;
    return PARSEC_SUCCESS;
}

int parsec_config_create(parsec_config_t **config)
{
    parsec_config_t *handle;

    if( NULL == config ) {
        return PARSEC_ERR_BAD_PARAM;
    }
    handle = (parsec_config_t*)malloc(sizeof(*handle));
    if( NULL == handle ) {
        return PARSEC_ERR_OUT_OF_RESOURCE;
    }
    handle->store = config_store_new(0);
    if( NULL == handle->store ) {
        free(handle);
        return PARSEC_ERR_OUT_OF_RESOURCE;
    }
    *config = handle;
    return PARSEC_SUCCESS;
}

int parsec_config_dup(const parsec_config_t *config, parsec_config_t **dup)
{
    parsec_config_t *handle;

    if( (NULL == config) || (NULL == dup) ) {
        return PARSEC_ERR_BAD_PARAM;
    }
    handle = (parsec_config_t*)malloc(sizeof(*handle));
    if( NULL == handle ) {
        return PARSEC_ERR_OUT_OF_RESOURCE;
    }
    handle->store = config->store;
    __atomic_fetch_add(&handle->store->refcount, 1, __ATOMIC_RELAXED);
    *dup = handle;
    return PARSEC_SUCCESS;
}

int parsec_config_free(parsec_config_t **config)
{
    if( NULL == config ) {
        return PARSEC_ERR_BAD_PARAM;
    }
    if( NULL != *config ) {
        config_store_release((*config)->store);
        free(*config);
        *config = NULL;
    }
    return PARSEC_SUCCESS;
}

int parsec_config_set(parsec_config_t *config, const char *key, const char *value)
{
    parsec_config_store_t *store;
    char *new_key, *new_value;
    int rc, index;

    if( (NULL == config) || (NULL == key) || ('\0' == key[0]) || (NULL == value) ) {
        return PARSEC_ERR_BAD_PARAM;
    }
    if( PARSEC_SUCCESS != (rc = config_detach(config)) ) {
        return rc;
    }
    store = config->store;

    new_value = strdup(value);
    if( NULL == new_value ) {
        return PARSEC_ERR_OUT_OF_RESOURCE;
    }
    index = config_store_find(store, key);
    if( index >= 0 ) {
        free(store->entries[index].value);
        store->entries[index].value = new_value;
        return PARSEC_SUCCESS;
    }

    if( store->count == store->capacity ) {
        int capacity = (0 == store->capacity) ? 8 : 2 * store->capacity;
        parsec_config_entry_t *entries = (parsec_config_entry_t*)realloc(store->entries,
                                                                         (size_t)capacity * sizeof(*entries));
        if( NULL == entries ) {
            free(new_value);
            return PARSEC_ERR_OUT_OF_RESOURCE;
        }
        store->entries  = entries;
        store->capacity = capacity;
    }
    new_key = strdup(key);
    if( NULL == new_key ) {
        free(new_value);
        return PARSEC_ERR_OUT_OF_RESOURCE;
    }
    store->entries[store->count].key   = new_key;
    store->entries[store->count].value = new_value;
    store->count++;
    return PARSEC_SUCCESS;
}

int parsec_config_delete(parsec_config_t *config, const char *key)
{
    parsec_config_store_t *store;
    int rc, index;

    if( (NULL == config) || (NULL == key) ) {
        return PARSEC_ERR_BAD_PARAM;
    }
    /* Do not copy a shared store for nothing */
    if( config_store_find(config->store, key) < 0 ) {
        return PARSEC_ERR_NOT_FOUND;
    }
    if( PARSEC_SUCCESS != (rc = config_detach(config)) ) {
        return rc;
    }
    store = config->store;
    index = config_store_find(store, key);
    free(store->entries[index].key);
    free(store->entries[index].value);
    memmove(&store->entries[index], &store->entries[index + 1],
            (size_t)(store->count - index - 1) * sizeof(parsec_config_entry_t));
    store->count--;
    return PARSEC_SUCCESS;
}

int parsec_config_get(const parsec_config_t *config, const char *key, const char **value)
{
    int index;

    if( (NULL == config) || (NULL == key) || (NULL == value) ) {
        return PARSEC_ERR_BAD_PARAM;
    }
    index = config_store_find(config->store, key);
    if( index < 0 ) {
        return PARSEC_ERR_NOT_FOUND;
    }
    *value = config->store->entries[index].value;
    return PARSEC_SUCCESS;
}

int parsec_config_set_intptr(parsec_config_t *config, const char *key, intptr_t value)
{
    char text[32];

    snprintf(text, sizeof(text), "%" PRIdPTR, value);
    return parsec_config_set(config, key, text);
}

int parsec_config_get_intptr(const parsec_config_t *config, const char *key, intptr_t *value)
{
    const char *text = NULL;
    char *end;
    long long parsed;
    int rc;

    if( NULL == value ) {
        return PARSEC_ERR_BAD_PARAM;
    }
    rc = parsec_config_get(config, key, &text);
    if( PARSEC_SUCCESS != rc ) {
        return rc;
    }
    errno = 0;
    parsed = strtoll(text, &end, 0);
    if( (end == text) || ('\0' != *end) || (ERANGE == errno) ||
        (parsed < (long long)INTPTR_MIN) || (parsed > (long long)INTPTR_MAX) ) {
        return PARSEC_ERR_BAD_PARAM;
    }
    *value = (intptr_t)parsed;
    return PARSEC_SUCCESS;
}

int parsec_config_get_nkeys(const parsec_config_t *config, int *nkeys)
{
    if( (NULL == config) || (NULL == nkeys) ) {
        return PARSEC_ERR_BAD_PARAM;
    }
    *nkeys = config->store->count;
    return PARSEC_SUCCESS;
}

int parsec_config_get_nthkey(const parsec_config_t *config, int n, const char **key)
{
    if( (NULL == config) || (NULL == key) ) {
        return PARSEC_ERR_BAD_PARAM;
    }
    if( (n < 0) || (n >= config->store->count) ) {
        return PARSEC_ERR_VALUE_OUT_OF_BOUNDS;
    }
    *key = config->store->entries[n].key;
    return PARSEC_SUCCESS;
}
