/*
 * Copyright (c) 2026      NVIDIA Corporation.  All rights reserved.
 */

/**
 * @file
 *
 * Per-object configuration: a string key/value store, like MPI_Info, given to
 * the routine that creates an object.
 *
 * Keys are MCA parameter names (e.g. "runtime_num_cores"). A key set in the
 * configuration of an object overrides the global value of that parameter for
 * that object. Other keys are kept, but ignored by the runtime, which warns
 * about them when an object uses the configuration. The store itself only holds
 * strings: the object makes its keys into values of the MCA parameters, by
 * their type, when it is given the configuration.
 *
 * A handle refers to a store that is never modified while shared: the first
 * set or delete on a shared handle copies the store (copy-on-write), so a
 * change is not visible through another handle, nor through the object.
 * Duplicating a handle copies no key.
 *
 * The runtime need not be initialized: a configuration can be built before
 * parsec_init() and outlive parsec_fini(). A handle must not be shared between
 * threads if one of them modifies it; distinct handles are independent.
 */

#ifndef PARSEC_KV_CONFIG_H_HAS_BEEN_INCLUDED
#define PARSEC_KV_CONFIG_H_HAS_BEEN_INCLUDED

#include "parsec/parsec_config.h"
#include "parsec/constants.h"
#include <stdint.h>

BEGIN_C_DECLS

/** An opaque handle on a set of key/value pairs. */
typedef struct parsec_config_s parsec_config_t;

/** Create an empty configuration, to release with parsec_config_free(). */
PARSEC_DECLSPEC int parsec_config_create(parsec_config_t **config);

/** Create a handle on the same keys: nothing is copied until one of them is modified. */
PARSEC_DECLSPEC int parsec_config_dup(const parsec_config_t *config, parsec_config_t **dup);

/** Release a handle and set it to NULL (a NULL handle is a no-op). Other handles are unaffected. */
PARSEC_DECLSPEC int parsec_config_free(parsec_config_t **config);

/** Set a key (both strings are copied), replacing any previous value. The value is never NULL. */
PARSEC_DECLSPEC int parsec_config_set(parsec_config_t *config, const char *key, const char *value);

/** Remove a key. Returns PARSEC_ERR_NOT_FOUND, and changes nothing, if it is not set. */
PARSEC_DECLSPEC int parsec_config_delete(parsec_config_t *config, const char *key);

/**
 * Get the value of a key set in this configuration. Keys left to the global MCA
 * parameter are not found. The value is valid until the handle is modified or
 * freed. Returns PARSEC_ERR_NOT_FOUND if the key is not set.
 */
PARSEC_DECLSPEC int parsec_config_get(const parsec_config_t *config, const char *key, const char **value);

/**
 * Set a key to a value as wide as a pointer, like the handle of a communicator: it is
 * kept as its decimal text, which is what the MCA parameters of that type read.
 */
PARSEC_DECLSPEC int parsec_config_set_intptr(parsec_config_t *config, const char *key, intptr_t value);

/**
 * Get the value of a key as an intptr_t. Returns PARSEC_ERR_NOT_FOUND if the key is not
 * set, and PARSEC_ERR_BAD_PARAM if its value is not an integer that fits.
 */
PARSEC_DECLSPEC int parsec_config_get_intptr(const parsec_config_t *config, const char *key, intptr_t *value);

/** Get the number of keys set. */
PARSEC_DECLSPEC int parsec_config_get_nkeys(const parsec_config_t *config, int *nkeys);

/** Get the name of the n-th key, in order of first set, valid like a value of parsec_config_get(). */
PARSEC_DECLSPEC int parsec_config_get_nthkey(const parsec_config_t *config, int n, const char **key);

END_C_DECLS

#endif  /* PARSEC_KV_CONFIG_H_HAS_BEEN_INCLUDED */
