/*
 * Copyright (c) 2026      NVIDIA Corporation.  All rights reserved.
 */

#ifndef PARSEC_MCA_OVERLAY_H_HAS_BEEN_INCLUDED
#define PARSEC_MCA_OVERLAY_H_HAS_BEEN_INCLUDED

#include "parsec/parsec_config.h"
#include "parsec/utils/kv_config.h"
#include <stdint.h>

BEGIN_C_DECLS

/**
 * @file
 *
 * The values an object (a context, a taskpool) gives to MCA parameters, over the
 * values the process gives them.
 *
 * A parsec_config_t is a table of strings: it knows nothing of the MCA parameters, and
 * can be built before parsec_init() and kept after parsec_fini(). An overlay is what
 * the object makes of it once the parameters are registered: a table indexed by the
 * index the MCA registry gave to each parameter (the indices are packed, see
 * parsec_mca_param_count()), holding the values the keys of the configuration gave,
 * parsed according to the type of their parameter. A key that names no registered
 * parameter, or whose value does not fit, is left out, with a warning.
 *
 * A lookup starts in the overlay of the object: a value found there is returned. If
 * there is none, the lookup goes on in the parent overlay, if there is one, and at
 * the end, in the MCA parameter itself, with the value it gets from the command line,
 * the environment, the parameter files or its default. A NULL overlay holds nothing: a
 * lookup in it goes straight to the MCA parameter.
 *
 * An overlay belongs to the object it was built for, and goes away with it: it is not
 * modified once it is in use (except for its parent, set before), so it can be read by
 * several threads. The indices it is keyed by are the ones of the registry that was up
 * when it was built, so it is not to be looked up in once parsec_fini() returned: every
 * object is gone by then.
 */

typedef struct parsec_mca_overlay_s parsec_mca_overlay_t;

/**
 * Build the overlay of a configuration, from the MCA parameters registered at the time
 * of the call. The configuration is only read: the overlay keeps no reference on it.
 *
 * @param[in]  config  The keys, can be NULL (no keys).
 * @param[in]  owner   Names the object the overlay is for, in the warnings (can be NULL).
 * @param[in]  warn    Whether to warn about the keys that name no registered parameter,
 *                     and the values that do not fit the type of their parameter. Warn
 *                     once the components registered their parameters. Do not before,
 *                     then build the overlay again.
 * @param[out] overlay The overlay: NULL when there is no key, or when the MCA
 *                     parameters are not initialized. Destroy it with
 *                     parsec_mca_overlay_destroy().
 *
 * @return PARSEC_SUCCESS, PARSEC_ERR_BAD_PARAM if overlay is NULL, or
 *         PARSEC_ERR_OUT_OF_RESOURCE.
 */
PARSEC_DECLSPEC int parsec_mca_overlay_create(const parsec_config_t *config, const char *owner,
                                              int warn, parsec_mca_overlay_t **overlay);

/** Destroy an overlay and set the pointer to NULL; a NULL overlay is fine. */
PARSEC_DECLSPEC void parsec_mca_overlay_destroy(parsec_mca_overlay_t **overlay);

/**
 * Where a lookup goes on when the overlay has no value (the parent can be NULL, which is
 * the MCA parameter itself). The parent has to outlive the overlay. Do it before the
 * overlay is used, and do not make a cycle.
 */
PARSEC_DECLSPEC void parsec_mca_overlay_set_parent(parsec_mca_overlay_t *overlay,
                                                   const parsec_mca_overlay_t *parent);

/**
 * Whether the overlay, or one of its ancestors, has a value for the parameter, as opposed
 * to the value the process gives it. For the code that keeps a value it can change on its
 * own (a global variable) unless the object sets it.
 */
PARSEC_DECLSPEC int parsec_mca_overlay_is_set(const parsec_mca_overlay_t *overlay, int index);

/**
 * Look up the value of a parameter, from the index its registration returned: in the
 * overlay, then its ancestors, then the MCA parameter. Same returns as the
 * parsec_mca_param_lookup_*() functions: PARSEC_SUCCESS, or an error, in which case the
 * value is undefined. Asking for a type the parameter does not have is an error.
 * The string returned has to be free()'d.
 */
PARSEC_DECLSPEC int parsec_mca_overlay_lookup_int(const parsec_mca_overlay_t *overlay, int index, int *value);
PARSEC_DECLSPEC int parsec_mca_overlay_lookup_sizet(const parsec_mca_overlay_t *overlay, int index, size_t *value);
PARSEC_DECLSPEC int parsec_mca_overlay_lookup_intptr(const parsec_mca_overlay_t *overlay, int index, intptr_t *value);
PARSEC_DECLSPEC int parsec_mca_overlay_lookup_string(const parsec_mca_overlay_t *overlay, int index, char **value);

END_C_DECLS

#endif  /* PARSEC_MCA_OVERLAY_H_HAS_BEEN_INCLUDED */
