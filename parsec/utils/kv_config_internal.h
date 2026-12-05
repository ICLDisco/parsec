/*
 * Copyright (c) 2026      NVIDIA Corporation.  All rights reserved.
 */

#ifndef PARSEC_KV_CONFIG_INTERNAL_H_HAS_BEEN_INCLUDED
#define PARSEC_KV_CONFIG_INTERNAL_H_HAS_BEEN_INCLUDED

#include "parsec/parsec_config.h"
#include "parsec/utils/kv_config.h"

BEGIN_C_DECLS

/**
 * Let a key of the configuration (can be NULL) override a value already resolved
 * from its MCA parameter: call it right after the registration. Returns
 * PARSEC_SUCCESS if *value was replaced, PARSEC_ERR_NOT_FOUND if the key is not
 * set, or PARSEC_ERR_BAD_PARAM if it is not an int; *value is untouched in the
 * last two cases.
 */
int parsec_config_override_int(const parsec_config_t *config, const char *key, int *value);

END_C_DECLS

#endif  /* PARSEC_KV_CONFIG_INTERNAL_H_HAS_BEEN_INCLUDED */
