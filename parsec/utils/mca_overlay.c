/*
 * Copyright (c) 2026      NVIDIA Corporation.  All rights reserved.
 */

#include "parsec/parsec_config.h"
#include "parsec/constants.h"
#include "parsec/utils/mca_overlay.h"
#include "parsec/utils/mca_param.h"
#include "parsec/utils/debug.h"

#include <errno.h>
#include <limits.h>
#include <stdint.h>
#include <stdlib.h>
#include <string.h>

/** What a key gave to a parameter, parsed as its type says */
typedef struct parsec_mca_overlay_slot_s {
    int                     set;
    parsec_mca_param_type_t type;
    union {
        int    int_value;
        size_t sizet_value;
        intptr_t intptr_value;
        char  *string_value;
    } value;
} parsec_mca_overlay_slot_t;

struct parsec_mca_overlay_s {
    const struct parsec_mca_overlay_s *parent;
    int                                size;   /**< number of slots: the parameters registered when it was built */
    parsec_mca_overlay_slot_t         *slots;  /**< indexed by the index of the MCA parameter */
};

/* Parses what a key gave; returns 0, and leaves the slot alone, if it does not fit the type */
static int overlay_parse(parsec_mca_overlay_slot_t *slot, parsec_mca_param_type_t type, const char *text)
{
    char *end;

    switch( type ) {
    case PARSEC_MCA_PARAM_TYPE_INT: {
        long long parsed;
        errno = 0;
        parsed = strtoll(text, &end, 0);
        /* Anything that fits in 32 bits, signed or not, like the other ways to
         * set an integer parameter: a bitmask with the top bit set, as
         * 0xfffffffe, keeps its bit pattern. */
        if( (end == text) || ('\0' != *end) || (ERANGE == errno) || (parsed < INT_MIN) || (parsed > (long long)UINT_MAX) ) {
            return 0;
        }
        slot->value.int_value = (int)(unsigned int)parsed;
        break;
    }
    case PARSEC_MCA_PARAM_TYPE_SIZET: {
        unsigned long long parsed;
        const char *digits = text;
        /* strtoull() accepts a sign, and wraps a negative value around */
        while( (' ' == *digits) || ('\t' == *digits) ) {
            digits++;
        }
        if( '-' == *digits ) {
            return 0;
        }
        errno = 0;
        parsed = strtoull(digits, &end, 0);
        if( (end == digits) || ('\0' != *end) || (ERANGE == errno) || (parsed > (unsigned long long)SIZE_MAX) ) {
            return 0;
        }
        slot->value.sizet_value = (size_t)parsed;
        break;
    }
    case PARSEC_MCA_PARAM_TYPE_INTPTRT: {
        long long parsed;
        errno = 0;
        parsed = strtoll(text, &end, 0);
        if( (end == text) || ('\0' != *end) || (ERANGE == errno) ||
            (parsed < (long long)INTPTR_MIN) || (parsed > (long long)INTPTR_MAX) ) {
            return 0;
        }
        slot->value.intptr_value = (intptr_t)parsed;
        break;
    }
    case PARSEC_MCA_PARAM_TYPE_STRING:
        slot->value.string_value = strdup(text);
        if( NULL == slot->value.string_value ) {
            return 0;
        }
        break;
    default:
        return 0;
    }
    slot->type = type;
    slot->set  = 1;
    return 1;
}

void parsec_mca_overlay_destroy(parsec_mca_overlay_t **overlay)
{
    parsec_mca_overlay_t *doomed;

    if( (NULL == overlay) || (NULL == *overlay) ) {
        return;
    }
    doomed = *overlay;
    for( int i = 0; i < doomed->size; i++ ) {
        if( doomed->slots[i].set && (PARSEC_MCA_PARAM_TYPE_STRING == doomed->slots[i].type) ) {
            free(doomed->slots[i].value.string_value);
        }
    }
    free(doomed->slots);
    free(doomed);
    *overlay = NULL;
}

int parsec_mca_overlay_create(const parsec_config_t *config, const char *owner,
                              int warn, parsec_mca_overlay_t **overlay)
{
    parsec_mca_overlay_t *built;
    int nkeys = 0, size;

    if( NULL == overlay ) {
        return PARSEC_ERR_BAD_PARAM;
    }
    *overlay = NULL;
    if( (NULL == config) || (PARSEC_SUCCESS != parsec_config_get_nkeys(config, &nkeys)) || (0 == nkeys) ) {
        return PARSEC_SUCCESS;
    }
    if( NULL == owner ) {
        owner = "an object";
    }
    size = parsec_mca_param_count();
    if( 0 == size ) {
        return PARSEC_SUCCESS;  /* the MCA parameters are not initialized: nothing to compare with */
    }
    built = (parsec_mca_overlay_t*)calloc(1, sizeof(*built));
    if( NULL == built ) {
        return PARSEC_ERR_OUT_OF_RESOURCE;
    }
    built->slots = (parsec_mca_overlay_slot_t*)calloc((size_t)size, sizeof(parsec_mca_overlay_slot_t));
    if( NULL == built->slots ) {
        free(built);
        return PARSEC_ERR_OUT_OF_RESOURCE;
    }
    built->size = size;

    for( int n = 0; n < nkeys; n++ ) {
        const char *key = NULL, *text = NULL;
        parsec_mca_param_type_t type;
        int index;

        if( (PARSEC_SUCCESS != parsec_config_get_nthkey(config, n, &key)) ||
            (PARSEC_SUCCESS != parsec_config_get(config, key, &text)) ) {
            continue;
        }
        index = parsec_mca_param_find_full_name(key, &type);
        if( (index < 0) || (index >= size) ) {
            if( warn ) {
                parsec_warning("The key `%s` of the configuration of %s is not a registered MCA parameter: ignored.\n",
                               key, owner);
            }
            continue;
        }
        if( !overlay_parse(&built->slots[index], type, text) && warn ) {
            parsec_warning("The value `%s` of the key `%s` of the configuration of %s is not valid for this MCA parameter, "
                           "which is %s.\n", text, key, owner,
                           (PARSEC_MCA_PARAM_TYPE_INT == type) ? "an integer" :
                           (PARSEC_MCA_PARAM_TYPE_INTPTRT == type) ? "an integer as wide as a pointer" :
                           "an unsigned integer");
        }
    }
    *overlay = built;
    return PARSEC_SUCCESS;
}

void parsec_mca_overlay_set_parent(parsec_mca_overlay_t *overlay, const parsec_mca_overlay_t *parent)
{
    if( NULL != overlay ) {
        overlay->parent = parent;
    }
}

/* The slot of the closest overlay that has a value for the parameter, NULL if none */
static const parsec_mca_overlay_slot_t *overlay_find(const parsec_mca_overlay_t *overlay, int index)
{
    for( ; NULL != overlay; overlay = overlay->parent ) {
        if( (index >= 0) && (index < overlay->size) && overlay->slots[index].set ) {
            return &overlay->slots[index];
        }
    }
    return NULL;
}

int parsec_mca_overlay_is_set(const parsec_mca_overlay_t *overlay, int index)
{
    return NULL != overlay_find(overlay, index);
}

int parsec_mca_overlay_lookup_int(const parsec_mca_overlay_t *overlay, int index, int *value)
{
    const parsec_mca_overlay_slot_t *slot = overlay_find(overlay, index);

    if( NULL == slot ) {
        return parsec_mca_param_lookup_int(index, value);
    }
    if( PARSEC_MCA_PARAM_TYPE_INT != slot->type ) {
        return PARSEC_ERR_BAD_PARAM;
    }
    *value = slot->value.int_value;
    return PARSEC_SUCCESS;
}

int parsec_mca_overlay_lookup_sizet(const parsec_mca_overlay_t *overlay, int index, size_t *value)
{
    const parsec_mca_overlay_slot_t *slot = overlay_find(overlay, index);

    if( NULL == slot ) {
        return parsec_mca_param_lookup_sizet(index, value);
    }
    if( PARSEC_MCA_PARAM_TYPE_SIZET != slot->type ) {
        return PARSEC_ERR_BAD_PARAM;
    }
    *value = slot->value.sizet_value;
    return PARSEC_SUCCESS;
}

int parsec_mca_overlay_lookup_intptr(const parsec_mca_overlay_t *overlay, int index, intptr_t *value)
{
    const parsec_mca_overlay_slot_t *slot = overlay_find(overlay, index);

    if( NULL == slot ) {
        return parsec_mca_param_lookup_intptr(index, value);
    }
    if( PARSEC_MCA_PARAM_TYPE_INTPTRT != slot->type ) {
        return PARSEC_ERR_BAD_PARAM;
    }
    *value = slot->value.intptr_value;
    return PARSEC_SUCCESS;
}

int parsec_mca_overlay_lookup_string(const parsec_mca_overlay_t *overlay, int index, char **value)
{
    const parsec_mca_overlay_slot_t *slot = overlay_find(overlay, index);

    if( NULL == slot ) {
        return parsec_mca_param_lookup_string(index, value);
    }
    if( PARSEC_MCA_PARAM_TYPE_STRING != slot->type ) {
        return PARSEC_ERR_BAD_PARAM;
    }
    *value = strdup(slot->value.string_value);
    return (NULL == *value) ? PARSEC_ERR_OUT_OF_RESOURCE : PARSEC_SUCCESS;
}
