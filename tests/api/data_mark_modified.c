/*
 * Copyright (c) 2026      NVIDIA Corporation.  All rights reserved.
 */

#include "parsec.h"
#include "parsec/data_internal.h"
#include "tests/tests_runtime.h"
#include <stdio.h>

static int failures = 0;

static void check(int condition, const char *what)
{
    if( !condition ) {
        fprintf(stderr, "FAILED: %s\n", what);
        failures++;
    }
}

int main(int argc, char **argv)
{
    parsec_context_t *context;
    int rank, world, rc;
    parsec_data_collection_t collection = {0};
    parsec_data_t *tile = NULL;
    int32_t value = 0;

    rc = parsec_tests_context_init(1, PARSEC_TEST_THREAD_SERIALIZED, &argc, &argv, &context, &rank, &world);
    PARSEC_CHECK_ERROR(rc, "parsec_tests_context_init");
    collection.default_dtt = parsec_datatype_int32_t;
    parsec_data_create(&tile, &collection, 0, &value, sizeof(value), PARSEC_DATA_FLAG_PARSEC_MANAGED);
    parsec_data_copy_t *host = parsec_data_get_copy(tile, 0);
    const uint32_t initial = host->version;

    check(PARSEC_ERR_BAD_PARAM == parsec_data_mark_modified(NULL, 0), "NULL data");
    check(PARSEC_ERR_BAD_PARAM == parsec_data_mark_modified(tile, UINT32_MAX), "invalid device");
    host->device_private = PARSEC_DATA_CREATE_ON_DEMAND;
    check(PARSEC_ERR_NOT_FOUND == parsec_data_mark_modified(tile, 0), "unallocated copy");
    host->device_private = &value;
    host->readers = 1;
    check(PARSEC_ERR_BUSY == parsec_data_mark_modified(tile, 0), "copy in use");
    host->readers = 0;
    check(initial == host->version, "rejected calls leave the version unchanged");

    /* A host copy shared with a device need not be the owner. */
    tile->owner_device = -1;
    host->coherency_state = PARSEC_DATA_COHERENCY_SHARED;
    for( int i = 1; i <= 2; i++ ) {
        value = i;
        check(PARSEC_SUCCESS == parsec_data_mark_modified(tile, 0), "publish host write");
        check(initial + i == host->version, "one version per application write");
        check(0 == tile->owner_device && PARSEC_DATA_COHERENCY_OWNED == host->coherency_state,
              "host owns the new version");
    }
    parsec_data_destroy(tile);
    rc = parsec_tests_context_fini(&context);
    PARSEC_CHECK_ERROR(rc, "parsec_tests_context_fini");
    return 0 != failures;
}
