/*
 * Copyright (c) 2026      NVIDIA Corporation.  All rights reserved.
 */

/* The devices follow the configuration of the context that opens them: the keys
 * device_cuda_enabled and device_cuda_mask are over the MCA parameters, the command
 * line and the environment included. The runtime of the process opens its devices once,
 * so each mode creates one context.
 *
 * Usage: device_config <mode> [-- <parsec parameters>]
 *
 *   off   the key disables CUDA: run with `--mca device_cuda_enabled 1`, there is no device
 *   one   the keys enable CUDA and give the mask 1: run with `--mca device_cuda_enabled 0`
 *         and a different mask, there is one device (the test is skipped without GPU)
 *
 * The tests are built with CUDA only.
 */

#include "parsec/runtime.h"
#include "parsec/mca/device/device.h"
#undef NDEBUG
#include <stdio.h>
#include <stdlib.h>
#include <string.h>

#define CHECK(condition)                                                    \
    do {                                                                    \
        if( !(condition) ) {                                                \
            fprintf(stderr, "%s:%d: check failed: %s\n",                    \
                    __FILE__, __LINE__, #condition);                        \
            exit(EXIT_FAILURE);                                             \
        }                                                                   \
    } while(0)

int main(int argc, char **argv)
{
    const char *mode = "off";
    parsec_context_t *parsec;
    parsec_config_t *config = NULL;
    int pargc = 0, ndevices;
    char **pargv = NULL;

    if( argc > 1 && strcmp(argv[1], "--") ) {
        mode = argv[1];
    }
    for( int arg = 1; arg < argc; arg++ ) {
        if( 0 == strcmp(argv[arg], "--") ) {
            pargc = argc - arg;
            pargv = argv + arg;
            break;
        }
    }
    CHECK(0 == strcmp(mode, "off") || 0 == strcmp(mode, "one"));

    CHECK(PARSEC_SUCCESS == parsec_config_create(&config));
    if( 0 == strcmp(mode, "off") ) {
        CHECK(PARSEC_SUCCESS == parsec_config_set(config, "device_cuda_enabled", "0"));
    } else {
        CHECK(PARSEC_SUCCESS == parsec_config_set(config, "device_cuda_enabled", "1"));
        CHECK(PARSEC_SUCCESS == parsec_config_set(config, "device_cuda_mask", "1"));
    }
    parsec = parsec_init(&pargc, &pargv, config);
    CHECK(NULL != parsec);
    CHECK(PARSEC_SUCCESS == parsec_config_free(&config));

    ndevices = parsec_context_query(parsec, PARSEC_CONTEXT_QUERY_DEVICES, PARSEC_DEV_CUDA);
    CHECK(ndevices >= 0);
    if( 0 == strcmp(mode, "off") ) {
        CHECK(0 == ndevices);
    } else if( 0 == ndevices ) {
        /* No GPU here: reported skipped to ctest */
        fprintf(stderr, "This test requires at least one CUDA device\n");
        CHECK(PARSEC_SUCCESS == parsec_fini(&parsec));
        return -PARSEC_ERR_DEVICE;
    } else {
        CHECK(1 == ndevices);
    }
    CHECK(PARSEC_SUCCESS == parsec_fini(&parsec));
    return EXIT_SUCCESS;
}
