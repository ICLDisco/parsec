/*
 * Copyright (c) 2013-2021 The University of Tennessee and The University
 *                         of Tennessee Research Foundation.  All rights
 *                         reserved.
 */
#include "parsec/parsec_config.h"
#include "parsec/runtime.h"
#include <string.h>
#include <stdlib.h>

#if defined(PARSEC_HAVE_MPI)
#include <mpi.h>
#endif  /* defined(PARSEC_HAVE_MPI) */
#include <stdint.h>

/**
 * Create a context for a Fortran caller, with a number of cores or a configuration (the other
 * one is then ignored): the first one if config is NULL.
 *
 * As there is no standard way to find the arg[cv] in Fortran, we build them using
 * the PARSEC_ARGS environment variable.
 */
static parsec_context_t* parsec_init_fortran(int nbcores, parsec_config_t* config)
{
    char *args = NULL, *token, **argv = NULL;
    int argc = 0;
    parsec_context_t* context;

    if( NULL != (args = getenv("PARSEC_ARGS"))) {
        args = strdup(args);
        token = args;
        while( NULL != (token = strpbrk(token, "=;")) ) {  /* count the number of argv */
            argc++;
            token++;
        }
        argv = (char**)malloc((2+argc) * sizeof(char*));
        argc = 1;
        argv[0] = "myapp";  /* No idea how to extract the real application name from Fortran */
        token = strtok(args, "=;");
        while( NULL != token ) {
            argv[argc++] = token;
            token = strtok(NULL, " =;");
        }
        argv[argc] = NULL;
    }
    context = (NULL != config) ? parsec_init_config(&argc, &argv, config)
                               : parsec_init(nbcores, &argc, &argv);
    /* Cleanup the locals used to initialize parsec */
    free(argv);
    if( NULL != args )
        free(args);
    return context;
}

/**
 * @brief A function callable from Fortran allowing to initialize the PaRSEC runtime
 *
 * @param nbcores
 * @param context
 * @param ierr 0 on success
 */
void parsec_init_f08(int nbcores, parsec_context_t** context, int* ierr)
{
    *context = parsec_init_fortran(nbcores, NULL);
    *ierr = (NULL != *context) ? 0 : -1;
}

/**
 * @brief Initialize the PaRSEC runtime from a configuration, from Fortran
 *
 * @param config the configuration, which the caller keeps
 * @param context
 * @param ierr 0 on success
 */
void parsec_init_config_f08(parsec_config_t** config, parsec_context_t** context, int* ierr)
{
    *context = parsec_init_fortran(-1, *config);
    *ierr = (NULL != *context) ? 0 : -1;
}

/*
 * The configurations. A Fortran string has no terminator and a length that is its own: the
 * Fortran side hands over the keys and the values terminated, and the strings that come
 * back are the length of the buffer, padded with blanks.
 */

void parsec_config_create_f08(parsec_config_t** config, int* ierr)
{
    *ierr = parsec_config_create(config);
}

void parsec_config_dup_f08(parsec_config_t** config, parsec_config_t** dup, int* ierr)
{
    *ierr = parsec_config_dup(*config, dup);
}

void parsec_config_free_f08(parsec_config_t** config, int* ierr)
{
    *ierr = parsec_config_free(config);
}

void parsec_config_set_f08(parsec_config_t** config, const char* key, const char* value, int* ierr)
{
    *ierr = parsec_config_set(*config, key, value);
}

void parsec_config_set_intptr_f08(parsec_config_t** config, const char* key, intptr_t* value, int* ierr)
{
    *ierr = parsec_config_set_intptr(*config, key, *value);
}

/**
 * Set the communication context of a context to a communicator, given as the integer of
 * Fortran (MPI_Comm_f2c() makes it the handle of C): a context that spans the processes of
 * that communicator only. Not supported without MPI.
 */
void parsec_config_set_comm_f08(parsec_config_t** config, const int* fortran_comm, int* ierr)
{
#if defined(PARSEC_HAVE_MPI)
    *ierr = parsec_config_set_intptr(*config, "runtime_comm_ctx",
                                     (intptr_t)MPI_Comm_f2c((MPI_Fint)*fortran_comm));
#else
    (void)config; (void)fortran_comm;
    *ierr = PARSEC_ERR_NOT_SUPPORTED;
#endif  /* defined(PARSEC_HAVE_MPI) */
}

void parsec_config_delete_f08(parsec_config_t** config, const char* key, int* ierr)
{
    *ierr = parsec_config_delete(*config, key);
}

/* Copy text into a Fortran string of length len: padded with blanks, cut if it is longer */
static void parsec_copy_to_fortran(char* fortran_string, int len, const char* text)
{
    int i = 0;
    for( ; (i < len) && ('\0' != text[i]); i++ ) {
        fortran_string[i] = text[i];
    }
    for( ; i < len; i++ ) {
        fortran_string[i] = ' ';
    }
}

void parsec_config_get_f08(parsec_config_t** config, const char* key,
                           char* value, const int* value_len, int* ierr)
{
    const char* text = NULL;
    *ierr = parsec_config_get(*config, key, &text);
    if( PARSEC_SUCCESS == *ierr ) {
        parsec_copy_to_fortran(value, *value_len, text);
    }
}

void parsec_config_get_nkeys_f08(parsec_config_t** config, int* nkeys, int* ierr)
{
    *ierr = parsec_config_get_nkeys(*config, nkeys);
}

/* n counts from 0, like in C */
void parsec_config_get_nthkey_f08(parsec_config_t** config, const int* n,
                                  char* key, const int* key_len, int* ierr)
{
    const char* text = NULL;
    *ierr = parsec_config_get_nthkey(*config, *n, &text);
    if( PARSEC_SUCCESS == *ierr ) {
        parsec_copy_to_fortran(key, *key_len, text);
    }
}

void parsec_context_get_config_f08(parsec_context_t** context, parsec_config_t** config, int* ierr)
{
    *ierr = parsec_context_get_config(*context, config);
}

void parsec_taskpool_set_config_f08(parsec_taskpool_t** tp, parsec_config_t** config, int* ierr)
{
    *ierr = parsec_taskpool_set_config(*tp, *config);
}

void parsec_taskpool_get_config_f08(parsec_taskpool_t** tp, parsec_config_t** config, int* ierr)
{
    *ierr = parsec_taskpool_get_config(*tp, config);
}

void parsec_fini_f08(parsec_context_t** context, int* ierr)
{
    *ierr = parsec_fini(context);
}

void
parsec_taskpool_set_complete_callback_f08(parsec_taskpool_t** tp,
                                          parsec_event_cb_t complete_cb,
                                          void* cb_data, int* ierr)
{
    *ierr = parsec_taskpool_set_complete_callback(*tp, complete_cb, cb_data);
}

void
parsec_taskpool_get_complete_callback_f08(parsec_taskpool_t** tp,
                                          parsec_event_cb_t* complete_cb,
                                          void** cb_data, int* ierr)
{
    *ierr = parsec_taskpool_get_complete_callback(*tp, complete_cb, cb_data);
}

void
parsec_taskpool_set_enqueue_callback_f08(parsec_taskpool_t** tp,
                                         parsec_event_cb_t enqueue_cb,
                                         void* cb_data, int* ierr)
{
    *ierr = parsec_taskpool_set_enqueue_callback(*tp, enqueue_cb, cb_data);
}

void
parsec_taskpool_get_enqueue_callback_f08(parsec_taskpool_t** tp,
                                         parsec_event_cb_t* enqueue_cb,
                                         void** cb_data, int* ierr)
{
    *ierr = parsec_taskpool_get_enqueue_callback(*tp, enqueue_cb, cb_data);
}

void
parsec_taskpool_set_priority_f08(parsec_taskpool_t** tp, int priority, int* ierr)
{
    *ierr = parsec_taskpool_set_priority(*tp, priority);
}

