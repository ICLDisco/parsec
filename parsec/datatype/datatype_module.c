/*
 * Copyright (c) 2026      NVIDIA Corporation.  All rights reserved.
 */

#include "parsec/parsec_config.h"
#include "parsec/datatype_module.h"
#include "parsec/utils/debug.h"
#include "parsec/sys/atomic.h"

#include <inttypes.h>
#include <stdio.h>
#include <stdlib.h>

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

#define PARSEC_PREDEFINED_DATATYPE(name, backend_type) \
    struct parsec_datatype_s name = { .backend = (backend_type), .references = 0 }
PARSEC_PREDEFINED_DATATYPE(parsec_datatype_packed_s,         PARSEC_DATATYPE_BACKEND_PACKED);
PARSEC_PREDEFINED_DATATYPE(parsec_datatype_int_s,            PARSEC_DATATYPE_BACKEND_INT);
PARSEC_PREDEFINED_DATATYPE(parsec_datatype_int8_s,           PARSEC_DATATYPE_BACKEND_INT8);
PARSEC_PREDEFINED_DATATYPE(parsec_datatype_int16_s,          PARSEC_DATATYPE_BACKEND_INT16);
PARSEC_PREDEFINED_DATATYPE(parsec_datatype_int32_s,          PARSEC_DATATYPE_BACKEND_INT32);
PARSEC_PREDEFINED_DATATYPE(parsec_datatype_int64_s,          PARSEC_DATATYPE_BACKEND_INT64);
PARSEC_PREDEFINED_DATATYPE(parsec_datatype_uint8_s,          PARSEC_DATATYPE_BACKEND_UINT8);
PARSEC_PREDEFINED_DATATYPE(parsec_datatype_uint16_s,         PARSEC_DATATYPE_BACKEND_UINT16);
PARSEC_PREDEFINED_DATATYPE(parsec_datatype_uint32_s,         PARSEC_DATATYPE_BACKEND_UINT32);
PARSEC_PREDEFINED_DATATYPE(parsec_datatype_uint64_s,         PARSEC_DATATYPE_BACKEND_UINT64);
PARSEC_PREDEFINED_DATATYPE(parsec_datatype_float_s,          PARSEC_DATATYPE_BACKEND_FLOAT);
PARSEC_PREDEFINED_DATATYPE(parsec_datatype_double_s,         PARSEC_DATATYPE_BACKEND_DOUBLE);
PARSEC_PREDEFINED_DATATYPE(parsec_datatype_long_double_s,    PARSEC_DATATYPE_BACKEND_LONG_DOUBLE);
PARSEC_PREDEFINED_DATATYPE(parsec_datatype_complex_s,        PARSEC_DATATYPE_BACKEND_COMPLEX);
PARSEC_PREDEFINED_DATATYPE(parsec_datatype_double_complex_s, PARSEC_DATATYPE_BACKEND_DOUBLE_COMPLEX);

/* The PaRSEC datatype of a datatype the backend just built, with one owner.
 * A backend that cannot build derived datatypes gives none. */
static int
wrap_datatype(int rc, parsec_datatype_backend_t backend, parsec_datatype_t *newtype)
{
    struct parsec_datatype_s *type;

    *newtype = PARSEC_DATATYPE_NULL;
    if( (PARSEC_SUCCESS != rc) || (PARSEC_DATATYPE_BACKEND_NULL == backend) ) {
        return rc;
    }
    type = malloc(sizeof(struct parsec_datatype_s));
    if( NULL == type ) {
        parsec_datatype_selected_module->free(&backend);
        return PARSEC_ERR_OUT_OF_RESOURCE;
    }
    type->backend = backend;
    type->references = 1;
    *newtype = type;
    return PARSEC_SUCCESS;
}

int
parsec_type_size(parsec_datatype_t type, int *size)
{
    if( !parsec_datatype_module_ready() ) {
        return PARSEC_ERR_NOT_FOUND;
    }
    return parsec_datatype_selected_module->size(parsec_datatype_backend(type), size);
}

int
parsec_type_extent(parsec_datatype_t type, ptrdiff_t *lb, ptrdiff_t *extent)
{
    if( !parsec_datatype_module_ready() ) {
        return PARSEC_ERR_NOT_FOUND;
    }
    return parsec_datatype_selected_module->extent(parsec_datatype_backend(type), lb, extent);
}

int
parsec_type_true_extent(parsec_datatype_t type, ptrdiff_t *true_lb, ptrdiff_t *true_extent)
{
    if( !parsec_datatype_module_ready() ) {
        return PARSEC_ERR_NOT_FOUND;
    }
    /* Optional: without it, the type touches what its extent says. */
    if( NULL == parsec_datatype_selected_module->true_extent ) {
        return parsec_datatype_selected_module->extent(parsec_datatype_backend(type), true_lb, true_extent);
    }
    return parsec_datatype_selected_module->true_extent(parsec_datatype_backend(type), true_lb, true_extent);
}

int
parsec_type_free(parsec_datatype_t *type)
{
    struct parsec_datatype_s *object = *type;
    int rc = PARSEC_SUCCESS;

    *type = PARSEC_DATATYPE_NULL;
    if( (NULL == object) || (0 == object->references) ) {
        return PARSEC_SUCCESS;
    }
    if( 1 != parsec_atomic_fetch_dec_int32(&object->references) ) {
        return PARSEC_SUCCESS;
    }
    /* Without a backend, the datatype of the backend is lost */
    if( parsec_datatype_module_ready() ) {
        rc = parsec_datatype_selected_module->free(&object->backend);
    } else {
        rc = PARSEC_ERR_NOT_FOUND;
    }
    free(object);
    return rc;
}

int
parsec_type_retain(parsec_datatype_t type)
{
    if( (NULL != type) && (0 != type->references) ) {
        parsec_atomic_fetch_inc_int32(&type->references);
    }
    return PARSEC_SUCCESS;
}

int
parsec_type_create_contiguous(int count,
                              parsec_datatype_t oldtype,
                              parsec_datatype_t *newtype)
{
    parsec_datatype_backend_t backend = PARSEC_DATATYPE_BACKEND_NULL;
    int rc;
    if( !parsec_datatype_module_ready() ) {
        return PARSEC_ERR_NOT_FOUND;
    }
    rc = parsec_datatype_selected_module->create_contiguous(count, parsec_datatype_backend(oldtype), &backend);
    return wrap_datatype(rc, backend, newtype);
}

int
parsec_type_create_vector(int count,
                          int blocklength,
                          int stride,
                          parsec_datatype_t oldtype,
                          parsec_datatype_t *newtype)
{
    parsec_datatype_backend_t backend = PARSEC_DATATYPE_BACKEND_NULL;
    int rc;
    if( !parsec_datatype_module_ready() ) {
        return PARSEC_ERR_NOT_FOUND;
    }
    rc = parsec_datatype_selected_module->create_vector(count, blocklength, stride,
                                                        parsec_datatype_backend(oldtype), &backend);
    return wrap_datatype(rc, backend, newtype);
}

int
parsec_type_create_hvector(int count,
                           int blocklength,
                           ptrdiff_t stride,
                           parsec_datatype_t oldtype,
                           parsec_datatype_t *newtype)
{
    parsec_datatype_backend_t backend = PARSEC_DATATYPE_BACKEND_NULL;
    int rc;
    if( !parsec_datatype_module_ready() ) {
        return PARSEC_ERR_NOT_FOUND;
    }
    rc = parsec_datatype_selected_module->create_hvector(count, blocklength, stride,
                                                         parsec_datatype_backend(oldtype), &backend);
    return wrap_datatype(rc, backend, newtype);
}

int
parsec_type_create_indexed(int count,
                           const int array_of_blocklengths[],
                           const int array_of_displacements[],
                           parsec_datatype_t oldtype,
                           parsec_datatype_t *newtype)
{
    parsec_datatype_backend_t backend = PARSEC_DATATYPE_BACKEND_NULL;
    int rc;
    if( !parsec_datatype_module_ready() ) {
        return PARSEC_ERR_NOT_FOUND;
    }
    rc = parsec_datatype_selected_module->create_indexed(count, array_of_blocklengths,
                                                         array_of_displacements,
                                                         parsec_datatype_backend(oldtype), &backend);
    return wrap_datatype(rc, backend, newtype);
}

int
parsec_type_create_indexed_block(int count,
                                 int blocklength,
                                 const int array_of_displacements[],
                                 parsec_datatype_t oldtype,
                                 parsec_datatype_t *newtype)
{
    parsec_datatype_backend_t backend = PARSEC_DATATYPE_BACKEND_NULL;
    int rc;
    if( !parsec_datatype_module_ready() ) {
        return PARSEC_ERR_NOT_FOUND;
    }
    rc = parsec_datatype_selected_module->create_indexed_block(count, blocklength,
                                                               array_of_displacements,
                                                               parsec_datatype_backend(oldtype), &backend);
    return wrap_datatype(rc, backend, newtype);
}

int
parsec_type_create_struct(int count,
                          const int array_of_blocklengths[],
                          const ptrdiff_t array_of_displacements[],
                          const parsec_datatype_t array_of_types[],
                          parsec_datatype_t *newtype)
{
    parsec_datatype_backend_t backend = PARSEC_DATATYPE_BACKEND_NULL, *types;
    int rc;
    if( !parsec_datatype_module_ready() ) {
        return PARSEC_ERR_NOT_FOUND;
    }
    types = malloc((count > 0 ? count : 1) * sizeof(parsec_datatype_backend_t));
    if( NULL == types ) {
        return PARSEC_ERR_OUT_OF_RESOURCE;
    }
    for( int i = 0; i < count; i++ ) {
        types[i] = parsec_datatype_backend(array_of_types[i]);
    }
    rc = parsec_datatype_selected_module->create_struct(count, array_of_blocklengths,
                                                        array_of_displacements,
                                                        types, &backend);
    free(types);
    return wrap_datatype(rc, backend, newtype);
}

int
parsec_type_create_resized(parsec_datatype_t oldtype,
                           ptrdiff_t lb,
                           ptrdiff_t extent,
                           parsec_datatype_t *newtype)
{
    parsec_datatype_backend_t backend = PARSEC_DATATYPE_BACKEND_NULL;
    int rc;
    if( !parsec_datatype_module_ready() ) {
        return PARSEC_ERR_NOT_FOUND;
    }
    rc = parsec_datatype_selected_module->create_resized(parsec_datatype_backend(oldtype), lb, extent, &backend);
    return wrap_datatype(rc, backend, newtype);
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
    return parsec_datatype_selected_module->contiguous(parsec_datatype_backend(dtt));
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
    return parsec_datatype_selected_module->contiguous_in_order(parsec_datatype_backend(dtt));
}

int
parsec_type_get_name(parsec_datatype_t type, char *name, size_t size)
{
    /* No warning when the backend is missing: this is for traces, which may
     * come before it is installed or after it is gone. */
    if( (NULL != parsec_datatype_selected_module) &&
        (NULL != parsec_datatype_selected_module->get_name) &&
        (PARSEC_SUCCESS == parsec_datatype_selected_module->get_name(parsec_datatype_backend(type), name, size)) ) {
        return PARSEC_SUCCESS;
    }
    snprintf(name, size, "0x%" PRIxPTR, (uintptr_t)parsec_datatype_backend(type));
    return PARSEC_ERR_NOT_SUPPORTED;
}

int
parsec_type_set_name(parsec_datatype_t type, const char *name)
{
    if( (NULL == parsec_datatype_selected_module) ||
        (NULL == parsec_datatype_selected_module->set_name) ) {
        return PARSEC_ERR_NOT_SUPPORTED;
    }
    return parsec_datatype_selected_module->set_name(parsec_datatype_backend(type), name);
}

#if defined(PARSEC_HAVE_MPI)
int
parsec_type_from_mpi(MPI_Datatype mpi_type, parsec_datatype_t *type)
{
    static struct parsec_datatype_s *const predefined[] = {
        &parsec_datatype_packed_s, &parsec_datatype_int_s, &parsec_datatype_int8_s,
        &parsec_datatype_int16_s, &parsec_datatype_int32_s, &parsec_datatype_int64_s,
        &parsec_datatype_uint8_s, &parsec_datatype_uint16_s, &parsec_datatype_uint32_s,
        &parsec_datatype_uint64_s, &parsec_datatype_float_s, &parsec_datatype_double_s,
        &parsec_datatype_long_double_s, &parsec_datatype_complex_s,
        &parsec_datatype_double_complex_s };
    MPI_Datatype duplicate;

    *type = PARSEC_DATATYPE_NULL;
    if( MPI_DATATYPE_NULL == mpi_type ) {
        return PARSEC_SUCCESS;
    }
    for( size_t i = 0; i < sizeof(predefined) / sizeof(predefined[0]); i++ ) {
        if( predefined[i]->backend == mpi_type ) {
            *type = predefined[i];
            return PARSEC_SUCCESS;
        }
    }
    if( MPI_SUCCESS != MPI_Type_dup(mpi_type, &duplicate) ) {
        return PARSEC_ERROR;
    }
    if( NULL == (*type = malloc(sizeof(struct parsec_datatype_s))) ) {
        MPI_Type_free(&duplicate);
        return PARSEC_ERR_OUT_OF_RESOURCE;
    }
    (*type)->backend = duplicate;
    (*type)->references = 1;
    return PARSEC_SUCCESS;
}

MPI_Datatype
parsec_type_to_mpi(parsec_datatype_t type)
{
    return parsec_datatype_backend(type);
}
#endif  /* defined(PARSEC_HAVE_MPI) */
