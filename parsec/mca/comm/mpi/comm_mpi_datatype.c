/*
 * Copyright (c) 2015-2020 The University of Tennessee and The University
 *                         of Tennessee Research Foundation.  All rights
 *                         reserved.
 * Copyright (c) 2026      NVIDIA Corporation.  All rights reserved.
 */

#include "parsec/parsec_config.h"
#include "parsec/datatype_module.h"

#include <stdio.h>
#include <stdlib.h>

#if !defined(PARSEC_HAVE_MPI)
#error __FILE__ should only be used when MPI support is enabled.
#endif  /* !defined(PARSEC_HAVE_MPI) */

static int
comm_mpi_datatype_size(parsec_datatype_t type, int *size)
{
    int rc = MPI_Type_size( type, size );
    return (MPI_SUCCESS == rc ? PARSEC_SUCCESS : PARSEC_ERROR);
}

static int
comm_mpi_datatype_extent(parsec_datatype_t type, ptrdiff_t *lb, ptrdiff_t *extent)
{
    int rc;
    MPI_Aint mpi_extent, mpi_lb;
#if defined(PARSEC_HAVE_MPI_20)
    rc = MPI_Type_get_extent(type, &mpi_lb, &mpi_extent);
#else
    mpi_lb = 0;
    rc = MPI_Type_extent( type, &mpi_extent);
#endif  /* defined(PARSEC_HAVE_MPI_20) */
    *lb = mpi_lb; *extent = mpi_extent;
    return (MPI_SUCCESS == rc ? PARSEC_SUCCESS : PARSEC_ERROR);
}

static int
comm_mpi_datatype_true_extent(parsec_datatype_t type, ptrdiff_t *true_lb, ptrdiff_t *true_extent)
{
    MPI_Aint mpi_lb, mpi_extent;
    int rc = MPI_Type_get_true_extent(type, &mpi_lb, &mpi_extent);
    *true_lb = mpi_lb; *true_extent = mpi_extent;
    return (MPI_SUCCESS == rc ? PARSEC_SUCCESS : PARSEC_ERROR);
}

static int
comm_mpi_datatype_free(parsec_datatype_t *type)
{
    int rc = MPI_Type_free(type);
    return (MPI_SUCCESS == rc ? PARSEC_SUCCESS : PARSEC_ERROR);
}

static int
comm_mpi_datatype_create_contiguous(int count,
                                    parsec_datatype_t oldtype,
                                    parsec_datatype_t *newtype)
{
    int rc = MPI_Type_contiguous( count, oldtype, newtype );
    if( MPI_SUCCESS != rc ) return PARSEC_ERROR;
    rc = MPI_Type_commit(newtype);
    return (MPI_SUCCESS == rc ? PARSEC_SUCCESS : PARSEC_ERROR);
}

static int
comm_mpi_datatype_create_vector(int count,
                                int blocklength,
                                int stride,
                                parsec_datatype_t oldtype,
                                parsec_datatype_t *newtype)
{
    int rc = MPI_Type_vector( count, blocklength, stride,
                              oldtype, newtype );
    if( MPI_SUCCESS != rc ) return PARSEC_ERROR;
    rc = MPI_Type_commit(newtype);
    return (MPI_SUCCESS == rc ? PARSEC_SUCCESS : PARSEC_ERROR);
}

static int
comm_mpi_datatype_create_hvector(int count,
                                 int blocklength,
                                 ptrdiff_t stride,
                                 parsec_datatype_t oldtype,
                                 parsec_datatype_t *newtype)
{
    int rc = MPI_Type_create_hvector( count, blocklength, stride,
                                      oldtype, newtype );
    if( MPI_SUCCESS != rc ) return PARSEC_ERROR;
    rc = MPI_Type_commit(newtype);
    return (MPI_SUCCESS == rc ? PARSEC_SUCCESS : PARSEC_ERROR);
}

static int
comm_mpi_datatype_create_indexed(int count,
                                 const int array_of_blocklengths[],
                                 const int array_of_displacements[],
                                 parsec_datatype_t oldtype,
                                 parsec_datatype_t *newtype)
{
    int rc = MPI_Type_indexed( count,
                               array_of_blocklengths,
                               array_of_displacements,
                               oldtype, newtype );
    if( MPI_SUCCESS != rc ) return PARSEC_ERROR;
    rc = MPI_Type_commit(newtype);
    return (MPI_SUCCESS == rc ? PARSEC_SUCCESS : PARSEC_ERROR);
}

static int
comm_mpi_datatype_create_indexed_block(int count,
                                       int blocklength,
                                       const int array_of_displacements[],
                                       parsec_datatype_t oldtype,
                                       parsec_datatype_t *newtype)
{
    int rc = MPI_Type_create_indexed_block( count, blocklength,
                                            array_of_displacements,
                                            oldtype, newtype );
    if( MPI_SUCCESS != rc ) return PARSEC_ERROR;
    rc = MPI_Type_commit(newtype);
    return (MPI_SUCCESS == rc ? PARSEC_SUCCESS : PARSEC_ERROR);
}

static int
comm_mpi_datatype_create_struct(int count,
                                const int *array_of_blocklengths,
                                const ptrdiff_t *array_of_displacements,
                                const parsec_datatype_t *array_of_types,
                                parsec_datatype_t *newtype)
{
    int rc = MPI_Type_create_struct( count,
                                     array_of_blocklengths,
                                     array_of_displacements,
                                     array_of_types, newtype );
    if( MPI_SUCCESS != rc ) return PARSEC_ERROR;
    rc = MPI_Type_commit(newtype);
    return (MPI_SUCCESS == rc ? PARSEC_SUCCESS : PARSEC_ERROR);
}

static int
comm_mpi_datatype_create_resized(parsec_datatype_t oldtype,
                                 ptrdiff_t lb,
                                 ptrdiff_t extent,
                                 parsec_datatype_t *newtype)
{
    int rc;
#if defined(PARSEC_HAVE_MPI_20)
    rc = MPI_Type_create_resized(oldtype, lb, extent, newtype);
#else
    int blocklens[] = {1, 1, 1};
    MPI_Aint indices[] = {lb, 0, extent};
    MPI_Datatype old_types[] = {MPI_LB, oldtype, MPI_UB};
    rc = MPI_Type_struct( 3, blocklens, indices, old_types, newtype );
#endif  /* defined(PARSEC_HAVE_MPI_20) */
    if( MPI_SUCCESS != rc ) return PARSEC_ERROR;
    rc = MPI_Type_commit(newtype);
    return (MPI_SUCCESS == rc ? PARSEC_SUCCESS : PARSEC_ERROR);
}

static int
comm_mpi_datatype_contiguous(parsec_datatype_t dtt)
{
    int rc;
    int num_integers, num_addresses, num_datatypes, combiner;
    rc = MPI_Type_get_envelope(dtt, &num_integers, &num_addresses, &num_datatypes, &combiner);
    if( MPI_SUCCESS != rc ) return PARSEC_ERROR;
    /* Weak: datatype may be contiguous but not created with MPI_Type_contiguous */
    if( combiner == MPI_COMBINER_CONTIGUOUS ){
        return PARSEC_SUCCESS;
    }
    return PARSEC_ERROR;
}

/**
 * Whether one element of dtt is contiguous in order: its data is the bytes
 * [0, size), with no gaps, visited in increasing address order (see
 * parsec_type_contiguous_in_order()).
 *
 * MPI has no query for this, so decode how the type was built. Accept
 * predefined types without holes, and types built from such a type by dup,
 * contiguous, vector or hvector whose blocks touch, or resized. Reject
 * anything else, indexed and struct types included, even when their blocks
 * happen to be in order: a false "no" only costs a larger forward, a false
 * "yes" sends the wrong bytes.
 */
static int
comm_mpi_datatype_element_in_order(MPI_Datatype dtt, int depth)
{
    int ni, na, nd, combiner, size, ints[3], in_order = 0;
    MPI_Aint lb, extent, addrs[2];
    MPI_Datatype old;

    if( MPI_DATATYPE_NULL == dtt || depth > 16 ) return 0;
    if( MPI_SUCCESS != MPI_Type_get_envelope(dtt, &ni, &na, &nd, &combiner) ) return 0;
    if( MPI_COMBINER_NAMED == combiner ) {
        /* Some predefined pair types (MPI_SHORT_INT) have holes. */
        return (MPI_SUCCESS == MPI_Type_size(dtt, &size)) &&
               (MPI_SUCCESS == MPI_Type_get_true_extent(dtt, &lb, &extent)) &&
               (0 < size) && (0 == lb) && ((MPI_Aint)size == extent);
    }
    if( (MPI_COMBINER_DUP != combiner) && (MPI_COMBINER_CONTIGUOUS != combiner) &&
        (MPI_COMBINER_VECTOR != combiner) && (MPI_COMBINER_HVECTOR != combiner) &&
        (MPI_COMBINER_RESIZED != combiner) ) return 0;
    if( (ni > 3) || (na > 2) || (1 != nd) ) return 0;
    if( MPI_SUCCESS != MPI_Type_get_contents(dtt, ni, na, nd, ints, addrs, &old) ) return 0;

    if( comm_mpi_datatype_element_in_order(old, depth + 1) &&
        (MPI_SUCCESS == MPI_Type_size(old, &size)) &&
        (MPI_SUCCESS == MPI_Type_get_extent(old, &lb, &extent)) ) {
        /* Consecutive elements of old touch only if its extent is its size. */
        int touch = ((MPI_Aint)size == extent);
        switch( combiner ) {
        case MPI_COMBINER_CONTIGUOUS:  /* ints: count */
            in_order = (ints[0] <= 1) || touch;
            break;
        case MPI_COMBINER_VECTOR:      /* ints: count, blocklength, stride in elements */
            in_order = ((ints[0] <= 1) || (ints[2] == ints[1])) &&
                    (((int64_t)ints[0] * ints[1] <= 1) || touch);
            break;
        case MPI_COMBINER_HVECTOR:     /* ints: count, blocklength; addrs: stride in bytes */
            in_order = ((ints[0] <= 1) || (addrs[0] == (MPI_Aint)ints[1] * extent)) &&
                    (((int64_t)ints[0] * ints[1] <= 1) || touch);
            break;
        default:  /* dup and resized keep the data of old where it was */
            in_order = 1;
        }
    }
    /* get_contents hands back new handles for derived types; free those. */
    if( (MPI_SUCCESS == MPI_Type_get_envelope(old, &ni, &na, &nd, &combiner)) &&
        (MPI_COMBINER_NAMED != combiner) ) {
        MPI_Type_free(&old);
    }
    return in_order;
}

static int
comm_mpi_datatype_contiguous_in_order(parsec_datatype_t dtt)
{
    return comm_mpi_datatype_element_in_order(dtt, 0) ? PARSEC_SUCCESS : PARSEC_ERROR;
}

/* A growable list of segments, merging the ones that touch */
typedef struct {
    parsec_type_segment_t *segments;
    int nb_segments, capacity, max_segments;
} comm_mpi_segments_t;

static int
comm_mpi_segments_add(comm_mpi_segments_t *list, ptrdiff_t displacement, size_t length)
{
    if( 0 == length ) return PARSEC_SUCCESS;
    if( list->nb_segments > 0 ) {
        parsec_type_segment_t *last = &list->segments[list->nb_segments - 1];
        if( last->displacement + (ptrdiff_t)last->length == displacement ) {
            last->length += length;
            return PARSEC_SUCCESS;
        }
    }
    if( list->nb_segments == list->capacity ) {
        int capacity = (0 == list->capacity) ? 16 : 2 * list->capacity;
        parsec_type_segment_t *grown;
        if( list->nb_segments >= list->max_segments ) return PARSEC_ERR_NOT_SUPPORTED;
        if( capacity > list->max_segments ) capacity = list->max_segments;
        grown = realloc(list->segments, (size_t)capacity * sizeof(parsec_type_segment_t));
        if( NULL == grown ) return PARSEC_ERR_OUT_OF_RESOURCE;
        list->segments = grown;
        list->capacity = capacity;
    }
    list->segments[list->nb_segments].displacement = displacement;
    list->segments[list->nb_segments].length       = length;
    list->nb_segments++;
    return PARSEC_SUCCESS;
}

/* Append count elements made of the segments of element, one extent apart */
static int
comm_mpi_segments_repeat(comm_mpi_segments_t *list, const comm_mpi_segments_t *element,
                         ptrdiff_t extent, int count, ptrdiff_t base)
{
    for( int item = 0; item < count; item++ ) {
        for( int index = 0; index < element->nb_segments; index++ ) {
            int rc = comm_mpi_segments_add(list, base + item * extent + element->segments[index].displacement,
                                           element->segments[index].length);
            if( PARSEC_SUCCESS != rc ) return rc;
        }
    }
    return PARSEC_SUCCESS;
}

/**
 * Append the segments of one element of dtt, placed at base, by decoding how
 * the type was built (MPI has no other way to ask).
 */
static int
comm_mpi_datatype_flatten(MPI_Datatype dtt, comm_mpi_segments_t *list, ptrdiff_t base, int depth)
{
    int ni, na, nd, combiner, rc = PARSEC_ERR_NOT_SUPPORTED;
    int *ints = NULL;
    MPI_Aint *addrs = NULL, lb, extent;
    MPI_Datatype *types = NULL;
    comm_mpi_segments_t child = { .max_segments = list->max_segments };

    if( MPI_DATATYPE_NULL == dtt || depth > 16 ) return rc;
    if( MPI_SUCCESS != MPI_Type_get_envelope(dtt, &ni, &na, &nd, &combiner) ) return rc;
    if( MPI_COMBINER_NAMED == combiner ) {
        int size;
        /* Some predefined pair types (MPI_SHORT_INT) have holes. */
        if( MPI_SUCCESS != MPI_Type_size(dtt, &size) ||
            MPI_SUCCESS != MPI_Type_get_true_extent(dtt, &lb, &extent) ||
            0 != lb || (MPI_Aint)size != extent ) return rc;
        return comm_mpi_segments_add(list, base, (size_t)size);
    }

    ints  = malloc((size_t)(ni + 1) * sizeof(int));
    addrs = malloc((size_t)(na + 1) * sizeof(MPI_Aint));
    types = malloc((size_t)(nd + 1) * sizeof(MPI_Datatype));
    if( NULL == ints || NULL == addrs || NULL == types ||
        MPI_SUCCESS != MPI_Type_get_contents(dtt, ni, na, nd, ints, addrs, types) ) goto done;

    if( MPI_COMBINER_STRUCT == combiner ) {
        rc = PARSEC_SUCCESS;
        for( int member = 0; (PARSEC_SUCCESS == rc) && (member < ints[0]); member++ ) {
            child.nb_segments = 0;
            rc = comm_mpi_datatype_flatten(types[member], &child, 0, depth + 1);
            if( PARSEC_SUCCESS != rc ) break;
            if( MPI_SUCCESS != MPI_Type_get_extent(types[member], &lb, &extent) ) rc = PARSEC_ERROR;
            else rc = comm_mpi_segments_repeat(list, &child, extent, ints[1 + member], base + addrs[member]);
        }
    } else if( 1 == nd ) {
        rc = comm_mpi_datatype_flatten(types[0], &child, 0, depth + 1);
        if( (PARSEC_SUCCESS == rc) && (MPI_SUCCESS != MPI_Type_get_extent(types[0], &lb, &extent)) )
            rc = PARSEC_ERROR;
        if( PARSEC_SUCCESS == rc ) {
            switch( combiner ) {
            case MPI_COMBINER_DUP:
            case MPI_COMBINER_RESIZED:     /* the data stays where it was */
                rc = comm_mpi_segments_repeat(list, &child, extent, 1, base);
                break;
            case MPI_COMBINER_CONTIGUOUS:  /* ints: count */
                rc = comm_mpi_segments_repeat(list, &child, extent, ints[0], base);
                break;
            case MPI_COMBINER_VECTOR:      /* ints: count, blocklength, stride in elements */
            case MPI_COMBINER_HVECTOR: {   /* ints: count, blocklength; addrs: stride in bytes */
                ptrdiff_t stride = (MPI_COMBINER_VECTOR == combiner) ? ints[2] * extent : addrs[0];
                for( int block = 0; (PARSEC_SUCCESS == rc) && (block < ints[0]); block++ )
                    rc = comm_mpi_segments_repeat(list, &child, extent, ints[1], base + block * stride);
                break;
            }
            case MPI_COMBINER_INDEXED:     /* ints: count, blocklengths, displacements in elements */
            case MPI_COMBINER_HINDEXED:    /* ints: count, blocklengths; addrs: displacements */
                for( int block = 0; (PARSEC_SUCCESS == rc) && (block < ints[0]); block++ ) {
                    ptrdiff_t displ = (MPI_COMBINER_INDEXED == combiner) ? ints[1 + ints[0] + block] * extent
                                                                          : addrs[block];
                    rc = comm_mpi_segments_repeat(list, &child, extent, ints[1 + block], base + displ);
                }
                break;
            case MPI_COMBINER_INDEXED_BLOCK:  /* ints: count, blocklength, displacements in elements */
            case MPI_COMBINER_HINDEXED_BLOCK: /* ints: count, blocklength; addrs: displacements */
                for( int block = 0; (PARSEC_SUCCESS == rc) && (block < ints[0]); block++ ) {
                    ptrdiff_t displ = (MPI_COMBINER_INDEXED_BLOCK == combiner) ? ints[2 + block] * extent
                                                                                : addrs[block];
                    rc = comm_mpi_segments_repeat(list, &child, extent, ints[1], base + displ);
                }
                break;
            default:
                rc = PARSEC_ERR_NOT_SUPPORTED;
            }
        }
    }

    /* get_contents hands back new handles for derived types; free those. */
    for( int index = 0; index < nd; index++ ) {
        int child_ni, child_na, child_nd, child_combiner;
        if( (MPI_SUCCESS == MPI_Type_get_envelope(types[index], &child_ni, &child_na, &child_nd, &child_combiner)) &&
            (MPI_COMBINER_NAMED != child_combiner) ) {
            MPI_Type_free(&types[index]);
        }
    }
  done:
    free(child.segments);
    free(types);
    free(addrs);
    free(ints);
    return rc;
}

static int
comm_mpi_datatype_segments(parsec_datatype_t dtt, int max_segments,
                           parsec_type_segment_t **segments, int *nb_segments)
{
    comm_mpi_segments_t list = { .max_segments = max_segments };
    int rc = comm_mpi_datatype_flatten(dtt, &list, 0, 0);
    if( PARSEC_SUCCESS != rc ) {
        free(list.segments);
        return rc;
    }
    *segments = list.segments;
    *nb_segments = list.nb_segments;
    return PARSEC_SUCCESS;
}

static int
comm_mpi_datatype_get_name(parsec_datatype_t type, char *name, size_t size)
{
    char mpi_name[MPI_MAX_OBJECT_NAME];
    int length = 0;

    /* A derived type nobody named has an empty name: that is no name. */
    if( (MPI_SUCCESS != MPI_Type_get_name(type, mpi_name, &length)) || (0 == length) ) {
        return PARSEC_ERR_NOT_SUPPORTED;
    }
    snprintf(name, size, "%s", mpi_name);
    return PARSEC_SUCCESS;
}

static int
comm_mpi_datatype_set_name(parsec_datatype_t type, const char *name)
{
    char mpi_name[MPI_MAX_OBJECT_NAME];

    /* Names longer than MPI accepts are cut, not refused. */
    snprintf(mpi_name, sizeof(mpi_name), "%s", name);
    return (MPI_SUCCESS == MPI_Type_set_name(type, mpi_name)) ? PARSEC_SUCCESS : PARSEC_ERR_NOT_SUPPORTED;
}

const parsec_datatype_module_t parsec_comm_mpi_datatype_module = {
    .size                 = comm_mpi_datatype_size,
    .extent               = comm_mpi_datatype_extent,
    .free                 = comm_mpi_datatype_free,
    .create_contiguous    = comm_mpi_datatype_create_contiguous,
    .create_vector        = comm_mpi_datatype_create_vector,
    .create_hvector       = comm_mpi_datatype_create_hvector,
    .create_indexed       = comm_mpi_datatype_create_indexed,
    .create_indexed_block = comm_mpi_datatype_create_indexed_block,
    .create_struct        = comm_mpi_datatype_create_struct,
    .create_resized       = comm_mpi_datatype_create_resized,
    .contiguous           = comm_mpi_datatype_contiguous,
    .contiguous_in_order  = comm_mpi_datatype_contiguous_in_order,
    .true_extent          = comm_mpi_datatype_true_extent,
    .get_name             = comm_mpi_datatype_get_name,
    .set_name             = comm_mpi_datatype_set_name,
    .segments             = comm_mpi_datatype_segments,
};
