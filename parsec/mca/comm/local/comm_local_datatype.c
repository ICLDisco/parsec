/*
 * Copyright (c) 2026      NVIDIA Corporation.  All rights reserved.
 */

#include "parsec/parsec_config.h"
#include "parsec/mca/comm/local/comm_local.h"
#include "parsec/constants.h"

#include <stddef.h>
#include <stdlib.h>
#include <string.h>

/**
 * Datatypes of the local backend.
 *
 * A derived datatype is flattened when it is created into the list of byte
 * segments one element covers, in the order their bytes are packed, plus the
 * lower bound and the extent that tell how elements follow each other. That is
 * all a copy between two layouts needs: walk the segments of the source and of
 * the destination in step, and move the bytes both agree on.
 *
 * Handles: the predefined types are the small integers of datatype.h, and
 * PARSEC_DATATYPE_PACKED is one more of them, one byte long. A derived type is
 * the address of a parsec_comm_local_type_t, far from any predefined value.
 * PARSEC_DATATYPE_NULL is zero.
 *
 * Extents follow MPI. The extent of a type is the distance from its lower to
 * its upper bound, and unless the bounds were set by hand (a resized type, or
 * a type built from one) the upper bound is moved up until the extent is a
 * multiple of the alignment of the most restrictive member, so that an array
 * of the type keeps all its members aligned. The bounds set by hand win over
 * the data and over the alignment. Members that repeat zero times take no part
 * in any of this.
 */

#define PARSEC_COMM_LOCAL_TYPE_MAGIC 0x4c4f4354u  /* "LOCT" */
#define PARSEC_COMM_LOCAL_LAST_PREDEFINED ((intptr_t)15)

typedef struct parsec_comm_local_type_s {
    uint32_t                    magic;
    int                         size;
    ptrdiff_t                   lower_bound;
    ptrdiff_t                   extent;
    int                         alignment;
    int                         resized;
    int                         nb_segments;
    parsec_comm_local_segment_t segments[];
} parsec_comm_local_type_t;

static int
comm_local_predefined_size(parsec_datatype_t type)
{
    switch( type ) {
    case parsec_datatype_int_t:            return (int)sizeof(int);
    case parsec_datatype_int8_t:           return (int)sizeof(int8_t);
    case parsec_datatype_int16_t:          return (int)sizeof(int16_t);
    case parsec_datatype_int32_t:          return (int)sizeof(int32_t);
    case parsec_datatype_int64_t:          return (int)sizeof(int64_t);
    case parsec_datatype_uint8_t:          return (int)sizeof(uint8_t);
    case parsec_datatype_uint16_t:         return (int)sizeof(uint16_t);
    case parsec_datatype_uint32_t:         return (int)sizeof(uint32_t);
    case parsec_datatype_uint64_t:         return (int)sizeof(uint64_t);
    case parsec_datatype_float_t:          return (int)sizeof(float);
    case parsec_datatype_double_t:         return (int)sizeof(double);
    case parsec_datatype_long_double_t:    return (int)sizeof(long double);
    case parsec_datatype_complex_t:        return (int)(2 * sizeof(float));
    case parsec_datatype_double_complex_t: return (int)(2 * sizeof(double));
    default:                               return 0;
    }
}

/* Alignment a C compiler gives an object of the type, what MPI uses too. */
#define COMM_LOCAL_ALIGNMENT_OF(ctype) \
    ((int)offsetof(struct { char padding; ctype member; }, member))

static int
comm_local_predefined_alignment(parsec_datatype_t type)
{
    switch( type ) {
    case parsec_datatype_int_t:            return COMM_LOCAL_ALIGNMENT_OF(int);
    case parsec_datatype_int8_t:           return COMM_LOCAL_ALIGNMENT_OF(int8_t);
    case parsec_datatype_int16_t:          return COMM_LOCAL_ALIGNMENT_OF(int16_t);
    case parsec_datatype_int32_t:          return COMM_LOCAL_ALIGNMENT_OF(int32_t);
    case parsec_datatype_int64_t:          return COMM_LOCAL_ALIGNMENT_OF(int64_t);
    case parsec_datatype_uint8_t:          return COMM_LOCAL_ALIGNMENT_OF(uint8_t);
    case parsec_datatype_uint16_t:         return COMM_LOCAL_ALIGNMENT_OF(uint16_t);
    case parsec_datatype_uint32_t:         return COMM_LOCAL_ALIGNMENT_OF(uint32_t);
    case parsec_datatype_uint64_t:         return COMM_LOCAL_ALIGNMENT_OF(uint64_t);
    case parsec_datatype_float_t:          return COMM_LOCAL_ALIGNMENT_OF(float);
    case parsec_datatype_double_t:         return COMM_LOCAL_ALIGNMENT_OF(double);
    case parsec_datatype_long_double_t:    return COMM_LOCAL_ALIGNMENT_OF(long double);
    case parsec_datatype_complex_t:        return COMM_LOCAL_ALIGNMENT_OF(float);
    case parsec_datatype_double_complex_t: return COMM_LOCAL_ALIGNMENT_OF(double);
    default:                               return 1;  /* PACKED, bytes */
    }
}

int
comm_local_datatype_layout(parsec_datatype_t type, parsec_comm_local_layout_t *layout)
{
    if( (type > 0) && (type <= PARSEC_COMM_LOCAL_LAST_PREDEFINED) ) {
        int size = (PARSEC_DATATYPE_PACKED == type) ? 1 : comm_local_predefined_size(type);
        if( 0 == size ) {
            return PARSEC_ERR_BAD_PARAM;
        }
        layout->single.displacement = 0;
        layout->single.length       = (size_t)size;
        layout->segments            = &layout->single;
        layout->nb_segments         = 1;
        layout->size                = size;
        layout->lower_bound         = 0;
        layout->extent              = size;
        layout->alignment           = comm_local_predefined_alignment(type);
        layout->resized             = 0;
        return PARSEC_SUCCESS;
    }
    if( type > PARSEC_COMM_LOCAL_LAST_PREDEFINED ) {
        const parsec_comm_local_type_t *derived = (const parsec_comm_local_type_t *)type;
        if( PARSEC_COMM_LOCAL_TYPE_MAGIC == derived->magic ) {
            layout->segments    = derived->segments;
            layout->nb_segments = derived->nb_segments;
            layout->size        = derived->size;
            layout->lower_bound = derived->lower_bound;
            layout->extent      = derived->extent;
            layout->alignment   = derived->alignment;
            layout->resized     = derived->resized;
            return PARSEC_SUCCESS;
        }
    }
    return PARSEC_ERR_BAD_PARAM;
}

/**
 * Accumulates the segments and the bounds of a datatype under construction.
 * Adjacent bytes are merged into one segment as they are added, so a type that
 * is contiguous ends up as a single segment however it was described.
 */
typedef struct comm_local_builder_s {
    parsec_comm_local_segment_t *segments;
    int                          nb_segments;
    int                          capacity;
    ptrdiff_t                    lower_bound;    /**< over every member */
    ptrdiff_t                    upper_bound;
    int                          bounded;
    ptrdiff_t                    set_lower_bound; /**< over the members whose bounds were set by hand */
    ptrdiff_t                    set_upper_bound;
    int                          resized;
    int                          alignment;
} comm_local_builder_t;

static int
comm_local_builder_add_bytes(comm_local_builder_t *builder,
                             ptrdiff_t displacement, size_t length)
{
    if( 0 == length ) {
        return PARSEC_SUCCESS;
    }
    if( builder->nb_segments > 0 ) {
        parsec_comm_local_segment_t *last = &builder->segments[builder->nb_segments - 1];
        if( last->displacement + (ptrdiff_t)last->length == displacement ) {
            last->length += length;
            return PARSEC_SUCCESS;
        }
    }
    if( builder->nb_segments == builder->capacity ) {
        int capacity = (0 == builder->capacity) ? 8 : 2 * builder->capacity;
        parsec_comm_local_segment_t *grown =
            realloc(builder->segments, (size_t)capacity * sizeof(parsec_comm_local_segment_t));
        if( NULL == grown ) {
            return PARSEC_ERR_OUT_OF_RESOURCE;
        }
        builder->segments = grown;
        builder->capacity = capacity;
    }
    builder->segments[builder->nb_segments].displacement = displacement;
    builder->segments[builder->nb_segments].length       = length;
    builder->nb_segments++;
    return PARSEC_SUCCESS;
}

static void
comm_local_widen(int *known, ptrdiff_t *lower, ptrdiff_t *upper,
                 ptrdiff_t lower_bound, ptrdiff_t upper_bound)
{
    if( upper_bound < lower_bound ) {
        ptrdiff_t swap = lower_bound;
        lower_bound = upper_bound;
        upper_bound = swap;
    }
    if( !*known ) {
        *lower = lower_bound;
        *upper = upper_bound;
        *known = 1;
        return;
    }
    if( lower_bound < *lower ) *lower = lower_bound;
    if( upper_bound > *upper ) *upper = upper_bound;
}

/**
 * Append @p repeat elements of @p element, the first one at byte @p base from
 * the start of the new type and each next one an extent of @p element further.
 */
static int
comm_local_builder_add_elements(comm_local_builder_t *builder,
                                const parsec_comm_local_layout_t *element,
                                int repeat, ptrdiff_t base)
{
    if( repeat <= 0 ) {
        return PARSEC_SUCCESS;
    }
    for( int item = 0; item < repeat; item++ ) {
        ptrdiff_t origin = base + (ptrdiff_t)item * element->extent;
        for( int index = 0; index < element->nb_segments; index++ ) {
            int rc = comm_local_builder_add_bytes(builder,
                                                  origin + element->segments[index].displacement,
                                                  element->segments[index].length);
            if( PARSEC_SUCCESS != rc ) {
                return rc;
            }
        }
    }
    {
        ptrdiff_t lower_bound = base + element->lower_bound;
        ptrdiff_t upper_bound = lower_bound + (ptrdiff_t)repeat * element->extent;
        comm_local_widen(&builder->bounded, &builder->lower_bound, &builder->upper_bound,
                         lower_bound, upper_bound);
        if( element->resized ) {
            comm_local_widen(&builder->resized, &builder->set_lower_bound, &builder->set_upper_bound,
                             lower_bound, upper_bound);
        }
        if( element->alignment > builder->alignment ) {
            builder->alignment = element->alignment;
        }
    }
    return PARSEC_SUCCESS;
}

static int
comm_local_builder_finish(comm_local_builder_t *builder, parsec_datatype_t *newtype)
{
    parsec_comm_local_type_t *derived;
    size_t size = 0;

    derived = malloc(sizeof(parsec_comm_local_type_t) +
                     (size_t)builder->nb_segments * sizeof(parsec_comm_local_segment_t));
    if( NULL == derived ) {
        free(builder->segments);
        return PARSEC_ERR_OUT_OF_RESOURCE;
    }
    for( int index = 0; index < builder->nb_segments; index++ ) {
        derived->segments[index] = builder->segments[index];
        size += builder->segments[index].length;
    }
    derived->magic       = PARSEC_COMM_LOCAL_TYPE_MAGIC;
    derived->size        = (int)size;
    derived->nb_segments = builder->nb_segments;
    derived->alignment   = builder->alignment;
    derived->resized     = builder->resized;
    if( builder->resized ) {
        derived->lower_bound = builder->set_lower_bound;
        derived->extent      = builder->set_upper_bound - builder->set_lower_bound;
    } else if( builder->bounded ) {
        ptrdiff_t extent = builder->upper_bound - builder->lower_bound;
        if( builder->alignment > 1 ) {
            ptrdiff_t remainder = extent % builder->alignment;
            if( 0 != remainder ) {
                extent += builder->alignment - remainder;
            }
        }
        derived->lower_bound = builder->lower_bound;
        derived->extent      = extent;
    } else {
        derived->lower_bound = 0;
        derived->extent      = 0;
    }
    free(builder->segments);
    *newtype = (parsec_datatype_t)derived;
    return PARSEC_SUCCESS;
}

static void
comm_local_builder_discard(comm_local_builder_t *builder)
{
    free(builder->segments);
}

static int
comm_local_datatype_size(parsec_datatype_t type, int *size)
{
    parsec_comm_local_layout_t layout;
    int rc = comm_local_datatype_layout(type, &layout);
    *size = (PARSEC_SUCCESS == rc) ? layout.size : 0;
    return (PARSEC_SUCCESS == rc) ? PARSEC_SUCCESS : PARSEC_ERR_NOT_SUPPORTED;
}

static int
comm_local_datatype_extent(parsec_datatype_t type, ptrdiff_t *lower_bound, ptrdiff_t *extent)
{
    parsec_comm_local_layout_t layout;
    int rc = comm_local_datatype_layout(type, &layout);
    if( PARSEC_SUCCESS != rc ) {
        return PARSEC_ERR_NOT_SUPPORTED;
    }
    if( NULL != lower_bound ) {
        *lower_bound = layout.lower_bound;
    }
    *extent = layout.extent;
    return PARSEC_SUCCESS;
}

/**
 * The span of the bytes the type touches, whatever bounds it was given: unlike
 * the extent, a resize does not move it. The segments are in packing order, not
 * in address order, so look at all of them.
 */
static int
comm_local_datatype_true_extent(parsec_datatype_t type, ptrdiff_t *true_lower_bound,
                                ptrdiff_t *true_extent)
{
    parsec_comm_local_layout_t layout;
    ptrdiff_t first = 0, last = 0;

    if( PARSEC_SUCCESS != comm_local_datatype_layout(type, &layout) ) {
        return PARSEC_ERR_NOT_SUPPORTED;
    }
    for( int index = 0; index < layout.nb_segments; index++ ) {
        ptrdiff_t begin = layout.segments[index].displacement;
        ptrdiff_t end   = begin + (ptrdiff_t)layout.segments[index].length;
        if( (0 == index) || (begin < first) ) first = begin;
        if( (0 == index) || (end > last) )    last  = end;
    }
    if( NULL != true_lower_bound ) {
        *true_lower_bound = first;
    }
    *true_extent = last - first;
    return PARSEC_SUCCESS;
}

static int
comm_local_datatype_free(parsec_datatype_t *type)
{
    if( *type > PARSEC_COMM_LOCAL_LAST_PREDEFINED ) {
        parsec_comm_local_type_t *derived = (parsec_comm_local_type_t *)*type;
        if( PARSEC_COMM_LOCAL_TYPE_MAGIC == derived->magic ) {
            derived->magic = 0;
            free(derived);
        }
    }
    *type = PARSEC_DATATYPE_NULL;
    return PARSEC_SUCCESS;
}

static int
comm_local_datatype_create_contiguous(int count, parsec_datatype_t oldtype,
                                      parsec_datatype_t *newtype)
{
    comm_local_builder_t builder = { 0 };
    parsec_comm_local_layout_t element;
    int rc;

    if( count < 0 ) {
        return PARSEC_ERR_BAD_PARAM;
    }
    rc = comm_local_datatype_layout(oldtype, &element);
    if( PARSEC_SUCCESS != rc ) {
        return rc;
    }
    rc = comm_local_builder_add_elements(&builder, &element, count, 0);
    if( PARSEC_SUCCESS != rc ) {
        comm_local_builder_discard(&builder);
        return rc;
    }
    return comm_local_builder_finish(&builder, newtype);
}

static int
comm_local_datatype_create_hvector(int count, int blocklength, ptrdiff_t stride,
                                   parsec_datatype_t oldtype, parsec_datatype_t *newtype)
{
    comm_local_builder_t builder = { 0 };
    parsec_comm_local_layout_t element;
    int rc;

    if( (count < 0) || (blocklength < 0) ) {
        return PARSEC_ERR_BAD_PARAM;
    }
    rc = comm_local_datatype_layout(oldtype, &element);
    if( PARSEC_SUCCESS != rc ) {
        return rc;
    }
    for( int block = 0; block < count; block++ ) {
        rc = comm_local_builder_add_elements(&builder, &element, blocklength,
                                             (ptrdiff_t)block * stride);
        if( PARSEC_SUCCESS != rc ) {
            comm_local_builder_discard(&builder);
            return rc;
        }
    }
    return comm_local_builder_finish(&builder, newtype);
}

static int
comm_local_datatype_create_vector(int count, int blocklength, int stride,
                                  parsec_datatype_t oldtype, parsec_datatype_t *newtype)
{
    ptrdiff_t extent;
    int rc = comm_local_datatype_extent(oldtype, NULL, &extent);
    if( PARSEC_SUCCESS != rc ) {
        return rc;
    }
    return comm_local_datatype_create_hvector(count, blocklength, (ptrdiff_t)stride * extent,
                                              oldtype, newtype);
}

static int
comm_local_datatype_create_indexed(int count,
                                   const int array_of_blocklengths[],
                                   const int array_of_displacements[],
                                   parsec_datatype_t oldtype, parsec_datatype_t *newtype)
{
    comm_local_builder_t builder = { 0 };
    parsec_comm_local_layout_t element;
    int rc;

    if( count < 0 ) {
        return PARSEC_ERR_BAD_PARAM;
    }
    rc = comm_local_datatype_layout(oldtype, &element);
    if( PARSEC_SUCCESS != rc ) {
        return rc;
    }
    for( int block = 0; block < count; block++ ) {
        rc = comm_local_builder_add_elements(&builder, &element, array_of_blocklengths[block],
                                             (ptrdiff_t)array_of_displacements[block] * element.extent);
        if( PARSEC_SUCCESS != rc ) {
            comm_local_builder_discard(&builder);
            return rc;
        }
    }
    return comm_local_builder_finish(&builder, newtype);
}

static int
comm_local_datatype_create_indexed_block(int count, int blocklength,
                                         const int array_of_displacements[],
                                         parsec_datatype_t oldtype, parsec_datatype_t *newtype)
{
    comm_local_builder_t builder = { 0 };
    parsec_comm_local_layout_t element;
    int rc;

    if( (count < 0) || (blocklength < 0) ) {
        return PARSEC_ERR_BAD_PARAM;
    }
    rc = comm_local_datatype_layout(oldtype, &element);
    if( PARSEC_SUCCESS != rc ) {
        return rc;
    }
    for( int block = 0; block < count; block++ ) {
        rc = comm_local_builder_add_elements(&builder, &element, blocklength,
                                             (ptrdiff_t)array_of_displacements[block] * element.extent);
        if( PARSEC_SUCCESS != rc ) {
            comm_local_builder_discard(&builder);
            return rc;
        }
    }
    return comm_local_builder_finish(&builder, newtype);
}

static int
comm_local_datatype_create_struct(int count,
                                  const int array_of_blocklengths[],
                                  const ptrdiff_t array_of_displacements[],
                                  const parsec_datatype_t array_of_types[],
                                  parsec_datatype_t *newtype)
{
    comm_local_builder_t builder = { 0 };

    if( count < 0 ) {
        return PARSEC_ERR_BAD_PARAM;
    }
    for( int member = 0; member < count; member++ ) {
        parsec_comm_local_layout_t element;
        int rc = comm_local_datatype_layout(array_of_types[member], &element);
        if( PARSEC_SUCCESS == rc ) {
            rc = comm_local_builder_add_elements(&builder, &element, array_of_blocklengths[member],
                                                 array_of_displacements[member]);
        }
        if( PARSEC_SUCCESS != rc ) {
            comm_local_builder_discard(&builder);
            return rc;
        }
    }
    return comm_local_builder_finish(&builder, newtype);
}

static int
comm_local_datatype_create_resized(parsec_datatype_t oldtype, ptrdiff_t lower_bound,
                                   ptrdiff_t extent, parsec_datatype_t *newtype)
{
    parsec_comm_local_layout_t layout;
    parsec_comm_local_type_t *derived;
    int rc = comm_local_datatype_layout(oldtype, &layout);

    if( PARSEC_SUCCESS != rc ) {
        return rc;
    }
    derived = malloc(sizeof(parsec_comm_local_type_t) +
                     (size_t)layout.nb_segments * sizeof(parsec_comm_local_segment_t));
    if( NULL == derived ) {
        return PARSEC_ERR_OUT_OF_RESOURCE;
    }
    /* A copy: the caller releases the old type right after this call. */
    memcpy(derived->segments, layout.segments,
           (size_t)layout.nb_segments * sizeof(parsec_comm_local_segment_t));
    derived->magic       = PARSEC_COMM_LOCAL_TYPE_MAGIC;
    derived->size        = layout.size;
    derived->nb_segments = layout.nb_segments;
    derived->lower_bound = lower_bound;
    derived->extent      = extent;
    derived->alignment   = layout.alignment;
    derived->resized     = 1;
    *newtype = (parsec_datatype_t)derived;
    return PARSEC_SUCCESS;
}

static int
comm_local_datatype_contiguous(parsec_datatype_t type)
{
    parsec_comm_local_layout_t layout;

    if( PARSEC_SUCCESS != comm_local_datatype_layout(type, &layout) ) {
        return PARSEC_ERROR;
    }
    /* One run of bytes that starts where the element does and fills its extent. */
    if( (1 == layout.nb_segments) &&
        (layout.segments[0].displacement == layout.lower_bound) &&
        ((ptrdiff_t)layout.segments[0].length == layout.extent) ) {
        return PARSEC_SUCCESS;
    }
    return PARSEC_ERROR;
}

/* Adjacent runs are coalesced in typemap order. A single run starting
 * at byte zero covers the element, even if it has a resized extent. */
static int
comm_local_datatype_contiguous_in_order(parsec_datatype_t type)
{
    parsec_comm_local_layout_t layout;
    if( PARSEC_SUCCESS != comm_local_datatype_layout(type, &layout) ) return PARSEC_ERROR;
    return (1 == layout.nb_segments && 0 == layout.segments[0].displacement &&
            (size_t)layout.size == layout.segments[0].length) ? PARSEC_SUCCESS : PARSEC_ERROR;
}

static int
comm_local_datatype_segments(parsec_datatype_t type, int max_segments,
                             parsec_type_segment_t **segments, int *nb_segments)
{
    parsec_comm_local_layout_t layout;
    if( PARSEC_SUCCESS != comm_local_datatype_layout(type, &layout) ||
        layout.nb_segments > max_segments ) return PARSEC_ERR_NOT_SUPPORTED;
    *segments = malloc((size_t)(layout.nb_segments + 1) * sizeof(parsec_type_segment_t));
    if( NULL == *segments ) return PARSEC_ERR_OUT_OF_RESOURCE;
    for( int index = 0; index < layout.nb_segments; index++ ) {
        (*segments)[index].displacement = layout.segments[index].displacement;
        (*segments)[index].length       = layout.segments[index].length;
    }
    *nb_segments = layout.nb_segments;
    return PARSEC_SUCCESS;
}

const parsec_datatype_module_t parsec_comm_local_datatype_module = {
    .size                 = comm_local_datatype_size,
    .extent               = comm_local_datatype_extent,
    .true_extent          = comm_local_datatype_true_extent,
    .free                 = comm_local_datatype_free,
    .create_contiguous    = comm_local_datatype_create_contiguous,
    .create_vector        = comm_local_datatype_create_vector,
    .create_hvector       = comm_local_datatype_create_hvector,
    .create_indexed       = comm_local_datatype_create_indexed,
    .create_indexed_block = comm_local_datatype_create_indexed_block,
    .create_struct        = comm_local_datatype_create_struct,
    .create_resized       = comm_local_datatype_create_resized,
    .contiguous           = comm_local_datatype_contiguous,
    .contiguous_in_order  = comm_local_datatype_contiguous_in_order,
    .segments             = comm_local_datatype_segments,
};
