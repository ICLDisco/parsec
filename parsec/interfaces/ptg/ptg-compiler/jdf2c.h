#ifndef _jdf2c_h
#define _jdf2c_h
/*
 * Copyright (c) 2017-2022 The University of Tennessee and The University
 *                         of Tennessee Research Foundation.  All rights
 *                         reserved.
 */
#include "jdf.h"

/**
 * The namespace used by the compiler to generate internal variables.
 */
#define JDF2C_NAMESPACE "__jdf2c_"

int jdf_optimize( jdf_t* jdf );

int jdf_force_termdet_dynamic(jdf_t* jdf);

int jdf2c(const char *output_c, const char *output_h,
          const char *output_dpcpp, const char *_basename, jdf_t *jdf);

/**
 * Generate the header of an interface file (--interface): for each interface
 * I, the type of its values parsec_I_values_t, the index of its locals and
 * flows, the layout of the tasks of the classes that implement it and
 * PARSEC_I_ARGS(exec), which declares for a body written against the
 * interface this_task, the locals, V (the values) and the data of the flows.
 */
int jdf2c_interface(const char *output_h, const jdf_t *jdf);

#endif  /* _jdf2c_h */
