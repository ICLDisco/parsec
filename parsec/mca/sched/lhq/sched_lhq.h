/*
 * Copyright (c) 2013-2017 The University of Tennessee and The University
 *                         of Tennessee Research Foundation.  All rights
 *                         reserved.
 * Copyright (c) 2026      NVIDIA Corporation.  All rights reserved.
 * $COPYRIGHT$
 * 
 * Additional copyrights may follow
 * 
 * $HEADER$
 */

/**
 * @file
 *
 * Local Hierarchical Queues Scheduler
 *
 */


#ifndef MCA_SCHED_LHQ_H
#define MCA_SCHED_LHQ_H

#include "parsec/parsec_config.h"
#include "parsec/mca/mca.h"
#include "parsec/mca/sched/sched.h"


BEGIN_C_DECLS

/**
 * Globally exported variable
 */
PARSEC_DECLSPEC extern const parsec_sched_base_component_t parsec_sched_lhq_component;
PARSEC_DECLSPEC extern const parsec_sched_module_t parsec_sched_lhq_module;
/* static accessor */
mca_base_component_t *sched_lhq_static_component(void);


END_C_DECLS
#endif /* MCA_SCHED_LHQ_H */
