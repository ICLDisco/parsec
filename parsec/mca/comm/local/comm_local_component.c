/*
 * Copyright (c) 2026      NVIDIA Corporation.  All rights reserved.
 */

#include "parsec/parsec_config.h"
#include "parsec/mca/comm/local/comm_local.h"

static int comm_local_component_query(mca_base_module_t **module, int *priority);

static parsec_comm_module_t parsec_comm_local_module = {
    .component = &parsec_comm_local_component,
    .module = {
        .init = comm_local_init,
    },
    .datatype = &parsec_comm_local_datatype_module,
};

const parsec_comm_base_component_t parsec_comm_local_component = {
    {
        PARSEC_COMM_BASE_VERSION_2_0_0,

        "local",
        "",
        PARSEC_VERSION_MAJOR,
        PARSEC_VERSION_MINOR,

        NULL,
        NULL,
        comm_local_component_query,
        NULL,
        "",
    },
    {
        MCA_BASE_METADATA_PARAM_NONE,
        "",
    }
};

mca_base_component_t *
comm_local_static_component(void)
{
    return (mca_base_component_t *)&parsec_comm_local_component;
}

static int
comm_local_component_query(mca_base_module_t **module, int *priority)
{
    /*
     * The local backend is what is left when no transport can be had, so any
     * transport that is built in outranks it.
     */
    *priority = 1;
    *module = (mca_base_module_t *)&parsec_comm_local_module;
    return MCA_SUCCESS;
}
