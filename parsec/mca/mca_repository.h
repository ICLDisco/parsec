#ifndef MCA_REPOSITORY_H
#define MCA_REPOSITORY_H
/*
 * Copyright (c) 2013-2022 The University of Tennessee and The University
 *                         of Tennessee Research Foundation.  All rights
 *                         reserved.
 */

#include "parsec/parsec_config.h"
#include "parsec/mca/mca.h"
#include "parsec/utils/mca_overlay.h"

void mca_components_repository_init(void);

int mca_components_belongs_to_user_list(char **list, const char *name);
char **mca_components_get_user_selection(char *type);

/**
 * @brief The components of a framework that the user selected, or NULL if all
 *   the compiled ones are
 *
 * @details The selection is the value of the MCA parameter mca_<type>, looked
 *   up in the overlay, then in its ancestors (see mca_overlay.h), then in the
 *   parameter itself: an object that holds a key for mca_<type> in its
 *   configuration is given the components that key selects. A NULL overlay is
 *   the parameter alone, as mca_components_get_user_selection().
 */
char **mca_components_get_user_selection_in(const parsec_mca_overlay_t *overlay, char *type);
void mca_components_free_user_list(char **list);

char *mca_components_list_compiled(char* type_name);
mca_base_component_t **mca_components_open_bytype(char *type);

/**
 * Register the parameters of the components of a framework that the user selected (as an
 * overlay gives the selection, see mca_components_get_user_selection_in()), as opening
 * them does, without opening them. Registering a parameter twice is harmless: this is for
 * the code that builds an overlay for the parameters of components that have not been
 * opened yet, so the keys of a configuration are known when they open.
 */
void mca_components_register_bytype_in(const parsec_mca_overlay_t *overlay, char *type);

/** mca_components_open_bytype() for the selection of the user as an overlay gives it,
 *  see mca_components_get_user_selection_in() */
mca_base_component_t **mca_components_open_bytype_in(const parsec_mca_overlay_t *overlay, char *type);
mca_base_component_t *mca_component_open_byname(char *type, char *name);

/**
 * @brief Queries which component in a list of opened components can be
 *   used, and returns the corresponding module
 *
 * @param opened_components a list of opened components, are returned by
 *   mca_components_open_bytype
 * @param selected_module the module corresponding to the selected component
 * @param selected_component the selected component (which is removed from
 *   the opened_components list)
 */
void mca_components_query(mca_base_component_t **opened_components,
                          mca_base_module_t **selected_module,
                          mca_base_component_t **selected_component);

/**
 * @brief Queries a single component opened by name
 *
 * @details It is sometimes useful to query a single component, that has been selected
 *   explicitly via mca_component_open_byname (e.g. specific taskpools can only work
 *   with the user_trigger termination detector, so only this component must be selected).
 *   This function queries if the component can indeed by used (and it's probably an error
 *   if it cannot), and returns the corresponding module.
 *
 * @param opened_component the opened component returned by mca_component_open_byname
 * @return mca_base_module_t* the module corresponding to this component, or NULL if
 *   that component cannot be selected.
 */
mca_base_module_t *mca_component_query(mca_base_component_t *opened_component);

void mca_component_close(mca_base_component_t *opened_component);
void mca_components_close(mca_base_component_t **opened_components);

#endif /* MCA_REPOSITORY_H */
