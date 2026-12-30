Add_subdirectory(${CMAKE_CURRENT_SOURCE_DIR}/interfaces/ptg)

if( BUILD_PARSEC )
  list(APPEND EXTRA_SOURCES
    ${CMAKE_CURRENT_SOURCE_DIR}/interfaces/interface.c
    ${CMAKE_CURRENT_SOURCE_DIR}/interfaces/ptg/ptg_construct.c
    ${CMAKE_CURRENT_SOURCE_DIR}/interfaces/ptg/ptg_generic.c
    ${CMAKE_CURRENT_SOURCE_DIR}/interfaces/ptg/ptg_print.c)

  install(FILES
    ${CMAKE_CURRENT_SOURCE_DIR}/interfaces/ptg/ptg_construct.h
    DESTINATION ${PARSEC_INSTALL_INCLUDEDIR}/parsec/interfaces/ptg/)

  include(interfaces/dtd/CMakeLists.txt)

endif( BUILD_PARSEC )

set_property(TARGET parsec
             APPEND PROPERTY
                    PUBLIC_HEADER_H interfaces/interface.h)
