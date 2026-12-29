#
# Copyright (c) 2026      NVIDIA Corporation.  All rights reserved.
#

include(ParsecCompilePTG)

# two JDFs implement the interfaces FILL and AXPY, with one kernel per interface
parsec_addtest_executable(C interface SOURCES main.c)
target_link_libraries(interface PRIVATE tests_runtime_common)
target_ptg_interfaces(interface PRIVATE "fill.jdfi" "axpy.jdfi")
target_ptg_sources(interface PRIVATE "iface_a.jdf" "iface_b.jdf")
