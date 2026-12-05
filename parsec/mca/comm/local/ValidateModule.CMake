#
# Copyright (c) 2026      NVIDIA Corporation.  All rights reserved.
#

# The local backend is the communication engine of a process that is alone: it
# knows how to move data between two layouts in this process, and nothing else.
# It stands where the MPI backend cannot, so it is built only when PaRSEC itself
# was configured without MPI. In an MPI build parsec_datatype_t is an
# MPI_Datatype, which this backend does not know how to describe.
if(NOT PARSEC_HAVE_MPI)
  set(MCA_${COMPONENT}_${MODULE} ON)
  file(GLOB MCA_${COMPONENT}_${MODULE}_SOURCES ${MCA_BASE_DIR}/${COMPONENT}/${MODULE}/[^\\.]*.c)
  set(MCA_${COMPONENT}_${MODULE}_CONSTRUCTOR "${COMPONENT}_${MODULE}_static_component")
else()
  set(MCA_${COMPONENT}_${MODULE} OFF)
endif()
