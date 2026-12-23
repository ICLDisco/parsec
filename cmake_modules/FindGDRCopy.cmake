# - Find GDRCopy (https://github.com/NVIDIA/gdrcopy)
# The search can be directed with GDRCOPY_ROOT (CMake or environment variable).
# The library should match the gdrdrv driver of the compute nodes: a mismatch
# can let buffers be pinned but not mapped (GDRCopy is then not used).
# This module defines
#  GDRCOPY_FOUND, if false, do not try to use GDRCopy.
#  GDRCOPY_INCLUDE_DIR, where to find gdrapi.h.
#  GDRCOPY_LIBRARY, the gdrapi library.

find_path(GDRCOPY_INCLUDE_DIR gdrapi.h
          HINTS ${GDRCOPY_ROOT} ENV GDRCOPY_ROOT
          PATH_SUFFIXES include)
find_library(GDRCOPY_LIBRARY NAMES gdrapi
             HINTS ${GDRCOPY_ROOT} ENV GDRCOPY_ROOT
             PATH_SUFFIXES lib64 lib)

include(FindPackageHandleStandardArgs)
find_package_handle_standard_args(GDRCopy
  REQUIRED_VARS GDRCOPY_LIBRARY GDRCOPY_INCLUDE_DIR)

mark_as_advanced(GDRCOPY_INCLUDE_DIR GDRCOPY_LIBRARY)
