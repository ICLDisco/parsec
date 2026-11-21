#
# Copyright (c) 2026      NVIDIA Corporation.  All rights reserved.
#

if(TARGET lz)
  # Standalone check of the Level Zero + SYCL interplay, independent of the
  # PaRSEC runtime. It exits with 10 (skip) when there is no device to test.
  parsec_addtest_cmd(subsystem/level_zero:gpu ${SHM_TEST_CMD_LIST} ${CTEST_LEVEL_ZERO_LAUNCHER_OPTIONS} subsystem/level_zero/lz)
endif(TARGET lz)
