#
# Copyright (c) 2026      NVIDIA Corporation.  All rights reserved.
#

# The access patterns count.py measures, run small to keep them working
foreach(pattern chain pipe fan convert dtd-chain dtd-fan)
  parsec_addtest_cmd(runtime/data_overhead:${pattern} ${SHM_TEST_CMD_LIST}
                     runtime/data_overhead/data_overhead ${pattern} 100)
endforeach()
