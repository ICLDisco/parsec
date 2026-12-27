#
# Copyright (c) 2026      The University of Tennessee and The University
#                         of Tennessee Research Foundation.  All rights
#                         reserved.
#

# The task counts it checks in a task body are those of one rank
parsec_addtest_cmd(dsl/ptg/local_indices ${SHM_TEST_CMD_LIST} dsl/ptg/local-indices/local_indices)
# The execution space of its task classes is made of local-indexed
# definitions, walked as PTG walks it when the taskpool is merged (the test
# hands its whole command line to parsec_init(), hence no "--")
parsec_addtest_cmd(dsl/ptg/local_indices:auto_merge ${SHM_TEST_CMD_LIST} dsl/ptg/local-indices/local_indices --mca runtime_auto_merge 1)
