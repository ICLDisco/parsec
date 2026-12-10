#!/bin/sh
#
# Copyright (c) 2026      NVIDIA Corporation.  All rights reserved.
#
# Give every process started on a node its own GPUs, and run the command.
#
#   cuda_bind_local_rank.sh <gpus_per_rank> command [arguments]
#
# The local rank of the process (its index among the processes of the node) takes the block
# of <gpus_per_rank> GPUs that starts at local_rank * gpus_per_rank, in the list of GPUs the
# process may see. The list wraps around: with fewer GPUs than the processes need, the
# processes share them, as when nothing binds them. When the list of GPUs is not known
# (no nvidia-smi and no CUDA_VISIBLE_DEVICES) the command is run as it is.
#
# A CUDA_VISIBLE_DEVICES that is already set (a batch system, a user) is the list to pick from.

gpus_per_rank=$1
if [ $# -lt 2 ] || [ "$gpus_per_rank" -lt 1 ] 2>/dev/null || ! [ "$gpus_per_rank" -ge 1 ] 2>/dev/null; then
    echo "usage: $0 <gpus_per_rank> command [arguments]" >&2
    exit 2
fi
shift

local_rank=${OMPI_COMM_WORLD_LOCAL_RANK:-${MPI_LOCALRANKID:-${PMI_LOCAL_RANK:-${SLURM_LOCALID:-${PMIX_LOCAL_RANK:-0}}}}}

if [ -n "${CUDA_VISIBLE_DEVICES+x}" ] && [ -n "$CUDA_VISIBLE_DEVICES" ]; then
    pool=$(echo "$CUDA_VISIBLE_DEVICES" | tr ',' ' ')
else
    nb_gpus=$(nvidia-smi -L 2>/dev/null | grep -c '^GPU ')
    pool=""
    if [ "$nb_gpus" -gt 0 ] 2>/dev/null; then
        pool=$(seq 0 $((nb_gpus - 1)) | tr '\n' ' ')
    fi
fi

if [ -n "$pool" ]; then
    set -- $pool -- "$@"            # the list of GPUs, then the command
    nb_pool=0
    for entry in "$@"; do
        [ "$entry" = "--" ] && break
        nb_pool=$((nb_pool + 1))
    done
    pool_list="$*"
    pool_list=${pool_list%% -- *}
    shift $((nb_pool + 1))          # leaves the command
    visible=""
    for gpu_in_block in $(seq 0 $((gpus_per_rank - 1))); do
        position=$(( (local_rank * gpus_per_rank + gpu_in_block) % nb_pool + 1 ))
        gpu=$(echo "$pool_list" | cut -d' ' -f"$position")
        case ",$visible," in
            *",$gpu,"*) ;;          # a block never takes a GPU twice
            *) visible="${visible:+$visible,}$gpu" ;;
        esac
    done
    export CUDA_VISIBLE_DEVICES="$visible"
    echo "[cuda_bind] local rank $local_rank: CUDA_VISIBLE_DEVICES=$visible ($nb_pool GPUs on the node)" >&2
fi

exec "$@"
