#!/usr/bin/env bash
# Example environment configuration for the anonymized release.

export BCCT_WORKDIR="${BCCT_WORKDIR:-$PWD}"
export BCCT_ROOT="${BCCT_ROOT:-$BCCT_WORKDIR}"

# Required only for Day0 rollout capture.
export OPENVLA_ROOT="${OPENVLA_ROOT:-$BCCT_WORKDIR/external/openvla-official}"
export BCCT_LIBERO_ROOT="${BCCT_LIBERO_ROOT:-$BCCT_WORKDIR/external/LIBERO-official}"

# Optional model/cache locations.
export HF_HOME="${HF_HOME:-$BCCT_WORKDIR/.cache/huggingface}"
export HF_ENDPOINT="${HF_ENDPOINT:-https://huggingface.co}"

