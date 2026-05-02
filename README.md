# BCCT Phase 0.5: Day0 and E1-E4 Experiment Code

This repository contains the anonymized code used for the Day0 rollout pipeline
and the four core experiments E1-E4.

The code is intentionally released without model weights, raw rollouts, private
server paths, or credentials. Paths are configured through command-line
arguments and environment variables.

## Structure

```text
scripts/
  day0/
    collect_raw_rollouts_official.py       # OpenVLA/LIBERO rollout capture
    build_pool_lock.py                     # lock/summarize Pool A/B/C splits
    train_atom_sae.py                      # train/freeze atomizer
    materialize_atom_sequences.py          # add atom_sequence to rollout files
    day0_benchmark.py                      # lightweight sanity checks
    download_openvla_spatial.template.sh   # optional model download template
  experiments/
    run_E1_atom_infonce_strict.py          # E1: stable information estimate
    run_E2_a1_bridge_strict.py             # E2: A1-prime bridge test
    run_E3A_corollary4_sandwich.py         # E3.A: theorem compatibility check
    run_E3B_C_final_markov.py              # E3.B/C: grammar + detector tests
    run_E3C_exact_delong.py                # E3.C: exact correlated DeLong tests
    run_E3D_fixed_family_oracle_proxy.py   # E3.D: fixed-family proxy audit
    run_E3E_global_cap_upgrade.py          # E3.E: empirical global-cap challenge
    run_E4_plugin_consistency_markov.py    # E4: plug-in estimator consistency
docs/
  E1_E4_LATEST_SUMMARY_AND_PAPER_VERDICT_20260425.md
  E3E_global_cap_upgrade_report_20260425.md
configs/
  example_env.sh
results_schema/
  expected_layout.md
```

## Environment

Create a Python environment and install the lightweight dependencies:

```bash
pip install -r requirements.txt
```

The Day0 rollout collector additionally requires OpenVLA and LIBERO-compatible
robot simulation dependencies. Set these paths before running rollout capture:

```bash
export BCCT_WORKDIR=/path/to/workdir
export BCCT_ROOT=$BCCT_WORKDIR
export OPENVLA_ROOT=/path/to/openvla-official
export BCCT_LIBERO_ROOT=/path/to/LIBERO-official
```

## Expected Data Layout

After Day0 collection and atomization, experiments expect:

```text
results/day0_atomized_full/
  poolA_fixed_gpu*/
  poolB_fixed_gpu*/
  poolC_fixed_gpu*/
```

Each rollout file is an `.npz` containing at least:

```text
rollout_id
task_id
success
atom_sequence
```

Some Day0 scripts also use:

```text
observation_features
action_sequence
```

## Minimal Reproduction Order

```bash
python scripts/day0/build_pool_lock.py --results_root results
python scripts/day0/train_atom_sae.py --results_root results
python scripts/day0/materialize_atom_sequences.py --results_root results

python scripts/experiments/run_E1_atom_infonce_strict.py --results_root results
python scripts/experiments/run_E2_a1_bridge_strict.py --results_root results
python scripts/experiments/run_E4_plugin_consistency_markov.py --results_root results
python scripts/experiments/run_E3A_corollary4_sandwich.py --results_root results
python scripts/experiments/run_E3B_C_final_markov.py --results_root results
python scripts/experiments/run_E3C_exact_delong.py --results_root results
python scripts/experiments/run_E3D_fixed_family_oracle_proxy.py --results_root results
python scripts/experiments/run_E3E_global_cap_upgrade.py --results_root results
```

E4 should be run before E3B/E3D because it exports the fixed Markov grammar
checkpoints consumed by the E3 grammar audits.

## Claim Boundary

The released code supports the scoped experimental claim:

> On atomized VLA rollout trajectories, the proposed information/grammar
> framework yields stable information estimates, supports the aggregate
> A1-prime bridge assumption, produces a strong runtime-prefix failure
> diagnostic, and shows plug-in estimator consistency inside a fixed Markov
> atom grammar family.

E3E is an empirical global-cap challenge: richer n-gram density families and
simple cross-order ensembles did not beat the order-1 Grammar-LLR proxy in our
run. This strengthens the cap/tightness evidence, but it is not a formal
model-free proof of unrestricted true global hard-cap tightness.

