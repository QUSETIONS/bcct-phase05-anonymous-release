# Expected Results Layout

The core experiment scripts use `--results_root results` by default.

## Inputs

```text
results/day0_atomized_full/
  poolA_fixed_gpu2/*.npz
  poolA_fixed_gpu3/*.npz
  poolA_fixed_gpu7/*.npz
  poolB_fixed_gpu0/*.npz
  poolB_fixed_gpu5/*.npz
  poolC_fixed_gpu1/*.npz
  poolC_fixed_gpu6/*.npz
```

Pool names are configurable by editing the constants at the top of the scripts.
The released scripts preserve the names used in the reported run to make audit
trails easier to compare.

## Required NPZ Keys

```text
rollout_id: string-like unique identifier
task_id: integer task index
success: boolean episode outcome
atom_sequence: int64 array of atom ids
```

Day0 collection and atomization may additionally use:

```text
observation_features: float array [T, D]
action_sequence: float array [T, A]
```

## Main Outputs

```text
results/E1_atom/
results/E2/
results/E3/
results/E4/
```

Important final JSON files:

```text
results/E1_atom/tilde_C_ep_summary.json
results/E1_atom/tier_decision.json
results/E2/bar_g_primary.json
results/E2/tier_decision.json
results/E3/tier_decision.json
results/E3/fixed_family_oracle_proxy/oracle_proxy_summary.json
results/E3/global_cap_upgrade/global_cap_upgrade_summary.json
results/E4/tier_decision.json
```

