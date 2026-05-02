# E3E Global-Cap Upgrade Attempt

Date: 2026-04-25

## Goal

E3E tests whether the current E3 hard-cap story is merely an artifact of the first-order Markov grammar family. It challenges the order-1 Grammar-LLR proxy with richer class-conditional n-gram density families and simple cross-order score ensembles.

This is an empirical global-cap upgrade attempt, not a formal model-free proof of the true global hard cap.

## Reproducibility

- Script: `remote/run_E3E_global_cap_upgrade.py`
- Result path: `results/E3/global_cap_upgrade/global_cap_upgrade_summary.json`
- Train: Pool B nested per-task quotas
- Eval: locked Pool A
- Families: additive-smoothed class-conditional n-gram density models
- Orders: 1, 2, 3
- Seeds: 41, 42, 43, 44, 45

## Main Nmax Results

| Family | AUROC | 95% CI | Task-Residualized AUROC |
|---|---:|---:|---:|
| order-1 n-gram / Markov | 0.987455 | [0.980000, 0.993834] | 0.959645 |
| order-2 n-gram | 0.978454 | [0.969720, 0.985861] | 0.946359 |
| order-3 n-gram | 0.969234 | [0.959149, 0.977922] | 0.927083 |

Best family remains order-1.

`best_minus_order1_auc = 0.0`

## Cross-Order Ensemble Challenge

| Ensemble | AUROC | 95% CI | Task-Residualized AUROC |
|---|---:|---:|---:|
| z-mean orders 1/2/3 | 0.982932 | [0.975285, 0.990056] | 0.953669 |
| rank-mean orders 1/2/3 | 0.979757 | [0.970947, 0.986798] | 0.958285 |
| rank-mean orders 1/2 | 0.983747 | [0.976078, 0.990246] | 0.962948 |
| rank-mean orders 1/3 | 0.980236 | [0.971453, 0.986552] | 0.959289 |

No cross-order ensemble beats order-1.

## Lower-N Sweep

Order-1 continues to show the strongest lower-N to Nmax behavior:

| Order | 20/6 | 40/13 | 80/27 | 160/53 | 200/60 |
|---:|---:|---:|---:|---:|---:|
| 1 | 0.916234 | 0.963068 | 0.982156 | 0.986982 | 0.987455 |
| 2 | 0.898533 | 0.946151 | 0.970745 | 0.977977 | 0.978454 |
| 3 | 0.874531 | 0.926872 | 0.961640 | 0.968430 | 0.969234 |

## Interpretation

E3E strengthens the hard-cap/tightness story:

- Stronger local sequence density families do not exceed the order-1 proxy.
- Cross-order ensembles also do not exceed order-1.
- The best challenge result remains exactly the existing order-1 Grammar-LLR AUROC: `0.987455`.
- This reduces the concern that E3's ceiling is an arbitrary first-order-family artifact.

However, E3E still does not prove a model-free true global hard cap. It supports the safer claim:

> Across a richer n-gram density-family challenge set, no tested class-conditional sequence model or simple cross-order ensemble exceeds the first-order Markov Grammar-LLR proxy on locked Pool A, strengthening empirical evidence for fixed-observable hard-cap tightness.

Do not yet write:

> We formally prove true model-free global hard-cap tightness empirically.

## Final Verdict

This is a real upgrade over E3D. E3D supported fixed-family proxy tightness; E3E shows that several richer local density families and their ensembles fail to beat that proxy. For the paper, this is strong empirical evidence for global-cap tightness within the tested atom-sequence observable family, but it remains an empirical challenge result rather than a theorem-level proof of the unrestricted global cap.
