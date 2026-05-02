# BCCT Phase 0.5 E1-E4 Latest Summary and Paper Verdict

Date: 2026-04-25

## Package Contents

This package is the latest E1-E4 evidence bundle after the E3D fixed-family proxy check.

- Results root: `results/`
- Reproduction scripts: `remote_scripts/`
- Final audits:
  - `E1_E4_full_rigor_audit_20260425.md`
  - `E3_E4_bug_theory_alignment_audit_20260425.md`
  - `E3_FIPER_grammar_scale_audit_20260425.md`
  - `E3_final_alignment_audit_20260425.md`
  - `E3_deep_final_audit_20260425.md`
  - `E3_hard_cap_tightness_diagnosis_20260425.md`
  - `FINAL_architecture_alignment_audit_20260425.md`
  - `E3D_fixed_family_proxy_final_check_20260425.md`

## E1: Stable Estimation of Information C

Verdict: Pass / Tier A.

- Quantity: `tilde_C_ep_atom`
- Estimate: `3.2700292610201998 bits/episode`
- 95% CI: `[3.2568193137470645, 3.2832392082933355]`
- Upper bound: `3.321928094887362 bits/episode`
- Spread: `0.03903951784595838 bits`
- Null baseline passed.

Interpretation: E1 supports that the atom-level information proxy can be stably estimated under the current Day0 atomization pipeline.

## E2: A1-prime Bridge Assumption

Verdict: Pass / Tier A for aggregate bridge claim.

- Primary metric: `bar_g = task_uniform_P_ident - task_uniform_P_succ`
- Value: `0.19633333333333325`
- 95% CI: `[0.18300000000000016, 0.21066666666666656]`
- Null baseline passed.

Important caveat: task-wise rank alignment is not supported, but this is a low-power secondary diagnostic because `P_ident` is near ceiling across tasks. The safe claim is aggregate bridge support, not task-rank ordering.

## E3: Main Theorem / Detector Ceiling

Verdict: Usable, but only with the corrected fixed-family proxy framing.

### Core detector results

- Grammar-LLR AUROC: `0.9874549469866997`
- FAIL-Detect AUROC: `0.8008490972813409`
- FIPER validation-oriented AUROC: `0.6317209836482438`
- v7-Ricci AUROC: `0.696939711881834`

The FIPER issue is not a fatal bug. Its raw direction is anti-correlated on this benchmark, so the validation-oriented version selects sign on Pool C and evaluates once on Pool A.

### E3D fixed-family proxy evidence

Full horizon:

- Grammar AUROC: `0.9874549469866997`
- 95% CI: `[0.9796907995113269, 0.9939559171466793]`
- Length-only AUROC: `0.9997913188647747`
- Task-residualized Grammar AUROC: `0.9596450762308041`

Prefix runtime evidence:

| Prefix t | Grammar AUROC | Prefix Length AUROC | Task-Residualized AUROC |
|---:|---:|---:|---:|
| 5 | 0.775854 | 0.500000 | 0.768279 |
| 10 | 0.827432 | 0.500000 | 0.816848 |
| 25 | 0.868346 | 0.500000 | 0.849376 |
| 50 | 0.909001 | 0.500000 | 0.887496 |
| 75 | 0.939556 | 0.517529 | 0.921121 |
| 100 | 0.958700 | 0.682387 | 0.935644 |
| 150 | 0.975537 | 0.981427 | 0.947557 |
| 220 | 0.987455 | 0.999791 | 0.959645 |

Lower-N to Nmax convergence:

| Success/Task | Failure/Task | Training Examples | Mean AUROC | Gap to Nmax |
|---:|---:|---:|---:|---:|
| 20 | 6 | 260 | 0.871410 | 0.115896 |
| 40 | 13 | 530 | 0.928351 | 0.058956 |
| 80 | 27 | 1070 | 0.965618 | 0.021688 |
| 160 | 53 | 2130 | 0.985450 | 0.001856 |
| 200 | 60 | 2600 | 0.987307 | 0.000000 |

Interpretation: E3 strongly supports a fixed first-order Markov atom-grammar oracle-proxy story. It does not prove a model-free global detector hard cap is tight. The strongest clean evidence is the early prefix regime, where prefix length is exactly uninformative while Grammar-LLR is already predictive.

## E4: Estimator Consistency

Verdict: Pass / Tier A.

- MAE curve: `[0.6742189701755039, 0.5518728495751911, 0.3786265692392786, 0.11922261337452025, 0.0]`
- RMSE curve: `[0.85496525361644, 0.7120812975984886, 0.5411017138947262, 0.23748275255590068, 0.0]`
- Ratio `MAE_160 / MAE_20`: `0.1768307013721162`
- Monotone decreasing: `true`
- Unit: `bits/step`

Interpretation: E4 supports plug-in estimator convergence inside the fixed Markov atom grammar family.

## Does the Paper Hold?

Short answer: yes, but as a scoped experimental paper, not as an unrestricted universal theorem paper.

The currently supportable central claim is:

> On real VLA-derived Day0 atom sequences, the proposed information/grammar framework yields stable information estimates, supports the aggregate A1-prime bridge assumption, produces a strong fixed-family runtime-prefix failure diagnostic, and shows plug-in estimator consistency in a first-order Markov atom grammar family.

The claim that should not be made yet:

> The true model-free global detector hard cap is proven tight.

Why the scoped version is solid:

- E1 is stable and near the task-information upper bound.
- E2 gives a positive aggregate bridge gap with a tight CI.
- E3 is now backed by prefix controls and lower-N convergence, reducing the two main code/design concerns.
- E4 shows clean monotone convergence of the estimator.

Remaining paper risks:

- The atomizer/SAE is built before downstream experiments on the Day0 corpus, so representation-learning heldout claims must be worded carefully.
- E3 full-horizon performance is length/termination-confounded; use prefix evidence for the cleaner runtime claim.
- E3 hard-cap language must be fixed-family proxy language unless additional independent oracle families are added.
- E2 task-wise rank alignment is uninformative; do not overclaim per-task ordering.

Final verdict: the paper is alive and substantially stronger after the E3D revision. It can support a credible NeurIPS-style experimental section if written with the scoped fixed-family language above.
