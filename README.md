# KD & Robustness to Sub-sampling — Medical Point Clouds

Point clouds applied to **medical imaging** with a focus on **Knowledge Distillation (KD)**.
Assigned subject: **Robustness to sub-sampling (classification)**.

> **Status: complete.** Data pipeline, teacher/student baselines, six distillation variants
> with an augmentation-only control, a robust teacher, a cross-modal (3D CNN → PointNet)
> teacher, an independent replication with a patient-level bootstrap, and an improved
> student recipe chosen on validation.
>
> **Verdict.**
> 1. **Robustness comes from the data, not from the teacher.** Training on sub-sampled clouds
>    (+0.04 → +0.08 AUC vs scratch) and normalising every cloud the same way (+0.06 → +0.10)
>    are the large effects.
> 2. **A PointNet teacher adds nothing** (`kd_robust − aug ≈ 0`): the original H1 is refuted.
> 3. **A 3D CNN teacher adds a little**, and only with the improved recipe does it also
>    *slow the degradation*: +0.011 AUC at 1024 pts → +0.024 at 16 pts (5/5 seeds), AUC drop
>    1024 → 16 pts of 0.104 instead of 0.117 (p = .02).
>
> Best 54k-parameter point-cloud student: **AUC 0.886 at 1024 pts, 0.782 at 16 pts** (was
> 0.79 / 0.65). [`explain.md`](explain.md) is the plain-language walkthrough; the notebook is
> the narrated (French) version.

## Research question & hypothesis

**RQ.** Does knowledge distillation from a teacher trained on *dense* point clouds make a
lightweight student **more robust to point sub-sampling at inference** for lung-nodule
classification?

**H1.** A *distilled* student degrades more gracefully as test points are removed than the
same student trained from scratch (cross-entropy only).

## Data — why NoduleMNIST3D

**NoduleMNIST3D** (MedMNIST v2): 28³ CT nodule volumes, binary (benign/malignant),
1158/165/310 train/val/test. Chosen because it is **medical & public**, **lightweight**
(laptop-GPU budget), **naturally convertible to point clouds** (intensity-weighted voxel
sampling → `(x,y,z,intensity)` points), and **ideal for sub-sampling** experiments (build a
dense 1024-point cloud, then drop points at test). Class imbalance ~21–25 % positive → we
report **ROC-AUC** and **balanced accuracy** (raw accuracy is misleading) and use
inverse-frequency class weights.

## Architectures — why PointNet

Vanilla **PointNet** (shared MLP + global max-pool, no T-Net) for both teacher and student:
canonical, permutation-invariant, and its single global max-pool makes robustness to
sub-sampling easy to reason about; light enough to train teacher + student + KD variants on a
laptop GPU. **Teacher**: emb 1024 (~0.8M params). **Student**: emb 256 (~54k params) — the
model we want to make robust.

## Protocol

1. Build a **dense 1024-point** cloud per nodule (intensity-weighted voxel sampling, coords
   centred + scaled to the unit ball).
2. Train (light jitter augmentation; some variants also sub-sample during training, see below).
3. **Robustness curve**: evaluate the *same* model while keeping a random subset of
   N ∈ {1024, 512, 256, 128, 64, 32, 16} points, averaged over 5 random sub-samples per N.
4. **5 seeds** per variant; mean ± std, 95 % bootstrap CI, **paired** comparisons per seed
   (seed *s* of a student distils from the teacher of seed *s*).

<p align="center">
  <img src="presentation/assets/pointcloud_subsampling.png" alt="Same nodule point cloud sub-sampled from 1024 down to 16 points" width="100%">
</p>
<p align="center"><em>Same nodule, sub-sampled from dense (1024 pts) to very sparse (16 pts).</em></p>

## Variants (`src/kd.py`)

| variant | teacher | student input during training | loss |
|---|---|---|---|
| `scratch` | – | dense | CE |
| `aug` (**control**) | – | random sub-sample (16–1024, log-uniform) | CE |
| `kd` (Hinton) | dense PointNet, frozen | dense | α·CE + (1−α)·T²·KL |
| `kd_robust` | dense PointNet, sees the **dense** cloud | random sub-sample | α·CE + (1−α)·T²·KL |
| `kd_robust_feat` | as above | random sub-sample | + feature alignment on `g` |
| `kd_robust_rt` | **robust** PointNet (trained as `aug`) | random sub-sample | α·CE + (1−α)·T²·KL |

`aug` sees exactly the same inputs as `kd_robust` without a teacher, so
**`kd_robust − aug` isolates the teacher's contribution**. T = 2, α = 0.7 were chosen on the
validation set (9-point grid, all within 0.83–0.85 val AUC).

## Results (test ROC-AUC, mean over 5 seeds)

| # points | teacher (0.8M) | scratch | **aug** | kd | **kd_robust** | kd_robust_feat | kd_robust_rt |
|---:|:-:|:-:|:-:|:-:|:-:|:-:|:-:|
| 1024 | 0.765 | 0.763 | 0.791 | 0.779 | 0.793 | 0.796 | 0.794 |
| 512 | 0.762 | 0.758 | 0.796 | 0.779 | 0.795 | 0.798 | 0.794 |
| 256 | 0.748 | 0.746 | 0.798 | 0.765 | 0.795 | 0.797 | 0.793 |
| 128 | 0.720 | 0.714 | 0.779 | 0.739 | 0.778 | 0.779 | 0.775 |
| 64 | 0.668 | 0.660 | 0.743 | 0.673 | 0.740 | 0.744 | 0.739 |
| 32 | 0.671 | 0.654 | 0.726 | 0.666 | 0.726 | 0.722 | 0.731 |
| 16 | 0.605 | 0.585 | 0.648 | 0.582 | 0.643 | 0.648 | 0.652 |

Seed std is ≈ 0.01–0.03 everywhere (full tables with CIs in `results_*.json`).

<p align="center">
  <img src="robustness_curves_kd.png" alt="Robustness curves of all KD variants vs baselines, 5 seeds" width="100%">
</p>

**Paired AUC differences** (mean over seeds, t-test p, seeds won out of 5):

| comparison | 1024 pts | 128 pts | 64 pts | 16 pts |
|---|:-:|:-:|:-:|:-:|
| kd_robust − scratch | +0.030 (p=.01, 5/5) | +0.064 (p<.01, 5/5) | +0.080 (p<.01, 5/5) | +0.059 (p<.01, 5/5) |
| aug − scratch | +0.028 (p=.07, 4/5) | +0.065 (p<.01, 5/5) | +0.082 (p<.01, 5/5) | +0.063 (p=.01, 5/5) |
| **kd_robust − aug** | **+0.002 (p=.87)** | **−0.000 (p=.90)** | **−0.003 (p=.69)** | **−0.004 (p=.75)** |
| kd_robust_rt − aug | +0.003 (p=.77) | −0.003 (p=.51) | −0.003 (p=.45) | +0.004 (p=.72) |
| teacher_aug − student_aug | −0.009 (p=.38) | −0.005 (p=.60) | −0.015 (p=.08, 0/5) | −0.002 (p=.87) |

## Critical analysis

- **H1 is refuted.** `kd_robust` beats `scratch` by +0.03 → +0.08 AUC on 5/5 seeds — but the
  teacher-free `aug` control does exactly the same (`kd_robust − aug` ≈ 0 at every density).
  The gain is the **sub-sampling augmentation**, not distillation. Hinton KD on dense clouds
  and feature KD add nothing measurable either.
- **A robust teacher does not rescue it.** A 0.8M teacher trained on sub-sampled clouds is
  itself no better than the 54k `aug` student (0/5 seeds at 64 pts), so it has nothing to
  transfer; leaning on it harder (α = 0.3) makes the student *worse* at 16 pts (p = .02).
- **Why:** KD can only transfer what the teacher knows *beyond* the student. On 1158 nodules,
  extra PointNet capacity buys nothing — the teacher overfits rather than learning more. The
  cross-modal experiment below tests this explanation directly.
- **The first-half "surprise" was noise.** With 1 seed the student beat the teacher at
  1024 pts (0.810 vs 0.791); over 5 seeds they are equal (0.770 ± 0.028 vs 0.765 ± 0.008).
- **Side findings.** Sub-sampling regularises (`aug` is better even at 1024 pts). And the
  decision threshold is density-dependent: AUC survives sparsity, but dense-trained models
  predict "benign" for everyone at ≤ 64 pts (balanced accuracy 0.50) while sub-sampling-trained
  ones under-call at 1024 pts — a deployed model needs a per-density calibrated threshold.

## Cross-modal KD: a teacher that knows more (`run_crossmodal.py`)

If KD failed because the teacher knew nothing extra, a teacher that *does* should change the
outcome. The 28³ voxel grid keeps what the clouds lose (absolute nodule size — erased by the
unit-ball scaling — and the full intensity field), so we train a small **3D CNN** on it
(`src/cnn3d.py`, 3 conv blocks, ~0.2M params, flip/rot90 augmentation) and distil it into the
**same** 54k PointNet student. The teacher sees the volume, the student only points.
T = 2, α = 0.5 picked on validation; 5 seeds; `aug` retrained in the same run as the control.

**Teacher (voxels): test AUC 0.929 ± 0.012** — far above any point-cloud model (≈ 0.79).

| # points | aug (control) | kd_cm (dense input) | **kd_robust_cm** | kd_robust_cm_feat |
|---:|:-:|:-:|:-:|:-:|
| 1024 | 0.779 | 0.802 | 0.818 | **0.830** |
| 256 | 0.782 | 0.782 | 0.823 | **0.832** |
| 128 | 0.765 | 0.744 | 0.805 | **0.811** |
| 64 | 0.733 | 0.685 | 0.775 | **0.784** |
| 32 | 0.725 | 0.661 | **0.752** | 0.750 |
| 16 | 0.638 | 0.587 | **0.660** | 0.656 |

| paired AUC diff vs aug | 1024 | 128 | 64 | 32 | 16 |
|---|:-:|:-:|:-:|:-:|:-:|
| **kd_robust_cm** | +0.039 (5/5) | +0.041 (5/5) | +0.042 (5/5) | +0.026 (5/5) | +0.023 (5/5, p=.02) |
| kd_robust_cm_feat | +0.051 (5/5) | +0.046 (5/5) | +0.051 (5/5) | +0.025 (5/5) | +0.019 (5/5) |
| kd_cm | +0.023 (4/5) | −0.021 (0/5) | −0.048 (1/5) | −0.064 (0/5) | −0.051 (0/5) |

(t-test p ≤ .01 for both robust rows except where stated; kd_cm: p = .09 at 1024, .13 at 128,
≤ .02 below. Feature KD over logit KD: +0.012 at 1024 pts, p = .07, n.s. below.)

<p align="center">
  <img src="robustness_curves_crossmodal.png" alt="Cross-modal KD robustness curves" width="80%">
</p>

- **The teacher now helps, but mostly at full density.** Robust KD beats the teacher-free
  control at every density here. It lifts the whole curve without flattening it: the AUC drop
  from 1024 to 16 pts is 0.158 vs 0.142 for `aug` (p = .04). **This gain did not fully
  replicate** (next section).
- **Both ingredients are needed.** Distilling the same teacher on dense clouds (`kd_cm`) helps
  at 1024 pts but makes the student *more* fragile below 128 pts — it learns to rely on dense
  evidence. Sub-sampling gives the robustness; the teacher gives the accuracy on top.
- **The gap narrows with sparsity** (+0.04 → +0.02 at ≤ 32 pts): with 16 points there is
  little left from which to reproduce the teacher's judgement.
- **Caveat.** `aug` here scores 0.779 at 1024 pts vs 0.791 in `run_kd.py` (same code, GPU
  non-determinism / library versions; within one seed-std). All comparisons above are paired
  within the same run.

## Verification: replication, patients, coordinates, threshold (`run_checks.py`)

An independent 5-seed re-run of the cross-modal recipe, plus four checks the earlier scripts did
not make. All probabilities are stored, so every comparison also gets a **95 % bootstrap CI over
the 310 test nodules**. The seed t-tests above only cover training randomness: every seed uses
the same test patients.

**Coordinates.** MedMNIST crops every nodule into the same 28 mm cube (1 mm voxels), and the
voxels above the 0.1 intensity threshold reach the cube's edges in practically every case. The
unit-ball scaling therefore barely changes the size (the scale factor varies by ±15 %). What it
removes is the **position relative to the cube centre, where the nodule sits**, because each
cloud is recentred on its own mean. `normalize="fixed"` in `src/data.py` applies the same
transform to every cloud (cube centre → 0, corner → norm 1), with the same sampled voxels.

| # points | scratch | aug | kd_robust_cm | **aug, fixed** | **kd_robust_cm, fixed** |
|---:|:-:|:-:|:-:|:-:|:-:|
| 1024 | 0.761 | 0.797 | 0.811 | 0.867 | **0.884** |
| 256 | 0.739 | 0.801 | 0.813 | 0.862 | **0.877** |
| 64 | 0.662 | 0.745 | 0.759 | 0.816 | **0.834** |
| 32 | 0.660 | 0.727 | 0.732 | 0.809 | **0.818** |
| 16 | 0.593 | 0.653 | 0.659 | 0.750 | **0.761** |

(3D CNN teacher: 0.934 ± 0.004.)

| paired AUC diff [95 % CI over patients] | 1024 | 64 | 16 |
|---|:-:|:-:|:-:|
| aug − scratch | +0.036 [+.007, +.067] 5/5 | +0.083 [+.053, +.114] 5/5 | +0.060 [+.028, +.094] 5/5 |
| kd_robust_cm − aug (replication) | +0.015 [−.000, +.029] 4/5 | +0.014 [−.005, +.032] 3/5 | +0.007 [−.015, +.029] 2/5 |
| aug fixed − aug | +0.070 [+.037, +.101] 5/5 | +0.071 [+.042, +.100] 5/5 | +0.097 [+.059, +.131] 5/5 |
| kd fixed − aug fixed | +0.017 [+.006, +.030] 5/5 | +0.018 [+.007, +.030] 4/5 | +0.012 [+.000, +.023] 4/5 |

- **Sub-sampling augmentation holds** against patient resampling, and reduces the AUC drop to
  64 pts (0.052 vs 0.100, p = .03).
- **The cross-modal gain shrinks on replication:** +0.039 → +0.015 at 1024 pts, +0.023 → +0.007
  at 16 pts, and the patient CIs include 0. Across our three runs of the same recipe, the gain at
  1024 pts is +0.015 to +0.039, and at 16 pts it is −0.014 to +0.023.
- **The fixed normalisation is the largest effect of the study.** It closes half of the gap to the
  voxel teacher, and the teacher still adds about +0.017 on top of it. It lifts the curve but does not
  flatten it here (drop 1024 → 16 pts: 0.123 vs 0.117).
- **Threshold.** At the default 0.5 threshold, `aug` has a balanced accuracy of 0.52 at 1024 pts.
  With a threshold picked on validation for each density, it reaches 0.73 at 1024 pts and 0.61 at
  16 pts, and `kd fixed` reaches 0.81 / 0.69. A deployed model needs one threshold per density.

## Improved student recipe (`run_improve.py`)

A greedy search on **validation only** (mean AUC over all densities, 5 seeds). Each change was
kept only if it raised the score. The test set was used once, at the end.

| change (cumulative) | val AUC | kept |
|---|:-:|:-:|
| recipe of `run_crossmodal.py` | 0.814 | – |
| + fixed normalisation | 0.871 | ✓ |
| + new 1024-point draw of the volume at every step (16 draws per nodule) | 0.877 | ✓ |
| + flips / 90° rotations, teacher logits for the same view | 0.863 | ✗ |
| + max + mean pooling (embedding 128, same size) | 0.875 | ✗ |
| + teacher = mean of the 5 CNN teachers | 0.875 | ✗ |
| + 100 epochs instead of 40 | 0.878 | ✓ |

Seed std on validation is ≈ 0.005–0.01, so only the first step is clearly above noise.

| # points | aug | kd_robust_cm | **aug, improved** | **kd_robust_cm, improved** |
|---:|:-:|:-:|:-:|:-:|
| 1024 | 0.794 | 0.818 | 0.875 | **0.886** |
| 256 | 0.795 | 0.821 | 0.864 | **0.879** |
| 64 | 0.764 | 0.782 | 0.824 | **0.847** |
| 32 | 0.703 | 0.717 | 0.787 | **0.814** |
| 16 | 0.656 | 0.642 | 0.758 | **0.782** |

All four students have 54,146 parameters and see only points at test time.

- **KD minus control, improved recipe:** +0.011 at 1024 pts (CI [−.003, +.026], p = .09), then
  +0.018, +0.023, +0.027, +0.024 at 128, 64, 32, 16 pts. Below 1024 pts, the gain is positive on
  5/5 seeds and the patient CIs exclude 0 (p ≤ .001 from 128 down).
- **The teacher now slows the degradation.** The AUC drop from 1024 to 16 pts is 0.104 instead of
  0.117 (p = .02, 5/5 seeds), and to 32 pts it is 0.072 instead of 0.088 (p = .02, 5/5). With
  the old recipe in the same run, the opposite holds: KD helps at 1024 pts (+0.024) but loses at
  16 pts (−0.014, 1/5).
- **Refined H1, final wording:** *distillation from a teacher with information the student lacks
  makes a sub-sampling-trained point-cloud student degrade more gracefully, by about 0.01–0.02
  AUC, once the student's input keeps that information reachable (fixed coordinates, varied
  draws).* The effect is small, comes from 5 seeds of a single recipe chosen on validation, and
  is the last of several tests. Treat it as supported, not established.

**Limits.** 310 test nodules (64 malignant): effects below ~0.01 AUC are out of reach. MedMNIST
splits by nodule; we could not check that no patient is in two splits. Several tests were run
without multiple-comparison correction. Only random point removal is tested. The 3D CNN teacher
(0.93) beats the published MedMNIST v2 baselines (0.84–0.91), which we have not explained. One
cue: the dataset drops the ambiguous malignancy-3 nodules.

## Reproduce

```bash
uv venv .venv && uv pip install --python .venv/bin/python -r requirements.txt   # + a CUDA torch
python prepare_data.py          # rebuilds data/processed_clouds.npz bit-for-bit (seed 0, unit-ball coords)
python run_half.py              # first half: 1 seed, teacher + student, results.json
python run_seeds.py             # baselines on 5 seeds         -> results_seeds.json
python run_kd.py                # (T, α) sweep + 5 variants × 5 seeds -> results_kd.json
python run_robust_teacher.py    # robust teacher + distilled students -> results_robust_teacher.json
python run_crossmodal.py        # 3D CNN teacher + cross-modal students -> results_crossmodal.json
python run_checks.py            # replication, patient bootstrap, fixed coords, thresholds -> results_checks.json
python run_improve.py           # validation search for a better student recipe -> results_improve.json
```

Each script also writes its `robustness_curves*.png`. Per-seed checkpoints
(`models/*_s{0..4}.pt`) are regenerated, not versioned.

**Files.** `src/data.py` (volumes → clouds + sub-sampling), `src/models.py` (scalable
PointNet), `src/cnn3d.py` (voxel teacher), `src/engine.py` (train/eval, robustness curves,
bootstrap CI), `src/kd.py` (all KD variants + the `aug` control, incl. cross-modal), `run_checks.py` / `run_improve.py` (verification and improved recipe), `notebooks/01_pointclouds_robustness.ipynb` (narrated, FR),
`presentation/` (deck + assets).
