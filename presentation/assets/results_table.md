# Results — test ROC-AUC vs number of points at inference

## Final: 5 seeds (mean; seed std ≈ 0.01–0.03) — `results_kd.json`, `results_robust_teacher.json`

| # points | teacher | teacher_aug | scratch | **aug** | kd | **kd_robust** | kd_robust_feat | kd_robust_rt |
|---:|:-:|:-:|:-:|:-:|:-:|:-:|:-:|:-:|
| 1024 | 0.765 | 0.783 | 0.763 | 0.791 | 0.779 | 0.793 | 0.796 | 0.794 |
| 512 | 0.762 | 0.788 | 0.758 | 0.796 | 0.779 | 0.795 | 0.798 | 0.794 |
| 256 | 0.748 | 0.793 | 0.746 | 0.798 | 0.765 | 0.795 | 0.797 | 0.793 |
| 128 | 0.720 | 0.774 | 0.714 | 0.779 | 0.739 | 0.778 | 0.779 | 0.775 |
| 64 | 0.668 | 0.728 | 0.660 | 0.743 | 0.673 | 0.740 | 0.744 | 0.739 |
| 32 | 0.671 | 0.709 | 0.654 | 0.726 | 0.666 | 0.726 | 0.722 | 0.731 |
| 16 | 0.605 | 0.646 | 0.585 | 0.648 | 0.582 | 0.643 | 0.648 | 0.652 |

Paired differences (mean over seeds): kd_robust − scratch +0.03 → +0.08 (5/5, p ≤ 0.01);
**kd_robust − aug ≈ 0** (|Δ| ≤ 0.004, p ≥ 0.69); kd_robust_rt − aug ≈ 0 (p ≥ 0.45);
teacher_aug − aug ≤ 0 (0/5 seeds at 64 pts).

## Cross-modal KD: 3D CNN teacher on voxels — `results_crossmodal.json`

Teacher CNN 3D (voxel grid, no sub-sampling): **AUC 0.929 ± 0.012**.

| # points | aug (same run) | kd_cm (dense) | **kd_robust_cm** | kd_robust_cm_feat |
|---:|:-:|:-:|:-:|:-:|
| 1024 | 0.779 | 0.802 | 0.818 | 0.830 |
| 512 | 0.780 | 0.793 | 0.822 | 0.832 |
| 256 | 0.782 | 0.782 | 0.823 | 0.832 |
| 128 | 0.765 | 0.744 | 0.805 | 0.811 |
| 64 | 0.733 | 0.685 | 0.775 | 0.784 |
| 32 | 0.725 | 0.661 | 0.752 | 0.750 |
| 16 | 0.638 | 0.587 | 0.660 | 0.656 |

kd_robust_cm − aug: +0.039 / +0.042 / +0.041 / +0.041 / +0.042 / +0.026 / +0.023
(1024 → 16 pts), 5/5 seeds each, p ≤ 0.02. kd_cm − aug: +0.023 at 1024, −0.048 at 64,
−0.051 at 16.

## Verification: independent re-run, 5 seeds — `results_checks.json`

3D CNN teacher: 0.934 ± 0.004. "fixed" = same coordinate normalisation for every cloud.

| # points | scratch | aug | kd_robust_cm | aug, fixed | kd_robust_cm, fixed |
|---:|:-:|:-:|:-:|:-:|:-:|
| 1024 | 0.761 | 0.797 | 0.811 | 0.867 | 0.884 |
| 512 | 0.754 | 0.800 | 0.815 | 0.867 | 0.886 |
| 256 | 0.739 | 0.801 | 0.813 | 0.862 | 0.877 |
| 128 | 0.718 | 0.783 | 0.795 | 0.849 | 0.866 |
| 64 | 0.662 | 0.745 | 0.759 | 0.816 | 0.834 |
| 32 | 0.660 | 0.727 | 0.732 | 0.809 | 0.818 |
| 16 | 0.593 | 0.653 | 0.659 | 0.750 | 0.761 |

kd_robust_cm − aug (replication): +0.015 at 1024 pts (4/5, patient CI [−0.000, +0.029]),
+0.007 at 16 pts (2/5). aug fixed − aug: +0.061 → +0.097, 5/5. kd fixed − aug fixed:
+0.017 at 1024 pts (5/5, CI [+0.006, +0.030]). Balanced accuracy of aug at 1024 pts:
0.52 at threshold 0.5, 0.73 with a per-density threshold chosen on validation.

## Improved recipe, chosen on validation — `results_improve.json`

Kept: fixed normalisation, a new 1024-point draw at each step, 100 epochs. Rejected: flips /
rotations, max + mean pooling, ensemble of the 5 teachers. All students: 54,146 parameters.

| # points | aug | kd_robust_cm | aug, improved | kd_robust_cm, improved |
|---:|:-:|:-:|:-:|:-:|
| 1024 | 0.794 | 0.818 | 0.875 | 0.886 |
| 512 | 0.795 | 0.820 | 0.870 | 0.883 |
| 256 | 0.795 | 0.821 | 0.864 | 0.879 |
| 128 | 0.786 | 0.810 | 0.848 | 0.866 |
| 64 | 0.764 | 0.782 | 0.824 | 0.847 |
| 32 | 0.703 | 0.717 | 0.787 | 0.814 |
| 16 | 0.656 | 0.642 | 0.758 | 0.782 |

kd improved − aug improved: +0.011 (n.s.) at 1024 pts, +0.023 at 64, +0.027 at 32, +0.024 at
16 (5/5, patient CI > 0). AUC drop 1024 → 16 pts: 0.104 vs 0.117 (p = 0.02, 5/5).

## First half: single seed (historical — not confirmed over 5 seeds) — `results.json`

| # points | Teacher (0.8M) | Student scratch (54k) |
|---:|:-:|:-:|
| 1024 | 0.791 | 0.810 |
| 512 | 0.776 | 0.785 |
| 256 | 0.773 | 0.779 |
| 128 | 0.726 | 0.731 |
| 64 | 0.708 | 0.677 |
| 32 | 0.667 | 0.616 |
| 16 | 0.572 | 0.568 |

Accuracy is misleading here (~1:4 class imbalance): read ROC-AUC and balanced accuracy.
