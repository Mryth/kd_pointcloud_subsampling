# What we've done so far — explained simply

A plain-language walkthrough of the project: the idea, every step, why we made each choice,
and what the results actually mean. (The [`README.md`](README.md) is the terse reference; this
file is the "understand it properly" companion.)

---

## 1. The assignment, in plain words

The course asked for an **original research question** about **point clouds applied to medical
imaging**, with a focus on **Knowledge Distillation (KD)**. Rules: the data must be **medical**;
we're free to pick the dataset and the neural-network architectures (but must *justify* them);
and we must deliver **reproducible code + numbers + an honest critical analysis** (even if our
hypothesis turns out wrong).

Our assigned sub-topic: **"Robustness to sub-sampling (classification)."**

Three terms to unpack before anything else:

- **Point cloud** = a shape represented as a *set of 3D points* `(x, y, z)` instead of a grid
  of pixels/voxels. Think of a scatter of dots floating in space that outline an object.
- **Sub-sampling** = keeping only *some* of those points (e.g. 64 instead of 1024). Real
  sensors give fewer points when scans are faster/cheaper/lower-resolution, so a model that
  still works with few points is valuable.
- **Knowledge Distillation (KD)** = train a small "student" network to imitate a bigger, better
  "teacher" network, so the small one punches above its weight.

**So the big question of the field here is:** *can distillation make a small point-cloud
classifier that stays accurate even when it only sees a few points?*

---

## 2. The research question we chose

> **Does distilling a teacher (trained on dense point clouds) into a lightweight student make
> that student more robust to sub-sampling at test time — for lung-nodule classification?**

**Hypothesis H1:** a *distilled* student degrades more gracefully as we remove test points
than the *same* student trained the ordinary way (plain cross-entropy).

Why it's a good question: it's **specific** (robustness, not just accuracy), **falsifiable**
(we can plot a curve and check), and **practically motivated** (sparse medical scans are real).

> ✅ **The project is complete.** Sections 4–9 cover the first half (data, models, baselines);
> sections 10–13 cover the second half (statistics over 5 seeds, the distillation itself, the
> verdict, and a cross-modal experiment). Sections 14–15 check everything again and find a
> better student. **Spoiler:** with a point-cloud teacher, **H1 is refuted** (section 12 explains
> why). A 3D CNN teacher helps a little (section 13), but its gain shrinks on replication
> (section 14). The biggest win turns out to be how we place the points (section 14). With that
> fixed, the teacher finally makes the student degrade a bit more gracefully (section 15).

---

## 3. The whole pipeline in one picture

```
CT volume (28×28×28 voxels)
        │   intensity-weighted voxel sampling
        ▼
Dense point cloud  (1024 points, each = x,y,z,intensity)
        │   train PointNet on dense clouds
        ▼
Teacher (0.8M params)  &  Student-from-scratch (54k params)
        │   at TEST time: keep only N random points  (N = 1024…16)
        ▼
Robustness curve: accuracy (AUC) vs number of points
        │   second half: repeat on 5 seeds + train distilled students
        ▼
Compare: KD students  vs  scratch  vs  "aug" control (same sparse inputs, no teacher)
```

Everything after the point-cloud step is "just" normal deep-learning on a table of numbers —
the clever part is turning a medical image into points and then measuring what happens as we
starve the model of points.

---

## 4. The data — NoduleMNIST3D

**What it is:** a public medical dataset (part of **MedMNIST v2**). Each sample is a tiny
**28×28×28 CT scan** of a **lung nodule**, labelled **benign (0)** or **malignant (1)**.
1158 train / 165 val / 310 test volumes.

**Why we chose it:**
- **Medical & public** — satisfies the imposed condition, open license.
- **Small** — fits a laptop GPU, so we can afford to train a teacher *and* a student *and* KD
  variants.
- **Naturally turns into point clouds** — a CT volume is a cube of brightness values; the
  bright voxels trace the nodule's structure, which we can sample as points.
- **Perfect for sub-sampling** — we build one dense cloud per nodule and then drop points.

**One catch — class imbalance:** only ~21–25 % of nodules are malignant. So plain **accuracy
is misleading** (a lazy model that always says "benign" already scores ~75 %). We therefore
report **ROC-AUC** (ranking quality, threshold-free) and **balanced accuracy**, and we weight
the training loss by the inverse class frequencies so the rare malignant class isn't ignored.

---

## 5. From CT volumes to point clouds (the key step)

A model can't eat a 3D image directly as a point cloud — we have to *make* the points. Our
recipe (`src/data.py`):

1. **Normalise** each volume's intensities to `[0, 1]`.
2. **Sample voxels weighted by intensity** (`weight ∝ intensity^1.5`): brighter voxels — the
   actual nodule tissue — are more likely to become points, so the cloud concentrates on the
   structure rather than empty air.
3. Take **1024 points**; each point carries **4 numbers**: its position `(x, y, z)` **plus its
   intensity** (a 4th feature that helps distinguish nodule tissue).
4. **Normalise the coordinates** — centre them and scale to the unit ball — so every nodule
   lives in the same coordinate range regardless of size/position. *(Section 14 shows this
   step was a mistake: it throws away where the points sit relative to the nodule's centre.)*

The picture `presentation/assets/pointcloud_subsampling.png` shows one nodule rendered this
way at 1024 → 256 → 64 → 16 points: you can literally watch the shape dissolve as points are
removed. That dissolving is exactly what "robustness to sub-sampling" is about.

---

## 6. The models — PointNet (teacher & student)

**What PointNet is (simply):** a neural net that eats an *unordered set* of points. It pushes
every point through the *same* small MLP, then **collapses all points into one vector with a
`max` over the set** ("global max-pooling"), and classifies from that vector. The `max` is the
magic: it's **permutation-invariant** (the order of points doesn't matter) and it means the
prediction depends on the *strongest* response across points — which makes it easy to reason
about what happens when points disappear.

**Why PointNet** (and not DGCNN / Point Transformer): it's the canonical, simplest point-cloud
classifier; its single global max-pool makes the sub-sampling analysis clean; and it's light
enough to train many variants on a laptop GPU. (The heavier architectures are a possible
extension.)

Same architecture, two sizes:
- **Teacher** — wide PointNet, embedding 1024, **~0.8 M parameters**. Trained on dense clouds.
  This is the "knowledgeable" model KD will later distill *from*.
- **Student** — narrow PointNet, embedding 256, **~54 k parameters** (~15× smaller). This is
  the model we ultimately want to be small *and* robust.

---

## 7. The robustness protocol (how we actually measure it)

This is the heart of the project:

1. Build each nodule's **dense cloud (1024 points)** once.
2. **Train** on those dense clouds (with a tiny bit of random "jitter" for regularisation).
3. **At test time**, keep a **random subset of N points** of the *same* cloud, for
   `N ∈ {1024, 512, 256, 128, 64, 32, 16}`.
4. Measure **ROC-AUC at each N** → the **robustness curve**.

Dropping points from a fixed dense cloud (rather than re-scanning) is the standard, controlled
way to probe sub-sampling robustness: the information content shrinks, everything else is held
equal.

---

## 8. The results (real numbers, on the test set)

ROC-AUC as we remove points:

| # points | Teacher (0.8M) | Student-scratch (54k) |
|---:|:---:|:---:|
| 1024 | 0.791 | **0.810** |
| 512 | 0.776 | 0.785 |
| 256 | 0.773 | 0.779 |
| 128 | 0.726 | 0.731 |
| 64 | **0.708** | 0.677 |
| 32 | **0.667** | 0.616 |
| 16 | 0.572 | 0.568 |

(Plot: `presentation/assets/robustness_curves.png`.)

> ⚠️ These are **single-seed** numbers. Section 10 shows that some of them do not survive
> re-running with other seeds — read section 9 as "what we believed after the first half".

---

## 9. What the results mean (critical analysis)

**① The phenomenon is real.** Both models fall from AUC ≈ 0.80 (1024 points) to ≈ 0.57 (16
points). Sub-sampling genuinely hurts — so there *is* something for KD to improve. Good.

**② An honest surprise: the tiny student matches the big teacher** at full density (0.810 vs
0.791). Why? NoduleMNIST3D is **small and hard** (the 3D CNNs published with MedMNIST v2 reach AUC 0.84–0.89),
so the teacher's extra capacity doesn't buy accuracy — it likely just **overfits** 1158
examples. This is the kind of result the assignment explicitly wants us to report honestly.

**③ But the teacher is more robust where it counts.** At heavy sub-sampling the teacher holds
up better (64 pts: **0.708 vs 0.677**; 32 pts: **0.667 vs 0.616**). So the teacher *does* have
something worth transferring — **not accuracy, but low-density robustness.**

**→ This reframes our hypothesis honestly.** KD here shouldn't aim to beat the teacher on
accuracy (the student already ties it); its job is to **transfer the teacher's graceful
degradation under sparsity** to the student. That's a sharper, more defensible version of H1.

**On metrics:** we read **AUC and balanced-accuracy**, not raw accuracy — the ~1:4 imbalance
makes accuracy look good for the wrong reasons (e.g. the teacher's 0.571 accuracy at 1024 pts
sits next to a healthy 0.791 AUC; the AUC is the trustworthy number).

---

## 10. Second half, step 1 — are the first-half numbers real? (5 seeds)

A single training run depends on luck: the random initial weights, the order of the batches,
which points get dropped. With only 310 test nodules (~64 malignant), that luck alone moves the
AUC by ~0.02 — the same size as the effects we were discussing. So before any KD we re-trained
teacher and student on **5 seeds** (`run_seeds.py`) and averaged each point of the curve over
5 random sub-samples. We report **mean ± std** and a **95 % confidence interval**.

| # points | Teacher | Student-scratch |
|---:|:---:|:---:|
| 1024 | 0.765 ± 0.008 | 0.770 ± 0.028 |
| 128 | 0.720 ± 0.029 | 0.710 ± 0.020 |
| 32 | 0.671 ± 0.030 | 0.640 ± 0.019 |
| 16 | 0.605 ± 0.030 | 0.573 ± 0.021 |

What changed vs. section 9:
- The "student beats teacher" surprise **disappears**: they are equal at full density. The
  student is just ~3× more unstable from seed to seed.
- The teacher's robustness advantage is **small** and only clear at ≤ 32 points.

Lesson: *one seed is an anecdote, not a result.*

---

## 11. Second half, step 2 — the distillation variants

All variants live in one training loop (`src/kd.py`). In plain words:

| variant | what the student learns from |
|---|---|
| **scratch** | the labels only, on dense clouds |
| **aug** (the *control*) | the labels only, but on **randomly thinned** clouds (16–1024 points each batch) — **no teacher** |
| **kd** (Hinton) | labels + the teacher's "soft" probabilities, on dense clouds |
| **kd_robust** (our idea) | labels + the teacher's soft probabilities — the teacher sees the **dense** cloud, the student a **thinned** one |
| **kd_robust_feat** | same + copy the teacher's internal global vector `g` |
| **kd_robust_rt** | same as kd_robust, but from a **robust teacher** (itself trained on thinned clouds) |

**Why the `aug` control is essential.** `kd_robust` changes *two* things at once compared to
scratch: the student sees thinned clouds (an augmentation) **and** it gets the teacher's
targets. If kd_robust wins, which of the two did it? `aug` has the first ingredient without the
second. So: **kd_robust − aug = the real contribution of the teacher.**

**Soft probabilities, temperature T, weight α.** The teacher doesn't just say "malignant"; it
says "72 % malignant". Dividing the logits by a temperature `T` softens these probabilities so
the student sees more of the teacher's nuance; `α` balances "match the labels" vs "match the
teacher". We picked `T = 2, α = 0.7` on the **validation** set (never the test set); all 9
settings tried were within 0.83–0.85 val AUC, so the choice barely matters.

**Fair comparison.** Every variant is trained on the same 5 seeds (seed *s* distils from the
teacher of seed *s*) and picks its best epoch with the same rule. Comparisons are **paired**:
for each seed we compute "variant A − variant B", then test whether that difference is zero.

---

## 12. The results of the second half — and the verdict

Test ROC-AUC, mean over 5 seeds:

| # points | teacher | scratch | **aug** | kd | **kd_robust** | kd_robust_rt |
|---:|:-:|:-:|:-:|:-:|:-:|:-:|
| 1024 | 0.765 | 0.763 | 0.791 | 0.779 | 0.793 | 0.794 |
| 128 | 0.720 | 0.714 | 0.779 | 0.739 | 0.778 | 0.775 |
| 64 | 0.668 | 0.660 | 0.743 | 0.673 | 0.740 | 0.739 |
| 16 | 0.605 | 0.585 | 0.648 | 0.582 | 0.643 | 0.652 |

(Plots: `robustness_curves_kd.png`, `robustness_curves_robust_teacher.png`.)
(Scratch here is 0.763, not 0.770 as in section 10: it was re-trained with the same
epoch-selection rule as the KD variants, so that every column is comparable.)

**① KD robust looks like a big win…** vs scratch: **+0.03 to +0.08 AUC**, on 5 seeds out of 5,
p ≤ 0.01. If we had stopped here, we would have announced "KD works".

**② …but the control does exactly the same.** `kd_robust − aug` ≈ **0** at every density
(at most ±0.004, p ≥ 0.69). The teacher adds **nothing measurable**. The robustness comes
entirely from **training on thinned clouds**. Feature KD and Hinton KD don't help either.

**③ Even a robust teacher doesn't help.** Natural objection: "the dense teacher had no
robustness to give". So we made the teacher robust. Result: the 0.8M robust teacher is still
slightly **worse** than the 54k `aug` student (it wins 0 of 5 seeds at 64 points). Distilling
from it gives ≈ 0 gain; trusting it more (α = 0.3) makes the student *worse*.

**→ Verdict: H1 is refuted.** And we can say *why*: knowledge distillation can only transfer
what the teacher knows *beyond* the student. With 1158 training nodules, the big teacher just
overfits — it never knows more than the small student trained the right way.

**Two side findings worth remembering:**
- **Thinning regularises.** `aug` is better even at full density (+0.03): randomly dropping
  points acts like dropout.
- **The decision threshold depends on the density.** The AUC (how well the model *ranks*
  patients) survives thinning, but at ≤ 64 points the dense-trained models predict "benign" for
  everyone (balanced accuracy 0.5) — fewer points ⇒ smaller max-pooled values ⇒ shifted logits.
  Models trained on thinned clouds have the opposite problem at 1024 points. A real system
  would need a threshold calibrated per density.

---

## 13. Testing the explanation — a teacher that really knows more

Section 12 gave a reason for the failure: *the teacher never knew more than the student.* A
good explanation should make a prediction, so we tested it: give the student a teacher that
**does** know more, and KD should start working.

**Where to find such a teacher?** Go back to the original CT volume. The point cloud is a lossy
copy of it: only 1024 sampled voxels, and the unit-ball scaling throws away the nodule's real
size. A **3D CNN** (a convolutional network that slides 3D filters over the 28×28×28 grid —
`src/cnn3d.py`, ~0.2 M parameters) sees all of that. It reaches **test AUC 0.929 ± 0.012**
over 5 seeds, against ≈ 0.79 for every point-cloud model. That is a teacher with real extra
knowledge.

**Cross-modal distillation.** The teacher looks at the **volume**, the student at the
**point cloud** of the same nodule, and the student is asked to match the teacher's soft
probabilities. At test time the student still only gets points — the volume is used only
during training. Same 5 seeds, same rules, `aug` retrained in the same run as the control
(`run_crossmodal.py`, ~15 min on an RTX 5060 laptop GPU).

Test ROC-AUC, mean over 5 seeds:

| # points | aug (control) | kd_cm (dense) | **kd_robust_cm** | kd_robust_cm_feat |
|---:|:-:|:-:|:-:|:-:|
| 1024 | 0.779 | 0.802 | 0.818 | 0.830 |
| 128 | 0.765 | 0.744 | 0.805 | 0.811 |
| 64 | 0.733 | 0.685 | 0.775 | 0.784 |
| 16 | 0.638 | 0.587 | 0.660 | 0.656 |

**① This time the teacher helps.** `kd_robust_cm − aug` = **+0.04 AUC** from 1024 down to 64
points and +0.02 at 16–32 points, on **5 seeds out of 5** (p ≤ 0.02 everywhere). Same student,
same inputs, same augmentation — the only difference is the teacher. The prediction of
section 12 holds.

**② You need both ingredients.** Distilling the same strong teacher on *dense* clouds
(`kd_cm`) helps at 1024 points (+0.02) but makes the student **more fragile** when points are
removed (−0.05 at 64 points). The student learns to copy the teacher using the full cloud, and
that habit breaks when the cloud is thin. Thinning gives the robustness; the teacher gives
accuracy on top of it.

**③ The gain shrinks with sparsity.** With 16 points there is not much left from which to
rebuild the teacher's judgement, so the benefit drops to +0.02.

**④ But the curve is lifted, not flattened.** H1 is about degrading *more gracefully*. From
1024 to 16 points, the distilled student loses 0.158 AUC against 0.142 for `aug` (p = 0.04). It
is better everywhere but falls slightly faster, so at this stage H1 is **not** confirmed.

(Honest footnote: `aug` scores 0.779 here vs 0.791 in section 12 with the same code — GPU
non-determinism and library versions, within one seed-std. All comparisons above are paired
inside the same run, so this does not affect them.)

---

## 14. Checking everything again (`run_checks.py`)

Before presenting, we re-ran the key comparison from scratch and added four checks.

**A fairer kind of p-value.** The 5 seeds change the training luck, but all of them are tested
on the *same* 310 nodules. If those nodules happened to suit one model, every seed would agree
and the t-test would still say "significant". So we also **resample the patients** (bootstrap
over test nodules, 2000 times) and report that 95 % interval too.

**① Replication: the cross-modal gain shrinks.** Same code, new run, 5 seeds:
`kd_robust_cm − aug` = +0.015 at 1024 points (4/5 seeds, patient interval [−0.000, +0.029]) and
+0.007 at 16 points (2/5). In section 13 it was +0.039 and +0.023. Across our three runs of this
recipe, the gain at 1024 points is between +0.015 and +0.039. The teacher probably helps a
little at full density, but it is not the clear win we first reported.

**② The big surprise: how we placed the points.** We had written that the unit-ball scaling
"erases the nodule's size". Checking it showed this is mostly wrong. MedMNIST crops every nodule
into the same 28 mm cube, and the cloud almost always fills the whole cube, so the scaling factor
barely changes (±15 %). What the step really throws away is **where the points are relative to
the cube centre**, which is where the nodule sits, because each cloud was recentred on its own
average point. We added `normalize="fixed"`: the same transform for every cloud, with the very
same sampled voxels.

| # points | aug | kd_robust_cm | **aug, fixed** | **kd_robust_cm, fixed** |
|---:|:-:|:-:|:-:|:-:|
| 1024 | 0.797 | 0.811 | 0.867 | **0.884** |
| 64 | 0.745 | 0.759 | 0.816 | **0.834** |
| 16 | 0.653 | 0.659 | 0.750 | **0.761** |

That is **+0.07 to +0.10 AUC for free** on 5/5 seeds, much more than any distillation trick, and
half of the gap to the voxel teacher (0.934). On top of it the teacher adds about +0.017 (5/5
seeds at 1024 points, patient interval [+0.006, +0.030]).

**③ The threshold.** At the default threshold of 0.5, `aug` has a balanced accuracy of only 0.52
at 1024 points: it calls almost everyone benign. Choosing the threshold on the validation set
**for each density** brings it to 0.73 (0.81 for the best student). The AUC was fine all along;
the threshold was wrong.

## 15. A better student, chosen on validation (`run_improve.py`)

We then tried improvements one at a time and kept each one only if it raised the **validation**
score: fixed coordinates ✓, a fresh draw of 1024 points from the volume at every training step ✓,
100 epochs instead of 40 ✓. Flips and rotations ✗, max + mean pooling ✗ and averaging the 5
teachers ✗ did not help. The test set was used once, at the end. Same student size (54k), points
only at test time.

| # points | aug | kd_robust_cm | **aug, improved** | **kd_robust_cm, improved** |
|---:|:-:|:-:|:-:|:-:|
| 1024 | 0.794 | 0.818 | 0.875 | **0.886** |
| 64 | 0.764 | 0.782 | 0.824 | **0.847** |
| 32 | 0.703 | 0.717 | 0.787 | **0.814** |
| 16 | 0.656 | 0.642 | 0.758 | **0.782** |

**Now the teacher's gain grows as points disappear:** +0.011 at 1024 points (not significant),
then +0.023 at 64 and +0.024 at 16 (5/5 seeds, patient interval above 0). The AUC drop from 1024
to 16 points is 0.104 instead of 0.117 (p = 0.02, 5/5 seeds). For the first time, distillation
makes the student degrade **more gracefully**, which is what H1 was about.

**→ Final verdict.**
- H1 as first stated (a teacher trained on the same dense clouds) is **refuted**.
- **Robustness mostly comes from the data side**: training on thinned clouds and placing the
  points consistently.
- A teacher that knows more (a 3D CNN on the full volume) gives a **small extra** robustness
  (≈ +0.01–0.02 AUC), and only once the student's input is good enough to use it.
- That last result is supported, not established: 5 seeds, one recipe, small effect, and many
  tests run along the way.

## 16. Limits and what we would do next

- **Small test set.** 310 nodules (64 malignant): effects below ~0.01 AUC are out of reach.
- **Patients.** MedMNIST splits by nodule; we could not check that no patient is in two splits.
- **Many comparisons, no correction.** Several p ≈ 0.02–0.05 would not survive a strict
  correction for multiple tests.
- **The voxel teacher (0.93) beats the published MedMNIST v2 baselines (0.84–0.91).** We have not
  explained why. One cue: the dataset drops the ambiguous malignancy-3 nodules.
- **Next steps.** Retune T and α with the improved recipe; try a local-neighbourhood model
  (PointNet++, DGCNN); test structured thinning (holes, missing slices); evaluate on an
  external dataset (LIDC-IDRI with patient-level splits).

---

## 17. Done

- ✅ Data pipeline, fully reproducible (`prepare_data.py` rebuilds the clouds bit-for-bit).
- ✅ Teacher / student baselines, single seed (first half) and 5 seeds (second half).
- ✅ Six training variants incl. the `aug` control and a robust teacher.
- ✅ Cross-modal KD from a 3D CNN teacher, replicated, with patient-level intervals.
- ✅ A better student found on validation (AUC 0.79 → 0.886 at 1024 pts, 0.65 → 0.782 at 16).
- ✅ Honest conclusion: original H1 refuted; data choices matter most; a small, supported KD
  effect on robustness once the student's input is right.

---

## 18. Where everything lives

```
kd_pointcloud_subsampling/
├── data/
│   ├── nodulemnist3d.npz          # raw dataset (MedMNIST v2)
│   └── processed_clouds.npz       # precomputed 1024-pt clouds (train/val/test)
├── src/
│   ├── data.py      # volumes → point clouds + sub-sampling Dataset
│   ├── models.py    # scalable PointNet (teacher / student)
│   ├── cnn3d.py     # 3D CNN voxel teacher (cross-modal)
│   ├── engine.py    # train / evaluate / robustness curves / bootstrap CI
│   └── kd.py        # all KD variants + the aug control
├── prepare_data.py                # rebuilds processed_clouds.npz
├── run_half.py                    # first half: one seed, teacher + student
├── run_seeds.py                   # baselines on 5 seeds
├── run_kd.py                      # (T, α) sweep + 5 student variants × 5 seeds
├── run_robust_teacher.py          # robust teacher + distilled students
├── run_crossmodal.py              # 3D CNN teacher + cross-modal students
├── run_checks.py                  # replication, patient bootstrap, fixed coords, thresholds
├── run_improve.py                 # validation search for a better student recipe
├── notebooks/01_pointclouds_robustness.ipynb   # narrated, reproducible (FR)
├── models/teacher.pt, student_scratch.pt  (+ per-seed *_s{0..4}.pt, not versioned)
├── results*.json, robustness_curves*.png
├── presentation/                  # deck + assets + PROMPT.md (see that folder)
├── README.md                      # terse reference
└── explain.md                     # this file
```

**To reproduce the numbers:** create the venv (`uv venv .venv && uv pip install --python
.venv/bin/python -r requirements.txt`), then run `run_seeds.py` → `run_kd.py` →
`run_robust_teacher.py` (~35 min in total on a GTX 1650) → `run_crossmodal.py` (~15 min on an
RTX 5060) → `run_checks.py` (~60 min on a GTX 1650) → `run_improve.py` (~60 min). The dataset is already downloaded;
nothing else needs the network.

*(Written in English to match the README; happy to give a French version for the report.)*
