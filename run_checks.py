"""Robustness checks on the main conclusions (run after run_crossmodal.py).

Retrains the CNN teachers and the key students, stores every val/test probability, then answers:
 1. Replication: does kd_robust_cm - aug hold in an independent run?
 2. Patients: the paired t-tests of the other scripts only cover training randomness (all seeds
    share the same 310 test nodules). Here: bootstrap over test nodules of the seed-averaged diff.
 3. Slope: H1 is about degrading more gracefully. Is the drop AUC(1024) - AUC(N) smaller?
 4. Coordinates: do clouds with a FIXED normalisation (absolute positions kept) close the gap to
    the voxel teacher, and does cross-modal KD still help?
 5. Threshold: balanced accuracy with a threshold chosen per density on the validation set.

    python run_checks.py
"""
import sys, json, time, argparse; sys.path.insert(0, "src")
import numpy as np, torch
from scipy import stats
from sklearn.metrics import roc_auc_score, roc_curve, balanced_accuracy_score
import matplotlib; matplotlib.use("Agg"); import matplotlib.pyplot as plt
from data import NoduleCloudDataset, build_clouds
from models import student as make_student
from cnn3d import CNN3D, VolumeDataset, to_volume_tensor
from kd import train_kd
from engine import train_model, make_loader, DEVICE

ap = argparse.ArgumentParser()
ap.add_argument("--seeds", type=int, default=5)
ap.add_argument("--epochs", type=int, default=40)
ap.add_argument("--draws", type=int, default=5)
ap.add_argument("--boot", type=int, default=2000)
args = ap.parse_args()

NS, VAL_NS, RAW = [1024, 512, 256, 128, 64, 32, 16], (1024, 128, 32), "data/nodulemnist3d.npz"
cfg = json.load(open("results_crossmodal.json"))["config"]; T, ALPHA = cfg["T"], cfg["alpha"]
raw = np.load(RAW)
Y = {s: raw[f"{s}_labels"].ravel().astype(np.int64) for s in ["train", "val", "test"]}
cw = [len(Y["train"]) / (2 * c) for c in np.bincount(Y["train"])]
train_vols = to_volume_tensor(raw["train_images"])
C = {norm: {s: build_clouds(RAW, s, normalize=norm)[0] for s in Y} for norm in ["unit", "fixed"]}


def ds(norm, split, seed, train=False, vol=False):
    return NoduleCloudDataset(C[norm][split], Y[split], train=train, seed=seed, volumes=train_vols if vol else None)


@torch.no_grad()
def probs(model, dataset):
    model.eval().to(DEVICE)
    return np.concatenate([torch.softmax(model(b[0].to(DEVICE))[0], 1)[:, 1].cpu().numpy()
                           for b in make_loader(dataset, batch=64)])


def all_probs(model, norm, split):                      # (len(NS), draws, n_nodules)
    D, out = ds(norm, split, 0), []
    for n in NS:
        D.set_n_points(n); row = []
        for k in range(args.draws):
            D.rng = np.random.default_rng(k); row.append(probs(model, D))
        out.append(row)
    return np.array(out)


VARIANTS = {"scratch": ("unit", "scratch"), "aug": ("unit", "aug"), "kd_robust_cm": ("unit", "kd_robust"),
            "aug_fixed": ("fixed", "aug"), "kd_robust_cm_fixed": ("fixed", "kd_robust")}
P = {v: {"val": [], "test": []} for v in VARIANTS}; t_auc = []
for seed in range(args.seeds):
    torch.manual_seed(seed); np.random.seed(seed); t0 = time.time()
    teacher = CNN3D()
    vd = {s: VolumeDataset(raw[f"{s}_images"], Y[s], train=s == "train", seed=seed) for s in Y}
    train_model(teacher, vd["train"], vd["val"], epochs=args.epochs, class_weight=cw, log=False)
    t_auc.append(roc_auc_score(Y["test"], probs(teacher, vd["test"])))
    print(f"seed {seed} teacher_cnn3d {t_auc[-1]:.3f} ({time.time()-t0:.0f}s)", flush=True)
    for v, (norm, mode) in VARIANTS.items():
        torch.manual_seed(seed); np.random.seed(seed); t0 = time.time(); kd = mode == "kd_robust"
        m = train_kd(make_student(), ds(norm, "train", seed, True, kd), ds(norm, "val", seed),
                     teacher=teacher if kd else None, mode=mode, T=T, alpha=ALPHA, epochs=args.epochs,
                     class_weight=cw, val_ns=VAL_NS, seed=seed, log=False)
        for s in ["val", "test"]:
            P[v][s].append(all_probs(m, norm, s))
        print(f"seed {seed} {v:20s} ({time.time()-t0:4.0f}s) " + " ".join(
            f"{n}:{np.mean([roc_auc_score(Y['test'], q) for q in P[v]['test'][-1][i]]):.3f}" for i, n in enumerate(NS)), flush=True)
P = {v: {s: np.array(a) for s, a in d.items()} for v, d in P.items()}       # (seed, N, draw, nodule)


def fast_auc(p, y):                                     # AUC along the last axis (Mann-Whitney)
    r = stats.rankdata(p, axis=-1); n1 = y.sum(); n0 = len(y) - n1
    return (r[..., y == 1].sum(-1) - n1 * (n1 + 1) / 2) / (n1 * n0)


A = {v: fast_auc(P[v]["test"], Y["test"]).mean(2) for v in VARIANTS}         # (seed, N)
out = {"config": {**vars(args), "T": T, "alpha": ALPHA}, "n_points": NS, "teacher_auc": t_auc,
       "auc": {v: {"mean": a.mean(0).tolist(), "std": a.std(0, ddof=1).tolist(), "per_seed": a.tolist()} for v, a in A.items()},
       "paired": {}, "balacc": {}}

# patient bootstrap, stratified by class; the same resampled nodules for every variant
rng = np.random.default_rng(0); pos, neg = np.flatnonzero(Y["test"] == 1), np.flatnonzero(Y["test"] == 0)
B = {v: [] for v in VARIANTS}
for _ in range(args.boot):
    idx = np.r_[rng.choice(pos, len(pos)), rng.choice(neg, len(neg))]
    for v in VARIANTS:
        B[v].append(fast_auc(P[v]["test"][..., idx], Y["test"][idx]).mean((0, 2)))
B = {v: np.array(b) for v, b in B.items()}              # (boot, N)
for a, b in [("aug", "scratch"), ("kd_robust_cm", "aug"), ("aug_fixed", "aug"),
             ("kd_robust_cm_fixed", "aug_fixed"), ("kd_robust_cm_fixed", "kd_robust_cm")]:
    dif, bd = A[a] - A[b], B[a] - B[b]; rows = []
    for i, n in enumerate(NS):
        sl, bs = dif[:, i] - dif[:, 0], bd[:, i] - bd[:, 0]   # >0: a degrades LESS than b from 1024 to N
        rows.append({"n_points": n, "mean_diff": float(dif[:, i].mean()), "wins": int((dif[:, i] > 0).sum()),
                     "p_seeds": float(stats.ttest_1samp(dif[:, i], 0).pvalue),
                     "ci95_patients": np.quantile(bd[:, i], [.025, .975]).tolist(),
                     "slope_gain": float(sl.mean()), "slope_p_seeds": float(stats.ttest_1samp(sl, 0).pvalue) if i else None,
                     "slope_ci95_patients": np.quantile(bs, [.025, .975]).tolist()})
    out["paired"][f"{a} - {b}"] = rows


def best_thr(y, p):
    f, t, th = roc_curve(y, p); return float(np.clip(th[np.argmax(t - f)], 0, 1))


for v in VARIANTS:
    r = {"thr_0.5": [], "thr_val_1024": [], "thr_val_per_density": []}
    for i in range(len(NS)):
        acc = {k: [] for k in r}
        for s in range(args.seeds):
            # threshold from validation probabilities pooled over draws
            yv = np.tile(Y["val"], args.draws)
            thr = {"thr_0.5": .5, "thr_val_1024": best_thr(yv, P[v]["val"][s, 0].ravel()),
                   "thr_val_per_density": best_thr(yv, P[v]["val"][s, i].ravel())}
            for k, th in thr.items():
                acc[k].append(np.mean([balanced_accuracy_score(Y["test"], q >= th) for q in P[v]["test"][s, i]]))
        for k in r:
            r[k].append(float(np.mean(acc[k])))
    out["balacc"][v] = r
json.dump(out, open("results_checks.json", "w"), indent=2)

print(f"\nteacher {np.mean(t_auc):.3f} ± {np.std(t_auc, ddof=1):.3f}\nAUC"); print(" " * 22, *[f"{n:>6}" for n in NS])
for v in VARIANTS: print(f"{v:22s}", *[f"{x:6.3f}" for x in A[v].mean(0)])
for k, rows in out["paired"].items():
    print("\n" + k)
    for r in rows:
        print(f"  {r['n_points']:>5} {r['mean_diff']:+.3f} p_seeds={r['p_seeds']:.3f} {r['wins']}/{args.seeds} patients[{r['ci95_patients'][0]:+.3f},{r['ci95_patients'][1]:+.3f}]"
              f" | slope {r['slope_gain']:+.3f} p={r['slope_p_seeds'] if r['slope_p_seeds'] is None else round(r['slope_p_seeds'], 3)} [{r['slope_ci95_patients'][0]:+.3f},{r['slope_ci95_patients'][1]:+.3f}]")
print("\nbalanced accuracy")
for v, r in out["balacc"].items():
    for k, x in r.items(): print(f"{v:20s} {k:20s}", *[f"{q:.2f}" for q in x])

fig, ax = plt.subplots(1, 2, figsize=(13, 5))
for v, c, ls in [("scratch", "#A9B6BC", "-"), ("aug", "#E76F51", "-"), ("kd_robust_cm", "#1C7293", "-"),
                 ("aug_fixed", "#E76F51", "--"), ("kd_robust_cm_fixed", "#1C7293", "--")]:
    ax[0].plot(NS, A[v].mean(0), ls, marker="o", color=c, label=v)
ax[0].axhline(np.mean(t_auc), ls=":", c="k", label="teacher CNN 3D"); ax[0].set_ylabel("test ROC-AUC"); ax[0].set_title("Normalisation des coordonnées")
for v, c in [("scratch", "#A9B6BC"), ("aug", "#E76F51"), ("kd_robust_cm", "#1C7293")]:
    ax[1].plot(NS, out["balacc"][v]["thr_0.5"], "--", marker="o", color=c, label=f"{v}, seuil 0.5")
    ax[1].plot(NS, out["balacc"][v]["thr_val_per_density"], "-", marker="o", color=c, label=f"{v}, seuil par densité (val)")
ax[1].set_ylabel("test balanced accuracy"); ax[1].set_title("Calibration du seuil")
for a in ax:
    a.set_xscale("log", base=2); a.invert_xaxis(); a.grid(alpha=.3); a.legend(fontsize=8); a.set_xlabel("# points à l'inférence")
fig.tight_layout(); fig.savefig("robustness_curves_checks.png", dpi=120)
print("\nsaved results_checks.json + robustness_curves_checks.png")
