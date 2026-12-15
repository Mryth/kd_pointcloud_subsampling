"""Can the student and the teacher be improved at the same inference budget (~54k params, points only)?

Greedy forward search from the run_crossmodal.py recipe (kd_robust_cm). Each change is kept only
if it improves the VALIDATION score (mean AUC over all densities, mean over seeds):
  fixed     same coordinate normalisation for every cloud (cube centre = origin) instead of unit ball
  resample  a new 1024-point draw of the volume at each step (16 pre-drawn clouds per nodule)
  sym       random flips / in-plane rotations of the cloud, with the teacher's logits for the SAME view
  meanpool  max + mean pooling, embedding cut to 128 so that the student does not grow
  ensemble  teacher = average of the 5 CNN teachers instead of one
  long      100 epochs instead of 40
The test set is used once, at the end: baseline recipe vs selected recipe, with and without teacher.

    python run_improve.py
"""
import sys, json, time, argparse, os; sys.path.insert(0, "src")
import numpy as np, torch, torch.nn as nn, torch.nn.functional as F
from scipy import stats
import matplotlib; matplotlib.use("Agg"); import matplotlib.pyplot as plt
from data import build_clouds
from models import PointNet, n_params
from cnn3d import CNN3D, VolumeDataset, to_volume_tensor
from kd import subsample_batch, kd_loss
from engine import train_model, DEVICE

ap = argparse.ArgumentParser()
ap.add_argument("--seeds", type=int, default=5)
ap.add_argument("--epochs", type=int, default=40)
ap.add_argument("--long", type=int, default=100)
ap.add_argument("--pool", type=int, default=16)
ap.add_argument("--boot", type=int, default=2000)
ap.add_argument("--smoke", action="store_true", help="untrained teachers, nothing saved")
args = ap.parse_args()

NS, RAW = [1024, 512, 256, 128, 64, 32, 16], "data/nodulemnist3d.npz"
cfg = json.load(open("results_crossmodal.json"))["config"]; T, ALPHA = cfg["T"], cfg["alpha"]
raw = np.load(RAW)
Y = {s: raw[f"{s}_labels"].ravel().astype(np.int64) for s in ["train", "val", "test"]}
y_tr = torch.from_numpy(Y["train"]).to(DEVICE)
cw = [len(Y["train"]) / (2 * c) for c in np.bincount(Y["train"])]
CW = torch.tensor(cw, dtype=torch.float32, device=DEVICE)
gpu = lambda a: torch.from_numpy(a).to(DEVICE)
EVAL = {n: {s: gpu(build_clouds(RAW, s, normalize=n)[0]) for s in ["val", "test"]} for n in ["unit", "fixed"]}
# draw 0 = the official training cloud (seed 0); the others are only used by "resample"
POOL = {n: torch.stack([gpu(build_clouds(RAW, "train", seed=1000 * k, normalize=n)[0]) for k in range(args.pool)])
        for n in ["unit", "fixed"]}
print("clouds ready", flush=True)


# 16 symmetries: view = 8*flip_D + 4*flip_H + k quarter turns in the (H, W) plane
def view_volume(v, g):                                  # (B, 1, D, H, W)
    if g & 8: v = v.flip(2)
    if g & 4: v = v.flip(3)
    return torch.rot90(v, g % 4, dims=(3, 4))


def view_points(x, g):                                  # x: (B, N, 4), g: (B,) -> same transform on coordinates
    d, h, w, i = x.unbind(-1); g = g[:, None]
    d = torch.where(g & 8 > 0, -d, d); h = torch.where(g & 4 > 0, -h, h)
    for k in range(3):
        turn = g % 4 > k; h, w = torch.where(turn, -w, h), torch.where(turn, h, w)
    return torch.stack([d, h, w, i], -1)


class MaxMeanPointNet(PointNet):
    """PointNet whose global feature is [max, mean] over points."""
    def __init__(self):
        super().__init__(convs=(32, 32, 64), emb=128, cls=(128,))
        self.head[0] = nn.Linear(256, 128)

    def forward(self, x):
        f = self.feat(x.transpose(1, 2)); g = torch.cat([f.max(2).values, f.mean(2)], 1)
        return self.head(g), g


vols = to_volume_tensor(raw["train_images"])
TL = []                                                 # teacher logits (seed)(nodule, view, class)
for seed in range(args.seeds):
    path = f"models/teacher_cnn3d_s{seed}.pt"; t = CNN3D(); t0 = time.time()
    if args.smoke: pass
    elif os.path.exists(path): t.load_state_dict(torch.load(path, map_location="cpu"))
    else:
        torch.manual_seed(seed); np.random.seed(seed); t = CNN3D()
        vd = {s: VolumeDataset(raw[f"{s}_images"], Y[s], train=s == "train", seed=seed) for s in ["train", "val"]}
        train_model(t, vd["train"], vd["val"], epochs=40, class_weight=cw, log=False); torch.save(t.state_dict(), path)
    t.to(DEVICE).eval()
    with torch.no_grad():
        TL.append(torch.stack([torch.cat([t(view_volume(b.to(DEVICE), g))[0] for b in vols.split(64)]) for g in range(16)], 1))
    print(f"teacher {seed} ready ({time.time()-t0:.0f}s)", flush=True)


def auc(p, y):
    r = stats.rankdata(p, axis=-1); n1 = y.sum(); n0 = len(y) - n1
    return (r[..., y == 1].sum(-1) - n1 * (n1 + 1) / 2) / (n1 * n0)


@torch.no_grad()
def curve(m, x, draws):                                 # (N, draws, nodule) probabilities, same subsets for all models
    m.eval(); out = []
    for n in NS:
        row = []
        for k in range(draws):
            g = torch.Generator().manual_seed(k)
            idx = torch.rand(x.shape[0], x.shape[1], generator=g).argsort(1)[:, :n].to(DEVICE)
            row.append(torch.softmax(m(torch.gather(x, 1, idx[..., None].expand(-1, -1, 4)))[0], 1)[:, 1])
        out.append(torch.stack(row))
    return torch.stack(out).cpu().numpy()


def fit(flags, seed, use_teacher=True):
    torch.manual_seed(seed); gen = torch.Generator().manual_seed(seed)
    norm = "fixed" if "fixed" in flags else "unit"; pool, xv = POOL[norm], EVAL[norm]["val"]
    epochs = args.long if "long" in flags else args.epochs
    m = (MaxMeanPointNet() if "meanpool" in flags else PointNet(convs=(32, 32, 64), emb=256, cls=(128,))).to(DEVICE)
    tl = torch.stack(TL).mean(0) if "ensemble" in flags else TL[seed]
    opt = torch.optim.AdamW(m.parameters(), lr=1e-3, weight_decay=1e-4)
    sched = torch.optim.lr_scheduler.CosineAnnealingLR(opt, T_max=epochs)
    best, state, M = -1, None, len(y_tr)
    for ep in range(epochs):
        m.train()
        for i in torch.randperm(M, generator=gen).split(32):
            i = i.to(DEVICE); B = len(i)
            k = torch.randint(args.pool, (B,), generator=gen).to(DEVICE) if "resample" in flags else torch.zeros_like(i)
            g = torch.randint(16, (B,), generator=gen).to(DEVICE) if "sym" in flags else torch.zeros_like(i)
            x = view_points(pool[k, i], g)
            x = torch.cat([x[..., :3] + .01 * torch.randn_like(x[..., :3]), x[..., 3:]], -1)
            z = m(subsample_batch(x, gen=gen))[0]
            loss = F.cross_entropy(z, y_tr[i], weight=CW)
            if use_teacher: loss = ALPHA * loss + (1 - ALPHA) * kd_loss(z, tl[i, g], T)
            opt.zero_grad(); loss.backward(); opt.step()
        sched.step()
        s = auc(curve(m, xv, 2), Y["val"]).mean()
        if s > best: best, state = s, {a: b.clone() for a, b in m.state_dict().items()}
    m.load_state_dict(state)
    return m, float(auc(curve(m, xv, 5), Y["val"]).mean())


def check_views():                                      # geometry of volumes and points must agree
    v = torch.zeros(1, 1, 28, 28, 28); p = torch.tensor([3, 8, 21]); v[0, 0, 3, 8, 21] = 1
    c = torch.cat([p / 27 * 2 - 1, torch.ones(1)])[None, None]
    for g in range(16):
        a = torch.nonzero(view_volume(v, g))[0, 2:] / 27 * 2 - 1
        assert torch.allclose(a, view_points(c, torch.tensor([g]))[0, 0, :3], atol=1e-5), g
check_views()

# 1. greedy search on validation
def score(flags):
    t0 = time.time(); v = [fit(flags, s)[1] for s in range(args.seeds)]
    print(f"val {np.mean(v):.4f} ± {np.std(v, ddof=1):.4f}  {'+'.join(flags) or 'baseline'} ({time.time()-t0:.0f}s)", flush=True)
    return v

kept = []; cur = score(kept); search = [{"flags": [], "val": cur, "kept": True}]
for f in ["fixed", "resample", "sym", "meanpool", "ensemble", "long"]:
    v = score(kept + [f]); ok = np.mean(v) > np.mean(cur)
    search.append({"flags": kept + [f], "val": v, "kept": bool(ok)})
    if ok: kept.append(f); cur = v
print("selected:", kept, flush=True)

# 2. test, once
FINAL = {"aug": ([], False), "kd": ([], True), "aug_improved": ([f for f in kept if f != "ensemble"], False), "kd_improved": (kept, True)}
P, params = {}, {}
for name, (flags, t) in FINAL.items():
    P[name] = []
    for s in range(args.seeds):
        m, _ = fit(flags, s, t); params[name] = n_params(m)
        if not args.smoke: torch.save(m.state_dict(), f"models/{name}_improve_s{s}.pt")
        P[name].append(curve(m, EVAL["fixed" if "fixed" in flags else "unit"]["test"], 5))
    P[name] = np.array(P[name])
A = {k: auc(p, Y["test"]).mean(2) for k, p in P.items()}
rng = np.random.default_rng(0); pos, neg = np.flatnonzero(Y["test"] == 1), np.flatnonzero(Y["test"] == 0)
Bt = {k: [] for k in P}
for _ in range(args.boot):
    idx = np.r_[rng.choice(pos, len(pos)), rng.choice(neg, len(neg))]
    for k in P: Bt[k].append(auc(P[k][..., idx], Y["test"][idx]).mean((0, 2)))
Bt = {k: np.array(b) for k, b in Bt.items()}
paired = {}
print("\ntest AUC           ", *[f"{n:>6}" for n in NS])
for k in A: print(f"{k:14s}{params[k]:>6}", *[f"{x:6.3f}" for x in A[k].mean(0)])
for a, b in [("kd", "aug"), ("aug_improved", "aug"), ("kd_improved", "kd"), ("kd_improved", "aug_improved")]:
    d, bd = A[a] - A[b], Bt[a] - Bt[b]
    paired[f"{a} - {b}"] = [{"n_points": n, "mean_diff": float(d[:, i].mean()), "wins": int((d[:, i] > 0).sum()),
        "p_seeds": float(stats.ttest_1samp(d[:, i], 0).pvalue), "ci95_patients": np.quantile(bd[:, i], [.025, .975]).tolist()} for i, n in enumerate(NS)]
    print(f"{a} - {b}: " + "  ".join(f"{r['n_points']}:{r['mean_diff']:+.3f}[{r['ci95_patients'][0]:+.3f},{r['ci95_patients'][1]:+.3f}]p{r['p_seeds']:.3f},{r['wins']}" for r in paired[f"{a} - {b}"]))
if not args.smoke:
    json.dump({"config": {**vars(args), "T": T, "alpha": ALPHA}, "n_points": NS, "search": search, "selected": kept, "params": params,
               "auc": {k: {"mean": a.mean(0).tolist(), "std": a.std(0, ddof=1).tolist(), "per_seed": a.tolist()} for k, a in A.items()},
               "paired": paired}, open("results_improve.json", "w"), indent=2)
    fig, ax = plt.subplots(figsize=(8, 5))
    for k, c, ls in [("aug", "#E76F51", "--"), ("kd", "#1C7293", "--"), ("aug_improved", "#E76F51", "-"), ("kd_improved", "#1C7293", "-")]:
        mu, sd = A[k].mean(0), A[k].std(0, ddof=1); ax.plot(NS, mu, ls, marker="o", color=c, label=k); ax.fill_between(NS, mu - sd, mu + sd, color=c, alpha=.1)
    ax.set_xscale("log", base=2); ax.invert_xaxis(); ax.grid(alpha=.3); ax.legend(); ax.set_xlabel("# points à l'inférence"); ax.set_ylabel("test ROC-AUC")
    fig.tight_layout(); fig.savefig("robustness_curves_improve.png", dpi=120)
