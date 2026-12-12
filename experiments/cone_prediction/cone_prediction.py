"""Train DiffusionNet to predict MAD's optimal cones (raw MAD at a fixed lambda; plan 02).

    python cone_prediction.py --train_dataset faust [--input_features hks+curv+phys] [--w_J 0]
    python cone_prediction.py --evaluate --load_model data/saved_models/<name>.pth --test_datasets faust,scape

The network regresses two per-vertex fields: the signed cone heatmap rho (main) and MAD's log scale factor u
(auxiliary). Cones are decoded from rho by NMS (a fixed budget of K candidates) followed by MAD restricted to the
candidates. The score is the objective gap J/J_MAD - 1 on the test meshes, at budgets K = 20 / 40 / 80, next to the
same decoder fed with the ground-truth heatmap (what a perfect network would get) and with heat-smoothed curvature
(no learning).
"""
import os
import sys
import json
import time
import argparse

import numpy as np
import torch

sys.path.append(os.path.join(os.path.dirname(__file__), "../../src/"))
import diffusion_net  # noqa: E402

from cone_dataset import ConeDataset, parse_features, input_features, FEATURE_DIMS  # noqa: E402
from cone_decode import nms_candidates, decode_restricted, decode_ls, cone_metrics  # noqa: E402
from mad_bridge import BASE, make_mesh, cone_heatmap, Poisson  # noqa: E402

ap = argparse.ArgumentParser()
ap.add_argument("--train_dataset", default="faust", help="faust, scape or faust+scape")
ap.add_argument("--test_datasets", default="faust,scape", help="comma separated; the test split of each is used")
ap.add_argument("--input_features", default="hks+curv+phys", help="'+'-joined groups from xyz, hks, curv, phys")
ap.add_argument("--lam", type=float, default=0.01, help="MAD lambda per unit area (labels must exist)")
ap.add_argument("--sigma", type=float, default=0.03, help="heatmap scale, unit-area units")
ap.add_argument("--w_rho", type=float, default=1.0)
ap.add_argument("--w_u", type=float, default=1.0)
ap.add_argument("--w_J", type=float, default=0.0, help="weight of the label-free MAD energy J(u_hat)/J_MAD")
ap.add_argument("--n_epoch", type=int, default=200)
ap.add_argument("--lr", type=float, default=1e-3)
ap.add_argument("--width", type=int, default=128)
ap.add_argument("--n_block", type=int, default=4)
ap.add_argument("--eval_every", type=int, default=25, help="decode the test meshes every N epochs (slow-ish)")
ap.add_argument("--budgets", default="20,40,80", help="candidate budgets K for the decoder")
ap.add_argument("--tag", default="", help="suffix for the log and model names")
ap.add_argument("--evaluate", action="store_true")
ap.add_argument("--load_model", default=None)
ap.add_argument("--seed", type=int, default=0)
args = ap.parse_args()

torch.manual_seed(args.seed)
np.random.seed(args.seed)
device = torch.device("cuda")
groups = parse_features(args.input_features)
budgets = [int(k) for k in args.budgets.split(",")]
run_name = f"{args.train_dataset}-{args.input_features}" + (f"-{args.tag}" if args.tag else "")
model_path = os.path.join(BASE, "data", "saved_models", f"cones_{run_name}.pth")
results_path = os.path.join(BASE, "data", "results", f"cones_{run_name}{'-eval' if args.evaluate else ''}.json")

# ------------------------------------------------------------------ data
test_sets = {ds: ConeDataset([ds], "test", lam=args.lam, sigma=args.sigma) for ds in args.test_datasets.split(",")}
train_set = None if args.evaluate else ConeDataset(args.train_dataset.split("+"), "train", lam=args.lam, sigma=args.sigma)

OP_KEYS = ["mass", "L", "evals", "evecs", "gradX", "gradY", "faces", "rho", "u", "omega"] + ["feat_" + g for g in FEATURE_DIMS if g != "xyz"] + ["verts"]


def to_device(item):
    return {k: (v.to(device) if k in OP_KEYS else v) for k, v in item.items()}


def feature_stats(items):
    X = torch.cat([input_features(it, groups) for it in items], 0)
    T = torch.cat([torch.stack([it["rho"], it["u"]], 1) for it in items], 0)
    return dict(x_mean=X.mean(0), x_std=X.std(0) + 1e-6, t_std=T.std(0) + 1e-6)


# ------------------------------------------------------------------ model
C_in = sum(FEATURE_DIMS[g] for g in groups)
model = diffusion_net.layers.DiffusionNet(C_in=C_in, C_out=2, C_width=args.width, N_block=args.n_block,
                                          outputs_at="vertices", dropout=False).to(device)
if args.evaluate:
    ckpt = torch.load(args.load_model)
    model.load_state_dict(ckpt["state_dict"])
    stats = ckpt["stats"]
    assert ckpt["input_features"] == args.input_features, "input features differ from the saved model's"
else:
    stats = feature_stats(train_set.items)
stats = {k: v.to(device) for k, v in stats.items()}


def forward(it, rotate=False):
    x = (input_features(it, groups, rotate=rotate) - stats["x_mean"]) / stats["x_std"]
    out = model(x, it["mass"], L=it["L"], evals=it["evals"], evecs=it["evecs"], gradX=it["gradX"], gradY=it["gradY"],
                faces=it["faces"])
    return out * stats["t_std"]          # back to physical units: [:, 0] = rho, [:, 1] = u


def losses(it, pred):
    M = it["mass"]
    w = M / M.sum()
    sd = stats["t_std"]
    l_rho = (w * ((pred[:, 0] - it["rho"]) / sd[0]) ** 2).sum()
    l_u = (w * ((pred[:, 1] - it["u"]) / sd[1]) ** 2).sum()
    out = dict(rho=l_rho, u=l_u)
    if args.w_J > 0:
        u = pred[:, 1]
        Lu = torch.sparse.mm(it["L"], u[:, None])[:, 0]
        J = 0.5 * (M * u * u).sum() + args.lam * (it["omega"] - Lu).abs().sum()
        out["J"] = J / it["J"]
    out["total"] = args.w_rho * l_rho + args.w_u * l_u + (args.w_J * out["J"] if "J" in out else 0.0)
    return out


@torch.no_grad()
def evaluate(dataset, with_baselines=False):
    """Decode every test mesh at each budget; returns per-mesh rows and the mean of each metric."""
    model.eval()
    rows = []
    for it in dataset.items:
        itd = to_device(it)
        t0 = time.time()
        pred = forward(itd).cpu().numpy()
        t_net = time.time() - t0
        m = make_mesh(it["verts"].numpy().astype(np.float64), it["faces"].numpy())
        P = Poisson(m)
        label = dict(mu=it["mu"], J=it["J"])
        sources = [("net", pred[:, 0])]
        if with_baselines:
            sources += [("oracle_gt_heatmap", it["rho"].numpy()), ("curvature", cone_heatmap(m, m.Omega, args.sigma))]
        for src, score in sources:
            for K in budgets:
                C = nms_candidates(m.V, score, max_count=K)
                t0 = time.time()
                r = cone_metrics(m, *decode_restricted(m, C, args.lam, P), label)
                r.update(mesh=it["name"], source=src, K=K, decoder="restricted", t_decode=time.time() - t0, t_net=t_net)
                rows.append(r)
            C = nms_candidates(m.V, score, radius=0.08, rel_thresh=0.1)
            r = cone_metrics(m, *decode_ls(m, C, args.lam, delta=0.3), label)
            r.update(mesh=it["name"], source=src, K=len(C), decoder="ls", t_net=t_net)
            rows.append(r)
        rows[-1]["u_rel_err"] = float(np.sqrt(np.sum(m.M * (pred[:, 1] - it["u"].numpy()) ** 2) / np.sum(m.M * it["u"].numpy() ** 2)))
    summary = {}
    for src in sorted(set(r["source"] for r in rows)):
        for dec in ["restricted", "ls"]:
            for K in (budgets if dec == "restricted" else [None]):
                sel = [r for r in rows if r["source"] == src and r["decoder"] == dec and (K is None or r["K"] == K)]
                key = f"{src}/{dec}" + (f"@K{K}" if K else "")
                summary[key] = {k: float(np.mean([r[k] for r in sel])) for k in ["gap", "n_cones", "precision", "recall", "theta", "dist"]}
                summary[key]["gap_median"] = float(np.median([r["gap"] for r in sel]))
    u_err = [r["u_rel_err"] for r in rows if "u_rel_err" in r]
    summary["u_rel_err"] = float(np.mean(u_err))
    model.train()
    return rows, summary


def print_summary(name, summary):
    print(f"  [{name}] u relative L2 error {summary['u_rel_err']:.3f}")
    for key, s in summary.items():
        if key == "u_rel_err":
            continue
        print(f"  [{name}] {key:34s} gap mean {100 * s['gap']:7.2f}% median {100 * s['gap_median']:6.2f}%  "
              f"cones {s['n_cones']:5.1f}  P {s['precision']:.2f} R {s['recall']:.2f}")


# ------------------------------------------------------------------ train
if not args.evaluate:
    log = diffusion_net.utils.EpochLog("cone_prediction", args.input_features,
                                       variant=args.train_dataset + (f"-{args.tag}" if args.tag else ""))
    train_items = [to_device(it) for it in train_set.items]
    test_items = {ds: [to_device(it) for it in s.items] for ds, s in test_sets.items()}
    opt = torch.optim.Adam(model.parameters(), lr=args.lr)
    sched = torch.optim.lr_scheduler.StepLR(opt, step_size=max(1, args.n_epoch // 4), gamma=0.5)
    rotate = "xyz" in groups
    for epoch in range(args.n_epoch):
        t0 = time.time()
        acc = {}
        for i in np.random.permutation(len(train_items)):
            it = train_items[i]
            l = losses(it, forward(it, rotate=rotate))
            opt.zero_grad()
            l["total"].backward()
            opt.step()
            for k, v in l.items():
                acc[k] = acc.get(k, 0.0) + float(v) / len(train_items)
        sched.step()
        with torch.no_grad():
            model.eval()
            te = {}
            for ds, items in test_items.items():
                tl = [losses(it, forward(it)) for it in items]
                te[ds] = {k: float(np.mean([float(x[k]) for x in tl])) for k in tl[0]}
            model.train()
        line = (f"Epoch {epoch} - Train loss {acc['total']:.4f} (rho {acc['rho']:.4f} u {acc['u']:.4f}"
                + (f" J {acc['J']:.3f}" if "J" in acc else "") + ")  "
                + "  ".join(f"Test[{ds}] rho {v['rho']:.4f} u {v['u']:.4f}" for ds, v in te.items())
                + f"  ({time.time() - t0:.1f}s)")
        if (epoch + 1) % args.eval_every == 0 or epoch == args.n_epoch - 1:
            for ds, s in test_sets.items():
                _, summ = evaluate(s)
                line += f"  Test[{ds}] gap@K40 {100 * summ['net/restricted@K40']['gap']:.2f}%"
        log.write(line)
    os.makedirs(os.path.dirname(model_path), exist_ok=True)
    torch.save(dict(state_dict=model.state_dict(), stats={k: v.cpu() for k, v in stats.items()},
                    input_features=args.input_features, args=vars(args)), model_path)
    print(" ==> saved model to " + model_path)

# ------------------------------------------------------------------ final evaluation
results = dict(args=vars(args), datasets={})
for ds, s in test_sets.items():
    print(f"\nfinal evaluation on {ds} test ({len(s)} meshes):")
    rows, summ = evaluate(s, with_baselines=True)
    print_summary(ds, summ)
    results["datasets"][ds] = dict(summary=summ, rows=rows)
os.makedirs(os.path.dirname(results_path), exist_ok=True)
with open(results_path, "w") as f:
    json.dump(results, f, indent=1, default=float)
print(" ==> results in " + results_path)
