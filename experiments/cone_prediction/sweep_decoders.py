"""Decoder settings vs. objective gap and candidate budget, on ground truth heatmaps and the training-free baselines.

    python sweep_decoders.py [--dataset faust] [--split train] [--n 6]

Used to choose the NMS radius / threshold, the prune threshold delta (LS decoder) and the dilation (restricted
decoder) on TRAINING meshes, before any network is evaluated.
"""
import argparse
import itertools

import numpy as np

from cone_dataset import ConeDataset
from mad_bridge import make_mesh, cone_heatmap, Poisson
from cone_decode import nms_candidates, dilate, decode_ls, decode_restricted, cone_metrics

if __name__ == "__main__":
    ap = argparse.ArgumentParser()
    ap.add_argument("--dataset", default="faust")
    ap.add_argument("--split", default="train")
    ap.add_argument("--n", type=int, default=6)
    args = ap.parse_args()
    ds = ConeDataset([args.dataset], args.split)
    lam = ds.lam
    items = ds.items[::max(1, len(ds.items) // args.n)][:args.n]
    meshes = []
    for it in items:
        m = make_mesh(it["verts"].numpy().astype(np.float64), it["faces"].numpy())
        meshes.append((m, it, dict(gt=it["rho"].numpy(), curv=cone_heatmap(m, m.Omega, ds.sigma)), Poisson(m)))
    radii, thrs = [0.03, 0.05, 0.08], [0.03, 0.1, 0.2]
    print("LS decoder: mean gap over meshes (and mean #candidates)")
    for src in ["gt", "curv"]:
        for r, q, d in itertools.product(radii, [0.1, 0.2], [0.3, 1.0]):
            g, nc = [], []
            for m, it, sc, P in meshes:
                C = nms_candidates(m.V, sc[src], radius=r, rel_thresh=q)
                g.append(cone_metrics(m, *decode_ls(m, C, lam, delta=d), dict(mu=it["mu"], J=it["J"]))["gap"])
                nc.append(len(C))
            print(f"  {src:5s} r={r:<5} thr={q:<5} delta={d:<4} |C|={np.mean(nc):6.1f}  gap={100 * np.mean(g):7.2f}%", flush=True)
    print("\nrestricted decoder: mean gap vs #candidates after dilation")
    for src in ["gt", "curv"]:
        for r, q, k in itertools.product(radii, thrs, [0, 1, 2]):
            g, nc = [], []
            for m, it, sc, P in meshes:
                C = dilate(m, nms_candidates(m.V, sc[src], radius=r, rel_thresh=q), k)
                g.append(cone_metrics(m, *decode_restricted(m, C, lam, P), dict(mu=it["mu"], J=it["J"]))["gap"])
                nc.append(len(C))
            print(f"  {src:5s} r={r:<5} thr={q:<5} rings={k} |C|={np.mean(nc):6.1f}  gap={100 * np.mean(g):7.2f}%", flush=True)
