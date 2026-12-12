"""Sanity checks of the decoders on the labels themselves (no network), plus the training-free baselines.

    python check_decoders.py [--dataset faust] [--split test] [--n 5]

  * restricted MAD on MAD's own support must give gap 0 (tests the reduced lasso);
  * the ground-truth heatmap through both decoders gives the best a perfect network could do;
  * baselines: the same decoders on heat-smoothed curvature, and on |phi0| (no learning).
"""
import argparse
import time

import numpy as np

from cone_dataset import ConeDataset
from mad_bridge import make_mesh, cone_heatmap, Poisson
from cone_decode import nms_candidates, dilate, decode_ls, decode_restricted, cone_metrics


def run(m, item, score, lam, rings, label):
    C = nms_candidates(m.V, score)
    t0 = time.time()
    r1 = cone_metrics(m, *decode_ls(m, C, lam), label)
    t1 = time.time()
    r2 = cone_metrics(m, *decode_restricted(m, dilate(m, C, rings), lam), label)
    t2 = time.time()
    return len(C), r1, r2, t1 - t0, t2 - t1


if __name__ == "__main__":
    ap = argparse.ArgumentParser()
    ap.add_argument("--dataset", default="faust")
    ap.add_argument("--split", default="test")
    ap.add_argument("--n", type=int, default=5)
    ap.add_argument("--rings", type=int, default=1)
    args = ap.parse_args()
    ds = ConeDataset([args.dataset], args.split)
    lam = ds.lam
    fmt = lambda r: f"gap {100 * r['gap']:7.2f}%  cones {r['n_cones']:3d}  P {r['precision']:.2f} R {r['recall']:.2f}"
    for item in ds.items[:args.n]:
        m = make_mesh(item["verts"].numpy().astype(np.float64), item["faces"].numpy())
        label = dict(mu=item["mu"], J=item["J"])
        print(f"\n{item['name']}: MAD J={item['J']:.4f}, raw cone vertices={int((item['mu'] != 0).sum())}, merged={len(item['cones'])}")
        t0 = time.time()
        mu, u, J = decode_restricted(m, np.flatnonzero(item["mu"]), lam)
        print(f"  restricted MAD on MAD's support:          gap {100 * (J / item['J'] - 1):.5f}%  ({time.time() - t0:.1f}s)")
        sources = [("ground-truth heatmap", item["rho"].numpy()),
                   ("baseline: smoothed curvature", cone_heatmap(m, m.Omega, ds.sigma)),
                   ("baseline: |phi0|", item["feat_phys"][:, 1].numpy())]
        for name, score in sources:
            nC, r1, r2, t1, t2 = run(m, item, score, lam, args.rings, label)
            print(f"  {name:30s} |C|={nC:3d}  LS: {fmt(r1)} ({t1:.1f}s) | restricted: {fmt(r2)} ({t2:.1f}s)")
