"""Ground truth for cone prediction: raw MAD output at a fixed lambda (per unit area) for every mesh of a dataset.

    python generate_mad_labels.py --dataset faust --lam 0.01 [--workers 4] [--overwrite]

Writes data/labels/<dataset>_lam<lam>/<mesh name>.npz with
    V (unit area, centered), F, lam, u, phi, mu (raw, per vertex), cones / angles (edge clusters merged, for display
    and F1 only), J (MAD objective), n_solves, time, chi.
"""
import os
import argparse
import time
from multiprocessing import Pool

os.environ.setdefault("OMP_NUM_THREADS", "1")   # MAD's SuperLU is single-threaded; keep BLAS from oversubscribing
import numpy as np
import potpourri3d as pp3d

from mad_bridge import DATASETS, mesh_files, normalize_unit_area, make_mesh, mad, extract_cones, mad_objective, BASE


def label_dir(dataset, lam):
    return os.path.join(BASE, "data", "labels", f"{dataset}_lam{lam:g}")


def label_one(args):
    path, out, lam = args
    V, F = pp3d.read_mesh(path)
    V = normalize_unit_area(np.asarray(V, dtype=np.float64), np.asarray(F, dtype=np.int64))
    F = np.asarray(F, dtype=np.int64)
    m = make_mesh(V, F)
    t0 = time.time()
    r = mad(m, lam=lam)
    cones, angles, _ = extract_cones(m, r.mu)
    J = mad_objective(m, r.u, r.mu, lam)
    np.savez_compressed(out, V=V, F=F, lam=lam, u=r.u, phi=r.phi, mu=r.mu, cones=cones, angles=angles, J=J,
                        n_solves=r.n_linear_solves, time=time.time() - t0, chi=m.chi)
    return os.path.basename(out), m.nv, int((r.mu != 0).sum()), len(cones), J, time.time() - t0


if __name__ == "__main__":
    ap = argparse.ArgumentParser()
    ap.add_argument("--dataset", required=True, choices=sorted(DATASETS))
    ap.add_argument("--lam", type=float, default=0.01, help="MAD cone penalty per unit area (default 0.01)")
    ap.add_argument("--workers", type=int, default=4)
    ap.add_argument("--overwrite", action="store_true")
    args = ap.parse_args()

    d = label_dir(args.dataset, args.lam)
    os.makedirs(d, exist_ok=True)
    jobs = []
    for f in mesh_files(args.dataset):
        out = os.path.join(d, os.path.splitext(os.path.basename(f))[0] + ".npz")
        if args.overwrite or not os.path.exists(out):
            jobs.append((f, out, args.lam))
    print(f"{args.dataset}: {len(jobs)} meshes to label at lambda = {args.lam:g} -> {d}")
    t0 = time.time()
    with Pool(args.workers) as pool:
        for name, nv, raw, merged, J, dt in pool.imap_unordered(label_one, jobs):
            print(f"  {name:16s} nv={nv:6d} raw cones={raw:4d} merged={merged:3d} J={J:.4f} {dt:5.1f}s", flush=True)
    print(f"done in {time.time() - t0:.0f}s")
