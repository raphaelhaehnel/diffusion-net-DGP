"""End-to-end time of the learned pipeline on a new mesh vs. running MAD, all steps counted (no caches).

    python time_pipeline.py --load_model data/saved_models/cones_faust-hks+curv+phys.pth [--dataset faust] [--n 5] [--K 80]
"""
import os
import sys
import time
import argparse

import numpy as np
import torch
import potpourri3d as pp3d

sys.path.append(os.path.join(os.path.dirname(__file__), "../../src/"))
import diffusion_net  # noqa: E402

from mad_bridge import mesh_files, split_names, normalize_unit_area, make_mesh, physics_features, Poisson, mad  # noqa: E402
from cone_decode import nms_candidates, decode_restricted  # noqa: E402

ap = argparse.ArgumentParser()
ap.add_argument("--load_model", required=True)
ap.add_argument("--dataset", default="faust")
ap.add_argument("--n", type=int, default=5)
ap.add_argument("--K", type=int, default=80)
args = ap.parse_args()

ckpt = torch.load(args.load_model)
groups = ckpt["input_features"].split("+")
dev = torch.device("cuda")
C_in = {"xyz": 3, "hks": 16, "curv": 1, "phys": 2}
model = diffusion_net.layers.DiffusionNet(C_in=sum(C_in[g] for g in groups), C_out=2, C_width=ckpt["args"]["width"],
                                          N_block=ckpt["args"]["n_block"], outputs_at="vertices", dropout=False).to(dev)
model.load_state_dict(ckpt["state_dict"])
model.eval()
st = {k: v.to(dev) for k, v in ckpt["stats"].items()}
lam = ckpt["args"]["lam"]

names = split_names(args.dataset, "test")[:args.n]
files = {os.path.splitext(os.path.basename(f))[0]: f for f in mesh_files(args.dataset)}
T = []
for name in names:
    V, F = pp3d.read_mesh(files[name])
    F = np.asarray(F, dtype=np.int64)
    V = normalize_unit_area(np.asarray(V, dtype=np.float64), F)
    t = {}
    t0 = time.time(); m = make_mesh(V, F); r = mad(m, lam=lam); t["MAD"] = time.time() - t0
    t0 = time.time()
    verts, faces = torch.tensor(V, dtype=torch.float32), torch.tensor(F)
    frames, mass, L, evals, evecs, gX, gY = diffusion_net.geometry.compute_operators(verts, faces, k_eig=128)
    t["operators (eigs, gradients)"] = time.time() - t0
    t0 = time.time()
    m = make_mesh(V, F)
    P = Poisson(m)
    u0, phi0 = physics_features(m, P)
    feats = {"xyz": verts, "hks": diffusion_net.geometry.compute_hks_autoscale(evals, evecs, 16),
             "curv": torch.tensor(np.arcsinh(m.Omega / m.M / (4 * np.pi)), dtype=torch.float32)[:, None],
             "phys": torch.tensor(np.stack([u0, phi0 / lam], 1), dtype=torch.float32)}
    x = torch.cat([feats[g] for g in groups], 1).to(dev)
    t["features (incl. factorizing L)"] = time.time() - t0
    t0 = time.time()
    with torch.no_grad():
        out = model((x - st["x_mean"]) / st["x_std"], mass.to(dev), L=L.to(dev), evals=evals.to(dev), evecs=evecs.to(dev),
                    gradX=gX.to(dev), gradY=gY.to(dev), faces=faces.to(dev)) * st["t_std"]
    torch.cuda.synchronize()
    rho = out[:, 0].cpu().numpy()
    t["network"] = time.time() - t0
    t0 = time.time()
    mu, u, J = decode_restricted(m, nms_candidates(m.V, rho, max_count=args.K), lam, P)
    t["decode (NMS + restricted MAD)"] = time.time() - t0
    T.append(t)
    print(name, {k: round(v, 3) for k, v in t.items()}, flush=True)

print(f"\nmean over {len(T)} meshes ({args.dataset}, K = {args.K}):")
for k in T[0]:
    print(f"  {k:32s} {np.mean([t[k] for t in T]):6.2f} s")
print(f"  {'learned pipeline total':32s} {np.mean([sum(v for k, v in t.items() if k != 'MAD') for t in T]):6.2f} s")
