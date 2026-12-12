"""Dataset for cone prediction: per mesh, DiffusionNet operators, input features and the regression targets built
from the raw MAD labels (see generate_mad_labels.py).

Input feature groups (concatenated in the order given, e.g. "hks+curv+phys"):
  xyz  - unit-area positions (3)
  hks  - 16 autoscaled heat kernel signatures (intrinsic)
  curv - asinh(K / 4pi), K = angle defect / vertex area (Gaussian curvature density) (1)
  phys - u0 and phi0 / lam: scale factor and adjoint with NO cones, two Poisson solves (2)
Targets (2 channels):
  rho  - signed cone heatmap (M + sigma^2 L)^-1 mu, scaled so a cone of angle a peaks at about a
  u    - MAD's log conformal scale factor
"""
import os
import sys

import numpy as np
import torch
from torch.utils.data import Dataset

sys.path.append(os.path.join(os.path.dirname(__file__), "../../src/"))
import diffusion_net  # noqa: E402

from mad_bridge import BASE, split_names, make_mesh, physics_features, cone_heatmap, Poisson  # noqa: E402
from generate_mad_labels import label_dir  # noqa: E402

FEATURE_DIMS = {"xyz": 3, "hks": 16, "curv": 1, "phys": 2}


def parse_features(spec):
    groups = spec.split("+")
    for g in groups:
        if g not in FEATURE_DIMS:
            raise ValueError(f"unknown feature group {g!r}; choose from {sorted(FEATURE_DIMS)}")
    return groups


class ConeDataset(Dataset):
    """One item per mesh. `datasets` is a list like ['faust'] or ['faust', 'scape']; split in train / test / all."""

    def __init__(self, datasets, split, lam=0.01, sigma=0.03, k_eig=128, op_cache_dir=None, use_cache=True):
        self.lam, self.sigma, self.k_eig = lam, sigma, k_eig
        op_cache_dir = op_cache_dir or os.path.join(BASE, "data", "op_cache")
        self.items = []
        for ds in datasets:
            cache = os.path.join(BASE, "data", "cache", f"{ds}_{split}_lam{lam:g}_sig{sigma:g}_k{k_eig}.pt")
            if use_cache and os.path.exists(cache):
                print(f"loading {ds}/{split} from {cache}")
                self.items += torch.load(cache)
                continue
            items = []
            names = split_names(ds, split)
            print(f"building {ds}/{split}: {len(names)} meshes")
            for name in names:
                items.append(self._build(ds, name, op_cache_dir))
            os.makedirs(os.path.dirname(cache), exist_ok=True)
            torch.save(items, cache)
            self.items += items

    def _build(self, ds, name, op_cache_dir):
        lab = np.load(os.path.join(label_dir(ds, self.lam), name + ".npz"))
        V, F = lab["V"], lab["F"]
        m = make_mesh(V, F)
        P = Poisson(m)
        u0, phi0 = physics_features(m, P)
        verts = torch.tensor(V, dtype=torch.float32)
        faces = torch.tensor(F, dtype=torch.int64)
        frames, mass, L, evals, evecs, gradX, gradY = diffusion_net.geometry.get_operators(
            verts, faces, k_eig=self.k_eig, op_cache_dir=op_cache_dir)
        hks = diffusion_net.geometry.compute_hks_autoscale(evals, evecs, 16)
        K = m.Omega / m.M
        f32 = lambda a: torch.tensor(np.asarray(a), dtype=torch.float32)
        return dict(
            dataset=ds, name=name, verts=verts, faces=faces, frames=frames, mass=mass, L=L, evals=evals, evecs=evecs,
            gradX=gradX, gradY=gradY,
            feat_hks=hks, feat_curv=f32(np.arcsinh(K / (4 * np.pi)))[:, None],
            feat_phys=torch.stack([f32(u0), f32(phi0 / self.lam)], dim=1),
            rho=f32(cone_heatmap(m, lab["mu"], self.sigma)), u=f32(lab["u"]),
            omega=f32(m.Omega), mu=lab["mu"], phi=lab["phi"], J=float(lab["J"]),
            cones=lab["cones"], angles=lab["angles"])

    def __len__(self):
        return len(self.items)

    def __getitem__(self, i):
        return self.items[i]


def input_features(item, groups, rotate=False):
    feats = []
    for g in groups:
        if g == "xyz":
            x = item["verts"]
            if rotate:
                x = diffusion_net.utils.random_rotate_points(x)
            feats.append(x)
        else:
            feats.append(item["feat_" + g])
    return torch.cat(feats, dim=1)
