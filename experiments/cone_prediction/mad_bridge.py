"""Glue between DiffusionNet and the MAD solver (Soliman, Slepcev & Crane 2018) in the sibling repo optimal-cones-MAD.

Conventions used everywhere in this experiment:
  * meshes are normalized to unit area and centered at the area-weighted centroid, so lambda is "per unit area";
  * MAD runs on the same cotan Laplacian DiffusionNet uses (potpourri3d, denom_eps=1e-10). It equals MAD's own cotan
    Laplacian on good meshes and does not break on degenerate triangles;
  * labels are RAW MAD output at a fixed lambda (no small-cone threshold, no least-squares re-solve of the angles).
"""
import os
import sys

import numpy as np
import scipy.sparse as sp
import scipy.sparse.linalg as spla
import potpourri3d as pp3d

MAD_ROOT = os.environ.get("MAD_ROOT", os.path.join(os.path.dirname(os.path.abspath(__file__)), "../../../optimal-cones-MAD"))
sys.path.insert(0, os.path.abspath(MAD_ROOT))
from mad.mesh import Mesh, face_areas  # noqa: E402
from mad.solver import mad, extract_cones, angles_for_positions  # noqa: E402

BASE = os.path.dirname(os.path.abspath(__file__))
FC_DATA = os.path.join(BASE, "..", "functional_correspondence", "data")

# name -> (mesh directory, number of train meshes). Files are taken in sorted order and the first n_train are the
# training set, as in functional_correspondence (FAUST 80/20; SCAPE 51/20, its numbering skips mesh051).
DATASETS = {
    "faust": (os.path.join(FC_DATA, "faust", "off_2"), 80),
    "scape": (os.path.join(FC_DATA, "scape", "off_2"), 51),
}


def mesh_files(dataset):
    d, _ = DATASETS[dataset]
    return [os.path.join(d, f) for f in sorted(os.listdir(d)) if f.endswith(".off")]


def split_names(dataset, split):
    """split in {'train', 'test', 'all'} -> list of mesh names (file stems)."""
    files = mesh_files(dataset)
    n_train = DATASETS[dataset][1]
    if split == "train":
        files = files[:n_train]
    elif split == "test":
        files = files[n_train:]
    return [os.path.splitext(os.path.basename(f))[0] for f in files]


def normalize_unit_area(V, F):
    A = face_areas(V, F)
    w = np.zeros(len(V))
    for k in range(3):
        np.add.at(w, F[:, k], A / 3.0)
    c = (w[:, None] * V).sum(0) / w.sum()
    return (V - c) / np.sqrt(A.sum())


def make_mesh(V, F):
    """MAD Mesh on an already unit-area mesh, with DiffusionNet's (potpourri3d) cotan Laplacian and vertex areas."""
    m = Mesh(V, F, normalize_area=False)
    m.L = sp.csr_matrix(pp3d.cotan_laplacian(V, F, denom_eps=1e-10))
    m.M = np.asarray(pp3d.vertex_areas(V, F), dtype=np.float64)
    m.area = m.M.sum()
    return m


def mad_objective(m, u, mu, lam):
    """J = 1/2 int u^2 + lam * sum |mu| (what MAD minimizes)."""
    return 0.5 * float(u @ (m.M * u)) + lam * float(np.abs(mu).sum())


class Poisson:
    """Factorized solver for L x = r. Closed surface: r is projected to zero mean (r - M * sum(r)/sum(M)) and x is
    normalized to sum(M x) = 0. Open surface: x = 0 on the boundary (r is read on interior vertices)."""

    def __init__(self, m):
        self.m = m
        self.I = np.flatnonzero(~m.bmask)
        L = m.L[self.I][:, self.I]
        if m.closed:
            Mv = m.M
            K = sp.bmat([[L, sp.csr_matrix(Mv[:, None])], [sp.csr_matrix(Mv[None, :]), None]], format="csc")
        else:
            K = L.tocsc()
        self.lu = spla.splu(K, permc_spec="COLAMD")

    def solve(self, r):
        """r: (nv,) or (nv, k). Returns x of the same shape."""
        m, I = self.m, self.I
        one = r.ndim == 1
        R = r[:, None] if one else r
        R = R[I]
        if m.closed:
            R = R - m.M[:, None] * (R.sum(0, keepdims=True) / m.M.sum())
            R = np.vstack([R, np.zeros((1, R.shape[1]))])
            X = self.lu.solve(R)[:-1]
        else:
            X = np.zeros((m.nv, R.shape[1]))
            X[I] = self.lu.solve(R)
        return X[:, 0] if one else X


def physics_features(m, P=None):
    """Training-free proxies (plan 02, Sec. 3.3): u0 = scale factor with NO cones (curvature uniformized to its mean),
    phi0 = its adjoint (L phi0 = M u0). Two sparse solves."""
    P = P or Poisson(m)
    u0 = P.solve(m.Omega)
    phi0 = P.solve(m.M * u0)
    return u0, phi0


def cone_heatmap(m, mu, sigma, steps=4):
    """Signed cone density: heat diffusion of the cone angles mu for time t = sigma^2 (unit-area units, so it does
    not depend on the resolution), with `steps` implicit Euler steps (one step has a log-singular kernel; four are
    close to a Gaussian). Scaled by 4 pi t, so a single cone of angle a peaks at about a."""
    t = sigma ** 2
    lu = spla.splu((sp.diags(m.M) + (t / steps) * m.L).tocsc())
    x = np.asarray(mu, dtype=np.float64)
    for _ in range(steps):
        x = lu.solve(x)
        if _ < steps - 1:
            x = m.M * x
    return x * (4 * np.pi * t)
