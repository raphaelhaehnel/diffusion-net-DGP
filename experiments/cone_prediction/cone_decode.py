"""Turn a predicted per-vertex cone heatmap into cones, and score them against MAD (plan 02, Sec. 4.4 and 4.6).

Decoders (both produce a valid cone metric: u solves L u = Omega - mu exactly for the returned mu):
  * decode_ls          - "net + 1 solve": NMS candidates, least-squares angles, prune small cones, re-solve.
  * decode_restricted  - "net + restricted MAD": MAD with cones allowed only on the candidates (optionally dilated by
                          k rings). Reduced to a dense |C|-variable lasso: one factorization of L, |C| back-solves.
                          If the candidates contain MAD's support, the result is MAD's global optimum.
Metrics: objective gap J/J_MAD - 1 (primary), cone count, Theta, distortion int u^2, and precision / recall of the
cones against MAD's raw cone vertices within a Euclidean radius (unit-area units).
"""
import numpy as np
import scipy.sparse as sp
from scipy.spatial import cKDTree

from mad_bridge import Poisson, angles_for_positions, extract_cones, mad_objective


# ---------------------------------------------------------------- candidates
def nms_candidates(V, score, radius=0.03, rel_thresh=0.0, max_count=None, tree=None):
    """Greedy non-maximum suppression on |score|: take the strongest vertex, suppress everything within `radius`,
    repeat. Stops at max_count candidates (a fixed budget, used to compare methods fairly) or when |score| drops to
    rel_thresh * max|score|. A relative threshold tends to drop saddle cones, whose peaks are weaker."""
    a = np.abs(score)
    tree = tree or cKDTree(V)
    keep = []
    order = np.argsort(-a)
    taken = np.zeros(len(V), dtype=bool)
    thr = rel_thresh * a.max()
    for i in order:
        if a[i] <= thr or (max_count is not None and len(keep) >= max_count):
            break
        if taken[i]:
            continue
        keep.append(i)
        taken[tree.query_ball_point(V[i], radius)] = True
    return np.asarray(keep, dtype=np.int64)


def vertex_graph(F, nv):
    E = np.concatenate([F[:, [0, 1]], F[:, [1, 2]], F[:, [2, 0]]])
    G = sp.coo_matrix((np.ones(len(E)), (E[:, 0], E[:, 1])), shape=(nv, nv)).tocsr()
    return ((G + G.T) > 0).astype(np.float64)


def dilate(m, C, rings):
    if rings <= 0:
        return np.asarray(C)
    G = vertex_graph(m.F, m.nv)
    x = np.zeros(m.nv)
    x[C] = 1
    for _ in range(rings):
        x = x + G @ x
    return np.flatnonzero(x > 0)


# ---------------------------------------------------------------- decoders
def decode_ls(m, C, lam, delta=0.3, max_rounds=5):
    """Least-squares angles at the candidate positions (min int u^2), then drop cones with |angle| < delta and
    re-solve. Closed surfaces need no boundary condition; open ones use u = 0 on the boundary, like the labels."""
    C = np.asarray(C)[~m.bmask[C]]
    bnd = "free" if m.closed else "dirichlet"
    for rnd in range(max_rounds + 1):
        if len(C) == 0:
            break
        ang, u = angles_for_positions(m, C, boundary=bnd)
        keep = np.abs(ang) >= delta
        if keep.all() or rnd == max_rounds:
            break
        C = C[keep]
    mu = np.zeros(m.nv)
    if len(C) == 0:
        u = Poisson(m).solve(m.Omega)    # no cones (only possible on an open surface)
        return mu, u, mad_objective(m, u, mu, lam)
    mu[C] = ang
    return mu, u, mad_objective(m, u, mu, lam)


def _lasso_eq(Q, q, lam, s=None, iters=4000, tol=1e-10):
    """min 1/2 x'Qx - q'x + lam |x|_1  (s.t. sum x = s if s is not None), ADMM + exact polish on the support."""
    n = len(q)
    rho = max(np.mean(np.diag(Q)), 1e-12)
    Kinv = np.linalg.inv(Q + rho * np.eye(n))
    one = np.ones(n)
    Kone = Kinv @ one
    z = np.zeros(n)
    w = np.zeros(n)
    for it in range(iters):
        b = q + rho * (z - w)
        x = Kinv @ b
        if s is not None:
            nu = (one @ x - s) / (one @ Kone)
            x = x - nu * Kone
        z_old = z
        z = np.sign(x + w) * np.maximum(np.abs(x + w) - lam / rho, 0.0)
        w = w + x - z
        if it % 50 == 0 and np.linalg.norm(x - z) < tol * (1 + np.linalg.norm(z)) and \
                np.linalg.norm(z - z_old) < tol * (1 + np.linalg.norm(z)):
            break
    # polish: exact KKT solve on the support with fixed signs (Q_SS x_S + nu 1 = q_S - lam sgn)
    S = np.flatnonzero(z != 0)
    if len(S) == 0:
        return z
    sg = np.sign(z[S])
    QS = Q[np.ix_(S, S)]
    if s is not None:
        A = np.block([[QS, np.ones((len(S), 1))], [np.ones((1, len(S))), np.zeros((1, 1))]])
        sol = np.linalg.lstsq(A, np.concatenate([q[S] - lam * sg, [s]]), rcond=None)[0]
        xS = sol[:-1]
    else:
        xS = np.linalg.lstsq(QS, q[S] - lam * sg, rcond=None)[0]
    if np.all(np.sign(xS) == sg):
        out = np.zeros(n)
        out[S] = xS
        return out
    return x if s is not None else z      # x satisfies the sum constraint exactly


def decode_restricted(m, C, lam, P=None):
    """MAD restricted to cones on the vertex set C. Returns (mu, u, J)."""
    C = np.unique(np.asarray(C))
    C = C[~m.bmask[C]]
    P = P or Poisson(m)
    a = P.solve(m.Omega)                        # u for mu = 0 (closed: Omega projected to zero sum)
    E = np.zeros((m.nv, len(C)))
    E[C, np.arange(len(C))] = 1.0
    B = P.solve(E)                              # u = a - B mu_C  (valid when sum mu = sum Omega on closed surfaces)
    MB = m.M[:, None] * B
    Q = B.T @ MB
    q = MB.T @ a
    s = float(m.Omega.sum()) if m.closed else None
    x = _lasso_eq(Q, q, lam, s)
    mu = np.zeros(m.nv)
    mu[C] = x
    u = a - B @ x
    return mu, u, mad_objective(m, u, mu, lam)


# ---------------------------------------------------------------- metrics
def cone_metrics(m, mu, u, J, label, radius=0.05, tree=None):
    """label: dict with raw MAD 'mu' and 'J'. Precision: share of predicted (merged) cones within `radius` of a raw MAD
    cone vertex; recall: share of MAD's total |mu| that lies within `radius` of a predicted cone."""
    tree = tree or cKDTree(m.V)
    pc, _, _ = extract_cones(m, mu)
    gt = np.flatnonzero(label["mu"])
    out = dict(gap=J / label["J"] - 1, J=J, n_cones=len(pc), theta=float(np.abs(mu).sum()),
               dist=float(u @ (m.M * u)))
    if len(pc) == 0 or len(gt) == 0:
        out.update(precision=0.0, recall=0.0)
        return out
    d_pred = cKDTree(m.V[gt]).query(m.V[pc])[0]
    d_gt = cKDTree(m.V[pc]).query(m.V[gt])[0]
    w = np.abs(label["mu"][gt])
    out.update(precision=float((d_pred <= radius).mean()), recall=float(w[d_gt <= radius].sum() / w.sum()))
    return out
