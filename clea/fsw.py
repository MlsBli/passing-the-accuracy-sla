"""FSW (Park, Kim & Whang, KDD 2026) parts both suites share: last-layer per-sample gradients, the group
vectors, the sample-weight LP and its padding. The derivation lives in clea/bios/fsw.py."""

import itertools

import numpy as np
import scipy.sparse as sp
import torch
import torch.nn.functional as F
from scipy.optimize import linprog


@torch.no_grad()
def sample_stats(penultimate, head, X_t, y_t, device, batch_size=1024):
    """(loss [N], b_i = p_i − onehot(y_i) [N, C], penultimate h_i [N, H]); the caller sets eval mode."""
    losses, Bs, Hs = [], [], []
    for i in range(0, len(X_t), batch_size):
        xb = X_t[i:i + batch_size].to(device)
        yb = y_t[i:i + batch_size].to(device)
        h = penultimate(xb)
        logits = head(h)
        losses.append(F.cross_entropy(logits, yb, reduction="none").cpu())
        p = F.softmax(logits, dim=1)
        Bs.append((p - F.one_hot(yb, num_classes=logits.shape[1]).to(p.dtype)).cpu())
        Hs.append(h.cpu())
    return torch.cat(losses), torch.cat(Bs), torch.cat(Hs)


def group_vectors(loss, B, H, y, s, classes):
    """{(c, z): (mean loss, beta [C], W [C, H])}, the group gradient [mean b_i, BᵀH/n]; empty cells absent."""
    out = {}
    for c, z in itertools.product(classes, (0, 1)):
        m = (y == c) & (s == z)
        n = int(m.sum())
        if n:
            Bg, Hg = B[m], H[m]
            out[(c, z)] = (loss[m].mean().item(), Bg.mean(0), Bg.T @ Hg / n)
    return out


def lp_rows(groups, ordered, alpha, B_c, H_c):
    """(A [K, m], b [K], C [K, m], d [K]) before lambda scaling: per-class group-loss gaps and sums."""
    n = len(ordered)
    # Factored: <[beta, W], g_i> = beta·b_i + b_iᵀ(W h_i), ‖g_i‖ = ‖b_i‖·sqrt(1 + ‖h_i‖²).
    g_norm = (B_c.norm(dim=1) * (1.0 + H_c.pow(2).sum(1)).sqrt()).clamp_min(1e-12)

    def dots(beta, W):
        return (B_c @ beta + ((H_c @ W.T) * B_c).sum(1)) / g_norm

    A_rows, b_vec, C_rows, d_vec = [], [], [], []
    for c in ordered:
        l0, beta0, W0 = groups[(c, 0)]
        l1, beta1, W1 = groups[(c, 1)]
        nrm0 = torch.sqrt(beta0.pow(2).sum() + W0.pow(2).sum()).clamp_min(1e-12)
        nrm1 = torch.sqrt(beta1.pow(2).sum() + W1.pow(2).sum()).clamp_min(1e-12)
        beta0, W0 = beta0 / nrm0, W0 / nrm0
        beta1, W1 = beta1 / nrm1, W1 / nrm1
        b_vec.append((l0 - l1) / 2.0)
        A_rows.append(alpha * (dots(beta0, W0) - dots(beta1, W1)) / 2.0)
        d_vec.append((l0 + l1) / 2.0)
        C_rows.append(alpha * (dots(beta0, W0) + dots(beta1, W1)) / 2.0)
    A = (torch.stack(A_rows) / n).double().numpy()
    b = np.asarray(b_vec, dtype=np.float64) / n
    return A, b, torch.stack(C_rows).double().numpy(), np.asarray(d_vec, dtype=np.float64)


def pad_to_batches(idx, pool, batch_size, rng):
    """idx padded to whole batches with samples drawn from pool, which only stabilize BatchNorm (reference
    trick); with drop_last, true only when padding cannot prevent a size-1 final batch."""
    take = min((-len(idx)) % batch_size, len(pool))
    if take:
        idx = np.concatenate([idx, rng.choice(pool, take, replace=False)])
    return idx, len(idx) % batch_size == 1 and len(idx) > batch_size


def solve_lp(A, b, C, d):
    """x: [m] float32 = argmin sum|Ax - b| + sum(d - Cx) s.t. 0<=x<=1, Cx<=d; uniform if the LP fails.
    Matches the reference cplex_solver.absolute_and_nonabsolute_minsum_LP_solver_v1."""
    K, m = A.shape
    # Variables: [x (m), u (K)], u_j = |A_j x - b_j| via two inequalities.
    cost = np.concatenate([-C.sum(0), np.ones(K)])
    A_ub = sp.vstack([
        sp.hstack([sp.csr_matrix(A),  -sp.eye(K)]),   # Ax - u <= b
        sp.hstack([sp.csr_matrix(-A), -sp.eye(K)]),   # -Ax - u <= -b
        sp.hstack([sp.csr_matrix(C),  sp.csr_matrix((K, K))]),  # Cx <= d
    ], format="csr")
    b_ub = np.concatenate([b, -b, d])
    res = linprog(cost, A_ub=A_ub, b_ub=b_ub,
                  bounds=[(0.0, 1.0)] * m + [(0.0, None)] * K,
                  method="highs")
    if not res.success:
        print(f"    [fsw] LP failed ({res.message}); using uniform weights")
        return np.ones(m, dtype=np.float32)
    return res.x[:m].astype(np.float32)


def weight_summary(w, keep, s):
    return {
        "kept": int(keep.sum()), "total": len(w),
        "mean_w_s0": float(w[s == 0].mean()) if (s == 0).any() else float("nan"),
        "mean_w_s1": float(w[s == 1].mean()) if (s == 1).any() else float("nan"),
    }
