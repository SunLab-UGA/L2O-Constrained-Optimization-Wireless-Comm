"""
WMMSE (Weighted Minimum Mean Square Error) algorithm for WSR maximization
in MISO downlink beamforming.

System model:
  - K=3 single-antenna users, M=20 antenna BS
  - Channel: h_k (M x 1 complex)
  - Beamformer: v_k (M x 1 complex)
  - Power constraint: sum_k ||v_k||^2 <= P_max
  - QoS constraint: log2(1 + SINR_k) >= r_k
  - Objective: max WSR = sum_k f_k * log2(1 + SINR_k)

WMMSE Reference:
  Q. Shi, M. Razaviyayn, Z.-Q. Luo and C. He,
  "An Iteratively Weighted MMSE Approach to Distributed Sum-Utility
   Maximization for a MIMO Interfering Broadcast Channel,"
  IEEE Trans. Signal Processing, 2011.
"""

import numpy as np
import cvxpy as cp
import time
import torch
from data_loading import data_loading_OOD
import os

current_path = os.path.dirname(os.path.abspath(__file__))
os.chdir(current_path)

K = 3  # number of users


# ============================================================
# Helper functions
# ============================================================

def compute_sinr(h_list, v_list, sigma):
    """Compute SINR for each user.

    Args:
        h_list: list of K channel vectors, each (M,) complex
        v_list: list of K beamforming vectors, each (M,) complex
        sigma:  noise power (scalar)

    Returns:
        sinr: array of K SINR values
    """
    sinr = np.zeros(K)
    for k in range(K):
        signal = np.abs(h_list[k].conj() @ v_list[k]) ** 2
        interference = sum(
            np.abs(h_list[k].conj() @ v_list[j]) ** 2
            for j in range(K) if j != k
        )
        sinr[k] = np.real(signal / (interference + sigma))
    return sinr


def compute_wsr(h_list, v_list, f_list, sigma):
    """Compute Weighted Sum Rate."""
    sinr = compute_sinr(h_list, v_list, sigma)
    wsr = sum(f_list[k] * np.log2(1 + sinr[k]) for k in range(K))
    return float(np.real(wsr))


def check_qos(h_list, v_list, r_list, sigma):
    """Check QoS (minimum rate) constraints.

    Returns:
        satisfied: bool, True if all QoS constraints are met
        rates:     list of achieved rates for each user
    """
    sinr = compute_sinr(h_list, v_list, sigma)
    rates = [np.log2(1 + sinr[k]) for k in range(K)]
    satisfied = all(rates[k] >= r_list[k] - 1e-6 for k in range(K))
    return satisfied, rates


def check_power(v_list, P_max):
    """Check power constraint."""
    total_power = sum(np.linalg.norm(v_list[k]) ** 2 for k in range(K))
    return total_power <= P_max + 1e-6, float(np.real(total_power))


# ============================================================
# WMMSE – cvxpy beamformer update
# ============================================================

def wmmse_cvxpy(h_list, f_list, sigma, P_max,
                max_iter=100, tol=1e-5):
    """WMMSE algorithm with cvxpy-based beamformer update.

    The beamformer update sub-problem is a convex QCQP:
        min  sum_j v_j^H A v_j  -  2 Re(b_k^H v_k)
        s.t. sum_k ||v_k||^2 <= P_max
    where
        A   = sum_k f_k w_k |u_k|^2 h_k h_k^H   (Hermitian PSD)
        b_k = f_k w_k conj(u_k) h_k

    Args:
        h_list:   list of K channel vectors (M,) complex
        f_list:   list of K user weights (scalar)
        sigma:    noise power (scalar)
        P_max:    total power budget (scalar)
        max_iter: max WMMSE iterations
        tol:      relative WSR convergence tolerance

    Returns:
        v_list: optimized beamforming vectors
        wsr:    achieved WSR
        iters:  number of iterations used
    """
    M = h_list[0].shape[0]

    # ---------- initialise: MRT with equal power ----------
    v_list = []
    for k in range(K):
        v_k = h_list[k] / np.linalg.norm(h_list[k]) * np.sqrt(P_max / K)
        v_list.append(v_k.copy())

    wsr_prev = compute_wsr(h_list, v_list, f_list, sigma)

    for it in range(max_iter):
        # ---- Step 1: MMSE receivers u_k (scalar) ----
        u_list = []
        for k in range(K):
            total = sum(
                np.abs(h_list[k].conj() @ v_list[j]) ** 2
                for j in range(K)
            ) + sigma
            u_k = (h_list[k].conj() @ v_list[k]) / total
            u_list.append(u_k)

        # ---- Step 2: MSE weights w_k ----
        w_list = []
        for k in range(K):
            e_k = 1.0 - np.conj(u_list[k]) * (h_list[k].conj() @ v_list[k])
            w_k = np.real(1.0 / e_k)
            w_list.append(float(w_k))

        # ---- Step 3: beamformer update via cvxpy ----
        # Build A (M x M Hermitian PSD) and b_k vectors
        A = np.zeros((M, M), dtype=complex)
        b_vecs = []
        for k in range(K):
            A += (f_list[k] * w_list[k] * np.abs(u_list[k]) ** 2
                  * np.outer(h_list[k], h_list[k].conj()))
            b_vecs.append(
                f_list[k] * w_list[k] * np.conj(u_list[k]) * h_list[k]
            )
        # enforce Hermitian
        A = (A + A.conj().T) / 2.0

        # cvxpy variables
        v_vars = [cp.Variable(M, complex=True) for _ in range(K)]

        # objective: sum_j v_j^H A v_j - 2 Re(b_k^H v_k)
        obj = 0
        for j in range(K):
            obj += cp.real(cp.quad_form(v_vars[j], A))
            obj -= 2.0 * cp.real(b_vecs[j].conj() @ v_vars[j])

        # power constraint
        power_expr = sum(
            cp.sum_squares(cp.abs(v_vars[j])) for j in range(K)
        )
        constraints = [power_expr <= P_max]

        prob = cp.Problem(cp.Minimize(obj), constraints)
        prob.solve(solver=cp.SCS, warm_start=True, verbose=False)

        if prob.status not in ['optimal', 'optimal_inaccurate']:
            print(f"  [WMMSE-cvxpy] iter {it}: solver status = {prob.status}")
            break

        v_list = [v_vars[j].value for j in range(K)]

        # project onto power constraint (SCS may slightly violate)
        total_pwr = sum(np.linalg.norm(v_list[k]) ** 2 for k in range(K))
        if total_pwr > P_max:
            scale = np.sqrt(P_max / total_pwr)
            v_list = [v_list[k] * scale for k in range(K)]

        # ---- convergence check ----
        wsr = compute_wsr(h_list, v_list, f_list, sigma)
        if abs(wsr - wsr_prev) / max(abs(wsr_prev), 1e-10) < tol:
            return v_list, wsr, it + 1
        wsr_prev = wsr

    return v_list, wsr_prev, max_iter


# ============================================================
# WMMSE – closed-form beamformer update  (for speed comparison)
# ============================================================

def wmmse_closed_form(h_list, f_list, sigma, P_max,
                      max_iter=100, tol=1e-5):
    """WMMSE with closed-form beamformer update + bisection.

    Beamformer:
        v_k = (A + lambda I)^{-1} b_k
    where lambda >= 0 is found by bisection on the power constraint.
    """
    M = h_list[0].shape[0]

    # initialise: MRT
    v_list = []
    for k in range(K):
        v_k = h_list[k] / np.linalg.norm(h_list[k]) * np.sqrt(P_max / K)
        v_list.append(v_k.copy())

    wsr_prev = compute_wsr(h_list, v_list, f_list, sigma)

    for it in range(max_iter):
        # Step 1: MMSE receivers
        u_list = []
        for k in range(K):
            total = sum(
                np.abs(h_list[k].conj() @ v_list[j]) ** 2
                for j in range(K)
            ) + sigma
            u_list.append((h_list[k].conj() @ v_list[k]) / total)

        # Step 2: MSE weights
        w_list = []
        for k in range(K):
            e_k = 1.0 - np.conj(u_list[k]) * (h_list[k].conj() @ v_list[k])
            w_list.append(float(np.real(1.0 / e_k)))

        # Step 3: closed-form beamformer with bisection on lambda
        A = np.zeros((M, M), dtype=complex)
        b_vecs = []
        for k in range(K):
            A += (f_list[k] * w_list[k] * np.abs(u_list[k]) ** 2
                  * np.outer(h_list[k], h_list[k].conj()))
            b_vecs.append(
                f_list[k] * w_list[k] * np.conj(u_list[k]) * h_list[k]
            )
        A = (A + A.conj().T) / 2.0

        def solve_beamformers(lam):
            """Return v_list and total power for a given lambda."""
            A_reg = A + lam * np.eye(M)
            A_inv = np.linalg.inv(A_reg)
            vs = [A_inv @ b_vecs[k] for k in range(K)]
            pwr = sum(np.real(np.linalg.norm(vs[k]) ** 2) for k in range(K))
            return vs, pwr

        # check if lambda=0 satisfies power constraint
        vs_0, pwr_0 = solve_beamformers(0.0)
        if pwr_0 <= P_max:
            v_list = vs_0
        else:
            # bisection on lambda
            lam_lo, lam_hi = 0.0, 1e3
            # ensure upper bound is large enough
            _, pwr_hi = solve_beamformers(lam_hi)
            while pwr_hi > P_max:
                lam_hi *= 10
                _, pwr_hi = solve_beamformers(lam_hi)

            for _ in range(60):
                lam_mid = (lam_lo + lam_hi) / 2.0
                vs_mid, pwr_mid = solve_beamformers(lam_mid)
                if pwr_mid > P_max:
                    lam_lo = lam_mid
                else:
                    lam_hi = lam_mid
                if abs(lam_hi - lam_lo) < 1e-12:
                    break
            v_list = vs_mid

        # convergence check
        wsr = compute_wsr(h_list, v_list, f_list, sigma)
        if abs(wsr - wsr_prev) / max(abs(wsr_prev), 1e-10) < tol:
            return v_list, wsr, it + 1
        wsr_prev = wsr

    return v_list, wsr_prev, max_iter


# ============================================================
# Data loading & evaluation
# ============================================================

def load_data(data_path="./data_reserve/snr/snr15/"):
    """Load dataset and return numpy arrays."""
    dataset = data_loading_OOD(data_path)
    N = len(dataset)

    # extract all samples
    H1_all = dataset.H1.numpy()   # (N, M) complex
    H2_all = dataset.H2.numpy()
    H3_all = dataset.H3.numpy()

    f1_all = dataset.f1.numpy()   # (N, 1)
    f2_all = dataset.f2.numpy()
    f3_all = dataset.f3.numpy()

    r1_all = dataset.r1.numpy()   # (N, 1)
    r2_all = dataset.r2.numpy()
    r3_all = dataset.r3.numpy()

    sigma_all = dataset.sigma.numpy()   # (N, 1)
    P_max_all = dataset.P_max.numpy()   # (N, 1)

    # ground-truth beamformers
    v1_all = dataset.v1.numpy()
    v2_all = dataset.v2.numpy()
    v3_all = dataset.v3.numpy()

    return (N, H1_all, H2_all, H3_all,
            f1_all, f2_all, f3_all,
            r1_all, r2_all, r3_all,
            sigma_all, P_max_all,
            v1_all, v2_all, v3_all)


def run_wmmse_on_dataset(method='cvxpy', data_path="./data_reserve/snr/snr15/",
                         num_samples=None, max_iter=100):
    """Run WMMSE on the dataset, report WSR and timing.

    Args:
        method:      'cvxpy' or 'closed_form'
        data_path:   path to data files
        num_samples: number of samples to evaluate (None = all)
        max_iter:    max WMMSE iterations per sample
    """
    print(f"Loading data from {data_path} ...")
    (N, H1_all, H2_all, H3_all,
     f1_all, f2_all, f3_all,
     r1_all, r2_all, r3_all,
     sigma_all, P_max_all,
     v1_all, v2_all, v3_all) = load_data(data_path)

    if num_samples is None:
        num_samples = N
    num_samples = min(num_samples, N)
    print(f"Running WMMSE ({method}) on {num_samples} samples, "
          f"max_iter={max_iter} ...")

    wsr_wmmse_list = []
    wsr_gt_list = []
    qos_satisfied_count = 0
    power_satisfied_count = 0
    iter_list = []

    solver_func = wmmse_cvxpy if method == 'cvxpy' else wmmse_closed_form

    t_start = time.time()

    for i in range(num_samples):
        # extract sample i
        h_list = [H1_all[i], H2_all[i], H3_all[i]]
        f_list = [float(f1_all[i, 0]), float(f2_all[i, 0]), float(f3_all[i, 0])]
        r_list = [float(r1_all[i, 0]), float(r2_all[i, 0]), float(r3_all[i, 0])]
        sigma_val = float(sigma_all[i, 0])
        P_max_val = float(P_max_all[i, 0])

        # run WMMSE
        v_opt, wsr, iters = solver_func(
            h_list, f_list, sigma_val, P_max_val, max_iter=max_iter
        )
        wsr_wmmse_list.append(wsr)
        iter_list.append(iters)

        # ground-truth WSR
        v_gt_list = [v1_all[i], v2_all[i], v3_all[i]]
        wsr_gt = compute_wsr(h_list, v_gt_list, f_list, sigma_val)
        wsr_gt_list.append(wsr_gt)

        # constraint checks
        qos_ok, _ = check_qos(h_list, v_opt, r_list, sigma_val)
        pwr_ok, _ = check_power(v_opt, P_max_val)
        if qos_ok:
            qos_satisfied_count += 1
        if pwr_ok:
            power_satisfied_count += 1

        if (i + 1) % 50 == 0 or i == 0:
            print(f"  [{i+1}/{num_samples}] WSR_wmmse={wsr:.4f}  "
                  f"WSR_gt={wsr_gt:.4f}  iters={iters}  "
                  f"QoS={'OK' if qos_ok else 'FAIL'}  "
                  f"Pwr={'OK' if pwr_ok else 'FAIL'}")

    t_total = time.time() - t_start

    # ---- summary ----
    wsr_wmmse_arr = np.array(wsr_wmmse_list)
    wsr_gt_arr = np.array(wsr_gt_list)
    iter_arr = np.array(iter_list)

    print("\n" + "=" * 60)
    print(f"WMMSE ({method}) Results Summary")
    print("=" * 60)
    print(f"  Samples evaluated:      {num_samples}")
    print(f"  Total time:             {t_total:.2f} s")
    print(f"  Avg time per sample:    {t_total / num_samples * 1000:.2f} ms")
    print(f"  Avg WMMSE WSR:          {wsr_wmmse_arr.mean():.4f}")
    print(f"  Avg ground-truth WSR:   {wsr_gt_arr.mean():.4f}")
    print(f"  WSR ratio (WMMSE/GT):   {(wsr_wmmse_arr / (wsr_gt_arr + 1e-10)).mean():.4f}")
    print(f"  Avg iterations:         {iter_arr.mean():.1f}")
    print(f"  QoS satisfied:          {qos_satisfied_count}/{num_samples} "
          f"({qos_satisfied_count / num_samples * 100:.1f}%)")
    print(f"  Power satisfied:        {power_satisfied_count}/{num_samples} "
          f"({power_satisfied_count / num_samples * 100:.1f}%)")
    print("=" * 60)

    return wsr_wmmse_arr, wsr_gt_arr, t_total


# ============================================================
# Main
# ============================================================

if __name__ == "__main__":
    data_path = "./data_reserve/snr/snr15/"

    # ---- Run WMMSE with cvxpy ----
    print("\n>>> WMMSE with cvxpy solver <<<\n")
    wsr_cvx, wsr_gt, t_cvx = run_wmmse_on_dataset(
        method='cvxpy', data_path=data_path,
        num_samples=100, max_iter=100
    )

    # ---- Run WMMSE with closed-form ----
    print("\n>>> WMMSE with closed-form (bisection) <<<\n")
    wsr_cf, _, t_cf = run_wmmse_on_dataset(
        method='closed_form', data_path=data_path,
        num_samples=100, max_iter=100
    )

    # ---- Speed comparison ----
    print("\n" + "=" * 60)
    print("Speed Comparison")
    print("=" * 60)
    print(f"  cvxpy:       {t_cvx:.2f} s total, "
          f"{t_cvx / len(wsr_cvx) * 1000:.2f} ms/sample")
    print(f"  closed-form: {t_cf:.2f} s total, "
          f"{t_cf / len(wsr_cf) * 1000:.2f} ms/sample")
    print(f"  speedup:     {t_cvx / max(t_cf, 1e-10):.1f}x")
    print("=" * 60)
