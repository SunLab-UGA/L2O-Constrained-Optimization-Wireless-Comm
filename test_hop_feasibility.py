"""
Test whether HoP / du_hop projection guarantees the output is feasible
(satisfies QoS rate constraints and power constraint).

We:
1. Load a real-data batch.
2. Run a randomly-initialized model (model_type='du', proj_type='hop') ->
   exercises `du_hop` from proj_function.py (this is what main.py uses for
   approach='HoP').
3. Run the same data through the `hop` class directly with a random
   NN-style 121-dim output -> exercises the pure `hop` projection.
4. For both, compute per-sample QoS + power violations against the
   actual constraints and report.
"""
import os
import torch
from torch.utils.data import DataLoader

current_path = os.path.dirname(os.path.abspath(__file__))
os.chdir(current_path)

from data_loading import data_loading_OOD
from NN_func import MyNetwork
from proj_function import hop as HopOnly
import util


def constraint_stats(v1, v2, v3, H1, H2, H3, r1, r2, r3, sigma, P_max, tag, tol=0.0):
    """Compute power & QoS violations. Returns (n_total, dict of counts)."""
    v1H = torch.transpose(v1, 1, 2).conj()
    v2H = torch.transpose(v2, 1, 2).conj()
    v3H = torch.transpose(v3, 1, 2).conj()
    H1H = torch.transpose(H1, 1, 2).conj()
    H2H = torch.transpose(H2, 1, 2).conj()
    H3H = torch.transpose(H3, 1, 2).conj()

    power = torch.real(v1H @ v1 + v2H @ v2 + v3H @ v3).squeeze()
    power_vio = (power - P_max.squeeze()).flatten()

    sinr1 = torch.real(H1H @ v1 @ v1H @ H1) / torch.real(
        sigma + H1H @ v2 @ v2H @ H1 + H1H @ v3 @ v3H @ H1)
    sinr2 = torch.real(H2H @ v2 @ v2H @ H2) / torch.real(
        sigma + H2H @ v1 @ v1H @ H2 + H2H @ v3 @ v3H @ H2)
    sinr3 = torch.real(H3H @ v3 @ v3H @ H3) / torch.real(
        sigma + H3H @ v1 @ v1H @ H3 + H3H @ v2 @ v2H @ H3)
    qos1_vio = (r1.squeeze() - sinr1.squeeze()).flatten()
    qos2_vio = (r2.squeeze() - sinr2.squeeze()).flatten()
    qos3_vio = (r3.squeeze() - sinr3.squeeze()).flatten()

    n = power_vio.numel()
    counts = {
        "power_violations": int((power_vio > tol).sum().item()),
        "qos1_violations": int((qos1_vio > tol).sum().item()),
        "qos2_violations": int((qos2_vio > tol).sum().item()),
        "qos3_violations": int((qos3_vio > tol).sum().item()),
        "any_violation_samples": int(
            ((power_vio > tol) | (qos1_vio > tol) | (qos2_vio > tol) | (qos3_vio > tol)).sum().item()
        ),
        "max_power_excess": float(power_vio.max().item()),
        "max_qos1_excess": float(qos1_vio.max().item()),
        "max_qos2_excess": float(qos2_vio.max().item()),
        "max_qos3_excess": float(qos3_vio.max().item()),
    }
    print(f"\n=== {tag}  (batch={n}, tol={tol}) ===")
    for k, v in counts.items():
        print(f"  {k:25s} : {v}")
    return n, counts


def make_batch(dataset, n=200):
    """Pack n samples into batched / unsqueezed tensors that match the
    shapes the model expects (see train_loop.train_start)."""
    loader = DataLoader(dataset, batch_size=n, shuffle=False)
    (H1, H2, H3, f1, f2, f3, r1, r2, r3, sigma, P_max,
     v1, v2, v3, v1_int, v2_int, v3_int) = next(iter(loader))
    H1 = torch.unsqueeze(H1, 2);  H2 = torch.unsqueeze(H2, 2);  H3 = torch.unsqueeze(H3, 2)
    v1 = torch.unsqueeze(v1, 2);  v2 = torch.unsqueeze(v2, 2);  v3 = torch.unsqueeze(v3, 2)
    v1_int = torch.unsqueeze(v1_int, 2)
    v2_int = torch.unsqueeze(v2_int, 2)
    v3_int = torch.unsqueeze(v3_int, 2)
    P_max = torch.unsqueeze(P_max, 1);  sigma = torch.unsqueeze(sigma, 1)
    f1 = torch.unsqueeze(f1, 1);  f2 = torch.unsqueeze(f2, 1);  f3 = torch.unsqueeze(f3, 1)
    r1 = torch.unsqueeze(r1, 1);  r2 = torch.unsqueeze(r2, 1);  r3 = torch.unsqueeze(r3, 1)
    return (H1, H2, H3, f1, f2, f3, r1, r2, r3, sigma, P_max,
            v1, v2, v3, v1_int, v2_int, v3_int)


def test_interior_point(batch):
    """Sanity: the supplied interior point should itself be feasible."""
    (H1, H2, H3, f1, f2, f3, r1, r2, r3, sigma, P_max,
     _, _, _, v1_int, v2_int, v3_int) = batch
    constraint_stats(v1_int, v2_int, v3_int, H1, H2, H3,
                     r1, r2, r3, sigma, P_max,
                     tag="Interior point (v1_int, v2_int, v3_int)")


def test_du_hop(batch, layer_num=5):
    """Exercise du_hop via MyNetwork(model_type='du', proj_type='hop')."""
    (H1, H2, H3, f1, f2, f3, r1, r2, r3, sigma, P_max,
     _, _, _, v1_int, v2_int, v3_int) = batch
    torch.manual_seed(0)
    model = MyNetwork(layer_num, 'du', 'hop').double()
    model.eval()
    with torch.no_grad():
        layer_outputs, _ = model(H1, H2, H3, f1, f2, f3, r1, r2, r3,
                                 sigma, P_max, v1_int, v2_int, v3_int)
    v1, v2, v3, _, _ = layer_outputs[-1]
    constraint_stats(v1, v2, v3, H1, H2, H3, r1, r2, r3, sigma, P_max,
                     tag="du_hop  (DU + HoP projection, last layer)")
    # Also report violation by every layer
    for i, (v1_l, v2_l, v3_l, _, _) in enumerate(layer_outputs):
        constraint_stats(v1_l, v2_l, v3_l, H1, H2, H3, r1, r2, r3, sigma, P_max,
                         tag=f"  du_hop layer {i}")


def test_pure_hop(batch):
    """Exercise the pure hop projection directly with a random NN-like output."""
    (H1, H2, H3, f1, f2, f3, r1, r2, r3, sigma, P_max,
     _, _, _, v1_int, v2_int, v3_int) = batch
    torch.manual_seed(0)
    H1H = torch.transpose(H1, 1, 2).conj()
    H2H = torch.transpose(H2, 1, 2).conj()
    H3H = torch.transpose(H3, 1, 2).conj()

    proj = HopOnly().double()
    B = H1.shape[0]
    # The pure hop expects an output of dim (..., 121): 120 for "theta",
    # 1 trailing scalar for phi_scale (see proj_function.py:14-26).
    outputs_org = torch.randn(B, 121, dtype=torch.float64) * 3.0

    with torch.no_grad():
        v1, v2, v3 = proj(H1, H2, H3, f1, f2, f3, r1, r2, r3, sigma, P_max,
                          outputs_org, H1H, H2H, H3H, v1_int, v2_int, v3_int)
    constraint_stats(v1, v2, v3, H1, H2, H3, r1, r2, r3, sigma, P_max,
                     tag="pure hop (NN projection, random direction)")


if __name__ == "__main__":
    ds = data_loading_OOD("./data_reserve/snr/snr15/")
    print(f"Loaded {len(ds)} samples.")
    batch = make_batch(ds, n=200)
    test_interior_point(batch)
    print("\n\n--- Pure hop (analytic elev_ang) ---")
    test_pure_hop(batch)
    print("\n\n--- du_hop (binary-search projection used by main.py approach='HoP') ---")
    test_du_hop(batch, layer_num=5)

    print("\n\n========================================")
    print("Same du_hop output, judged with tol=1e-4 (treat tiny float-noise as feasible)")
    print("========================================")

    torch.manual_seed(0)
    model = MyNetwork(5, 'du', 'hop').double()
    model.eval()
    (H1, H2, H3, f1, f2, f3, r1, r2, r3, sigma, P_max,
     _, _, _, v1_int, v2_int, v3_int) = batch
    with torch.no_grad():
        layer_outputs, _ = model(H1, H2, H3, f1, f2, f3, r1, r2, r3,
                                 sigma, P_max, v1_int, v2_int, v3_int)
    v1, v2, v3, _, _ = layer_outputs[-1]
    constraint_stats(v1, v2, v3, H1, H2, H3, r1, r2, r3, sigma, P_max,
                     tag="du_hop last layer  (tol=1e-4)", tol=1e-4)
