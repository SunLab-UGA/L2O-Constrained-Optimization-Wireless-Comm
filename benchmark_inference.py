"""
Benchmark inference speed for different NN approaches in the WSR project.

Tested architectures (from main.py):
  1. DU + vanilla   (approach='du')
  2. DU + dc3       (approach='DC3' / 'dc3_duloss')
  3. DU + hop       (approach='HoP' / 'HoP_duloss')
  4. NN + vanilla   (approach='penalty')

Usage:
    python benchmark_inference.py
"""

import torch
import time
import numpy as np
from torch.utils.data import DataLoader
from NN_func import MyNetwork
from data_loading import data_loading_OOD
import os

current_path = os.path.dirname(os.path.abspath(__file__))
os.chdir(current_path)


# ============================================================
# Configuration
# ============================================================

LAYER_NUM = 5
DATA_PATH = "./data_reserve/snr/snr15/"
BATCH_SIZE = 100          # inference batch size
WARMUP_RUNS = 3           # warmup forward passes (excluded from timing)
TIMED_RUNS = 10           # measured forward passes
NUM_SAMPLES = None        # None = use all data; set integer to limit

# All unique (model_type, proj_type) combinations
APPROACHES = {
    'DU+vanilla':   ('du',  'vanilla'),
    'DU+DC3':       ('du',  'dc3'),
    'DU+HoP':       ('du',  'hop'),
    'NN+vanilla':   ('nn',  'vanilla'),
    'NN+DC3':       ('nn',  'dc3'),
    'NN+HoP':       ('nn',  'hop'),
}


# ============================================================
# Prepare a batch of inputs
# ============================================================

def prepare_batch(dataset, batch_size=None):
    """Load one batch and unsqueeze to model-expected shapes."""
    if batch_size is None:
        batch_size = len(dataset)
    loader = DataLoader(dataset, batch_size=batch_size, shuffle=False)
    batch = next(iter(loader))
    H1, H2, H3, f1, f2, f3, r1, r2, r3, sigma, P_max, v1, v2, v3, \
        v1_int, v2_int, v3_int = batch

    # unsqueeze to match train_loop format
    H1 = torch.unsqueeze(H1, 2)
    H2 = torch.unsqueeze(H2, 2)
    H3 = torch.unsqueeze(H3, 2)

    v1_int = torch.unsqueeze(v1_int, 2)
    v2_int = torch.unsqueeze(v2_int, 2)
    v3_int = torch.unsqueeze(v3_int, 2)

    P_max = torch.unsqueeze(P_max, 1)
    sigma = torch.unsqueeze(sigma, 1)

    f1 = torch.unsqueeze(f1, 1)
    f2 = torch.unsqueeze(f2, 1)
    f3 = torch.unsqueeze(f3, 1)

    r1 = torch.unsqueeze(r1, 1)
    r2 = torch.unsqueeze(r2, 1)
    r3 = torch.unsqueeze(r3, 1)

    return (H1, H2, H3, f1, f2, f3, r1, r2, r3,
            sigma, P_max, v1_int, v2_int, v3_int)


# ============================================================
# Benchmark one approach
# ============================================================

def benchmark_approach(name, model_type, proj_type, inputs,
                       warmup=WARMUP_RUNS, runs=TIMED_RUNS):
    """Create model, warm up, then time inference.

    Returns dict with timing statistics.
    """
    H1, H2, H3, f1, f2, f3, r1, r2, r3, \
        sigma, P_max, v1_int, v2_int, v3_int = inputs
    batch_size = H1.shape[0]

    # create model (random init – only timing matters)
    model = MyNetwork(LAYER_NUM, model_type, proj_type).double()
    model.eval()

    # DC3 uses torch.autograd.grad internally, so it needs gradients enabled
    needs_grad = (proj_type == 'dc3')

    def run_once():
        if needs_grad:
            return model(H1, H2, H3, f1, f2, f3, r1, r2, r3,
                         sigma, P_max, v1_int, v2_int, v3_int)
        else:
            with torch.no_grad():
                return model(H1, H2, H3, f1, f2, f3, r1, r2, r3,
                             sigma, P_max, v1_int, v2_int, v3_int)

    # warmup
    for _ in range(warmup):
        _ = run_once()

    # timed runs
    times = []
    for _ in range(runs):
        t0 = time.perf_counter()
        _ = run_once()
        t1 = time.perf_counter()
        times.append(t1 - t0)

    times = np.array(times)
    result = {
        'name': name,
        'model_type': model_type,
        'proj_type': proj_type,
        'batch_size': batch_size,
        'runs': runs,
        'total_mean_s': times.mean(),
        'total_std_s': times.std(),
        'per_sample_ms': times.mean() / batch_size * 1000,
        'times': times,
    }
    return result


# ============================================================
# Main
# ============================================================

def main():
    print("=" * 65)
    print("  NN Inference Speed Benchmark")
    print("=" * 65)

    # load data
    print(f"\nLoading data from {DATA_PATH} ...")
    dataset = data_loading_OOD(DATA_PATH)

    if NUM_SAMPLES is not None:
        from torch.utils.data import Subset
        indices = list(range(min(NUM_SAMPLES, len(dataset))))
        dataset = Subset(dataset, indices)

    print(f"Dataset size: {len(dataset)} samples")
    print(f"Batch size:   {BATCH_SIZE}")
    print(f"Warmup runs:  {WARMUP_RUNS}")
    print(f"Timed runs:   {TIMED_RUNS}")
    print(f"DU layers:    {LAYER_NUM}")

    # prepare inputs
    inputs = prepare_batch(dataset, batch_size=BATCH_SIZE)
    actual_bs = inputs[0].shape[0]
    print(f"Actual batch: {actual_bs}\n")

    # benchmark each approach
    results = []
    for name, (mtype, ptype) in APPROACHES.items():
        print(f"Benchmarking {name} (model={mtype}, proj={ptype}) ...")
        res = benchmark_approach(name, mtype, ptype, inputs)
        results.append(res)
        print(f"  -> {res['total_mean_s']*1000:.2f} +/- "
              f"{res['total_std_s']*1000:.2f} ms/batch  |  "
              f"{res['per_sample_ms']:.4f} ms/sample")

    # summary table
    print("\n" + "=" * 65)
    print(f"{'Approach':<16} {'ms/batch':>12} {'std':>10} "
          f"{'ms/sample':>12} {'samples/s':>12}")
    print("-" * 65)
    for r in results:
        ms_batch = r['total_mean_s'] * 1000
        std_batch = r['total_std_s'] * 1000
        ms_sample = r['per_sample_ms']
        sps = 1000.0 / ms_sample if ms_sample > 0 else float('inf')
        print(f"{r['name']:<16} {ms_batch:>10.2f}ms {std_batch:>8.2f}ms "
              f"{ms_sample:>10.4f}ms {sps:>10.0f}")
    print("=" * 65)

    # also test with full dataset batch
    print(f"\n--- Full dataset batch ({len(dataset)} samples) ---\n")
    inputs_full = prepare_batch(dataset, batch_size=len(dataset))
    full_bs = inputs_full[0].shape[0]

    results_full = []
    for name, (mtype, ptype) in APPROACHES.items():
        print(f"Benchmarking {name} (batch={full_bs}) ...")
        res = benchmark_approach(name, mtype, ptype, inputs_full)
        results_full.append(res)
        print(f"  -> {res['total_mean_s']*1000:.2f} +/- "
              f"{res['total_std_s']*1000:.2f} ms/batch  |  "
              f"{res['per_sample_ms']:.4f} ms/sample")

    print("\n" + "=" * 65)
    print(f"{'Approach':<16} {'ms/batch':>12} {'std':>10} "
          f"{'ms/sample':>12} {'samples/s':>12}")
    print("-" * 65)
    for r in results_full:
        ms_batch = r['total_mean_s'] * 1000
        std_batch = r['total_std_s'] * 1000
        ms_sample = r['per_sample_ms']
        sps = 1000.0 / ms_sample if ms_sample > 0 else float('inf')
        print(f"{r['name']:<16} {ms_batch:>10.2f}ms {std_batch:>8.2f}ms "
              f"{ms_sample:>10.4f}ms {sps:>10.0f}")
    print("=" * 65)


if __name__ == "__main__":
    main()
