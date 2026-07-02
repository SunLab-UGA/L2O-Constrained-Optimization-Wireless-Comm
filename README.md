# Feasibility-Aware Learning-to-Optimize for Wireless Resource Allocation

This folder contains the reference implementation of the methods described in:

> **Feasibility-Aware Learning-to-Optimize for Wireless Resource Allocation.**
> 
> https://ieeexplore.ieee.org/abstract/document/11578057

This papaer has been accept by IEEE Wireless Communications.
Please cite the paper if you use this code:

```bibtex
@ARTICLE{11578057,
  author={Zhang, Hanwen and Sun, Haijian},
  journal={IEEE Wireless Communications}, 
  title={Feasibility-Aware Learning-to-Optimize for Wireless Resource Allocation}, 
  year={2026},
  volume={},
  number={},
  pages={1-8},
  keywords={Optimization;Modeling;Learning (artificial intelligence);Wireless communication;Architecture;Computer architecture;Design methodology;Training;Labeling;Interference;Resource allocation;learning-to-optimize;feasibility-aware;deep learning;constrained optimization},
  doi={10.1109/MWC.2026.3695828}}
```
 The corresponding dataset is released on: https://huggingface.co/datasets/HanwenZhanguga/constrained_l2o_wcm_2026
---

## 1. What this project does

Given a 3-user MISO downlink with `M = 20` BS antennas, the goal is to learn a
fast neural beamformer that maximises the **Weighted Sum Rate (WSR)** subject
to two kinds of constraints:

- **Power budget:** `||v_1||^2 + ||v_2||^2 + ||v_3||^2 <= P_max`
- **Per-user QoS:** `log2(1 + SINR_k) >= r_k` for `k = 1, 2, 3`

Classical WMMSE solves this via iterative convex optimisation. The paper
proposes **HoP** (Homeomorphic Projection): a learnable mapping that takes a
point in an unconstrained latent space and analytically projects it into the
feasibility region, so that the network output is *guaranteed* feasible
(up to numerical precision).

Several baselines are also included for comparison:

| Approach            | `model_type` | `proj_type` | Loss            | Feasibility strategy             |
|---------------------|--------------|-------------|-----------------|-----------------------------------|
| `du`                | `du`         | `vanilla`   | `du_loss`       | None (DU only)                    |
| `penalty`           | `nn`         | `vanilla`   | `soft_penalty`  | Soft penalty in the loss          |
| `DC3`               | `du`         | `dc3`       | `soft_penalty`  | DC3 gradient correction           |
| `dc3_duloss`        | `du`         | `dc3`       | `du_loss`       | DC3 + DU-style multi-layer loss   |
| **`HoP`** (default) | `du`         | `hop`       | `hard_loss`     | Analytic HoP projection           |
| `HoP_duloss`        | `du`         | `hop`       | `du_loss_hop`   | HoP + DU-style multi-layer loss   |

The default `approach = 'HoP'` in `main.py` is the method proposed by the
paper.

---

## 2. Directory layout

```
mag/
├── main.py                     # Training + evaluation entry point
├── train_loop.py               # Per-batch train / test step
├── data_loading.py             # Excel -> Dataset / DataLoader pipeline
├── NN_func.py                  # Network architectures (DU layer, MLP, Transformer, MyNetwork)
├── proj_function.py            # Feasibility-projection modules: vanilla / dc3 / hop / du_hop
├── util.py                     # Constraint utilities: matrix_cons, elev_ang, Map_Point,
│                               # violation_feedback, binary search, DC3 correction, …
├── loss_func.py                # Loss functions: du_loss, soft_penalty, hard_loss, du_loss_hop
├── wmmse.py                    # Classical WMMSE baseline (cvxpy + closed-form)
├── benchmark_inference.py      # Inference-speed benchmark across approaches
├── test.py                     # Variant projection module (legacy / experimental)
├── test_hop_feasibility.py     # Feasibility unit test for HoP / du_hop
├── README.md                   # This file
├── model_save/                 # Saved model checkpoints (created at runtime)
├── result_excel/               # Logged loss / ASR per epoch (created at runtime)
└── data_reserve/               # Pre-generated datasets (Excel)
    ├── snr/      snr05, snr10, snr15, snr20, snr25, snr30  (Rayleigh, 6 SNR levels)
    ├── nakagami/ nakagami05 … nakagami50                   (Nakagami, 6 m-values)
    └── wmmse/                                              (WMMSE-initialised reference)
```

Each subfolder under `data_reserve/` contains the same set of `.xlsx` files
(channels `H1/H2/H3` re/im parts, weights `f_k`, rate targets `r_k`, noise
`sigma`, power `P_max`, ground-truth beamformers `v_k`, and pre-computed
interior points `int_v_k`). See `data_loading.py` for the exact schema.

---

## 3. File-by-file description

### `main.py` — training / evaluation driver
Pick an `approach` (see table above), load a dataset from
`data_reserve/<scheme>/...`, then run the configured loss + projection
combination for `num_epochs` epochs and dump metrics into
`result_excel/` and the trained weights into `model_save/`.

Key knobs at the top of the file:
- `dataset_label`, `MyDataset = data_loading_OOD(...)` — dataset selection
- `num_epochs`, `train_size`, `layer_num` — training hyper-parameters
- `approach` — selects model + projection + loss

### `train_loop.py` — per-batch step
`train_start(...)` and `test_start(...)` reshape one batch into the
`(B, M, 1)` tensors that the network expects and run a forward pass + loss.

### `data_loading.py` — dataset I/O
`data_loading_OOD(path)` reads all the `*.xlsx` files in a folder and
assembles a `MyDataset` whose items are
`(H1, H2, H3, f1, f2, f3, r1, r2, r3, sigma, P_max, v1, v2, v3, int_v1, int_v2, int_v3)`.

### `NN_func.py` — networks
- `DU_layer` — one unrolled gradient-ascent step on the WSR surrogate,
  followed by a feasibility projection. Stacked `layer_num` times.
- `nn_mode` — plain MLP that regresses a flat representation of the
  beamformers, followed by a feasibility projection.
- `TransformerNetwork` — optional Transformer backbone (not currently
  wired into `MyNetwork`, kept for reference).
- `MyNetwork(num_layers, model_type, proj_type)` — top-level wrapper
  selecting DU vs NN, and instantiating the appropriate projection.

### `proj_function.py` — feasibility projection
- `vanilla` — identity (no projection).
- `dc3` — DC3 gradient-correction loop (Donti et al., 2021).
- `hop` — **the analytic homeomorphic projection** (NN mode).
- `du_hop` — homeomorphic projection used inside the DU model; runs only
  on samples that the violation check flags, using a binary search along
  the ray from the interior point.

### `util.py` — constraint / mapping utilities
The heart of HoP lives here:
- `matrix_cons(...)` — builds the quadric matrices `(A_k, b_k)` for the
  three QoS constraints and the power constraint, in the
  real-isomorphic `R^{2M}` representation.
- `Map_Point` / `elev_ang` — given an interior point and a direction,
  compute the elevation angle to the nearest constraint surface and
  produce the mapped point.
- `binary_search_tensor` / `binary_feasible_check` — used by `du_hop`
  to bisect between a feasible interior point and an infeasible
  predicted point.
- `dc3_correction_mimo`, `mimo_vio`, `violation_feedback` — DC3 and
  diagnostic helpers.
- `int_point_search` — cvxpy SDP that produces a strictly feasible
  interior point (this is how the `int_v_k` entries in the dataset
  were generated offline).

### `loss_func.py` — loss functions
- `hard_loss` — pure `-WSR` (assumes the projection guarantees
  feasibility; used by HoP).
- `soft_penalty` — `-WSR + lambda * violation` (used by `penalty` and
  `DC3`).
- `du_loss` — log-weighted sum of `soft_loss_def` across all DU layers.
- `du_loss_hop` — log-weighted sum of `hard_loss_def` across all DU
  layers (used by `HoP_duloss`).

### `wmmse.py` — classical baseline
Two reference solvers for the same problem:
- `wmmse_cvxpy(...)` — beamformer update via SCS.
- `wmmse_closed_form(...)` — closed-form `(A + lambda I)^{-1} b_k`
  followed by bisection on `lambda`.

`python wmmse.py` runs the baseline on `snr15`, reports WSR, QoS / power
satisfaction rates, and timing.

### `benchmark_inference.py` — inference-speed sweep
Measures forward-pass latency for every `(model_type, proj_type)` combination
under a fixed `BATCH_SIZE` and again at full-dataset batch. Useful for
reproducing the inference-time comparison in the paper.

### `test_hop_feasibility.py` — feasibility unit test
Loads a real batch, runs both the `du_hop` (used by `approach='HoP'`) and
the bare `hop` projections, then prints per-constraint violation counts
and the maximum excess. Demonstrates that `du_hop` is feasible up to
machine precision (`~1e-5`), while the bare analytic `hop` can leak
real violations (`~1e-2`) along directions where the single-root choice
in `elev_ang` is not the closest boundary on the non-convex QoS surface.

### `test.py`
Legacy / experimental variant of `du_hop`. Not invoked by `main.py`.
Kept for reference only.

---

## 4. Quick start

### Dependencies
```bash
pip install torch numpy pandas matplotlib openpyxl cvxpy cvxpylayers
```

### Train (default = HoP)
```bash
cd mag
python main.py
```
Outputs:
- `model_save/du_model.pth` — trained weights
- `result_excel/basiclayer5loss.xlsx`
- `result_excel/basiclayer5train_MAPE.xlsx`

To switch methods, edit the `approach = 'HoP'` line in `main.py` (line 41).
To switch dataset, edit the `MyDataset = data_loading_OOD(...)` line.

### Reproduce the WMMSE baseline
```bash
python wmmse.py
```

### Benchmark inference latency across approaches
```bash
python benchmark_inference.py
```

### Verify HoP feasibility
```bash
python test_hop_feasibility.py
```

---

## 5. System model — at a glance

- `K = 3` users, `M = 20` Tx antennas
- Channels `h_k in C^M` per user
- Beamformers `v_k in C^M`, packed in `R^{2M}` (Re ⊕ Im) for HoP geometry
- `SINR_k = |h_k^H v_k|^2 / (sigma + sum_{j != k} |h_k^H v_j|^2)`
- `WSR = sum_k f_k * log2(1 + SINR_k)`
- Feasibility region `F = {x in R^{6M} : Ax <= b}` with 4 quadrics
  (3 QoS + 1 power)

HoP exploits the fact that any ray from a strictly interior point of `F`
exits the region at exactly one boundary point on each of the four
quadrics, so the closest of those intersections defines a continuous,
analytic map from the unit ball to `F`.

---

## 6. License / contact

This code accompanies the paper above. If you reuse it, please cite the
paper. For questions or bugs, open an issue or reach out to the authors
listed on the arXiv page.
