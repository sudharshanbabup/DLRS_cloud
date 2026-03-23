# DLRS-Cloud: Deep Reinforcement Learning with LSTM-Based Workload Prediction for Adaptive Resource Scheduling in Heterogeneous Cloud Clusters

[![Language](https://img.shields.io/badge/Language-Python-blue)]()
[![Journal](https://img.shields.io/badge/Journal-Cluster%20Computing%2C%20Springer-orange)]()
[![License](https://img.shields.io/badge/License-Unlicensed-lightgrey)]()

## 📄 About

**DLRS-Cloud** is a proactive scheduling framework that couples a **two-layer Long Short-Term Memory (LSTM) workload predictor** with a **Proximal Policy Optimisation (PPO) deep reinforcement learning (DRL) agent** for efficient job scheduling across heterogeneous cloud clusters.


---

## 🏗️ Architecture

```
┌──────────────────────────────────────────────────────────┐
│                    DLRS-Cloud Framework                   │
│                                                          │
│  ┌────────────────┐         ┌─────────────────────────┐  │
│  │   Two-Layer    │ 12-step │    PPO DRL Scheduler    │  │
│  │   LSTM         │────────▶│                         │  │
│  │   Predictor    │ forecast│  • Augmented State      │  │
│  │                │         │  • Feasibility Mask     │  │
│  │  RMSE: 18.4   │         │  • 4-Term Composite     │  │
│  │  req/s         │         │    Reward (Eq. 9)       │  │
│  └────────────────┘         └─────────────────────────┘  │
│                                    │                     │
│                                    ▼                     │
│                    ┌──────────────────────────┐          │
│                    │  20-Node Heterogeneous   │          │
│                    │  Cluster (5 classes × 4) │          │
│                    └──────────────────────────┘          │
└──────────────────────────────────────────────────────────┘
```

---

## ✨ Key Features

- **Proactive Scheduling** — LSTM-based workload prediction up to 12 time-steps ahead, enabling preemptive resource allocation before demand spikes.
- **Deep Reinforcement Learning** — PPO agent with an augmented state representation incorporating forecasted demand.
- **Feasibility-Masked Action Space** — Only valid scheduling decisions are explored, improving training efficiency.
- **Four-Term Composite Reward** — Jointly optimises makespan (α=0.40), energy consumption (β=0.30), SLA compliance (γ=0.20), and resource utilisation (δ=0.10).
- **Heterogeneous Cluster Simulation** — 20-node cluster with 5 distinct node classes (Small → High-Performance).
- **End-to-End Pipeline** — Prediction, scheduling, experimentation, and figure generation in a single codebase.

---

## 📊 Key Results

| Metric                 | vs. Best Heuristic | vs. DRL Baselines |
|------------------------|-------------------:|------------------:|
| **Makespan**           |        **↓ ~31%** |        **↓ ~18%** |
| **Energy Consumption** |        **↓ ~27%** |              —    |
| **SLA Violations**     |        **↓ ~54%** |              —    |

> **Statistical Validation:** Results supported by Wilcoxon signed-rank tests (*p* < 0.05) over 20 independent runs and a structured ablation study across reward weight sweeps and forecast horizons.

---

## 🧪 Experimental Setup

- **Cluster:** 20-node heterogeneous simulated cluster (5 classes × 4 nodes each)
- **Node Classes:** Small (4 CPU), General (8 CPU), Compute (16 CPU), Memory-Optimised (32 CPU), High-Performance (64 CPU)
- **Workloads:** Synthetic (log-normal) and Google trace–inspired workloads at scales of 100, 200, and 400 jobs
- **Baselines:** Round-Robin, Shortest-Job-First, Min-Min, Max-Min, HEFT, DRL baselines (DeepRM, Decima approximations)
- **Evaluation:** 5 seeds for mean/std tables; 20 seeds for Wilcoxon significance tests
- **Ablation Studies:** Reward weight α sweep (0.10–0.70) and forecast horizons (1, 3, 6, 12, 24)

---

## 📂 Project Structure

```
Research_cluster/
├── main.py                 # Master pipeline: trains models, runs experiments, generates figures
├── config.py               # Central configuration & hyperparameters
├── lstm_predictor.py       # Two-layer LSTM workload predictor
├── ppo_scheduler.py        # PPO deep reinforcement learning scheduling agent
├── cluster_env.py          # Heterogeneous cloud cluster environment (Gym-style)
├── workload_generator.py   # Synthetic & Google trace–inspired workload generation
├── run_experiments.py       # Experiment runner (all baselines, ablations, scalability)
├── plot_figures.py          # Generates all 11 EPS/PDF figures for the paper
├── results/                # Output directory: CSV and NPY experiment data
└── figures/                # Output directory: Fig1.eps … Fig11.eps (+ PDF companions)
```

---

## 🛠️ Tech Stack

| Component              | Technology                                      |
|------------------------|-------------------------------------------------|
| Language               | Python                                          |
| Workload Prediction    | LSTM (2-layer, hidden=64, dropout=0.10)         |
| Scheduling Agent       | PPO (hidden=256, clip ε=0.20, γ=0.99, GAE λ=0.95) |
| Cluster Simulation     | Custom 20-node heterogeneous environment        |
| Experiment Framework   | NumPy, custom experiment runner                 |
| Visualisation          | Matplotlib (EPS + PDF output)                   |

---

## ⚙️ Key Hyperparameters

### LSTM Predictor
| Parameter       | Value  |
|-----------------|--------|
| Input Window    | 24     |
| Forecast Horizon| 12     |
| Hidden Dim      | 64     |
| Layers          | 2      |
| Dropout         | 0.10   |
| Learning Rate   | 1e-3   |
| Epochs          | 150    |

### PPO Agent
| Parameter       | Value  |
|-----------------|--------|
| Hidden Layer    | 256    |
| Clip ε          | 0.20   |
| Discount γ      | 0.99   |
| GAE λ           | 0.95   |
| Actor LR        | 3e-4   |
| Critic LR       | 1e-3   |
| Training Episodes| 800   |

### Reward Weights (Eq. 9)
| Weight | Component         | Value |
|--------|-------------------|-------|
| α      | Makespan          | 0.40  |
| β      | Energy            | 0.30  |
| γ      | SLA Violations    | 0.20  |
| δ      | Utilisation Bonus | 0.10  |

> All hyperparameters can be adjusted in `config.py`.

---

## 📈 Figures


| Figure | Description |
|--------|-------------|
| Fig 1  | Workload prediction accuracy |
| Fig 2–5 | Scheduling performance comparisons |
| Fig 6–8 | Energy and SLA analysis |
| Fig 9–10 | Ablation study results |
| Fig 11 | Scalability analysis |

---

## 📖 Citation

If you find this work useful, please cite:

```bibtex
@article{dlrs-cloud2026,
  title     = {DLRS-Cloud: Deep Reinforcement Learning with LSTM-Based
               Workload Prediction for Adaptive Resource Scheduling in
               Heterogeneous Cloud Clusters},
  author    = {Sudharshanbabu, P.},
  journal   = {Cluster Computing},
  publisher = {Springer},
  year      = {2026}
}
```

---

## 🤝 Acknowledgements

We thank the reviewers and collaborators who provided valuable feedback during the development of this work.

---

**Author:** [@sudharshanbabup](https://github.com/sudharshanbabup)
