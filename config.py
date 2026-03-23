"""
config.py
=========
Central configuration for DLRS-Cloud simulation.
Edit this file to change any hyperparameter.

Paper: "DLRS-Cloud: Deep Reinforcement Learning with LSTM-Based
        Workload Prediction for Adaptive Resource Scheduling in
        Heterogeneous Cloud Clusters"
Journal: Cluster Computing, Springer
"""

# ─────────────────────────────────────────────────────────────
# Random seeds
# ─────────────────────────────────────────────────────────────
SEEDS_5  = [42, 123, 256, 789, 1001]    # for mean/std in tables
SEEDS_20 = list(range(20))              # for Wilcoxon significance

# ─────────────────────────────────────────────────────────────
# Cluster configuration
# ─────────────────────────────────────────────────────────────
NODE_CLASSES = [
    # (cpu_cores, memory_GB, bandwidth_Gbps, idle_W, peak_W)
    (4,   16,  0.5,  80,  160),   # Small
    (8,   32,  1.0,  100, 220),   # General
    (16,  64,  2.0,  120, 260),   # Compute
    (32,  128, 5.0,  140, 280),   # Memory-optimised
    (64,  256, 10.0, 160, 300),   # High-performance
]
NODES_PER_CLASS = 4          # 4 × 5 classes = 20 nodes
N_NODES         = NODES_PER_CLASS * len(NODE_CLASSES)   # 20
N_JOB_CLASSES   = 5    # synthetic: 5 types (0-4), Google: 2 types (0-1)

# ─────────────────────────────────────────────────────────────
# Workload model (Eq. 2 in paper)
# ─────────────────────────────────────────────────────────────
LAMBDA_0   = 500.0   # mean arrival rate (req/s)
AMPLITUDE_DAILY  = 200.0
AMPLITUDE_WEEKLY = 120.0
PERIOD_DAILY     = 24.0   # hours
PERIOD_WEEKLY    = 168.0  # hours
NOISE_STD        = 28.0
N_BURST_EVENTS   = 40
BURST_MIN        = 100.0
BURST_MAX        = 450.0

# SLA deadline multiplier: deadline = arrival + SLA_MULT * duration
SLA_MULT = 2.0

# ─────────────────────────────────────────────────────────────
# Job generation
# ─────────────────────────────────────────────────────────────
JOB_DURATION_LOG_MU    = 3.0   # log-normal duration (synthetic)
JOB_DURATION_LOG_SIGMA = 0.8
GOOGLE_FRAC_SHORT      = 0.70  # fraction of short jobs (Google trace)
GOOGLE_DUR_SHORT_MEAN  = 20.0  # exponential mean (seconds)
GOOGLE_DUR_LONG_MU     = 4.5   # log-normal long-job params
GOOGLE_DUR_LONG_SIGMA  = 1.2

JOB_SCALES = [100, 200, 400]   # workload sizes tested

# ─────────────────────────────────────────────────────────────
# LSTM Workload Predictor
# ─────────────────────────────────────────────────────────────
LSTM_SEQ_LEN   = 24     # input window L
LSTM_HORIZON   = 12     # forecast horizon H
LSTM_HIDDEN    = 64     # hidden dimension d_h
LSTM_LAYERS    = 2      # stacked LSTM layers
LSTM_DROPOUT   = 0.10
LSTM_LR        = 1e-3
LSTM_EPOCHS    = 150
LSTM_BATCH     = 64
LSTM_SERIES_LEN = 4000  # time-steps to generate for training

# ─────────────────────────────────────────────────────────────
# PPO Agent
# ─────────────────────────────────────────────────────────────
PPO_HIDDEN       = 256   # FC layer width
PPO_CLIP_EPS     = 0.20  # clipping parameter ε
PPO_GAMMA        = 0.99  # discount factor γ
PPO_LAMBDA_GAE   = 0.95  # GAE λ
PPO_ACTOR_LR     = 3e-4
PPO_CRITIC_LR    = 1e-3
PPO_K_EPOCHS     = 10    # PPO update epochs per rollout
PPO_ENTROPY_COEF = 0.01  # c_2
PPO_VALUE_COEF   = 0.50  # c_1
PPO_N_EPISODES   = 800   # training episodes (reduced for runtime)
PPO_ROLLOUT_LEN  = 50    # steps per rollout episode

# ─────────────────────────────────────────────────────────────
# Reward weights (Eq. 9 in paper)
# ─────────────────────────────────────────────────────────────
REWARD_ALPHA     = 0.40   # makespan / waiting-time weight
REWARD_BETA      = 0.30   # energy weight
REWARD_GAMMA_SLA = 0.20   # SLA violation weight
REWARD_DELTA     = 0.10   # utilisation bonus

# ─────────────────────────────────────────────────────────────
# Ablation sweep values
# ─────────────────────────────────────────────────────────────
ABLATION_ALPHA_SWEEP = [0.10, 0.20, 0.30, 0.40, 0.50, 0.60, 0.70]
ABLATION_HORIZONS    = [1, 3, 6, 12, 24]

# ─────────────────────────────────────────────────────────────
# Output paths
# ─────────────────────────────────────────────────────────────
import os
RESULTS_DIR = os.path.join(os.path.dirname(os.path.abspath(__file__)), "results")
FIGURES_DIR = os.path.join(os.path.dirname(os.path.abspath(__file__)), "figures")
os.makedirs(RESULTS_DIR, exist_ok=True)
os.makedirs(FIGURES_DIR, exist_ok=True)
