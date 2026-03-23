"""
workload_generator.py
=====================
Generates synthetic workload time-series and job sequences for
DLRS-Cloud simulation experiments.

Two modes:
  • synthetic  – seasonally modulated Poisson process (Eq. 2 in paper)
  • google     – approximation of Google Cluster Usage Trace statistics
                 (bimodal resource demand, heavy-tail durations)
"""

import numpy as np
import config as cfg


# ─────────────────────────────────────────────────────────────────────────────
# Workload intensity time-series (for LSTM training)
# ─────────────────────────────────────────────────────────────────────────────

def make_intensity_series(n: int = cfg.LSTM_SERIES_LEN,
                          seed: int = 42) -> np.ndarray:
    """
    Generate an intensity time-series of length n using Eq. 2:

        Λ(t) = λ₀ + A·sin(2πt/Tᵈ) + B·sin(2πt/Tʷ) + ε(t) + bursts

    Returns a 1-D numpy array of shape (n,), clipped to [0, ∞).
    """
    rng = np.random.default_rng(seed)
    t   = np.arange(n, dtype=float)

    base    = cfg.LAMBDA_0
    daily   = cfg.AMPLITUDE_DAILY  * np.sin(2 * np.pi * t / cfg.PERIOD_DAILY)
    weekly  = cfg.AMPLITUDE_WEEKLY * np.sin(2 * np.pi * t / cfg.PERIOD_WEEKLY)
    noise   = rng.normal(0.0, cfg.NOISE_STD, n)

    # Burst events: random spikes of random amplitude
    n_bursts = min(cfg.N_BURST_EVENTS, n)
    bursts  = np.zeros(n)
    idx     = rng.choice(n, size=n_bursts, replace=False)
    amps    = rng.uniform(cfg.BURST_MIN, cfg.BURST_MAX, n_bursts)
    bursts[idx] = amps

    series  = base + daily + weekly + noise + bursts
    return np.clip(series, 0.0, None)


# ─────────────────────────────────────────────────────────────────────────────
# LSTM training dataset builder
# ─────────────────────────────────────────────────────────────────────────────

def make_lstm_dataset(series: np.ndarray,
                      L: int = cfg.LSTM_SEQ_LEN,
                      H: int = cfg.LSTM_HORIZON):
    """
    Slide a window of length L across series, producing input–target pairs.

    Returns
    -------
    X : ndarray of shape (n_samples, L)   – input sequences
    y : ndarray of shape (n_samples, H)   – target forecast sequences
    """
    X, y = [], []
    for i in range(len(series) - L - H + 1):
        X.append(series[i : i + L])
        y.append(series[i + L : i + L + H])
    return np.array(X, dtype=np.float32), np.array(y, dtype=np.float32)


def train_val_split(X: np.ndarray, y: np.ndarray, val_frac: float = 0.15):
    split = int(len(X) * (1 - val_frac))
    return X[:split], y[:split], X[split:], y[split:]


# ─────────────────────────────────────────────────────────────────────────────
# Job sequence generators
# ─────────────────────────────────────────────────────────────────────────────

def _sample_job(rng: np.random.Generator,
                job_id: int,
                arrival: float,
                mode: str) -> dict:
    """Return a single job dict."""
    if mode == "synthetic":
        jtype = rng.integers(0, 5)
        cpu   = rng.uniform(1.0, 8.0) * (1.0 + 0.4 * jtype)
        mem   = rng.uniform(2.0, 32.0) * (1.0 + 0.3 * jtype)
        bw    = rng.uniform(0.05, 1.5)
        dur   = float(rng.lognormal(cfg.JOB_DURATION_LOG_MU,
                                    cfg.JOB_DURATION_LOG_SIGMA))
    elif mode == "google":
        if rng.random() < cfg.GOOGLE_FRAC_SHORT:
            cpu  = rng.uniform(0.05, 4.0)
            dur  = float(rng.exponential(cfg.GOOGLE_DUR_SHORT_MEAN))
            jtype = 0
        else:
            cpu  = rng.uniform(4.0, 32.0)
            dur  = float(rng.lognormal(cfg.GOOGLE_DUR_LONG_MU,
                                       cfg.GOOGLE_DUR_LONG_SIGMA))
            jtype = 1
        mem  = cpu * rng.uniform(2.0, 8.0)
        bw   = rng.uniform(0.01, 2.0)
    else:
        raise ValueError(f"Unknown mode: {mode!r}. Use 'synthetic' or 'google'.")

    return {
        "id"      : job_id,
        "type"    : int(jtype),
        "cpu"     : float(np.clip(cpu,  0.1, 64.0)),
        "mem"     : float(np.clip(mem,  0.5, 256.0)),
        "bw"      : float(np.clip(bw,   0.01, 10.0)),
        "duration": float(np.clip(dur,  1.0, 3600.0)),
        "arrival" : float(arrival),
        "start"   : None,
        "finish"  : None,
    }


def generate_jobs(n_jobs: int,
                  mode: str = "synthetic",
                  seed: int = 42) -> list:
    """
    Generate a list of n_jobs job dicts with bursty Poisson arrivals.

    Parameters
    ----------
    n_jobs : number of jobs
    mode   : "synthetic" | "google"
    seed   : random seed

    Returns
    -------
    list of job dicts, sorted by arrival time
    """
    rng      = np.random.default_rng(seed)
    jobs     = []
    arrival  = 0.0
    for i in range(n_jobs):
        # Inter-arrival time drawn from Exp(2.0); variance in gaps produces natural burstiness
        lam     = rng.exponential(2.0)     # mean 2-s gap between arrivals
        arrival += max(lam, 0.01)
        jobs.append(_sample_job(rng, i, arrival, mode))

    return sorted(jobs, key=lambda j: j["arrival"])


# ─────────────────────────────────────────────────────────────────────────────
# Normalisation helper (for LSTM input)
# ─────────────────────────────────────────────────────────────────────────────

class MinMaxScaler1D:
    """Lightweight min-max scaler for 1-D time-series."""

    def __init__(self):
        self.min_ = None
        self.max_ = None

    def fit(self, x: np.ndarray):
        self.min_ = float(x.min())
        self.max_ = float(x.max())
        return self

    def transform(self, x: np.ndarray) -> np.ndarray:
        if self.max_ == self.min_:
            return np.zeros_like(x, dtype=float)
        return (x - self.min_) / (self.max_ - self.min_)

    def inverse_transform(self, x: np.ndarray) -> np.ndarray:
        if self.max_ == self.min_:
            return np.full_like(x, self.min_, dtype=float)
        return x * (self.max_ - self.min_) + self.min_

    def fit_transform(self, x: np.ndarray) -> np.ndarray:
        return self.fit(x).transform(x)
