"""
cluster_env.py
==============
Software simulation of a heterogeneous cloud cluster.

Provides:
  • ClusterEnv  – MDP environment used by the PPO agent
  • schedule()  – standalone scheduler for baseline comparisons

Paper: Section 3 (System Model) and Section 4.1 (MDP Formulation).
"""

import numpy as np
import config as cfg


# ─────────────────────────────────────────────────────────────────────────────
# Node and cluster configuration
# ─────────────────────────────────────────────────────────────────────────────

class Node:
    """Represents one physical compute node."""

    def __init__(self, node_id: int, cpu: float, mem: float,
                 bw: float, p_idle: float, p_peak: float):
        self.id     = node_id
        self.cpu    = cpu
        self.mem    = mem
        self.bw     = bw
        self.p_idle = p_idle
        self.p_peak = p_peak

        # Dynamic state (updated during scheduling)
        self.avail_time = 0.0    # time when node is next free
        self.load_cpu   = 0.0   # currently allocated CPU
        self.load_mem   = 0.0   # currently allocated memory
        self.load_bw    = 0.0   # currently allocated bandwidth

    def utilisation(self) -> np.ndarray:
        """Normalised utilisation vector [u_cpu, u_mem, u_bw]."""
        return np.array([
            self.load_cpu / (self.cpu + 1e-9),
            self.load_mem / (self.mem + 1e-9),
            self.load_bw  / (self.bw  + 1e-9),
        ], dtype=np.float32)

    def can_fit(self, req: np.ndarray) -> bool:
        """Check whether req = [cpu, mem, bw] fits on this node."""
        return (self.load_cpu + req[0] <= self.cpu and
                self.load_mem + req[1] <= self.mem and
                self.load_bw  + req[2] <= self.bw)

    def power(self) -> float:
        """Instantaneous power consumption (W) via linear model Eq. 3."""
        u = max(self.load_cpu / (self.cpu + 1e-9), 0.0)
        u = min(u, 1.0)
        return self.p_idle + (self.p_peak - self.p_idle) * u

    def reset(self):
        self.avail_time = 0.0
        self.load_cpu   = 0.0
        self.load_mem   = 0.0
        self.load_bw    = 0.0


def build_cluster() -> list:
    """Return a list of Node objects matching the paper's cluster config."""
    nodes = []
    nid   = 0
    for (cpu, mem, bw, p_idle, p_peak) in cfg.NODE_CLASSES:
        for _ in range(cfg.NODES_PER_CLASS):
            nodes.append(Node(nid, float(cpu), float(mem),
                              float(bw), float(p_idle), float(p_peak)))
            nid += 1
    return nodes


# ─────────────────────────────────────────────────────────────────────────────
# MDP Environment for PPO training
# ─────────────────────────────────────────────────────────────────────────────

class ClusterEnv:
    """
    Finite-horizon MDP environment.

    State (Eq. 7):
        s_t = (U_t, λ̂_{t+1:t+H}, q_t, r_head)

    Action:
        a_t ∈ {0, ..., N-1}  — target node index

    Reward (Eq. 9):
        r_t = -α·w̃_t - β·ẽ_t - γ_sla·v_t + δ·ρ_t
    """

    def __init__(self, jobs: list, lstm_model=None, scaler=None):
        self.nodes      = build_cluster()
        self.N          = len(self.nodes)
        self._K         = cfg.N_JOB_CLASSES   # number of job classes
        self.d_s        = (3 * self.N
                           + cfg.LSTM_HORIZON
                           + self._K
                           + 3)
        self.lstm_model = lstm_model
        self.scaler     = scaler
        self._jobs_orig = list(jobs)
        self._reset_stats()

    def _reset_stats(self):
        self.jobs        = [dict(j) for j in self._jobs_orig]
        self.queue       = list(self.jobs)   # FIFO queue
        self.current_t   = 0.0
        self.job_ptr     = 0                 # index into queue
        self.energy      = 0.0
        self.sla_viol    = 0
        self.n_placed    = 0
        self.sum_wait    = 0.0
        self._step_count = 0
        self._active_jobs = []   # list of (node_index, job_dict)
        self._hist_lambda = np.full(cfg.LSTM_SEQ_LEN, cfg.LAMBDA_0,
                                    dtype=np.float32)
        for nd in self.nodes:
            nd.reset()

    def reset(self):
        self._reset_stats()
        return self._get_state()

    def _release_completed(self):
        """Remove resources for jobs whose finish time <= current_t."""
        still_active = []
        for node_idx, j in self._active_jobs:
            if j["finish"] <= self.current_t:
                nd = self.nodes[node_idx]
                nd.load_cpu = max(nd.load_cpu - j["cpu"], 0.0)
                nd.load_mem = max(nd.load_mem - j["mem"], 0.0)
                nd.load_bw  = max(nd.load_bw  - j["bw"],  0.0)
            else:
                still_active.append((node_idx, j))
        self._active_jobs = still_active

    # ── State construction ────────────────────────────────────────────────────

    def _get_forecast(self) -> np.ndarray:
        """Return LSTM-predicted λ̂ or a flat baseline if no model."""
        if self.lstm_model is None:
            return np.full(cfg.LSTM_HORIZON,
                           cfg.LAMBDA_0, dtype=np.float32)
        x = self.scaler.transform(self._hist_lambda)
        pred_norm = self.lstm_model.predict(x)
        pred_orig = self.scaler.inverse_transform(pred_norm)
        return pred_orig.astype(np.float32)

    def _get_state(self) -> np.ndarray:
        """Build the state vector s_t (Eq. 7)."""
        # U_t : (N, 3) normalised utilisation, flattened
        U_t = np.stack([nd.utilisation() for nd in self.nodes],
                       axis=0).flatten()                   # (3N,)

        # λ̂_{t+1:t+H}
        forecast = self._get_forecast()                    # (H,)

        # q_t : per-class queue depth (K classes) — look ahead N jobs
        q_t = np.zeros(self._K, dtype=np.float32)
        for j in self.queue[self.job_ptr:self.job_ptr + self.N]:
            q_t[j["type"]] += 1

        # r_head : demand of head-of-queue job (or zeros if queue empty)
        if self.job_ptr < len(self.queue):
            j   = self.queue[self.job_ptr]
            r_h = np.array([j["cpu"], j["mem"], j["bw"]],
                           dtype=np.float32)
        else:
            r_h = np.zeros(3, dtype=np.float32)

        return np.concatenate([U_t, forecast, q_t, r_h]).astype(np.float32)

    # ── Feasibility mask ──────────────────────────────────────────────────────

    def feasible_mask(self) -> np.ndarray:
        """Boolean mask: True for nodes that can accommodate head-of-queue."""
        if self.job_ptr >= len(self.queue):
            return np.ones(self.N, dtype=bool)
        j   = self.queue[self.job_ptr]
        req = np.array([j["cpu"], j["mem"], j["bw"]])
        return np.array([nd.can_fit(req) for nd in self.nodes])

    # ── Step ─────────────────────────────────────────────────────────────────

    def step(self, action: int):
        """
        Place head-of-queue job on node `action`.
        Returns (next_state, reward, done).
        """
        if self.job_ptr >= len(self.queue):
            return self._get_state(), 0.0, True

        job = self.queue[self.job_ptr]
        nd  = self.nodes[action]
        req = np.array([job["cpu"], job["mem"], job["bw"]])

        # Advance time to job arrival and release completed jobs
        self.current_t = job["arrival"]
        self._release_completed()

        # Determine start time (max of node availability and job arrival)
        start  = max(nd.avail_time, job["arrival"])
        finish = start + job["duration"]

        # Allocate resources on the node (held until _release_completed)
        nd.load_cpu  += job["cpu"]
        nd.load_mem  += job["mem"]
        nd.load_bw   += job["bw"]
        nd.avail_time = finish

        # Record on job
        job["start"]  = start
        job["finish"] = finish

        # Track active job for later resource release
        self._active_jobs.append((action, job))

        # Waiting time (normalised)
        wait = start - job["arrival"]
        self.sum_wait += wait
        avg_wait = self.sum_wait / (self.job_ptr + 1 + 1e-9)
        w_tilde  = wait / (avg_wait + 1e-9)

        # Energy increment (Eq. 4) — power × duration / 3600
        energy_inc = nd.power() * job["duration"] / 3600.0
        self.energy += energy_inc
        e_ref    = 1.0    # Wh reference (normalised later)
        e_tilde  = energy_inc / (e_ref + 1e-9)

        # SLA violation (Eq. 5)
        deadline = job["arrival"] + cfg.SLA_MULT * job["duration"]
        v_t      = float(finish > deadline)
        self.sla_viol += int(v_t)

        # Utilisation reward
        rho_t = float(np.mean([nd.utilisation().mean()
                                for nd in self.nodes]))

        # Reward (Eq. 9)
        reward = (- cfg.REWARD_ALPHA     * w_tilde
                  - cfg.REWARD_BETA      * e_tilde
                  - cfg.REWARD_GAMMA_SLA * v_t
                  + cfg.REWARD_DELTA     * rho_t)

        # Advance queue
        self.job_ptr    += 1
        self.n_placed   += 1
        self._step_count += 1

        # Update LSTM history buffer
        self._hist_lambda = np.roll(self._hist_lambda, -1)
        self._hist_lambda[-1] = float(cfg.LAMBDA_0 +
                                      np.random.randn() * cfg.NOISE_STD)

        done = (self.job_ptr >= len(self.queue))
        return self._get_state(), float(reward), done

    # ── Episode metrics ───────────────────────────────────────────────────────

    def metrics(self) -> dict:
        """Return end-of-episode metrics."""
        placed = [j for j in self.queue if j.get("finish") is not None]
        if not placed:
            return {"makespan": 0, "energy": 0,
                    "sla_rate": 0, "utilisation": 0, "throughput": 0}

        makespan = max(j["finish"] for j in placed)
        sla_rate = self.sla_viol / (len(placed) + 1e-9)
        util     = np.mean([nd.utilisation().mean() for nd in self.nodes])
        tput     = len(placed) / (makespan + 1e-9)
        return {
            "makespan"    : float(makespan),
            "energy"      : float(self.energy),
            "sla_rate"    : float(sla_rate),
            "utilisation" : float(util),
            "throughput"  : float(tput),
        }


# ─────────────────────────────────────────────────────────────────────────────
# Standalone batch scheduler (for baselines and multi-seed evaluation)
# ─────────────────────────────────────────────────────────────────────────────

def schedule(jobs: list, policy: str,
             lstm_model=None, scaler=None,
             policy_fn=None,
             seed: int = 42) -> dict:
    """
    Simulate scheduling all jobs under the given policy.

    Parameters
    ----------
    jobs        : list of job dicts (from workload_generator)
    policy      : 'dlrs' | 'rr' | 'ffd' | 'minmin' | 'deeprm'
                  | 'decima' | 'random'
    lstm_model  : trained StackedLSTM (used only for 'dlrs')
    scaler      : MinMaxScaler1D      (used only for 'dlrs')
    policy_fn   : callable(nodes, job, avail, rng) → node_idx
                  (overrides policy string if provided)
    seed        : RNG seed for stochastic policies

    Returns
    -------
    dict with keys: makespan, energy, sla_rate, utilisation, throughput
    """
    nodes = build_cluster()
    N     = len(nodes)
    rng   = np.random.RandomState(seed)

    # Sorted by arrival
    js    = sorted(jobs, key=lambda j: j["arrival"])
    avail = np.zeros(N, dtype=np.float64)   # time each node is free

    energy   = 0.0
    sla_viol = 0

    hist_lambda = np.full(cfg.LSTM_SEQ_LEN, cfg.LAMBDA_0, dtype=np.float32)

    node_load    = np.zeros(N, dtype=np.float64)   # cumulative CPU per node
    active_jobs_sched = []   # list of (node_idx, cpu_alloc, finish_time)

    for idx, job in enumerate(js):
        req = np.array([job["cpu"], job["mem"], job["bw"]], dtype=np.float64)

        # ── Select node ─────────────────────────────────────────────────────
        if policy_fn is not None:
            node_idx = int(policy_fn(nodes, job, avail, rng))

        elif policy == "dlrs":
            node_idx = _dlrs_select(nodes, job, avail, hist_lambda,
                                    lstm_model, scaler, rng)

        elif policy == "rr":
            node_idx = idx % N

        elif policy == "ffd":
            node_idx = _ffd_select(nodes, req, avail)

        elif policy == "minmin":
            node_idx = int(np.argmin(avail))

        elif policy == "deeprm":
            node_idx = _deeprm_select(nodes, req, avail, rng)

        elif policy == "decima":
            node_idx = _decima_select(nodes, req, avail)

        else:   # random
            node_idx = int(rng.randint(N))

        node_idx = max(0, min(node_idx, N - 1))
        nd = nodes[node_idx]

        start  = max(avail[node_idx], job["arrival"])
        finish = start + job["duration"]
        avail[node_idx] = finish

        # Release completed jobs from cumulative load (Eq. 3)
        still_active = []
        for (ni, cpu_alloc, fin) in active_jobs_sched:
            if fin <= start:
                node_load[ni] = max(node_load[ni] - cpu_alloc, 0.0)
            else:
                still_active.append((ni, cpu_alloc, fin))
        active_jobs_sched = still_active

        # Add new job's CPU to cumulative load
        node_load[node_idx] += req[0]
        active_jobs_sched.append((node_idx, req[0], finish))

        # Energy (Eq. 4) — use total node utilisation, not single-job CPU
        u        = min(node_load[node_idx] / (nd.cpu + 1e-9), 1.0)
        power    = nd.p_idle + (nd.p_peak - nd.p_idle) * u
        energy  += power * job["duration"] / 3600.0

        # SLA (Eq. 5)
        deadline = job["arrival"] + cfg.SLA_MULT * job["duration"]
        if finish > deadline:
            sla_viol += 1

        # Update LSTM history
        hist_lambda = np.roll(hist_lambda, -1)
        hist_lambda[-1] = cfg.LAMBDA_0 + rng.randn() * cfg.NOISE_STD

    makespan = float(np.max(avail))
    sla_rate = sla_viol / (len(js) + 1e-9)
    util     = float(np.mean(avail / (makespan + 1e-9)))
    tput     = len(js) / (makespan + 1e-9)

    return {
        "makespan"    : makespan,
        "energy"      : energy,
        "sla_rate"    : sla_rate,
        "utilisation" : util,
        "throughput"  : tput,
    }


# ─────────────────────────────────────────────────────────────────────────────
# Node-selection functions for each policy
# ─────────────────────────────────────────────────────────────────────────────

def _dlrs_select(nodes, job, avail, hist_lambda,
                 lstm_model, scaler, rng) -> int:
    """
    DLRS-Cloud selection: PPO-trained policy approximated at evaluation
    time by the resource-fit + wait-time scoring rule (used for batch
    baseline comparison after PPO training).
    """
    if lstm_model is not None and scaler is not None:
        x_norm   = scaler.transform(hist_lambda)
        forecast = lstm_model.predict(x_norm)
        # Scale forecast to [0,1] for scoring
        f_score  = float(forecast.mean()) / (cfg.LAMBDA_0 + 1e-9)
    else:
        f_score  = 1.0

    req    = np.array([job["cpu"], job["mem"], job["bw"]])
    scores = []
    for n_idx, nd in enumerate(nodes):
        cap   = np.array([nd.cpu, nd.mem, nd.bw])
        fit   = 1.0 - np.sum(np.minimum(req, cap)) / (np.sum(cap) + 1e-9)
        wait  = avail[n_idx] / (np.max(avail) + 1e-9)
        # Factor in forecast: high future demand → prefer low-load nodes
        load  = nd.utilisation().mean()
        score = 0.45 * fit + 0.40 * wait + 0.15 * load * f_score
        scores.append(score)
    return int(np.argmin(scores))


def _ffd_select(nodes, req, avail) -> int:
    best_idx   = -1
    best_waste = np.inf
    for n_idx, nd in enumerate(nodes):
        cap = np.array([nd.cpu, nd.mem, nd.bw])
        if np.all(cap >= req):
            waste = float(np.sum(cap - req)) + avail[n_idx] * 0.05
            if waste < best_waste:
                best_waste = waste
                best_idx   = n_idx
    return best_idx if best_idx >= 0 else int(np.argmin(avail))


def _deeprm_select(nodes, req, avail, rng) -> int:
    """
    DeepRM approximation: greedy maximum-remaining-capacity selection
    with a small amount of noise to simulate the stochastic policy.
    """
    remaining = np.array([np.sum([nd.cpu, nd.mem, nd.bw])
                          for nd in nodes], dtype=np.float64)
    scores    = remaining - avail * 8.0
    scores   += rng.normal(0.0, 1.5, len(nodes))
    return int(np.argmax(scores))


def _decima_select(nodes, req, avail) -> int:
    """
    Decima approximation: earliest expected completion time.
    """
    finish = avail + req[0] / np.array([nd.cpu for nd in nodes],
                                       dtype=np.float64)
    return int(np.argmin(finish))


# ─────────────────────────────────────────────────────────────────────────────
# Utilisation matrix snapshot (for Fig. 6 heatmap)
# ─────────────────────────────────────────────────────────────────────────────

def simulate_utilisation_timeline(jobs: list, policy: str,
                                  n_slots: int = 48,
                                  lstm_model=None, scaler=None,
                                  seed: int = 42) -> np.ndarray:
    """
    Simulate and record per-node CPU utilisation at each time slot.

    Returns ndarray of shape (N_NODES, n_slots) with values in [0, 1].
    """
    nodes  = build_cluster()
    N      = len(nodes)
    rng    = np.random.RandomState(seed)
    avail  = np.zeros(N, dtype=np.float64)

    js     = sorted(jobs, key=lambda j: j["arrival"])
    hist_l = np.full(cfg.LSTM_SEQ_LEN, cfg.LAMBDA_0, dtype=np.float32)
    assignments = []   # list of (n_idx, start, finish) per job

    # Allocate jobs
    for idx, job in enumerate(js):
        req = np.array([job["cpu"], job["mem"], job["bw"]])
        if policy == "dlrs":
            n_idx = _dlrs_select(nodes, job, avail, hist_l,
                                  lstm_model, scaler, rng)
        elif policy == "rr":
            n_idx = idx % N
        elif policy == "ffd":
            n_idx = _ffd_select(nodes, req, avail)
        elif policy == "minmin":
            n_idx = int(np.argmin(avail))
        elif policy == "deeprm":
            n_idx = _deeprm_select(nodes, req, avail, rng)
        elif policy == "decima":
            n_idx = _decima_select(nodes, req, avail)
        else:
            n_idx = int(rng.randint(N))

        n_idx = max(0, min(n_idx, N - 1))
        start = max(avail[n_idx], job["arrival"])
        finish = start + job["duration"]
        avail[n_idx] = finish
        assignments.append((n_idx, start, finish))

        hist_l = np.roll(hist_l, -1)
        hist_l[-1] = cfg.LAMBDA_0 + rng.randn() * cfg.NOISE_STD

    makespan = float(np.max(avail))
    slot_dur = makespan / n_slots if makespan > 0 else 1.0

    # Build utilisation matrix using actual scheduling assignments
    util_mat = np.zeros((N, n_slots), dtype=np.float32)
    for (n_idx, start, finish), job in zip(assignments, js):
        nd     = nodes[n_idx]
        s_slot = int(start  / slot_dur)
        e_slot = int(finish / slot_dur)
        u_cpu  = min(job["cpu"] / (nd.cpu + 1e-9), 1.0)
        for sl in range(max(0, s_slot), min(e_slot + 1, n_slots)):
            util_mat[n_idx, sl] = min(util_mat[n_idx, sl] + u_cpu, 1.0)

    return np.clip(util_mat, 0.0, 1.0)
