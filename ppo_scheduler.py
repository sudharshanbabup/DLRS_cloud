"""
ppo_scheduler.py
================
PPO Actor-Critic scheduling agent implemented in NumPy.

Performs real policy-gradient updates using the clipped surrogate
objective (Eq. 17), GAE advantage estimation (Eq. 18), and an
entropy regularisation bonus (Eq. 19).

Paper: Section 4.3 – PPO Actor-Critic Agent.
"""

import time
import numpy as np
import config as cfg
from cluster_env import ClusterEnv
from workload_generator import generate_jobs


# ─────────────────────────────────────────────────────────────────────────────
# Lightweight fully-connected neural network (actor and critic shared trunk)
# ─────────────────────────────────────────────────────────────────────────────

class FCNetwork:
    """
    Two-layer FC network: d_in → d_h → d_h → d_out.
    Uses ReLU activations on hidden layers.
    """

    def __init__(self, d_in: int, d_out: int,
                 d_h: int = cfg.PPO_HIDDEN, seed: int = 0):
        rng        = np.random.RandomState(seed)
        self.d_in  = d_in
        self.d_out = d_out
        self.d_h   = d_h

        # Xavier initialisation
        def xavier(r, c):
            s = np.sqrt(2.0 / (r + c))
            return rng.randn(r, c).astype(np.float32) * s

        self.W1 = xavier(d_h, d_in);   self.b1 = np.zeros(d_h, np.float32)
        self.W2 = xavier(d_h, d_h);    self.b2 = np.zeros(d_h, np.float32)
        self.W3 = xavier(d_out, d_h);  self.b3 = np.zeros(d_out, np.float32)

        # Adam moments for each parameter
        self._init_adam()

    def _init_adam(self):
        self.m = {}; self.v = {}
        for k, p in self._params().items():
            self.m[k] = np.zeros_like(p)
            self.v[k] = np.zeros_like(p)
        self.t = 0

    def _params(self) -> dict:
        return {'W1': self.W1, 'b1': self.b1,
                'W2': self.W2, 'b2': self.b2,
                'W3': self.W3, 'b3': self.b3}

    def forward(self, x: np.ndarray):
        """
        x : (d_in,)
        Returns (output (d_out,), cache for backprop)
        """
        a1 = np.maximum(0, self.W1 @ x  + self.b1)  # ReLU
        a2 = np.maximum(0, self.W2 @ a1 + self.b2)  # ReLU
        a3 = self.W3 @ a2 + self.b3
        cache = (x, a1, a2, a3)
        return a3, cache

    def backward(self, d_out: np.ndarray, cache):
        x, a1, a2, _ = cache
        d3   = d_out
        dW3  = np.outer(d3, a2);         db3 = d3.copy()
        d2   = (self.W3.T @ d3) * (a2 > 0)
        dW2  = np.outer(d2, a1);         db2 = d2.copy()
        d1   = (self.W2.T @ d2) * (a1 > 0)
        dW1  = np.outer(d1, x);          db1 = d1.copy()
        return {'W1': dW1, 'b1': db1,
                'W2': dW2, 'b2': db2,
                'W3': dW3, 'b3': db3}

    def update(self, grads: dict, lr: float,
               beta1: float = 0.9, beta2: float = 0.999, eps: float = 1e-8):
        self.t += 1
        # Global gradient norm clipping
        global_norm = np.sqrt(sum(np.sum(grads[k]**2) for k in grads))
        clip_coef = min(1.0, 5.0 / (global_norm + 1e-8))
        params = self._params()
        for k in params:
            g = grads[k] * clip_coef
            self.m[k] = beta1 * self.m[k] + (1 - beta1) * g
            self.v[k] = beta2 * self.v[k] + (1 - beta2) * g**2
            m_hat = self.m[k] / (1 - beta1**self.t)
            v_hat = self.v[k] / (1 - beta2**self.t)
            params[k] -= lr * m_hat / (np.sqrt(v_hat) + eps)
        self.W1, self.b1 = params['W1'], params['b1']
        self.W2, self.b2 = params['W2'], params['b2']
        self.W3, self.b3 = params['W3'], params['b3']


# ─────────────────────────────────────────────────────────────────────────────
# Softmax helpers
# ─────────────────────────────────────────────────────────────────────────────

def softmax(x: np.ndarray) -> np.ndarray:
    ex = np.exp(x - x.max())
    return ex / (ex.sum() + 1e-9)


def log_softmax(x: np.ndarray) -> np.ndarray:
    x_max = x.max()
    return x - x_max - np.log(np.sum(np.exp(x - x_max)) + 1e-9)


# ─────────────────────────────────────────────────────────────────────────────
# PPO Agent
# ─────────────────────────────────────────────────────────────────────────────

class PPOAgent:
    """
    Proximal Policy Optimisation agent with:
      • Clipped surrogate objective (Eq. 17)
      • GAE advantage estimation  (Eq. 18)
      • Entropy bonus             (Eq. 19)
      • Feasibility masking       (Algorithm 2, Line 4)
    """

    def __init__(self, d_state: int, n_actions: int, seed: int = 42):
        np.random.seed(seed)
        self.n_actions = n_actions
        self.actor     = FCNetwork(d_state, n_actions, cfg.PPO_HIDDEN, seed)
        self.critic    = FCNetwork(d_state, 1,         cfg.PPO_HIDDEN, seed+1)

    # ── Action selection ─────────────────────────────────────────────────────

    def act(self, state: np.ndarray,
            mask: np.ndarray = None) -> tuple:
        """
        Sample an action and return (action, log_prob, value).
        mask : boolean array of shape (n_actions,); True = feasible
        """
        logits, actor_cache = self.actor.forward(state)
        value,  _           = self.critic.forward(state)

        # Apply feasibility mask (Eq. Algorithm 2, Line 4)
        if mask is not None:
            logits = logits.copy()
            logits[~mask] = -1e9

        probs    = softmax(logits)
        log_probs = log_softmax(logits)
        action   = int(np.random.choice(self.n_actions, p=probs))
        log_prob  = float(log_probs[action])
        val       = float(value[0])
        return action, log_prob, val, actor_cache

    def get_value(self, state: np.ndarray) -> float:
        val, _ = self.critic.forward(state)
        return float(val[0])

    # ── GAE advantage estimation ─────────────────────────────────────────────

    @staticmethod
    def compute_gae(rewards, values, dones,
                    gamma=cfg.PPO_GAMMA, lam=cfg.PPO_LAMBDA_GAE):
        """
        Generalised Advantage Estimation (Eq. 18).

        Returns (advantages, returns) arrays of the same length as rewards.
        """
        T          = len(rewards)
        advantages = np.zeros(T, dtype=np.float32)
        gae        = 0.0
        for t in reversed(range(T)):
            next_val = values[t + 1] if t + 1 < len(values) else 0.0
            delta    = rewards[t] + gamma * next_val * (1.0 - dones[t]) - values[t]
            gae      = delta + gamma * lam * (1.0 - dones[t]) * gae
            advantages[t] = gae
        returns = advantages + np.array(values[:T], dtype=np.float32)
        # Normalise advantages
        advantages = (advantages - advantages.mean()) / (advantages.std() + 1e-8)
        return advantages, returns

    # ── PPO update ───────────────────────────────────────────────────────────

    def update(self, rollout: dict) -> dict:
        """
        Perform K PPO update epochs on a rollout buffer.

        rollout keys:
          states, actions, log_probs_old, advantages, returns, masks

        Returns dict of mean losses over K epochs.
        """
        states       = rollout["states"]        # (T, d_s)
        actions      = rollout["actions"]       # (T,)
        lp_old       = rollout["log_probs_old"] # (T,)
        advs         = rollout["advantages"]    # (T,)
        rets         = rollout["returns"]       # (T,)
        masks        = rollout["masks"]         # (T, N)  feasibility masks

        T = len(states)
        clip_losses, val_losses, entropies = [], [], []

        for _ in range(cfg.PPO_K_EPOCHS):
            idx = np.random.permutation(T)
            n_minibatches = 4
            mb_size = max(1, T // n_minibatches)
            for start in range(0, T, mb_size):
                bi = idx[start:start + mb_size]

                actor_grad_acc  = {k: np.zeros_like(p)
                                   for k, p in self.actor._params().items()}
                critic_grad_acc = {k: np.zeros_like(p)
                                   for k, p in self.critic._params().items()}
                bs = len(bi)
                c_loss_acc = 0.0
                a_loss_acc = 0.0
                ent_acc    = 0.0

                for i in bi:
                    s   = states[i]
                    a   = int(actions[i])
                    adv = float(advs[i])
                    ret = float(rets[i])
                    lp0 = float(lp_old[i])
                    mk  = masks[i]

                    # Actor forward
                    logits, ac = self.actor.forward(s)
                    logits_m   = logits.copy()
                    logits_m[~mk] = -1e9
                    lps   = log_softmax(logits_m)
                    probs = softmax(logits_m)
                    lp    = float(lps[a])

                    # Importance ratio ρ
                    rho = np.exp(np.clip(lp - lp0, -10.0, 10.0))

                    # Clipped surrogate loss (Eq. 17)
                    clip_val  = np.clip(rho, 1 - cfg.PPO_CLIP_EPS,
                                             1 + cfg.PPO_CLIP_EPS)
                    clip_obj  = -float(min(rho * adv, clip_val * adv))

                    # Entropy bonus
                    entropy   = -float(np.sum(probs * lps))

                    # Value loss
                    val, vc = self.critic.forward(s)
                    v_loss  = float((val[0] - ret) ** 2)

                    # Backprop actor
                    d_logits      = np.zeros_like(logits_m)
                    # Gradient of clipped surrogate w.r.t. log-prob of action a
                    if rho * adv <= clip_val * adv:
                        d_lp = -rho * adv    # unclipped branch → gradient flows through ρ
                    else:
                        d_lp = 0.0            # clipped branch → gradient is zero
                    d_lp /= bs
                    # Gradient through log-softmax: d_logits[j] = d_lp*(δ_{j=a} - p[j])
                    d_logits_surr = -d_lp * probs
                    d_logits_surr[a] += d_lp
                    d_logits += d_logits_surr
                    # Correct entropy gradient through softmax
                    weighted = probs * (lps + 1.0)            # p_j * (log p_j + 1)
                    baseline = np.sum(weighted)               # Σ p_j * (log p_j + 1)
                    d_ent = -probs * (lps + 1.0 - baseline)  # ∂H/∂z_i
                    d_logits += (cfg.PPO_ENTROPY_COEF / bs) * d_ent

                    ag = self.actor.backward(d_logits, ac)
                    for k in actor_grad_acc:
                        actor_grad_acc[k] += ag[k]

                    # Backprop critic
                    d_val = np.array([cfg.PPO_VALUE_COEF * 2.0 * (val[0] - ret) / bs])
                    cg    = self.critic.backward(d_val, vc)
                    for k in critic_grad_acc:
                        critic_grad_acc[k] += cg[k]

                    c_loss_acc += v_loss / bs
                    a_loss_acc += clip_obj / bs
                    ent_acc    += entropy / bs

                self.actor.update(actor_grad_acc,  cfg.PPO_ACTOR_LR)
                self.critic.update(critic_grad_acc, cfg.PPO_CRITIC_LR)
                clip_losses.append(a_loss_acc)
                val_losses.append(c_loss_acc)
                entropies.append(ent_acc)

        return {
            "actor_loss" : float(np.mean(clip_losses)),
            "critic_loss": float(np.mean(val_losses)),
            "entropy"    : float(np.mean(entropies)),
        }


# ─────────────────────────────────────────────────────────────────────────────
# Training loop
# ─────────────────────────────────────────────────────────────────────────────

def train_ppo(lstm_model=None, scaler=None,
              n_jobs_train: int = 100,
              seed: int = 42,
              verbose: bool = True) -> tuple:
    """
    Train the PPO scheduling agent.

    Returns
    -------
    agent   : trained PPOAgent
    history : dict with per-episode metrics
    """
    # Build a representative job set for training (regenerated each episode)
    # We use a temporary env just to get d_state
    sample_jobs = generate_jobs(n_jobs_train, mode="synthetic", seed=seed)
    tmp_env     = ClusterEnv(sample_jobs, lstm_model, scaler)
    d_state     = tmp_env.d_s
    n_actions   = tmp_env.N

    np.random.seed(seed)
    agent   = PPOAgent(d_state, n_actions, seed=seed)
    history = {"reward"      : [],
               "actor_loss"  : [],
               "critic_loss" : [],
               "entropy"     : [],
               "makespan"    : [],
               "sla_rate"    : []}

    if verbose:
        print(f"\n[PPO] Training: d_state={d_state}  "
              f"n_actions={n_actions}  "
              f"episodes={cfg.PPO_N_EPISODES}")

    t0 = time.time()

    for ep in range(1, cfg.PPO_N_EPISODES + 1):
        # Fresh jobs each episode for generalisation
        ep_seed  = seed * 10000 + ep
        jobs_ep  = generate_jobs(n_jobs_train, mode="synthetic",
                                 seed=ep_seed % (2**31 - 1))
        env      = ClusterEnv(jobs_ep, lstm_model, scaler)
        state    = env.reset()

        # ── Collect rollout ──────────────────────────────────────────────
        rollout  = {"states": [], "actions": [], "log_probs_old": [],
                    "values": [], "rewards": [], "dones": [], "masks": []}
        ep_reward = 0.0

        for _ in range(cfg.PPO_ROLLOUT_LEN):
            mask   = env.feasible_mask()
            action, lp, val, _ = agent.act(state, mask)
            ns, reward, done   = env.step(action)

            rollout["states"].append(state.copy())
            rollout["actions"].append(action)
            rollout["log_probs_old"].append(lp)
            rollout["values"].append(val)
            rollout["rewards"].append(reward)
            rollout["dones"].append(float(done))
            rollout["masks"].append(mask.copy())

            ep_reward += reward
            state      = ns
            if done:
                break

        # Bootstrap value for last state
        last_val = agent.get_value(state)
        rollout["values"].append(last_val)

        # GAE
        advs, rets = agent.compute_gae(
            rollout["rewards"], rollout["values"], rollout["dones"])

        rollout_np = {
            "states"       : np.array(rollout["states"],        np.float32),
            "actions"      : np.array(rollout["actions"],       np.int32),
            "log_probs_old": np.array(rollout["log_probs_old"], np.float32),
            "advantages"   : advs,
            "returns"      : rets,
            "masks"        : np.array(rollout["masks"],         bool),
        }

        losses = agent.update(rollout_np)
        m      = env.metrics()

        history["reward"].append(ep_reward)
        history["actor_loss"].append(losses["actor_loss"])
        history["critic_loss"].append(losses["critic_loss"])
        history["entropy"].append(losses["entropy"])
        history["makespan"].append(m["makespan"])
        history["sla_rate"].append(m["sla_rate"])

        if verbose and (ep % 50 == 0 or ep <= 5):
            elapsed = time.time() - t0
            print(f"  Ep {ep:4d}/{cfg.PPO_N_EPISODES}"
                  f"  reward={ep_reward:+.3f}"
                  f"  makespan={m['makespan']:.1f}"
                  f"  SLA={m['sla_rate']*100:.1f}%"
                  f"  actor_loss={losses['actor_loss']:.4f}"
                  f"  entropy={losses['entropy']:.3f}"
                  f"  ({elapsed:.0f}s)")

    if verbose:
        print(f"[PPO] Training complete in {time.time()-t0:.1f}s")

    return agent, history


if __name__ == "__main__":
    from lstm_predictor import train_lstm
    print("Training LSTM first ...")
    model, scaler, _, _ = train_lstm(seed=42, verbose=True)
    print("\nTraining PPO agent ...")
    agent, hist = train_ppo(lstm_model=model, scaler=scaler,
                            n_jobs_train=80, seed=42, verbose=True)
    print(f"\nFinal mean reward (last 50 ep): "
          f"{np.mean(hist['reward'][-50:]):.4f}")
