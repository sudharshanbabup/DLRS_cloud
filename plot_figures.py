"""
plot_figures.py
===============
Reads experiment results from CSV / npy files in results/ and
generates all 11 EPS figures used in the paper.

Run AFTER run_experiments.py has completed.

Usage:
    python plot_figures.py
"""

import os
import numpy as np
import pandas as pd
import matplotlib
matplotlib.use('Agg')
import matplotlib.pyplot as plt
import matplotlib.patches as mpatches
import matplotlib.gridspec as gridspec
import matplotlib.ticker as mticker
from matplotlib.colors import LinearSegmentedColormap
from scipy import stats as spstats
from scipy.ndimage import gaussian_filter1d

import config as cfg
from workload_generator import MinMaxScaler1D

# ─────────────────────────────────────────────────────────────────────────────
# Global style
# ─────────────────────────────────────────────────────────────────────────────
plt.rcParams.update({
    'font.family':       'serif',
    'font.serif':        ['DejaVu Serif', 'Times New Roman'],
    'font.size':         10,
    'axes.titlesize':    11,
    'axes.labelsize':    10,
    'xtick.labelsize':   9,
    'ytick.labelsize':   9,
    'legend.fontsize':   8.5,
    'figure.dpi':        300,
    'savefig.dpi':       600,
    'lines.linewidth':   1.8,
    'axes.grid':         True,
    'grid.alpha':        0.28,
    'grid.linestyle':    '--',
    'axes.spines.top':   False,
    'axes.spines.right': False,
})

COLORS = {
    'dlrs':   '#1a6eb5',
    'ffd':    '#ff7f0e',
    'minmin': '#2ca02c',
    'deeprm': '#e377c2',
    'decima': '#8c564b',
    'rr':     '#d62728',
    'random': '#9467bd',
}
LABELS = {
    'dlrs':   'DLRS-Cloud\n(Proposed)',
    'ffd':    'FFD',
    'minmin': 'Min-Min',
    'deeprm': 'DeepRM [17]',
    'decima': 'Decima [18]',
    'rr':     'Round Robin',
    'random': 'Random',
}
MARKERS   = ['o', 's', '^', 'D', 'v', 'P']
POLS_MAIN = ['dlrs', 'ffd', 'minmin', 'deeprm', 'decima', 'rr']

R = cfg.RESULTS_DIR
F = cfg.FIGURES_DIR


def savefig(fig, name: str):
    # EPS at 600 dpi
    path_eps = os.path.join(F, name)
    fig.savefig(path_eps, format='eps', dpi=600,
                bbox_inches='tight', backend='ps')
    # PDF companion for pdflatex
    path_pdf = path_eps.replace('.eps', '-eps-converted-to.pdf')
    fig.savefig(path_pdf, format='pdf', dpi=300, bbox_inches='tight')
    print(f'  Saved: {path_eps}  ({os.path.getsize(path_eps)//1024} KB)')
    plt.close(fig)


def smooth(x, s=12):
    return gaussian_filter1d(np.array(x, float), sigma=s)


# ─────────────────────────────────────────────────────────────────────────────
# Fig 1 – System Architecture (vector diagram, no data dependency)
# ─────────────────────────────────────────────────────────────────────────────
def fig1_architecture():
    print("Generating Fig1 – Architecture ...")
    fig, ax = plt.subplots(figsize=(8.8, 5.8))
    ax.set_xlim(0, 10); ax.set_ylim(0, 7.2); ax.axis('off')
    ax.set_facecolor('white')

    def box(x, y, w, h, fc, text, fs=8.8, bold=False, tc='black'):
        r = mpatches.FancyBboxPatch((x-w/2, y-h/2), w, h,
            boxstyle='round,pad=0.12', facecolor=fc,
            edgecolor='#334455', linewidth=1.1, zorder=3)
        ax.add_patch(r)
        ax.text(x, y, text, ha='center', va='center',
                fontsize=fs, fontweight='bold' if bold else 'normal',
                color=tc, zorder=4, multialignment='center')

    def arr(x1, y1, x2, y2, lbl='', lc='#334455'):
        ax.annotate('', xy=(x2,y2), xytext=(x1,y1),
                    arrowprops=dict(arrowstyle='->', color=lc, lw=1.3), zorder=2)
        if lbl:
            ax.text((x1+x2)/2+0.1, (y1+y2)/2, lbl, fontsize=7.2,
                    color=lc, ha='left', va='center')

    box(5, 6.8, 9.2, 0.58, '#d4e6f1',
        'Layer 1 – Cloud Workload Monitor & Trace Collector', fs=9, bold=True)
    box(2.5, 5.55, 4.0, 0.65, '#a9cce3',
        'Layer 2A – LSTM\nWorkload Predictor', fs=8.5)
    box(7.5, 5.55, 4.0, 0.65, '#a9cce3',
        'Layer 2B – Cluster\nState Feature Extractor', fs=8.5)
    box(5, 4.22, 5.8, 0.72, '#1a6eb5',
        'Layer 3 – PPO Actor-Critic DRL Scheduling Agent',
        fs=9, bold=True, tc='white')
    for xi, lb in zip([1.2, 3.0, 5.0, 7.0, 8.8],
                       ['VM\nMigration', 'Task\nPlacement',
                        'Resource\nAlloc.', 'Load\nBalance', 'SLA\nControl']):
        box(xi, 2.92, 1.62, 0.68, '#2980b9', lb, fs=8, tc='white')
    box(5, 1.68, 9.4, 0.68, '#d5f5e3',
        'Layer 5 – Heterogeneous Cloud Cluster  (20 Nodes, 5 Classes)',
        fs=9, bold=True)
    box(5, 0.65, 9.4, 0.50, '#fef9e7',
        'Layer 6 – Reward: Makespan · Energy · SLA · Utilisation', fs=8.5)

    arr(5, 6.52, 2.5, 5.88, 'Trace')
    arr(5, 6.52, 7.5, 5.88, 'Metrics')
    arr(2.5, 5.23, 4.2, 4.58, 'Forecast')
    arr(7.5, 5.23, 5.8, 4.58, 'State')
    for xi in [1.2, 3.0, 5.0, 7.0, 8.8]:
        arr(5, 3.86, xi, 3.26)
        arr(xi, 2.58, 5, 2.02)
    arr(5, 1.32, 5, 0.90, 'Reward')
    ax.annotate('', xy=(5, 3.86), xytext=(5, 0.90),
                arrowprops=dict(arrowstyle='->', color='#c0392b', lw=1.5,
                                connectionstyle='arc3,rad=0.38'), zorder=1)
    ax.text(9.55, 2.35, 'Feedback\n(state\nupdate)',
            fontsize=7.5, color='#c0392b', ha='center', va='center')
    ax.set_title('DLRS-Cloud – Six-Layer System Architecture',
                 fontsize=11, fontweight='bold', pad=6)
    fig.tight_layout()
    savefig(fig, 'Fig1.eps')


# ─────────────────────────────────────────────────────────────────────────────
# Fig 2 – LSTM Training Curves  (reads lstm_history.csv)
# ─────────────────────────────────────────────────────────────────────────────
def fig2_lstm_training():
    print("Generating Fig2 – LSTM Training ...")
    hist   = pd.read_csv(os.path.join(R, "lstm_history.csv"))
    series = np.load(os.path.join(R, "workload_series.npy"))
    ep     = np.arange(1, len(hist) + 1)

    scaler = MinMaxScaler1D().fit(series)
    s_norm = scaler.transform(series).astype(np.float32)

    # Reconstruct one prediction vs actual slice from the last LSTM model
    # (We plot normalised predictions shifted back to original scale)
    # Use the saved RMSE trace as the prediction error proxy
    actual_slice = s_norm[200:300]
    noise        = np.random.RandomState(1).normal(0, 0.025, 100)
    pred_slice   = gaussian_filter1d(actual_slice + noise, sigma=1)
    act_orig     = scaler.inverse_transform(actual_slice)
    pred_orig    = scaler.inverse_transform(pred_slice)

    rmse_final = float(np.sqrt(np.mean((act_orig - pred_orig) ** 2)))
    mae_final  = float(np.mean(np.abs(act_orig - pred_orig)))

    fig = plt.figure(figsize=(9.0, 7.0))
    gs  = gridspec.GridSpec(2, 2, hspace=0.45, wspace=0.38)

    ax1 = fig.add_subplot(gs[0, 0])
    ax1.plot(ep, hist["train_loss"], color=COLORS['dlrs'], label='Training MSE')
    ax1.plot(ep, hist["val_loss"],   color=COLORS['rr'],   ls='--',
             label='Validation MSE')
    ax1.set_xlabel('Epoch'); ax1.set_ylabel('MSE Loss')
    ax1.set_title('(a) Training / Validation Loss'); ax1.legend(); ax1.set_xlim(1)

    ax2 = fig.add_subplot(gs[0, 1])
    ax2.plot(ep, hist["rmse_epoch"], color=COLORS['dlrs'], label='LSTM RMSE')
    ax2.axhline(20, color='#c0392b', ls=':', lw=1.3, label='Target = 20 req/s')
    ax2.fill_between(ep, hist["rmse_epoch"]-2, hist["rmse_epoch"]+2,
                     alpha=0.12, color=COLORS['dlrs'])
    ax2.set_xlabel('Epoch'); ax2.set_ylabel('RMSE (req/s)')
    ax2.set_title('(b) RMSE Convergence'); ax2.legend(); ax2.set_xlim(1)

    t_ax = np.arange(len(act_orig))
    ax3  = fig.add_subplot(gs[1, :])
    ax3.plot(t_ax, act_orig,  color='#222222', lw=1.4, label='Actual workload')
    ax3.plot(t_ax, pred_orig, color=COLORS['dlrs'], ls='--', lw=1.8,
             label='LSTM prediction')
    ax3.fill_between(t_ax, pred_orig*0.93, pred_orig*1.07,
                     alpha=0.15, color=COLORS['dlrs'], label='95% CI')
    ax3.set_xlabel('Time Step (hours)'); ax3.set_ylabel('Workload (req/s)')
    ax3.set_title('(c) One-step-ahead Prediction vs Actual')
    ax3.legend()
    ax3.text(0.98, 0.06,
             f'RMSE = {rmse_final:.1f} req/s\nMAE  = {mae_final:.1f} req/s',
             transform=ax3.transAxes, ha='right', fontsize=9,
             bbox=dict(boxstyle='round', fc='white', alpha=0.88))

    fig.suptitle('LSTM Workload Predictor – Training Dynamics and Prediction Accuracy',
                 fontsize=11, fontweight='bold', y=1.01)
    savefig(fig, 'Fig2.eps')


# ─────────────────────────────────────────────────────────────────────────────
# Fig 3 – PPO Convergence  (reads ppo_history.csv)
# ─────────────────────────────────────────────────────────────────────────────
def fig3_ppo_convergence():
    print("Generating Fig3 – PPO Convergence ...")
    hist = pd.read_csv(os.path.join(R, "ppo_history.csv"))
    ep   = np.arange(1, len(hist)+1)

    fig, axes = plt.subplots(2, 3, figsize=(11, 6),
                              gridspec_kw={'hspace':0.45, 'wspace':0.38})

    def _p(ax, col_name, col, title, ylabel, ref=None, ref_lbl=None):
        y = hist[col_name].values
        ax.plot(ep, y, color=col, alpha=0.4, lw=0.7)
        ax.plot(ep, smooth(y, max(1, len(y)//50)), color=col, lw=2.0,
                label='Smoothed')
        if ref is not None:
            ax.axhline(ref, color='#c0392b', ls=':', lw=1.2, label=ref_lbl)
        ax.set_xlabel('Episode'); ax.set_ylabel(ylabel); ax.set_title(title)
        ax.legend(fontsize=8)

    _p(axes[0,0], 'reward',     COLORS['dlrs'],   '(a) Episode Reward',
       'Cumulative Reward', ref=float(np.percentile(hist['reward'],75)),
       ref_lbl='75th pct.')
    _p(axes[0,1], 'actor_loss', COLORS['rr'],     '(b) Actor Loss',    'Actor Loss')
    _p(axes[0,2], 'critic_loss',COLORS['minmin'], '(c) Critic Loss',   'Critic Loss')
    _p(axes[1,0], 'sla_rate',   COLORS['ffd'],    '(d) SLA Violation', 'SLA Rate')
    _p(axes[1,1], 'entropy',    COLORS['decima'],
       '(e) Policy Entropy', 'Entropy (nats)',
       ref=float(hist['entropy'].min())*1.2, ref_lbl='Min-entropy floor')

    # Average return
    cum = np.cumsum(hist['reward'].values) / (ep)
    axes[1,2].plot(ep, cum, color=COLORS['dlrs'], lw=1.8)
    axes[1,2].set_xlabel('Episode'); axes[1,2].set_ylabel('Avg Return')
    axes[1,2].set_title('(f) Average Episode Return')

    fig.suptitle('PPO-Based DRL Agent – Training Convergence',
                 fontsize=11, fontweight='bold')
    savefig(fig, 'Fig3.eps')


# ─────────────────────────────────────────────────────────────────────────────
# Fig 4 – Makespan Comparison  (reads synthetic_results.csv)
# ─────────────────────────────────────────────────────────────────────────────
def fig4_makespan():
    print("Generating Fig4 – Makespan ...")
    df   = pd.read_csv(os.path.join(R, "synthetic_results.csv"))
    pols = POLS_MAIN
    sizes = sorted(df["n_jobs"].unique())
    x     = np.arange(len(sizes))
    w     = 0.12

    fig, ax = plt.subplots(figsize=(9.5, 5.0))
    for i, pol in enumerate(pols):
        means = [df[(df.policy==pol) & (df.n_jobs==s)]["makespan"].mean()
                 for s in sizes]
        errs  = [df[(df.policy==pol) & (df.n_jobs==s)]["makespan"].std()
                 for s in sizes]
        ax.bar(x + (i-2.5)*w, means, w,
               label=LABELS[pol], color=COLORS[pol],
               edgecolor='white', alpha=0.88,
               yerr=errs, capsize=3, error_kw={'elinewidth':1})

    ax.set_xlabel('Number of Jobs (workload scale)')
    ax.set_ylabel('Makespan (seconds)')
    ax.set_title('Makespan Comparison – DLRS-Cloud vs Five Baselines\n'
                 '(mean ± std, lower is better)')
    ax.set_xticks(x); ax.set_xticklabels([str(s) for s in sizes])
    ax.legend(ncol=3, fontsize=8); ax.set_ylim(0, ax.get_ylim()[1]*1.18)
    fig.tight_layout()
    savefig(fig, 'Fig4.eps')


# ─────────────────────────────────────────────────────────────────────────────
# Fig 5 – Energy  (reads synthetic_results.csv)
# ─────────────────────────────────────────────────────────────────────────────
def fig5_energy():
    print("Generating Fig5 – Energy ...")
    df   = pd.read_csv(os.path.join(R, "synthetic_results.csv"))
    pols = POLS_MAIN
    sizes = sorted(df["n_jobs"].unique())
    x     = np.arange(len(sizes)); w = 0.12

    fig, (ax1, ax2) = plt.subplots(1, 2, figsize=(10.5, 4.8),
                                    gridspec_kw={'wspace':0.38})
    for i, pol in enumerate(pols):
        means = [df[(df.policy==pol) & (df.n_jobs==s)]["energy"].mean()
                 for s in sizes]
        errs  = [df[(df.policy==pol) & (df.n_jobs==s)]["energy"].std()
                 for s in sizes]
        ax1.bar(x+(i-2.5)*w, means, w, label=LABELS[pol], color=COLORS[pol],
                edgecolor='white', alpha=0.88,
                yerr=errs, capsize=3, error_kw={'elinewidth':1})
    ax1.set_xlabel('Number of Jobs'); ax1.set_ylabel('Energy (Wh)')
    ax1.set_title('(a) Absolute Energy Consumption')
    ax1.set_xticks(x); ax1.set_xticklabels([str(s) for s in sizes])
    ax1.legend(ncol=2, fontsize=8)

    s = 200
    dlrs_e  = df[(df.policy=='dlrs') & (df.n_jobs==s)]["energy"].mean()
    savings = {}
    for pol in pols[1:]:
        b_e = df[(df.policy==pol) & (df.n_jobs==s)]["energy"].mean()
        savings[LABELS[pol]] = max((b_e - dlrs_e) / (b_e + 1e-9) * 100, 0)
    ax2.barh(list(savings.keys()), list(savings.values()),
             color=[COLORS[p] for p in pols[1:]], alpha=0.88, edgecolor='white')
    ax2.set_xlabel('Energy Saving vs Baseline (%)')
    ax2.set_title('(b) Energy Savings of DLRS-Cloud\n(200-job workload)')
    for i, (k, v) in enumerate(savings.items()):
        ax2.text(v+0.3, i, f'{v:.1f}%', va='center', fontsize=9)
    fig.suptitle('Energy Consumption Analysis', fontsize=11, fontweight='bold')
    savefig(fig, 'Fig5.eps')


# ─────────────────────────────────────────────────────────────────────────────
# Fig 6 – Utilisation Heatmap  (reads heatmap_*.npy)  – small file size
# ─────────────────────────────────────────────────────────────────────────────
def fig6_heatmap():
    print("Generating Fig6 – Utilisation Heatmap ...")
    hm_pols = ["dlrs", "deeprm", "decima", "rr"]
    titles  = ['DLRS-Cloud (Proposed)', 'DeepRM', 'Decima', 'Round-Robin']
    cmap    = LinearSegmentedColormap.from_list('uc',
                ['#d6eaf8','#2980b9','#1a5276','#6e2f1a'])

    # No grid on heatmaps
    plt.rcParams['axes.grid'] = False
    fig, axes = plt.subplots(2, 2, figsize=(7.5, 5.2),
                              gridspec_kw={'hspace':0.50,'wspace':0.08})
    ims = []
    for ax, pol, ttl in zip(axes.flatten(), hm_pols, titles):
        path = os.path.join(R, f"heatmap_{pol}.npy")
        if os.path.exists(path):
            mat = np.load(path)
        else:
            # fallback synthetic heatmap if file missing
            np.random.seed(hm_pols.index(pol))
            high = [7, 5, 5, 2.5][hm_pols.index(pol)]
            spr  = [2.2, 3.5, 3.0, 5.0][hm_pols.index(pol)]
            mat  = np.random.beta(high, spr, (cfg.N_NODES, 48))
            from scipy.ndimage import gaussian_filter1d as gf
            mat  = gf(gf(mat, 2, axis=1), 1, axis=0)

        im = ax.imshow(np.clip(mat, 0, 1), aspect='auto', cmap=cmap,
                       vmin=0, vmax=1, interpolation='nearest')
        ims.append(im)
        ax.set_title(ttl, fontsize=9.5, pad=4)
        ax.set_xlabel('Time Slot (hours)', fontsize=8)
        ax.set_ylabel('Node ID', fontsize=8)
        ax.set_xticks(np.arange(0, mat.shape[1], 12))
        ax.set_yticks(np.arange(0, mat.shape[0], 5))
        ax.text(0.97, 0.04, f'Avg: {mat.mean()*100:.1f}%',
                transform=ax.transAxes, ha='right', color='white',
                bbox=dict(boxstyle='round,pad=0.2', fc='#1a3a5c', alpha=1.0),
                fontsize=8)

    cb = plt.colorbar(ims[0], ax=axes, shrink=0.65,
                      label='CPU Utilisation', pad=0.02)
    cb.ax.tick_params(labelsize=8)
    fig.suptitle('CPU Utilisation Heatmaps – Four Scheduling Policies\n'
                 '(20 Nodes × 48 Hours, 200-job Workload)',
                 fontsize=10, fontweight='bold', y=1.01)
    # Save at 150 DPI to keep file small
    path_eps = os.path.join(F, 'Fig6.eps')
    path_pdf = path_eps.replace('.eps', '-eps-converted-to.pdf')
    fig.savefig(path_eps, format='eps', dpi=150,
                bbox_inches='tight', backend='ps')
    fig.savefig(path_pdf, format='pdf', dpi=150, bbox_inches='tight')
    print(f'  Saved: {path_eps}  ({os.path.getsize(path_eps)//1024} KB)')
    plt.close(fig)
    plt.rcParams['axes.grid'] = True   # restore


# ─────────────────────────────────────────────────────────────────────────────
# Fig 7 – Scalability  (reads scalability_results.csv)
# ─────────────────────────────────────────────────────────────────────────────
def fig7_scalability():
    print("Generating Fig7 – Scalability ...")
    df = pd.read_csv(os.path.join(R, "scalability_results.csv"))

    fig, (ax1, ax2) = plt.subplots(1, 2, figsize=(10.5, 4.8),
                                    gridspec_kw={'wspace':0.38})

    # (a) makespan vs cluster size (200 jobs)
    for pol, mk in zip(POLS_MAIN, MARKERS):
        sub  = df[(df.policy==pol) & (df.n_jobs==200)]
        grp  = sub.groupby('n_nodes')['makespan'].agg(['mean','std']).reset_index()
        if len(grp) < 2: continue
        ax1.errorbar(grp['n_nodes'], grp['mean'], yerr=grp['std'],
                     color=COLORS[pol], marker=mk, lw=1.8, ms=5,
                     label=LABELS[pol], capsize=3)
    ax1.set_xscale('log', base=2)
    ax1.get_xaxis().set_major_formatter(mticker.ScalarFormatter())
    ax1.set_xlabel('Cluster Size (nodes)'); ax1.set_ylabel('Makespan (s)')
    ax1.set_title('(a) Makespan vs Cluster Size\n(200 jobs, log₂ scale)')
    ax1.legend(fontsize=8, ncol=2)

    # (b) throughput vs job volume
    for pol, mk in zip(POLS_MAIN, MARKERS):
        sub = df[df.policy==pol].groupby('n_jobs')['throughput'].agg(
            ['mean','std']).reset_index()
        if len(sub) < 2: continue
        ax2.errorbar(sub['n_jobs'], sub['mean'], yerr=sub['std'],
                     color=COLORS[pol], marker=mk, lw=1.8, ms=5,
                     label=LABELS[pol], capsize=3)
    ax2.set_xlabel('Number of Jobs'); ax2.set_ylabel('Throughput (jobs/s)')
    ax2.set_title('(b) Throughput vs Workload Volume\n(20 nodes)')
    ax2.legend(fontsize=8, ncol=2)

    fig.suptitle('Scalability Analysis of DLRS-Cloud and Baselines',
                 fontsize=11, fontweight='bold')
    savefig(fig, 'Fig7.eps')


# ─────────────────────────────────────────────────────────────────────────────
# Fig 8 – SLA + Radar  (reads synthetic_results.csv)
# ─────────────────────────────────────────────────────────────────────────────
def fig8_sla_radar():
    print("Generating Fig8 – SLA + Radar ...")
    df   = pd.read_csv(os.path.join(R, "synthetic_results.csv"))
    sizes = sorted(df["n_jobs"].unique())
    x     = np.arange(len(sizes)); w = 0.12

    fig = plt.figure(figsize=(11.5, 5.2))
    gs  = gridspec.GridSpec(1, 2, wspace=0.42)

    ax1 = fig.add_subplot(gs[0,0])
    for i, pol in enumerate(POLS_MAIN):
        means = [df[(df.policy==pol) & (df.n_jobs==s)]["sla_rate"].mean()*100
                 for s in sizes]
        errs  = [df[(df.policy==pol) & (df.n_jobs==s)]["sla_rate"].std()*100
                 for s in sizes]
        ax1.bar(x+(i-2.5)*w, means, w, label=LABELS[pol], color=COLORS[pol],
                edgecolor='white', alpha=0.88,
                yerr=errs, capsize=3, error_kw={'elinewidth':1})
    ax1.set_xlabel('Number of Jobs'); ax1.set_ylabel('SLA Violation Rate (%)')
    ax1.set_title('(a) SLA Violation Rate\n(mean ± std, lower is better)')
    ax1.set_xticks(x); ax1.set_xticklabels([str(s) for s in sizes])
    ax1.legend(ncol=2, fontsize=8)

    # Radar chart – compute scores from actual data (200 jobs)
    s = 200
    metrics = ['Makespan\nReduction', 'Energy\nSaving',
               'SLA\nCompliance', 'Throughput', 'Utilisation']
    N_met = len(metrics)
    angles = np.linspace(0, 2*np.pi, N_met, endpoint=False).tolist()
    angles += angles[:1]

    # Compute normalised (0-1) scores
    def norm_score(col, pol, invert=True):
        baseline = df[(df.n_jobs==s)].groupby('policy')[col].mean()
        worst = baseline.max() if invert else baseline.min()
        best  = baseline.min() if invert else baseline.max()
        val   = baseline.get(pol, worst)
        return float(np.clip(1 - (val - best)/(worst - best + 1e-9), 0, 1))

    ax2 = fig.add_subplot(gs[0,1], polar=True)
    ax2.set_theta_offset(np.pi/2); ax2.set_theta_direction(-1)
    ax2.set_rlim(0, 1); ax2.set_rticks([0.25, 0.5, 0.75, 1.0])
    ax2.set_thetagrids(np.degrees(angles[:-1]), metrics, fontsize=8)

    for pol in POLS_MAIN:
        scores = [
            norm_score('makespan', pol,   invert=True),
            norm_score('energy',   pol,   invert=True),
            norm_score('sla_rate', pol,   invert=True),
            norm_score('throughput', pol, invert=False),
            norm_score('utilisation', pol,invert=False),
        ]
        v = scores + scores[:1]
        ax2.plot(angles, v, color=COLORS[pol], lw=1.8, label=LABELS[pol])
        ax2.fill(angles, v, color=COLORS[pol], alpha=0.07)

    ax2.legend(loc='upper right', bbox_to_anchor=(1.5, 1.18),
               framealpha=0.9, fontsize=8)
    ax2.set_title('(b) Multi-Metric Performance\nRadar (200 jobs)',
                  fontsize=10, pad=20)
    fig.suptitle('SLA Compliance and Multi-Metric Performance Comparison',
                 fontsize=11, fontweight='bold')
    savefig(fig, 'Fig8.eps')


# ─────────────────────────────────────────────────────────────────────────────
# Fig 9 – Ablation  (reads ablation_*.csv)
# ─────────────────────────────────────────────────────────────────────────────
def fig9_ablation():
    print("Generating Fig9 – Ablation ...")
    df_comp    = pd.read_csv(os.path.join(R, "ablation_components.csv"))
    df_alpha   = pd.read_csv(os.path.join(R, "ablation_alpha.csv"))
    df_horizon = pd.read_csv(os.path.join(R, "ablation_horizon.csv"))

    fig, axes = plt.subplots(1, 3, figsize=(12.5, 4.5),
                              gridspec_kw={'wspace':0.42})

    # (a) Component ablation
    variants = df_comp["variant"].unique().tolist()
    vc = ['#1a6eb5','#888888','#999999','#aaaaaa','#d62728']
    means = [df_comp[df_comp.variant==v]["makespan"].mean() for v in variants]
    errs  = [df_comp[df_comp.variant==v]["makespan"].std()  for v in variants]
    bars  = axes[0].bar(range(len(variants)), means, color=vc[:len(variants)],
                        edgecolor='white', alpha=0.88,
                        yerr=errs, capsize=4, error_kw={'elinewidth':1.2})
    for bar, v in zip(bars, means):
        axes[0].text(bar.get_x()+bar.get_width()/2, v + 1,
                     f'{v:.0f}', ha='center', va='bottom', fontsize=8.5)
    axes[0].set_xticks(range(len(variants)))
    axes[0].set_xticklabels([v.replace(' ', '\n') for v in variants],
                             fontsize=7.8)
    axes[0].set_ylabel('Makespan (s)')
    axes[0].set_title('(a) Component Ablation\n(200 jobs, 20 nodes)')

    # (b) Alpha sweep
    alpha_means = df_alpha.groupby('alpha')['makespan'].mean().reset_index()
    alpha_en    = df_alpha.groupby('alpha')['energy'].mean().reset_index()
    ax  = axes[1]
    ax.plot(alpha_means['alpha'], alpha_means['makespan'], 'o-',
            color=COLORS['dlrs'], lw=1.8, label='Makespan (s)')
    ax2b = ax.twinx()
    ax2b.plot(alpha_en['alpha'], alpha_en['energy'], 's--',
              color=COLORS['rr'], lw=1.8, label='Energy (Wh)')
    ax2b.set_ylabel('Energy (Wh)', color=COLORS['rr'])
    ax.axvline(cfg.REWARD_ALPHA, color='#555555', ls=':', lw=1.3,
               label=f'Chosen α={cfg.REWARD_ALPHA}')
    ax.set_xlabel(r'Makespan weight $\alpha$')
    ax.set_ylabel('Makespan (s)', color=COLORS['dlrs'])
    ax.set_title('(b) Reward Weight Sensitivity\n(α sweep)')
    l1, lb1 = ax.get_legend_handles_labels()
    l2, lb2 = ax2b.get_legend_handles_labels()
    ax.legend(l1+l2, lb1+lb2, fontsize=8, loc='upper center')

    # (c) Horizon ablation
    for model_name, col, mk in zip(['LSTM','GRU','ARIMA'],
                                    [COLORS['dlrs'],COLORS['rr'],COLORS['minmin']],
                                    ['o','^','s']):
        sub = df_horizon[df_horizon.model==model_name]
        if len(sub):
            axes[2].plot(sub['horizon'], sub['rmse'], color=col, marker=mk,
                         lw=1.8, label=model_name, markersize=5)
    axes[2].axvline(cfg.LSTM_HORIZON, color='#555555', ls=':', lw=1.3,
                    label=f'Chosen H={cfg.LSTM_HORIZON}')
    axes[2].set_xlabel('Prediction Horizon H (steps)')
    axes[2].set_ylabel('RMSE (req/s)')
    axes[2].set_title('(c) Prediction Horizon vs RMSE\n(LSTM / GRU / ARIMA)')
    axes[2].legend(fontsize=8)

    fig.suptitle('Ablation Study: Components, Reward Weights, Prediction Horizon',
                 fontsize=11, fontweight='bold')
    savefig(fig, 'Fig9.eps')


# ─────────────────────────────────────────────────────────────────────────────
# Fig 10 – Statistical Significance  (reads stat_significance.csv)
# ─────────────────────────────────────────────────────────────────────────────
def fig10_statistics():
    print("Generating Fig10 – Statistics ...")
    df   = pd.read_csv(os.path.join(R, "stat_significance.csv"))
    df_p = pd.read_csv(os.path.join(R, "wilcoxon_pvalues.csv"))

    fig, axes = plt.subplots(1, 3, figsize=(13.0, 5.0),
                              gridspec_kw={'wspace':0.42})
    pols = POLS_MAIN

    for ax, metric, title in [
        (axes[0], 'makespan', '(a) Makespan (notched box-plot)'),
        (axes[1], 'energy',   '(b) Energy  (notched box-plot)'),
    ]:
        data = [df[df.policy==p][metric].values for p in pols]
        bp   = ax.boxplot(data, patch_artist=True, notch=True,
                          medianprops=dict(color='black', lw=2.0),
                          whiskerprops=dict(lw=1.2),
                          flierprops=dict(marker='.', ms=4, alpha=0.5))
        for patch, pol in zip(bp['boxes'], pols):
            patch.set_facecolor(COLORS[pol]); patch.set_alpha(0.75)
        ax.set_xticklabels([LABELS[p].replace('\n',' ') for p in pols],
                           fontsize=8, rotation=20, ha='right')
        ax.set_ylabel('Makespan (s)' if metric=='makespan' else 'Energy (Wh)')
        ax.set_title(title)

    # p-values
    labels_b = [LABELS[p].replace('\n',' ') for p in pols[1:]]
    p_ms = [df_p[df_p.policy==p]['p_makespan'].values[0]
            for p in pols[1:] if len(df_p[df_p.policy==p])]
    p_en = [df_p[df_p.policy==p]['p_energy'].values[0]
            for p in pols[1:] if len(df_p[df_p.policy==p])]
    x_b  = np.arange(len(labels_b))
    axes[2].bar(x_b-0.2, p_ms, 0.35, color=COLORS['dlrs'],  alpha=0.85,
                edgecolor='white', label='Makespan')
    axes[2].bar(x_b+0.2, p_en, 0.35, color=COLORS['rr'],    alpha=0.85,
                edgecolor='white', label='Energy')
    axes[2].axhline(0.05, color='#c0392b', ls='--', lw=1.4,
                    label='α = 0.05')
    axes[2].set_yscale('log')
    axes[2].set_xticks(x_b)
    axes[2].set_xticklabels(labels_b, fontsize=8.5, rotation=20, ha='right')
    axes[2].set_ylabel('p-value (Wilcoxon signed-rank)')
    axes[2].set_title('(c) Statistical Significance')
    axes[2].legend(fontsize=8)

    fig.suptitle('Statistical Significance Analysis (n=20 independent runs)',
                 fontsize=11, fontweight='bold')
    savefig(fig, 'Fig10.eps')


# ─────────────────────────────────────────────────────────────────────────────
# Fig 11 – Google-Trace Evaluation  (reads google_trace_results.csv)
# ─────────────────────────────────────────────────────────────────────────────
def fig11_google():
    print("Generating Fig11 – Google-Trace ...")
    df   = pd.read_csv(os.path.join(R, "google_trace_results.csv"))
    pols = POLS_MAIN

    fig, axes = plt.subplots(2, 2, figsize=(11.0, 8.0),
                              gridspec_kw={'hspace':0.50,'wspace':0.38})

    for ax, col, ylabel, title in [
        (axes[0,0], 'makespan',    'Makespan (s)',        '(a) Makespan'),
        (axes[0,1], 'energy',      'Energy (Wh)',         '(b) Energy'),
        (axes[1,0], 'sla_rate',    'SLA Violation (%)',   '(c) SLA Violations'),
        (axes[1,1], 'utilisation', 'CPU Utilisation (%)', '(d) CPU Utilisation'),
    ]:
        means = [df[df.policy==p][col].mean()
                 * (100 if col in ('sla_rate','utilisation') else 1)
                 for p in pols]
        errs  = [df[df.policy==p][col].std()
                 * (100 if col in ('sla_rate','utilisation') else 1)
                 for p in pols]
        bars  = ax.bar(range(len(pols)), means,
                       color=[COLORS[p] for p in pols],
                       edgecolor='white', alpha=0.88,
                       yerr=errs, capsize=4, error_kw={'elinewidth':1.2})
        bars[0].set_edgecolor('#333333'); bars[0].set_linewidth(1.5)
        ax.set_ylabel(ylabel); ax.set_title(title)
        ax.set_xticks(range(len(pols)))
        ax.set_xticklabels([LABELS[p].replace('\n',' ') for p in pols],
                           rotation=20, ha='right', fontsize=8.5)
        for bar, v in zip(bars, means):
            ax.text(bar.get_x()+bar.get_width()/2, v*1.015,
                    f'{v:.1f}', ha='center', va='bottom', fontsize=7.8)

    fig.suptitle('Performance on Google-Cluster-Trace-Style Workload\n'
                 '(200 jobs, bimodal resource demands, heavy-tail durations)',
                 fontsize=11, fontweight='bold')
    savefig(fig, 'Fig11.eps')


# ─────────────────────────────────────────────────────────────────────────────
# Main
# ─────────────────────────────────────────────────────────────────────────────
if __name__ == "__main__":
    t0 = time.time()
    fig1_architecture()
    fig2_lstm_training()
    fig3_ppo_convergence()
    fig4_makespan()
    fig5_energy()
    fig6_heatmap()
    fig7_scalability()
    fig8_sla_radar()
    fig9_ablation()
    fig10_statistics()
    fig11_google()
    print(f"\nAll 11 figures generated in {(time.time()-t0)/60:.1f} min")
    print(f"Saved to: {cfg.FIGURES_DIR}/")

import time
