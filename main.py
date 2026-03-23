"""
main.py
=======
Master script: trains LSTM + PPO, runs all experiments,
and generates all 11 EPS figures.

Usage:
    python main.py            # full run (~30-50 min on 1 CPU core)
    python main.py --quick    # quick test run (~5-10 min, fewer seeds)

Output:
    results/   - CSV and NPY experiment data
    figures/   - Fig1.eps ... Fig11.eps  (and PDF companions for pdflatex)

Paper: "DLRS-Cloud: Deep Reinforcement Learning with LSTM-Based
        Workload Prediction for Adaptive Resource Scheduling in
        Heterogeneous Cloud Clusters"
Journal: Cluster Computing, Springer
"""

import sys
import subprocess
import time

def main():
    t0 = time.time()
    print("=" * 62)
    print("  DLRS-Cloud – Full Simulation Pipeline")
    print("=" * 62)

    # Step 1: Run all experiments (saves results to results/)
    print("\nStep 1: Running experiments ...")
    args = [sys.executable, "run_experiments.py"]
    if "--quick" in sys.argv:
        args.append("--quick")
    ret = subprocess.run(args, cwd=".")
    if ret.returncode != 0:
        print("ERROR: run_experiments.py failed"); sys.exit(1)

    # Step 2: Generate all figures from saved results
    print("\nStep 2: Generating figures ...")
    ret = subprocess.run([sys.executable, "plot_figures.py"], cwd=".")
    if ret.returncode != 0:
        print("ERROR: plot_figures.py failed"); sys.exit(1)

    elapsed = (time.time() - t0) / 60
    print(f"\n{'='*62}")
    print(f"Pipeline complete in {elapsed:.1f} minutes.")
    print(f"Figures: figures/Fig1.eps ... figures/Fig11.eps")
    print(f"Results: results/*.csv and results/*.npy")
    print(f"{'='*62}")


if __name__ == "__main__":
    main()
