"""Run the full neDMD pipeline for the binary distillation case study.

The simulator in this folder is run first, then the shared steps in ../neDMD/.
All outputs are written to this folder. The pipeline stops if any step fails.
"""
import os
import subprocess
import sys

HERE = os.path.dirname(os.path.abspath(__file__))
CORE = os.path.join(HERE, os.pardir, 'neDMD')

steps = [
    os.path.join(HERE, 'Example_dist_binary_sim.py'),  # simulate noisy trajectories        -> State Data/
    os.path.join(CORE, 'dictionary_func.py'),          # lift states, train/val split        -> Z_Data/, Validation_Z_Data/
    os.path.join(CORE, 'neDMD.py'),                    # identify A, B and noise e_k         -> AB/
    os.path.join(CORE, 'MHE.py'),                      # estimate e_k on validation data     -> MHE_ej_data/
    os.path.join(CORE, 'Method_Comparison.py'),        # eDMD vs. neDMD-MHE prediction error -> Result_Plots_Separate/
]

for step in steps:
    print(f"Running {os.path.basename(step)}...", flush=True)
    subprocess.run([sys.executable, step], check=True, cwd=HERE)
    print(f"Finished running {os.path.basename(step)}\n", flush=True)
