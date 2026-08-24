import os
import sys
import subprocess
import time

BASE_DIR = os.path.dirname(os.path.abspath(__file__))
PYTHON = os.path.join(BASE_DIR, ".venv", "bin", "python3")
if not os.path.exists(PYTHON):
    PYTHON = sys.executable

def log_section(title):
    print("\n" + "="*70)
    print(f"🚀 {title.upper()}")
    print("="*70)

def run_step(desc, script_name):
    script_path = os.path.join(BASE_DIR, script_name)
    print(f"\n▶ Executing: {desc} ({script_name})")
    start = time.time()
    res = subprocess.run([PYTHON, script_path], capture_output=True, text=True)
    elapsed = time.time() - start
    if res.returncode != 0:
        print(f"❌ Error in {desc}:")
        print(res.stderr)
        print(res.stdout)
        sys.exit(1)
    else:
        print(res.stdout.strip())
        print(f"✔ Completed in {elapsed:.2f}s")

if __name__ == "__main__":
    print("\n" + "#"*70)
    print("# STARTING END-TO-END FREIGHT FORECASTING DATA & MODEL PIPELINE")
    print("#"*70)

    log_section("1. Generating and Downloading Raw Datasets")
    run_step("Raw Datasets Setup", "scripts/setup_datasets.py")

    log_section("2. Generating High-Resolution Synthetic AIS Data")
    run_step("AIS Synthetic Generator", "scripts/generate_synthetic.py")

    log_section("3. Preprocessing and SQLite Database Ingestion")
    run_step("Database Ingestion Pipeline", "scripts/preprocess.py")

    log_section("4. Train-Validation-Test Splitting (Chronological)")
    run_step("Dataset Splitter", "scripts/split_data.py")

    log_section("5. Training Baseline Forecasting Model")
    run_step("Model Training & Evaluation", "scripts/train_baseline_model.py")

    log_section("6. Final End-to-End System Verification")
    run_step("System Verification & Integrity", "scripts/verify_system.py")

    print("\n" + "#"*70)
    print("# COMPLETE END-TO-END EXECUTION SUCCEEDED (ALL CHECKS PASSED)")
    print("#"*70 + "\n")
