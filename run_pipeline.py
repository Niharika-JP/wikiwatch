import subprocess
import sys
from pathlib import Path
from datetime import datetime 

PYTHON = sys.executable

ROOT = Path(__file__).resolve().parent

def run_step(name: str, script_path:str):
    """
    Runs a pipeline step as a subprocess.

    name: friendly label (printed in terminal)
    script_path: path to the python script to run (relative to project root)
    """
    full_path = ROOT / script_path
    
    print(f"\n[{datetime.now():%Y-%m-%d %H:%M:%S}]")
    print("=" * 70)
    print(f"STEP: {name}")
    print(f"RUN: {full_path}")
    print("=" * 70)
    
    subprocess.run([PYTHON, str(full_path)], check = True)
    
    
def main():
    (ROOT / "outputs").mkdir(parents=True, exist_ok=True)
    (ROOT / "outputs" / "models").mkdir(parents=True, exist_ok=True)
    
    #ingest
    run_step(
        name = "Ingest raw Wikipedia sample",
        script_path="src/ingest/fetch_wiki_sample.py"
    )
    
    #transform
    run_step(
        name = "Transform raw -> clean",
        script_path = "src/transform/parse_raw_to_clean.py"
    )
    
    #features
    run_step(
        name = "Build features (curated)",
        script_path = "src/features/build_features.py"
    )
    
    #train
    run_step(
        name = "Train baseline model",
        script_path = "src/modeling/train_baseline.py"
    )
    
    
    #predict
    run_step(
        name="Generate risk predictions",
        script_path="src/modeling/predict_risk.py"
    )

    print("\n✅ PIPELINE COMPLETE")
    print("Outputs you should have now:")
    print("- data/raw/wiki_sample.jsonl")
    print("- data/clean/wiki_clean.parquet")
    print("- data/curated/wiki_features.parquet")
    print("- outputs/models/baseline_logreg_quality_risk.joblib")
    print("- outputs/risk_candidates.csv")


if __name__ == "__main__":
    main()
