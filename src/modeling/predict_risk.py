from pathlib import Path
import joblib
import pandas as pd

#paths
MODEL_PATH = Path("outputs/models/baseline_logreg_quality_risk.joblib")
DATA_PATH = Path("data/curated/wiki_features.parquet")
OUT_PATH = Path("outputs/risk_candidates.csv")

def main():
    #loading trained model
    model = joblib.load(MODEL_PATH)
    
    #loading feature dataset
    df = pd.read_parquet(DATA_PATH)
    
    #feature columns used in training
    feature_cols = ["title_len", "extract_len", "len_ratio", "is_short", "is_long"]
    
    #predict_proba returns class 0 & class 1 (risk)
    df["risk_probability"] = model.predict_proba(df[feature_cols])[:, 1]
    
    #sorting by highest risk first
    df_sorted = df.sort_values("risk_probability", ascending=False)
    
    OUT_PATH.parent.mkdir(parents=True, exist_ok=True)
    df_sorted[["title", "risk_probability", "description", "extract", "url"]].to_csv(OUT_PATH, index=False)
    
    print("Saved:", OUT_PATH)
    print("/nTop 10 risk candidates:")
    print(df_sorted[["title", "risk_probability"]].head(10))
    
if __name__ == "__main__":
    main()
    