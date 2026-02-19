from pathlib import Path

import pandas as pd
from sklearn.model_selection import train_test_split
from sklearn.metrics import classification_report, confusion_matrix
from sklearn.linear_model import LogisticRegression
import joblib


# 1) Define paths so everything is reproducible
INPUT_PATH = Path("data/curated/wiki_features.parquet")
MODEL_DIR = Path("outputs/models")
MODEL_DIR.mkdir(parents=True, exist_ok=True)
MODEL_PATH = MODEL_DIR / "baseline_logreg_quality_risk.joblib"

def main():
    # 2) Load feature-ready dataset (curated layer)
    df = pd.read_parquet(INPUT_PATH)

    # 3) Pick feature columns (X) and target column (y)
    #    These are simple, explainable features to start with.
    feature_cols = ["title_len", "extract_len", "len_ratio", "is_short", "is_long"]
    target_col = "target_quality_risk"

    X = df[feature_cols]
    y = df[target_col]

    # 4) Split into train/test so we can evaluate on unseen data
    #    test_size=0.2 => 20% test
    #    random_state makes results reproducible
    #    stratify keeps class balance similar in train and test
    X_train, X_test, y_train, y_test = train_test_split(
        X, y, test_size=0.2, random_state=42, stratify=y
    )

    # 5) Create a baseline model (Logistic Regression)
    #    - It's fast
    #    - Easy to explain
    #    - Great baseline for classification
    model = LogisticRegression(max_iter=1000, class_weight = "balanced")

    # 6) Train the model
    model.fit(X_train, y_train)

    # 7) Predict on the test set
    y_pred = model.predict(X_test)

    # 8) Evaluate
    print("\n=== Confusion Matrix ===")
    print(confusion_matrix(y_test, y_pred))

    print("\n=== Classification Report ===")
    print(classification_report(y_test, y_pred))

    # 9) Save the trained model to disk
    joblib.dump(model, MODEL_PATH)
    print(f"\n✅ Model saved to: {MODEL_PATH}")
    
    importance = pd.Series(
    model.coef_[0],
    index=feature_cols
    ).sort_values(key=abs, ascending=False)

    print("\n=== Feature Importance (by coefficient magnitude) ===")
    print(importance)



# 10) Standard Python entry point
if __name__ == "__main__":
    main()
