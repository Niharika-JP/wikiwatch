import pandas as pd
from pathlib import Path

# Path to cleaned dataset
INPUT_PATH = Path("data/clean/wiki_clean.parquet")

# Output folder for feature-ready dataset
FEATURE_DIR = Path("data/curated")
FEATURE_DIR.mkdir(parents=True, exist_ok=True)

OUTPUT_PATH = FEATURE_DIR / "wiki_features.parquet"


# Load clean dataset
df = pd.read_parquet(INPUT_PATH)


# ---------- FEATURE ENGINEERING ----------

# Ratio: extract length vs title length
df["len_ratio"] = df["extract_len"] / (df["title_len"] + 1)


# Flag: very short article
df["is_short"] = df["extract_len"] < 150


# Flag: very long article
df["is_long"] = df["extract_len"] > 600


# Convert boolean target to numeric for ML
df["target_missing_desc"] = (~df["has_description"]).astype(int)

# "Quality risk" label (more learnable than rare missing_desc)
# 1 = risky/low-metadata, 0 = okay
df["target_quality_risk"] = (
    (df["target_missing_desc"] == 1) | (df["extract_len"] < 120)
).astype(int)


# Save feature dataset
df.to_parquet(OUTPUT_PATH, index=False)

print("Feature dataset saved to:")
print(OUTPUT_PATH)

print("\nPreview:")
print(df.head())
