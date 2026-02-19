import json
from pathlib import Path
import pandas as pd

# RAW_PATH points to the file we created in the ingestion step
RAW_PATH = Path("data/raw/wiki_sample.jsonl")

# CLEAN_DIR is where we will store our cleaned outputs
CLEAN_DIR = Path("data/clean")

# mkdir(parents=True, exist_ok=True) ensures the folder exists:
# - parents=True creates parent folders if they are missing
# - exist_ok=True avoids error if the folder already exists
CLEAN_DIR.mkdir(parents=True, exist_ok=True)

# Define output paths for clean data
CSV_OUT = CLEAN_DIR / "wiki_clean.csv"
PARQUET_OUT = CLEAN_DIR / "wiki_clean.parquet"


def safe_len(x):
    """
    Returns the length of x if x is a string, otherwise 0.
    Why: some fields might be None, and len(None) would crash.
    """
    return len(x) if isinstance(x, str) else 0


def main():
    # We'll store each Wikipedia record (each JSON line) as one row dict here
    rows = []

    # Open the raw JSONL file:
    # JSONL = "JSON Lines" = one JSON object per line
    with RAW_PATH.open("r", encoding="utf-8") as f:
        # Loop through each line in the file (each line is one record)
        for line in f:
            # Convert JSON text into a Python dictionary
            obj = json.loads(line)

            # Pull out the fields we care about (safe even if missing)
            title = obj.get("title")
            pageid = obj.get("pageid")
            description = obj.get("description")
            extract = obj.get("extract")
            timestamp = obj.get("timestamp")
            url = obj.get("content_urls")

            # Convert the record into a flat row (tabular format)
            rows.append({
                "pageid": pageid,
                "title": title,
                "description": description,
                "extract": extract,
                "timestamp": timestamp,
                "url": url,
                # Extra engineered features (useful later for analysis/ML)
                "title_len": safe_len(title),
                "extract_len": safe_len(extract),
                "has_description": description is not None,
            })

    # Turn list of row dicts into a pandas DataFrame (table)
    df = pd.DataFrame(rows)

    # Basic cleaning: replace None with empty string and remove extra spaces
    df["title"] = df["title"].fillna("").str.strip()
    df["description"] = df["description"].fillna("").str.strip()
    df["extract"] = df["extract"].fillna("").str.strip()

    # Remove rows where extract is empty (rare but possible)
    df = df[df["extract"] != ""].reset_index(drop=True)

    # Save outputs:
    # CSV is easy to read/open, but larger/slower
    df.to_csv(CSV_OUT, index=False, encoding="utf-8")

    # Parquet is compact and fast; also AWS-friendly (Athena/Glue)
    df.to_parquet(PARQUET_OUT, index=False)

    # Print confirmation + quick preview
    print("✅ Wrote:")
    print(" -", CSV_OUT)
    print(" -", PARQUET_OUT)
    print("\nRows:", len(df))
    print(df.head(3))


# This ensures main() runs only when executing the script directly,
# not when importing it from another script
if __name__ == "__main__":
    main()
