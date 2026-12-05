"""Clean raw Amazon reviews into a table of (user, item, rating, timestamp) interactions.

Keeps verified purchases only and, when a user reviewed the same item more than once, only their
latest review. Writes data/<category>_interactions.parquet.
Also writes data/<category>_meta.parquet with the title, store and main category of every item
that appears in the interactions.

Usage: python prepare.py <reviews.jsonl> <category> <meta.jsonl>
"""
import json
import os
import sys
import pandas as pd

if len(sys.argv) != 4:
    sys.exit(__doc__)
path, cat, meta_path = sys.argv[1], sys.argv[2], sys.argv[3]
for p in (path, meta_path):
    if not os.path.isfile(p):
        sys.exit(f"File not found: {p}")


def read_jsonl(path, fields):
    """Stream a JSON-lines file, keeping only some fields of each line.

    Args:
        path: path to the .jsonl file.
        fields: names of the fields to keep (missing ones become None).

    Returns:
        A DataFrame with one row per valid line and one column per field.
    """
    print(f"Streaming {path}...")
    records = []
    with open(path, encoding="utf-8") as f:
        for line in f:
            try:
                obj = json.loads(line)
            except json.JSONDecodeError:
                continue
            records.append({c: obj.get(c) for c in fields})
    print(f"Streamed {len(records):,} rows. Converting to DataFrame...")
    return pd.DataFrame(records)


# Load raw reviews
cols = ["rating", "asin", "parent_asin", "user_id", "timestamp", "verified_purchase"]
df = read_jsonl(path, cols)

# Fix types (bad values become NaN/NaT) and drop rows with any missing value
df["timestamp"] = pd.to_datetime(df["timestamp"], unit="ms", errors="coerce")
df["rating"] = pd.to_numeric(df["rating"], errors="coerce")
df = df.dropna(subset = cols)
df = df[df["verified_purchase"] == True]
df = df.sort_values("timestamp", kind="stable").drop_duplicates(["user_id", "parent_asin"], keep="last")

# Save
os.makedirs("data", exist_ok=True)
df.to_parquet(f"data/{cat}_interactions.parquet", index=False)
print(f"{len(df):,} interactions | {df.user_id.nunique():,} users | {df.parent_asin.nunique():,} items")

# Item metadata: one row per item that appears in the interactions, blank titles -> NaN
meta = read_jsonl(meta_path, ["parent_asin", "title", "store", "main_category"])
meta = meta.dropna(subset=["parent_asin"]).drop_duplicates("parent_asin")
meta = meta[meta.parent_asin.isin(df.parent_asin)]
meta["title"] = meta["title"].str.strip()
meta["title"] = meta["title"].where(meta["title"] != "")
meta.to_parquet(f"data/{cat}_meta.parquet", index=False)
print(f"{len(meta):,} items with metadata | {meta.title.notna().sum():,} with a title")
