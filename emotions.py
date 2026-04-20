"""
Purpose
-------
Create Data.xlsx by enriching each story with EmoAtlas emotion z-scores.

What it does
------------
1) Read study2_OSF FINAL.csv (Johnson, 2023)
2) Keep only the required columns (ID, prompt, ratings, word_count, Story)
3) Compute EmoAtlas z-scores for 8 basic emotions for each Story
4) Sort deterministically by (ID, prompt)
5) Save the final table to Data.xlsx
"""

import pandas as pd
import numpy as np
from tqdm import tqdm
from emoatlas import EmoScores

# -----------------------------
# Configuration
# -----------------------------
INPUT_CSV_PATH = "study2_OSF FINAL.csv"
OUTPUT_XLSX_PATH = "Data.xlsx"

BASE_COLUMNS = [
    "ID",
    "prompt",
    "rater_mean",
    "rating_k",
    "rating_j",
    "rating_h",
    "rating_n",
    "word_count",
    "Story",
]

EMOTION_COLUMNS = [
    "anger",
    "trust",
    "surprise",
    "disgust",
    "joy",
    "sadness",
    "fear",
    "anticipation",
]


def is_blank_text(x) -> bool:
    """Return True if x is not a non-empty string after stripping."""
    return not isinstance(x, str) or not x.strip()


def nan_emotions_dict() -> dict:
    """Standard NaN payload for the 8 emotion columns."""
    return {e: np.nan for e in EMOTION_COLUMNS}


def main():
    # -----------------------------
    # 1) Load input data
    # -----------------------------
    df = pd.read_csv(INPUT_CSV_PATH)

    # Keep only the required columns (fail early if missing)
    missing = [c for c in BASE_COLUMNS if c not in df.columns]
    if missing:
        raise ValueError(f"Missing required columns in {INPUT_CSV_PATH}: {missing}")

    df = df[BASE_COLUMNS].copy()

    # Normalize text column to string (still treat blanks as missing)
    df["Story"] = df["Story"].astype(str)

    # -----------------------------
    # 2) Initialize EmoAtlas
    # -----------------------------
    emos = EmoScores(language="english")

    # -----------------------------
    # 3) Compute emotion z-scores per story
    # -----------------------------
    emotion_rows = []
    for story in tqdm(df["Story"], desc="Computing EmoAtlas z-scores"):
        if is_blank_text(story):
            emotion_rows.append(nan_emotions_dict())
            continue

        try:
            # EmoAtlas returns a dict-like mapping emotion -> zscore
            z = emos.zscores(story)

            # Ensure we always output exactly the expected 8 columns
            row = {e: z.get(e, np.nan) for e in EMOTION_COLUMNS}
            emotion_rows.append(row)

        except Exception:
            emotion_rows.append(nan_emotions_dict())

    emo_df = pd.DataFrame(emotion_rows, columns=EMOTION_COLUMNS)

    # -----------------------------
    # 4) Merge, sort deterministically, and export
    # -----------------------------
    out = pd.concat([df, emo_df], axis=1)

    # Stable ordering: numeric ID then prompt (string)
    out["ID"] = pd.to_numeric(out["ID"], errors="coerce")
    out["prompt"] = out["prompt"].astype(str).str.strip()

    out = out.sort_values(
        by=["ID", "prompt"],
        ascending=[True, True],
        kind="mergesort",  # stable (deterministic when ties exist)
    ).reset_index(drop=True)

    # Save only the intended columns (base + emotion columns)
    final_columns = BASE_COLUMNS + EMOTION_COLUMNS
    out[final_columns].to_excel(OUTPUT_XLSX_PATH, index=False)


if __name__ == "__main__":
    main()
