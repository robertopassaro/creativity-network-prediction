import pandas as pd

# ------------------------------------------------------------
# 1. Load input files
# ------------------------------------------------------------
study_path = "../study2_OSF FINAL.csv"
complete_path = "Complete_Data_Human.xlsx"

df_study = pd.read_csv(study_path)
df_complete = pd.read_excel(complete_path)

# ------------------------------------------------------------
# 2. Select required columns
# ------------------------------------------------------------
base_columns = [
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

emotion_columns = [
    "anger",
    "trust",
    "surprise",
    "disgust",
    "joy",
    "sadness",
    "fear",
    "anticipation",
]

df_study_sub = df_study[base_columns].copy()
df_complete_sub = df_complete[["Story"] + emotion_columns].copy()

# ------------------------------------------------------------
# 3. Merge — KEEP ORDER OF Complete_Data_Human.xlsx
# ------------------------------------------------------------
df_merged = df_complete_sub.merge(
    df_study_sub,
    on="Story",
    how="left",
    validate="1:m",   # each Story in complete maps to ≥0 rows in study
    sort=False,
)

# ------------------------------------------------------------
# 4. Reorder columns and save
# ------------------------------------------------------------
final_columns = base_columns + emotion_columns
df_merged = df_merged[final_columns]

df_merged.to_excel("Data.xlsx", index=False)

