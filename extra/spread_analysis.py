import pandas as pd
import numpy as np
from pathlib import Path

# =====================================================
# CONFIG
# =====================================================

BUILDER_FILES = {
    "TFMN":        "metrics/TFMN/Spread_TFMN_r50_metrics.csv",
    "coocc_WS2":   "metrics/coocc_WS2/Spread_coocc_WS2_r50_metrics.csv",
    "coocc_WS3":   "metrics/coocc_WS3/Spread_coocc_WS3_r50_metrics.csv",
    "coocc_WS4":   "metrics/coocc_WS4/Spread_coocc_WS4_r50_metrics.csv",
    "coocc_p_WS2": "metrics/coocc_p_WS2/old_Spread_coocc_p_WS2_r50_metrics.csv",
    "coocc_p_WS3": "metrics/coocc_p_WS3/Spread_coocc_p_WS3_r50_metrics.csv",
    "coocc_p_WS4": "metrics/coocc_p_WS4/Spread_coocc_p_WS4_r50_metrics.csv",
}

ALPHA_PROMPT_COLS = [
    "alpha_prompt1",
    "alpha_prompt2",
    "alpha_prompt3",
]

ALPHA_STEPS_COLS = [
    "alpha_steps_prompt1",
    "alpha_steps_prompt2",
    "alpha_steps_prompt3",
]

OUT_DIR = Path("../alpha_statistics")
OUT_DIR.mkdir(exist_ok=True)

# =====================================================
# HELPERS
# =====================================================

import math
import numpy as np
import pandas as pd

import numpy as np
import pandas as pd

import numpy as np
import pandas as pd

def _decimals_from_sd(sd: float, max_decimals: int = 12) -> int:
    """
    SD-driven precision:
      - if sd >= 1 => 0 decimals (integers)
      - if 0 < sd < 1 => decimals until first non-zero digit in sd's fractional part
    """
    if not np.isfinite(sd) or sd <= 0:
        return 0

    if sd >= 1:
        return 0

    s = f"{abs(sd):.{max_decimals}f}"
    frac = s.split(".")[1] if "." in s else ""
    for i, ch in enumerate(frac):
        if ch != "0":
            return i + 1
    return 0


def _fmt_with_decimals(x: float, d: int) -> str:
    y = round(float(x), d)
    if d == 0:
        return str(int(round(y)))
    return f"{y:.{d}f}".rstrip("0").rstrip(".")


def mean_sd(series: pd.Series) -> str:
    s = series.dropna().astype(float)
    if s.empty:
        return "NA"

    m = float(s.mean())
    sd = float(s.std(ddof=1))

    d = _decimals_from_sd(sd)
    return f"{_fmt_with_decimals(m, d)} ± {_fmt_with_decimals(sd, d)}"


def load_builder_csv(path: str) -> pd.DataFrame:
    df = pd.read_csv(path)
    return df.replace([np.inf, -np.inf], np.nan)

# =====================================================
# LOAD ALL DATA
# =====================================================

data = {}
for builder, path in BUILDER_FILES.items():
    data[builder] = load_builder_csv(path)

# =====================================================
# TABLE 1
# mean ± SD for alpha_prompt1/2/3 (per builder)
# =====================================================

rows = []
for builder, df in data.items():
    for col in ALPHA_PROMPT_COLS:
        if col in df.columns:
            rows.append({
                "builder": builder,
                "alpha_prompt": col,
                "mean ± SD": mean_sd(df[col]),
            })

table1 = pd.DataFrame(rows)
table1.to_csv(OUT_DIR / "table1_alpha_prompts_by_prompt.csv", index=False)

# =====================================================
# TABLE 2
# combined alpha_prompt1/2/3 (pooled, per builder)
# =====================================================

rows = []
for builder, df in data.items():
    cols = [c for c in ALPHA_PROMPT_COLS if c in df.columns]
    if not cols:
        rows.append({
            "builder": builder,
            "mean ± SD": "NA",
        })
        continue

    pooled = pd.concat([df[c] for c in cols], ignore_index=True)
    rows.append({
        "builder": builder,
        "mean ± SD": mean_sd(pooled),
    })

table2 = pd.DataFrame(rows)
table2.to_csv(OUT_DIR / "table2_alpha_prompts_combined.csv", index=False)

# =====================================================
# TABLE 3
# mean ± SD for alpha_steps_prompt1/2/3 (per builder)
# =====================================================

rows = []
for builder, df in data.items():
    for col in ALPHA_STEPS_COLS:
        if col in df.columns:
            rows.append({
                "builder": builder,
                "alpha_step": col,
                "mean ± SD": mean_sd(df[col]),
            })

table3 = pd.DataFrame(rows)
table3.to_csv(OUT_DIR / "table3_alpha_steps_by_step.csv", index=False)

# =====================================================
# TABLE 4
# combined alpha_steps_prompt1/2/3 (pooled, per builder)
# =====================================================

rows = []
for builder, df in data.items():
    cols = [c for c in ALPHA_STEPS_COLS if c in df.columns]
    if not cols:
        rows.append({
            "builder": builder,
            "mean ± SD": "NA",
        })
        continue

    pooled = pd.concat([df[c] for c in cols], ignore_index=True)
    rows.append({
        "builder": builder,
        "mean ± SD": mean_sd(pooled),
    })

table4 = pd.DataFrame(rows)
table4.to_csv(OUT_DIR / "table4_alpha_steps_combined.csv", index=False)

# =====================================================
# DONE
# =====================================================

print("Saved tables to:", OUT_DIR.resolve())
