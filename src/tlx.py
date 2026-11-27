"""Phase 1.4 - load the per-trial NASA-TLX workload ratings.

`metadata/NASA_TLX_anonymized.xlsx` carries one row per execution (112 rows) with
the six raw subscales on the 21-point (0-20) NASA-TLX scale plus a `trained`
column marking the participant as novice or expert at that trial.

The release ships raw subscales only, with no pairwise weights, so we report the
unweighted Raw-TLX (RTLX) composite, rescaled to 0-100.

Performance is stored "higher = better" here (its trial means run well above the
demand subscales and it correlates negatively with the others). RTLX requires all
six on a "higher = worse" axis, so Performance is reverse-scored before averaging;
`tlx_performance_raw` keeps the original orientation, and
`validate_performance_orientation` re-checks the assumption on the shipped data.
"""
import sys
from pathlib import Path

import pandas as pd

sys.path.insert(0, str(Path(__file__).parent))
from config import TLX_XLSX, PROCESSED

SUBSCALES = ["Mental Demand", "Physical Demand", "Temporal Demand",
             "Performance", "Effort", "Frustration"]
DEMANDS = ["Mental Demand", "Physical Demand", "Temporal Demand",
           "Effort", "Frustration"]
TLX_MAX = 20.0


def load_tlx() -> pd.DataFrame:
    df = pd.read_excel(TLX_XLSX)
    df = df.rename(columns={"Release_Video_Name": "execution_id"})
    df["execution_id"] = df["execution_id"].str.strip()
    for c in SUBSCALES:
        df[c] = pd.to_numeric(df[c], errors="coerce")

    out = pd.DataFrame({"execution_id": df.execution_id})
    out["trained"] = df["trained"].str.strip().str.lower()
    out["is_expert"] = (out.trained == "expert").astype(int)
    for c in SUBSCALES:                       # 0-100, original orientation
        out[f"tlx_{c.split()[0].lower()}_raw"] = df[c] / TLX_MAX * 100.0
    # RTLX: all six on a higher-is-worse axis
    scored = df[DEMANDS].copy()
    scored["Performance"] = TLX_MAX - df["Performance"]
    out["tlx_composite"] = scored.mean(axis=1) / TLX_MAX * 100.0
    out["tlx_mental"] = out["tlx_mental_raw"]
    out["tlx_frustration"] = out["tlx_frustration_raw"]
    out["tlx_effort"] = out["tlx_effort_raw"]
    return out


def validate_performance_orientation(df: pd.DataFrame) -> pd.Series:
    """Correlation of each subscale with the mean of the five demand subscales.

    If Performance is stored higher-is-better it should correlate negatively
    with the demand block, unlike every other subscale.
    """
    demand_mean = df[[f"tlx_{c.split()[0].lower()}_raw" for c in DEMANDS]].mean(axis=1)
    return pd.Series({c.split()[0].lower():
                      df[f"tlx_{c.split()[0].lower()}_raw"].corr(demand_mean)
                      for c in SUBSCALES})


if __name__ == "__main__":
    t = load_tlx()
    t.to_csv(PROCESSED / "nasa_tlx.csv", index=False)
    trials = pd.read_csv(PROCESSED / "trials.csv")
    matched = trials.execution_id.isin(t.execution_id).sum()
    print(f"TLX rows                : {len(t)}")
    print(f"matched to executions   : {matched} / {len(trials)}")
    print(f"unmatched TLX ids       : "
          f"{sorted(set(t.execution_id) - set(trials.execution_id))}")
    print(f"executions without TLX  : "
          f"{sorted(set(trials.execution_id) - set(t.execution_id))}")
    print(f"\ntrained: {t.trained.value_counts().to_dict()}")
    print("\nsubscale correlation with the demand block "
          "(Performance should be the negative one):")
    print(validate_performance_orientation(t).round(3).to_string())
    print("\ncomposite RTLX (0-100):")
    print(t.tlx_composite.describe().round(2).to_string())
    print(f"\nwrote {PROCESSED/'nasa_tlx.csv'}")
