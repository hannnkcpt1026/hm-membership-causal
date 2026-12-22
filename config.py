"""Project settings: paths, sample, covariates, bootstrap replicates."""
import os
from pathlib import Path

import pandas as pd

ROOT = Path(__file__).resolve().parent
QUICK = os.environ.get("HM_QUICK") == "1"   # smoke test: tiny B, output goes to _quick/

# Paths (raw data is not in the repo; point the HM_DATA_DIR env var at your parquet folder)
DATA_DIR = Path(os.environ.get("HM_DATA_DIR", ROOT / "data" / "raw"))
PROC_DIR = ROOT / "data" / "processed"
RESULTS_DIR = ROOT / "results" / ("_quick" if QUICK else "")
FIG_DIR = ROOT / "figures" / ("_quick" if QUICK else "")
for _p in (PROC_DIR, RESULTS_DIR, FIG_DIR):
    _p.mkdir(parents=True, exist_ok=True)

# Sample and time split
SAMPLE_FRAC = float(os.environ.get("HM_SAMPLE_FRAC", 0.02))
SEED = 42
T0 = pd.Timestamp("2019-09-20")   # before T0 = pre-period covariates, after = outcome

# Covariates
COVS_T = ["pre_spend", "pre_items", "pre_days", "recency", "age"]       # main analysis
COVS_ALL = COVS_T[:3] + ["pre_online"] + COVS_T[3:] + ["age_missing"]   # overlap plot, full sample
COVS_ON = COVS_T + ["age_missing"]                                      # overlap plot, online-only sample
LOG_COLS = ["pre_spend", "pre_items", "pre_days"]                       # log1p before entering the PS model
PS_CLIP = (0.01, 0.99)

# Bootstrap replicates (set to the number used in your slides)
B = dict(main=1000, atc_methods=200, buy=200, lift=200, cate=200, diff=500)
if QUICK:
    B = {k: 5 for k in B}
