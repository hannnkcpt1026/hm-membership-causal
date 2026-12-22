"""Step 3: Diagnostics and robustness (balance, ESS, trimming, pre-trend)."""
import sys
from pathlib import Path
sys.path.insert(0, str(Path(__file__).resolve().parents[1]))

from config import COVS_T, RESULTS_DIR
from src.data import load_df, load_final, load_tx, online_only
from src.diagnostics import balance_schemes, ess_table, pretrend, smd_table, trimming_table
from src.estimators import fit_ps_t, weights

d = load_final()
Z = d["Z"].to_numpy()
W = weights(Z, fit_ps_t(d)[1])          # PS re-estimated on the final sample

# Balance: before/after ATC weighting, comparison across schemes, effective sample size
smd = smd_table(d, COVS_T, W["ATC"])
smd.to_csv(RESULTS_DIR / "smd_atc.csv")
print(smd.round(3))

bal = balance_schemes(d, COVS_T, W)
bal.to_csv(RESULTS_DIR / "balance_schemes.csv")
print(bal.round(3))

ess = ess_table(Z, W)
ess.to_csv(RESULTS_DIR / "ess.csv")
print(ess.round(0))

# Trimming sensitivity (the population changes with trimming, so this is not a pure robustness check)
trim = trimming_table(online_only(load_df()))
trim.to_csv(RESULTS_DIR / "trimming.csv")
print(trim.round(4))

# Pre-trend: mean spending per 30-day window before T0
pt = pretrend(load_tx(), d)
pt.to_csv(RESULTS_DIR / "pretrend.csv", index=False)
print(pt.round(3))
