"""Estimation: propensity score, various estimands, four ATC estimators, E-value."""
import numpy as np
import pandas as pd
from sklearn.ensemble import GradientBoostingRegressor
from sklearn.linear_model import LinearRegression, LogisticRegression
from sklearn.neighbors import NearestNeighbors
from sklearn.pipeline import make_pipeline
from sklearn.preprocessing import StandardScaler

from config import COVS_T, LOG_COLS, PS_CLIP


def make_X(d, covs=COVS_T):
    """Get covariates; apply log1p to right-skewed columns."""
    X = d[list(covs)].copy()
    for c in LOG_COLS:
        if c in X.columns:
            X[c] = np.log1p(X[c])
    return X


def fit_ps_t(d, covs=COVS_T, tcol="Z"):
    """Logistic PS. Returns (X, ps); ps is already clipped."""
    X = make_X(d, covs)
    m = make_pipeline(StandardScaler(), LogisticRegression(max_iter=1000)).fit(X, d[tcol])
    return X, np.clip(m.predict_proba(X)[:, 1], *PS_CLIP)


def wdiff(Y, Z, w):
    """Hajek weighted difference."""
    return np.sum(w * Z * Y) / np.sum(w * Z) - np.sum(w * (1 - Z) * Y) / np.sum(w * (1 - Z))


def weights(Z, e):
    """Weights for each estimand (one per person)."""
    return {
        "ATE": Z / e + (1 - Z) / (1 - e),
        "ATT": np.where(Z == 1, 1.0, e / (1 - e)),
        "ATC": np.where(Z == 1, (1 - e) / e, 1.0),
        "ATO": np.where(Z == 1, 1 - e, e),
    }


def estimate_t(d, y="post_spend", covs=COVS_T):
    """naive / ATE / ATT / ATC / ATO (weighted difference) + AIPW for ATE."""
    Z = d["Z"].values
    Y = d[y].values
    X, e = fit_ps_t(d, covs)

    out = {"naive": Y[Z == 1].mean() - Y[Z == 0].mean()}
    out.update({k: wdiff(Y, Z, w) for k, w in weights(Z, e).items()})

    m1 = LinearRegression().fit(X[Z == 1], Y[Z == 1]).predict(X)
    m0 = LinearRegression().fit(X[Z == 0], Y[Z == 0]).predict(X)
    out["ATE_AIPW"] = np.mean(m1 - m0 + Z * (Y - m1) / e - (1 - Z) * (Y - m0) / (1 - e))
    return out


def atc_methods(d, outcome="linear", covs=COVS_T):
    """Four ATC estimators: IPW / regression / AIPW / 5-NN matching.
    outcome: m1(x) uses 'linear' or 'gbm' (affects only regression and AIPW)."""
    Z = d["Z"].values
    Y = d["post_spend"].values
    X, e = fit_ps_t(d, covs)
    Xv = X.values

    reg = LinearRegression() if outcome == "linear" else GradientBoostingRegressor(random_state=0)
    m1 = reg.fit(Xv[Z == 1], Y[Z == 1]).predict(Xv)

    out = {}
    out["ATC_IPW"] = wdiff(Y, Z, np.where(Z == 1, (1 - e) / e, 1))
    out["ATC_reg"] = np.mean(m1[Z == 0] - Y[Z == 0])
    n0 = (Z == 0).sum()
    out["ATC_AIPW"] = np.sum((1 - Z) * (m1 - Y) + Z * (1 - e) / e * (Y - m1)) / n0

    lg = np.log(e / (1 - e)).reshape(-1, 1)           # match on logit(ps), with replacement
    nn = NearestNeighbors(n_neighbors=5).fit(lg[Z == 1])
    _, idx = nn.kneighbors(lg[Z == 0])
    out["ATC_match"] = np.mean(Y[Z == 1][idx].mean(axis=1) - Y[Z == 0])
    return out


def pooled_sd(d, y="post_spend"):
    """Pooled SD of the two groups, used to standardize for the E-value."""
    return np.sqrt((d.loc[d.Z == 1, y].var() + d.loc[d.Z == 0, y].var()) / 2)


def e_value(d_std):
    """E-value for a continuous outcome: RR ≈ exp(0.91 d) (VanderWeele & Ding, 2017)."""
    RR = np.exp(0.91 * abs(d_std))
    return RR + np.sqrt(RR * (RR - 1))


def e_value_table(ci, sd_y, keys=("ATE", "ATT", "ATC", "ATO", "ATE_AIPW")):
    """E-values for the point estimate and the CI bound (the end closer to 0)."""
    rows = [{"estimator": k,
             "E_point": e_value(ci.loc[k, "point"] / sd_y),
             "E_lowCI": e_value(ci.loc[k, "lo"] / sd_y)} for k in keys]
    return pd.DataFrame(rows).set_index("estimator")
