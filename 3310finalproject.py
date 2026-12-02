"""
FINE 3100 - Market-Neutral Semiconductor Portfolio (Group 35)
=============================================================
Inputs (export from WRDS, same folder as this script):
  CRSP monthly file (WRDS export): Ticker, MthCalDt, MthRet
  Fama-French factors (WRDS export): dateff, smb, hml, mktrf, rf
Outputs: ./outputs/*.csv (tables) and ./outputs/*.png (figures)

pip install pandas numpy scipy matplotlib   (no statsmodels/arch needed)
"""
import os
import numpy as np, pandas as pd
from types import SimpleNamespace
from scipy.optimize import minimize
import matplotlib.pyplot as plt
from pathlib import Path
from scipy import stats

# ----------------------------- SETTINGS ---------------------------------
STOCKS = "CRSP_Monthly_Returns.csv"
FACTORS = "Fama_French_Factors.csv"
PAIRS = [("AMD", "INTC"), ("TXN", "ADI"), ("AMAT", "LRCX")]
TICKERS = [t for p in PAIRS for t in p]
START, END = "2006-01", "2025-12"
IS_END, OOS_START = "2015-12", "2016-01"
EST_WINDOW = 120            # months used when re-estimating each year
TC_BPS = 10                 # one-way trading cost, basis points (ASSUMPTION)
SHORT_FEE = 0.005           # annual borrow fee on short notional (ASSUMPTION)
HAC_LAGS = 3                # Newey-West lags for t-statistics
FACS = ["mktrf", "smb", "hml"]
# "proposal": short weight = -1, long weight = beta_S/beta_L, pairs averaged (as in the approved proposal)
# "unit_gross": each pair rescaled to unit gross exposure (robustness check)
SCHEME = os.environ.get("WEIGHTS", "proposal")
OUT = Path(f"outputs_{SCHEME}"); OUT.mkdir(exist_ok=True)


# ----------------------------- DATA -------------------------------------
def load():
    s = pd.read_csv(STOCKS).rename(columns={"Ticker": "ticker", "MthCalDt": "date", "MthRet": "ret"})
    s = s.drop_duplicates(["ticker", "date"])       # file contains one exact duplicate row (ADI, Feb-2006)
    s["ym"] = pd.to_datetime(s["date"]).dt.to_period("M")
    s["ret"] = pd.to_numeric(s["ret"], errors="coerce")
    R = s.pivot(index="ym", columns="ticker", values="ret")[TICKERS]
    f = pd.read_csv(FACTORS)
    f.columns = [c.lower().replace("-", "").replace("_", "") for c in f.columns]
    f = f.rename(columns={"dateff": "date"})
    f["ym"] = pd.to_datetime(f["date"]).dt.to_period("M")
    f = f.set_index("ym")[FACS + ["rf"]]
    if f["mktrf"].abs().max() > 1:          # factors given in percent
        f = f / 100
    d = R.join(f, how="inner").loc[START:END].dropna()

    print("Number of monthly observations:", len(d))

    if len(d) != 240:
        raise ValueError("Expected 240 monthly observations. Check your data.")

    ex = d[TICKERS].sub(d["rf"], axis=0)
    return ex, d[FACS], d["rf"]


# --------------------------- ESTIMATION ---------------------------------
def ols(y, X):
    """OLS with Newey-West (Bartlett kernel) HAC standard errors."""
    Xm = np.column_stack([np.ones(len(y)), np.asarray(X)]); names = ["const"] + list(X.columns)
    yv = np.asarray(y); XtXi = np.linalg.inv(Xm.T @ Xm)
    b = XtXi @ Xm.T @ yv; e = yv - Xm @ b
    Z = Xm * e[:, None]; S = Z.T @ Z
    for l in range(1, HAC_LAGS + 1):
        G = Z[l:].T @ Z[:-l]; S += (1 - l / (HAC_LAGS + 1)) * (G + G.T)
    se = np.sqrt(np.diag(XtXi @ S @ XtXi))
    r2 = 1 - e @ e / ((yv - yv.mean()) @ (yv - yv.mean()))
    return SimpleNamespace(params=pd.Series(b, names), tvalues=pd.Series(b / se, names), rsquared=r2)


def garch11(r):
    """Gaussian GARCH(1,1) by maximum likelihood; r in decimals, modelled in %."""
    r = np.asarray(r) * 100
    def sig2(p):
        mu, om, a, b = p; e = r - mu; s2 = np.empty(len(r)); s2[0] = e.var()
        for t in range(1, len(r)): s2[t] = om + a * e[t-1]**2 + b * s2[t-1]
        return e, s2
    def nll(p):
        if p[1] <= 0 or p[2] < 0 or p[3] < 0 or p[2] + p[3] >= 0.999: return 1e10
        e, s2 = sig2(p); return 0.5 * np.sum(np.log(2 * np.pi * s2) + e**2 / s2)
    best = None
    for a0, b0 in [(.1, .8), (.05, .9), (.2, .5)]:
        o = minimize(nll, [r.mean(), r.var() * (1 - a0 - b0), a0, b0], method="Nelder-Mead",
                     options=dict(maxiter=8000, xatol=1e-7, fatol=1e-9))
        if best is None or o.fun < best.fun: best = o
    e, s2 = sig2(best.x)
    return best.x, -best.fun, np.sqrt(s2)


def estimate(ex, F):
    rows = {}
    for t in TICKERS:
        r = ols(ex[t], F)
        rows[t] = dict(alpha=r.params["const"], t_alpha=r.tvalues["const"],
                       b_mkt=r.params["mktrf"], b_smb=r.params["smb"],
                       b_hml=r.params["hml"], r2=r.rsquared)
    return pd.DataFrame(rows).T


def pair_weights(est, reverse=False):
    """Long higher-alpha firm, short lower-alpha firm; short=-1, long=beta_s/beta_l.
    SCHEME 'proposal': pairs simply averaged. SCHEME 'unit_gross': each pair scaled to gross 1."""
    w = pd.Series(0.0, index=TICKERS)
    for a, b in PAIRS:
        hi, lo = (a, b) if est.loc[a, "alpha"] >= est.loc[b, "alpha"] else (b, a)
        lng, sht = (lo, hi) if reverse else (hi, lo)
        wl = est.loc[sht, "b_mkt"] / est.loc[lng, "b_mkt"]
        g = wl + 1 if SCHEME == "unit_gross" else 1.0
        w[lng] += wl / g / len(PAIRS)
        w[sht] += -1 / g / len(PAIRS)
    return w


def ff3_neutral(w, est):
    """Extension: project weights so market, SMB and HML loadings are all zero."""
    B = est[["b_mkt", "b_smb", "b_hml"]].T.values
    return pd.Series(
    w.values - B.T @ np.linalg.pinv(B @ B.T) @ (B @ w.values),
    index=w.index
)


# --------------------------- PERFORMANCE --------------------------------
def max_drawdown(r):
    c = (1 + r).cumprod()
    return (c / c.cummax() - 1).min()


def perf(r, F, name):
    res = ols(r, F)
    return pd.Series({
        "Mean ann. (%)": r.mean() * 1200, "Vol ann. (%)": r.std() * np.sqrt(12) * 100,
        "Sharpe": r.mean() / r.std() * np.sqrt(12), "Cum. return (%)": ((1 + r).prod() - 1) * 100,
        "Max DD (%)": max_drawdown(r) * 100,
        "Hist VaR 95% (%/mo)": -np.percentile(r, 5) * 100,
        "Hist VaR 99% (%/mo)": -np.percentile(r, 1) * 100,
        "Param VaR 95% (%/mo)": -(r.mean() + stats.norm.ppf(.05) * r.std()) * 100,
        "Param VaR 99% (%/mo)": -(r.mean() + stats.norm.ppf(.01) * r.std()) * 100,
        "Skew": stats.skew(r), "Excess kurt": stats.kurtosis(r),
        "Alpha ann. (%)": res.params["const"] * 1200, "t(alpha)": res.tvalues["const"],
        "Beta MKT": res.params["mktrf"], "t(MKT)": res.tvalues["mktrf"],
        "Beta SMB": res.params["smb"], "t(SMB)": res.tvalues["smb"],
        "Beta HML": res.params["hml"], "t(HML)": res.tvalues["hml"],
        "R2": res.rsquared, "N": len(r)}, name=name)


def apply_costs(gross, weights_by_month):
    """Subtract trading costs (when weights change) and short-selling fees."""
    net, prev = gross.copy(), None
    for m in gross.index:
        w = weights_by_month[m]
        if prev is None or not np.allclose(w, prev):
            turnover = w.abs().sum() if prev is None else (w - prev).abs().sum()
            net[m] -= turnover * TC_BPS / 1e4
        net[m] -= w[w < 0].abs().sum() * SHORT_FEE / 12
        prev = w
    return net


# ------------------------------ MAIN ------------------------------------
def main():
    ex, F, rf = load()
    IS, OOS = slice(START, IS_END), slice(OOS_START, END)

    # 1. Summary statistics (appendix table)
    summ = pd.concat([ex.add_suffix("_excess"), F], axis=1).describe().T[
        ["count", "mean", "std", "min", "max"]]
    summ.to_csv(OUT / "T1_summary_stats.csv")
    ex.corr().to_csv(OUT / "T1b_return_correlations.csv")

    # 2. In-sample FF3 estimates (selection of long/short legs)
    est = estimate(ex.loc[IS], F.loc[IS]); est.to_csv(OUT / "T2_insample_ff3.csv")
    w_fixed = pair_weights(est); w_fixed.to_csv(OUT / "T3_fixed_weights.csv")
    print(est.round(4)); print(w_fixed.round(4))

    # 3. Out-of-sample FF3 estimates: do in-sample alphas persist?
    est_oos = estimate(ex.loc[OOS], F.loc[OOS]); est_oos.to_csv(OUT / "T4_oos_ff3.csv")
    pers = pd.DataFrame({
        "alpha_IS": est.alpha, "alpha_OOS": est_oos.alpha,
        "beta_IS": est.b_mkt, "beta_OOS": est_oos.b_mkt})
    pers.to_csv(OUT / "T5_alpha_beta_persistence.csv")
    rho, p = stats.spearmanr(pers.alpha_IS, pers.alpha_OOS)
    print(f"Spearman rank corr of IS vs OOS alpha: {rho:.3f} (p={p:.3f})")

    # 3b. Pair level: is the alpha DIFFERENCE significant, and what did each pair contribute?
    prow = []
    for x, y in PAIRS:
        d_is = ols(ex.loc[IS, x] - ex.loc[IS, y], F.loc[IS]); d_oos = ols(ex.loc[OOS, x] - ex.loc[OOS, y], F.loc[OOS])
        contrib = lambda sl: (ex.loc[sl, [x, y]] @ w_fixed[[x, y]]).mean() * 1200
        prow.append({"pair": f"{x}-{y}", "alpha_diff_IS (%/mo)": d_is.params["const"] * 100,
                     "t_IS": d_is.tvalues["const"], "alpha_diff_OOS (%/mo)": d_oos.params["const"] * 100,
                     "t_OOS": d_oos.tvalues["const"],
                     "contribution_IS (ann %, ptf)": contrib(IS), "contribution_OOS (ann %, ptf)": contrib(OOS)})
    pd.DataFrame(prow).to_csv(OUT / "T10_pair_level.csv", index=False); print(pd.DataFrame(prow).round(3))

    # 4. Portfolios
    gross_fixed = ex @ w_fixed
    W_fixed = {m: w_fixed for m in ex.index}

    # annual re-estimation (rolling 120-month window, positions held for the year)
    dyn_w, w_dyn_by_month = {}, {}
    for y in range(2016, 2026):
        win = slice(None, f"{y-1}-12")
        e = estimate(ex.loc[win].tail(EST_WINDOW), F.loc[win].tail(EST_WINDOW))
        dyn_w[y] = pair_weights(e)
        for m in ex.loc[str(y)].index:
            w_dyn_by_month[m] = dyn_w[y]
    pd.DataFrame(dyn_w).T.to_csv(OUT / "T6_annual_rebalanced_weights.csv")
    gross_dyn = pd.Series({m: ex.loc[m] @ w_dyn_by_month[m] for m in w_dyn_by_month})

    # placebo (reverse the long/short legs) and 3-factor-neutral extension
    w_rev = pair_weights(est, reverse=True); gross_rev = ex @ w_rev
    w_f3 = ff3_neutral(w_fixed, est); gross_f3 = ex @ w_f3

    port = {
        "Fixed, gross": gross_fixed,
        "Fixed, net of costs": apply_costs(gross_fixed.loc[OOS], {m: w_fixed for m in ex.loc[OOS].index}),
        "Annual rebal, gross": gross_dyn,
        "Annual rebal, net": apply_costs(gross_dyn, w_dyn_by_month),
        "Placebo (reversed legs)": gross_rev,
        "FF3-neutral extension": gross_f3,
    }
    rows = []
    for k, r in port.items():
        if k in ("Fixed, net of costs", "Annual rebal, gross", "Annual rebal, net"):
            rows.append(perf(r.loc[OOS], F.loc[OOS], f"{k} | OOS"))
        else:
            rows.append(perf(r.loc[IS], F.loc[IS], f"{k} | IS"))
            rows.append(perf(r.loc[OOS], F.loc[OOS], f"{k} | OOS"))
    table = pd.DataFrame(rows); table.to_csv(OUT / "T7_portfolio_performance.csv")
    pd.set_option("display.width", 250, "display.max_columns", 30)
    print(table.round(3).T)

    # calendar-year returns, out-of-sample stability
    yr = pd.DataFrame({k: (1 + port[k].loc[OOS]).groupby(port[k].loc[OOS].index.year).prod() - 1
                       for k in ["Fixed, gross", "Annual rebal, gross"]}) * 100
    yr["Market (MKT-RF)"] = ((1 + F["mktrf"].loc[OOS]).groupby(F.loc[OOS].index.year).prod() - 1) * 100
    yr.to_csv(OUT / "T11_calendar_year_returns.csv"); print(yr.round(1))

    # benchmark: market itself, OOS
    perf(F["mktrf"].loc[OOS], F.loc[OOS], "Market excess | OOS").to_frame().T.to_csv(
        OUT / "T8_market_benchmark.csv")

    # 5. Figures
    plt.figure(figsize=(9, 5))
    for k in ["Fixed, gross", "Annual rebal, gross", "Placebo (reversed legs)"]:
        (1 + port[k]).cumprod().plot(label=k)
    (1 + F["mktrf"]).cumprod().plot(label="Market (excess)", ls="--", color="grey")
    plt.axvline(pd.Period(OOS_START, "M"), color="k", lw=.8)
    plt.yscale("log"); plt.legend(); plt.title("Growth of $1: hedge portfolios vs market")
    plt.tight_layout(); plt.savefig(OUT / "F1_cumulative.png", dpi=200); plt.close()

    rb = pd.Series({gross_fixed.index[i - 1]: ols(gross_fixed.iloc[i-36:i], F.iloc[i-36:i]).params["mktrf"]
                    for i in range(36, len(gross_fixed) + 1)})
    rb.index = rb.index.to_timestamp()
    plt.figure(figsize=(9, 4)); rb.plot(); plt.axhline(0, color="k", lw=.8)
    plt.axvline(pd.Timestamp(OOS_START), color="k", ls=":")
    plt.title("36-month rolling market beta, fixed-weight hedge portfolio")
    plt.tight_layout(); plt.savefig(OUT / "F2_rolling_beta.png", dpi=200); plt.close()

    # 6. GARCH(1,1) on fixed-weight portfolio (volatility predictability)
    par, ll, vol = garch11(gross_fixed)
    g = pd.DataFrame({"mu": [par[0]], "omega": [par[1]], "alpha1": [par[2]], "beta1": [par[3]],
                      "persistence": [par[2] + par[3]], "loglik": [ll]})
    g.to_csv(OUT / "T9_garch.csv", index=False); print(g.round(4))
    cv = pd.Series(vol, index=gross_fixed.index.to_timestamp())
    plt.figure(figsize=(9, 4)); cv.plot(); plt.title("GARCH(1,1) conditional volatility (% / month)")
    plt.tight_layout(); plt.savefig(OUT / "F3_garch_vol.png", dpi=200); plt.close()


if __name__ == "__main__":
    main()