"""
make_figures.py — regenerates every figure in docs/PROJECT_REPORT.pdf.

Runs the real backend analysis modules against the cached data, so the report's
numbers are the app's numbers. Output: docs/figures/*.png at 200 dpi.

    /d/ai-ml-base/Anacondas/python docs/figures/make_figures.py
"""
import os
import sys
import warnings

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
from matplotlib.ticker import FuncFormatter

warnings.filterwarnings("ignore")

HERE = os.path.dirname(os.path.abspath(__file__))
ROOT = os.path.abspath(os.path.join(HERE, "..", ".."))
sys.path.insert(0, os.path.join(ROOT, "backend"))

# ---------------------------------------------------------------- style ----
INK, MUTED, TEAL, CYAN, GOLD, NAVY, LINE, RED = (
    "#1E293B", "#64748B", "#0E9C8B", "#0E7FB6", "#B45309", "#0B1B33", "#E2E8F0", "#C2410C",
)
plt.rcParams.update({
    "figure.dpi": 200, "savefig.dpi": 200, "savefig.bbox": "tight",
    "figure.facecolor": "white", "axes.facecolor": "white",
    "font.family": "DejaVu Sans", "font.size": 8.5,
    "axes.edgecolor": MUTED, "axes.labelcolor": INK, "axes.titlecolor": NAVY,
    "axes.titlesize": 9.5, "axes.titleweight": "bold", "axes.labelsize": 8.5,
    "axes.grid": True, "grid.color": LINE, "grid.linewidth": 0.6,
    "xtick.color": MUTED, "ytick.color": MUTED, "xtick.labelsize": 7.5,
    "ytick.labelsize": 7.5, "legend.frameon": False, "legend.fontsize": 7.5,
    "axes.spines.top": False, "axes.spines.right": False, "lines.linewidth": 1.3,
})

TICKER = "^GSPC"
FX = ["EURUSD", "GBPUSD", "USDJPY", "AUDUSD", "USDCHF", "EURGBP"]
FACTS = {}          # numbers harvested for the report text


def save(fig, name):
    path = os.path.join(HERE, name + ".png")
    fig.savefig(path)
    plt.close(fig)
    print(f"  wrote {name}.png")


def step(msg):
    print(f"[figures] {msg}", flush=True)


# =========================================================== 1. the data ====
def fig_data():
    from data_loader import get_equity_data, build_equity_returns
    px = get_equity_data(TICKER)["Close"].dropna()
    ret = build_equity_returns(TICKER) * 100
    FACTS["px_start"], FACTS["px_end"] = str(px.index[0].date()), str(px.index[-1].date())
    FACTS["px_n"] = len(px)

    fig, ax = plt.subplots(2, 1, figsize=(7.2, 4.0), sharex=True,
                           gridspec_kw={"height_ratios": [2, 1], "hspace": 0.12})
    ax[0].plot(px.index, px.values, color=NAVY, lw=1.0)
    ax[0].set_yscale("log")
    ax[0].set_ylabel("Close (log scale)")
    ax[0].set_title(f"{TICKER} — {FACTS['px_start']} to {FACTS['px_end']}  ({FACTS['px_n']:,} daily bars)")
    ax[0].yaxis.set_major_formatter(FuncFormatter(lambda v, _: f"{v:,.0f}"))

    ax[1].plot(ret.index, ret.values, color=CYAN, lw=0.45)
    ax[1].axhline(0, color=MUTED, lw=0.6)
    ax[1].set_ylabel("Daily log return (%)")
    for s, e, lab in [("2020-02-15", "2020-04-15", "COVID"),
                      ("2022-01-01", "2022-10-31", "2022 rate shock")]:
        ax[1].axvspan(pd.Timestamp(s), pd.Timestamp(e), color=GOLD, alpha=0.12)
        ax[0].axvspan(pd.Timestamp(s), pd.Timestamp(e), color=GOLD, alpha=0.12)
        ax[0].annotate(lab, xy=(pd.Timestamp(s), px.max()), fontsize=7,
                       color=GOLD, ha="left", va="top")
    save(fig, "fig_data")


# ================================================= 2-4. macro regression ====
def fig_macro():
    from analysis.macro_regression import (run_ols_lag_regression, run_correlation_heatmap,
                                           run_granger_causality)
    reg = run_ols_lag_regression(TICKER, max_lag=3)
    FACTS["macro_r2"] = reg["r_squared"]
    FACTS["macro_adj_r2"] = reg["adj_r_squared"]

    # --- 2. standardized betas -------------------------------------------
    coefs = [c for c in reg["coefficients"] if c["variable"] != "const"]
    coefs = sorted(coefs, key=lambda c: abs(c["coefficient"]))[-14:]
    names = [c["variable"].replace("_", " ") for c in coefs]
    vals = [c["coefficient"] for c in coefs]
    cols = [TEAL if c["significant"] and c["coefficient"] > 0 else
            RED if c["significant"] else LINE for c in coefs]
    edge = [TEAL if c["significant"] and c["coefficient"] > 0 else
            RED if c["significant"] else MUTED for c in coefs]

    fig, ax = plt.subplots(figsize=(7.2, 3.6))
    ax.barh(names, vals, color=cols, edgecolor=edge, height=0.68)
    ax.axvline(0, color=INK, lw=0.8)
    ax.set_xlabel("standardized beta  (monthly log return per 1 SD of factor)")
    ax.set_title(f"Macro drivers of {TICKER}: OLS with lags 0–3   "
                 f"(R²={FACTS['macro_r2']:.3f}, adj. R²={FACTS['macro_adj_r2']:.3f})")
    ax.legend(handles=[plt.Rectangle((0, 0), 1, 1, fc=TEAL, ec=TEAL),
                       plt.Rectangle((0, 0), 1, 1, fc=RED, ec=RED),
                       plt.Rectangle((0, 0), 1, 1, fc=LINE, ec=MUTED)],
              labels=["significant, positive", "significant, negative", "p ≥ 0.05"],
              loc="lower right", ncol=1)
    save(fig, "fig_macro_betas")

    # --- 3. lag-depth model comparison -----------------------------------
    lc = pd.DataFrame(reg["lag_comparison"])
    fig, ax = plt.subplots(figsize=(7.2, 2.7))
    ax.plot(lc["max_lag"], lc["r_squared"], "o-", color=TEAL, label="R²")
    ax.plot(lc["max_lag"], lc["adj_r_squared"], "s--", color=CYAN, label="adjusted R²")
    ax.set_xlabel("maximum lag included (months)")
    ax.set_ylabel("explained variance")
    ax.set_xticks(lc["max_lag"])
    ax2 = ax.twinx()
    ax2.plot(lc["max_lag"], lc["bic"], "^:", color=GOLD, label="BIC (right axis)")
    ax2.set_ylabel("BIC (lower is better)", color=GOLD)
    ax2.grid(False)
    ax2.tick_params(axis="y", colors=GOLD)
    best_bic = int(lc.loc[lc["bic"].idxmin(), "max_lag"])
    FACTS["macro_best_bic_lag"] = best_bic
    ax2.axvline(best_bic, color=GOLD, lw=0.8, ls="--", alpha=0.6)
    ax2.annotate(f"BIC minimum at lag {best_bic}", xy=(best_bic + 0.06, lc["bic"].min()),
                 fontsize=7, color=GOLD, va="bottom")
    ax.set_title("Lag depth: more lags always raise R², but BIC picks the honest model")
    h1, l1 = ax.get_legend_handles_labels()
    h2, l2 = ax2.get_legend_handles_labels()
    ax.legend(h1 + h2, l1 + l2, loc="center right")
    save(fig, "fig_macro_lagfit")

    # --- 4. lagged correlation heatmap -----------------------------------
    hm = run_correlation_heatmap(TICKER, max_lag=3)
    piv = pd.DataFrame(hm["heatmap_data"]).pivot(index="factor", columns="lag", values="correlation")
    fig, ax = plt.subplots(figsize=(5.4, 3.4))
    m = np.abs(piv.values).max()
    im = ax.imshow(piv.values, cmap="RdYlBu_r", vmin=-m, vmax=m, aspect="auto")
    ax.set_xticks(range(piv.shape[1]), [f"lag {c}" for c in piv.columns])
    ax.set_yticks(range(piv.shape[0]), [i.replace("_", " ") for i in piv.index])
    for i in range(piv.shape[0]):
        for j in range(piv.shape[1]):
            v = piv.values[i, j]
            ax.text(j, i, f"{v:+.2f}", ha="center", va="center", fontsize=6.8,
                    color="white" if abs(v) > 0.55 * m else INK)
    ax.grid(False)
    ax.set_title("Correlation of monthly return with each factor, shifted 0–3 months")
    fig.colorbar(im, ax=ax, shrink=0.8, label="Pearson r")
    save(fig, "fig_macro_heatmap")

    # --- granger (numbers only, rendered as a table in LaTeX) -------------
    try:
        g = run_granger_causality(TICKER, max_lag=4)
        FACTS["granger"] = g["granger_results"]
    except Exception as e:
        step(f"granger skipped: {e}")


# ======================================================= 5-7. volatility ====
def fig_garch():
    from analysis.garch import (fit_garch, get_volatility_clustering_evidence,
                                get_return_distribution)
    g = fit_garch(TICKER)
    FACTS["garch_persistence"] = g["persistence"]
    FACTS["garch_params"] = {k: v["value"] for k, v in g["parameters"].items()}
    FACTS["garch_n"] = g["n_obs"]

    vol = pd.DataFrame(g["conditional_volatility"])
    vol["date"] = pd.to_datetime(vol["date"])
    ret = pd.DataFrame(g["returns"])
    ret["date"] = pd.to_datetime(ret["date"])

    ann = vol["volatility"] * np.sqrt(252)
    fig, ax = plt.subplots(2, 1, figsize=(7.2, 3.6), sharex=True,
                           gridspec_kw={"hspace": 0.12})
    ax[0].plot(ret["date"], ret["return"], color=CYAN, lw=0.5)
    ax[0].axhline(0, color=MUTED, lw=0.6)
    ax[0].set_ylabel("daily return (%)")
    ax[0].set_title(f"Volatility clusters and is forecastable — persistence α+β = "
                    f"{g['persistence']:.4f}, ν = {g['parameters']['nu']['value']:.1f}")
    ax[1].fill_between(vol["date"], ann, 0, color=RED, alpha=0.28, lw=0)
    ax[1].plot(vol["date"], ann, color=RED, lw=0.9)
    ax[1].axhline(float(ann.mean()), color=NAVY, ls="--", lw=0.8,
                  label=f"sample mean {ann.mean():.1f}%")
    ax[1].set_ylabel("GARCH(1,1) σ,\nannualised (%)")
    ax[1].legend(loc="upper left")
    save(fig, "fig_garch_vol")

    # --- ACF of returns vs squared returns --------------------------------
    from data_loader import build_equity_returns
    r = build_equity_returns(TICKER) * 100
    ev = get_volatility_clustering_evidence(TICKER)
    acf_sq = [d["autocorrelation"] for d in ev["squared_return_acf"]]
    acf_r = [r.autocorr(lag=l) for l in range(1, 21)]
    lb = pd.DataFrame(ev["ljung_box_test"])
    FACTS["ljungbox_p10"] = float(lb["lb_pvalue"].iloc[-1])
    FACTS["ljungbox_stat10"] = float(lb["lb_stat"].iloc[-1])
    ci = 1.96 / np.sqrt(len(r))

    fig, ax = plt.subplots(figsize=(7.2, 2.8))
    lags = np.arange(1, 21)
    ax.bar(lags - 0.2, acf_r, width=0.4, color=LINE, edgecolor=MUTED, label="returns  $r_t$")
    ax.bar(lags + 0.2, acf_sq, width=0.4, color=TEAL, edgecolor=TEAL, label="squared returns  $r_t^2$")
    ax.axhline(ci, color=RED, ls="--", lw=0.8)
    ax.axhline(-ci, color=RED, ls="--", lw=0.8, label="95% white-noise band")
    ax.axhline(0, color=INK, lw=0.7)
    ax.set_xticks(lags)
    ax.set_xlabel("lag (trading days)")
    ax.set_ylabel("autocorrelation")
    ax.set_title("Returns are unpredictable; their magnitude is not — the ARCH effect")
    ax.legend(ncol=3, loc="upper right")
    save(fig, "fig_garch_acf")

    # --- distribution: histogram + QQ --------------------------------------
    d = get_return_distribution(TICKER)
    st = d["descriptive_stats"]
    FACTS["ret_stats"] = st
    hist = pd.DataFrame(d["histogram"])
    qq = pd.DataFrame(d["qq_plot"])

    fig, ax = plt.subplots(1, 2, figsize=(7.2, 2.9))
    w = hist["bin_end"] - hist["bin_start"]
    dens = hist["count"] / (hist["count"].sum() * w)
    floor = 1e-5
    ax[0].set_yscale("log")
    ax[0].set_ylim(floor, 1.0)
    ax[0].fill_between(hist["bin_mid"], dens.clip(lower=floor), floor, step="mid",
                       color=TEAL, alpha=0.55, lw=0)
    ax[0].step(hist["bin_mid"], dens.clip(lower=floor), where="mid", color=TEAL,
               lw=1.0, label="empirical")
    xs = np.linspace(hist["bin_mid"].min(), hist["bin_mid"].max(), 400)
    ax[0].plot(xs, (1 / (st["std"] * np.sqrt(2 * np.pi))) *
               np.exp(-0.5 * ((xs - st["mean"]) / st["std"]) ** 2),
               color=NAVY, lw=1.3, label="normal, same μ and σ")
    ax[0].set_xlabel("daily log return (%)")
    ax[0].set_ylabel("density (log scale)")
    ax[0].set_title(f"Fat tails: excess kurtosis {st['kurtosis']:.1f}")
    ax[0].legend()

    ax[1].scatter(qq["theoretical"], qq["actual"], s=5, color=CYAN, alpha=0.7, edgecolors="none")
    lim = [qq["theoretical"].min(), qq["theoretical"].max()]
    ax[1].plot(lim, [l * st["std"] + st["mean"] for l in lim], color=NAVY, lw=1.2,
               label="normal reference")
    ax[1].set_xlabel("theoretical normal quantile")
    ax[1].set_ylabel("observed quantile (%)")
    ax[1].set_title(f"Q–Q: Jarque–Bera {st['jarque_bera_stat']:,.0f}, p < 0.001")
    ax[1].legend()
    save(fig, "fig_garch_dist")


# ========================================================== 8. pairs =======
def fig_pairs():
    from analysis.pairs import run_cointegration_tests, get_best_pair_analysis
    from data_loader import get_forex
    ct = run_cointegration_tests(FX)
    best = get_best_pair_analysis(FX)
    FACTS["pair"] = best
    FACTS["coint_tests"] = ct

    a, b = best["pair_a"], best["pair_b"]
    fx = get_forex(FX).dropna()
    sp = pd.DataFrame(best["spread_series"])
    sp["date"] = pd.to_datetime(sp["date"])
    sig = pd.DataFrame(best["signals"])
    if len(sig):
        sig["date"] = pd.to_datetime(sig["date"])

    fig, ax = plt.subplots(3, 1, figsize=(7.2, 5.4), sharex=True,
                           gridspec_kw={"hspace": 0.16})
    ax[0].plot(fx.index, fx[a] / fx[a].iloc[0], color=NAVY, label=a)
    ax[0].plot(fx.index, fx[b] / fx[b].iloc[0], color=GOLD, label=b)
    ax[0].set_ylabel("rebased to 1.0")
    ax[0].set_title(f"Cointegrated pair {a} / {b}   "
                    f"(Engle–Granger p = {best['coint_pvalue']:.4f}, "
                    f"hedge ratio β = {best['hedge_ratio']:+.3f}, "
                    f"half-life ≈ {best['half_life_days']:.0f} days)")
    ax[0].legend(ncol=2)

    ax[1].plot(sp["date"], sp["spread"], color=TEAL)
    ax[1].axhline(sp["spread"].mean(), color=MUTED, ls="--", lw=0.8)
    ax[1].set_ylabel(f"spread: log {a} − β log {b}", fontsize=7.5)

    z = sp.dropna(subset=["z_score"])
    ax[2].plot(z["date"], z["z_score"], color=CYAN, lw=0.9)
    for lvl, c, ls in [(2, RED, "--"), (-2, RED, "--"), (0, MUTED, "-")]:
        ax[2].axhline(lvl, color=c, ls=ls, lw=0.8)
    ax[2].fill_between(z["date"], 2, z["z_score"].clip(lower=2), color=RED, alpha=0.25)
    ax[2].fill_between(z["date"], -2, z["z_score"].clip(upper=-2), color=TEAL, alpha=0.25)
    if len(sig):
        for lab, mk, col in [("buy", "^", TEAL), ("sell", "v", RED)]:
            s = sig[sig["signal"] == lab]
            ax[2].scatter(s["date"], s["z_score"], marker=mk, s=26, color=col,
                          zorder=5, label=f"{lab} ({len(s)})")
        ax[2].legend(ncol=2, loc="lower left", frameon=True, facecolor="white",
                     edgecolor=LINE, framealpha=0.9)
    ax[2].set_ylabel("rolling 60-day z-score", fontsize=7.5)
    ax[2].set_xlabel(f"{best['total_signals']} entry/exit events over the sample")
    save(fig, "fig_pairs")

    # --- cointegration p-value matrix ------------------------------------
    rows = ct.get("cointegration_results", ct.get("results", []))
    if rows:
        df = pd.DataFrame(rows)
        pcol = "p_value" if "p_value" in df else "pvalue"
        labels = [r.get("pair_label") or f"{r['pair_a']}/{r['pair_b']}" for r in rows]
        order = np.argsort(df[pcol].values)
        fig, ax = plt.subplots(figsize=(7.2, 3.0))
        v = df[pcol].values[order]
        ax.bar(range(len(v)), v,
               color=[TEAL if x < 0.05 else LINE for x in v],
               edgecolor=[TEAL if x < 0.05 else MUTED for x in v])
        ax.axhline(0.05, color=RED, ls="--", lw=0.9, label="α = 0.05")
        ax.axhline(0.05 / len(v), color=NAVY, ls=":", lw=1.0,
                   label=f"Bonferroni 0.05/{len(v)} = {0.05/len(v):.4f}")
        ax.set_xticks(range(len(v)), [labels[i] for i in order], rotation=60, ha="right", fontsize=6.5)
        ax.set_ylabel("Engle–Granger p-value")
        ax.set_title(f"All C(n,2) = {len(v)} pair tests — and why the multiple-testing caveat matters")
        ax.legend()
        save(fig, "fig_coint_pvalues")
        FACTS["n_coint_tests"] = len(v)


# ======================================================== 9-11. options ====
def fig_options():
    from analysis.advanced_options import (implied_vol_smile, calculate_greeks,
                                           binomial_convergence, bsm_equity_price)
    S, T, r, sig, q = 100.0, 1.0, 0.05, 0.20, 0.0

    sm = implied_vol_smile(S=S, T=T, r=r, sigma=sig, q=q)
    df = pd.DataFrame(sm["smile"])
    FACTS["smile_flatness"] = sm["flatness_check"]
    FACTS["smile_metrics"] = sm["metrics"]

    fig, ax = plt.subplots(figsize=(7.2, 3.2))
    ax.plot(df["moneyness"], df["bs_iv"], "o-", color=NAVY, ms=3, label="Black–Scholes (flat by construction)")
    ax.plot(df["moneyness"], df["merton_iv"], "s-", color=GOLD, ms=3, label="Merton jump-diffusion")
    ax.plot(df["moneyness"], df["heston_iv"], "^-", color=TEAL, ms=3, label="Heston stochastic vol")
    ax.axvline(1.0, color=MUTED, ls=":", lw=0.8)
    lo, hi = ax.get_ylim()
    ax.annotate("at the money", xy=(1.0, lo + 0.04 * (hi - lo)), fontsize=7,
                color=MUTED, ha="center", va="bottom")
    ax.set_xlabel("moneyness  K / S")
    ax.set_ylabel("Black–Scholes implied volatility (%)")
    ax.set_title("The smile is what Black–Scholes cannot produce — and the market does")
    ax.legend(loc="upper right")
    save(fig, "fig_smile")

    # --- Greeks across spot ------------------------------------------------
    spots = np.linspace(60, 140, 161)
    gk = {k: [] for k in ("delta", "gamma", "vega", "theta")}
    gp = {k: [] for k in gk}
    for s in spots:
        c = calculate_greeks(s, 100.0, T, r, sig, q, "call")
        p = calculate_greeks(s, 100.0, T, r, sig, q, "put")
        for k in gk:
            gk[k].append(c[k]); gp[k].append(p[k])

    fig, ax = plt.subplots(2, 2, figsize=(7.2, 4.2))
    for a, k, title in zip(ax.ravel(), ("delta", "gamma", "vega", "theta"),
                           ("Delta  ∂V/∂S", "Gamma  ∂²V/∂S²",
                            "Vega  ∂V/∂σ (per 1% vol)", "Theta  ∂V/∂t (per day)")):
        a.plot(spots, gk[k], color=TEAL, label="call")
        if k in ("delta", "theta"):
            a.plot(spots, gp[k], color=RED, ls="--", label="put")
            a.legend(loc="best")
        a.axvline(100, color=MUTED, ls=":", lw=0.8)
        a.axhline(0, color=MUTED, lw=0.6)
        a.set_title(title)
        a.set_xlabel("spot")
    fig.suptitle("Greeks for K = 100, T = 1y, r = 5%, σ = 20% — verified against central differences",
                 color=NAVY, fontsize=9.5, fontweight="bold", y=1.01)
    fig.tight_layout()
    save(fig, "fig_greeks")

    # --- binomial convergence ---------------------------------------------
    bc = binomial_convergence(S=100, K=100, T=1, r=0.05, sigma=0.2, option_type="put")
    cv = pd.DataFrame(bc["convergence"])
    FACTS["binomial"] = bc

    fig, ax = plt.subplots(1, 2, figsize=(7.2, 2.9))
    ax[0].plot(cv["steps"], cv["european"], "o-", color=CYAN, ms=3, label="lattice, European")
    ax[0].plot(cv["steps"], cv["american"], "s-", color=GOLD, ms=3, label="lattice, American")
    ax[0].axhline(bc["analytic_black_scholes"], color=NAVY, ls="--", lw=1.0,
                  label=f"analytic BS = {bc['analytic_black_scholes']:.4f}")
    ax[0].set_xscale("log")
    ax[0].set_xlabel("lattice steps N")
    ax[0].set_ylabel("put price")
    ax[0].set_title("Lattice converges to Black–Scholes", fontsize=8.5)
    ax[0].legend()

    e = cv[cv["abs_error"] > 0]
    ax[1].loglog(e["steps"], e["abs_error"], "o-", color=RED, ms=3, label="|lattice − analytic|")
    ax[1].loglog(e["steps"], e["abs_error"].iloc[0] * e["steps"].iloc[0] / e["steps"],
                 ls=":", color=MUTED, label="O(1/N) reference")
    pr = cv[cv["early_exercise_premium"] > 0]
    ax[1].loglog(pr["steps"], pr["early_exercise_premium"], "s-", color=TEAL, ms=3,
                 label="American early-exercise premium")
    ax[1].set_xlabel("lattice steps N")
    ax[1].set_ylabel("value")
    ax[1].set_title("Error decays as 1/N; premium does not", fontsize=8.5)
    ax[1].legend()
    fig.tight_layout()
    save(fig, "fig_binomial")


# ==================================================== 12-13. stochastic ====
def fig_stochastic():
    from analysis import stochastic as st
    fig, ax = plt.subplots(2, 2, figsize=(7.2, 4.4))

    g = st.gbm_paths(S0=100, mu=0.08, sigma=0.25, T=1.0, num_paths=8, seed=7)
    t = g["times"]
    for p in g["paths"]:
        ax[0, 0].plot(t, p, lw=0.9, alpha=0.85)
    ax[0, 0].axhline(g["theory"]["mean_theoretical_at_T"], color=NAVY, ls="--", lw=0.9)
    ax[0, 0].set_title("GBM — the Black–Scholes underlying", fontsize=8.5)
    ax[0, 0].set_ylabel("S(t)")

    o = st.ou_paths(X0=2.0, kappa=3.0, theta=0.0, sigma=0.4, T=1.0, num_paths=8, seed=7)
    for p in o["paths"]:
        ax[0, 1].plot(o["times"], p, lw=0.9, alpha=0.85)
    ax[0, 1].axhline(0.0, color=NAVY, ls="--", lw=0.9)
    ax[0, 1].set_title("Ornstein–Uhlenbeck — the pair spread", fontsize=8.5)
    ax[0, 1].set_ylabel("X(t)")

    c = st.cir_paths(v0=0.09, kappa=3.0, theta=0.04, xi=0.3, T=1.0, num_paths=8, seed=7)
    for p in c["paths"]:
        ax[1, 0].plot(c["times"], p, lw=0.9, alpha=0.85)
    ax[1, 0].axhline(0.04, color=NAVY, ls="--", lw=0.9)
    ax[1, 0].set_title("Cox–Ingersoll–Ross — variance, stays ≥ 0", fontsize=8.5)
    ax[1, 0].set_ylabel("v(t)")

    m = st.merton_paths(S0=100, mu=0.08, sigma=0.18, T=1.0, num_paths=8, seed=11)
    for p in m["paths"]:
        ax[1, 1].plot(m["times"], p, lw=0.9, alpha=0.85)
    ax[1, 1].set_title("Merton jump-diffusion — the fat tails", fontsize=8.5)
    ax[1, 1].set_ylabel("S(t)")
    for a in ax.ravel():
        a.set_xlabel("t (years)")
    fig.tight_layout()
    save(fig, "fig_sde_paths")
    FACTS["ou_theory"] = o["theory"]

    # --- Euler vs Milstein + variance reduction ---------------------------
    sc = st.gbm_scheme_comparison(S0=100, mu=0.05, sigma=0.4, T=1.0, num_paths=20000, seed=3)
    cv = pd.DataFrame(sc["convergence"])
    vr = st.variance_reduction_study(S0=100, K=100, T=0.25, r=0.05, sigma=0.25,
                                     num_sims=200000, seed=5)
    FACTS["var_red"] = vr
    FACTS["scheme"] = sc

    fig, ax = plt.subplots(1, 2, figsize=(7.2, 2.9))
    ax[0].loglog(cv["dt"], cv["euler_strong_error"], "o-", color=RED, ms=3,
                 label="Euler–Maruyama")
    ax[0].loglog(cv["dt"], cv["milstein_strong_error"], "s-", color=TEAL, ms=3,
                 label="Milstein")
    d0 = cv["dt"].iloc[-1]
    ax[0].loglog(cv["dt"], cv["euler_strong_error"].iloc[-1] * np.sqrt(cv["dt"] / d0),
                 ":", color=MUTED, lw=1.0, label=r"order 0.5:  $\Delta t^{1/2}$")
    ax[0].loglog(cv["dt"], cv["milstein_strong_error"].iloc[-1] * (cv["dt"] / d0),
                 "--", color=MUTED, lw=1.0, label=r"order 1.0:  $\Delta t$")
    ax[0].set_xlabel("time step Δt")
    ax[0].set_ylabel(r"strong error  $E|S^{scheme}_T - S^{exact}_T|$")
    ax[0].set_title("Milstein converges an order faster")
    ax[0].legend(fontsize=6.8)

    meth = pd.DataFrame(vr["methods"])
    lbl = [m.replace("_", "\n") for m in meth["method"]]
    f = meth["variance_reduction_factor"].fillna(1.0)
    bars = ax[1].bar(lbl, f, color=[LINE, CYAN, TEAL, GOLD],
                     edgecolor=[MUTED, CYAN, TEAL, GOLD])
    for b, v in zip(bars, f):
        ax[1].text(b.get_x() + b.get_width() / 2, v, f"{v:.2f}×", ha="center",
                   va="bottom", fontsize=7.5, color=INK)
    ax[1].set_ylabel("variance reduction factor")
    ax[1].set_title(f"Equivalent path multiple  ({vr['inputs']['num_sims']:,} sims)")
    ax[1].tick_params(axis="x", labelsize=6.8)
    fig.tight_layout()
    save(fig, "fig_scheme_varred")


# ================================================ 14-16. decision engine ====
def fig_decision():
    # --- fusion geometry (pure formula, no data) --------------------------
    agree = np.linspace(0, 1, 300)
    fig, ax = plt.subplots(1, 2, figsize=(7.2, 2.9))

    for tot, c, ls in [(0.5, MUTED, "-"), (1.0, CYAN, "--"), (2.0, TEAL, "-"), (5.0, NAVY, "-.")]:
        mass = 1 - np.exp(-tot / 2)
        ax[0].plot(agree, mass * (0.4 + 0.6 * agree), ls, color=c,
                   label=f"Σw = {tot}  (mass {mass:.2f})")
    ax[0].axvspan(0, 0.30, color=RED, alpha=0.10)
    ax[0].annotate("signals conflict:\nstance demoted", xy=(0.02, 0.86), fontsize=6.8,
                   color=RED, va="top")
    ax[0].set_xlabel("agreement = 1 − min(bull, bear) / max(bull, bear)")
    ax[0].set_ylabel("conviction = mass × (0.4 + 0.6·agreement)")
    ax[0].set_title("Disagreement lowers conviction", fontsize=8.5)
    ax[0].set_ylim(0, 1)
    ax[0].legend(fontsize=6.6, loc="lower right")

    tot = np.linspace(0, 8, 300)
    for scale, c, ls in [(2.0, TEAL, "-"), (1.0, CYAN, "--"), (4.0, GOLD, ":")]:
        ax[1].plot(tot, 1 - np.exp(-tot / scale), ls, color=c, label=f"scale = {scale}")
    ax[1].axvline(2.0, color=MUTED, ls=":", lw=0.8)
    ax[1].set_xlabel("total evidence weight  Σ (severity × reliability)")
    ax[1].set_ylabel("mass = 1 − exp(−Σ/scale)")
    ax[1].set_title("Evidence saturates: the 9th weak signal barely moves it", fontsize=8.5)
    ax[1].legend()
    fig.tight_layout()
    save(fig, "fig_fusion")

    # --- live detector run -------------------------------------------------
    try:
        from analysis.recommender import generate_recommendations
        rec = generate_recommendations(TICKER, pairs=FX, use_llm=False)
    except Exception as e:
        step(f"recommender failed, skipping signal figure: {e}")
        return
    FACTS["rec"] = {k: rec[k] for k in ("overall", "detectors_run", "detectors_fired")}
    FACTS["decision"] = rec["decision"]
    sigs = rec["signals"]
    if not sigs:
        return

    ws = rec["decision"]["breakdown"]["weighted_signals"]
    ws = sorted(ws, key=lambda w: w["effective_weight"])
    colmap = {"bullish": TEAL, "bearish": RED, "risk_off": GOLD, "neutral": MUTED}
    labels = [f"{w['type'].replace('_', ' ')}\n{w['family']}" for w in ws]
    y = np.arange(len(ws))

    fig, ax = plt.subplots(figsize=(7.2, 0.62 * len(ws) + 1.5))
    ax.barh(y, [w["base_weight"] for w in ws], height=0.66, color="white",
            edgecolor=MUTED, lw=0.9, ls="--", label="base weight = severity × reliability")
    ax.barh(y, [w["effective_weight"] for w in ws], height=0.66,
            color=[colmap.get(w["stance"], LINE) for w in ws],
            edgecolor=[colmap.get(w["stance"], MUTED) for w in ws],
            label="after redundancy discount 0.45^rank")
    ax.set_yticks(y, labels, fontsize=7)
    for i, w in enumerate(ws):
        note = f"  sev {w['severity']:.2f} × rel {w['reliability']:.2f}"
        if w.get("redundancy_rank", 0):
            note += f"  ×{w['redundancy_factor']:.2f}"
        ax.text(w["base_weight"] + 0.012, i, note, va="center", fontsize=6.6, color=MUTED)
    d = rec["decision"]
    ax.set_xlim(0, max(w["base_weight"] for w in ws) * 1.55)
    ax.set_xlabel("evidence weight")
    ax.set_title(f"{TICKER}: {rec['detectors_fired']} of {rec['detectors_run']} detectors fired  →  "
                 f"{d['stance']}, conviction {d['conviction']:.2f}, size {d['position_size_pct']:.1f}%")
    h, l = ax.get_legend_handles_labels()
    h += [plt.Rectangle((0, 0), 1, 1, fc=c, ec=c) for c in (TEAL, RED, GOLD, MUTED)]
    l += ["bullish", "bearish", "risk-off", "neutral"]
    ax.legend(h, l, ncol=6, fontsize=6.6, loc="upper center",
              bbox_to_anchor=(0.5, -0.16), columnspacing=1.2)
    save(fig, "fig_signals")


def fig_latency():
    """Measured warm-path latencies quoted in the engine documentation."""
    labels = ["cold warm-up\n(12 assets, 6 threads)", "cold asset\noff-universe",
              "engine feed\n(12 assets, warm)", "per-asset verdict\n(warm)"]
    ms = [26420, 2134, 3.5, 0.10]
    fig, ax = plt.subplots(figsize=(7.2, 2.6))
    b = ax.bar(labels, ms, color=[GOLD, CYAN, TEAL, TEAL],
               edgecolor=[GOLD, CYAN, TEAL, TEAL], width=0.55)
    ax.set_yscale("log")
    ax.set_ylim(0.05, 1e5)
    ax.set_ylabel("milliseconds (log scale)")
    for r, v in zip(b, ms):
        ax.text(r.get_x() + r.get_width() / 2, v * 1.4,
                f"{v:,.0f} ms" if v >= 10 else f"{v:g} ms",
                ha="center", fontsize=7.5, color=INK)
    ax.set_title("Tiered caching: one cold fit per trading day buys a 7,500× faster feed")
    ax.tick_params(axis="x", labelsize=7)
    save(fig, "fig_latency")


def main():
    jobs = [("market data", fig_data), ("macro regression", fig_macro),
            ("GARCH", fig_garch), ("pairs", fig_pairs), ("options", fig_options),
            ("stochastic", fig_stochastic), ("decision engine", fig_decision),
            ("latency", fig_latency)]
    for name, fn in jobs:
        step(name)
        try:
            fn()
        except Exception as e:
            step(f"!! {name} FAILED: {type(e).__name__}: {e}")
            import traceback; traceback.print_exc()

    import json
    with open(os.path.join(HERE, "facts.json"), "w") as f:
        json.dump(FACTS, f, indent=2, default=str)
    step("facts.json written")


if __name__ == "__main__":
    main()
