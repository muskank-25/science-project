"""
Solar wind anomaly detection on OMNI2 hourly data (2015-2026).
Usage:  python solar_wind_anomaly.py [data_dir] [out_dir]
Optional files in <data_dir>:
  icme_catalogue.csv            (start,end)  Richardson & Cane ICME list -> P/R/F1
  baseline_catalogue_*.csv      (start,end)  reference anomaly catalogue -> P/R/F1
"""
import glob, sys, os
import numpy as np, pandas as pd
import matplotlib; matplotlib.use("Agg")
import matplotlib.pyplot as plt
from sklearn.ensemble import IsolationForest
from sklearn.neighbors import LocalOutlierFactor
from sklearn.preprocessing import RobustScaler

DATA = sys.argv[1] if len(sys.argv) > 1 else "/mnt/user-data/uploads"
OUT = sys.argv[2] if len(sys.argv) > 2 else "/mnt/user-data/outputs/results"
os.makedirs(OUT, exist_ok=True)

# ------------------------------------------------------------------ 1. load
# OMNI2 hourly (55 cols). 0-indexed: 8=|B| 16=Bz_GSM 22=Tp 23=Np 24=V 38=Kp*10 40=Dst
COLS = {8: "B", 16: "Bz", 22: "Tp", 23: "Np", 24: "V", 38: "Kp", 40: "Dst"}
FILL = {"B": 999.9, "Bz": 999.9, "Tp": 9999999., "Np": 999.9, "V": 9999., "Kp": 99, "Dst": 99999}

def load(path=DATA):
    parts = []
    for f in sorted(glob.glob(f"{path}/omni2_*_dat.txt")):
        d = pd.read_csv(f, sep=r"\s+", header=None)
        t = (pd.to_datetime(d[0].astype(str)) + pd.to_timedelta(d[1] - 1, "D")
             + pd.to_timedelta(d[2], "h"))
        d = d[list(COLS)].rename(columns=COLS)
        d.index = t
        parts.append(d)
    df = pd.concat(parts).sort_index()
    for k, v in FILL.items():
        df.loc[df[k] >= v, k] = np.nan          # fill values -> NaN
    df["Kp"] = df["Kp"] / 10
    last = df["V"].last_valid_index()           # drop future (empty) rows
    return df.loc[:last]

# ------------------------------------------------------------------ 2. preprocess
def preprocess(df):
    d = df.copy()
    d["Tp"] = d["Tp"].where(d["Tp"] > 0)
    d["logTp"] = np.log10(d["Tp"])
    d["logNp"] = np.log10(d["Np"].where(d["Np"] > 0))
    # physical sanity limits
    d.loc[(d.V < 200) | (d.V > 2000), "V"] = np.nan
    d.loc[d.B > 100, "B"] = np.nan
    # short gaps only (<=3 h) are interpolated; longer gaps stay NaN
    for c in ["V", "logNp", "logTp", "B", "Bz"]:
        d[c] = d[c].interpolate(limit=3, limit_area="inside")
    d["valid"] = d[["V", "logNp", "logTp", "B", "Bz"]].notna().all(axis=1)
    return d

PARAMS = ["V", "logNp", "logTp", "B", "Bz"]

# ------------------------------------------------------------------ 3a. statistical
def rolling_robust_z(s, win=27 * 24, minp=200):
    """Causal robust z-score vs trailing 27-day (1 solar rotation) median/MAD."""
    med = s.rolling(win, min_periods=minp).median()
    mad = (s - med).abs().rolling(win, min_periods=minp).median() * 1.4826
    return (s - med) / mad.replace(0, np.nan)

_ZCACHE = {}
def statistical_detector(d, thr=4.0):
    key = id(d)
    if key not in _ZCACHE:
        _ZCACHE[key] = pd.DataFrame({c: rolling_robust_z(d[c]) for c in PARAMS})
    z = _ZCACHE[key]
    flag = (z.abs() > thr)
    # Bz: only southward excursions matter for geoeffectiveness, but flag both
    out = pd.DataFrame(index=d.index)
    out["stat_flag"] = flag.any(axis=1) & d["valid"]
    out["stat_score"] = z.abs().max(axis=1)
    for c in PARAMS:
        out[f"stat_{c}"] = flag[c]
    return out

# ------------------------------------------------------------------ 3b. ML (unsupervised)
def features(d):
    f = d[PARAMS].copy()
    # temporal context: 1h change and 6h rolling std capture shocks / sheaths
    for c in ["V", "logNp", "B"]:
        f[f"d_{c}"] = d[c].diff()
    f["std6_Bz"] = d["Bz"].rolling(6, min_periods=4).std()
    f["std6_B"] = d["B"].rolling(6, min_periods=4).std()
    return f

def ml_detectors(d, contamination=0.03, seed=0):
    f = features(d)
    ok = f.notna().all(axis=1) & d["valid"]
    X = RobustScaler().fit_transform(f[ok])
    X = np.clip(X, -15, 15)
    out = pd.DataFrame(index=d.index, data={"if_flag": False, "if_score": np.nan,
                                             "lof_flag": False, "lof_score": np.nan})
    iso = IsolationForest(n_estimators=100, contamination=contamination,
                          random_state=seed, n_jobs=-1).fit(X)
    out.loc[ok, "if_score"] = -iso.score_samples(X)
    out.loc[ok, "if_flag"] = iso.predict(X) == -1
    lof = LocalOutlierFactor(n_neighbors=50, contamination=contamination, n_jobs=-1)
    out.loc[ok, "lof_flag"] = lof.fit_predict(X) == -1
    out.loc[ok, "lof_score"] = -lof.negative_outlier_factor_
    return out

# ------------------------------------------------------------------ 4. intervals
def to_intervals(flag, max_gap=3, min_dur=3):
    """Merge flagged hours separated by <= max_gap h; keep intervals >= min_dur h."""
    idx = flag.index[flag.values]
    if len(idx) == 0:
        return []
    out, s, p = [], idx[0], idx[0]
    for t in idx[1:]:
        if (t - p) > pd.Timedelta(hours=max_gap + 1):
            out.append((s, p)); s = t
        p = t
    out.append((s, p))
    return [(a, b) for a, b in out if (b - a) >= pd.Timedelta(hours=min_dur - 1)]

# ------------------------------------------------------------------ 6/7. physics + Dst
def t_expected(V):
    """Lopez (1987) expected proton temperature [K] for normal solar wind."""
    return (0.031 * V - 5.1) ** 2 * 1e3

def classify(w):
    """Heuristic first-pass type. Always verify against ICME catalogues."""
    ratio = w["Tp"] / t_expected(w["V"].clip(lower=250))
    low_T = (ratio < 0.5).mean()
    dV = w["V"].iloc[min(len(w) - 1, 3)] - w["V"].iloc[0] if len(w) > 3 else 0
    shock = (w["V"].diff().max() > 40) and (w["B"].diff().max() > 4)
    smooth_B = w["B"].mean() > 10 and (w["B"].std() / w["B"].mean()) < 0.25
    if low_T > 0.4 and (w["B"].max() > 10):
        return "ICME candidate (low Tp/Tex)"
    if shock and low_T <= 0.4:
        return "Shock / sheath candidate"
    if w["V"].max() > 500 and w["Np"].max() > 10 and low_T <= 0.2:
        return "SIR/CIR candidate (compression + rising V)"
    if w["V"].mean() > 500 and low_T <= 0.2:
        return "HSS candidate"
    if w["B"].max() >= 14 and w["Bz"].min() <= -10:
        # added after validation against Richardson & Cane: strong, southward-pointing field
        return "Strong-field ICME-like candidate (weak evidence)"
    return "Unclassified"

def dst_class(m):
    if np.isnan(m): return "no data"
    if m <= -250: return "super storm"
    if m <= -100: return "intense storm"
    if m <= -50:  return "moderate storm"
    if m <= -30:  return "weak/minor"
    return "quiet"

def build_catalogue(d, flag, label, dst_lag_h=24):
    rows = []
    for a, b in to_intervals(flag):
        w = d.loc[a:b]
        dw = d.loc[a:b + pd.Timedelta(hours=dst_lag_h), "Dst"]
        mdst = dw.min()
        rows.append(dict(method=label, start=a, end=b,
                         duration_h=int((b - a) / pd.Timedelta(hours=1)) + 1,
                         Vmax=w.V.max(), Npmax=w.Np.max(), Tpmax=w.Tp.max(),
                         Bmax=w.B.max(), Bz_min=w.Bz.min(), Bz_max=w.Bz.max(),
                         Dst_min=mdst, Kp_max=w.Kp.max(),
                         storm_class=dst_class(mdst),
                         geoeffective=bool(mdst <= -50),
                         type_guess=classify(w)))
    return pd.DataFrame(rows)

# ------------------------------------------------------------------ comparison / validation
def storm_hit_rate(d, flag, thr=-50, pre_h=48):
    """Fraction of Dst storms (min Dst<=thr, separate events) preceded by a flag within pre_h."""
    s = (d["Dst"] <= thr)
    ev = to_intervals(s, max_gap=12, min_dur=1)
    hits = 0
    for a, b in ev:
        if flag.loc[a - pd.Timedelta(hours=pre_h):b].any():
            hits += 1
    return hits / max(len(ev), 1), len(ev)

def interval_precision(cat):
    return cat["geoeffective"].mean() if len(cat) else np.nan

def icme_scores(d, flag, path):
    """Hour-level precision/recall vs Richardson & Cane list (optional)."""
    c = pd.read_csv(path, parse_dates=["start", "end"])
    truth = pd.Series(False, index=d.index)
    for _, r in c.iterrows():
        truth.loc[r.start:r.end] = True
    tp = (flag & truth).sum(); fp = (flag & ~truth).sum(); fn = (~flag & truth).sum()
    p = tp / max(tp + fp, 1); r = tp / max(tp + fn, 1)
    return dict(precision=p, recall=r, f1=2 * p * r / max(p + r, 1e-9))

def jaccard(a, b):
    return (a & b).sum() / max((a | b).sum(), 1)

# ------------------------------------------------------------------ plotting
def plot_interval(d, row, fname):
    pad = pd.Timedelta(hours=48)
    w = d.loc[row.start - pad: row.end + pad]
    fig, ax = plt.subplots(5, 1, figsize=(10, 9), sharex=True)
    for a, (c, lab) in zip(ax, [("V", "V [km/s]"), ("Np", "Np [cm$^{-3}$]"), ("Tp", "Tp [K]"),
                                ("B", "|B|, Bz [nT]"), ("Dst", "Dst [nT]")]):
        a.plot(w.index, w[c], lw=1)
        if c == "B": a.plot(w.index, w["Bz"], lw=1, c="C3")
        if c == "Tp":
            a.plot(w.index, t_expected(w["V"].clip(lower=250)), "k--", lw=.7); a.set_yscale("log")
        a.axvspan(row.start, row.end, color="orange", alpha=.3); a.set_ylabel(lab)
    ax[0].set_title(f"{row.start:%Y-%m-%d %H:%M} -> {row.end:%Y-%m-%d %H:%M}   {row.type_guess}")
    fig.tight_layout(); fig.savefig(fname, dpi=110); plt.close(fig)

# ------------------------------------------------------------------ EDA
def eda(raw, d):
    print("\n--- RAW describe ---"); print(raw[["V", "Np", "Tp", "B", "Bz", "Dst"]].describe().round(2))
    print("\n--- missing % per parameter ---"); print((raw[["V", "Np", "Tp", "B", "Bz", "Dst"]].isna().mean() * 100).round(2))
    fig, ax = plt.subplots(2, 3, figsize=(13, 7))
    for a, c in zip(ax.ravel(), ["V", "logNp", "logTp", "B", "Bz"]):
        a.hist(d[c].dropna(), bins=120, color="C0"); a.set_title(c); a.set_yscale("log")
    ax.ravel()[5].axis("off")
    fig.tight_layout(); fig.savefig(f"{OUT}/eda_histograms.png", dpi=110); plt.close(fig)
    fig, ax = plt.subplots(6, 1, figsize=(13, 12), sharex=True)
    for a, (c, l) in zip(ax, [("V", "V km/s"), ("Np", "Np cm-3"), ("Tp", "Tp K"),
                              ("B", "|B| nT"), ("Bz", "Bz nT"), ("Dst", "Dst nT")]):
        a.plot(d.index, d[c], lw=.4); a.set_ylabel(l)
        if c in ("Np", "Tp"): a.set_yscale("log")
    fig.tight_layout(); fig.savefig(f"{OUT}/eda_timeseries.png", dpi=100); plt.close(fig)
    cm = d[PARAMS + ["Dst"]].corr(method="spearman")
    fig, a = plt.subplots(figsize=(6, 5)); im = a.imshow(cm, cmap="RdBu_r", vmin=-1, vmax=1)
    a.set_xticks(range(len(cm))); a.set_xticklabels(cm.columns, rotation=45)
    a.set_yticks(range(len(cm))); a.set_yticklabels(cm.columns)
    for i in range(len(cm)):
        for j in range(len(cm)): a.text(j, i, f"{cm.iloc[i, j]:.2f}", ha="center", va="center", fontsize=8)
    fig.colorbar(im); fig.tight_layout(); fig.savefig(f"{OUT}/eda_correlation.png", dpi=110); plt.close(fig)

# ------------------------------------------------------------------ reference catalogue scoring
def catalogue_mask(index, path):
    c = pd.read_csv(path, parse_dates=["start", "end"])
    m = pd.Series(False, index=index)
    for s_, e_ in zip(c.start, c.end): m.loc[s_:e_] = True
    return m, c

def prf(flag, truth):
    tp = (flag & truth).sum(); fp = (flag & ~truth).sum(); fn = (~flag & truth).sum()
    p = tp / max(tp + fp, 1); r = tp / max(tp + fn, 1)
    return dict(precision=p, recall=r, f1=2 * p * r / max(p + r, 1e-9),
                jaccard=tp / max((flag | truth).sum(), 1))

# ------------------------------------------------------------------ episodes (Dst de-duplication)
def episodes(cat, gap_h=24):
    """Merge intervals separated by < gap_h hours so that one storm is counted once."""
    if len(cat) == 0:
        return []
    c = cat.sort_values("start")
    out, (s_, e_) = [], (c.iloc[0].start, c.iloc[0].end)
    for r in c.iloc[1:].itertuples():
        if r.start - e_ < pd.Timedelta(hours=gap_h):
            e_ = max(e_, r.end)
        else:
            out.append((s_, e_)); s_, e_ = r.start, r.end
    out.append((s_, e_))
    return out

def episode_precision(d, cat, thr=-50, gap_h=24, lag_h=24):
    """Share of merged episodes followed by Dst <= thr (each storm counted once)."""
    ep = episodes(cat, gap_h)
    if not ep:
        return np.nan, 0
    g = [d.loc[a:b + pd.Timedelta(hours=lag_h), "Dst"].min() <= thr for a, b in ep]
    return float(np.mean(g)), len(ep)

# ------------------------------------------------------------------ Richardson & Cane validation
RC_COMPLETE_UNTIL = pd.Timestamp("2026-07-23")   # catalogue revision date: no events listed after it

def load_rc(path):
    return pd.read_csv(path, parse_dates=["disturbance", "icme_start", "icme_end"])

def rc_mask(index, rc, a="disturbance", b="icme_end"):
    m = pd.Series(False, index=index)
    for s_, e_ in zip(rc[a], rc[b]): m.loc[s_:e_] = True
    return m

def rc_scores(d, flag, rc, until=RC_COMPLETE_UNTIL):
    """Hour-level P/R/F1 against disturbance->ICME end, and event-level recall."""
    w = d.loc[:until]; f = flag.loc[:until].fillna(False).astype(bool)
    truth = rc_mask(w.index, rc)
    out = {"rc_" + k: v for k, v in prf(f, truth).items() if k != "jaccard"}
    hit = lambda sub: float(np.mean([f.loc[s_ - pd.Timedelta(hours=6):e_].any()
                                     for s_, e_ in zip(sub.disturbance, sub.icme_end)]))
    dmin = [w.loc[s_:e_ + pd.Timedelta(hours=24), "Dst"].min() for s_, e_ in zip(rc.disturbance, rc.icme_end)]
    big = rc[np.array(dmin) <= -100]
    out["rc_icmes_hit"] = hit(rc)
    out["rc_dst100_icmes_hit"] = hit(big) if len(big) else np.nan
    return out

def type_validation(cat, rc, until=RC_COMPLETE_UNTIL, split="2021-01-01"):
    """How often does each type guess overlap a catalogued ICME (shock-to-end, +-6 h)?"""
    c = cat[cat.start <= until].copy()
    c["icme"] = [((rc.icme_end >= a - pd.Timedelta(hours=6)) &
                  (rc.disturbance <= b + pd.Timedelta(hours=6))).any() for a, b in zip(c.start, c.end)]
    g = c.groupby("type_guess").agg(n=("icme", "size"), icme_overlap=("icme", "mean"),
                                    geoeffective=("geoeffective", "mean"), median_Dst=("Dst_min", "median"))
    g["icme_overlap_2015_20"] = c[c.start < split].groupby("type_guess").icme.mean()
    g["icme_overlap_2021_26"] = c[c.start >= split].groupby("type_guess").icme.mean()
    return g.round(2), c["icme"].mean()

# ------------------------------------------------------------------ sensitivity sweep
def sweep(res, d, truth=None, rc=None):
    rows = []
    for thr in [3.0, 3.5, 4.0, 5.0]:
        rows.append(("Stat z>%.1f" % thr, statistical_detector(d, thr)["stat_flag"]))
    sc = res["if_score"]
    for cont in [0.01, 0.02, 0.03, 0.05, 0.08, 0.10]:
        rows.append(("IF cont=%.2f" % cont, (sc >= sc.quantile(1 - cont)).fillna(False)))
    out = []
    for name, f in rows:
        cat = build_catalogue(d, f, name)
        hr, ns = storm_hit_rate(d, f)
        ep, nep = episode_precision(d, cat)
        r = dict(setting=name, flagged_pct=100 * f.mean(), intervals=len(cat), episodes=nep,
                 storm_recall_48h=hr, geoeff_precision=interval_precision(cat), episode_precision=ep)
        if truth is not None: r.update({"base_" + k: v for k, v in prf(f, truth).items()})
        if rc is not None: r.update(rc_scores(d, f, rc))
        out.append(r)
    return pd.DataFrame(out).round(3)

# ------------------------------------------------------------------ main
if __name__ == "__main__":
    raw = load()
    d = preprocess(raw)
    d.to_csv(f"{OUT}/processed_solar_wind.csv")
    print(f"{len(d)} hourly rows  {d.index[0]} -> {d.index[-1]}  valid={d.valid.mean():.1%}")
    eda(raw, d)

    st = statistical_detector(d)
    ml = ml_detectors(d)
    res = pd.concat([d, st, ml], axis=1)
    res["consensus"] = st["stat_flag"] & ml["if_flag"]
    res.to_csv(f"{OUT}/flags.csv")

    base_f = glob.glob(f"{DATA}/baseline_catalogue*.csv")
    base = catalogue_mask(res.index, base_f[0])[0] if base_f else None
    rc_f = f"{DATA}/icme_catalogue_RC.csv"
    rc = load_rc(rc_f) if os.path.exists(rc_f) else None

    cats, summary = [], []
    for name, col in [("Statistical (rolling MAD z>4)", "stat_flag"), ("IsolationForest", "if_flag"),
                      ("LOF", "lof_flag"), ("Consensus (Stat & IF)", "consensus")]:
        f = res[col].fillna(False).astype(bool)
        cat = build_catalogue(res, f, name); cats.append(cat)
        hr, nst = storm_hit_rate(res, f)
        ep, nep = episode_precision(res, cat)
        row = dict(method=name, flagged_hours=int(f.sum()), flagged_pct=100 * f.mean(),
                   intervals=len(cat), episodes=nep, storm_recall_48h=hr, n_storms=nst,
                   geoeff_precision=interval_precision(cat), episode_precision=ep)
        if base is not None: row.update({"base_" + k: v for k, v in prf(f, base).items()})
        if rc is not None: row.update(rc_scores(res, f, rc))
        summary.append(row)
    summ = pd.DataFrame(summary).round(3)
    pd.concat(cats, ignore_index=True).to_csv(f"{OUT}/anomaly_catalogue.csv", index=False)
    summ.to_csv(f"{OUT}/method_comparison.csv", index=False)
    print("\n", summ.T.to_string())

    fl = {k: res[c].fillna(False).astype(bool) for k, c in
          [("Stat", "stat_flag"), ("IF", "if_flag"), ("LOF", "lof_flag")]}
    print("\nJaccard  Stat-IF %.3f | Stat-LOF %.3f | IF-LOF %.3f" % (
        jaccard(fl["Stat"], fl["IF"]), jaccard(fl["Stat"], fl["LOF"]), jaccard(fl["IF"], fl["LOF"])))

    if rc is not None:
        tv, ov = type_validation(cats[3], rc)
        tv.to_csv(f"{OUT}/type_validation.csv")
        print("\nType guesses vs Richardson & Cane (consensus intervals, overlap overall %.2f):\n" % ov, tv.to_string())

    sw = sweep(res, d, base, rc)
    sw.to_csv(f"{OUT}/sensitivity_sweep.csv", index=False)
    print("\nSensitivity sweep:\n", sw.T.to_string())

    cons = cats[3].sort_values("Dst_min").head(5)
    for i, r in enumerate(cons.itertuples()):
        plot_interval(res, r, f"{OUT}/event_{i+1}_{r.start:%Y%m%d}.png")
    print("\nTop consensus events:\n", cons[["start", "end", "duration_h", "Vmax", "Bz_min",
          "Dst_min", "storm_class", "type_guess"]].to_string(index=False))
