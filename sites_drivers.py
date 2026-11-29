"""
07_site_drivers.py  -  WHY do some trials, countries and sites handle cases more slowly?  (extension of RQ5)

Exploratory. It looks for patterns that go together with slowness; it cannot prove causes (phase, condition,
design, regulation are not in the data).

Parts
  T1  Trial table: one row per trial (Study) with adjusted speed, a cluster-robust 95% interval, structure and process signals.
  T2  Two trials side by side (default: the slowest and the fastest trial). Is the gap trial-wide or carried by a few countries/sites?
      How much of the raw gap is just case mix?  Which signals differ?
  T3  Layers of variation: project -> trial -> country -> site.
  T4  Drivers across sites: which signals go with a slow site, overall and WITHIN the same trial?

Needs (run the earlier scripts first):  kpi/cases_kpi.csv  (03_kpis.py)   model/*.csv  (02_build_model.py)
Optional: model/events.csv (users, owner changes, long waits), model/tasks.csv, model/tms.csv

Usage:
    python 07_site_drivers.py --dir .
    python 07_site_drivers.py --dir . --a P0004-T0001 --b P0008-T0001
    python 07_site_drivers.py --dir . --type Issue         # or ProtocolDeviation
"""
import argparse
import math
import sys
import textwrap
from pathlib import Path

import numpy as np
import pandas as pd

pd.set_option("display.width", 220, "display.max_columns", 40, "display.max_colwidth", 60)

LONG = 30
FDR = 0.05
C_SLOW, C_FAST, C_NEUTRAL, C_MAIN = "#2a78d6", "#1baf7a", "#898781", "#2a78d6"
INK, INK2, GRID, SURF = "#0b0b0b", "#52514e", "#e1e0d9", "#fcfcfb"


class Tee:
    def __init__(self, path):
        self.f = open(path, "w", encoding="utf-8")

    def write(self, s):
        sys.__stdout__.write(s)
        self.f.write(s)

    def flush(self):
        sys.__stdout__.flush()
        self.f.flush()


def h(t):
    print("\n" + "=" * 80 + f"\n{t}\n" + "=" * 80)


def norm(s):
    return s.fillna("").astype(str).str.lower().str.replace(r"[^a-z]", "", regex=True)


# ------------------------------------------------------------------ statistics helpers (same definitions as 05_sites_countries.py)
def pval(z):
    return np.array([math.erfc(abs(v) / math.sqrt(2)) if v == v else np.nan for v in np.asarray(z, float)])


def bh(p):
    p = np.asarray(p, float)
    q = np.full_like(p, np.nan)
    idx = np.where(~np.isnan(p))[0]
    if not len(idx):
        return q
    order = idx[np.argsort(p[idx])]
    r = p[order] * len(idx) / np.arange(1, len(idx) + 1)
    q[order] = np.minimum(np.minimum.accumulate(r[::-1])[::-1], 1)
    return q


def hier_expected(df, y, levels, min_n=30):
    exp = pd.Series(np.nan, index=df.index)
    for lv in levels:
        if lv:
            g = df.groupby(lv, dropna=False)[y]
            m, n = g.transform("mean"), g.transform("size")
        else:
            m, n = pd.Series(df[y].mean(), index=df.index), pd.Series(len(df), index=df.index)
        take = exp.isna() & (n >= min_n)
        exp[take] = m[take]
    return exp.fillna(df[y].mean())


def group_flags(df, group, min_n=30):
    """per group: n, mean residual m, naive FDR flag (as in 05)."""
    g = df.groupby(group)["RESID"].agg(n="size", m="mean")
    g = g[g["n"] >= min_n].copy()
    if g.empty:
        return g
    s = float(df["RESID"].std(ddof=1))
    g["p"] = pval(g["m"] / (s / np.sqrt(g["n"])))
    g["q"] = bh(g["p"].values)
    g["flag"] = np.where((g["q"] < FDR) & (g["m"] > 0), "slower", np.where((g["q"] < FDR) & (g["m"] < 0), "faster", ""))
    return g


def adj_r2(y, labels):
    lab = labels.fillna("(missing)").astype(str)
    grp = y.groupby(lab)
    n, k = len(y), grp.ngroups
    sst = float(((y - y.mean()) ** 2).sum())
    ssb = float((grp.size() * (grp.mean() - y.mean()) ** 2).sum())
    r2 = ssb / sst if sst > 0 else 0.0
    return max(0.0, 1 - (1 - r2) * (n - 1) / max(n - k, 1))


def cluster_boot(sub, rng, B=1500):
    """Mean residual of a trial with a 95% interval from resampling whole sites (cases at one site are correlated)."""
    cl = sub["StudySite"].fillna(sub["StudyCountry"]).fillna("none")
    g = sub.groupby(cl)["RESID"].agg(["sum", "size"])
    S, N = g["sum"].to_numpy(), g["size"].to_numpy()
    k = len(S)
    m = S.sum() / N.sum()
    if k < 3:
        return m, np.nan, np.nan, np.full(1, m), k
    idx = rng.integers(0, k, (B, k))
    draws = S[idx].sum(axis=1) / N[idx].sum(axis=1)
    return m, *np.percentile(draws, [2.5, 97.5]), draws, k


# ------------------------------------------------------------------ plotting helpers
def setup_plt():
    import matplotlib
    matplotlib.use("Agg")
    import matplotlib.pyplot as plt
    plt.rcParams.update({
        "figure.facecolor": SURF, "axes.facecolor": SURF, "savefig.facecolor": SURF,
        "text.color": INK, "axes.labelcolor": INK2, "xtick.color": INK2, "ytick.color": INK2,
        "axes.edgecolor": GRID, "axes.spines.top": False, "axes.spines.right": False,
        "axes.grid": True, "grid.color": GRID, "grid.linewidth": 0.8, "axes.axisbelow": True,
        "font.size": 10, "legend.frameon": False,
    })
    return plt


def heading(fig, title, sub=None, x=0.01):
    fig.text(x, 0.985, title, ha="left", va="top", fontsize=13.5, fontweight="bold", color=INK)
    if sub:
        fig.text(x, 0.985 - 0.058, "\n".join(textwrap.wrap(sub, 105)), ha="left", va="top", fontsize=9.5, color=INK2)


def save(plt, fig, out, name):
    for ext in ("png", "pdf"):
        fig.savefig(out / f"{name}.{ext}", dpi=200 if ext == "png" else None, bbox_inches="tight", pad_inches=0.25)
    plt.close(fig)
    print(f"  figure saved: {name}")


def ratio_axis(ax, lo, hi):
    from matplotlib.ticker import FuncFormatter
    ax.set_xscale("log")
    ticks = [t for t in (0.1, 0.2, 0.25, 0.33, 0.5, 0.7, 1, 1.5, 2, 3, 4, 6, 10) if lo * 0.95 <= t <= hi * 1.05]
    ax.set_xticks(ticks)
    ax.xaxis.set_major_formatter(FuncFormatter(lambda v, _: f"x{v:g}"))
    ax.xaxis.set_minor_formatter(FuncFormatter(lambda v, _: ""))
    ax.set_xlim(lo, hi)


def wrap(s, w=30):
    return "\n".join(textwrap.wrap(str(s), w)) or str(s)


# ------------------------------------------------------------------ data preparation
def load_cases(d, ctype):
    p = d / "kpi" / "cases_kpi.csv"
    if not p.exists():
        sys.exit("kpi/cases_kpi.csv not found - run 03_kpis.py first.")
    c = pd.read_csv(p, low_memory=False)
    if ctype != "both":
        c = c[c["CASE_TYPE"] == ctype]
    for col in ("Study", "StudyCountry", "StudySite"):
        c[col] = c[col].replace("", np.nan)
    c["Category"] = c["Category"].fillna("(none)")
    c["SEV_GROUP"] = c["SEV_GROUP"].fillna("other/unknown")
    c["PROJECT"] = c["Study"].str.split("-").str[0]
    c["REOPENED"] = (c["N_REOPEN"].fillna(0) > 0).astype(float) if "N_REOPEN" in c else np.nan
    c["CTMS"] = c["Category"].astype(str).str.endswith("__ctms").astype(float)
    c["MAJOR"] = (c["SEV_GROUP"] == "major").astype(float)
    c["ISPD"] = (c["CASE_TYPE"] == "ProtocolDeviation").astype(float)
    # registration lag, review returns, identification date from the model tables
    extra = []
    for f in ("cases_issue.csv", "cases_pd.csv"):
        pth = d / "model" / f
        if pth.exists():
            x = pd.read_csv(pth, low_memory=False)
            keep = [k for k in ("ID", "DateIdentified", "CreatedDate", "NoOfReviewCycles") if k in x.columns]
            extra.append(x[keep])
    if extra:
        e = pd.concat(extra, ignore_index=True).drop_duplicates("ID")
        for k in ("DateIdentified", "CreatedDate"):
            if k in e:
                e[k] = pd.to_datetime(e[k], format="mixed", errors="coerce")
        if {"DateIdentified", "CreatedDate"} <= set(e.columns):
            e["LAG"] = (e["CreatedDate"] - e["DateIdentified"]).dt.total_seconds() / 86400
            e.loc[e["LAG"] < 0, "LAG"] = np.nan
        if "DateIdentified" in e:
            e["IDENT_NUM"] = e["DateIdentified"].dt.year + e["DateIdentified"].dt.dayofyear / 366
        if "NoOfReviewCycles" in e:
            e["REVIEW_RET"] = np.where(pd.to_numeric(e["NoOfReviewCycles"], errors="coerce").notna(),
                                       (pd.to_numeric(e["NoOfReviewCycles"], errors="coerce") >= 2).astype(float), np.nan)
        c = c.merge(e.drop(columns=[k for k in ("DateIdentified", "CreatedDate", "NoOfReviewCycles") if k in e.columns]),
                    on="ID", how="left")
    return c


def event_features(d, ids, owner_regex):
    """per case: number of distinct users, number of owner-change events, any wait >= 30 d."""
    p = d / "model" / "events.csv"
    if not p.exists():
        print("  (model/events.csv not found - user, owner-change and long-wait signals skipped)")
        return None
    cols = ["CASE_ID", "USER", "ATTRIBUTE", "TIMESTAMP", "ROW_ORDER", "HAS_TASK", "HAS_TM", "CASE_IN_IMPD"]
    head = pd.read_csv(p, nrows=0).columns
    ev = pd.read_csv(p, usecols=[c for c in cols if c in head], low_memory=False)
    if "CASE_IN_IMPD" in ev:
        ev = ev[ev["CASE_IN_IMPD"]]
    ev = ev[ev["CASE_ID"].isin(ids)]
    ev["TIMESTAMP"] = pd.to_datetime(ev["TIMESTAMP"], format="mixed", errors="coerce")
    out = pd.DataFrame(index=pd.Index(ev["CASE_ID"].unique(), name="ID"))
    if "USER" in ev and ev["USER"].notna().any():
        out["NUSERS"] = ev.groupby("CASE_ID")["USER"].nunique()
    if "ATTRIBUTE" in ev and ev["ATTRIBUTE"].notna().any():
        out["NOWNER"] = norm(ev["ATTRIBUTE"]).str.contains(owner_regex, regex=True).groupby(ev["CASE_ID"]).sum()
    lc = ev
    if "HAS_TASK" in ev and "HAS_TM" in ev:
        lc = ev[~ev["HAS_TASK"] & ~ev["HAS_TM"]]
    lc = lc.sort_values(["CASE_ID", "TIMESTAMP"] + (["ROW_ORDER"] if "ROW_ORDER" in lc else []), kind="stable")
    wait = lc.groupby("CASE_ID")["TIMESTAMP"].diff().dt.total_seconds() / 86400
    out["LONGWAIT"] = (wait >= LONG).groupby(lc["CASE_ID"]).any().astype(float)
    return out


def task_medians(d, name, key):
    p = d / "model" / f"{name}.csv"
    if not p.exists():
        return None
    t = pd.read_csv(p, low_memory=False)
    if "CreatedDate" in t and "CompletionDate" in t:
        days = (pd.to_datetime(t["CompletionDate"], format="mixed", errors="coerce")
                - pd.to_datetime(t["CreatedDate"], format="mixed", errors="coerce")).dt.total_seconds() / 86400
    elif "DAYS_CREATED_TO_COMPLETED" in t:
        days = t["DAYS_CREATED_TO_COMPLETED"]
    else:
        return None
    col = {"StudySite": "Site", "Study": "Study"}[key]
    if col not in t:
        return None
    days = days.where(days >= 0)
    return days.groupby(t[col].replace("", np.nan)).median()


SIGNALS = [  # column, label, kind
    ("LAG", "Registration lag (days from identified to created)", "process"),
    ("REVIEW_RET", "Share of cases with 2+ review cycles", "process"),
    ("NUSERS", "Different users per case", "process"),
    ("NOWNER", "Owner-change events per case", "process"),
    ("TASK_MED", "Median days to finish a task", "process"),
    ("TM_MED", "Median days to finish a follow-up", "process"),
    ("CASES_LOG", "Case volume (log cases)", "context"),
    ("MAJOR", "Share of major-severity cases", "context"),
    ("ISPD", "Share of protocol deviations", "context"),
    ("CTMS", "Share of new-system (__ctms) categories", "context"),
    ("IDENT_NUM", "Typical identification date (later = more recent)", "context"),
    ("REOPENED", "Share of cases reopened", "outcome-like"),
    ("LONGWAIT", "Share of cases with a 30+ day wait", "outcome-like"),
]
LAB = {c: l for c, l, _ in SIGNALS}
KIND = {c: k for c, _, k in SIGNALS}


def entity_table(cs, key, tasks=None, tms=None):
    x = cs[cs[key].notna()]
    g = x.groupby(key)
    t = pd.DataFrame({"cases": g.size(), "resolved": g["RESID"].count(), "mean_resid": g["RESID"].mean(),
                      "median_days": g["DAYS_E2E"].median(),
                      "share_over_30d": g["DAYS_E2E"].apply(lambda s: (s.dropna() > LONG).mean() if s.notna().any() else np.nan)})
    for col in ("LAG", "REVIEW_RET", "NUSERS", "NOWNER", "LONGWAIT", "REOPENED", "MAJOR", "ISPD", "CTMS", "IDENT_NUM"):
        if col in x.columns and x[col].notna().any():
            t[col] = g[col].median() if col in ("LAG", "IDENT_NUM") else g[col].mean()
    t["CASES_LOG"] = np.log(t["cases"])
    if tasks is not None:
        t["TASK_MED"] = tasks.reindex(t.index)
    if tms is not None:
        t["TM_MED"] = tms.reindex(t.index)
    t["ratio"] = np.exp(t["mean_resid"])
    return t


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--dir", default=".")
    ap.add_argument("--type", choices=["both", "Issue", "ProtocolDeviation"], default="both")
    ap.add_argument("--a", default=None, help="first trial to compare (default: slowest trial)")
    ap.add_argument("--b", default=None, help="second trial to compare (default: fastest trial)")
    ap.add_argument("--min-trial", type=int, default=100)
    ap.add_argument("--min-site", type=int, default=30)
    ap.add_argument("--owner-regex", default="owner|assign", help="regex on normalised ATTRIBUTE for an owner change")
    ap.add_argument("--seed", type=int, default=7)
    ap.add_argument("--no-plots", action="store_true")
    a = ap.parse_args()
    d = Path(a.dir).expanduser()
    out = d / ("drivers" if a.type == "both" else f"drivers_{a.type}")
    out.mkdir(parents=True, exist_ok=True)
    sys.stdout = Tee(out / "drivers_report.txt")
    rng = np.random.default_rng(a.seed)
    plt = None if a.no_plots else setup_plt()

    cs = load_cases(d, a.type)
    ev = event_features(d, set(cs["ID"]), a.owner_regex)
    if ev is not None:
        cs = cs.merge(ev, left_on="ID", right_index=True, how="left")
    tasks, tms = task_medians(d, "tasks", "StudySite"), task_medians(d, "tms", "StudySite")
    tasks_t, tms_t = task_medians(d, "tasks", "Study"), task_medians(d, "tms", "Study")

    res = cs["DAYS_E2E"].notna() & (cs["DAYS_E2E"] >= 0)
    cs["LOGD"] = np.where(res, np.log1p(cs["DAYS_E2E"].clip(lower=0)), np.nan)
    r_ = cs[res].copy()
    mix = [["CASE_TYPE", "SEV_GROUP", "Category"], ["CASE_TYPE", "SEV_GROUP"], ["CASE_TYPE"], []]
    r_["EXP"] = hier_expected(r_, "LOGD", mix)
    r_["RESID"] = r_["LOGD"] - r_["EXP"]
    cs = cs.merge(r_[["ID", "EXP", "RESID"]], on="ID", how="left")
    print(f"cases {len(cs):,}; with a valid duration {int(res.sum()):,}; type filter: {a.type}; "
          f"projects {cs.PROJECT.nunique()}, trials {cs.Study.nunique()}, sites {cs.StudySite.nunique()}")
    have = [c for c, _, _ in SIGNALS if c in cs.columns or c in ("CASES_LOG", "TASK_MED", "TM_MED")]
    print("signals available:", ", ".join(c for c in have if c not in ("TASK_MED", "TM_MED") or (tasks is not None)))
    res_df = cs[cs["RESID"].notna()]

    # ============================================================ T1 trial table
    h(f"T1  Trial table (trials with {a.min_trial}+ valid cases)")
    tt = entity_table(cs, "Study", tasks_t, tms_t)
    sc = cs.dropna(subset=["Study"]).groupby("Study").agg(sites=("StudySite", "nunique"), countries=("StudyCountry", "nunique"))
    tt = tt.join(sc)
    tt = tt[tt["resolved"] >= a.min_trial].copy()
    cf = group_flags(res_df, "StudyCountry", 30)
    sf = group_flags(res_df, "StudySite", a.min_site)
    cf["Study"] = cf.index.str.split("-").str[:2].str.join("-")
    sf["Study"] = sf.index.str.split("-").str[:2].str.join("-")
    tt["countries_tested"] = cf.groupby("Study").size().reindex(tt.index).fillna(0).astype(int)
    tt["countries_slower_share"] = (cf["flag"].eq("slower").groupby(cf["Study"]).mean()).reindex(tt.index)
    tt["sites_tested"] = sf.groupby("Study").size().reindex(tt.index).fillna(0).astype(int)
    tt["sites_slower_share"] = (sf["flag"].eq("slower").groupby(sf["Study"]).mean()).reindex(tt.index)
    ci = {}
    for s_ in tt.index:
        m, lo, hi, _, k = cluster_boot(res_df[res_df["Study"] == s_], rng)
        ci[s_] = (np.exp(lo), np.exp(hi), k)
    tt["ci_lo"] = [ci[s][0] for s in tt.index]
    tt["ci_hi"] = [ci[s][1] for s in tt.index]
    tt["resampling_units"] = [ci[s][2] for s in tt.index]
    tt["flag"] = np.where(tt["ci_lo"] > 1, "slower", np.where(tt["ci_hi"] < 1, "faster", ""))
    tt = tt.sort_values("ratio", ascending=False)
    tt.round(3).to_csv(out / "t1_trials.csv")
    print(f"{len(tt)} trials; clearly slower {int((tt.flag == 'slower').sum())}, clearly faster {int((tt.flag == 'faster').sum())} "
          "(interval from resampling whole sites, so it is wider and more honest than the per-case interval in RQ5)")
    cols = ["cases", "sites", "countries", "ratio", "ci_lo", "ci_hi", "median_days", "countries_slower_share", "flag"]
    print("\nSlowest trials:\n" + tt[cols].head(10).round(2).to_string())
    print("\nFastest trials:\n" + tt[cols].tail(8).round(2).to_string())

    # ============================================================ T2 two trials
    h("T2  Two trials side by side")
    ta = a.a or (tt[tt["sites_tested"] >= 3].index[0] if (tt["sites_tested"] >= 3).any() else tt.index[0])
    tb = a.b or (tt[tt["sites_tested"] >= 3].index[-1] if (tt["sites_tested"] >= 3).any() else tt.index[-1])
    pair = {}
    for lab, s_ in (("A", ta), ("B", tb)):
        sub = res_df[res_df["Study"] == s_]
        if sub.empty:
            print(f"trial {s_} has no valid cases - choose another with --a / --b")
            continue
        pair[lab] = (s_, sub)
    if len(pair) == 2:
        (na, sa), (nb, sb) = pair["A"], pair["B"]
        ma, loa, hia, da, ka = cluster_boot(sa, rng)
        mb, lob, hib, db, kb = cluster_boot(sb, rng)
        gap = da[: min(len(da), len(db))] - db[: min(len(da), len(db))]
        gap_lo, gap_hi = np.percentile(gap, [2.5, 97.5]) if len(gap) > 5 else (np.nan, np.nan)
        print(f"A = {na}   B = {nb}")
        print(f"Adjusted ratio (vs comparable cases anywhere): A x{np.exp(ma):.2f} [{np.exp(loa):.2f}, {np.exp(hia):.2f}]"
              f"   B x{np.exp(mb):.2f} [{np.exp(lob):.2f}, {np.exp(hib):.2f}]")
        print(f"A is x{np.exp(ma - mb):.2f} as slow as B after case-mix adjustment (95% interval {np.exp(gap_lo):.2f}-{np.exp(gap_hi):.2f}).")
        raw_gap = sa["LOGD"].mean() - sb["LOGD"].mean()
        mix_gap = sa["EXP"].mean() - sb["EXP"].mean()
        print(f"Raw gap in typical duration x{np.exp(raw_gap):.2f}; of this, case mix accounts for x{np.exp(mix_gap):.2f} "
              f"and the remaining x{np.exp(raw_gap - mix_gap):.2f} is speed that mix does not explain "
              f"({(1 - mix_gap / raw_gap):.0%} of the log gap)." if raw_gap != 0 else "")
        rows = []
        for lab, s_, sub in (("A", na, sa), ("B", nb, sb)):
            r = tt.loc[s_] if s_ in tt.index else entity_table(cs, "Study", tasks_t, tms_t).loc[s_]
            row = {"trial": s_, "cases": int(r["cases"]), "sites": int(r.get("sites", np.nan)) if not pd.isna(r.get("sites", np.nan)) else np.nan,
                   "countries": r.get("countries", np.nan), "median_days": r["median_days"], "share_over_30d": r["share_over_30d"]}
            for c, _, _ in SIGNALS:
                if c in r.index:
                    row[c] = r[c]
            rows.append(row)
        cmp_ = pd.DataFrame(rows).set_index("trial").T
        cmp_["difference_A_minus_B"] = pd.to_numeric(cmp_.iloc[:, 0], errors="coerce") - pd.to_numeric(cmp_.iloc[:, 1], errors="coerce")
        cmp_.index = [LAB.get(i, i) for i in cmp_.index]
        print("\nSignals:\n" + cmp_.round(2).to_string())
        cmp_.round(3).to_csv(out / "t2_two_trials.csv")

        print("\nTrial-wide or concentrated?")
        conc = []
        for lab, s_, sub in (("A", na, sa), ("B", nb, sb)):
            cg = sub.groupby(sub["StudyCountry"].fillna("(no country)"))["RESID"].agg(["size", "sum", "mean"])
            direction = 1 if sub["RESID"].mean() >= 0 else -1
            contrib = (cg["sum"] * direction).sort_values(ascending=False)
            drop = contrib.index[:3]
            rest = sub[~sub["StudyCountry"].fillna("(no country)").isin(drop)]
            r_rest = float(np.exp(rest["RESID"].mean())) if len(rest) >= 30 else np.nan
            same_dir = float(((cg["mean"] * direction) > 0).mean())
            conc.append({"trial": s_, "countries": len(cg), "share_of_countries_in_trial_direction": round(same_dir, 2),
                         "ratio_all": round(float(np.exp(sub["RESID"].mean())), 2),
                         "ratio_without_its_3_most_extreme_countries": round(r_rest, 2) if r_rest == r_rest else np.nan})
            eff_left = (max(0.0, math.log(r_rest) / sub["RESID"].mean())
                        if r_rest == r_rest and sub["RESID"].mean() != 0 else float("nan"))
            print(f"  {s_}: {same_dir:.0%} of its {len(cg)} countries lean the same way; ratio x{np.exp(sub['RESID'].mean()):.2f} "
                  f"-> x{r_rest:.2f} after removing its 3 most extreme countries ({eff_left:.0%} of the effect remains).")
            ctab = cg.sort_values("mean", ascending=(direction < 0)).head(6).copy()
            ctab["ratio"] = np.exp(ctab["mean"])
            print(ctab[["size", "ratio"]].round(2).rename(columns={"size": "cases"}).to_string())
        pd.DataFrame(conc).to_csv(out / "t2_concentration.csv", index=False)
        print("Reading: if most of the effect remains after removing the most extreme countries, it is trial-wide "
              "(protocol, team, product); if it collapses towards 1, a few countries carry it. Removing the extremes always "
              "shrinks the number somewhat (even pure noise does), so compare the two trials with each other and read ~50% or more "
              "remaining as 'broad'.")

        if plt is not None:
            fig, ax = plt.subplots(figsize=(9.6, 4.8))
            gl = sf.copy()
            for i, (s_, sub) in enumerate([(nb, sb), (na, sa)]):
                site_m = sub.dropna(subset=["StudySite"]).groupby("StudySite")["RESID"].agg(["mean", "size"])
                site_m = site_m[site_m["size"] >= 10]
                if len(site_m):
                    jit = rng.uniform(-0.22, 0.22, len(site_m))
                    ax.scatter(np.exp(site_m["mean"]), i + jit, s=np.clip(site_m["size"], 10, 300) / 3 + 12, color=C_SLOW,
                               alpha=0.55, edgecolor=SURF, linewidth=0.6, zorder=2)
                mm, lo, hi, _, _ = cluster_boot(sub, rng)
                ax.hlines(i, np.exp(lo) if lo == lo else np.exp(mm), np.exp(hi) if hi == hi else np.exp(mm), color=INK, lw=2.5, zorder=3)
                ax.scatter([np.exp(mm)], [i], marker="D", s=70, color=INK, zorder=4)
            ax.axvline(1, color=INK2, lw=1, ls="--")
            ax.set_yticks([0, 1])
            ax.set_yticklabels([f"{nb}\n(x{np.exp(mb):.2f})", f"{na}\n(x{np.exp(ma):.2f})"])
            ax.set_ylim(-0.6, 1.6)
            allr = np.exp(np.concatenate([sa["RESID"].groupby(sa["StudySite"]).mean().to_numpy(),
                                          sb["RESID"].groupby(sb["StudySite"]).mean().to_numpy()]))
            lo_, hi_ = max(0.1, min(allr.min() * 0.8, 0.5)), min(12, max(allr.max() * 1.25, 2.5))
            ratio_axis(ax, lo_, hi_)
            ax.set_xlabel("Site speed vs comparable cases anywhere (x1 = normal; dots = sites, bigger = more cases)")
            ax.grid(axis="y", visible=False)
            fig.subplots_adjust(left=0.2, right=0.97, top=0.76, bottom=0.17)
            heading(fig, f"{na} vs {nb}: the gap is x{np.exp(ma - mb):.1f} after case-mix adjustment",
                    "Black diamond and line = trial average with a 95% interval (resampling sites). Dots = individual sites. "
                    "If the dots of one trial sit mostly on one side of x1, the effect is trial-wide.")
            save(plt, fig, out, "fig_l_two_trials")

    if plt is not None and len(tt):
        show = tt if len(tt) <= 36 else pd.concat([tt.head(18), tt.tail(12)])
        show = show.iloc[::-1]
        fig, ax = plt.subplots(figsize=(9.4, 0.3 * len(show) + 3.0))
        y = np.arange(len(show))
        for yy, (s_, r) in zip(y, show.iterrows()):
            col = C_SLOW if r["flag"] == "slower" else C_FAST if r["flag"] == "faster" else C_NEUTRAL
            ax.hlines(yy, r["ci_lo"], r["ci_hi"], color=col, lw=2)
            ax.scatter([r["ratio"]], [yy], s=46, color=col if r["flag"] else SURF, edgecolor=col, linewidth=2, zorder=3)
        ax.axvline(1, color=INK2, lw=1, ls="--")
        ax.set_yticks(y)
        ax.set_yticklabels([f"{s_}  (n={int(r['cases']):,})" for s_, r in show.iterrows()], fontsize=8.5)
        ratio_axis(ax, max(0.1, float(show["ci_lo"].min()) * 0.85), min(12, float(show["ci_hi"].max()) * 1.2))
        ax.set_xlabel("Trial speed vs comparable cases anywhere (x1 = normal), 95% interval from resampling sites")
        ax.grid(axis="y", visible=False)
        ns, nf = int((tt.flag == "slower").sum()), int((tt.flag == "faster").sum())
        fig.subplots_adjust(left=0.3, right=0.97, top=1 - 1.25 / (0.3 * len(show) + 3.0), bottom=0.9 / (0.3 * len(show) + 3.0))
        heading(fig, f"{ns} of {len(tt)} trials are clearly slower and {nf} clearly faster than comparable cases",
                "Blue = clearly slower, green = clearly faster, hollow grey = not clearly different. "
                + ("Showing the 18 slowest and 12 fastest." if len(tt) > 36 else "All trials with enough cases."))
        save(plt, fig, out, "fig_m_trials")

    # ============================================================ T3 layers
    h("T3  Layers of variation: project -> trial -> country -> site (share of variation in log duration)")
    y = res_df["LOGD"]
    mixkey = res_df["CASE_TYPE"] + "|" + res_df["SEV_GROUP"] + "|" + res_df["Category"]
    a0 = adj_r2(y, mixkey)
    r = res_df["RESID"]
    ckey = res_df["StudyCountry"].fillna(res_df["Study"].fillna("-") + "|no-country")
    skey = res_df["StudySite"].fillna(ckey + "|no-site")
    ap_, at_, ac_, as_ = (adj_r2(r, res_df["PROJECT"]), adj_r2(r, res_df["Study"]), adj_r2(r, ckey), adj_r2(r, skey))
    rest = 1 - a0
    layers = [("Case mix (type, severity, category)", a0), ("Project (given case mix)", rest * ap_),
              ("Trial within project", rest * max(at_ - ap_, 0)), ("Country within trial", rest * max(ac_ - at_, 0)),
              ("Site within country", rest * max(as_ - ac_, 0))]
    layers.append(("Not explained (differences between cases)", max(0.0, 1 - sum(v for _, v in layers))))
    lay = pd.DataFrame(layers, columns=["layer", "share"])
    for _, rw in lay.iterrows():
        print(f"  {rw['layer']:<44} {rw['share']:6.1%}")
    lay.round(4).to_csv(out / "t3_layers.csv", index=False)
    print("Reading: 'Project' is the closest thing to a product proxy in the data. A big project share and a small trial share "
          "suggests product-level differences; the reverse points to protocol or trial-team differences.")
    if plt is not None:
        fig, ax = plt.subplots(figsize=(9.2, 4.6))
        yy = np.arange(len(lay))[::-1]
        cols = [C_NEUTRAL if "Not explained" in l else C_MAIN for l in lay["layer"]]
        ax.barh(yy, lay["share"], color=cols, height=0.62)
        for y_, v in zip(yy, lay["share"]):
            ax.text(v, y_, f" {v:.1%}", va="center", fontsize=9, color=INK2)
        ax.set_yticks(yy)
        ax.set_yticklabels([wrap(l, 36) for l in lay["layer"]], fontsize=9)
        ax.xaxis.set_major_formatter(lambda v, _: f"{v:.0%}")
        ax.set_xlim(0, lay["share"].max() * 1.18)
        ax.grid(axis="y", visible=False)
        loc = lay["share"].iloc[1:5].sum()
        fig.subplots_adjust(left=0.36, right=0.97, top=0.8, bottom=0.12)
        heading(fig, f"Project, trial, country and site together explain about {loc:.0%} of the variation",
                "Each bar counts only what that level adds on top of the ones above it. Grey = differences between individual cases.")
        save(plt, fig, out, "fig_n_layers")

    # ============================================================ T4 drivers
    h(f"T4  Which signals go with a slow site? (sites with {a.min_site}+ valid cases)")
    st = entity_table(cs, "StudySite", tasks, tms)
    st = st[st["resolved"] >= a.min_site].copy()
    st["Study"] = st.index.to_series().str.split("-").str[:2].str.join("-")
    st["PROJECT"] = st["Study"].str.split("-").str[0]
    st.round(3).to_csv(out / "t4_site_table.csv")
    print(f"{len(st)} sites. 'effect' = site's mean log-residual (positive = slower than comparable cases).")
    st["effect"] = st["mean_resid"]
    cand = [c for c, _, _ in SIGNALS if c in st.columns and st[c].notna().mean() >= 0.6 and st[c].nunique() > 2]
    tr_sites = st.groupby("Study")["effect"].transform("size")
    rows = []
    for c in cand:
        x = st[["effect", c, "Study"]].dropna()
        if len(x) < 15:
            continue
        r_all = x["effect"].corr(x[c], method="spearman")
        n_all = len(x)
        z_all = math.atanh(max(min(r_all, 0.999), -0.999)) * math.sqrt(max(n_all - 3, 1))
        w = x[x.groupby("Study")["effect"].transform("size") >= 3].copy()
        if len(w) >= 15:
            e_w = w["effect"] - w.groupby("Study")["effect"].transform("mean")
            c_w = w[c] - w.groupby("Study")[c].transform("mean")
            r_w = e_w.corr(c_w, method="spearman")
            n_w = len(w)
            z_w = math.atanh(max(min(r_w, 0.999), -0.999)) * math.sqrt(max(n_w - 3, 1))
        else:
            r_w, n_w, z_w = np.nan, len(w), np.nan
        rows.append({"signal": c, "label": LAB[c], "kind": KIND[c], "r_all_sites": r_all, "n_all": n_all, "p_all": pval([z_all])[0],
                     "r_within_trial": r_w, "n_within": n_w, "p_within": pval([z_w])[0] if z_w == z_w else np.nan})
    dr = pd.DataFrame(rows)
    if len(dr):
        dr["q_within"] = bh(dr["p_within"].values)
        dr = dr.sort_values("r_within_trial", key=lambda s: s.abs(), ascending=False)
        dr.round(3).to_csv(out / "t4_driver_correlations.csv", index=False)
        print("Spearman correlation between a site's speed effect and each signal. 'within trial' compares sites of the SAME trial, "
              "so protocol and product are held constant.")
        print(dr[["label", "kind", "r_all_sites", "r_within_trial", "n_within", "q_within"]].round(3).to_string(index=False))
        print("Kinds: 'process' = may help explain slowness; 'context' = what kind of site/cases; 'outcome-like' = measures "
              "much the same thing as slowness (long waits and reopenings come WITH long durations), so it confirms, not explains.")
    else:
        print("Not enough signal data to correlate.")

    # multivariable on process + context signals, within trial
    use = [c for c in dr["signal"] if KIND[c] in ("process", "context")] if len(dr) else []
    use = [c for c in use if c not in ("CASES_LOG",) or True]
    mm = st[["effect", "Study"] + use].dropna() if use else pd.DataFrame()
    if len(mm) >= 30 and len(use) >= 1:
        mm = mm[mm.groupby("Study")["effect"].transform("size") >= 3]
        yv = (mm["effect"] - mm.groupby("Study")["effect"].transform("mean")).to_numpy()
        X = np.column_stack([((mm[c] - mm.groupby("Study")[c].transform("mean")) / (mm[c].std() or 1)).to_numpy() for c in use])
        wts = np.sqrt(np.minimum(st.loc[mm.index, "resolved"].to_numpy(), 200))
        Xw, yw = X * wts[:, None], yv * wts
        beta, *_ = np.linalg.lstsq(Xw, yw, rcond=None)
        fit = Xw @ beta
        r2 = 1 - ((yw - fit) ** 2).sum() / max(((yw - yw.mean()) ** 2).sum(), 1e-9)
        n_, k_ = len(yw), len(use)
        r2a = 1 - (1 - r2) * (n_ - 1) / max(n_ - k_ - 1, 1)
        sig2 = ((yw - fit) ** 2).sum() / max(n_ - k_ - 1, 1)
        try:
            se = np.sqrt(np.diag(np.linalg.inv(Xw.T @ Xw)) * sig2)
        except np.linalg.LinAlgError:
            se = np.full(k_, np.nan)
        co = pd.DataFrame({"signal": [LAB[c] for c in use], "effect_per_SD_log": beta, "ratio_per_SD": np.exp(beta), "t": beta / se})
        co = co.reindex(co["t"].abs().sort_values(ascending=False).index)
        print(f"\nCombined model, within trial (process + context signals, {n_} sites, {len(set(mm['Study']))} trials): "
              f"share of the site-to-site spread explained (adjusted R2) = {max(r2a, 0):.1%}")
        print(co.round(3).to_string(index=False))
        co.round(4).to_csv(out / "t4_combined_model.csv", index=False)
        print("Cautions: coefficients are associations; t-values ignore that sites in one country are related, so treat |t|<3 as noise. "
              "Signals that move together (e.g. registration lag and owner changes) share the credit arbitrarily, so read the group, "
              "not the single winner. 'Different users per case' partly just reflects how many events a case has. "
              "Whatever is not explained is what the data cannot see (regulation, complexity, phase, product, local practice).")

    if plt is not None and len(dr):
        sh = dr.iloc[::-1].reset_index(drop=True)
        fig, ax = plt.subplots(figsize=(9.6, 0.5 * len(sh) + 3.2))
        yy = np.arange(len(sh))
        ax.hlines(yy, sh["r_all_sites"].fillna(0), sh["r_within_trial"].fillna(0), color=GRID, lw=2, zorder=1)
        ax.scatter(sh["r_all_sites"], yy, s=60, facecolor=SURF, edgecolor=C_MAIN, linewidth=2, zorder=3, label="All sites together")
        ax.scatter(sh["r_within_trial"], yy, s=60, color=C_MAIN, zorder=4, label="Within the same trial")
        ax.axvline(0, color=INK2, lw=1)
        ax.set_yticks(yy)
        ax.set_yticklabels([wrap(f"{l}  [{k}]", 40) for l, k in zip(sh["label"], sh["kind"])], fontsize=8.5)
        ax.set_xlabel("Rank correlation with site slowness (positive = sites with more of this signal are slower)")
        lim = max(0.3, float(np.nanmax(np.abs(sh[["r_all_sites", "r_within_trial"]].to_numpy()))) * 1.15)
        ax.set_xlim(-lim, lim)
        ax.grid(axis="y", visible=False)
        ax.legend(loc="upper center", bbox_to_anchor=(0.5, -0.12), ncol=2, fontsize=9.5)
        fig_h = 0.5 * len(sh) + 3.2
        proc = dr[dr["kind"] == "process"]
        top = proc.iloc[0] if len(proc) else dr.iloc[0]
        fig.subplots_adjust(left=0.42, right=0.97, top=1 - 1.3 / fig_h, bottom=1.2 / fig_h)
        heading(fig, f"Among process signals, slow sites go with {top['label'].split(' (')[0].lower()} "
                     f"(r = {top['r_within_trial']:+.2f} within trial)",
                "Rank correlation between a site's speed effect and each signal. Filled = compared inside the same trial; hollow = all "
                "sites together. Tags: process = possible explanation; context = kind of site; outcome-like = confirms, does not explain.")
        save(plt, fig, out, "fig_o_drivers")

    print(f"\nDone. Files in {out}")


if __name__ == "__main__":
    main()