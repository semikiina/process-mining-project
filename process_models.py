"""
09_process_models.py  -  Readable Petri nets: reduce noise, compare Inductive and Heuristics Miner

Why the first net was unreadable: it mixed the Issue and Protocol-Deviation lifecycles with task, monitoring-item and
attribute-change events, and used a very low noise threshold (0.02), so almost every rare path was drawn.
This script cleans the log in four documented steps and then sweeps the noise threshold so you can choose with numbers.

Cleaning steps (all reported):
  1. lifecycle events only - task and follow-up events are other objects (dropped unless --include-tasks)
  2. optional --drop-regex  - remove attribute-change events (e.g. "change|other|correction"), or
     --merge-regex           - merge them into ONE activity "Attribute change" (keeps the fact that something changed)
     This is usually the biggest lever: attribute changes occur anywhere in the case and create loops and silent steps.
  3. activity coverage filter - keep activities that occur in at least X% of the cases (--coverage)
  4. collapse immediate repeats (A, A -> A)            (--keep-repeats to switch off)
Then: Inductive Miner infrequent (IMf) over a grid of noise thresholds x coverage values, with
size (visible/silent transitions, places, arcs), fitness, precision and F-score on the cleaned log.
Optionally the Heuristics Miner on the chosen cleaning for the algorithm comparison (--heuristics).

Usage (from the project folder that holds model/events.csv):
    python 09_process_models.py --dir .                               # Issues and PDs separately, default grid
    python 09_process_models.py --dir . --type ProtocolDeviation --heuristics
    python 09_process_models.py --dir . --pick 0.05 0.3               # force coverage 5%, noise 0.3
    python 09_process_models.py --dir . --drop-regex "change|other"   # remove attribute-change events first
Output: process_models/<type>/  (activity_coverage.csv, sweep.csv, report, net_*.png / .pnml)
"""
import argparse
import re
import sys
import warnings
from pathlib import Path

import numpy as np
import pandas as pd

warnings.filterwarnings("ignore")
pd.set_option("display.width", 220, "display.max_columns", 30, "display.max_colwidth", 60)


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


def load_events(d, include_tasks):
    p = d / "model" / "events.csv"
    if not p.exists():
        sys.exit("model/events.csv not found - run 02_build_model.py first.")
    head = pd.read_csv(p, nrows=0).columns
    cols = [c for c in ("CASE_ID", "CASE_TYPE", "ACTIVITY", "TIMESTAMP", "ROW_ORDER", "HAS_TASK", "HAS_TM", "CASE_IN_IMPD") if c in head]
    ev = pd.read_csv(p, usecols=cols, low_memory=False)
    ev["TIMESTAMP"] = pd.to_datetime(ev["TIMESTAMP"], format="mixed", errors="coerce")
    n0 = len(ev)
    if "CASE_IN_IMPD" in ev:
        ev = ev[ev["CASE_IN_IMPD"]]
    ev = ev.dropna(subset=["TIMESTAMP", "ACTIVITY", "CASE_ID"])
    print(f"events read {n0:,}; on cases in IM_PD with a timestamp and activity: {len(ev):,}")
    if not include_tasks and "HAS_TASK" in ev and "HAS_TM" in ev:
        k = len(ev)
        ev = ev[~ev["HAS_TASK"] & ~ev["HAS_TM"]]
        print(f"step 1: task and follow-up events removed: {k - len(ev):,}  -> {len(ev):,} lifecycle events")
    return ev


def clean(ev, drop_regex, merge_regex, coverage, keep_repeats):
    """returns a DataFrame in PM4Py column names with strictly ordered timestamps, plus a small step log."""
    steps = {}
    x = ev
    if drop_regex:
        k = len(x)
        x = x[~norm(x["ACTIVITY"]).str.contains(drop_regex, regex=True)]
        steps["dropped by --drop-regex"] = k - len(x)
    if merge_regex:
        m = norm(x["ACTIVITY"]).str.contains(merge_regex, regex=True)
        steps["merged into 'Attribute change' by --merge-regex"] = int(m.sum())
        x = x.assign(ACTIVITY=np.where(m, "Attribute change", x["ACTIVITY"]))
    n_cases = x["CASE_ID"].nunique()
    if coverage > 0:
        cov = x.groupby("ACTIVITY")["CASE_ID"].nunique() / n_cases
        keep = cov[cov >= coverage].index
        steps["events dropped (activity in < %.0f%% of cases)" % (coverage * 100)] = int((~x["ACTIVITY"].isin(keep)).sum())
        steps["activities dropped"] = int((cov < coverage).sum())
        x = x[x["ACTIVITY"].isin(keep)]
    x = x.sort_values(["CASE_ID", "TIMESTAMP"] + (["ROW_ORDER"] if "ROW_ORDER" in x else []), kind="stable")
    if not keep_repeats:
        k = len(x)
        same = (x["ACTIVITY"] == x.groupby("CASE_ID")["ACTIVITY"].shift())
        x = x[~same]
        steps["immediate repeats collapsed"] = k - len(x)
    # make the order unambiguous for PM4Py: add 1 microsecond per position within each case (order unchanged)
    x = x.assign(**{"time:timestamp": x["TIMESTAMP"] + pd.to_timedelta(x.groupby("CASE_ID").cumcount(), unit="us")})
    x = x.rename(columns={"CASE_ID": "case:concept:name", "ACTIVITY": "concept:name"})[
        ["case:concept:name", "concept:name", "time:timestamp"]]
    return x, steps


def say(msg):
    import time
    print(f"[{time.strftime('%H:%M:%S')}] {msg}", flush=True)


def size_of(net):
    vis = sum(1 for t in net.transitions if t.label)
    return {"visible": vis, "silent": len(net.transitions) - vis, "places": len(net.places), "arcs": len(net.arcs)}


def evaluate(pm4py, log, net, im, fm, precision=True):
    fit = pm4py.fitness_token_based_replay(log, net, im, fm)
    prec = pm4py.precision_token_based_replay(log, net, im, fm) if precision else np.nan
    f = fit["log_fitness"]
    return {"fitness": f, "pct_fitting_traces": fit["perc_fit_traces"] / 100 if fit["perc_fit_traces"] > 1 else fit["perc_fit_traces"],
            "precision": prec, "f_score": 2 * f * prec / (f + prec) if (f + prec) > 0 else np.nan}


def soundness(pm4py, net, im, fm):
    try:
        wf = pm4py.analysis.check_is_workflow_net(net)
    except Exception:
        wf = None
    try:
        r = pm4py.check_soundness(net, im, fm)
        sound = r[0] if isinstance(r, tuple) else r
    except Exception as e:  # noqa: BLE001
        sound = f"not computed ({type(e).__name__})"
    return wf, sound


def export(pm4py, net, im, fm, out, name, title=None):
    try:
        pm4py.write_pnml(net, im, fm, str(out / f"{name}.pnml"))
    except Exception as e:  # noqa: BLE001
        print(f"  (PNML export failed: {e})")
    try:
        pm4py.save_vis_petri_net(net, im, fm, str(out / f"{name}.png"))
        print(f"  saved {name}.png and {name}.pnml")
    except Exception as e:  # noqa: BLE001
        print(f"  saved {name}.pnml; PNG needs Graphviz ('dot') installed ({type(e).__name__}) - open the .pnml in ProM/Celonis/PM4Py")


def run_type(pm4py, ev, ctype, a, out_root):
    out = out_root / (ctype if ctype != "both" else "both")
    out.mkdir(parents=True, exist_ok=True)
    sys.stdout = Tee(out / "process_models_report.txt")
    h(f"Process models - {ctype}")
    e = ev if ctype == "both" else ev[ev["CASE_TYPE"] == ctype]
    n_cases = e["CASE_ID"].nunique()
    print(f"cases {n_cases:,}; events {len(e):,}; distinct activities {e['ACTIVITY'].nunique()}", flush=True)
    cov = (e.groupby("ACTIVITY")["CASE_ID"].nunique() / n_cases).sort_values(ascending=False).rename("share_of_cases").to_frame()
    cov["events"] = e.groupby("ACTIVITY").size().reindex(cov.index)
    cov.round(4).to_csv(out / "activity_coverage.csv")
    print("\nActivities by share of cases that contain them (use this list to choose --coverage / --drop-regex):")
    print(cov.round(3).head(40).to_string())
    if len(cov) > 40:
        print(f"... {len(cov) - 40} more in activity_coverage.csv")

    if a.sample and n_cases > a.sample:
        keep_ids = np.random.default_rng(a.seed).choice(e["CASE_ID"].unique(), a.sample, replace=False)
        e = e[e["CASE_ID"].isin(set(keep_ids))]
        print(f"\nRandom sample of {a.sample:,} of {n_cases:,} cases used for discovery and evaluation (--sample 0 = all cases). "
              "The activity table above uses all cases.", flush=True)

    # ---------------- sweep
    h("Inductive Miner (infrequent) sweep: coverage x noise threshold")
    rows, cache = [], {}
    for c in a.coverage:
        log, steps = clean(e, a.drop_regex, a.merge_regex, c, a.keep_repeats)
        cache[c] = log
        print(f"\ncoverage >= {c:.0%}: " + "; ".join(f"{k}: {v:,}" for k, v in steps.items())
              + f" -> {log['case:concept:name'].nunique():,} cases, {len(log):,} events, {log['concept:name'].nunique()} activities",
              flush=True)
        nvar = log.groupby("case:concept:name")["concept:name"].agg(tuple).nunique()
        print(f"  distinct paths (variants): {nvar:,}" + ("   <-- very many: attribute-change events are probably still in the log; "
              "use --merge-regex or --drop-regex" if nvar > 3000 else ""), flush=True)
        for nz in a.noise:
            say(f"coverage {c:.0%}, noise {nz:g}: discovering ...")
            net, im, fm = pm4py.discover_petri_net_inductive(log, noise_threshold=nz)
            r = {"algorithm": "IMf", "coverage": c, "parameter": nz, "activities": log["concept:name"].nunique(), **size_of(net)}
            say(f"  net has {r['visible']} activity transitions, {r['arcs']} arcs; replaying ...")
            r.update(evaluate(pm4py, log, net, im, fm, precision=not a.no_precision))
            say(f"  fitness {r['fitness']:.3f}, precision {r['precision']:.3f}")
            rows.append(r)
            if a.save_all:
                export(pm4py, net, im, fm, out, f"net_IMf_cov{c:g}_noise{nz:g}")
    sw = pd.DataFrame(rows)
    show = sw.copy()
    for col in ("fitness", "precision", "f_score", "pct_fitting_traces"):
        show[col] = show[col].round(3)
    print("\n" + show.to_string(index=False))

    # ---------------- pick
    if a.pick:
        pc, pn = a.pick
        sel = sw[(np.isclose(sw["coverage"], pc)) & (np.isclose(sw["parameter"], pn))]
        if sel.empty:
            sys.exit("--pick values must be in the grids given by --coverage and --noise")
        best = sel.iloc[0]
        why = "chosen with --pick"
    else:
        ok = sw[(sw["arcs"] <= a.max_arcs) & (sw["fitness"] >= a.min_fitness)]
        if ok.empty:
            ok = sw[sw["arcs"] <= a.max_arcs]
        pool = ok if len(ok) else sw
        best = pool.sort_values(["f_score", "arcs"], ascending=[False, True]).iloc[0] if len(ok) else sw.sort_values("arcs").iloc[0]
        why = (f"highest F-score among models with <= {a.max_arcs} arcs and fitness >= {a.min_fitness}" if len(ok)
               else "no model met the limits; smallest model shown - loosen --max-arcs or --min-fitness")
    h("Chosen Inductive model")
    print(f"coverage {best['coverage']:.0%}, noise {best['parameter']:g}  ({why})")
    print(f"size: {int(best['visible'])} activity transitions, {int(best['silent'])} silent, {int(best['places'])} places, {int(best['arcs'])} arcs; "
          f"fitness {best['fitness']:.3f}, precision {best['precision']:.3f}, F {best['f_score']:.3f}")
    log = cache[best["coverage"]]
    net, im, fm = pm4py.discover_petri_net_inductive(log, noise_threshold=float(best["parameter"]))
    wf, sound = soundness(pm4py, net, im, fm)
    print(f"workflow net: {wf};  sound (implies deadlock-free, bounded, option to complete): {sound}")
    export(pm4py, net, im, fm, out, f"net_IMf_chosen_cov{best['coverage']:g}_noise{best['parameter']:g}")
    print("Reading: fitness = how much of the cleaned log the model can replay; precision = how little extra behaviour it allows. "
          "Raising the noise threshold removes rare paths (simpler, usually higher precision, lower fitness). "
          "Fitness and precision are measured on the cleaned log, so they say how well the model describes what you kept, not the dropped events.")

    # ---------------- heuristics miner comparison
    if a.heuristics:
        h("Algorithm comparison on the same cleaned log: Inductive vs Heuristics Miner")
        hrows = []
        for dt in a.dependency:
            say(f"Heuristics Miner, dependency threshold {dt:g} ...")
            hn, hi, hf = pm4py.discover_petri_net_heuristics(log, dependency_threshold=dt)
            r = {"algorithm": "Heuristics", "coverage": best["coverage"], "parameter": dt, "activities": log["concept:name"].nunique(),
                 **size_of(hn)}
            r.update(evaluate(pm4py, log, hn, hi, hf, precision=not a.no_precision))
            wfh, sh = soundness(pm4py, hn, hi, hf)
            r["workflow_net"], r["sound"] = wfh, sh
            hrows.append(r)
        hm = pd.DataFrame(hrows)
        imf = best.to_dict()
        imf["workflow_net"], imf["sound"] = wf, sound
        comp = pd.concat([pd.DataFrame([imf]), hm], ignore_index=True)
        for col in ("fitness", "precision", "f_score", "pct_fitting_traces"):
            comp[col] = comp[col].astype(float).round(3)
        print(comp[["algorithm", "parameter", "visible", "silent", "places", "arcs", "fitness", "precision", "f_score",
                    "workflow_net", "sound"]].to_string(index=False))
        comp.to_csv(out / "algorithm_comparison.csv", index=False)
        print("Reading: the Inductive Miner always returns a sound workflow net (by construction); the Heuristics Miner does not "
              "guarantee it, so check the 'sound' column (an unsound net can deadlock or fail to complete). Compare size, fitness and "
              "precision across the two for your own log; neither is better in general. Heuristics nets converted to Petri nets "
              "often contain many silent transitions, which makes them look larger than the activity count suggests.")
        okh = hm[hm["arcs"] <= a.max_arcs * 2]
        if len(okh):
            bh = okh.sort_values("f_score", ascending=False).iloc[0]
            hn, hi, hf = pm4py.discover_petri_net_heuristics(log, dependency_threshold=float(bh["parameter"]))
            export(pm4py, hn, hi, hf, out, f"net_Heuristics_dep{bh['parameter']:g}")
    sw.round(4).to_csv(out / "sweep.csv", index=False)
    print(f"\nFiles in {out}")
    sys.stdout = sys.__stdout__


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--dir", default=".")
    ap.add_argument("--type", choices=["both", "Issue", "ProtocolDeviation", "separate"], default="separate",
                    help="'separate' (default) runs Issue and ProtocolDeviation one after the other")
    ap.add_argument("--coverage", type=float, nargs="+", default=[0.0, 0.03],
                    help="keep activities present in at least this share of cases (grid). Note: the Issue<->Deviation conversion "
                         "activities are each in under 1%% of cases, so any value above ~0.005 removes them")
    ap.add_argument("--noise", type=float, nargs="+", default=[0.02, 0.1, 0.2, 0.3, 0.4], help="IMf noise thresholds (grid)")
    ap.add_argument("--drop-regex", default=None, help="regex on normalised activity names to drop, e.g. 'change|other'")
    ap.add_argument("--merge-regex", default=None,
                    help="regex on normalised activity names to MERGE into one 'Attribute change' activity, e.g. 'change|other|correction'")
    ap.add_argument("--include-tasks", action="store_true")
    ap.add_argument("--keep-repeats", action="store_true")
    ap.add_argument("--sample", type=int, default=20000,
                    help="use a random sample of this many cases for the sweep (0 = all); keeps the run to minutes")
    ap.add_argument("--seed", type=int, default=7)
    ap.add_argument("--no-precision", action="store_true", help="skip precision (the slowest step on logs with many paths)")
    ap.add_argument("--max-arcs", type=int, default=60, help="largest model the automatic choice may pick")
    ap.add_argument("--min-fitness", type=float, default=0.8)
    ap.add_argument("--pick", type=float, nargs=2, metavar=("COVERAGE", "NOISE"))
    ap.add_argument("--heuristics", action="store_true", help="also run the Heuristics Miner for comparison")
    ap.add_argument("--dependency", type=float, nargs="+", default=[0.5, 0.8, 0.9, 0.95])
    ap.add_argument("--save-all", action="store_true", help="export every IMf net of the grid (PNG + PNML)")
    a = ap.parse_args()
    import os
    os.environ.setdefault("TQDM_DISABLE", "1")      # no progress bars from PM4Py
    import pm4py
    d = Path(a.dir).expanduser()
    out_root = d / "process_models"
    out_root.mkdir(exist_ok=True)
    ev = load_events(d, a.include_tasks)
    types = ["Issue", "ProtocolDeviation"] if a.type == "separate" else [a.type]
    for t in types:
        if t != "both" and not (ev["CASE_TYPE"] == t).any():
            print(f"no events for {t}, skipped")
            continue
        run_type(pm4py, ev, t, a, out_root)
    print("Done.")


if __name__ == "__main__":
    main()