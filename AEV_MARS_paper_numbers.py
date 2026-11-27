"""Recomputes every number used in the paper from the saved result files, and draws the paper's figure.
No GPU. Usage: python -I AEV_MARS_paper_numbers.py PROJECT
Writes paper_numbers.json and paper/fig_risk_coverage.pdf (+ .png)."""
import json, math, os, random, sys
from collections import Counter

PROJ = sys.argv[1]
J = lambda p: json.load(open(f"{PROJ}/{p}", encoding="utf-8"))
SETS = ["scifact", "pubhealth", "climate_fever"]
ALL = ["zero_shot", "rag_bm25", "rag_dense", "self_consistency", "mad", "aev_mars"]
BASE = ["rag_bm25", "rag_dense", "self_consistency"]
L = ["SUPPORT", "REFUTE", "NEI"]
out = {}


def f1(t, p):
    s = 0
    for c in L:
        tp = sum(a == c and b == c for a, b in zip(t, p))
        fp = sum(a != c and b == c for a, b in zip(t, p))
        fn = sum(a == c and b != c for a, b in zip(t, p))
        s += 2 * tp / (2 * tp + fp + fn) if tp else 0
    return s / 3


def mcnemar(a_only, b_only):
    n = a_only + b_only
    return 1.0 if n == 0 else min(1.0, 2 * sum(math.comb(n, i) for i in range(min(a_only, b_only) + 1)) / 2 ** n)


def boot(n, stat, boots=2000, seed=42):
    rng = random.Random(seed)
    v = sorted(x for x in (stat([rng.randrange(n) for _ in range(n)]) for _ in range(boots)) if x == x)
    return [round(v[int(0.025 * len(v))], 3), round(v[int(0.975 * len(v)) - 1], 3)]


def verdicts(rows, m, raw=False):
    return [(x["pred"].get("raw_verdict") or "NEI") if raw else x["pred"].get("verdict", "NEI") for x in rows[m]]


# ---- Table: Macro F1 on the v3 claims (exploratory) ----
t = {}
for ds in SETS:
    F = J(f"AEV_MARS_Results_v3/{ds}_final.json")
    gold = [x["true"] for x in F["aev_mars"]]
    t[ds] = {"n": len(gold), "labels": dict(Counter(gold))}
    for m in ALL:
        t[ds][m] = f1(gold, verdicts(F, m))
    t[ds]["aev_mars_raw"] = f1(gold, verdicts(F, "aev_mars", raw=True))
    # AEV-MARS before the gate vs each baseline: exact McNemar, Holm, bootstrap CI of the F1 difference
    pa = verdicts(F, "aev_mars", raw=True)
    tests = []
    for b in BASE:
        pb = verdicts(F, b)
        a_only = sum(x == g != y for x, y, g in zip(pa, pb, gold))
        b_only = sum(y == g != x for x, y, g in zip(pa, pb, gold))
        ci = boot(len(gold), lambda idx: f1([gold[i] for i in idx], [pa[i] for i in idx]) - f1([gold[i] for i in idx], [pb[i] for i in idx]))
        tests.append({"baseline": b, "f1_diff": f1(gold, pa) - f1(gold, pb), "ci": ci, "aev_only": a_only, "base_only": b_only, "p": mcnemar(a_only, b_only)})
    running = 0.0
    for rank, x in enumerate(sorted(tests, key=lambda x: x["p"])):
        running = max(running, min(1.0, x["p"] * (len(tests) - rank)))
        x["p_holm"] = running
    t[ds]["raw_vs_baselines"] = {x["baseline"]: x for x in tests}
    cm = Counter(zip(gold, pa))
    t[ds]["aev_raw_confusion"] = {g: {p: cm[(g, p)] for p in L} for g in L}
    cm = Counter(zip(gold, verdicts(F, "self_consistency")))
    t[ds]["sc_confusion"] = {g: {p: cm[(g, p)] for p in L} for g in L}
    # Confidence-only abstention on the verdict before the gate: F1 when answers below threshold become NEI
    conf = [float(x["pred"].get("confidence") or 0) for x in F["aev_mars"]]
    t[ds]["conf_threshold_sweep"] = {str(th): f1(gold, [v if v == "NEI" or c >= th else "NEI" for v, c in zip(pa, conf)])
                                     for th in (0.0, 0.3, 0.4, 0.5, 0.6, 0.7)}
out["v3_f1"] = t
saved = {(r["Dataset"], r["Method"]): float(r["Macro_F1"]) for r in __import__("csv").DictReader(open(f"{PROJ}/AEV_MARS_Results_v3/main_results.csv", encoding="utf-8"))}
assert all(abs(saved[(ds, m)] - t[ds][m]) < 0.0006 for ds in SETS for m in ALL), "F1 differs from main_results.csv"

# ---- Ablation (v3, 100 claims) ----
ab = J("AEV_MARS_Results_v3/ablation_results.json")
out["ablation"] = {k: {"macro_f1": v["macro_f1"], "delta_f1": v.get("delta_f1", 0.0), "abstention_rate": v["abstention_rate"],
                       "hallucination_rate": v["hallucination_rate"], "n": v["n_claims"]} for k, v in ab.items()}
ab_claims = J("AEV_MARS_Results_v3/ablation_checkpoint.json")
first = next(iter(ab_claims.values())) if isinstance(ab_claims, dict) else ab_claims
claims = {x["claim"] for x in (first if isinstance(first, list) else [])}
out["ablation_dataset"] = [ds for ds in SETS if claims and claims <= {x["claim"] for x in J(f"AEV_MARS_Results_v3/{ds}_final.json")["aev_mars"]}]

# ---- Confirmation run (preregistered) ----
c = J("AEV_MARS_Results_confirm/confirm_analysis.json")["report"]
F = J("AEV_MARS_Results_confirm/pubhealth_final.json")
gold = [x["true"] for x in F["aev_mars"]]
c["aev_mars_final_f1"] = f1(gold, verdicts(F, "aev_mars"))
c["n"] = len(gold)
out["confirm"] = c

# ---- Robustness (second evaluator, thresholds) ----
rob = J("robust.json")
r = {}
for ds, block in rob.items():
    rep = block["report"]
    r[ds] = {"checks": rep["checks"], "second_evaluator": rep["second_evaluator"], "agreement": rep["second"].get("first vs second evaluator"),
             "gate_vs_e2": rep["second"].get("gate vs second evaluator"),
             "none_supported": {k: rep["second"][f"none_supported {k}"] for k in ("g", "e1", "e2")},
             "pruning_lower": {j: [m for m in ["rag_bm25", "rag_dense", "self_consistency", "aev_mars"] if rep["second"][f"{m} {j}"]["lower"]] for j in ("e1", "e2")},
             "thresholds": {th: {"aev_vs_sc_none_left_ci": rep["thresholds"][th]["aev_vs_sc_none_left_ci"],
                                 "lower_counts": {j: sum(rep["thresholds"][th][m][f"lower {j}"] for m in ["rag_bm25", "rag_dense", "self_consistency", "aev_mars"]) for j in ("e1", "e2")},
                                 "aev_none_left": rep["thresholds"][th]["aev_mars"]["none_left"], "sc_none_left": rep["thresholds"][th]["self_consistency"]["none_left"]}
                            for th in rep["thresholds"]}}
out["robust"] = r

# ---- H3: grounding vs correctness ----
FINAL = {"pubhealth": "AEV_MARS_Results_v3/pubhealth_final.json", "climate_fever": "AEV_MARS_Results_v3/climate_fever_final.json",
         "scifact": "AEV_MARS_Results_v3/scifact_final.json", "confirm": "AEV_MARS_Results_confirm/pubhealth_final.json"}


def auroc(pairs):
    pos = [s for s, ok in pairs if ok]
    neg = [s for s, ok in pairs if not ok]
    return sum((p > q) + 0.5 * (p == q) for p in pos for q in neg) / (len(pos) * len(neg))


h3 = {}
for ds in ["confirm", "pubhealth", "climate_fever", "scifact"]:
    rows, fin = rob[ds]["rows"], J(FINAL[ds])
    recs = []
    for m in ["rag_bm25", "rag_dense", "self_consistency", "aev_mars"]:
        for rr, x in zip(rows[m], fin[m]):
            if rr["verdict"] == "NEI":
                continue
            g = rr["g"]
            try:
                conf = float(x["pred"].get("confidence"))
            except (TypeError, ValueError):
                conf = 0.0
            recs.append({"m": m, "ok": rr["verdict"] == rr["true"], "conf": conf,
                         "g": sum(g) / len(g) if g else 0.0, "share": sum(v >= 0.5 for v in g) / len(g) if g else 0.0,
                         "e1": sum(rr["e1"]) / len(rr["e1"]) if rr["e1"] else 0.0,
                         "e2": sum(rr["e2"]) / len(rr["e2"]) if rr["e2"] and None not in rr["e2"] else 0.0})
    blocked = [x for x in recs if x["share"] < 0.5]
    h3[ds] = {"n_answers": len(recs), "auroc_gate": auroc([(x["g"], x["ok"]) for x in recs]),
              "auroc_e1": auroc([(x["e1"], x["ok"]) for x in recs]), "auroc_e2": auroc([(x["e2"], x["ok"]) for x in recs]),
              "auroc_conf": auroc([(x["conf"], x["ok"]) for x in recs]),
              "blocked_n": len(blocked), "blocked_acc": sum(x["ok"] for x in blocked) / len(blocked),
              "passed_acc": sum(x["ok"] for x in recs if x["share"] >= 0.5) / sum(1 for x in recs if x["share"] >= 0.5)}
    if ds == "confirm":
        # Risk-coverage data for the figure: accuracy of the answers kept when ranking by each score
        curves = {}
        for name, sel in (("AEV-MARS", [x for x in recs if x["m"] == "aev_mars"]), ("All four methods", recs)):
            curves[name] = {}
            for key in ("conf", "g"):
                rng = random.Random(0)
                ranked = sorted(sel, key=lambda x: (x[key], rng.random()), reverse=True)
                curves[name][key] = [(k / len(ranked), sum(x["ok"] for x in ranked[:k]) / k) for k in range(1, len(ranked) + 1)]
        out["risk_coverage"] = curves
h3["confirm_preregistered"] = J("grounding_signal_confirm.json")["confirm"]
out["h3"] = h3

# ---- Human audit ----
out["audit"] = J("audit_results.json")

json.dump(out, open(f"{PROJ}/paper_numbers.json", "w", encoding="utf-8"), indent=1)

# ---- Figure ----
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
os.makedirs(f"{PROJ}/paper", exist_ok=True)
fig, axes = plt.subplots(1, 2, figsize=(7.0, 2.8), sharey=True)
for ax, (name, cur) in zip(axes, out["risk_coverage"].items()):
    for key, label, style in (("conf", "ranked by the method's own confidence", "-"), ("g", "ranked by explanation grounding", "--")):
        xs, ys = zip(*cur[key])
        ax.plot(xs, ys, style, color="#1f4e79" if key == "conf" else "#c55a11", label=label, linewidth=1.6)
    ax.set_title(f"{name} (fresh PubHealth claims)", fontsize=9)
    ax.set_xlabel("Share of SUPPORT/REFUTE answers kept", fontsize=8)
    ax.grid(alpha=0.3)
    ax.tick_params(labelsize=7)
axes[0].set_ylabel("Accuracy of kept answers", fontsize=8)
handles, labels = axes[0].get_legend_handles_labels()
fig.legend(handles, labels, fontsize=7.5, loc="upper center", ncol=2, frameon=False)
fig.tight_layout(rect=(0, 0, 1, 0.9))
fig.savefig(f"{PROJ}/paper/fig_risk_coverage.pdf")
fig.savefig(f"{PROJ}/paper/fig_risk_coverage.png", dpi=300)

# ---- Print the key numbers ----
for ds in SETS:
    print(ds, {m: round(t[ds][m], 3) for m in ALL + ["aev_mars_raw"]})
    for b, x in t[ds]["raw_vs_baselines"].items():
        print(f"   raw vs {b}: diff {x['f1_diff']:+.3f} CI {x['ci']} Holm p {x['p_holm']:.4f} ({x['aev_only']} vs {x['base_only']})")
print("ablation on", out["ablation_dataset"], {k: (round(v["macro_f1"], 4), round(v["delta_f1"], 4)) for k, v in out["ablation"].items()})
print("confirm final F1", round(c["aev_mars_final_f1"], 3))
for ds, v in h3.items():
    if ds != "confirm_preregistered":
        print("H3", ds, {k: (round(x, 3) if isinstance(x, float) else x) for k, x in v.items()})
for ds, v in r.items():
    print("robust", ds, "agreement", {k: round(x, 2) for k, x in v["agreement"].items()}, "none_supported",
          {k: (round(x["aev"], 3), round(x["sc"], 3), x["ci"]) for k, x in v["none_supported"].items()}, "pruning lower", {j: len(x) for j, x in v["pruning_lower"].items()})
    print("        thresholds", {th: (x["lower_counts"], x["aev_vs_sc_none_left_ci"]) for th, x in v["thresholds"].items()})
print("saved paper_numbers.json and paper/fig_risk_coverage.pdf")
