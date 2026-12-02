"""Recomputes the 14B, Climate-FEVER, 32B and Gemini 4 Hydrogen confirmation numbers used in the journal paper from the saved rows, with the
notebooks' own test functions (copied from cell 31 of AEV_MARS_Kaggle_climate.ipynb, unchanged), and checks them
against what the notebooks saved. Also collects every new number the journal paper cites into journal_numbers.json.
Usage: python AEV_MARS_journal_numbers.py      (no GPU)"""
import json
import math
import random

nb = json.load(open("AEV_MARS_Kaggle_climate.ipynb", encoding="utf-8"))
cell = "".join(nb["cells"][31]["source"])
ns = {"math": math, "random": random}
exec(cell[cell.index("def _macro_f1"):cell.index("def confirm_rows")], ns)
exec(cell[cell.index("def _halluc"):cell.index("def confirm_report")], ns)
macro_f1, boot, mcnemar, halluc, none_kept = ns["_macro_f1"], ns["_boot"], ns["_mcnemar"], ns["_halluc"], ns["_none_kept"]
L = lambda f: json.load(open(f, encoding="utf-8"))
OUT, problems = {}, []


def close(a, b, tol=1e-6):
    return abs(a - b) <= tol


for tag, folder, ds in (("model3", "AEV_MARS_Results_model3", "pubhealth"), ("climate", "AEV_MARS_Results_climate", "climate_fever"),
                        ("model4", "AEV_MARS_Results_model4", "pubhealth"), ("model7", "AEV_MARS_Results_model7", "pubhealth"),
                        ("model5", "AEV_MARS_Results_model5", "pubhealth")):
    an = L(f"{folder}/{tag}_analysis.json")
    rows, saved = an["rows"], an["report"]
    final = L(f"{folder}/{ds}_final.json")
    n = len(rows["aev_mars"])
    every = list(range(n))
    gold = [r["true"] for r in rows["aev_mars"]]
    assert gold == [x["true"] for x in final["aev_mars"]]
    res = {"n": n, "summary": {}, "H1": {}, "H2": {}, "F1": {}}
    for m in rows:
        rr = rows[m]
        s = {"f1": macro_f1(gold, [r["verdict"] for r in rr]), "asserted": sum(r["verdict"] != "NEI" for r in rr),
             "halluc": halluc(rr, every, False), "halluc_pruned": halluc(rr, every, True), "none_kept": none_kept(rr, every)}
        res["summary"][m] = s
        for k, v in s.items():
            if not close(v, saved["summary"][m][k]):
                problems.append(f"{tag} {m} {k}: {v} vs saved {saved['summary'][m][k]}")
        ci = boot(n, lambda idx: halluc(rr, idx, True) - halluc(rr, idx, False))
        res["H1"][m] = {"diff": s["halluc_pruned"] - s["halluc"], "ci": ci}
        if ci != saved["H1"][m]["ci"]:
            problems.append(f"{tag} H1 {m}: {ci} vs saved {saved['H1'][m]['ci']}")
    a = rows["aev_mars"]
    for b in ("self_consistency", "rag_dense", "rag_bm25"):
        bb = rows[b]
        ci = boot(n, lambda idx: none_kept(a, idx) - none_kept(bb, idx))
        res["H2"][b] = {"diff": res["summary"]["aev_mars"]["none_kept"] - res["summary"][b]["none_kept"], "ci": ci}
        key = "H2" if b == "self_consistency" else "H2_secondary"
        if ci != saved[key][b]["ci"]:
            problems.append(f"{tag} H2 {b}: {ci} vs saved {saved[key][b]['ci']}")
    # F1: AEV-MARS before the gate vs each baseline (secondary), and the gated AEV-MARS verdict
    gated = [x["pred"]["verdict"] for x in final["aev_mars"]]
    res["aev_gated_f1"] = macro_f1(gold, gated)
    tests = []
    for b in ("rag_bm25", "rag_dense", "self_consistency"):
        pa, pb = [r["verdict"] for r in a], [r["verdict"] for r in rows[b]]
        ao = sum(x == g != y for x, y, g in zip(pa, pb, gold))
        bo = sum(y == g != x for x, y, g in zip(pa, pb, gold))
        tests.append({"baseline": b, "aev_only": ao, "baseline_only": bo, "p": mcnemar(ao, bo), "f1_diff": macro_f1(gold, pa) - macro_f1(gold, pb),
                      "ci": boot(n, lambda idx: macro_f1([gold[i] for i in idx], [pa[i] for i in idx]) - macro_f1([gold[i] for i in idx], [pb[i] for i in idx]))})
    run = 0.0
    for rank, t in enumerate(sorted(tests, key=lambda t: t["p"])):
        run = max(run, min(1.0, t["p"] * (len(tests) - rank)))
        t["p_holm"] = run
    for t in tests:
        res["F1"][t["baseline"]] = t
        sv = saved["F1_vs_aev"][t["baseline"]]
        if t["ci"] != sv["ci"] or not close(t["p_holm"], sv["p_holm"]):
            problems.append(f"{tag} F1 {t['baseline']}: {t['ci']} {t['p_holm']} vs saved {sv['ci']} {sv['p_holm']}")
    sig = {s["baseline"]: s for s in L(f"{folder}/significance.json")[ds]}
    res["gated_vs_baselines"] = {b: {"f1_diff": sig[b]["macro_f1_diff"], "ci": sig[b]["macro_f1_diff_ci95"], "p_holm": sig[b]["p_holm"]} for b in sig}
    fm = L(f"{folder}/final_metrics.json")[ds]
    res["final_metrics_f1"] = {m: fm[m]["macro_f1"] for m in fm}
    if not close(round(res["aev_gated_f1"], 4), fm["aev_mars"]["macro_f1"], 1e-4):
        problems.append(f"{tag} gated F1 {res['aev_gated_f1']} vs final_metrics {fm['aev_mars']['macro_f1']}")
    res["H3"] = {k: v for k, v in L(f"{folder}/{tag}_scores.json")[tag]["H3"].items() if k != "per_method"}
    res["H3_per_method"] = {m: {k: v[k] for k in ("n", "acc", "auroc_conf", "auroc_g_mean")} for m, v in L(f"{folder}/{tag}_scores.json")[tag]["H3"]["per_method"].items()}
    res["true_labels"] = {k: gold.count(k) for k in ("SUPPORT", "REFUTE", "NEI")}
    res["nei_answers"] = {m: sum(r["verdict"] == "NEI" for r in rows[m]) for m in rows}
    OUT[tag] = res

sc = L("stronger_checker.json")
OUT["stronger"] = {s: {k: sc["sets"][s][k] for k in ("auroc_gate", "auroc_s1_mean", "auroc_s2_mean", "auroc_a1", "auroc_a2", "blocked_s1", "blocked_s2",
                                                   "pruning_judged_by_s1", "pruning_judged_by_s2")} for s in sc["sets"]}
OUT["stronger"]["confirm"]["H3S"] = sc["sets"]["confirm"]["H3S"]
OUT["mistral_sc_repaired"] = sc["mistral_sc_repaired"]
rc = L("review_checks.json")
OUT["per_method_auroc"] = rc["auroc"]
OUT["pruning_quality"] = {s: {m: {k: v[k] for k in ("answers", "sentences_per_answer", "kept_per_answer", "sentences_kept", "words_kept", "fully_kept", "none_left")}
                              for m, v in d.items()} for s, d in rc["quality"].items()}
json.dump(OUT, open("journal_numbers.json", "w", encoding="utf-8"), indent=1)
print("problems:", problems or "none")
for tag in ("model3", "climate", "model4", "model7", "model5"):
    r = OUT[tag]
    print(f"\n== {tag} (n={r['n']}, labels {r['true_labels']}, NEI answers {r['nei_answers']})")
    for m, s in r["summary"].items():
        print(f"  {m:17} F1 {s['f1']:.3f}  asserted {s['asserted']:3}  halluc {s['halluc']:.3f} -> {s['halluc_pruned']:.3f}  H1 {r['H1'][m]['diff']:+.3f} {r['H1'][m]['ci']}  none {s['none_kept']:.3f}")
    print("  H2", {b: (round(v["diff"], 3), v["ci"]) for b, v in r["H2"].items()})
    print("  F1 before gate vs", {b: (round(v["f1_diff"], 3), v["ci"], round(v["p_holm"], 3)) for b, v in r["F1"].items()})
    print("  gated F1", round(r["aev_gated_f1"], 4), "gated vs", r["gated_vs_baselines"])
    print("  H3", r["H3"])
