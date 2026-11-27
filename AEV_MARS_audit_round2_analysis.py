"""Second-round human check (plan: PREREGISTRATION_confirm.md, 27 Nov 2026). No GPU.
Part 1: agreement among Annotator 1 (author, round 1) and Annotators 2 and 3 (not authors), and human-judged
hallucination before/after pruning. Primary rows: PubHealth and Climate-FEVER (100); exploratory: all 150.
Part 2: ratings of 40 pruned explanations, by method.
Usage: python AEV_MARS_audit_round2_analysis.py PROJECT A1_LABELS_CSV A2_XLSX A3_XLSX     Writes audit_round2_results.json"""
import csv, json, random, re, sys
from collections import Counter

import openpyxl

PROJ, A1, A2, A3 = sys.argv[1:5]
src = open(f"{PROJ}/AEV_MARS_robustness_check.py", encoding="utf-8").read()
helpers = {"re": re}
exec(src[src.index("_META_START ="):src.index("cache = {}")], helpers)
reasoning_sentences = helpers["reasoning_sentences"]
norm = lambda s: re.sub(r"\W+", "", str(s)).lower()


def read_csv(path):
    return [{k.lstrip("﻿").strip(): v for k, v in r.items()} for r in csv.DictReader(open(path, encoding="utf-8-sig"))]


def lab(v):
    v = str(v or "").strip().upper()[:1]
    return v if v in ("S", "N", "U") else ""


# ---- labels ----
LABELS = {"A1": {}, "A2": {}, "A3": {}}
TEXT = {}
for r in read_csv(A1):
    i = str(int(float(r["id"])))
    LABELS["A1"][i] = lab(r[next(k for k in r if k.lower().startswith("label"))])
    TEXT[i] = (r["claim"], r["sentence_to_check"])
P2 = {}
for name, path in (("A2", A2), ("A3", A3)):
    wb = openpyxl.load_workbook(path)
    for r in wb["Part 1 sentences"].iter_rows(min_row=2, values_only=True):
        if r[0] is None:
            continue
        i = str(int(r[0]))
        assert (norm(TEXT[i][0]), norm(TEXT[i][1])) == (norm(r[1]), norm(r[2])), f"{name} row {i} text differs from Annotator 1's sheet"
        LABELS[name][i] = lab(r[4])
    P2[name] = {int(r[0]): (str(r[6] or "").strip().capitalize(), str(r[7] or "").strip().capitalize())
                for r in wb["Part 2 explanations"].iter_rows(min_row=2, values_only=True) if r[0] is not None}
assert all(len(v) == 150 for v in LABELS.values())

# ---- gate and evaluator decisions for each sentence (as in AEV_MARS_audit_analysis.py) ----
key = {r["id"]: r for r in read_csv(f"{PROJ}/AEV_MARS_human_audit/audit_key_DO_NOT_OPEN.csv")}
robust = json.load(open(f"{PROJ}/robust.json", encoding="utf-8"))
ALL = ["scifact", "pubhealth", "climate_fever"]
index = {}
for ds in ALL:
    final = json.load(open(f"{PROJ}/AEV_MARS_Results_v3/{ds}_final.json", encoding="utf-8"))
    for m, km in (("aev_mars", "aev_raw"), ("self_consistency", "self_consistency")):
        for x, r in zip(final[m], robust[ds]["rows"][m]):
            if r["g"]:
                ss = reasoning_sentences(str(x["pred"].get("reasoning") or ""))[:8]
                for s, g, e1, e2 in zip(ss, r["g"], r["e1"], r["e2"]):
                    index.setdefault((ds, km, norm(x["claim"]), norm(s)), (g, e1, e2))
items = []
for i, (claim, sent) in TEXT.items():
    k = key[i]
    g, e1, e2 = index[(k["dataset"], k["method"], norm(claim), norm(sent))]
    assert (g >= 0.5) == (k["gate_kept"] == "True")
    votes = [LABELS[a][i] for a in ("A1", "A2", "A3")]
    maj = "S" if votes.count("S") >= 2 else "N" if votes.count("N") >= 2 else ""
    items.append({"id": int(i), "dataset": k["dataset"], "method": k["method"], "kept": g >= 0.5, "e1": e1 >= 0.5, "e2": e2 >= 0.5,
                  "A1": votes[0], "A2": votes[1], "A3": votes[2], "MAJ": maj})


def cohen(a, b):
    n = len(a)
    cats = sorted(set(a) | set(b))
    po = sum(x == y for x, y in zip(a, b)) / n
    pe = sum((a.count(c) / n) * (b.count(c) / n) for c in cats)
    return po, (po - pe) / (1 - pe) if pe < 1 else float("nan")


def fleiss(rows):
    """rows: list of label lists (same raters per row)."""
    cats = sorted({c for r in rows for c in r})
    n, N = len(rows[0]), len(rows)
    p_j = {c: sum(r.count(c) for r in rows) / (N * n) for c in cats}
    P_i = [(sum(r.count(c) ** 2 for c in cats) - n) / (n * (n - 1)) for r in rows]
    Pbar, Pe = sum(P_i) / N, sum(v * v for v in p_j.values())
    return (Pbar - Pe) / (1 - Pe)


def boot_ci(xs, stat, boots=2000, seed=42, group=lambda x: (x["dataset"], x["kept"])):
    groups = {}
    for x in xs:
        groups.setdefault(group(x), []).append(x)
    rng, vals = random.Random(seed), []
    for _ in range(boots):
        s = [g[rng.randrange(len(g))] for g in groups.values() for _ in g]
        v = stat(s)
        if v == v:
            vals.append(v)
    vals.sort()
    return [round(vals[int(0.025 * len(vals))], 3), round(vals[int(0.975 * len(vals)) - 1], 3)]


def analyse(sets, tag):
    xs = [x for x in items if x["dataset"] in sets]
    out = {"n_rows": len(xs), "labels": {a: dict(Counter(x[a] for x in xs)) for a in ("A1", "A2", "A3")}}
    full = [x for x in xs if all(x[a] in ("S", "N") for a in ("A1", "A2", "A3"))]
    out["fleiss_SN"] = {"n": len(full), "kappa": fleiss([[x[a] for a in ("A1", "A2", "A3")] for x in full]),
                        "ci": boot_ci(full, lambda s: fleiss([[x[a] for a in ("A1", "A2", "A3")] for x in s]), group=lambda x: x["dataset"])}
    out["fleiss_SNU"] = fleiss([[x[a] or "U" for a in ("A1", "A2", "A3")] for x in xs])
    out["all_three_agree"] = sum(len({x["A1"], x["A2"], x["A3"]}) == 1 for x in full) / len(full)
    out["pairwise"] = {}
    for a, b in (("A1", "A2"), ("A1", "A3"), ("A2", "A3")):
        p = [x for x in xs if x[a] in ("S", "N") and x[b] in ("S", "N")]
        po, k = cohen([x[a] for x in p], [x[b] for x in p])
        out["pairwise"][f"{a}-{b}"] = {"n": len(p), "agree": po, "kappa": k}
    out["vs_judges"] = {}
    for a in ("A1", "A2", "A3", "MAJ"):
        p = [x for x in xs if x[a] in ("S", "N")]
        out["vs_judges"][a] = {j: cohen([x[a] == "S" for x in p], [x[j] for x in p])[1] for j in ("kept", "e1", "e2")}
    # H1 judged by each human, weighted to the real kept/removed mix of these datasets (round-1 method)
    weights = {}
    for ds in sets:
        gs = [g for m in ("aev_mars", "self_consistency") for r in robust[ds]["rows"][m] for g in r["g"]]
        weights[ds] = {"n": len(gs), "kept": sum(g >= 0.5 for g in gs) / len(gs)}
    tot = sum(w["n"] for w in weights.values())

    def before_after(s, judge):
        r = {}
        for ds in sets:
            for kept in (True, False):
                v = [not x[judge] for x in s if x["dataset"] == ds and x["kept"] == kept]
                r[(ds, kept)] = sum(v) / len(v) if v else float("nan")
        before = sum(weights[d]["n"] / tot * (weights[d]["kept"] * r[(d, True)] + (1 - weights[d]["kept"]) * r[(d, False)]) for d in sets)
        return before, sum(weights[d]["n"] / tot * r[(d, True)] for d in sets)

    out["h1"] = {}
    for a in ("A1", "A2", "A3", "MAJ", "e1", "e2"):
        if a.startswith("e"):
            p = [dict(x, judge=x[a]) for x in xs]
        else:
            p = [dict(x, judge=x[a] == "S") for x in xs if x[a] in ("S", "N")]
        b, af = before_after(p, "judge")
        ci = boot_ci(p, lambda s: (lambda ba: ba[1] - ba[0])(before_after(s, "judge")))
        kept = [x["judge"] for x in p if x["kept"]]
        rem = [x["judge"] for x in p if not x["kept"]]
        out["h1"][a] = {"n": len(p), "before": b, "after": af, "change_ci": ci, "supported_kept": sum(kept) / len(kept), "supported_removed": sum(rem) / len(rem)}
    print(f"\n===== Part 1, {tag}: {len(xs)} rows")
    print("  labels:", out["labels"])
    print(f"  Fleiss kappa (S/N, all three decided, n={out['fleiss_SN']['n']}): {out['fleiss_SN']['kappa']:.3f} CI {out['fleiss_SN']['ci']}"
          f"  | with U as a category: {out['fleiss_SNU']:.3f} | all three agree: {out['all_three_agree']:.0%}")
    for k, v in out["pairwise"].items():
        print(f"  Cohen {k}: n {v['n']}  agree {v['agree']:.0%}  kappa {v['kappa']:.3f}")
    for a, v in out["vs_judges"].items():
        print(f"  {a} vs gate {v['kept']:.2f}  vs eval1 {v['e1']:.2f}  vs eval2 {v['e2']:.2f}")
    for a, v in out["h1"].items():
        print(f"  H1 judged by {a:3}: supported kept {v['supported_kept']:.0%} removed {v['supported_removed']:.0%} | "
              f"unsupported before {v['before']:.3f} after {v['after']:.3f} change CI {v['change_ci']}")
    return out


RES = {"primary_pubhealth_climate": analyse(["pubhealth", "climate_fever"], "primary (PubHealth + Climate-FEVER)"),
       "exploratory_all150": analyse(ALL, "exploratory (all 150)")}

# ---- Part 2 ----
k2 = {int(r["id"]): r for r in read_csv(f"{PROJ}/AEV_MARS_human_audit_round2/explanation_key_DO_NOT_OPEN.csv")}
p2 = {"by_annotator": {}, "agreement": {}}
print("\n===== Part 2: 40 pruned explanations")
for a in ("A2", "A3"):
    res = {}
    for m in ("all", "rag_bm25", "rag_dense", "self_consistency", "aev_mars"):
        ids = [i for i in P2[a] if m == "all" or k2[i]["method"] == m]
        q1 = Counter(P2[a][i][0] for i in ids)
        q2 = Counter(P2[a][i][1] for i in ids)
        res[m] = {"n": len(ids), "q1": dict(q1), "lost_key": q2.get("Yes", 0) / len(ids)}
    p2["by_annotator"][a] = res
    print(f"  {a}: " + " | ".join(f"{m} n{v['n']} Yes {v['q1'].get('Yes', 0)} Partly {v['q1'].get('Partly', 0)} No {v['q1'].get('No', 0)} lost {v['lost_key']:.0%}" for m, v in res.items()))
ids = sorted(P2["A2"])
for qi, name in ((0, "q1"), (1, "q2")):
    po, k = cohen([P2["A2"][i][qi] for i in ids], [P2["A3"][i][qi] for i in ids])
    p2["agreement"][name] = {"agree": po, "kappa": k}
    print(f"  agreement A2-A3 on {name}: {po:.0%}, kappa {k:.3f}")
both_yes = sum(P2["A2"][i][0] == "Yes" and P2["A3"][i][0] == "Yes" for i in ids)
both_no = sum(P2["A2"][i][0] == "No" and P2["A3"][i][0] == "No" for i in ids)
p2["both_yes"], p2["both_no"] = both_yes, both_no
print(f"  both say Yes: {both_yes}/40, both say No: {both_no}/40")
RES["part2"] = p2
json.dump(RES, open(f"{PROJ}/audit_round2_results.json", "w", encoding="utf-8"), indent=1)
print("\nsaved audit_round2_results.json")
