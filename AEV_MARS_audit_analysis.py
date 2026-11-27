"""Compares the human audit labels with the gate and both automatic evaluators. No GPU.
Usage: python -I AEV_MARS_audit_analysis.py PROJECT LABELS_CSV"""
import csv, json, random, re, sys
from collections import Counter

PROJ, LABELS = sys.argv[1], sys.argv[2]
SETS = ["scifact", "pubhealth", "climate_fever"]
src = open(f"{PROJ}/AEV_MARS_robustness_check.py", encoding="utf-8").read()
helpers = {"re": re}
exec(src[src.index("_META_START ="):src.index("cache = {}")], helpers)
reasoning_sentences = helpers["reasoning_sentences"]


def read(path):
    return [{k.lstrip("﻿").strip(): v for k, v in r.items()} for r in csv.DictReader(open(path, encoding="utf-8-sig"))]


norm = lambda s: re.sub(r"\W+", "", str(s)).lower()
human = {}
for r in read(LABELS):
    lab = r[next(k for k in r if k.lower().startswith("label"))].strip().upper()[:1]
    human[str(int(float(r["id"])))] = (lab, r["claim"], r["sentence_to_check"])
key = {r["id"]: r for r in read(f"{PROJ}/AEV_MARS_human_audit/audit_key_DO_NOT_OPEN.csv")}
robust = json.load(open(f"{PROJ}/robust.json", encoding="utf-8"))

# Find each audited sentence in the saved outputs, to get the gate and both evaluator scores
index = {}
for ds in SETS:
    final = json.load(open(f"{PROJ}/AEV_MARS_Results_v3/{ds}_final.json", encoding="utf-8"))
    for m, km in (("aev_mars", "aev_raw"), ("self_consistency", "self_consistency")):
        for x, r in zip(final[m], robust[ds]["rows"][m]):
            if not r["g"]:
                continue
            ss = reasoning_sentences(str(x["pred"].get("reasoning") or ""))[:8]
            assert len(ss) == len(r["g"])
            for s, g, e1, e2 in zip(ss, r["g"], r["e1"], r["e2"]):
                index.setdefault((ds, km, norm(x["claim"]), norm(s)), (g, e1, e2))

items, problems = [], []
for i, (lab, claim, sent) in human.items():
    k = key[i]
    hit = index.get((k["dataset"], k["method"], norm(claim), norm(sent)))
    if hit is None:
        problems.append(i)
        continue
    g, e1, e2 = hit
    if (g >= 0.5) != (k["gate_kept"] == "True") or (e1 >= 0.5) != (k["evaluator_supported"] == "True"):
        problems.append(i)
    items.append({"id": int(i), "dataset": k["dataset"], "method": k["method"], "human": lab,
                  "kept": g >= 0.5, "e1": e1 >= 0.5, "e2": e2 >= 0.5})
print(f"matched {len(items)}/150 rows; rows not matching the key: {problems}")
assert len(items) == 150 and not problems


def kappa(a, b):
    n = len(a)
    po = sum(x == y for x, y in zip(a, b)) / n
    pa, pb = sum(a) / n, sum(b) / n
    pe = pa * pb + (1 - pa) * (1 - pb)
    return po, (po - pe) / (1 - pe) if pe < 1 else float("nan")


sure = [x for x in items if x["human"] in "SN" and x["human"]]
H = [x["human"] == "S" for x in sure]
out = {"labels": dict(Counter(x["human"] for x in items)), "n_decided": len(sure), "agreement": {}}
print(f"\nLabels: {out['labels']}  (U left out below: {150 - len(sure)} rows)")
print("\n1. Does each automatic judge agree with the human?")
for name, k in (("gate (used for pruning)", "kept"), ("first evaluator", "e1"), ("second evaluator", "e2")):
    po, kp = kappa(H, [x[k] for x in sure])
    out["agreement"][k] = {"agree": po, "kappa": kp}
    print(f"   human vs {name:26} agree {po:.0%}  kappa {kp:.2f}")

# Population weights: share of checked sentences the gate keeps, per dataset, for AEV-MARS (before gate) and SC
weights = {}
for ds in SETS:
    gs = [g for m in ("aev_mars", "self_consistency") for r in robust[ds]["rows"][m] for g in r["g"]]
    weights[ds] = {"n": len(gs), "kept": sum(g >= 0.5 for g in gs) / len(gs)}


def rates(xs, judge):
    """Unsupported share among kept and among removed sentences, per dataset."""
    res = {}
    for ds in SETS:
        for kept in (True, False):
            v = [not x[judge] for x in xs if x["dataset"] == ds and x["kept"] == kept]
            res[(ds, kept)] = sum(v) / len(v) if v else float("nan")
    return res


def before_after(xs, judge):
    r = rates(xs, judge)
    tot = sum(weights[d]["n"] for d in SETS)
    before = sum(weights[d]["n"] / tot * (weights[d]["kept"] * r[(d, True)] + (1 - weights[d]["kept"]) * r[(d, False)]) for d in SETS)
    after = sum(weights[d]["n"] / tot * r[(d, True)] for d in SETS)
    return before, after


def boot(xs, stat, boots=2000, seed=42):
    """Resamples within each dataset x gate-decision group, as the sheet was drawn."""
    groups = {}
    for x in xs:
        groups.setdefault((x["dataset"], x["kept"]), []).append(x)
    rng, vals = random.Random(seed), []
    for _ in range(boots):
        s = [g[rng.randrange(len(g))] for g in groups.values() for _ in g]
        v = stat(s)
        if v == v:
            vals.append(v)
    vals.sort()
    return [round(vals[int(0.025 * len(vals))], 3), round(vals[int(0.975 * len(vals)) - 1], 3)]


for x in sure:
    x["h"] = x["human"] == "S"
print("\n2. Does the gate keep what the human calls supported?")
for kept in (True, False):
    v = [x["h"] for x in sure if x["kept"] == kept]
    print(f"   gate {'kept' if kept else 'removed':8}: human says supported {sum(v)}/{len(v)} = {sum(v) / len(v):.0%}")
ci = boot(sure, lambda s: sum(x["h"] for x in s if x["kept"]) / max(1, sum(x["kept"] for x in s))
          - sum(x["h"] for x in s if not x["kept"]) / max(1, sum(not x["kept"] for x in s)))
out["kept_minus_removed_supported_ci"] = ci
print(f"   kept minus removed, share supported: CI {ci}")

print("\n3. H1 judged by the human: hallucination before vs after pruning (weighted to the real kept/removed mix)")
out["h1"] = {}
for name, judge in (("human", "h"), ("first evaluator", "e1"), ("second evaluator", "e2")):
    b, a = before_after(sure, judge)
    ci = boot(sure, lambda s: before_after(s, judge)[1] - before_after(s, judge)[0])
    out["h1"][judge] = {"before": b, "after": a, "change_ci": ci}
    print(f"   judged by {name:17} before {b:.3f}  after {a:.3f}  change CI {ci}  -> {'lower after pruning' if ci[1] < 0 else 'no clear change'}")

print("\n4. By dataset, judged by the human (share unsupported)")
for ds in SETS:
    r = rates(sure, "h")
    print(f"   {ds:14} kept {r[(ds, True)]:.0%}   removed {r[(ds, False)]:.0%}   (gate keeps {weights[ds]['kept']:.0%} of sentences)")

print("\n5. Labelling order check: rows 1-99 were labelled first, rows 100-150 later")
out["order"] = {}
for name, part in (("rows 1-99", [x for x in items if x["id"] <= 99]), ("rows 100-150", [x for x in items if x["id"] >= 100])):
    p = [x for x in part if x["human"] in "SN" and x["human"]]
    po, kp = kappa([x["human"] == "S" for x in p], [x["kept"] for x in p])
    kept_share = sum(x["kept"] for x in part) / len(part)
    out["order"][name] = {"n": len(part), "labels": dict(Counter(x["human"] for x in part)), "kappa_vs_gate": kp, "gate_kept_share": kept_share}
    print(f"   {name:12} labels {dict(Counter(x['human'] for x in part))}  gate kept {kept_share:.0%}  human vs gate kappa {kp:.2f}")
json.dump(out, open(f"{PROJ}/audit_results.json", "w"), indent=1)
print("\nsaved audit_results.json")
