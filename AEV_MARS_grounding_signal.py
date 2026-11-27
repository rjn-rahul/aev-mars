"""Does explanation grounding predict whether a verdict is correct, better than the method's own confidence?
Usage: python -I grounding_signal.py PROJECT SETS...   (e.g. pubhealth climate_fever scifact, or confirm)"""
import json, random, sys

PROJ, SETS = sys.argv[1], sys.argv[2:]
METHODS = ["rag_bm25", "rag_dense", "self_consistency", "aev_mars"]
FINAL = {"pubhealth": "AEV_MARS_Results_v3/pubhealth_final.json", "climate_fever": "AEV_MARS_Results_v3/climate_fever_final.json",
         "scifact": "AEV_MARS_Results_v3/scifact_final.json", "confirm": "AEV_MARS_Results_confirm/pubhealth_final.json"}
robust = json.load(open(f"{PROJ}/robust.json", encoding="utf-8"))


def num(v, default=0.0):
    try:
        return float(v)
    except (TypeError, ValueError):
        return default


def items(ds, m):
    """One record per SUPPORT/REFUTE answer: correct?, own confidence, grounding scores."""
    final = json.load(open(f"{PROJ}/{FINAL[ds]}", encoding="utf-8"))[m]
    rows = robust[ds]["rows"][m]
    assert len(final) == len(rows) and all(f["claim"] == r["claim"] for f, r in zip(final, rows))
    out = []
    for i, (f, r) in enumerate(zip(final, rows)):
        if r["verdict"] == "NEI":
            continue
        g = r["g"]
        out.append({"claim_i": i, "correct": r["verdict"] == r["true"],
                    "conf": num(f["pred"].get("confidence")),
                    "g_mean": sum(g) / len(g) if g else 0.0,
                    "g_share": sum(v >= 0.5 for v in g) / len(g) if g else 0.0,
                    "g_min": min(g) if g else 0.0})
        out[-1]["combo"] = (out[-1]["conf"] + out[-1]["g_mean"]) / 2
    return out


def auroc(xs, key):
    pos = [x[key] for x in xs if x["correct"]]
    neg = [x[key] for x in xs if not x["correct"]]
    if not pos or not neg:
        return float("nan")
    wins = sum((p > q) + 0.5 * (p == q) for p in pos for q in neg)
    return wins / (len(pos) * len(neg))


def sel_acc(xs, key, coverage):
    """Accuracy on the answers kept when only the top `coverage` share by this score is answered."""
    k = max(1, round(coverage * len(xs)))
    rng = random.Random(0)  # ties are broken at random, the same way for every score
    ranked = sorted(xs, key=lambda x: (x[key], rng.random()), reverse=True)[:k]
    return sum(x["correct"] for x in ranked) / k


def boot_diff(xs, a, b, boots=2000, seed=42):
    rng = random.Random(seed)
    vals = []
    for _ in range(boots):
        s = [xs[rng.randrange(len(xs))] for _ in xs]
        v = auroc(s, a) - auroc(s, b)
        if v == v:
            vals.append(v)
    vals.sort()
    return [round(vals[int(0.025 * len(vals))], 3), round(vals[int(0.975 * len(vals)) - 1], 3)]


KEYS = ["conf", "g_mean", "g_share", "g_min", "combo"]
result = {}
for ds in SETS:
    print(f"\n=== {ds} ===   AUROC for 'verdict is correct' (0.5 = no signal)   |   accuracy when answering the top 60%")
    print(f"  {'method':17}{'n':>4}{'acc':>6}" + "".join(f"{k:>9}" for k in KEYS) + "   g_mean-conf CI   " + "".join(f"{k:>8}" for k in ["conf", "g_mean"]))
    result[ds] = {}
    pooled = []
    for m in METHODS:
        xs = items(ds, m)
        pooled += xs
        a = {k: auroc(xs, k) for k in KEYS}
        ci = boot_diff(xs, "g_mean", "conf")
        sa = {k: sel_acc(xs, k, 0.6) for k in ["conf", "g_mean"]}
        acc = sum(x["correct"] for x in xs) / len(xs)
        result[ds][m] = {"n": len(xs), "acc": acc, "auroc": a, "g_mean_minus_conf_ci": ci, "sel_acc_60": sa}
        print(f"  {m:17}{len(xs):4}{acc:6.2f}" + "".join(f"{a[k]:9.3f}" for k in KEYS) + f"   {str(ci):16}" + "".join(f"{sa[k]:8.2f}" for k in ["conf", "g_mean"]))
    a = {k: auroc(pooled, k) for k in KEYS}
    print(f"  {'all methods':17}{len(pooled):4}{sum(x['correct'] for x in pooled) / len(pooled):6.2f}" + "".join(f"{a[k]:9.3f}" for k in KEYS))
    result[ds]["pooled"] = {"n": len(pooled), "auroc": a}

    # H3 tests. Bootstrap resamples claims, keeping all four methods' answers for each claim together.
    by_claim = {}
    for m in METHODS:
        for i, x in enumerate(items(ds, m)):
            by_claim.setdefault(x["claim_i"], []).append(dict(x, method=m))
    claims = sorted(by_claim)
    blocked = lambda xs: [x for x in xs if x["g_share"] < 0.5]
    acc = lambda xs: sum(x["correct"] for x in xs) / len(xs) if xs else float("nan")
    rng = random.Random(42)
    au, bl, ab = [], [], []
    for _ in range(2000):
        s = [x for _ in claims for x in by_claim[claims[rng.randrange(len(claims))]]]
        au.append(auroc(s, "g_mean"))
        bl.append(acc(blocked(s)))
        ab.append(acc(blocked([x for x in s if x["method"] == "aev_mars"])) - acc([x for x in s if x["method"] == "aev_mars" and x["g_share"] >= 0.5]))
    ci = lambda v: [round(sorted(v)[int(0.025 * len(v))], 3), round(sorted(v)[int(0.975 * len(v)) - 1], 3)]
    every = [x for c in claims for x in by_claim[c]]
    aev = [x for x in every if x["method"] == "aev_mars"]
    h3 = {"pooled_auroc_g_mean": auroc(every, "g_mean"), "pooled_auroc_ci": ci(au),
          "blocked_n": len(blocked(every)), "blocked_acc": acc(blocked(every)), "blocked_acc_ci": ci(bl),
          "aev_blocked_n": len(blocked(aev)), "aev_blocked_minus_passed": acc(blocked(aev)) - acc([x for x in aev if x["g_share"] >= 0.5]),
          "aev_blocked_minus_passed_ci": ci([v for v in ab if v == v])}
    h3["H3a_confirmed"] = h3["pooled_auroc_ci"][1] < 0.65
    h3["H3b_confirmed"] = h3["blocked_acc_ci"][0] > 0.5
    result[ds]["H3"] = h3
    print(f"  H3a grounding AUROC (all methods) {h3['pooled_auroc_g_mean']:.3f} CI {h3['pooled_auroc_ci']} -> {'CONFIRMED (upper < 0.65)' if h3['H3a_confirmed'] else 'NOT confirmed'}")
    print(f"  H3b accuracy of answers the gate would block: {h3['blocked_acc']:.3f} (n={h3['blocked_n']}) CI {h3['blocked_acc_ci']} -> {'CONFIRMED (lower > 0.5)' if h3['H3b_confirmed'] else 'NOT confirmed'}")
    print(f"  AEV-MARS blocked minus passed accuracy: {h3['aev_blocked_minus_passed']:+.3f} (blocked n={h3['aev_blocked_n']}) CI {h3['aev_blocked_minus_passed_ci']}")
json.dump(result, open("grounding_signal_last.json", "w"), indent=1)
