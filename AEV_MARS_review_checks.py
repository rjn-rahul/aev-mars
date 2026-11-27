"""Offline checks asked for by the Q1 readiness review (23 Nov 2026). No GPU, no LLM.
Usage: python -I AEV_MARS_review_checks.py PROJECT
Reads robust.json, AEV_MARS_Results_model2/model2_scores.json and the saved *_final.json files.
Writes review_checks.json.

Part 1 (review point F): AUROC of each grounding score and of the method's own confidence,
        per method, with 95% bootstrap intervals over claims (2,000 resamples, seed 42).
Part 2 (review point B): what is left of an explanation after pruning, and a fallback rule
        (keep the single best-grounded sentence when pruning would remove all of them).
All of this is post hoc: it re-analyses saved outputs and changes no verdict."""
import json, random, re, sys

PROJ = sys.argv[1]
J = lambda p: json.load(open(f"{PROJ}/{p}", encoding="utf-8"))
METHODS = ["rag_bm25", "rag_dense", "self_consistency", "aev_mars"]
FINAL = {"confirm": "AEV_MARS_Results_confirm/pubhealth_final.json", "pubhealth": "AEV_MARS_Results_v3/pubhealth_final.json",
         "climate_fever": "AEV_MARS_Results_v3/climate_fever_final.json", "scifact": "AEV_MARS_Results_v3/scifact_final.json",
         "model2": "AEV_MARS_Results_model2/pubhealth_final.json"}
robust = J("robust.json")
ROWS = {ds: robust[ds]["rows"] for ds in ["confirm", "pubhealth", "climate_fever", "scifact"]}
ROWS["model2"] = J("AEV_MARS_Results_model2/model2_scores.json")["model2"]["rows"]

# Same sentence extraction as the gate (copied from AEV_MARS_robustness_check.py), used only to count words.
_META_START = re.compile(r"^(the claim|this claim|claim\b|therefore|thus|hence|overall|in conclusion|in summary|based on|let'?s|to (determine|evaluate|verify)|analysis)", re.I)
_META_ANY = re.compile(r"\b(does not|doesn't|do not|did not) (mention|address|discuss|provide|state|directly)|\bno (direct )?evidence\b", re.I)
_ATTRIBUTION = re.compile(r"^(according to\s+)?(the\s+)?(evidence|source)\s*\d*\s*,?\s*((shows?|states?|indicates?|suggests?|reports?|demonstrates?|finds?|found|notes?)\s*(that\s*)?)?", re.I)


def reasoning_sentences(text):
    sentences = []
    for line in re.sub(r"\s*\[\d+\]", "", text).splitlines():
        line = re.sub(r"[*#`]", "", line).strip()
        line = re.sub(r"^\W*(step\s*)?\d*\W*(reasoning\s*:)?\s*", "", line, flags=re.I)
        if not line or re.match(r"^(verdict|confidence)\b", line, re.I):
            continue
        for sent in re.split(r"(?<=[.!?])\s+", line):
            sent = sent.strip()
            if _META_START.match(sent) or _META_ANY.search(sent):
                continue
            sent = _ATTRIBUTION.sub("", sent).strip()
            if len(sent.split()) >= 5:
                sentences.append(sent)
    return sentences


def num(v):
    try:
        return float(v)
    except (TypeError, ValueError):
        return 0.0


def mean(v):
    return sum(v) / len(v) if v else 0.0


def auroc(xs, key):
    pos = [x[key] for x in xs if x["ok"]]
    neg = [x[key] for x in xs if not x["ok"]]
    if not pos or not neg:
        return float("nan")
    return sum((p > q) + 0.5 * (p == q) for p in pos for q in neg) / (len(pos) * len(neg))


def ci(vals):
    v = sorted(x for x in vals if x == x)
    return [round(v[int(0.025 * len(v))], 3), round(v[int(0.975 * len(v)) - 1], 3)]


def records(ds):
    """One record per SUPPORT/REFUTE answer, with its claim index, as in AEV_MARS_paper_numbers.py."""
    fin, rows = J(FINAL[ds]), ROWS[ds]
    recs = []
    for m in METHODS:
        assert len(fin[m]) == len(rows[m]) and all(f["claim"] == r["claim"] for f, r in zip(fin[m], rows[m])), (ds, m)
        for i, (f, r) in enumerate(zip(fin[m], rows[m])):
            if r["verdict"] == "NEI":
                continue
            e2 = r.get("e2") or []
            recs.append({"m": m, "claim_i": i, "ok": r["verdict"] == r["true"], "conf": num(f["pred"].get("confidence")),
                         "gate": mean(r["g"]), "e1": mean(r.get("e1") or []),
                         "e2": float("nan") if None in e2 or "e2" not in r else mean(e2)})
    return recs


KEYS = ["gate", "e1", "e2", "conf"]
out = {"auroc": {}, "quality": {}}

# ---- Part 1: per-method AUROC with claim-bootstrap intervals ----
print("PART 1. AUROC for 'verdict is correct' (0.5 = no signal), 95% CI over claims")
for ds in FINAL:
    recs = records(ds)
    keys = [k for k in KEYS if all(x[k] == x[k] for x in recs)]
    by_claim = {}
    for x in recs:
        by_claim.setdefault(x["claim_i"], []).append(x)
    claims = sorted(by_claim)
    rng = random.Random(42)
    samples = [[x for _ in claims for x in by_claim[claims[rng.randrange(len(claims))]]] for _ in range(2000)]
    res = {}
    for group in METHODS + ["pooled"]:
        pick = (lambda xs: xs) if group == "pooled" else (lambda xs, g=group: [x for x in xs if x["m"] == g])
        sel = pick(recs)
        res[group] = {"n": len(sel), "acc": mean([x["ok"] for x in sel])}
        for k in keys:
            res[group][k] = {"auroc": auroc(sel, k), "ci": ci([auroc(pick(s), k) for s in samples])}
    out["auroc"][ds] = res
    print(f"\n  {ds}   (scores: {', '.join(keys)})")
    for group, v in res.items():
        print(f"    {group:17} n={v['n']:4} acc={v['acc']:.2f}  " + "  ".join(f"{k} {v[k]['auroc']:.3f} {v[k]['ci']}" for k in keys))

# ---- Part 2: what pruning leaves, and a keep-the-best-sentence fallback ----
print("\nPART 2. Explanations after pruning (gate threshold 0.5), SUPPORT/REFUTE answers with checked sentences")
for ds in FINAL:
    fin, rows = J(FINAL[ds]), ROWS[ds]
    res = {}
    for m in METHODS:
        n = full = none = sents = kept = words = words_kept = 0
        judged = {"e1": [0, 0, 0, 0, 0, 0], "e2": [0, 0, 0, 0, 0, 0]}  # all n, all sup, pruned n, pruned sup, fallback n, fallback sup
        mismatch = 0
        for f, r in zip(fin[m], rows[m]):
            g = r["g"]
            if not g:
                continue
            p = f["pred"]
            ss = reasoning_sentences(str(p.get("reasoning") or ""))[:8]
            if len(ss) != len(g):
                mismatch += 1
                ss = None
            n += 1
            keep = [v >= 0.5 for v in g]
            sents += len(g)
            kept += sum(keep)
            full += all(keep)
            none += not any(keep)
            if ss:
                w = [len(s.split()) for s in ss]
                words += sum(w)
                words_kept += sum(x for x, k in zip(w, keep) if k)
            best = max(range(len(g)), key=lambda i: g[i])
            for j in ("e1", "e2"):
                e = r.get(j) or []
                if not e or None in e:
                    continue
                t = judged[j]
                t[0] += len(e)
                t[1] += sum(v >= 0.5 for v in e)
                t[2] += sum(keep)
                t[3] += sum(v >= 0.5 for v, k in zip(e, keep) if k)
                if not any(keep):
                    t[4] += 1
                    t[5] += e[best] >= 0.5
        h = {}
        for j, t in judged.items():
            if t[0]:
                h[j] = {"halluc_all": 1 - t[1] / t[0], "halluc_pruned": 1 - t[3] / t[2] if t[2] else float("nan"),
                        "halluc_pruned_plus_fallback": 1 - (t[3] + t[5]) / (t[2] + t[4]) if t[2] + t[4] else float("nan"),
                        "fallback_n": t[4], "fallback_supported": t[5] / t[4] if t[4] else float("nan")}
        res[m] = {"answers": n, "sentences_per_answer": sents / n if n else float("nan"),
                  "kept_per_answer": kept / n if n else float("nan"), "sentences_kept": kept / sents if sents else float("nan"),
                  "words_kept": words_kept / words if words else float("nan"), "fully_kept": full / n if n else float("nan"),
                  "none_left": none / n if n else float("nan"), "word_count_mismatch": mismatch, "judged": h}
    out["quality"][ds] = res
    print(f"\n  {ds}")
    print(f"    {'method':17}{'answers':>8}{'sent/ans':>9}{'kept/ans':>9}{'sent kept':>10}{'words kept':>11}{'all kept':>9}{'none left':>10}   fallback: n, best sentence supported (e1, e2)")
    for m, v in res.items():
        fb = v["judged"].get("e1", {})
        fb2 = v["judged"].get("e2", {})
        print(f"    {m:17}{v['answers']:8}{v['sentences_per_answer']:9.2f}{v['kept_per_answer']:9.2f}{v['sentences_kept']:10.0%}{v['words_kept']:11.0%}"
              f"{v['fully_kept']:9.0%}{v['none_left']:10.1%}   {fb.get('fallback_n', 0)}, {fb.get('fallback_supported', float('nan')):.0%}, {fb2.get('fallback_supported', float('nan')):.0%}"
              f"   halluc e1 all/pruned/+fallback {fb.get('halluc_all', float('nan')):.3f}/{fb.get('halluc_pruned', float('nan')):.3f}/{fb.get('halluc_pruned_plus_fallback', float('nan')):.3f}"
              + (f"  [{v['word_count_mismatch']} word-count mismatches]" if v["word_count_mismatch"] else ""))

json.dump(out, open(f"{PROJ}/review_checks.json", "w", encoding="utf-8"), indent=1)
print("\nsaved review_checks.json")
