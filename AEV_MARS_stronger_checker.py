"""Stronger grounding checkers on the saved outputs (review point A), plus the Mistral SC sentence repair (point D).
Plan fixed before running: PREREGISTRATION_confirm.md, entry of 23 November 2026. Post hoc; no new LLM outputs.
Usage: python AEV_MARS_stronger_checker.py PROJECT        (needs a CUDA GPU; about 4 GB is enough)
Writes PROJECT/stronger_checker_scores.json (every score) and PROJECT/stronger_checker.json (the analysis)."""
import json, os, random, re, sys, time
import torch
from transformers import AutoTokenizer, AutoModelForSequenceClassification

PROJ = sys.argv[1]
DEV = "cuda:0"
CLOCK = time.time()
J = lambda p: json.load(open(f"{PROJ}/{p}", encoding="utf-8"))
METHODS = ["rag_bm25", "rag_dense", "self_consistency", "aev_mars"]
FINAL = {"confirm": "AEV_MARS_Results_confirm/pubhealth_final.json", "pubhealth": "AEV_MARS_Results_v3/pubhealth_final.json",
         "climate_fever": "AEV_MARS_Results_v3/climate_fever_final.json", "scifact": "AEV_MARS_Results_v3/scifact_final.json",
         "model2": "AEV_MARS_Results_model2/pubhealth_final.json"}
robust = J("robust.json")
ROWS = {ds: robust[ds]["rows"] for ds in ["confirm", "pubhealth", "climate_fever", "scifact"]}
ROWS["model2"] = J("AEV_MARS_Results_model2/model2_scores.json")["model2"]["rows"]
FIN = {ds: J(p) for ds, p in FINAL.items()}
CHECKERS = {"s1": "MoritzLaurer/DeBERTa-v3-large-mnli-fever-anli-ling-wanli",  # large NLI model
            # checker trained for grounding documents; MINICHECK_DIR may point to a local copy of the same files
            "s2": os.environ.get("MINICHECK_DIR", "lytang/MiniCheck-DeBERTa-v3-Large")}
GATE_NAME = "cross-encoder/nli-deberta-v3-small"
EVAL_NAME = os.environ.get("EVAL1_DIR", "MoritzLaurer/DeBERTa-v3-base-mnli-fever-anli")  # may point to a local copy
CACHE_DIR = os.environ.get("CACHE_DIR", PROJ)  # each model's scores are saved here as soon as it finishes
assert torch.cuda.is_available(), "STOP: needs a CUDA GPU"

# ---- Sentence extraction: identical to AEV_MARS_robustness_check.py ----
_META_START = re.compile(r"^(the claim|this claim|claim\b|therefore|thus|hence|overall|in conclusion|in summary|based on|let'?s|to (determine|evaluate|verify)|analysis)", re.I)
_META_ANY = re.compile(r"\b(does not|doesn't|do not|did not) (mention|address|discuss|provide|state|directly)|\bno (direct )?evidence\b", re.I)
_ATTRIBUTION = re.compile(r"^(according to\s+)?(the\s+)?(evidence|source)\s*\d*\s*,?\s*((shows?|states?|indicates?|suggests?|reports?|demonstrates?|finds?|found|notes?)\s*(that\s*)?)?", re.I)
# The only repair for Mistral SC: a one-line answer "Verdict: X. <reasons>" keeps its reasons instead of being dropped.
_VERDICT_PREFIX = re.compile(r"^\W*verdict\s*:?\s*(SUPPORT|REFUTE|NEI|NOT ENOUGH INFO)\W*\s*", re.I)


def reasoning_sentences(text, repair=False):
    if repair:
        text = "\n".join(_VERDICT_PREFIX.sub("", l) if _VERDICT_PREFIX.match(l.strip()) else l for l in text.splitlines())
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


def evidence_windows(evidence):
    windows = []
    for text in evidence:
        sents = [s.strip() for s in re.split(r"(?<=[.!?])\s+", text) if s.strip()]
        windows += sents + [" ".join(sents[i:i + 2]) for i in range(len(sents) - 1)]
    return list(dict.fromkeys(windows))


def verdict_of(m, p):
    return (p.get("raw_verdict") or "NEI") if m == "aev_mars" else p.get("verdict", "NEI")


# ---- Collect every (premise, hypothesis) pair that will be scored ----
items = []   # one per answer that has checked sentences
for ds in FINAL:
    for m in METHODS:
        assert len(FIN[ds][m]) == len(ROWS[ds][m])
        for i, (f, r) in enumerate(zip(FIN[ds][m], ROWS[ds][m])):
            assert f["claim"] == r["claim"]
            p = f["pred"]
            ev = [str(t) for t in (p.get("evidence") or [])]
            v = verdict_of(m, p)
            ss = reasoning_sentences(str(p.get("reasoning") or ""))[:8] if ev and v != "NEI" else []
            assert len(ss) == len(r["g"]), f"STOP: sentence count differs from robust.json ({ds} {m} {i})"
            if ss:
                items.append({"ds": ds, "m": m, "i": i, "ev": ev, "ss": ss})
# Mistral SC with the one-line repair (needs gate and evaluator scores too, since none were saved for these sentences)
assert [f["claim"] for f in FIN["model2"]["self_consistency"]] == [f["claim"] for f in FIN["model2"]["aev_mars"]], "STOP: claim order differs"
repaired = []
for i, f in enumerate(FIN["model2"]["self_consistency"]):
    p = f["pred"]
    ev = [str(t) for t in (p.get("evidence") or [])]
    ss = reasoning_sentences(str(p.get("reasoning") or ""), repair=True)[:8] if ev else []
    m = re.match(_VERDICT_PREFIX, str(p.get("reasoning") or "").strip())
    chain_label = (m.group(1).upper().replace("NOT ENOUGH INFO", "NEI") if m else None)
    repaired.append({"i": i, "ev": ev, "ss": ss, "verdict": p.get("verdict", "NEI"), "chain_label": chain_label, "true": f["true"]})

print(f"answers with sentences: {len(items)}; repaired Mistral SC answers with sentences: {sum(bool(x['ss']) for x in repaired)}", flush=True)


def load(name):
    # The gate and first evaluator used the slow tokenizer in every saved run, so they keep it here.
    tok = AutoTokenizer.from_pretrained(name, use_fast=False) if name in (GATE_NAME, EVAL_NAME) else AutoTokenizer.from_pretrained(name)
    model = AutoModelForSequenceClassification.from_pretrained(name).to(DEV).eval()
    labels = {str(v).lower(): int(k) for k, v in model.config.id2label.items()}
    idx = labels.get("entailment", labels.get("supported", 1))  # MiniCheck uses label 1 = supported
    print(f"loaded {name}: labels {model.config.id2label}, scoring index {idx}", flush=True)
    return tok, model, idx


def run_pairs(name, pairs, batch=16):
    """Probability of entailment/support for each unique (premise, hypothesis) pair. Saved to CACHE_DIR when done,
    and read back on a rerun, so a later crash does not lose finished models."""
    import hashlib, pickle
    uniq = sorted(set(pairs), key=lambda x: len(x[0]) + len(x[1]))
    tag = hashlib.sha1(("\n".join(f"{a}\t{b}" for a, b in uniq) + name).encode("utf-8")).hexdigest()[:12]
    cache = f"{CACHE_DIR}/stronger_cache_{os.path.basename(name.rstrip('/'))}_{tag}.pkl"
    if os.path.exists(cache):
        print(f"  {name}: read {len(uniq)} saved scores from {cache}", flush=True)
        return pickle.load(open(cache, "rb"))
    tok, model, idx = load(name)
    out = {}
    for s in range(0, len(uniq), batch):
        b = uniq[s:s + batch]
        enc = tok([x[0] for x in b], [x[1] for x in b], return_tensors="pt", padding=True,
                  truncation="only_first", max_length=512).to(DEV)
        with torch.no_grad():
            probs = torch.softmax(model(**enc).logits.float(), -1)[:, idx].tolist()
        out.update(zip(b, probs))
        if s // batch % 200 == 0:
            print(f"  {name.split('/')[-1]}: {s + len(b)}/{len(uniq)} pairs ({(time.time() - CLOCK) / 60:.0f} min)", flush=True)
    del model
    torch.cuda.empty_cache()
    pickle.dump(out, open(cache, "wb"))
    print(f"  {name}: saved {len(out)} scores to {cache}", flush=True)
    return out


# ---- Score ----
sent_pairs = [(e, s) for it in items + [x for x in repaired if x["ss"]] for s in it["ss"] for e in it["ev"]]
ans_pairs = [(e, " ".join(it["ss"])) for it in items for e in it["ev"]]
# gate (windows) and first evaluator (passages) for the repaired Mistral SC sentences, plus a check on saved rows
check = [it for it in items if it["ds"] == "model2" and it["m"] == "aev_mars"][:25]
gate_pairs = [(w, s) for it in [x for x in repaired if x["ss"]] + check for s in it["ss"] for w in evidence_windows(it["ev"])]
GATE = run_pairs(GATE_NAME, gate_pairs, batch=32)
EVAL = run_pairs(EVAL_NAME, [(e, s) for it in [x for x in repaired if x["ss"]] + check for s in it["ss"] for e in it["ev"]], batch=32)
best = lambda table, prem, s: max(table[(e, s)] for e in prem) if prem else 0.0
diff_g = max(abs(best(GATE, evidence_windows(it["ev"]), s) - g) for it in check for s, g in zip(it["ss"], ROWS["model2"]["aev_mars"][it["i"]]["g"]))
diff_e = max(abs(best(EVAL, it["ev"], s) - e) for it in check for s, e in zip(it["ss"], ROWS["model2"]["aev_mars"][it["i"]]["e1"]))
print(f"CHECK rescoring saved Mistral AEV-MARS rows: largest gate gap {diff_g:.4f}, evaluator gap {diff_e:.4f} (should be < 0.01)", flush=True)
SCORES = {}
for key, name in CHECKERS.items():
    SCORES[key] = run_pairs(name, sent_pairs + ans_pairs)


per = {}
for it in items:
    per[(it["ds"], it["m"], it["i"])] = {k: [best(SCORES[k], it["ev"], s) for s in it["ss"]] for k in CHECKERS} | \
                                        {f"a{k[1]}": best(SCORES[k], it["ev"], " ".join(it["ss"])) for k in CHECKERS}
for x in repaired:
    x["g"] = [best(GATE, evidence_windows(x["ev"]), s) for s in x["ss"]]
    x["e1"] = [best(EVAL, x["ev"], s) for s in x["ss"]]
    for k in CHECKERS:
        x[k] = [best(SCORES[k], x["ev"], s) for s in x["ss"]]
json.dump({"per_answer": [{"ds": d, "m": m, "i": i, **v} for (d, m, i), v in per.items()],
           "repaired_mistral_sc": [{k: v for k, v in x.items() if k != "ev"} for x in repaired],
           "checks": {"gate_gap": diff_g, "eval_gap": diff_e},
           "checkers": {"s1": "MoritzLaurer/DeBERTa-v3-large-mnli-fever-anli-ling-wanli", "s2": "lytang/MiniCheck-DeBERTa-v3-Large"}},
          open(f"{PROJ}/stronger_checker_scores.json", "w", encoding="utf-8"))
print(f"scores saved ({(time.time() - CLOCK) / 60:.0f} min)", flush=True)

# ---- Analysis ----
mean = lambda v: sum(v) / len(v) if v else 0.0


def auroc(xs, key):
    pos = [x[key] for x in xs if x["ok"]]
    neg = [x[key] for x in xs if not x["ok"]]
    return sum((p > q) + 0.5 * (p == q) for p in pos for q in neg) / (len(pos) * len(neg)) if pos and neg else float("nan")


def ci(vals):
    v = sorted(x for x in vals if x == x)
    return [round(v[int(0.025 * len(v))], 3), round(v[int(0.975 * len(v)) - 1], 3)] if v else [float("nan")] * 2


def claim_samples(recs, boots=2000, seed=42):
    by = {}
    for x in recs:
        by.setdefault(x["claim_i"], []).append(x)
    keys, rng = sorted(by), random.Random(seed)
    return [[x for _ in keys for x in by[keys[rng.randrange(len(keys))]]] for _ in range(boots)]


acc = lambda xs: sum(x["ok"] for x in xs) / len(xs) if xs else float("nan")
result = {"checks": {"gate_gap": diff_g, "eval_gap": diff_e}, "sets": {}}
for ds in FINAL:
    recs = []
    for m in METHODS:
        for i, r in enumerate(ROWS[ds][m]):
            if r["verdict"] == "NEI":
                continue
            v = per.get((ds, m, i), {"s1": [], "s2": [], "a1": 0.0, "a2": 0.0})
            rec = {"m": m, "claim_i": i, "ok": r["verdict"] == r["true"], "g": r["g"], "e1": r.get("e1") or [],
                   "gate": mean(r["g"]), "a1": v["a1"], "a2": v["a2"]}
            for k in CHECKERS:
                rec[k] = v[k]
                rec[f"{k}_mean"] = mean(v[k])
                rec[f"{k}_share"] = sum(x >= 0.5 for x in v[k]) / len(v[k]) if v[k] else 0.0
            recs.append(rec)
    samples = claim_samples(recs)
    res = {"n": len(recs)}
    for key in ["gate", "s1_mean", "s2_mean", "a1", "a2"]:
        res[f"auroc_{key}"] = {"pooled": auroc(recs, key), "ci": ci([auroc(s, key) for s in samples]),
                               "per_method": {m: {"auroc": auroc([x for x in recs if x["m"] == m], key),
                                                  "ci": ci([auroc([x for x in s if x["m"] == m], key) for s in samples])} for m in METHODS}}
    for k in CHECKERS:
        blocked = lambda xs, k=k: [x for x in xs if x[f"{k}_share"] < 0.5]
        res[f"blocked_{k}"] = {"n": len(blocked(recs)), "acc": acc(blocked(recs)), "ci": ci([acc(blocked(s)) for s in samples]),
                               "passed_acc": acc([x for x in recs if x[f"{k}_share"] >= 0.5])}
        # Pruning by the paper's gate (threshold 0.5), judged by this checker: share of sentences it does not support
        res[f"pruning_judged_by_{k}"] = {}
        for m in METHODS:
            def h(xs, pruned, k=k, m=m):
                pairs = [(g, v) for x in xs if x["m"] == m for g, v in zip(x["g"], x[k])]
                pairs = [p for p in pairs if p[0] >= 0.5] if pruned else pairs
                return 1 - sum(v >= 0.5 for _, v in pairs) / len(pairs) if pairs else float("nan")
            res[f"pruning_judged_by_{k}"][m] = {"before": h(recs, False), "after": h(recs, True),
                                                "diff_ci": ci([h(s, True) - h(s, False) for s in samples])}
    if ds == "confirm":
        res["H3S"] = {k: {"a_confirmed": res[f"auroc_{k}_mean"]["ci"][1] < 0.65, "b_confirmed": res[f"blocked_{k}"]["ci"][0] > 0.5} for k in CHECKERS}
    result["sets"][ds] = res

# Mistral SC after the repair: H2-style comparison of "no supported sentence left" (gate, threshold 0.5)
def none_left_rate(rows):
    d = [r for r in rows if r["g"]]
    return sum(not any(v >= 0.5 for v in r["g"]) for r in d) / len(d) if d else float("nan")


aev_rows = ROWS["model2"]["aev_mars"]
for label, field in (("stored SC verdict", "verdict"), ("saved chain's own label", "chain_label")):
    sc_rows = [{"g": x["g"] if x[field] not in (None, "NEI") else []} for x in repaired]
    rng = random.Random(42)
    n = len(aev_rows)
    diffs = []
    for _ in range(2000):
        idx = [rng.randrange(n) for _ in range(n)]
        diffs.append(none_left_rate([aev_rows[i] for i in idx]) - none_left_rate([sc_rows[i] for i in idx]))
    result.setdefault("mistral_sc_repaired", {})[label] = {
        "sc_answers_with_sentences": sum(bool(r["g"]) for r in sc_rows), "aev_none_left": none_left_rate(aev_rows),
        "sc_none_left": none_left_rate(sc_rows), "diff_ci": ci(diffs)}
json.dump(result, open(f"{PROJ}/stronger_checker.json", "w", encoding="utf-8"), indent=1)

# ---- Print ----
for ds, res in result["sets"].items():
    print(f"\n=== {ds} ({res['n']} SUPPORT/REFUTE answers) ===")
    for key, label in [("gate", "paper's gate"), ("s1_mean", "large NLI, sentences"), ("s2_mean", "MiniCheck, sentences"),
                       ("a1", "large NLI, whole explanation"), ("a2", "MiniCheck, whole explanation")]:
        a = res[f"auroc_{key}"]
        print(f"  AUROC {label:29} {a['pooled']:.3f} {a['ci']}   per method: " + ", ".join(f"{m} {v['auroc']:.3f}" for m, v in a["per_method"].items()))
    for k in CHECKERS:
        b = res[f"blocked_{k}"]
        print(f"  blocked by a {k} gate: n={b['n']} accuracy {b['acc']:.3f} {b['ci']}  (passed {b['passed_acc']:.3f})")
        print(f"  pruning judged by {k}: " + ", ".join(f"{m} {v['before']:.3f}->{v['after']:.3f} {v['diff_ci']}" for m, v in res[f"pruning_judged_by_{k}"].items()))
    if "H3S" in res:
        print("  H3S (fixed in advance):", res["H3S"])
print("\nMistral SC after the one-line repair (post hoc):")
for label, v in result["mistral_sc_repaired"].items():
    print(f"  using {label}: SC answers with sentences {v['sc_answers_with_sentences']}, none left AEV {v['aev_none_left']:.3f} vs SC {v['sc_none_left']:.3f}, diff CI {v['diff_ci']}")
print(f"\nDONE in {(time.time() - CLOCK) / 60:.0f} min")
