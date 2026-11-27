# AEV-MARS step 1 diagnostic. Reads saved v3 outputs only. Writes /kaggle/working/diag.json
import glob, json, os, re, subprocess, sys
ROOT, WORK = "/kaggle/input", "/kaggle/working"
hits = glob.glob(f"{ROOT}/**/results_v3/scifact_final.json", recursive=True)
assert hits, "STOP: add the newest aev1v3 output as an input"
FOLDER = os.path.dirname(hits[0])
BASE = os.path.dirname(FOLDER)
CLIP = 1500

# MODEL START
import torch
subprocess.run([sys.executable, "-m", "pip", "install", "-q", "sentencepiece", "protobuf"])
from transformers import AutoTokenizer, AutoModelForSequenceClassification
assert torch.cuda.is_available(), "STOP: turn on GPU T4"

def load(name):
    tok = AutoTokenizer.from_pretrained(name, use_fast=False)
    model = AutoModelForSequenceClassification.from_pretrained(name).to("cuda:0").eval()
    ent = {k.lower(): v for v, k in model.config.id2label.items()}["entailment"]
    return tok, model, ent

GATE = load("cross-encoder/nli-deberta-v3-small")
EVAL = load("MoritzLaurer/DeBERTa-v3-base-mnli-fever-anli")

def entailed(nli, premises, hypothesis, size):
    tok, model, ent = nli
    best = 0.0
    for s in range(0, len(premises), size):
        batch = premises[s:s + size]
        enc = tok(batch, [hypothesis] * len(batch), return_tensors="pt", padding=True,
                  truncation="only_first", max_length=512).to("cuda:0")
        with torch.no_grad():
            best = max(best, torch.softmax(model(**enc).logits, -1)[:, ent].max().item())
    return best >= 0.5
# MODEL END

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

def evidence_windows(evidence):
    windows = []
    for text in evidence:
        sents = [s.strip() for s in re.split(r"(?<=[.!?])\s+", text) if s.strip()]
        windows += sents + [" ".join(sents[i:i + 2]) for i in range(len(sents) - 1)]
    return list(dict.fromkeys(windows))

cache = {}
def judge(sentence, evidence):
    key = (sentence, tuple(evidence))
    if key not in cache:
        cache[key] = (entailed(GATE, evidence_windows(evidence), sentence, 32), entailed(EVAL, list(evidence), sentence, 32))
    return cache[key]

LABELS = ["SUPPORT", "REFUTE", "NEI"]
def f1s(gold, pred):
    out = []
    for l in LABELS:
        tp = sum(a == l and b == l for a, b in zip(gold, pred))
        wrong = sum((a == l) != (b == l) for a, b in zip(gold, pred))
        out.append(2 * tp / (2 * tp + wrong) if tp + wrong else 0.0)
    return out

def summary(gold, pred, sents):
    """sents: per claim, evaluator True/False for each sentence that counts."""
    ans = [i for i, p in enumerate(pred) if p != "NEI"]
    n = sum(len(sents[i]) for i in ans)
    sup = sum(sum(sents[i]) for i in ans)
    real = [i for i, g in enumerate(gold) if g != "NEI"]
    both = [i for i in real if pred[i] == gold[i] and sents[i] and sum(sents[i]) / len(sents[i]) >= 0.5]
    strict = [i for i in both if all(sents[i])]
    f = f1s(gold, pred)
    return {"acc": sum(a == b for a, b in zip(gold, pred)) / len(gold), "f1": sum(f) / 3, "f1_refute": f[1],
            "asserted": len(ans), "halluc": 1 - sup / n if n else None,
            "correct_grounded": len(both) / len(real), "correct_all_sentences": len(strict) / len(real)}

def gold_docs(ds):
    """Returns {claim: gold evidence, clipped the way the pipeline clips it}."""
    import pandas as pd
    gold = {}
    if ds == "scifact":
        rows = [json.loads(l) for l in open(f"{BASE}/data/scifact/corpus.jsonl", encoding="utf-8") if l.strip()]
        corpus = {str(d["doc_id"]): d.get("abstract", []) for d in rows}
        cut_any = cut_all = total = 0
        for l in open(f"{BASE}/data/scifact/claims_dev.jsonl", encoding="utf-8"):
            if not l.strip():
                continue
            c = json.loads(l)
            ev = c.get("evidence") or {}
            if not ev:
                continue
            gold[c["claim"]] = [" ".join(corpus[k])[:CLIP] for k in ev if k in corpus]
            offsets = []
            for k, sets in ev.items():
                abstract = corpus.get(k, [])
                starts = [sum(len(s) + 1 for s in abstract[:i]) for i in range(len(abstract))]
                offsets += [starts[i] for r in sets for i in r.get("sentences", []) if i < len(starts)]
            if offsets:
                total += 1
                cut_any += max(offsets) >= CLIP
                cut_all += min(offsets) >= CLIP
        print(f"  SciFact rationale past {CLIP} chars: some cut {cut_any}/{total}, all cut {cut_all}/{total}")
    elif ds == "pubhealth":
        clean = lambda t: re.sub(r'"+', '"', str(t)).strip().strip('"').strip()
        df = pd.read_parquet(f"{BASE}/data/pubhealth/test.parquet")
        a, b = ("claim", "explanation") if "claim" in df.columns else ("text_1", "text_2")
        for x, y in zip(df[a], df[b]):
            gold[clean(x)] = [clean(y)[:CLIP]]
    else:
        df = pd.read_parquet(f"{BASE}/data/climate_fever/test.parquet")
        for claim, evs in zip(df["claim"], df["evidences"]):
            gold[claim] = [str(e.get("evidence") or e.get("evidence_text") or "")[:CLIP] for e in evs]
    return gold

METHODS = ["rag_bm25", "rag_dense", "self_consistency", "mad", "aev_raw"]
store = {}
for ds in ["scifact", "pubhealth", "climate_fever"]:
    data = json.load(open(f"{FOLDER}/{ds}_final.json", encoding="utf-8"))
    print(f"\n=== {ds.upper()} ===", flush=True)
    per = {}
    for m in METHODS:
        src = data["aev_mars"] if m == "aev_raw" else data[m]
        rows = []
        for x in src:
            p = x["pred"]
            ev = p.get("evidence") or []
            verdict = (p.get("raw_verdict") or "NEI") if m == "aev_raw" else p.get("verdict", "NEI")
            ss = reasoning_sentences(p.get("reasoning") or "")[:8] if ev else []
            pairs = [judge(s, ev) for s in ss]
            rows.append({"claim": x["claim"], "true": x["true"], "verdict": verdict, "conf": float(p.get("confidence") or 0),
                         "gate": [bool(a) for a, _ in pairs], "eval": [bool(b) for _, b in pairs]})
        per[m] = rows
        print(f"  scored {m}", flush=True)
    a = [(r, x["pred"]["gate_grounding"]) for r, x in zip(per["aev_raw"], data["aev_mars"]) if x["pred"].get("gate_grounding")]
    same = sum(sum(r["gate"]) == g["supported"] and len(r["gate"]) == g["checked"] for r, g in a)
    print(f"  CHECK gate matches saved run: {same}/{len(a)}")
    final = data["aev_mars"]
    gold = [x["true"] for x in final]
    table = {"aev_final": summary(gold, [x["pred"].get("verdict", "NEI") for x in final], [r["eval"] for r in per["aev_raw"]])}
    for m in METHODS:
        rows = per[m]
        pred = [r["verdict"] for r in rows]
        ok = [bool(r["gate"]) and sum(r["gate"]) / len(r["gate"]) >= 0.5 for r in rows]
        table[m + " plain"] = summary(gold, pred, [r["eval"] for r in rows])
        table[m + " +gate"] = summary(gold, [p if o else "NEI" for p, o in zip(pred, ok)], [r["eval"] for r in rows])
        table[m + " +prune"] = summary(gold, pred, [[e for g, e in zip(r["gate"], r["eval"]) if g] for r in rows])
    rows = per["self_consistency"]
    ok = [bool(r["gate"]) and sum(r["gate"]) / len(r["gate"]) >= 0.5 and r["conf"] > 0.99 for r in rows]
    table["self_consistency +gate+3of3"] = summary(gold, [r["verdict"] if o else "NEI" for r, o in zip(rows, ok)], [r["eval"] for r in rows])
    print(f"  {'variant':32}{'Acc':>7}{'F1':>7}{'RefF1':>7}{'Assert':>7}{'Halluc':>8}{'C&G':>7}{'C&Gall':>8}")
    for k, v in table.items():
        h = f"{v['halluc']:.3f}" if v["halluc"] is not None else "n/a"
        print(f"  {k:32}{v['acc']:7.3f}{v['f1']:7.3f}{v['f1_refute']:7.3f}{v['asserted']:7d}{h:>8}{v['correct_grounded']:7.3f}{v['correct_all_sentences']:8.3f}")

    print("  Equal number of assertions, best gate share first (precision/halluc)")
    for k in [int(len(gold) * s) for s in (0.2, 0.3, 0.4)]:
        line = f"  k={k:3}:"
        for m in METHODS:
            ans = [r for r in per[m] if r["verdict"] != "NEI" and r["gate"]]
            ans.sort(key=lambda r: (-sum(r["gate"]) / len(r["gate"]), -r["conf"]))
            if len(ans) < k:
                line += f"  {m[:8]} n/a"
                continue
            top = ans[:k]
            n = sum(len(r["eval"]) for r in top)
            line += f"  {m[:8]} {sum(r['verdict'] == r['true'] for r in top) / k:.2f}/{1 - sum(sum(r['eval']) for r in top) / n:.2f}"
        print(line)

    try:
        docs = gold_docs(ds)
        print("  Retrieval: claims with a gold document in the evidence")
        for m in ["rag_bm25", "rag_dense", "aev_mars"]:
            have = [(x, docs[x["claim"]]) for x in data[m] if docs.get(x["claim"])]
            hit = [any(g in (x["pred"].get("evidence") or []) for g in gs) for x, gs in have]
            print(f"    {m:12} {sum(hit)}/{len(hit)} = {sum(hit) / max(len(hit), 1):.3f}")
        dense = {x["claim"]: x["pred"].get("evidence") or [] for x in data["rag_dense"]}
        have = [(x, docs[x["claim"]]) for x in data["aev_mars"] if docs.get(x["claim"])]
        lost = sum(any(g in dense[x["claim"]] for g in gs) and not any(g in x["pred"]["evidence"] for g in gs) for x, gs in have)
        print(f"    gold found by Dense but missing from AEV evidence: {lost}")
        for name, want in (("gold in AEV evidence", True), ("gold not in AEV evidence", False)):
            s = [x for x, gs in have if any(g in x["pred"]["evidence"] for g in gs) == want]
            acc = sum(x["pred"].get("raw_verdict") == x["true"] for x in s) / max(len(s), 1)
            nei = sum(x["pred"].get("raw_verdict") == "NEI" for x in s) / max(len(s), 1)
            print(f"    {name}: {len(s)} claims, raw accuracy {acc:.3f}, raw NEI {nei:.3f}")
    except Exception as e:
        print("  Retrieval check failed:", repr(e))
    store[ds] = {"table": table, "per": per}
    json.dump(store, open(f"{WORK}/diag.json", "w"))
print("\nDONE")
