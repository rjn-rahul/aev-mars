# AEV-MARS robustness check: a second evaluator and three gate thresholds.
# Reads saved outputs only (no LLM). Writes /kaggle/working/robust.json
import glob, json, os, random, re, subprocess, sys, time
ROOT, WORK, DEVICE = "/kaggle/input", "/kaggle/working", "cuda:0"
CLOCK = time.time()
METHODS = ["rag_bm25", "rag_dense", "self_consistency", "aev_mars"]

# ---- Inputs are checked first, so a missing input stops in seconds ----
v3_hits = glob.glob(f"{ROOT}/**/results_v3/scifact_final.json", recursive=True)
assert v3_hits, "STOP: add the newest aev1v3 output as an input"
V3 = os.path.dirname(v3_hits[0])
confirm_hits = (glob.glob(f"{ROOT}/**/confirm_pubhealth_final.json", recursive=True)
                + glob.glob(f"{ROOT}/**/results_confirm/pubhealth_final.json", recursive=True))
assert confirm_hits, "STOP: add the aev-confirm-results dataset as an input"
FILES = {"scifact": f"{V3}/scifact_final.json", "pubhealth": f"{V3}/pubhealth_final.json",
         "climate_fever": f"{V3}/climate_fever_final.json", "confirm": confirm_hits[0]}
DATA = {}
for _name, _path in FILES.items():
    with open(_path, encoding="utf-8") as _fh:
        DATA[_name] = json.load(_fh)
    assert all(m in DATA[_name] and len(DATA[_name][m]) == len(DATA[_name]["aev_mars"]) for m in METHODS), f"STOP: unexpected file for {_name}"
_seen = {x["claim"] for x in DATA["pubhealth"]["aev_mars"]}
assert len(DATA["confirm"]["aev_mars"]) == 300 and not any(x["claim"] in _seen for x in DATA["confirm"]["aev_mars"]), "STOP: the confirm file is not the fresh-claim run"
print("Inputs OK:", {k: len(v["aev_mars"]) for k, v in DATA.items()}, flush=True)

# MODEL START
import torch
subprocess.run([sys.executable, "-m", "pip", "install", "-q", "sentencepiece", "protobuf"])
from transformers import AutoTokenizer, AutoModelForSequenceClassification
assert torch.cuda.is_available(), "STOP: turn on GPU T4"


def load(name, slow_tokenizer):
    tok = AutoTokenizer.from_pretrained(name, use_fast=False) if slow_tokenizer else AutoTokenizer.from_pretrained(name)
    model = AutoModelForSequenceClassification.from_pretrained(name).to(DEVICE).eval()
    ent = {str(label).lower(): int(idx) for idx, label in model.config.id2label.items()}["entailment"]
    return tok, model, ent


GATE = load("cross-encoder/nli-deberta-v3-small", True)
EVAL = load("MoritzLaurer/DeBERTa-v3-base-mnli-fever-anli", True)
SECOND, SECOND_NAME = None, "none"
for _candidate in ["facebook/bart-large-mnli", "FacebookAI/roberta-large-mnli"]:
    try:
        SECOND, SECOND_NAME = load(_candidate, False), _candidate
        break
    except Exception as _err:
        print(f"Could not load {_candidate}: {_err!r}", flush=True)
print("Second evaluator:", SECOND_NAME, flush=True)


def entail_prob(nli, premises, hypothesis, size):
    """Highest entailment probability of the hypothesis over the premises."""
    tok, model, ent = nli
    best = 0.0
    for s in range(0, len(premises), size):
        batch = premises[s:s + size]
        enc = tok(batch, [hypothesis] * len(batch), return_tensors="pt", padding=True,
                  truncation="only_first", max_length=512).to(DEVICE)
        with torch.no_grad():
            best = max(best, torch.softmax(model(**enc).logits, -1)[:, ent].max().item())
    return best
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


def score(sentence, evidence):
    """Returns (gate, first evaluator, second evaluator) entailment probabilities for one sentence."""
    global SECOND
    key = (sentence, tuple(evidence))
    if key not in cache:
        windows = evidence_windows(evidence)
        g = entail_prob(GATE, windows, sentence, 32) if windows else 0.0
        e1 = entail_prob(EVAL, list(evidence), sentence, 32)
        e2 = None
        if SECOND is not None:
            try:
                e2 = entail_prob(SECOND, list(evidence), sentence, 8)
            except Exception as err:
                print(f"WARNING: the second evaluator failed and is switched off: {err!r}", flush=True)
                SECOND = None
        cache[key] = (g, e1, e2)
    return cache[key]


def build_rows(data):
    """Scores the reasoning sentences of every SUPPORT/REFUTE answer. AEV-MARS uses its verdict before the gate."""
    rows = {}
    for m in METHODS:
        rows[m] = []
        for x in data[m]:
            p = x["pred"]
            ev = [str(t) for t in (p.get("evidence") or [])]
            verdict = (p.get("raw_verdict") or "NEI") if m == "aev_mars" else p.get("verdict", "NEI")
            ss = reasoning_sentences(str(p.get("reasoning") or ""))[:8] if ev and verdict != "NEI" else []
            sc = [score(s, ev) for s in ss]
            rows[m].append({"claim": x["claim"], "true": x["true"], "verdict": verdict,
                            "g": [a for a, _, _ in sc], "e1": [b for _, b, _ in sc], "e2": [c for _, _, c in sc]})
        print(f"  scored {m} ({(time.time() - CLOCK) / 60:.0f} min so far)", flush=True)
    return rows


def halluc(rows, idx, judge, t=None):
    """Share of sentences the judge does not support. With t, only sentences the gate keeps at threshold t count."""
    n = s = 0
    for i in idx:
        r = rows[i]
        for g, e in zip(r["g"], r[judge]):
            if t is None or g >= t:
                n += 1
                s += e >= 0.5
    return 1 - s / n if n else float("nan")


def none_left(rows, idx, key, t):
    """Among answers with checked sentences, the share where no sentence reaches t on this score."""
    d = [rows[i] for i in idx if rows[i]["g"]]
    return sum(not any(v >= t for v in r[key]) for r in d) / len(d) if d else float("nan")


def boot(n, stat, boots=2000, seed=42):
    rng = random.Random(seed)
    vals = sorted(v for v in (stat([rng.randrange(n) for _ in range(n)]) for _ in range(boots)) if v == v)
    if not vals:
        return [float("nan"), float("nan")]
    return [round(vals[int(0.025 * len(vals))], 3), round(vals[int(0.975 * len(vals)) - 1], 3)]


def agreement(a, b):
    n = len(a)
    if not n:
        return float("nan"), float("nan")
    po = sum(x == y for x, y in zip(a, b)) / n
    pa, pb = sum(a) / n, sum(b) / n
    pe = pa * pb + (1 - pa) * (1 - pb)
    return po, ((po - pe) / (1 - pe) if pe < 1 else float("nan"))


EXPECTED = {"scifact": {"rag_bm25": 0.2202, "rag_dense": 0.2279, "self_consistency": 0.2232, "aev_mars": 0.2052},
            "pubhealth": {"rag_bm25": 0.3299, "rag_dense": 0.3302, "self_consistency": 0.3571, "aev_mars": 0.2029},
            "climate_fever": {"rag_bm25": 0.5452, "rag_dense": 0.4411, "self_consistency": 0.6190, "aev_mars": 0.4096},
            "confirm": {"rag_bm25": 0.3313, "rag_dense": 0.2759, "self_consistency": 0.3380, "aev_mars": 0.2102}}
TITLES = {"scifact": "SCIFACT (v3 claims, exploratory)", "pubhealth": "PUBHEALTH (v3 claims, exploratory)",
          "climate_fever": "CLIMATE_FEVER (v3 claims, exploratory)", "confirm": "CONFIRM (fresh PubHealth claims)"}


def report(name, rows, saved):
    n = len(rows["aev_mars"])
    every = list(range(n))
    has2 = all(v is not None for m in METHODS for r in rows[m] for v in r["e2"])
    out = {"second_evaluator": SECOND_NAME if has2 else None, "checks": {}, "second": {}, "thresholds": {}}
    print(f"\n=== {TITLES[name]} ===")

    pairs = [(r, x["pred"]["gate_grounding"]) for r, x in zip(rows["aev_mars"], saved["aev_mars"])
             if x["pred"].get("gate_grounding") and r["verdict"] != "NEI"]
    same = sum(len(r["g"]) == g["checked"] and sum(v >= 0.5 for v in r["g"]) == g["supported"] for r, g in pairs)
    worst = max(abs(halluc(rows[m], every, "e1") - EXPECTED[name][m]) for m in METHODS)
    out["checks"] = {"gate_same": same, "gate_total": len(pairs), "evaluator_max_diff": worst}
    print(f"  CHECK gate matches saved run: {same}/{len(pairs)}")
    print(f"  CHECK first evaluator matches earlier results: {'OK' if worst < 0.005 else 'DIFFERENT, tell Claude'} (largest gap {worst:.4f})")

    a, b = rows["aev_mars"], rows["self_consistency"]
    judges = [("e1", "first evaluator")] + ([("e2", "second evaluator")] if has2 else [])

    print(f"\n  A. Second evaluator: {SECOND_NAME if has2 else 'not available'}")
    if has2:
        flat = [(g >= 0.5, x >= 0.5, y >= 0.5) for m in METHODS for r in rows[m] for g, x, y in zip(r["g"], r["e1"], r["e2"])]
        for label, i, j in (("first vs second evaluator", 1, 2), ("gate vs first evaluator", 0, 1), ("gate vs second evaluator", 0, 2)):
            po, kappa = agreement([f[i] for f in flat], [f[j] for f in flat])
            out["second"][label] = {"agreement": po, "kappa": kappa}
            print(f"    {label:26} agree {po:.0%}  kappa {kappa:.2f}  ({len(flat)} sentences)")
    print(f"    {'method':18}" + "".join(f"{'halluc ' + j:>12}{'pruned ' + j:>12}{'change CI ' + j:>20}" for j, _ in judges))
    for m in METHODS:
        rr = rows[m]
        line = f"    {m:18}"
        for j, _ in judges:
            plain, pruned = halluc(rr, every, j), halluc(rr, every, j, 0.5)
            ci = boot(n, lambda idx: halluc(rr, idx, j, 0.5) - halluc(rr, idx, j))
            out["second"][f"{m} {j}"] = {"halluc": plain, "pruned": pruned, "ci": ci, "lower": ci[1] < 0}
            line += f"{plain:12.3f}{pruned:12.3f}{str(ci):>20}"
        print(line)
    print("    Answers with no supported sentence, AEV-MARS vs Self-Consistency")
    for key, label in [("g", "gate")] + judges:
        va, vb = none_left(a, every, key, 0.5), none_left(b, every, key, 0.5)
        ci = boot(n, lambda idx: none_left(a, idx, key, 0.5) - none_left(b, idx, key, 0.5))
        out["second"][f"none_supported {key}"] = {"aev": va, "sc": vb, "ci": ci, "lower": ci[1] < 0}
        print(f"      judged by {label:17} AEV {va:.3f}  SC {vb:.3f}  diff CI {ci}  -> {'AEV lower' if ci[1] < 0 else 'no clear difference'}")

    print("\n  B. Gate threshold (0.5 is the setting used in the paper)")
    for t in (0.3, 0.5, 0.7):
        block = {}
        print(f"    threshold {t}:  {'method':18}{'kept':>7}{'none left':>11}" + "".join(f"{'pruned ' + j:>12}" for j, _ in judges))
        for m in METHODS:
            rr = rows[m]
            total = sum(len(r["g"]) for r in rr)
            kept = sum(g >= t for r in rr for g in r["g"]) / total if total else float("nan")
            block[m] = {"kept": kept, "none_left": none_left(rr, every, "g", t)}
            line = f"                    {m:18}{kept:7.0%}{block[m]['none_left']:11.1%}"
            for j, _ in judges:
                block[m][f"pruned {j}"] = halluc(rr, every, j, t)
                ci = boot(n, lambda idx: halluc(rr, idx, j, t) - halluc(rr, idx, j))
                block[m][f"lower {j}"] = ci[1] < 0
                line += f"{block[m][f'pruned {j}']:12.3f}"
            print(line)
        for j, label in judges:
            wins = sum(block[m][f"lower {j}"] for m in METHODS)
            print(f"      pruning lowers hallucination ({label}): {wins}/{len(METHODS)} methods")
        ci = boot(n, lambda idx: none_left(a, idx, "g", t) - none_left(b, idx, "g", t))
        block["aev_vs_sc_none_left_ci"] = ci
        print(f"      none left, AEV-MARS minus Self-Consistency: {block['aev_mars']['none_left'] - block['self_consistency']['none_left']:+.3f}  CI {ci}  -> {'AEV lower' if ci[1] < 0 else 'no clear difference'}")
        out["thresholds"][str(t)] = block
    return out


store = {}
for name in ["confirm", "pubhealth", "climate_fever", "scifact"]:
    print(f"\nScoring {name}...", flush=True)
    rows = build_rows(DATA[name])
    store[name] = {"rows": rows, "report": report(name, rows, DATA[name])}
    with open(f"{WORK}/robust.json", "w", encoding="utf-8") as fh:
        json.dump(store, fh)
    print(f"  saved {name} to robust.json ({(time.time() - CLOCK) / 60:.0f} min so far)", flush=True)
print("\nDONE")
