"""Builds AEV_MARS_Kaggle_model7.ipynb (google/gemini-4-hydrogen through Kaggle Benchmarks, reasoning off) from
AEV_MARS_Kaggle_model4.ipynb. Plan: PREREGISTRATION_confirm.md, 1 December 2026 entry. Only the LLM calls (local model ->
kaggle_benchmarks, with a reply cache and a cost guard), their settings and labels change; prompts, claims, methods, scorer,
gate, evaluator, thresholds and tests are untouched.
Usage: python make_kaggle_model7_notebook.py"""
import copy
import json

SRC, OUT = "AEV_MARS_Kaggle_model4.ipynb", "AEV_MARS_Kaggle_model7.ipynb"
nb = copy.deepcopy(json.load(open(SRC, encoding="utf-8")))


def text(i):
    return "".join(nb["cells"][i]["source"])


def put(i, s):
    nb["cells"][i]["source"] = s.splitlines(keepends=True)
    if nb["cells"][i]["cell_type"] == "code":
        nb["cells"][i]["outputs"], nb["cells"][i]["execution_count"] = [], None


def sub(i, old, new, count=1):
    s = text(i)
    assert s.count(old) == count, f"cell {i}: expected {count} of {old[:60]!r}, found {s.count(old)}"
    put(i, s.replace(old, new))


put(0, """# AEV-MARS frontier-model check (Gemini 4 Hydrogen through Kaggle Benchmarks, reasoning off)

The same pipeline, prompts and settings as the open-model runs, with every LLM step sent to **google/gemini-4-hydrogen** through
Kaggle Benchmarks (`kaggle_benchmarks`), with reasoning off, temperature 0 and a fixed seed per call. It uses **the same 200 PubHealth
claims as the Mistral, 14B and 32B runs** (seed 44). The tests and settings are fixed in `PREREGISTRATION_confirm.md` (1 December 2026).

Expect about 1,700 calls, 2-3 hours and about $4-5 of the free Kaggle Benchmarks credit ($10 a day). Every reply is saved the moment it
arrives (`results_model7/llm_cache.jsonl`). If the session stops (credit, error, time), attach its output and run again the next day:
nothing is asked twice.

**Start from https://www.kaggle.com/benchmarks/tasks/new** (it has `kaggle_benchmarks` installed), then File > Import Notebook.
**Inputs:** the `aev-scorer-files` dataset, the newest `aev1v3` output and the `aev-confirm-results` dataset.
**Accelerator:** GPU T4 (for the small scoring models). **Internet:** on.
""")

# ---------------- configuration ----------------
sub(3, "!pip install -q bitsandbytes accelerate sentence-transformers --upgrade --quiet",
    "!pip install -q bitsandbytes accelerate sentence-transformers --upgrade --quiet\n"
    "%pip install -q matplotlib seaborn scikit-learn scipy pandas tqdm")
sub(3, 'RUN_TAG = "model4"', 'RUN_TAG = "model7"')
sub(3, 'LLM_ID = "unsloth/Qwen2.5-32B-Instruct-bnb-4bit"  # Qwen2.5-32B-Instruct, pre-quantized NF4 (the full weights are 65 GB)\n'
       'LLM_TOKENIZER_ID = "Qwen/Qwen2.5-32B-Instruct"  # Official tokenizer and chat template\n'
       'LLM_LAYERS_GPU0 = 24  # Of 64 layers; the rest go to GPU 1. Lower to 20 if GPU 0 runs out of memory',
    'LLM_ID = "google/gemini-4-hydrogen"  # Through Kaggle Benchmarks, reasoning off (plan: 1 Dec 2026)\n'
    'MAX_SPEND_USD = 9.0  # Per session, estimated from text length; Kaggle\'s own $10 daily limit also stops it\n'
    'PRICE_PER_M = {"input": 1.50, "output": 7.50}  # gemini-4-hydrogen list price, USD per 1M tokens (29 Nov 2026)')
sub(3, "MAX_BATCH_TOKENS = 6000", "MAX_BATCH_TOKENS = 6000  # Only orders the prompts here; the model takes them one at a time")

# ---------------- LLM: Kaggle Benchmarks with a reply cache ----------------
s = text(11)
head, tail = s[:s.index("def ask(")], s[s.index("def ask("):]
new_head = r'''import hashlib
try:  # Kaggle Benchmarks notebook: calls Gemini. Normal GPU notebook: replays the saved replies only (plan: 2 Dec 2026)
    import kaggle_benchmarks as kbench
    LLM, CACHE_ONLY = kbench.llms[LLM_ID], False
except ImportError:
    kbench, LLM, CACHE_ONLY = None, None, True
print("Mode:", "replay saved replies only (scoring session)" if CACHE_ONLY else "calling Gemini (calls session)")
COST_FACTOR = 3.5  # run 1: Kaggle charged about $7.95 where the text-length estimate said $2.33 (hidden tokens)


class DailyLimitReached(Exception):
    """Raised when the credit runs out or the cost guard is reached. Progress is in the cache."""


# Reply cache: every reply is appended the moment it arrives; earlier sessions' caches are read back first
CACHE_FILE = f"{RESULTS_DIR}/llm_cache.jsonl"
LLM_CACHE = {}
for _f in sorted(set(glob.glob(f"/kaggle/input/**/results_{RUN_TAG}/llm_cache.jsonl", recursive=True) + glob.glob("/kaggle/input/**/aev-model7-calls/**/llm_cache.jsonl", recursive=True))) + [CACHE_FILE]:
    if os.path.exists(_f):
        with open(_f, encoding="utf-8") as _fh:
            for _line in _fh:
                if _line.strip():
                    _r = json.loads(_line)
                    LLM_CACHE[_r["key"]] = _r
if LLM_CACHE:
    with open(CACHE_FILE, "w", encoding="utf-8") as _fh:  # one merged file, so the next session needs only this output
        for _r in LLM_CACHE.values():
            _fh.write(json.dumps(_r, ensure_ascii=False) + "\n")
print(f"Reply cache: {len(LLM_CACHE)} saved replies")
STATS = Counter()
SPENT_USD = 0.0  # this session only
_CALL_SEED, _OCCUR = 0, Counter()
_QUOTA_WORDS = ("quota", "insufficient", "credit", "budget", "429", "rate limit", "exceeded")


def _reasoning_trace_present():
    try:
        t = kbench.last_reasoning_traces()
        return bool(t) and any(str(x).strip() for x in (t if isinstance(t, (list, tuple)) else [t]))
    except Exception:
        return False


def _raw_prompt(prompt, temperature, seed, extra):
    for attempt in range(6):
        try:
            return LLM.prompt(prompt, seed=seed, temperature=temperature, reasoning="none", extra_api_params=extra or None)
        except TypeError:
            raise
        except Exception as e:
            msg = f"{type(e).__name__}: {e}"
            if any(w in msg.lower() for w in _QUOTA_WORDS):
                raise DailyLimitReached(msg[:400])
            print(f"  [error, retrying: {msg[:200]}]")
            time.sleep(15 * (attempt + 1))
    raise RuntimeError("Kaggle Benchmarks: too many failed attempts; progress is saved, run again later")


# ---- Startup checks: which parameter names set the output limit and top-p (plan: 1 Dec 2026) ----
if CACHE_ONLY:
    MAXTOK_KEY, TOP_P_OK, LIMIT_HEADROOM = "max_tokens", True, 1024  # as found in the calls session
else:
    MAXTOK_KEY = None
    LIMIT_HEADROOM = 1024  # Hydrogen spends hidden tokens even with reasoning off; a tight limit gave empty replies (1 Dec 2026)
    _LONG = "List the whole numbers from 1 to 400, separated by single spaces, and nothing else."
    for _k in ("max_output_tokens", "max_tokens", "max_completion_tokens"):
        try:
            _out = _raw_prompt(_LONG, 0.0, 7, {_k: 40 + LIMIT_HEADROOM})
            _n = len(str(_out or "").split())
            if 0 < _n < 400:
                MAXTOK_KEY = _k
                break
            print(f"  {_k}: accepted but not applied ({len(str(_out).split())} words)")
        except TypeError as e:
            print(f"  {_k}: refused ({str(e)[:120]})")
        except DailyLimitReached:
            raise
        except Exception as e:
            print(f"  {_k}: error ({str(e)[:160]})")
    print("Output-limit parameter:", MAXTOK_KEY or "NONE WORKS: running without a limit, long answers will be counted (see plan)")
    TOP_P_OK = True
    try:
        _raw_prompt("Say yes.", 0.7, 8, {"top_p": 0.8})
    except Exception as e:
        TOP_P_OK = False
        print(f"  top_p refused: {str(e)[:160]}")
    print("top_p accepted:", TOP_P_OK)


def llm_reply(prompt, max_new_tokens, temperature):
    """One reply, from the cache when an earlier session already asked exactly this."""
    global SPENT_USD
    params = (prompt, max_new_tokens, round(temperature, 3))
    k = _OCCUR[params]
    _OCCUR[params] += 1  # Self-Consistency asks the same prompt three times; each gets its own saved reply
    key = hashlib.sha256(json.dumps([_CALL_SEED, k, *params], ensure_ascii=False).encode()).hexdigest()
    if key in LLM_CACHE and LLM_CACHE[key]["text"].strip():
        STATS["from_cache"] += 1
        return LLM_CACHE[key]["text"]
    if CACHE_ONLY:
        raise RuntimeError("STOP: a reply is missing from the saved cache; attach the calls session's output (results_model7)")
    if SPENT_USD >= MAX_SPEND_USD:
        raise DailyLimitReached(f"cost guard: about ${SPENT_USD:.2f} this session")
    seed = int(key[:8], 16) % 2147483647
    t = 0.0 if temperature <= 0.1 else temperature  # greedy in the open-model runs; SC's sampled chains at 0.7
    extra = {}
    if MAXTOK_KEY:
        extra[MAXTOK_KEY] = max_new_tokens + LIMIT_HEADROOM
    if t > 0 and TOP_P_OK:
        extra["top_p"] = 0.8
    for _try in range(3):  # an empty reply is asked again (new seed), not saved as an answer
        reply = _raw_prompt(prompt, t, seed + _try, extra)
        reply = reply if isinstance(reply, str) else ("" if reply is None else str(reply))
        STATS["api_calls"] += 1
        if reply.strip():
            break
        STATS["empty_attempts"] += 1
    if STATS["empty_attempts"] >= 10 and STATS["empty_attempts"] > 0.1 * STATS["api_calls"]:
        raise DailyLimitReached(f"STOPPED: {STATS['empty_attempts']} empty replies in {STATS['api_calls']} calls; send the log")
    traced = _reasoning_trace_present()
    if traced:
        STATS["replies_with_reasoning_trace"] += 1
    if not reply.strip():
        STATS["empty_replies"] += 1
        print("  [empty reply]")
    if len(reply) / 4 > max_new_tokens:
        STATS["longer_than_open_model_limit"] += 1
    SPENT_USD += COST_FACTOR * (len(prompt) / 4 * PRICE_PER_M["input"] + len(reply) / 4 * PRICE_PER_M["output"]) / 1e6
    rec = {"key": key, "text": reply, "model": LLM_ID, "max_new_tokens": max_new_tokens, "temperature": t, "seed": seed,
           "extra_api_params": extra, "reasoning_trace": traced}
    LLM_CACHE[key] = rec
    with open(CACHE_FILE, "a", encoding="utf-8") as fh:
        fh.write(json.dumps(rec, ensure_ascii=False) + "\n")
    return reply


def generate_batch(prompts, max_new_tokens=512, temperature=0.1):
    """Same interface as the open-model runs; the model answers one prompt at a time."""
    return [llm_reply(p, max_new_tokens, temperature) for p in prompts]


def generate_response(prompt, max_new_tokens=512, temperature=0.1):
    return generate_batch([prompt], max_new_tokens, temperature)[0].strip()


OOM_SPLITS = 0  # No GPU model here; kept so the later cells run unchanged
test_output = generate_response("In one sentence, define the role of empirical evidence in scientific discovery.")
print(f"Sanity Check Response:\n{test_output}")
print("Reasoning traces so far:", STATS["replies_with_reasoning_trace"], "| calls this session:", STATS["api_calls"])


'''
tail = tail.replace("""    torch.manual_seed(seed)
    outcomes, waiting = [None] * len(tasks), {}""", """    global _CALL_SEED, _OCCUR
    torch.manual_seed(seed)
    _CALL_SEED, _OCCUR = seed, Counter()  # Cache keys depend on the chunk and the order of asking, as batches did
    outcomes, waiting = [None] * len(tasks), {}""", 1)
assert "_CALL_SEED, _OCCUR = seed" in tail
old_sizes = "            sizes = {i: len(tokenizer(waiting[i][0]).input_ids) for i in ids}"
assert tail.count(old_sizes) == 1
tail = tail.replace(old_sizes, "            sizes = {i: len(waiting[i][0]) for i in ids}  # characters: only sets the order of asking")
put(11, new_head + tail)
put(10, "## Section 5: Reasoning LLM (google/gemini-4-hydrogen through Kaggle Benchmarks, reasoning off, with a reply cache)\n")

# ---------------- stop safely ----------------
sub(21, '''            preds = run_tasks([predict_steps(m, item["claim"], index) for m, item in jobs], chunk_seed(ds_name, s))''',
    '''            try:
                preds = run_tasks([predict_steps(m, item["claim"], index) for m, item in jobs], chunk_seed(ds_name, s))
            except DailyLimitReached as e:
                RUN_COMPLETE = False
                print(f"Stopped at {ds_name} claim {s}/{len(test_data)} ({e}). Every reply so far is saved; "
                      f"attach this output and run again after the daily credit resets.")
                return all_results''')
sub(21, '''print(f"Out-of-memory splits this session: {OOM_SPLITS}")''',
    '''print(f"Out-of-memory splits this session: {OOM_SPLITS}")
print(f"Gemini 4 Hydrogen: {STATS['api_calls']} calls this session, {STATS['from_cache']} replies from the cache, "
      f"{len(LLM_CACHE)} saved in total; empty replies {STATS['empty_replies']}; reasoning traces {STATS['replies_with_reasoning_trace']}; "
      f"longer than the open-model limit {STATS['longer_than_open_model_limit']}; output-limit parameter {MAXTOK_KEY}; top_p {TOP_P_OK}; "
      f"estimated cost this session ${SPENT_USD:.2f}")''')
for i in (30, 31, 32, 33):
    sub(i, "32B model", "Gemini 4 Hydrogen")

for i, c in enumerate(nb["cells"]):
    src = "".join(c["source"])
    assert "unsloth" not in src and "LLM_LAYERS_GPU0" not in src and "model4" not in src, f"cell {i} still mentions the 32B run"
    if c["cell_type"] == "code":
        c["outputs"], c["execution_count"] = [], None
sub(21, 'if OOM_SPLITS:\n    print("WARNING: splits', '''if RUN_COMPLETE and not CACHE_ONLY:
    RUN_COMPLETE = False  # No GPU in Benchmarks, so scoring took 8+ hours in run 1: stop here (plan: 2 Dec 2026)
    print("CALLS SESSION DONE: every reply is saved in results_model7. Scoring is skipped here; run this notebook "
          "as a normal Kaggle GPU notebook with this output attached.")
if OOM_SPLITS:
    print("WARNING: splits''')
sub(19, 'imported = [p for p in glob.glob(f"/kaggle/input/**/{run_folder}/*.json", recursive=True)]',
    'imported = sorted(set(glob.glob(f"/kaggle/input/**/{run_folder}/*.json", recursive=True)\n'
    '                + glob.glob("/kaggle/input/**/aev-model7-calls/**/*.json", recursive=True)))  # dataset uploaded without the folder')
json.dump(nb, open(OUT, "w", encoding="utf-8"), indent=1, ensure_ascii=False)
print("wrote", OUT)
