"""Builds AEV_MARS_Kaggle_model5.ipynb (gemini-3.5-flash-lite through the Gemini API, free tier) from AEV_MARS_Kaggle_model4.ipynb.
Plan: PREREGISTRATION_confirm.md, 29 November 2026 entry. Only the LLM calls (local model -> API, with a reply cache so a daily
quota stop loses nothing), their settings and labels change; prompts, claims, methods, scorer, gate, evaluator, thresholds and
tests are untouched.
Usage: python make_kaggle_model5_notebook.py"""
import copy
import json

SRC, OUT = "AEV_MARS_Kaggle_model4.ipynb", "AEV_MARS_Kaggle_model5.ipynb"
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


put(0, """# AEV-MARS proprietary-model check (Gemini 3.5 Flash-Lite, Gemini API free tier)

The same pipeline, prompts and settings as the open-model runs, with every LLM step sent to **gemini-3.5-flash-lite** through the
Gemini API. It uses **the same 200 PubHealth claims as the Mistral, 14B and 32B runs** (seed 44).
The tests and the settings that cannot match the open models are fixed in `PREREGISTRATION_confirm.md` (29 November 2026 entry).

**The free tier allows 500 requests a day**, and the run needs about 1,700, so it takes about 4 sessions on 4 different days.
Every reply is saved the moment it arrives (`results_model5/llm_cache.jsonl`), so stopping at the daily limit loses nothing.

**Before the first run:** Add-ons > Secrets > add `GEMINI_API_KEY` (your AI Studio key) and switch it on for this notebook.
**Inputs:** the `aev-scorer-files` dataset, the newest `aev1v3` output and the `aev-confirm-results` dataset.
From the second session on, also attach this notebook's previous output.
**Accelerator:** GPU T4 (for the small scoring models). **Internet:** on.
The daily quota resets at midnight Pacific time (1:30 pm India time).
""")

# ---------------- configuration ----------------
sub(3, 'RUN_TAG = "model4"', 'RUN_TAG = "model5"')
sub(3, 'LLM_ID = "unsloth/Qwen2.5-32B-Instruct-bnb-4bit"  # Qwen2.5-32B-Instruct, pre-quantized NF4 (the full weights are 65 GB)\n'
       'LLM_TOKENIZER_ID = "Qwen/Qwen2.5-32B-Instruct"  # Official tokenizer and chat template\n'
       'LLM_LAYERS_GPU0 = 24  # Of 64 layers; the rest go to GPU 1. Lower to 20 if GPU 0 runs out of memory',
    'LLM_ID = "gemini-3.5-flash-lite"  # Gemini API, free tier (plan: 29 Nov 2026)\n'
    'GEMINI_THINKING = "minimal"  # The lowest level this model allows; thinking cannot be turned off\n'
    'GEMINI_EXTRA_TOKENS = 1024  # Added to each output limit so thinking cannot cut an answer short\n'
    'GEMINI_MIN_SECONDS = 4.5   # Between calls: about 13 a minute, under the free limit of 15\n'
    'GEMINI_CALLS_PER_SESSION = 490  # New calls per session, under the free limit of 500 a day')
sub(3, "MAX_BATCH_TOKENS = 6000", "MAX_BATCH_TOKENS = 6000  # Only orders the prompts here; the API takes them one at a time")

# ---------------- LLM: Gemini API with a reply cache ----------------
s = text(11)
head, tail = s[:s.index("def ask(")], s[s.index("def ask("):]
new_head = r'''import hashlib, requests
try:
    from kaggle_secrets import UserSecretsClient
    GEMINI_KEY = UserSecretsClient().get_secret("GEMINI_API_KEY")
except Exception:
    GEMINI_KEY = os.environ.get("GEMINI_API_KEY", "")
assert GEMINI_KEY, "STOP: add GEMINI_API_KEY under Add-ons > Secrets and switch it on for this notebook"
GEMINI_URL = f"https://generativelanguage.googleapis.com/v1beta/models/{LLM_ID}:generateContent"
SAFETY_OFF = [{"category": c, "threshold": "BLOCK_NONE"} for c in
              ("HARM_CATEGORY_HARASSMENT", "HARM_CATEGORY_HATE_SPEECH", "HARM_CATEGORY_SEXUALLY_EXPLICIT", "HARM_CATEGORY_DANGEROUS_CONTENT")]


class DailyLimitReached(Exception):
    """Raised when the free daily quota (or this session's share of it) is used up. Progress is in the cache."""


# Reply cache: every reply is appended the moment it arrives; earlier sessions' caches are read back first
CACHE_FILE = f"{RESULTS_DIR}/llm_cache.jsonl"
LLM_CACHE = {}
for _f in sorted(glob.glob(f"/kaggle/input/**/results_{RUN_TAG}/llm_cache.jsonl", recursive=True)) + [CACHE_FILE]:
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
MODEL_VERSIONS = Counter(r.get("model_version") for r in LLM_CACHE.values())
STATS = Counter()
_CALL_SEED, _OCCUR, _LAST_CALL = 0, Counter(), 0.0


def _gemini_call(prompt, max_new_tokens, temperature, seed):
    global _LAST_CALL
    gen = {"maxOutputTokens": max_new_tokens + GEMINI_EXTRA_TOKENS, "seed": seed,
           "thinkingConfig": {"thinkingLevel": GEMINI_THINKING}}
    if temperature > 0.1:  # Self-Consistency's sampled chains, with Qwen's sampling settings
        gen.update({"temperature": temperature, "topP": 0.8, "topK": 20})
    else:                  # every other call: greedy in the open-model runs
        gen["temperature"] = 0.0
    body = {"contents": [{"role": "user", "parts": [{"text": prompt}]}], "generationConfig": gen, "safetySettings": SAFETY_OFF}
    for attempt in range(8):
        wait = GEMINI_MIN_SECONDS - (time.time() - _LAST_CALL)
        if wait > 0:
            time.sleep(wait)
        _LAST_CALL = time.time()
        try:
            r = requests.post(GEMINI_URL, headers={"x-goog-api-key": GEMINI_KEY}, json=body, timeout=120)
        except requests.RequestException as e:
            print(f"  [network error, retrying: {e}]")
            time.sleep(10 * (attempt + 1))
            continue
        if r.status_code == 200:
            return r.json()
        msg = r.text[:600]
        if r.status_code == 429:
            if "PerDay" in msg or "per day" in msg.lower() or "daily" in msg.lower():
                raise DailyLimitReached(msg)
            print(f"  [per-minute limit, waiting 60 s]")
            time.sleep(60)
            continue
        if r.status_code in (500, 502, 503, 504):
            print(f"  [server error {r.status_code}, retrying]")
            time.sleep(15 * (attempt + 1))
            continue
        raise RuntimeError(f"Gemini API error {r.status_code}: {msg}")
    raise RuntimeError("Gemini API: too many failed attempts; progress is saved, run the next session later")


def _reply_text(data):
    cands = data.get("candidates") or []
    if not cands:
        return "", "BLOCKED:" + str(data.get("promptFeedback", {}).get("blockReason", "no candidates"))
    parts = (cands[0].get("content") or {}).get("parts") or []
    return "".join(p.get("text", "") for p in parts if not p.get("thought")), cands[0].get("finishReason", "")


def llm_reply(prompt, max_new_tokens, temperature):
    """One reply, from the cache when an earlier session already asked exactly this."""
    params = (prompt, max_new_tokens, round(temperature, 3))
    k = _OCCUR[params]
    _OCCUR[params] += 1  # Self-Consistency asks the same prompt three times; each gets its own saved reply
    key = hashlib.sha256(json.dumps([_CALL_SEED, k, *params], ensure_ascii=False).encode()).hexdigest()
    if key in LLM_CACHE:
        STATS["from_cache"] += 1
        return LLM_CACHE[key]["text"]
    if STATS["api_calls"] >= GEMINI_CALLS_PER_SESSION:
        raise DailyLimitReached(f"this session's {GEMINI_CALLS_PER_SESSION} calls are used")
    seed = int(key[:8], 16) % 2147483647
    data = _gemini_call(prompt, max_new_tokens, temperature, seed)
    STATS["api_calls"] += 1
    reply, finish = _reply_text(data)
    usage = data.get("usageMetadata", {})
    version = data.get("modelVersion", "")
    if MODEL_VERSIONS and version not in MODEL_VERSIONS:
        raise RuntimeError(f"STOP: the model version changed from {list(MODEL_VERSIONS)} to {version!r} (see the plan's rule)")
    MODEL_VERSIONS[version] += 1
    if not reply.strip():
        STATS["empty_replies"] += 1
        print(f"  [empty reply, finish reason {finish}]")
    if usage.get("candidatesTokenCount", 0) > max_new_tokens:
        STATS["longer_than_open_model_limit"] += 1
    rec = {"key": key, "text": reply, "finish": finish, "model_version": version, "usage": usage,
           "max_new_tokens": max_new_tokens, "temperature": temperature, "seed": seed}
    LLM_CACHE[key] = rec
    with open(CACHE_FILE, "a", encoding="utf-8") as fh:
        fh.write(json.dumps(rec, ensure_ascii=False) + "\n")
    return reply


def generate_batch(prompts, max_new_tokens=512, temperature=0.1):
    """Same interface as the open-model runs; the API answers one prompt at a time."""
    return [llm_reply(p, max_new_tokens, temperature) for p in prompts]


def generate_response(prompt, max_new_tokens=512, temperature=0.1):
    return generate_batch([prompt], max_new_tokens, temperature)[0].strip()


OOM_SPLITS = 0  # No GPU model here; kept so the later cells run unchanged
test_output = generate_response("In one sentence, define the role of empirical evidence in scientific discovery.")
print(f"Sanity Check Response:\n{test_output}")
print("Model version:", dict(MODEL_VERSIONS), "| calls this session:", STATS["api_calls"])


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
put(10, "## Section 5: Reasoning LLM (gemini-3.5-flash-lite through the Gemini API, with a reply cache)\n")

# ---------------- stop safely at the daily limit ----------------
sub(21, '''            preds = run_tasks([predict_steps(m, item["claim"], index) for m, item in jobs], chunk_seed(ds_name, s))''',
    '''            try:
                preds = run_tasks([predict_steps(m, item["claim"], index) for m, item in jobs], chunk_seed(ds_name, s))
            except DailyLimitReached as e:
                RUN_COMPLETE = False
                print(f"Daily limit reached at {ds_name} claim {s}/{len(test_data)} ({e}). Every reply so far is saved; "
                      f"run the next session after the quota resets.")
                return all_results''')
sub(21, '''print(f"Out-of-memory splits this session: {OOM_SPLITS}")''',
    '''print(f"Out-of-memory splits this session: {OOM_SPLITS}")
print(f"Gemini: {STATS['api_calls']} API calls this session, {STATS['from_cache']} replies from the cache, "
      f"{len(LLM_CACHE)} saved in total; empty replies {STATS['empty_replies']}; "
      f"longer than the open-model limit {STATS['longer_than_open_model_limit']}; model versions {dict(MODEL_VERSIONS)}")''')
for i in (30, 31, 32, 33):
    sub(i, "32B model", "Gemini")

for i, c in enumerate(nb["cells"]):
    src = "".join(c["source"])
    assert "unsloth" not in src and "LLM_LAYERS_GPU0" not in src and "model4" not in src, f"cell {i} still mentions the 32B run"
    if c["cell_type"] == "code":
        c["outputs"], c["execution_count"] = [], None
json.dump(nb, open(OUT, "w", encoding="utf-8"), indent=1, ensure_ascii=False)
print("wrote", OUT)
