"""Builds the two Q1-review Kaggle notebooks from AEV_MARS_Kaggle_model2.ipynb (plan: PREREGISTRATION_confirm.md, 23 Nov 2026).
  AEV_MARS_Kaggle_model3.ipynb  : Qwen2.5-14B-Instruct on the same 200 PubHealth claims as the Mistral run (seed 44)
  AEV_MARS_Kaggle_climate.ipynb : Qwen2.5-7B-Instruct on 300 Climate-FEVER claims that no earlier run used (seed 45)
Both carry the Mistral-format repair (verdict on the same line as the reasons); on every saved Qwen output it changes nothing.
Usage: python make_kaggle_q1_notebooks.py"""
import copy, json

SRC = "AEV_MARS_Kaggle_model2.ipynb"
base = json.load(open(SRC, encoding="utf-8"))


def text(nb, i):
    return "".join(nb["cells"][i]["source"])


def put(nb, i, s):
    nb["cells"][i]["source"] = s.splitlines(keepends=True)
    if nb["cells"][i]["cell_type"] == "code":
        nb["cells"][i]["outputs"], nb["cells"][i]["execution_count"] = [], None


def sub(nb, i, old, new, count=1):
    s = text(nb, i)
    assert s.count(old) == count, f"cell {i}: expected {count} of {old[:60]!r}, found {s.count(old)}"
    put(nb, i, s.replace(old, new))


OLD_PARSE = '''    up = text.upper()
    for line in reversed(up.splitlines()):
        if "VERDICT" in line:'''
NEW_PARSE = '''    up = text.upper()
    for line in reversed(up.splitlines()):
        lead = _VERDICT_LEAD.match(line.strip())
        if lead:  # "Verdict: X. reasons" on one line (Mistral format): the label right after "Verdict" counts
            return "NEI" if lead.group(1) == "NOT ENOUGH INFO" else lead.group(1)
        if "VERDICT" in line:'''
OLD_RS = '''    sentences = []
    for line in re.sub(r"\\s*\\[\\d+\\]", "", text).splitlines():'''
NEW_RS = '''    # One-line answers "Verdict: X. reasons" keep their reasons (Mistral format); other formats are unchanged
    text = "\\n".join(_VERDICT_PREFIX.sub("", l) if _VERDICT_PREFIX.match(l.strip()) else l for l in text.splitlines())
    sentences = []
    for line in re.sub(r"\\s*\\[\\d+\\]", "", text).splitlines():'''
OLD_TOKEN = '_VERDICT_MAP = {"SUPPORT": "SUPPORT", "REFUT": "REFUTE", "CONTRADICT": "REFUTE"}'
NEW_TOKEN = OLD_TOKEN + '''
_VERDICT_LEAD = re.compile(r"^\\W*VERDICT\\s*:?\\s*\\W*(SUPPORT|REFUTE|NEI|NOT ENOUGH INFO)\\b")
_VERDICT_PREFIX = re.compile(r"^\\W*verdict\\s*:?\\s*(SUPPORT|REFUTE|NEI|NOT ENOUGH INFO)\\W*\\s*", re.I)'''


def common(nb, tag, ds):
    # repairs in the pipeline (cell 11)
    sub(nb, 11, OLD_TOKEN, NEW_TOKEN)
    sub(nb, 11, OLD_PARSE, NEW_PARSE)
    sub(nb, 11, OLD_RS, NEW_RS)
    # analysis cells: dataset and file names
    for i in (31, 33):
        sub(nb, i, 'results["pubhealth"]', "results[RUN_DS]", 2 if i == 33 else 1)
    sub(nb, 31, "/model2_analysis.json", "/{RUN_TAG}_analysis.json", 2)  # both are inside f-strings
    sub(nb, 31, "{n} fresh PubHealth claims", "{n} fresh {RUN_DS} claims")
    sub(nb, 33, 'f"{RESULTS_DIR}/model2_scores.json", {"model2":', 'f"{RESULTS_DIR}/{RUN_TAG}_scores.json", {RUN_TAG:')
    sub(nb, 33, 'f"\\nSaved {RESULTS_DIR}/model2_scores.json"', 'f"\\nSaved {RESULTS_DIR}/{RUN_TAG}_scores.json"')
    sub(nb, 31, "# Second-model analysis:", f"# {tag} analysis:")
    sub(nb, 33, "# H3 with the second model:", f"# H3 for the {tag} run:")
    put(nb, 30, f"## Section 13b: H1 and H2, fixed in advance ({tag})\n")
    put(nb, 32, f"## Section 13c: H3, fixed in advance ({tag})\n")


# ---------------- 14B model ----------------
nb = copy.deepcopy(base)
put(nb, 0, """# AEV-MARS larger-model check (Qwen2.5-14B-Instruct)

The same pipeline, prompts and settings as the confirmation run, with the LLM changed to **Qwen2.5-14B-Instruct** (4-bit NF4).
It uses **the same 200 PubHealth claims as the Mistral run** (seed 44), so the three models can be compared claim by claim.
The tests are fixed in advance in `PREREGISTRATION_confirm.md` (23 November 2026 entry).

**Inputs:** the `aev-scorer-files` dataset, the newest `aev1v3` output and the `aev-confirm-results` dataset (the same three as the Mistral run).
**Accelerator:** GPU T4 x2. **Internet:** on. Expect about 6-8 hours. If the session stops at the time limit, start a new session with
this notebook's output attached as an input, and it continues where it stopped.
""")
sub(nb, 3, 'RUN_TAG = "model2"', 'RUN_TAG = "model3"\nRUN_DS = "pubhealth"')
sub(nb, 3, 'NUM_CLAIMS = {"pubhealth": 200}  # 200 PubHealth claims neither v3 nor the confirmation run used',
    'NUM_CLAIMS = {"pubhealth": 200}  # The same 200 claims as the Mistral run (neither v3 nor the confirmation run used them)')
sub(nb, 3, 'LLM_ID = "mistralai/Mistral-7B-Instruct-v0.3"  # The only change from the confirmation run (open, no token needed)',
    'LLM_ID = "Qwen/Qwen2.5-14B-Instruct"  # Larger model; everything else as in the confirmation run')
sub(nb, 3, "MAX_BATCH_TOKENS = 10000", "MAX_BATCH_TOKENS = 8000")
sub(nb, 21, '"""Second-model check: n claims neither earlier run used, drawn with seed + 2, fixed in advance."""',
    '"""The Mistral run\'s claims: n claims neither earlier run used, drawn with seed + 2 (the same draw), fixed in advance."""')
common(nb, "larger model", "pubhealth")
json.dump(nb, open("AEV_MARS_Kaggle_model3.ipynb", "w", encoding="utf-8"), indent=1, ensure_ascii=False)

# ---------------- Climate-FEVER confirmation ----------------
nb = copy.deepcopy(base)
put(nb, 0, """# AEV-MARS second confirmation set: Climate-FEVER

The same pipeline, prompts, settings and LLM as the confirmation run (**Qwen2.5-7B-Instruct**), on **300 Climate-FEVER claims that no
earlier run used**. The v3 run tested the last 20% of Climate-FEVER (307 claims); these 300 come from the other 80%, which was never
used for testing, tuning or training (the utility scorer is trained on SciFact only). Drawn with seed 45.
The tests are fixed in advance in `PREREGISTRATION_confirm.md` (23 November 2026 entry).

**Inputs:** the `aev-scorer-files` dataset, the newest `aev1v3` output and the `aev-confirm-results` dataset.
**Accelerator:** GPU T4 x2. **Internet:** on. Expect about 4-5 hours.
""")
sub(nb, 1, 'v3 = glob.glob("/kaggle/input/**/results_v3/pubhealth_final.json", recursive=True)',
    'v3 = glob.glob("/kaggle/input/**/results_v3/pubhealth_final.json", recursive=True)\n'
    'assert glob.glob("/kaggle/input/**/results_v3/climate_fever_final.json", recursive=True), "STOP: the aev1v3 output must contain climate_fever_final.json"')
sub(nb, 3, 'RUN_TAG = "model2"', 'RUN_TAG = "climate"\nRUN_DS = "climate_fever"')
sub(nb, 3, 'NUM_CLAIMS = {"pubhealth": 200}  # 200 PubHealth claims neither v3 nor the confirmation run used',
    'NUM_CLAIMS = {"climate_fever": 300}  # 300 Climate-FEVER claims from the 80% no run has tested')
sub(nb, 3, 'LLM_ID = "mistralai/Mistral-7B-Instruct-v0.3"  # The only change from the confirmation run (open, no token needed)',
    'LLM_ID = "Qwen/Qwen2.5-7B-Instruct"  # The same LLM as v3 and the confirmation run')
s = text(nb, 21)
start, end = s.index("V3_PUBHEALTH = set()"), s.index("def out_of_time():")
put(nb, 21, s[:start] + '''V3_CLIMATE = set()
for _f in glob.glob("/kaggle/input/**/results_v3/climate_fever_final.json", recursive=True):
    with open(_f, encoding="utf-8") as _fh:
        V3_CLIMATE |= {x["claim"] for x in json.load(_fh)["aev_mars"]}
assert len(V3_CLIMATE) == 307, f"STOP: expected the 307 v3 Climate-FEVER claims, found {len(V3_CLIMATE)}"
USED = V3_CLIMATE


def select_test_claims(test, n, seed=SEED):
    """Second confirmation set: n claims from the Climate-FEVER part no run has tested, drawn with seed + 3, fixed in advance.
    `test` is ignored: the pool is the first 80% of Climate-FEVER, which the loader calls "train" but nothing trains on."""
    assert {c["claim"] for c in datasets_dict["climate_fever"]["test"]} == V3_CLIMATE, "STOP: the loader's split differs from v3"
    pool = datasets_dict["climate_fever"]["train"]
    fresh = [c for c in pool if c["claim"] not in USED]
    assert len(fresh) >= n, f"STOP: only {len(fresh)} unused claims"
    picked = random.Random(seed + 3).sample(fresh, n)
    overlap = sum(c["claim"] in USED for c in picked)
    print(f"  Fresh claims: {len(fresh)} unused of {len(pool)}, {len(picked)} picked, overlap with v3: {overlap}, labels {Counter(c['label'] for c in picked)}")
    assert overlap == 0
    return picked


''' + s[end:])
common(nb, "Climate-FEVER confirmation", "climate_fever")
json.dump(nb, open("AEV_MARS_Kaggle_climate.ipynb", "w", encoding="utf-8"), indent=1, ensure_ascii=False)
print("wrote AEV_MARS_Kaggle_model3.ipynb and AEV_MARS_Kaggle_climate.ipynb")
