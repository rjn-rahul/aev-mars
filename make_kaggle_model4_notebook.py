"""Builds AEV_MARS_Kaggle_model4.ipynb (Qwen2.5-32B-Instruct, 4-bit NF4) from AEV_MARS_Kaggle_model3.ipynb, the 14B notebook as run.
Plan: PREREGISTRATION_confirm.md, 27 November 2026 (evening) entry. Only the model, its loading and placement across the two T4s,
the batch-token limit and labels change; prompts, claims, methods, scorer, gate, evaluator, thresholds and tests are untouched.
Usage: python make_kaggle_model4_notebook.py"""
import copy
import json

SRC, OUT = "AEV_MARS_Kaggle_model3.ipynb", "AEV_MARS_Kaggle_model4.ipynb"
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


put(0, """# AEV-MARS largest-model check (Qwen2.5-32B-Instruct)

The same pipeline, prompts and settings as the 14B run, with the LLM changed to **Qwen2.5-32B-Instruct** (4-bit NF4, the same scheme).
It uses **the same 200 PubHealth claims as the Mistral and 14B runs** (seed 44), so all four models can be compared claim by claim.
The tests are fixed in advance in `PREREGISTRATION_confirm.md` (27 November 2026, evening entry).

**Inputs:** the `aev-scorer-files` dataset, the newest `aev1v3` output and the `aev-confirm-results` dataset (the same three as the 14B run).
**Accelerator:** GPU T4 x2 (both GPUs are needed: the model is split across them). **Internet:** on.
Expect about 15-20 hours, so 2 sessions. The first session stops and saves by itself after 11 hours. Then start a new session with
this notebook's output attached as an input, and it continues where it stopped.
""")

# configuration
sub(3, 'RUN_TAG = "model3"', 'RUN_TAG = "model4"')
sub(3, 'LLM_ID = "Qwen/Qwen2.5-14B-Instruct"  # Larger model; everything else as in the confirmation run',
    'LLM_ID = "unsloth/Qwen2.5-32B-Instruct-bnb-4bit"  # Qwen2.5-32B-Instruct, pre-quantized NF4 (the full weights are 65 GB)\n'
    'LLM_TOKENIZER_ID = "Qwen/Qwen2.5-32B-Instruct"  # Official tokenizer and chat template\n'
    'LLM_LAYERS_GPU0 = 24  # Of 64 layers; the rest go to GPU 1. Lower to 20 if GPU 0 runs out of memory')
sub(3, "MAX_BATCH_TOKENS = 8000", "MAX_BATCH_TOKENS = 6000")

# loading: pre-quantized NF4, fp16 compute as before, split across both T4s
sub(11, '''    Loads the LLM named in LLM_ID with 4-bit NormalFloat quantization (NF4), the same way as the Qwen runs.''',
    '''    Loads Qwen2.5-32B-Instruct, already quantized to 4-bit NormalFloat (NF4, double quantization: the same scheme as
    the 14B run), with fp16 compute as before. It is too large for one T4, so it is split across both.''')
sub(11, '''    bnb_config = BitsAndBytesConfig(
        load_in_4bit=True,
        bnb_4bit_compute_dtype=torch.float16,
        bnb_4bit_use_double_quant=True,
        bnb_4bit_quant_type="nf4",
    )

    tokenizer = AutoTokenizer.from_pretrained(model_id, trust_remote_code=True)
    model = AutoModelForCausalLM.from_pretrained(
        model_id,
        quantization_config=bnb_config,
        device_map={"": 0},  # "auto" would split the model across both T4s and slow it down
        trust_remote_code=True,
    )
''', '''    assert torch.cuda.device_count() >= 2, "STOP: choose Accelerator GPU T4 x2; the 32B model needs both GPUs"
    import bitsandbytes as bnb
    from transformers import AutoConfig
    tokenizer = AutoTokenizer.from_pretrained(LLM_TOKENIZER_ID, trust_remote_code=True)
    # Fixed split (about 7.4 GB on GPU 0, which also holds the scorer, gate, evaluator and retriever, and 11.3 GB on GPU 1).
    # "auto" with memory caps over-estimated the 4-bit sizes and tried to put layers on the CPU, which 4-bit loading refuses.
    n_layers = AutoConfig.from_pretrained(model_id).num_hidden_layers
    device_map = {"model.embed_tokens": 0, "model.rotary_emb": 0, "model.norm": 1, "lm_head": 1}
    device_map.update({f"model.layers.{i}": 0 if i < LLM_LAYERS_GPU0 else 1 for i in range(n_layers)})
    model = AutoModelForCausalLM.from_pretrained(
        model_id,
        torch_dtype=torch.float16,
        device_map=device_map,
        trust_remote_code=True,
    )
    qc = model.config.quantization_config
    qc = qc.to_dict() if hasattr(qc, "to_dict") else qc
    assert qc["bnb_4bit_quant_type"] == "nf4" and qc["bnb_4bit_use_double_quant"], f"STOP: unexpected quantization {qc}"
    n4 = 0
    for m in model.modules():
        if isinstance(m, bnb.nn.Linear4bit):
            m.compute_dtype = torch.float16  # the saved copy says bfloat16, which T4s do not run natively
            n4 += 1
    assert n4 > 400, f"STOP: only {n4} 4-bit layers found"
    print(f"  {n4} 4-bit layers, fp16 compute; layers per GPU:", dict(Counter(str(d) for d in model.hf_device_map.values())))
    for g in range(torch.cuda.device_count()):
        print(f"  GPU {g}: {torch.cuda.memory_allocated(g) / 1e9:.1f} GB used after loading")
''')

# memory report for both GPUs
sub(21, '''    print(f"Peak LLM GPU memory: {torch.cuda.max_memory_allocated(0) / 1e9:.1f} GB of {torch.cuda.get_device_properties(0).total_memory / 1e9:.1f} GB")''',
    '''    for g in range(torch.cuda.device_count()):
        print(f"Peak GPU {g} memory: {torch.cuda.max_memory_allocated(g) / 1e9:.1f} GB of {torch.cuda.get_device_properties(g).total_memory / 1e9:.1f} GB")''')
sub(21, '"""The Mistral run\'s claims:', '"""The Mistral and 14B runs\' claims:')

# labels
for i in (30, 31, 32, 33):
    sub(i, "larger model", "32B model")
put(10, "## Section 5: Load Reasoning LLM (Qwen2.5-32B, 4-bit, split across both GPUs)\n")

# nothing model-specific may be left over from the 14B notebook
for i, c in enumerate(nb["cells"]):
    s = "".join(c["source"])
    assert "14B-Instruct" not in s and "model3" not in s, f"cell {i} still mentions the 14B run"
    if c["cell_type"] == "code":
        c["outputs"], c["execution_count"] = [], None
json.dump(nb, open(OUT, "w", encoding="utf-8"), indent=1, ensure_ascii=False)
print("wrote", OUT)
