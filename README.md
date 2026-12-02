# AEV-MARS: does a small entailment gate predict verdict correctness?

Code, saved outputs and dated analysis plans for the paper *Prune Explanations, Do Not Block Verdicts: How Well a Small
Entailment Gate Predicts Correctness in LLM Fact Verification* (submitted to IEEE Access).

## What is here
| Path | Contents |
|---|---|
| `AEV_MARS_Kaggle*.ipynb` | The pipeline and baselines, one notebook per run (run on Kaggle, T4 GPU) |
| `AEV_MARS_Results_v3/` | Exploratory run: SciFact, PubHealth, Climate-FEVER (Qwen2.5-7B) |
| `AEV_MARS_Results_confirm/` | Confirmation run: 300 unseen PubHealth claims (Qwen2.5-7B) |
| `AEV_MARS_Results_model2/` | 200 unseen PubHealth claims (Mistral-7B) |
| `AEV_MARS_Results_model3/` | The same 200 claims (Qwen2.5-14B) |
| `AEV_MARS_Results_climate/` | 300 unseen Climate-FEVER claims (Qwen2.5-7B) |
| `AEV_MARS_Results_model4/` | The same 200 claims (Qwen2.5-32B, pre-quantized NF4, split across two T4s) |
| `AEV_MARS_Results_model7/` | The same 200 claims (Gemini 4 Hydrogen through Kaggle Benchmarks, reasoning off); `llm_cache.jsonl` holds all 1,606 replies |
| `AEV_MARS_Results_model5/` | The same 200 claims (Gemini 3.5 Flash-Lite through the Gemini API free tier, minimal thinking, four daily sessions); `llm_cache.jsonl` holds all 1,638 replies |
| `PREREGISTRATION_confirm.md` | Dated analysis plans, written before each test was run |
| `CHANGE_LOG_v2.md` | Dated log of every change and result |
| `AEV_MARS_human_audit/` | First-round human check: blind sheet, key, and the labels of Annotator 1 (an author) |
| `AEV_MARS_human_audit_round2/` | Second-round check: the sheet given to Annotators 2 and 3 (not authors), their labels, and the key |
| `paper/` | LaTeX source of the paper, bibliography, figures, and the script that builds the IEEE Access Word file |

`*_final.json` files hold, for every claim and method, the verdict, confidence, retrieved evidence and reasoning.

## Recompute the numbers (no GPU)
Run from this folder, in this order:
```
python AEV_MARS_grounding_signal.py . confirm
python AEV_MARS_audit_analysis.py . AEV_MARS_human_audit/labels_annotator1.csv
python AEV_MARS_paper_numbers.py .
python AEV_MARS_review_checks.py .
python AEV_MARS_journal_numbers.py
python AEV_MARS_audit_round2_analysis.py . AEV_MARS_human_audit/labels_annotator1.csv AEV_MARS_human_audit_round2/labels_annotator2.xlsx AEV_MARS_human_audit_round2/labels_annotator3.xlsx
```
`AEV_MARS_robustness_check.py` and `AEV_MARS_diagnostic_step1.py` were run on Kaggle and read `/kaggle/input`;
their outputs (`robust.json`, used by the others) are included. `AEV_MARS_stronger_checker.py` needs a GPU and the
two checker models from Hugging Face (see its first lines).

## Rerun the experiments
Upload a notebook to Kaggle, choose GPU T4 x2 with internet on, and run all cells. Each notebook downloads its
dataset and models. The utility scorer is fine-tuned on SciFact on first run (about 15 minutes) if no saved
checkpoint is attached. Later notebooks read earlier results to exclude claims already used.

## Data
SciFact, PubHealth and Climate-FEVER are downloaded from their official sources by the notebooks and are not
redistributed here. The saved outputs quote claims and evidence from these datasets; follow their licenses.

## Notes
- In the released plan and log, the first annotator's name is replaced by "Annotator 1 (an author)".
- Left out on purpose:
  - *_checkpoint.json files that are byte-identical to the *_final.json next to them (ablation_checkpoint.json is kept)
  - audit_sheet_AI.csv / audit_sheet_completed.csv: AI-written labels, never used as human data
  - raw datasets, the fine-tuned scorer checkpoint, the Word template and manuscript files, drafts, private notes
- Second-round human check: the annotators filled the sheet in Google Sheets; their files are re-saved here with values only.
