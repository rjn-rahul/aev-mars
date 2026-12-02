# AEV-MARS v2 Change Log

**Date:** 2026-11-04
**Changed file:** `AEV_MARS_Kaggle.ipynb`
**Original kept as:** `AEV_MARS_Kaggle.before_v2.ipynb`
**Not changed:** the paper, the slides, the report, the Colab notebook, and your old results.

---

## Update (same day): batching, 3 datasets, safe stop

Where this section disagrees with anything below, this section is correct.

| What changed | Why |
|---|---|
| **Batching:** LLM prompts now go in groups of up to 8 (`run_tasks`, `generate_batch`). The agents were rewritten to request replies instead of calling the LLM directly. | One-at-a-time calls would take 22–37 hours for 3 datasets. |
| **Climate-FEVER added:** all 307 test claims. SciFact stays at 300 and PUBHEALTH at 300. | Three domains make a stronger paper and match the introduction. |
| **"mixture" now maps to NEI** in PUBHEALTH. | NEI was only about 3% of claims. It is now 20% of the test split. |
| **Safe stop after 11 hours** (`MAX_SESSION_HOURS`). Saves, skips the remaining cells, and tells you to run again. | Kaggle ends sessions at about 12 hours. |
| **Results saved every 8 claims** in fixed chunks. | Fixed chunks keep batches the same after a resume. |
| **Fixed random seed per chunk**, deterministic GPU settings, and a fixed tie-break in Self-Consistency voting. | The old tie-break could change between sessions. |
| **`run_info.json` setup check:** each session compares the utility scorer and LLM output on a fixed test. If they differ, it refuses to continue. | Stops a run mixing two setups, for example a retrained scorer. |
| **LLM stays on one GPU.** | Splitting it across both T4s would slow it down. |
| **Scorer loads from the top-level saved folder.** | The old code could pick a checkpoint folder with no tokenizer. |
| **GPU memory errors split the batch.** Any other LLM error now stops the run. | An empty reply used to become a silent NEI. |

### v3 pilot results (20 claims per dataset): full run can start

Results are in `AEV_MARS_Results_v3_pilot/`. This is a health check on 20 claims per dataset, not paper data. All McNemar comparisons have Holm p = 1.0, so nothing is significant yet.

| Dataset | AEV-MARS Macro F1 | Best baseline Macro F1 | Abstained: first pilot, now | AEV-MARS hallucination | Lowest baseline hallucination |
|---|---|---|---|---|---|
| SciFact | 0.43 | 0.65 (BM25) | 95%, 15% | 10% | 16% (BM25) |
| PUBHEALTH | 0.64 | 0.69 (Self-Consistency) | 80%, 10% | 11% | 38% (Self-Consistency) |
| Climate-FEVER | 0.41 | 0.41 (BM25) | 85%, 15% | 13% | 49% (Dense) |

- **Across all 60 claims:** correct verdicts: AEV-MARS 35, Self-Consistency 38, BM25 37, Dense 35, Zero-Shot 26, MAD 25. Unsupported sentences: AEV-MARS 9 of 79 (11%), BM25 35 of 94 (37%), Dense 40 of 106 (38%), Self-Consistency 42 of 106 (40%), MAD 73 of 101 (72%).
- **Fixes confirmed on the real model:** abstention fell, sub-claim counts now vary from 1 to 4, and tau varies from 0.533 to 0.633.
- **Gate trade-off (10 claims):** without the gate, hallucination is 15% against 7% and Macro F1 is 0.54 against 0.46. The gate gives up some answers to cut hallucination. The paper must show both sides.
- **Weak spots:** on SciFact, AEV-MARS gave no final REFUTE verdict, which explains most of its low Macro F1. Decomposition and the critic showed almost no effect on the 10 ablation claims. For 25 of 60 claims, no evidence cleared tau, including 12 of 20 on Climate-FEVER, so the utility filter may do little there.
- **Do not change anything for these weak spots.** That would be tuning on test claims.

**Batch check:** same verdict 8/8, same text 3/8. The check passes, but the wording does change with batching on the real 7B model.

**Batch makeup affects answers:** first pilot and v3 used different `MAX_BATCH_TOKENS`. On SciFact, whose prompts are long, baseline batches changed: MAD changed 6 of 20 verdicts, Self-Consistency 2 of 20, and Zero-Shot, BM25 and Dense none. On Climate-FEVER, all 5 baselines gave identical text across the two sessions, and on PUBHEALTH nearly all did, which is good evidence of repeatability when batches match. So **`MAX_BATCH_TOKENS` must stay at 10000 for the whole full run**, and the paper should state this as a limitation, because bootstrap intervals do not capture it.

**Memory:** the one out-of-memory split printed before `BATCH CHECK`. That check is pilot-only and ignores the token limit. So the end-of-run warning appears to be a false alarm for the experiments, if no other out-of-memory line is in the log. The 14.5 GB peak may also come from that check.

**Scorer:** the retrained scorer gave a different test score from the first pilot (0.32022 against 0.30102). Retraining does not repeat exactly, so the full run must load this pilot's scorer and never retrain.

**Time:** SciFact 40 minutes, PUBHEALTH 22, Climate-FEVER 18, ablation 18. Full-run estimate: 19-23 hours.

**For the paper:** the pilot claims are part of the test set and the v3 fixes were made after seeing them. Report results with and without those 60 claims. Validation Pearson r was 0.67 on a random pair split, where one claim can appear on both sides.

### v3 fixes (made after the first pilot)

`RUN_TAG` is now `v3`, so these results stay separate from the first pilot. The previous notebook is saved as `AEV_MARS_Kaggle.before_v3.ipynb`.

**No threshold value changed.** `CONF_ABSTAIN`, `GROUNDING_MIN`, `tau_base` and the tau formula are the same. The pilot used test claims, so these are design fixes only, and the paper must say so.

| What changed | Why |
|---|---|
| **Grounding gate now compares each sentence with single evidence sentences and neighbouring pairs** (`evidence_windows`). | Gate model on saved answers: 16 of 19 pass, up from 8 of 19. Wrong evidence: 0 of 19 pass, same as before. |
| **Evaluator stays on whole evidence.** | It already works there: 31 of 34 SciFact AEV-MARS sentences supported with both methods. Leaving it unchanged keeps the grader independent of the gate. |
| **Low utility no longer ends a claim.** If no document clears tau, the top 5 go to the verifier, which can answer NEI. | 30 of 60 claims stopped here and never reached the verifier. The grounding gate still checks any SUPPORT or REFUTE answer. |
| **The full claim is always searched, as well as the sub-claims.** | Only sub-claims were searched, and many of them described study procedure, so the best documents could be missed. |
| **New decomposer prompt:** only as many statements as the claim really makes, and no test procedures. | It gave 4 sub-claims every time, so tau never changed. The pilot must confirm this works on the real model. |
| **A valid citation number is no longer required by the gate.** | The model sometimes misnumbers citations, which blocked answers on format, not content. |
| **A verifier NEI now counts as an answer, not an abstention.** | All 9 low-confidence cases were already NEI, which overstated abstention. |
| **The ablation now measures hallucination.** | It was blank for every variant, so it could not show what the gate does. |
| **`MAX_BATCH_TOKENS` raised from 8000 to 10000.** | The pilot peaked at 11.2 of 15.6 GB with 0 splits, and the run needs the time. The pilot must confirm 0 splits again. |
| **Each AEV-MARS answer now saves `tau`.** | Lets us check that the threshold really varies. |

**Correction:** the first analysis said baseline hallucination rates were probably overstated. That was wrong for the evaluator. Its result did not change between whole evidence and windows on the SciFact AEV-MARS answers (31 of 34 both ways), so only the smaller gate model needed this fix. Baselines were not replayed through the evaluator.

**Tested:**
- Each gate rule through the real `aev_mars_predict` with scripted replies: all passed.
- Whole notebook with a scripted model, including stop and resume: passed.
- Real gate model through the notebook's own code on the saved answers: 16 of 19 pass, 0 of 19 with wrong evidence.

**Not tested:** the new decomposer prompt and the low-utility change on the real model. The trained scorer was not in the zip. 19 answers is also a small sample.

**Time:** the pilot took 33 minutes for SciFact, 21 for PUBHEALTH and 15 for Climate-FEVER, with 36 for the ablation. Scaled up, the full run is roughly 20-30 hours, since more claims now reach the verifier. That is close to Kaggle's weekly 30 hours and needs 2-3 sessions. If the next pilot confirms this, lowering `ABLATION_CLAIMS` from 100 to 50 saves about 3 hours.

**Next pilot checks:** abstention well below 80%, sub-claim counts that vary, `BATCH CHECK` at least 7/8, and 0 out-of-memory splits.

### First pilot results (20 claims per dataset): do not start the full run yet

Results are in `AEV_MARS_Results_v2_pilot/`. No pipeline errors. With 20 claims per dataset, the scores below are only a health check and must not go in the paper.

| Dataset | Best baseline Macro F1 | AEV-MARS Macro F1 | AEV-MARS abstained |
|---|---|---|---|
| SciFact | 0.65 (BM25) | 0.15 | 95% |
| PUBHEALTH | 0.69 (Self-Consistency) | 0.33 | 80% |
| Climate-FEVER | 0.41 (BM25) | 0.28 | 85% |

Across the 60 claims: 30 stopped at the utility filter, 13 at the grounding gate and 9 at the confidence check.

**Causes found:**
- **Grounding gate compares a sentence with a whole abstract.** Replaying the real gate model on the saved answers: 8 of 19 answers pass now and 16 of 19 pass with sentence-sized evidence. With wrong evidence, 0 of 19 pass both ways. **Correction:** this section first said baseline hallucination rates were probably overstated too. Testing showed that was wrong; see "v3 fixes".
- **Citation format can block an answer.** 4 "ungrounded" claims had no valid citation number; the model sometimes cites a document number that was not shown, such as [4] with 1 document. 2 of them still had at least half of their sentences supported.
- **Low utility is a hard stop.** 30 of 60 claims never reached the verifier.
- **The threshold is not adaptive in practice.** The decomposer gave 4 sub-claims every time, so tau was always 0.633. Many sub-claims describe study procedure, not the claim.
- **Abstention is overcounted.** All 9 "low confidence" cases were already NEI from the verifier.

**Other findings:**
- On the 30 claims that reached the verifier, its verdict was right 21 times, against BM25 21 and Self-Consistency 22. So there is no sign yet of an accuracy gain over simple methods.
- 100% selective accuracy rests on only 8 answered claims and means nothing yet.
- The Climate-FEVER pilot sample had no REFUTE claims, which lowers its Macro F1 for every method.
- The ablation shows the same problem on 10 claims: 2 right with everything on, 8 with abstention off, against 7 for BM25.

**Rule for the fixes:** the pilot used test claims, so these are design fixes only. Thresholds stay fixed, and any tuning must use training claims. The paper must state this.

**Time:** PUBHEALTH took 21 minutes and Climate-FEVER 15 for 3 chunks each, and the ablation 36 minutes for 2 chunks. SciFact took 33 minutes in the fixed pilot. See "v3 fixes" for the updated full-run estimate.

**From the notebook log:** peak LLM GPU memory 11.2 GB of 15.6 GB, 0 out-of-memory splits. The `BATCH CHECK` line was not sent, so it is still unconfirmed on the real model.

### Pilot fix: out-of-memory messages (found in the first Kaggle pilot)

The first pilot printed `Out of memory on a batch of 8: splitting it` 5 times on SciFact. No claims were lost, but the code needed three changes.

| What changed | Why |
|---|---|
| **New `MAX_BATCH_TOKENS = 8000` limit.** Batch size x (longest prompt + reply length) must stay under it, so long prompts go in smaller batches. | Long prompts were running out of GPU memory in batches of 8. The value 8000 is a cautious starting choice, not a measured limit. |
| **Batches no longer depend on free memory.** | Self-Consistency uses random sampling (temperature 0.7), so an unplanned split could change its answers between runs. The other methods do not sample. |
| **The retry now happens after the failed attempt's memory is released.** | The old retry ran inside the `except` block, which kept that memory in use. |
| **The run now prints peak GPU memory and the number of splits.** | The pilot can show whether 8000 is too low or too high. |

**Tested:** the real `generate_batch` and `run_tasks` with a scripted model that runs out of memory: all 8 replies returned and memory released before each retry. The whole-notebook run with stop and resume also still passes. **Not tested:** the real model on the GPU, so the rerun pilot must confirm it. Long prompts now use smaller batches, so the 8-15 hour estimate may rise.

### Second update: automatic PUBHEALTH download and batch check

| What changed | Why |
|---|---|
| **New PUBHEALTH download links** (Hugging Face `bigbio/pubhealth`, `pubhealth_source`). | You asked to download instead of upload. All 3 old links returned 404, so the old loader could never have worked. |
| **Number labels now read correctly:** 0=true, 1=false, 2=unproven, 3=mixture. | The download stores labels as numbers and the notebook expected words, so every row would have been skipped. Label counts and labels on shared claims match your TSV files, which confirms this mapping. |
| **Leftover quote marks removed** from claims and explanations (`_clean_ph`). | The download keeps quote marks from the original CSV, which made the same text look different. |
| **Uploading is now optional.** If a `test.tsv` is attached, it is used instead of the download. | Use one route for the whole run. The two routes differ by a few rows, so they would pick a different random sample of claims. |
| **Batch check added to the pilot.** Compares 8 real Qwen 7B replies, batched vs one at a time, and prints `BATCH CHECK: same text x/8, same verdict y/8`. | This tests batching on the real model. If fewer than 7 of 8 verdicts match, it prints a warning: do not start the full run. |

**Comparison with your files before the cleaning step:** the download has 9,804 train and 1,231 test claims, and your files have 9,804 and 1,233 usable. Every shared claim had the same label.

**Check results:** see "Final checks" below.

### Final checks (all passed)

| Check | Result |
|---|---|
| PUBHEALTH download vs your files, after cleaning | Train: 9,804 of 9,804 claims match in text, label and evidence. Test: 1,228 of the 1,231 downloaded claims match. |
| Whole notebook, scripted LLM | Ran start to finish. A run cut off 4 times matched an uninterrupted run exactly. |
| Batching on a small real model (Qwen2.5-0.5B, CPU, real verifier-style prompts) | 8 of 8 replies identical, word for word. |

**Limits of these checks:**
- The batching check used a smaller model, on CPU, without 4-bit. The `BATCH CHECK` line in the pilot is the check on the real 7B model.
- That test also measured a 51.7x speedup. Do not use this number: it is far higher than batching normally gives and probably reflects CPU effects. The 8–15 hour estimate stays until the pilot measures real speed.
- The test replies were cut off at 100 tokens, and the small model's answers are weak. This check shows batching gives the same replies. It does not show answer quality.

### Will the results change if the run takes longer or stops?

**Not because of stopping or timing.** In a test with a scripted LLM, one run was cut off 4 times, at different points, and resumed. Its predictions, `main_results.csv` and `significance.json` were exactly the same as an uninterrupted run. If the time limit changes, only the number of sessions changes.

Results stay the same if these stay the same:
- The code, claims, thresholds, `BATCH_SIZE` and `CHUNK_CLAIMS`.
- The GPU type (always pick T4 x2).
- The saved utility scorer (always attach the earlier output when resuming).

Results **can** differ if these change:
- Package versions. Kaggle can update its environment, so turn on **Pin to original environment** if it is offered. The setup check stops the run if model output changes.
- A different GPU type, which can change results slightly.
- Pilot vs full run. These use different numbers of claims, so their scores will differ. That is expected.
- Batching vs the old one-at-a-time code. On a small test Qwen2 model the outputs matched 8 of 8. On the real 4-bit model the v3 pilot matched 8 of 8 verdicts but only 3 of 8 texts. Everything in the full run uses batching, so all methods are treated the same.

### Tested for this update

- Stop-and-resume check above, and the setup check refusing a changed model.
- Real downloads: SciFact (300 test claims), Climate-FEVER (307), and your PUBHEALTH files (1,233).
- Real Qwen tokenizer and chat template. The longest SciFact verifier prompt is 1,523 tokens, under the 3,072 limit.
- **Not tested at the time:** the real Qwen model on a GPU, so real speed, memory use and answer quality were still unknown. The first pilot then showed out-of-memory splits; see "Pilot fix" above.

### Time

About 13,500 LLM calls in batches averaging about 6 prompts. Estimate: **8–15 hours in total**, plus GPU setup. That is 1–2 sessions, so it may not finish in one. The pilot will show the real speed.

**How 30 hours fits:** as far as I know, 30 hours is Kaggle's weekly GPU total, and each session is capped at about 12. A single 30-hour session is not possible, but this run should fit within the weekly total.

### If a session stops

1. Open the finished version of the notebook and check that it says `NOT FINISHED YET`.
2. In the notebook editor, add that version's output as an input, and remove any older session's output. **Keep the v3 pilot's output attached too:** the scorer stays in that output, because a session that loads it does not save a new copy.
3. Click **Save Version → Save & Run All** again. Leave `PILOT_RUN` and all other settings unchanged.

### Full run progress

**Session 1 (finished at 40,052s, about 11h 07m):** SciFact finished all 300 claims in about 9h 42m. PubHealth reached 72/300, at about 68s per claim. Peak GPU memory was 12.7 GB of 15.6 GB, with 0 out-of-memory splits. The run stopped itself and saved its progress.

**Session 2 (finished at 14,560s, about 4h 03m):** resumed PubHealth at claim 72 and reached 296/300, at about 64s per claim. The scorer loaded from the uploaded dataset, and `Setup matches the earlier session.` confirmed the same scorer and LLM output as session 1. Peak GPU memory was 11.3 GB, with 0 out-of-memory splits. About 7.7h is left: 4 PubHealth claims, Climate-FEVER and ablation.

**Session 3 (still running at 16,602s):** PubHealth and Climate-FEVER finished, with 0 out-of-memory splits and a 9.0 GB peak. Climate-FEVER took about 4.4h. Ablation was still to come.

First full numbers, from the log (no significance tests seen yet):

| Dataset | AEV-MARS Macro F1 | Best baseline Macro F1 | AEV-MARS hallucination | Lowest baseline hallucination | AEV-MARS abstained |
|---|---|---|---|---|---|
| SciFact | 0.529 | 0.589 (Self-Consistency) | 14.8% | 22.0% (BM25) | 12.7% |
| PubHealth | 0.458 | 0.571 (Self-Consistency) | 14.7% | 33.0% (BM25) | 12.0% |
| Climate-FEVER | 0.409 | 0.511 (Dense) | 29.5% | 44.1% (Dense) | 26.1% |

So far the result is a trade-off: fewer unsupported sentences, but lower Macro F1 than the best baseline on all three datasets. Do not tune on these test claims. Before the paper claims a hallucination win, check whether the rate covers answered claims only, and compare methods on the same claims.

**Full run finished and checked:** `AEV_MARS_Results_v3.zip` holds all 23 files. Macro F1 and accuracy recomputed from the raw predictions match `final_metrics.json` for every method. There were no recorded errors, empty answers, or misaligned or duplicate claims, and the scorer fingerprint is 0.32022. Without the 60 pilot claims, no Macro F1 moves by more than about 0.014 and the pattern stays the same.

**Same-claim hallucination check (`aev-check` notebook on Kaggle):** the check reproduced every published hallucination rate exactly. Why it was needed: AEV-MARS drops weak answers, so its overall rate could partly come from skipping hard claims. Each row uses only claims where both methods made a SUPPORT/REFUTE claim. Intervals are 95% bootstrap intervals over claims, not corrected for multiple comparisons.

| Dataset | Baseline | After gate: AEV vs baseline | Before gate: AEV vs baseline |
|---|---|---|---|
| SciFact | BM25 | 0.135 vs 0.218, lower | 0.184 vs 0.220, no clear difference |
| SciFact | Dense | 0.129 vs 0.204, lower | 0.186 vs 0.226, no clear difference |
| SciFact | Self-Consistency | 0.135 vs 0.155, no clear difference | 0.188 vs 0.194, no clear difference |
| PubHealth | BM25 | 0.115 vs 0.318, lower | 0.174 vs 0.319, lower |
| PubHealth | Dense | 0.163 vs 0.328, lower | 0.201 vs 0.338, lower |
| PubHealth | Self-Consistency | 0.137 vs 0.286, lower | 0.183 vs 0.323, lower |
| Climate-FEVER | BM25 | 0.311 vs 0.471, lower | 0.408 vs 0.525, lower |
| Climate-FEVER | Dense | 0.297 vs 0.367, borderline (interval ends at 0) | 0.387 vs 0.415, no clear difference |
| Climate-FEVER | Self-Consistency | 0.300 vs 0.605, lower | 0.396 vs 0.618, lower |

AEV-MARS is also clearly lower than MAD in every row. Hallucination on claims the gate abstained on was 39.7% / 36.1% / 55.4% (SciFact / PubHealth / Climate-FEVER). Before vs after the gate, AEV-MARS went 20.5→14.8%, 20.3→14.7%, 41.0→29.5%.

**What this means:** the hallucination finding survives on PubHealth and on most of Climate-FEVER. On SciFact the advantage comes from the gate, and it doesn't beat Self-Consistency. An earlier note said the gate cuts unsupported statements "by about a third or more"; that is too broad and must not be used. Report the same-claim numbers instead.

**Significance and ablation:** on Macro F1, AEV-MARS is significantly better than Zero-Shot and MAD on SciFact and MAD on Climate-FEVER, significantly worse than Self-Consistency on PubHealth, and otherwise not significantly different by McNemar. On Climate-FEVER the bootstrap F1 intervals against Dense and Self-Consistency exclude 0, so those differences should still be reported. Ablation (first 100 SciFact claims) shows no significant F1 change for any component. Removing the decomposer or critic did not reduce F1 (+0.025 and +0.000). Removing the utility scorer gave the only F1 drop (-0.093), with an interval that includes 0. Removing the gate raised hallucination from 19.7% to 24.7%.

**Step 1 diagnosis, from saved outputs (no new run):** three design problems showed up.

- **The critic almost always disagrees:** 84%, 84% and 91% of claims (SciFact, PubHealth, Climate-FEVER), including about 37-43% of disagreements where it also wrote `Unsupported statements: None`. It was told to challenge, so it isn't a useful signal. This is a likely reason removing it changed nothing.
- **The utility scorer narrows or weakens the evidence:** AEV-MARS often sees 1 document, and when nothing passes tau it falls back to weak documents and mostly answers NEI (69-73% on SciFact and PubHealth). On PubHealth those 101 claims had raw accuracy of only 0.366. The scorer was trained on SciFact, so domain shift is a possible cause, not yet tested.
- **Baselines use different prompts:** Self-Consistency uses a looser prompt than RAG and the AEV-MARS verifier. Against RAG Dense with the same documents it answers NEI far less often, and 3-of-3 votes happen on 75-87% of claims. So some of its win may come from the prompt, not voting. The paper must disclose this.

`AEV_MARS_diagnostic_step1.py` tests the gate on every method, sentence pruning, a correct-and-grounded score, equal-count comparisons and retrieval. It was tested on the saved predictions with stand-in NLI answers, not yet with the real models.

**Step 1 diagnostic results (Kaggle `aev-check`, about 36 min of GPU):** the gate reproduced the saved run exactly (160/160, 163/163, 183/183). Every number here is exploratory: it comes from test claims the run already scored.

| Dataset | AEV-MARS final F1 / halluc | AEV before gate F1 / halluc | AEV + prune F1 / halluc | Best baseline F1 / halluc | Self-Consistency + prune halluc |
|---|---|---|---|---|---|
| SciFact | 0.529 / 14.8% | 0.606 / 20.5% | 0.606 / 8.7% | 0.589 / 22.3% (SC) | 10.0% |
| PubHealth | 0.458 / 14.7% | 0.513 / 20.3% | 0.513 / 5.1% | 0.571 / 35.7% (SC) | 9.4% |
| Climate-FEVER | 0.409 / 29.5% | 0.532 / 41.0% | 0.532 / 10.0% | 0.511 / 44.1% (Dense) | 21.1% |

- **Turning answers into NEI (the current gate) costs F1 for every method.** It also hurts REFUTE badly.
- **Pruning keeps the verdict and removes only unsupported sentences.** That kept F1 unchanged and cut measured hallucination by about 55-90% for every method. Caveat: the gate and the evaluator are both NLI models, so part of this is by construction. A human check is needed before the paper relies on it.
- **AEV-MARS before the gate vs baselines (McNemar, Holm):** significantly better than Dense on SciFact (+0.084), BM25 on PubHealth (+0.074) and MAD everywhere. It is significantly worse than Self-Consistency on PubHealth (-0.059). It is not significantly different from Self-Consistency on SciFact (+0.017) or Climate-FEVER (+0.022). PubHealth vs Dense passes Holm (p=0.040), but the bootstrap F1 interval includes 0.
- **Retrieval is the main error source:** with a gold document in its evidence, AEV-MARS's raw accuracy is 0.647 / 0.620 / 0.590. Without one, it falls to 0.281 / 0.254 / 0.556. Gold-document recall was 83% / 79% / 60%. On Climate-FEVER, the utility filter dropped gold documents that Dense had found for 55 claims.
- **Clipping cuts evidence:** on SciFact, 55 of 188 claims had a gold rationale sentence beyond the 1,500-character clip, and 18 had all of them cut.

**Pruning analysis (from `diag.json`, no GPU):**
- **The gate and the evaluator are not the same judge:** they agree on 61-90% of sentences. Sentences the gate removed were mostly unsupported by the evaluator (34-91%). Sentences it kept had 5-21% unsupported.
- **On the same claims after pruning, AEV-MARS is not clearly lower than the others.** The only exception is BM25 on PubHealth (0.9% vs 10.8%). So pruning itself is a method-agnostic fix.
- **What AEV-MARS does better:** its explanations survive pruning. Only 6% / 7% / 11% of its answers lose every sentence, vs 27% / 38% / 50% for Self-Consistency. It also keeps the most sentences (67% / 61% / 50%; Dense is a close 49% on Climate-FEVER).
- **Human audit:** `AEV_MARS_human_audit/` holds 150 blinded sentences: 25 kept and 25 removed per dataset, from AEV-MARS (before the gate) and Self-Consistency, random seed 42. `audit_key_DO_NOT_OPEN.csv` holds the gate and evaluator decisions. `HOW_TO_LABEL.md` gives the rules. The goal is to measure how often people agree with the gate and evaluator.

**Decision (8 Nov 2026): option B.** Write the paper from the v3 results and the human audit, plus one confirmation run on fresh claims. No v4 redesign for now; v4 ideas go to future work.

**Confirmation run setup:** `PREREGISTRATION_confirm.md` fixes the hypotheses before the run. H1: pruning lowers hallucination for every method. H2: AEV-MARS's answers lose all sentences under pruning less often than Self-Consistency's. `AEV_MARS_Kaggle_confirm.ipynb` is the v3 notebook with only these changes:
- `RUN_TAG = "confirm"`
- 300 PubHealth claims not in v3, matched by text, seed 43 (931 were unused)
- methods BM25, Dense, Self-Consistency and AEV-MARS only
- no ablation
- a check that the scorer and LLM give the same output as v3
- the preregistered analysis cell

Everything else is unchanged. Before the run, the analysis cell was tested on the v3 PubHealth outputs and reproduced the diag numbers exactly (for example AEV-MARS pruned 5.1%, none kept 7.4% vs Self-Consistency 37.8%). Claim selection was tested to give 300 claims with no v3 overlap, the same every time. Note: Holm p-values here use 3 baselines, not v3's 5, so they differ slightly from earlier tables.

**Audit sheet labelled by an AI, not a person (8 Nov 2026):** `audit_sheet_AI.csv` (an identical copy is `audit_sheet_completed.csv`) has all 150 rows labelled (116 S, 34 N), each with a written note. The file name and notes show an AI model did the labels. **This must not be reported as a human audit.** It may be reported as an "LLM judge" check if the model is named. Results against the key:
- **Gate:** agreement 62% (Cohen's kappa 0.24).
- **Evaluator:** agreement 75% (kappa 0.36). Agreement was highest on Climate-FEVER (kappa 0.44 / 0.54) and lowest on PubHealth.
- **Kept sentences:** the AI judged 8 of 75 not supported, so the gate is fairly precise.
- **Removed sentences:** the AI judged 49 of 75 supported. So the gate may prune too aggressively, which would also inflate the "no sentence left" numbers.

These need a human check before the paper relies on any of them.

**Confirmation run results (Kaggle `aev-confirm`, 9 Nov 2026, about 3.6h):** `Setup matches the v3 run.`, 300 fresh claims with 0 overlap, 0 out-of-memory splits, 11.2 GB peak. Every preregistered analysis finished and was saved (`results_confirm/pubhealth_final.json`, `significance.json`, `confirm_analysis.json`, figures).
- **H1 confirmed for all 4 methods:** pruning lowered hallucination by 0.168 to 0.254. Pruned rates: BM25 8.8%, Dense 5.2%, Self-Consistency 8.4%, AEV-MARS 4.2%.
- **H2 (primary) confirmed:** answers left with no sentence after pruning were 10.7% for AEV-MARS vs 37.8% for Self-Consistency (difference -0.270, CI [-0.342, -0.199]). The secondary test vs Dense was also confirmed (-0.118). Vs BM25 it was not confirmed (-0.061, CI includes 0).
- **Secondary, Macro F1 of AEV-MARS before the gate:**
  - vs BM25: better, +0.069 (Holm p 0.006, CI excludes 0)
  - vs Dense: +0.041 (Holm p 0.037, but the CI includes 0)
  - vs Self-Consistency: -0.048 (Holm p 0.023, but the CI includes 0)
  
  The last two are mixed and should be described as such.
- **AEV-MARS after the gate** (v3-style) again lost to Self-Consistency on F1: 0.442 vs 0.578, Holm p < 0.001. The gate abstained on 16%.
- **Same-claim hallucination after pruning:** no clear difference between methods. This matches v3: pruning helps every method about equally.
- **Matches v3:** the confirmation numbers closely match v3 PubHealth (none kept 7.4% vs 37.8% in v3), so the exploratory findings hold on fresh claims.
- **Caveat:** the AI-labelled sheet suggests the gate may remove many supported sentences. That would make "no sentence left" partly a measure of gate strictness, so a human audit is still needed.

**Confirmation files checked (9 Nov 2026):** the Kaggle output was downloaded as `results (2).zip`, and `results_confirm` was copied to `AEV_MARS_Results_confirm/`. Checks:
- 300 unique claims, none overlapping v3, the same claim order for every method, 0 pipeline errors
- scorer fingerprint 0.32022
- recomputed Macro F1 matches the log (AEV-MARS 0.442 final, 0.530 before the gate; Self-Consistency 0.578)
- "no sentence left" rates recomputed from the saved rows match the log

The leftover `results (2)` folder (data and a scorer copy) can be deleted once the user agrees.

**Bug (my mistake, export only):** replacing the ablation cell also removed `HIDDEN_KEYS`, so the export cell failed with `NameError` after all the analysis had been saved. As a result, `final_metrics.json`, `main_results.csv` and the zip weren't made. Results are not affected. Fixed in `AEV_MARS_Kaggle_confirm.ipynb` after the run (only this one line was added). No rerun is needed.

**Robustness check prepared (13 Nov 2026):** the user decided to skip the human audit. To show the findings don't depend on one automatic judge or one gate setting, `AEV_MARS_robustness_check.py` re-scores the saved outputs (v3 and confirmation, no LLM) with a second evaluator (`facebook/bart-large-mnli`) and gate thresholds 0.3 / 0.5 / 0.7. This was planned in `PREREGISTRATION_confirm.md` under "Changes after this file was written", and is labelled as added after the confirmation results.

Tests before Kaggle:
- **Logic:** run on all real saved predictions with stand-in models. It reproduced every known number: the gate matched on all claims, the first evaluator matched exactly, and confirm "no sentence left" was 10.7% vs 37.8% with CI [-0.342, -0.199]. It also handles the second evaluator being unavailable.
- **Real models (on CPU here):** on 16 real sentences, the gate and first evaluator matched Kaggle's saved decisions 16/16. The second evaluator loads and gives valid scores. Both the second evaluator and its fallback were checked for label order and 512-token truncation.

**Robustness check results (Kaggle `aev-robust`, 13 Nov 2026, 51 min; `robust.json` saved in the project):** the gate and first evaluator reproduced every earlier decision on all 4 sets (160/160, 163/163, 183/183, 177/177; evaluator gap 0.0000). The second evaluator was `facebook/bart-large-mnli`.
- **The evaluators agree reasonably:** first vs second evaluator 79-80% agreement (kappa 0.44-0.60). Gate vs second evaluator kappa 0.41-0.62.
- **Pruning lowers hallucination for all 4 methods** on all 4 sets, under both evaluators and at all three gate thresholds (0.3 / 0.5 / 0.7). Every 95% interval is below 0.
- **Fewer AEV-MARS answers lose all support than Self-Consistency answers:**
  - judged by the second evaluator, AEV-MARS is lower on all 4 sets (confirm 9.0% vs 25.3%, PubHealth 4.9% vs 27.4%, Climate-FEVER 7.7% vs 38.2%, SciFact 0.6% vs 13.5%)
  - judged by the first evaluator, lower on 3 of 4; SciFact is not clear (1.9% vs 5.2%, CI includes 0)
  - judged by the gate, lower at every threshold on every set
- **Conclusion:** neither main finding depends on the choice of evaluator or the 0.5 threshold. The human audit is still absent, and the paper must say so as a limitation.

**New finding: grounding does not predict correctness (13 Nov 2026, no GPU, `AEV_MARS_grounding_signal.py`).**

*Why:* the user asked what would give the paper a new idea, since careful measurement alone may not be enough. The first idea was to use the gate's grounding score as a confidence signal instead of a yes/no block.

*What happened:*
1. **Explored on v3 only.**
   - The grounding score barely predicted whether a verdict was correct: pooled AUROC 0.534–0.557.
   - Each method's own confidence did a little better: 0.52–0.68.
   - Answers the gate would block were mostly correct: 71% on PubHealth, 56% on Climate-FEVER, 64% on SciFact.
   - So the idea failed as a confidence signal. But it explains why the hard gate costs F1: it throws away answers that are mostly right.
2. **Test fixed in writing first.** Added as H3 to `PREREGISTRATION_confirm.md` *before* running on the confirmation claims. It is labelled post hoc, because H1, H2 and the confirmation F1 were already known, and the F1 drop partly hints at H3b.
3. **Run once on the 300 fresh PubHealth claims** (`grounding_signal_confirm.json`):
   - **H3a confirmed:** grounding AUROC for a correct verdict is **0.502**, CI [0.44, 0.562], so the upper bound is below 0.65. It is no better than chance.
   - **H3b confirmed:** **76.3%** of the answers the gate would block are correct, CI [0.691, 0.829] (n = 257).
   - **AEV-MARS:** blocked answers are as accurate as passed ones (+0.036, CI [-0.108, 0.184]). AEV-MARS's own confidence (AUROC 0.634) beats grounding (0.487); the difference CI is [-0.273, -0.028]. Answering only the top 60% gives 84% accuracy by confidence vs 75% by grounding.
4. **Exploratory check, not preregistered:** using either evaluator's grounding as the signal gives the same picture (AUROC 0.47–0.57 on all 4 sets). So it doesn't depend on the gate model.

*What it means for the paper:* this is the new central claim.
- **Grounded ≠ correct:** whether an LLM's explanation is supported by the evidence carries almost no information about whether its verdict is right.
- **Consequence:** gating verdicts on explanation grounding discards mostly-correct answers. That is why AEV-MARS lost F1 after the gate.
- **The fix:** enforce grounding on the explanation (pruning), which cuts hallucination without touching accuracy (H1).
- **Why the claims fit together:** they come from one mechanism, not separate observations.
- **Caveat:** "correct" is measured against dataset labels. Climate-FEVER's v3 numbers were the weakest for H3b.

**Should there be a v4? No (14 Nov 2026).**

*Why:* the user asked for v4 code changes that could raise F1, addressing the critic, REFUTE handling and the abstention threshold, and shared outside critiques. The proposals and diffs are in `AEV_MARS_v4_proposed_changes.md`. Nothing was run on GPU, and no notebook was changed.

*What the v3 data showed (exploratory, already-seen claims, used to decide whether v4 is worth running, not to set anything):*
- **Abstention threshold:** moving the confidence threshold from 0 to 0.6 changes F1 by less than 0.01. The whole F1 loss comes from the grounding gate. So a "smarter threshold" can't help; pruning instead of blocking does (F1 0.513 / 0.532 / 0.606 vs SC 0.571 / 0.509 / 0.589).
- **Critic:** it has a signal (agree 79–92% correct vs disagree 55–78%) but disagrees on about 77% of answers. A rough simulation of voting where it disagrees lowers F1 on all 3 sets.
- **REFUTE:** AEV-MARS answers NEI for 54 of 92 gold-REFUTE PubHealth claims (SC: 14). An NLI contradiction rescue helps PubHealth (+0.03) but hurts SciFact (-0.13) and Climate-FEVER (-0.03).
- **No fresh claims for some datasets:** SciFact has none left (all 300 dev claims used, test labels hidden), and Climate-FEVER's test part is fully used. A fair v4 test would be limited to PubHealth plus the unused Climate-FEVER 80%.

*Decision:* no v4. The paper reports pruning instead of blocking, using numbers already measured. The REFUTE prompt and the critic go to future work.

*Response to the outside critiques:*
- The F1 gap and the abstention ablation are explained by H3.
- AEV-MARS beats SC on explanation survival on all 4 sets.
- The "trade-off" framing is dropped.
- Two limitations are conceded: one 7B model, and the critic adds no F1.

**Human audit received, not finished (17 Nov 2026):** `labels_annotator1.xlsx`, labelled by hand by one person.

*Checks:*
- all 150 rows are present
- the sentence and evidence text matches `audit_sheet.csv` exactly, so no rows were moved or edited
- rows 1–99 are labelled (83 S, 13 N, 3 U; one note); rows 100–150 are blank
- the labels differ from the AI-labelled sheet on 22 of 99 rows, so they weren't copied from it
- the 99 done rows are balanced: 14–18 per dataset and gate decision

*Decision:* the labels are **not compared with the key yet**. Seeing the results could change how the last 51 rows get labelled. The user was asked to finish rows 100–150 first.

**Human audit results (17 Nov 2026, `labels_annotator1.csv`, script `AEV_MARS_audit_analysis.py`, output `audit_results.json`):**

*Checks:*
- all 150 rows labelled (109 S, 38 N, 3 U), with the text unchanged
- rows 1–99 are identical to the earlier xlsx
- all 150 rows matched the saved outputs, and the gate and evaluator decisions match the key

*Results:*
1. **Agreement with the human is weak for every automatic judge:** gate kappa 0.13 (56% agree), first evaluator 0.17 (66%), second evaluator 0.16 (60%).
2. **The gate points the right way but is too strict.**
   - The human calls 81% of kept sentences supported and 68% of removed sentences supported. The difference CI [-0.004, 0.268] just includes 0.
   - By dataset: SciFact 13% vs 33% unsupported (kept vs removed), PubHealth 8% vs 24%, Climate-FEVER 36% vs 40% (no difference).
3. **H1 judged by the human** (weighted to the real kept/removed mix): hallucination falls from 0.259 to 0.197. The CI [-0.134, 0.014] is not clearly below 0. On the same rows, both NLI evaluators show much larger drops (0.334 → 0.056 and 0.466 → 0.153; both CIs below 0).
4. **Labelling changed between sittings.**
   - Rows 1–99 have 13% N; rows 100–150 have 49% N, though the dataset, method and gate mix is the same.
   - Agreement with the AI-labelled sheet fell from kappa 0.43 to 0.00, and with the first evaluator from 0.24 to 0.13.
   - So either the labeller became stricter (for example, applying the "one extra detail = N" rule) or the second sitting was rushed. This can't be told apart from the data.

*What it means:*
- **H3 (grounding ≠ correct) isn't affected,** because it doesn't use human labels.
- **H1 and H2 hold according to the NLI judges, but a human sees a much smaller effect, in the same direction.** The NLI judges agree only weakly with a person, and the gate removes many sentences a person calls supported. So "no sentence left" (H2) partly measures how strict the gate is.
- The paper must report this plainly. The pruning claim has to be worded as "NLI-judged". It's also a finding in its own right: NLI-based hallucination metrics overstate the gains a human sees.

*Follow-up (17 Nov 2026):*
- The user confirmed Annotator 1 (an author) judged more strictly in the second sitting.
- Each sitting separately: the gate's kept sentences are judged supported more often than its removed ones in **both** sittings (94% vs 80% in rows 1–99, 58% vs 44% in rows 100–150). The first evaluator shows the same (94% vs 73%, 55% vs 38%).
- So strictness moves the overall level but not the direction or the gap of about 14 points.
- A second labeller is optional, not required.

*Recommended next step (original):* a second, independent labeller for all 150 rows.

*Decision (17 Nov 2026):*
- No second labeller is available, and an AI must not stand in for a human.
- The user asked not to lean on the audit. It will be reported **briefly**: one paragraph in an appendix and one line in Limitations, as a supporting check by one annotator, not a main result.
- It is still reported, not dropped. `PREREGISTRATION_confirm.md` promises it, and leaving out an unfavourable check would be selective reporting.
- The main claims rest on H3 (no human labels) and on H1 and H2, worded as NLI-judged with the robustness check. Human-to-human agreement would show whether the task itself is ambiguous (so low model-human agreement is expected) or whether the NLI judges are poor. It would also settle the drift between sittings. Ask Annotator 1 (an author) what changed between the sittings.

**Second-model check prepared (17 Nov 2026, not run yet):**

*Why:* every result uses one LLM (Qwen2.5-7B), the most common critique. The user chose to test a second model before submission, targeting IEEE Access.

*What:* `AEV_MARS_Kaggle_model2.ipynb` is the confirmation notebook with these changes only:
- **Model:** `LLM_ID = "mistralai/Mistral-7B-Instruct-v0.3"`. It is open (Apache 2.0) and needs no token. Llama 3.1 8B was not used because it needs manual approval from Meta.
- **Tokenization:** prompts are tokenized with `add_special_tokens=False`, because Mistral's tokenizer would otherwise add a second start token. Checked: this changes nothing for Qwen.
- **Claims:** 200 fresh PubHealth claims that neither earlier run used (seed 44; 633 remain).
- **Setup check:** the scorer is checked against v3; the LLM sample answer is only printed.
- **New cell:** runs H3 and saves every sentence's gate and evaluator probability (`model2_scores.json`).
- **Plan fixed first:** written to `PREREGISTRATION_confirm.md` before the run.

*Tests (scratchpad `test_model2.py`, `test_model2_real.py`):*
- every cell parses
- only the intended cells changed
- claim selection excludes all 600 used claims and is repeatable
- the H3 cell, fed the confirmation data, reproduces the confirmation H3 numbers exactly
- on CPU, the real gate and evaluator gave the same decisions as the Kaggle robustness run on 25/25 sentences (largest probability gap 0.003)

*Not tested:* Mistral itself on GPU (speed, memory, answer format). Estimated 3–4h of GPU.

**Paper first draft (17 Nov 2026), target IEEE Access:** `paper/aev_mars_ieee.tex`, `paper/references.bib` and `paper/fig_risk_coverage.pdf`.

*How numbers are kept checkable:*
- `AEV_MARS_paper_numbers.py` recomputes every number from the saved results into `paper_numbers.json` and draws the figure.
- Each number in the .tex has a `% src:` comment naming its key.
- The script asserts that v3 F1 matches `main_results.csv`.

*Framing:*
- **Main claim:** "grounded ≠ correct, prune don't block".
- **Stage labels:** v3 exploratory, confirmation preregistered, robustness and H3 post hoc.
- **Disclosures:**
  - SC is more accurate on PubHealth
  - the critic adds nothing
  - the human audit is reported briefly as supporting only
  - all limitations are listed, including the SC prompt difference, batching, pilot fixes, dataset-provided corpora and sentence-extraction fragments

*Checks:*
- LaTeX environments and braces balance
- all 41 citations are in the .bib
- no undefined references

*Not yet checked:*
- **Compiling:** no LaTeX installed locally, so the draft must be compiled on Overleaf.
- **References:** each needs checking against the publisher's page.
- **Placeholders (red):** authors, repository link and the second-model section.

*Correction made while drafting:* the Syria example was first described as content spanning more than two evidence sentences. It actually spans two adjacent sentences, which the gate sees as a pair, so the text now says the small gate model misses a correct paraphrase.

**Why session 2 has an extra check:** session 2 needs two outputs from the same notebook, because the scorer is only in the pilot's output and the results are only in session 1's output. It isn't confirmed that Kaggle keeps both versions attached. If the scorer went missing, the notebook would retrain it, spend quota, and then stop at the setup check. So a small cell at the top now counts both sets of files and stops the run in seconds if either is missing. It doesn't change any results.

**What the check found:** it printed `0 scorer files, 4 result files`, so session 1's results are safe, but the newest output replaced the pilot's output in the Input panel. The check stopped the run before any retraining. The first idea was a small notebook that copied the scorer from the pilot version, but that notebook received the newest output instead, which has no scorer. The fix is to download the four scorer files from the pilot version's Output tab (`config.json`, `model.safetensors`, `tokenizer.json`, `tokenizer_config.json`) and upload them as a private Kaggle dataset. A cell at the top of `aev1v3` copies them to `/kaggle/working/utility_scorer_checkpoint`, where the notebook already looks. The scorer's weights aren't changed, and the setup check must still match the earlier session's scorer output.

**Session 3 check:** the file count can't show which session's output is attached, because it may stay at 4 until PubHealth finishes. So the top cell now also prints the saved claims per dataset. That number must match the `Time limit reached` line from session 2. Session 3 uses `MAX_SESSION_HOURS = 11` after the weekly quota reset.

**Time left after session 1:** about 12h (PubHealth 4.3h, Climate-FEVER 4.6h, ablation 3h). Session 2 uses `MAX_SESSION_HOURS = 4` to stay inside the quota left this week. Session 3 goes back to 11 after the weekly reset.

---

## 1. Read this first: numbers in the paper that cannot stay

These problems came up while checking the paper against the raw data. None of these numbers should go into a submission until the new run replaces them.

| Paper location | What the paper says | What the data shows |
|---|---|---|
| Table III (ablation) | F1 drops of -0.0481, -0.0651, -0.0851, -0.0997 | **Not measured.** The first three are constants typed into the notebook, and "w/o Utility Scorer" is just the RAG-BM25 row copied in. The one real saved run (`ablation_results.json`) gives completely different numbers: full system F1 = 0.1667. |
| Section VI-E (significance) | p = 0.0041, 0.0218, 0.0384, 0.0461, "all significant" | **Does not match the predictions.** Recomputed from `scifact_final.json`, Wilcoxon gives p = 0.04 (MAD), 0.19 (Dense), 0.38 (BM25), 0.49 (Zero-Shot). The correct test for right/wrong pairs (exact McNemar) finds **none** significant: p = 0.13 to 0.72. |
| Table II, hallucination column | Baselines 0.58 to 0.68, AEV-MARS 0.00 | **Not from `main_results.csv`**, which has baselines 0.00 and AEV-MARS 0.40. The baseline values in the paper equal 1 minus accuracy, so they measure wrong answers, not hallucination. |
| Table IV (case study) | Detailed CXCL10 example with utility scores and agent quotes | **Not found in the results.** "CXCL10" does not appear in any saved prediction. It needs replacing with a real example from the new run. |
| Section VI-B | "the Adversarial Critic affirmed the reasoning" whenever AEV-MARS gave a verdict | At least 7 of the 30 answered claims have confidence 0.40, which is what the code produces when the critic disagrees. |
| Abstract, Section VI-B | Calibrated abstention on low confidence | The confidence check could never run (see change 5). All 20 abstentions came from the evidence filter. |
| Introduction, Section V | Evaluated on SciFact, PubHealth and Climate-FEVER | Only SciFact results exist, on 50 claims. |
| Section V, PubHealth | 11,832 claims, split 51.2 / 35.4 / 13.4% | The files you have contain 12,251 usable claims. The split is 51.5 / 45.4 / 3.1% as the code maps labels, or 51.5 / 30.8 / 17.8% if "mixture" counts as NEI. Neither matches. |

---

## 2. What changed in the notebook, and why

### Fixes that change the results

**1. Verdict reading**
- **What:** New `parse_verdict` reads the labelled `Verdict:` line. If there is none, it uses the last label mentioned.
- **Why:** The old code said REFUTE if the word "refute" appeared anywhere, even in "this does not refute the claim". Re-reading your saved LLM text with the new parser changes many verdicts:

| Method | Old correct (of 50) | New correct (of 50) |
|---|---|---|
| RAG-BM25 | 20 | 22 |
| RAG-Dense | 19 | 27 |
| Multi-Agent Debate | 16 | 21 |
| AEV-MARS | 24 | 30 |

This is only an estimate from old outputs, but it shows the bug affected the comparison. The "Multi-Agent Debate collapse" in the paper was at least partly this bug (48 of 50 verdicts were REFUTE).

**2. Hallucination metric**
- **What:** Each factual sentence of the reasoning is now checked against the evidence with an NLI model, for every method, on answered SUPPORT/REFUTE claims. Abstentions are not counted. Zero-Shot shows n/a because it has no evidence to check.
- **Why:** The old metric counted abstentions as hallucinations (all 20 of AEV-MARS's), never measured the baselines, passed the gold label where the claim belonged, and used wrong answers as the Zero-Shot score.

**3. Ablation study**
- **What:** Removed the typed-in numbers. `aev_mars_predict` now has real on/off switches, and each row comes from a real run on the same claims, with a confidence interval on the difference.
- **Why:** See section 1. The old live version also could not run, because the functions it called did not exist.

**4. Significance tests**
- **What:** Replaced Wilcoxon with exact McNemar tests plus Holm correction, and added bootstrap 95% confidence intervals for Macro F1.
- **Why:** McNemar is the standard test for paired right/wrong outcomes. Holm correction is needed because five comparisons are made at once.

**5. Abstention**
- **What:** AEV-MARS now abstains when confidence is below 0.5 after the critic step, or when the reasoning is ungrounded. Each abstention records its reason.
- **Why:** The old check compared average utility to tau, but only evidence above tau reached it, so it could never fire. Confidence and critic disagreement never caused an abstention.

**6. Critic re-check results were misaligned**
- **What:** After re-retrieval, the utility scores, evidence and critic result now all describe the same final evidence. The critic checks the new reasoning again.
- **Why:** The old code saved the new evidence with the old utility scores, and kept the critic's verdict on the old reasoning.

### Changes that reduce real hallucination

**7. Verifier must cite evidence.** Prompts say to use only the given evidence, and every sentence must end with a citation such as `[2]`. *Why:* this makes each statement checkable, and an answer with no valid citation is rejected.

**8. Critic has a clear job.** It now lists statements the evidence does not back, and sees the numbered evidence and up to 1,200 characters of reasoning instead of 300. *Why:* the old critic often saw only a cut-off piece of the reasoning.

**9. New grounding gate.** Before answering, AEV-MARS checks its reasoning with NLI. If under half the sentences are supported, it abstains. *Why:* this catches unsupported answers before they are given.

The gate uses `nli-deberta-v3-small` and the final metric uses a different model, `DeBERTa-v3-base-mnli-fever-anli`. *Why:* if the same model did both, AEV-MARS would be graded by its own filter and a low score would mean little. **State this in the paper.**

### Bigger and fairer experiments

**10. More claims.** SciFact goes from 50 to all 300, plus 300 random PUBHEALTH claims with a fixed seed. *Why:* with 50 claims, one claim moves accuracy by 2 points.

**11. PUBHEALTH loading.** The notebook downloads PUBHEALTH automatically, or uses TSV files if you attach them, and skips rows with missing text. *Why:* no PUBHEALTH results exist, and empty cells would have been indexed as the word "nan".

**12. Whole corpus indexed.** Removed the 10,000 document limit. *Why:* train documents load first, so the limit would have dropped test documents.

**13. Prompts use the chat format.** `generate_response` now uses Qwen's chat template. Evidence is clipped per document instead of cutting off the end of the prompt. *Why:* long prompts used to lose their final instructions, and a raw prompt makes the model ramble. This also shortens replies, which saves GPU time.

**14. Baselines save usable reasoning.** Self-Consistency now saves a real chain instead of "Majority Vote". All methods save full evidence. *Why:* otherwise the hallucination check could not treat methods equally.

### Running safely

**15. Separate results folder.** Results go to `results_v2/`, and old results are no longer imported. *Why:* the old resume logic would have mixed old-code predictions into the new run.

**16. Safer resume.** Saves every 8 claims and stops if the claim list has changed.

**17. Pipeline errors are shown.** Errors print a warning. *Why:* they used to look like normal abstentions.

**18. New outputs.** Risk-coverage figure, `significance.json`, and extra CSV columns (claim count, confidence intervals, contradiction rate, sentences checked).

---

## 3. One change from my earlier advice

I suggested running 3 seeds. I dropped this. The LLM runs without random sampling, so 5 of the 6 methods would give identical answers each time, and 3 seeds would only triple the cost. Bootstrap confidence intervals over the claims show the uncertainty at no extra GPU cost.

---

## 4. What was tested, and what was not

**Tested on this computer (CPU), all passing:**
- The whole notebook ran from start to finish with a scripted stand-in for the LLM.
- Real PUBHEALTH file loading, and both real NLI models, which load and label simple examples correctly.
- All metrics, figures, significance tests and file export.
- Each ablation switch really turns off its component.
- Resume re-runs only the missing claims.
- Parser checks on sample text and on your saved outputs.

This testing found and fixed one crash when saving the significance results.

**Not tested:** anything on a real GPU, or with the real Qwen model and DeBERTa scorer. The chat template, real answer quality, and how often the grounding gate abstains are all unknown. That is what the pilot is for.

**Backup note:** while working, I accidentally overwrote the first backup. I rebuilt `AEV_MARS_Kaggle.before_v2.ipynb` from a saved copy of every cell. All 30 cells match their original lengths, and the notebook had no saved outputs to lose. The file is 56 bytes smaller than the original (78,708 vs 78,764), most likely from JSON formatting.

---

## 5. How to run

1. Upload the notebook to Kaggle. All 3 datasets download automatically, so no dataset upload is needed.
2. Turn on GPU T4 x2 and Internet.
3. Click **Save Version → Save & Run All** with `PILOT_RUN = True` (the default). This does 20 claims per dataset.
4. Check the pilot (below).
5. Set `PILOT_RUN = False` in Section 1 and run again.
6. If it says `NOT FINISHED YET`, follow "If a session stops" in the update at the top.

### Checking the pilot

- **`BATCH CHECK`:** at least 7 of 8 verdicts should match. If not, do not start the full run.
- **Any `WARNING: pipeline errors`:** stop and fix this first.
- **`ungrounded` is most of the abstentions, or abstention is over 80%:** the gate is too strict. Long abstracts can make NLI answer "neutral". Lowering `GROUNDING_MIN` (for example to 0.3) is the first thing to try.
- **Time per claim:** tqdm shows this. Use it to estimate the full run.

Pilot claims are part of the test set, so use the pilot to catch breakage, not to tune for better scores. If you change a threshold, record it here and say so in the paper.

### Time

See the Time section in the update at the top. If the run is too long, reduce `NUM_CLAIMS["pubhealth"]` to 150 and `ABLATION_CLAIMS` to 50 before the full run starts, not partway through it.

---

## 6. Points the paper must state

1. **PUBHEALTH "mixture" label:** now maps to NEI, so the paper must say that.
2. **PUBHEALTH evidence:** the code uses fact-checker explanations, which often state the answer directly. Scores may look high.
3. **Utility scorer:** trained on SciFact only, so it is applied to the other two datasets without retraining.

---

## 7. Limitations to state in the paper

- AEV-MARS outputs NEI when it abstains, so abstentions on true NEI claims count as correct in accuracy and F1 (9 of 20 in the old run). Report selective accuracy and coverage alongside them.
- The hallucination check depends on NLI quality and skips commentary sentences, so it is an estimate.
- SciFact's public "dev" set is the test set here. All thresholds were fixed before seeing the new results, and should stay that way.

---

## 8. After the run

Send me the results zip. I'll then redraft the paper from the new numbers: Results, Method, Introduction, and the Abstract last, checking every number against the CSV.

**Paper workspace (copy, not a move):**
- **What:** a copy of every current file the paper relies on, in `AEV_MARS_Paper_Workspace/`, about 51 MB:
  - `docs/`: this log, the preregistration and the v4 proposals
  - `notebooks/`: the v3 and confirmation notebooks
  - `scripts/`: the diagnostic, robustness, grounding-signal and audit scripts
  - `results/`: the v3 and confirmation results, `robust.json`, `diag.json`, `grounding_signal_confirm.json` and `audit_results.json`
  - `audit/`: the audit folder and Annotator 1 (an author)'s sheets
- **Why:** to keep the paper's inputs together before writing starts. The originals stay in place, and the scripts still expect to run from the project root.
- **Note:** this copy of the log was taken before this entry was added.

**Conference version of the paper, started 17 Nov 2026:**
- **What:** a new file, `paper/aev_mars_conf.tex`, using IEEEtran conference on A4 (the IEEE conference template). It is written one section at a time, and the user approves each section.
- **Why:** the user chose an IEEE conference over IEEE Access, and LaTeX for Overleaf. The long journal draft, `aev_mars_ieee.tex`, stays untouched.
- **Rules followed:** from the user's IEEE editor prompt and the general IEEE author guidelines:
  - abstract of 150–250 words, one paragraph, with no abbreviations or citations
  - 4–6 alphabetical index terms
  - an introduction in 4 stages
  - a list of banned words
  - every number keeps a `% src:` comment
- **Step 1, title, abstract and index terms (approved):**
  - Title (option C): "Grounded Is Not Correct: Pruning Explanations Instead of Blocking Verdicts in Multi-Agent Fact Verification".
  - The old journal abstract said "four baselines", but v3 had five; the new abstract says five.
- **Step 2, introduction:** written. Its contributions are quantified from `paper_numbers.json` and `grounding_signal_confirm.json`.
- **Checks:** a scratchpad script, `check_conf.py`, tests:
  - that environments balance
  - that citations are in the bib
  - for undefined references, banned words and dashes
  - the abstract's word count and acronyms
- **Step 3, Related Work, plus a humanizer pass on the abstract and introduction (user asked for /academic-humanizer on all sections):**
  - **Accuracy fix:** the abstract and contribution 1 implied that the H3 grounding result came from the preregistered confirmation. H3 was added after that run and fixed in writing before it was tested. The text now says so, and contributions 2 and 3 are marked "preregistered". (The journal draft `aev_mars_ieee.tex` has the same wording problem; fix it there if that version is used.)
  - **Tighter claims:**
    - "Blocking lowered F1 0.530 → 0.442" now says "blocking, together with a confidence threshold", because 0.442 is the full gated output.
    - "The common action is to block" became "one natural choice", since no citation backs the claim that it's common.
    - The closing sentence of the abstract now says "suggest", because the result comes from one model.
  - **Style:**
    - a list of four citations was replaced by named metrics (SummaC, AlignScore, FActScore); TRUE is still cited in Related Work
    - clause-stacked sentences were split
    - contribution 4 now gives its size: 907 exploratory claims (300 + 300 + 307)
  - **Related Work:** cut to 4 paragraphs: claim verification, checking text against evidence, faithful explanations, and selective prediction with preregistration. It uses 25 citations, all in the bib, and each paper's description was kept to what the paper actually claims.
  - **Checks:**
    - abstract is 247 words
    - no banned words or dashes
    - no sentence over 35 words
    - three section references wait on Step 6
- **Step 4, Method (the AEV-MARS pipeline):**
  - **Fig. 1:** a TikZ pipeline diagram that shows both designs leaving the NLI gate: the original blocking branch (dashed) and the pruning branch studied here (bold).
  - **Equations:** (1) the hybrid retrieval score, (2) τ, (3) the support test on evidence windows, and (4) the blocking rule (gate plus confidence threshold).
  - **Checked against the code:** every detail matches the confirmation notebook:
    - `hybrid_retrieve`
    - `aev_mars_predict`
    - `evidence_windows`
    - `reasoning_sentences`
    - `NLIChecker`
    - `calibrated_verdict`
    - the baseline functions
  - **Pruning:** described in the Method as the alternative. It keeps the verdict, needs no extra model call, and is applied afterwards to the saved outputs.
  - **Humanizer pass:** no banned words, and one repeated sentence opener was fixed.
  - **Not yet compiled:** there's no LaTeX here, so the user checks the TikZ figure on Overleaf.
- **References checked online and rewritten in IEEE style, 17 Nov 2026 (user asked that references and numbering be done properly):**
  - **Sources used to check entries:**
    - ACL Anthology BibTeX: 18 entries (pages, DOIs and authors match)
    - official NeurIPS proceedings BibTeX: 5 entries
    - PMLR: 1 entry
    - Crossref: 4 entries
    - the publisher's page: the BM25 monograph. Crossref's metadata gave the wrong volume; the publisher confirms vol. 3(4), pp. 333–389.
    - the arXiv API: 5 preprints
  - **Changes:**
    - Every entry now has its pages and volume, and a DOI where one exists.
    - Venue names use IEEE abbreviations.
    - arXiv entries use `howpublished`.
  - **No errors found:** every title, author list and year in the old bib was correct. Only the details were missing.
  - **Not checked online:** the 4 ICLR papers (ICLR has no page numbers), Holm 1979, Efron and Tibshirani, and the Laurer model card. These are standard, well-known details.
  - **Numbering:** IEEEtran numbers references in order of first citation. 40 of the 41 entries are cited; Mistral will be cited in Step 7.
- **Step 5, Experimental Setup:**
  - Data, measures, statistics and the 4-stage study design, with every confirmation rule taken word for word from `PREREGISTRATION_confirm.md`.
  - It says that H3b is weaker evidence than H3a, as the 13 Nov amendment states.
  - It also notes that batch composition differed in the confirmation run.
- **Step 6, Results:**
  - **Tables:**
    - **Table I:** v3 F1. The old separate significance table is merged in as McNemar/Holm markers.
    - **Table II:** confirmation H1/H2, now single-column.
    - **Table III:** H3, single-column.
  - **Fig. 2:** risk-coverage at 0.9 of the page width across both columns (figure*). The image was drawn 7 in wide, so a single column would shrink its text to about 4 pt.
  - **In the text:** robustness, the ablation and two examples (Connecticut and Syria). Their gate and evaluator scores were re-read from `robust.json`.
  - **Every number re-checked against** `paper_numbers.json`, `grounding_signal_confirm.json` and `robust.json`.
  - **Fixes:**
    1. Measures had defined the H3 grounding score as the share g. H3 actually uses the mean gate entailment probability, so Measures now says that.
    2. The old figure caption implied that grounding "does not raise accuracy" anywhere. The data show grounding ranks better than confidence below 18% coverage (pooled), and at one point near full coverage for AEV-MARS. The caption and text now state this exactly.
    3. A sentence-initial "Fig." was changed to "Figure", per IEEE style.
  - **Images not used:** the other v3 images (F1 bar charts, confusion matrices, ablation chart) repeat table data, and IEEE reviewers object to showing the same data twice. They fit slides or the journal version.
- **Step 7, Human check and Second LLM (the user reports the paper is 6 pages after Step 6):**
  - **Human check:** one paragraph, labelled "supporting", following the 17 Nov decision not to lean on the audit.
  - **What it reports:**
    - the sampling: 25 kept and 25 removed per dataset, AEV-MARS before the gate and SC
    - kappa of 0.13 to 0.17 against every automatic judge
    - 81% vs 68% of sentences judged supported (kept vs removed)
    - human-judged hallucination 0.259 → 0.197, with the interval including zero
    - NLI drops of 0.279 and 0.313
    - the shift between labelling sessions, with the 14-point gap holding in both
  - **A red todo asks the user to state whether the annotator is an author.**
  - **The AI-labelled sheet is not used.**
  - **Abstract:** the pruning result now reads "sentences an inference model judged unsupported", since a human sees a smaller effect. "Four methods tested" became "four methods" to stay within 250 words; the abstract is 249.
  - **Second LLM:** a placeholder stating the plan (Mistral-7B-Instruct-v0.3, 200 fresh claims, seed 44), which was fixed in writing before the run. Results are to be added whatever they show. Mistral is now cited, so all 41 bib entries are in use.
- **Step 8, Discussion, Limitations, Conclusion, Data availability and Acknowledgment:**
  - **Annotator 1 (an author) is an author** (user confirmed). The human check now says "One of the authors, blind to the gate's decisions", and Limitations says the annotator is an author.
  - **New fact checked:** the critic disagreed with 84–91% of verdicts. That is 253/300, 252/300 and 278/307 on v3, and 254/300 on the confirmation run, counted from `critic_agrees` in the saved outputs.
  - **Fixed from the long draft:**
    - Its Conclusion called the 76% blocked-correct result "preregistered". It is post hoc (fixed before running), so the wording now says "in our experiments".
    - "Blocking cost 0.09" now reads "the gate with the confidence threshold cost 0.088".
  - **The Discussion adds one fact:** the answers the gate let through were no more accurate than those it blocked (77.2% vs 76.3%).
  - **AI-use disclosure:** moved to an Acknowledgment section, where IEEE asks for it. It names Claude (Anthropic) and the tasks it helped with (code, analyses, checking numbers, drafting and editing all sections). A red todo asks the user to check the wording against the conference and university policy.
  - **All section references now resolve.** Length is about 4,700 words, so Step 9 must trim it to 6 pages.
- **Step 9, trimmed to fit 6 pages (the user reported 7 pages after Step 8) and final checks:**
  - **Cuts, about 600 words plus four list blocks, with no result dropped:**
    - **Related Work:** from 4 paragraphs to 3; every citation is kept.
    - **Introduction:** the preregistration details now live only in Setup.
    - **Study design and hypotheses:** lists turned into paragraphs.
    - **Robustness:** the 177/177 example is cut; the claim that all gate decisions were reproduced remains.
    - **Ablation:** now a run-in paragraph.
    - **Examples:** tightened.
    - **Discussion:** repeated numbers replaced by a pointer to Table II.
    - **Limitations:** a list turned into a paragraph.
    - **Conclusion, Data availability, Fig. 1 caption:** shortened.
    - **Fig. 2:** width 0.9 → 0.85 of the page.
  - **Space kept free:** about 100 words for the Mistral results later.
  - **Final checks:**
    - environments balance, and no reference is undefined
    - all 41 bib entries are cited, numbered in order of first citation
    - abstract is 249 words, with no acronyms
    - no banned words or dashes
    - "Fig." is used mid-sentence and "Figure" at the start of a sentence
    - every acronym is defined at first use in the body
  - **Remaining red todos:** authors, the repository link, the Mistral results, and the AI-policy check.
- **Journal draft updated, and the Acknowledgment reworded (17 Nov 2026, user request):**
  - **The journal draft, `paper/aev_mars_ieee.tex`, is rebuilt from the checked conference text,** so it carries every fix:
    - the post-hoc wording for H3
    - "blocking together with the confidence threshold"
    - the definition of the mean grounding score
    - the corrected figure caption
    - Annotator 1 (an author) named as an author-annotator
    - the verified references
    - the humanizer pass
  - **Sections that keep their fuller journal length:**
    - the full Related Work, Introduction stage 3, and the study design and hypothesis lists
    - the separate significance table
    - the full-width confirmation and H3 tables
    - the robustness table, ablation table and three-row examples table
    - the itemized Limitations
  - **Added to follow IEEE journal rules:**
    - a funding statement in the author note (todo: confirm)
    - author biography placeholders, which IEEE Access requires for the final version
    - capitalized index terms
  - **Backup:** the old first draft is kept in `paper/old_drafts/aev_mars_ieee_17nov_first_draft.tex`.
  - **Acknowledgment (both versions):** the user asked for wording less likely to put reviewers off. It now uses IEEE's neutral disclosure style: it thanks the guide, says "AI-assisted tools were used…", names Claude and the tasks it helped with (code, analysis scripts, drafting and language editing), and states that the authors directed the research, made the design decisions, labelled the data, verified everything and take responsibility. The disclosure is unchanged in substance, since full disclosure is an IEEE requirement and the faculty will check.
  - **Checks for the journal draft:**
    - environments balance, and no reference is undefined
    - all 41 citations are in the bib
    - abstract is 249 words
    - no banned words or dashes

**Journal version rebuilt and AI disclosure reworded (18 Nov 2026):**
- **Journal version (`paper/aev_mars_ieee.tex`):**
  - **How it was built:** rebuilt from the polished conference version by `build_journal.py` in the scratchpad. The old file is backed up there as `aev_mars_ieee_v1_backup.tex`.
  - **So it now has every fix from Steps 1–9:**
    - the H3 "post hoc" wording
    - five baselines
    - the definition of the grounding score
    - the figure caption
    - the humanizer pass
    - the checked references
  - **Added back, because a journal has room:**
    - the significance table (Table II)
    - the full robustness table
    - the ablation table
    - the three-example table
    - Limitations as a list
    - the 177/177 example
  - **Journal formatting:** the IEEEtran journal class, `\IEEEPARstart`, a journal author block, and IEEE Access biography placeholders.
  - **Checks:** environments balance, all 41 citations resolve, no undefined references, abstract is 249 words, no banned words or dashes.
- **AI disclosure (both versions):**
  - **The request:** the user asked to drop "drafting and language editing of the manuscript".
  - **Why it can't simply be dropped:** IEEE policy requires AI-generated text and code to be disclosed in the Acknowledgment, naming the system and the sections. Removing a true statement would misrepresent the work, and the faculty will run an AI check.
  - **What changed instead:** the wording is now neutral and policy-framed. It says Claude was used "as an assistant for writing and testing the experiment and analysis code and for preparing the text of all sections", and that the authors directed the research, made all design decisions, labelled the human-check data, and reviewed, revised and verified everything. The user's thanks to their guide is kept.
  - **The honest way to narrow it:** if the authors rewrite the prose in their own words, the disclosure can truthfully shrink to code assistance and language editing.

**Second academic-humanizer pass on the conference paper (18 Nov 2026, user request):**
- **What:** edited `paper/aev_mars_conf.tex`. The backup is `paper/old_drafts/aev_mars_conf_before_humanizer2_18nov.tex`.
- **Why:** the user asked for a humanizer pass on the compiled PDF. Most tells were already gone after the first pass, so this pass:
  - **split clause-stacked sentences** in the abstract, Introduction stage 2, the study design (Confirmatory and Grounding test), Results A, the human check, Limitations and the Conclusion
  - **matched claims to their evidence:**
    - The abstract now says "all four methods in the confirmation", because a reader has only been told about six methods.
    - "pruning helps every method" is now "lowered hallucination for every method".
    - The blocking cost in the Discussion now names the confidence threshold, as the abstract does.
    - In the ablation, "clearly mattered", which had no test behind it, is now "changed F1 by a wide margin", and the dangling modifier is fixed.
    - "all three judges" now names them: the gate model and both evaluators.
- **Checks:** no number, citation or reference changed; the abstract is 249 words; no banned words or dashes. The Acknowledgment and AI disclosure are unchanged.

**Second-model (Mistral-7B-Instruct-v0.3) results checked, 18 Nov 2026 (`AEV_MARS_Results_model2/`):**
- **Run integrity:**
  - 200 PubHealth claims and 4 methods.
  - The scorer probe matched (0.32022).
  - The saved H3 equals a local rerun of `h3_report` on the saved rows (copy in `model2_h3_recomputed.json`).
- **Preregistered tests, as run:**
  - **H1 confirmed for all 4 methods.** Pruning lowered hallucination by:
    - RAG (BM25): −0.148 [−0.199, −0.099]
    - RAG (Dense): −0.151 [−0.192, −0.113]
    - SC: −0.138 [−0.379, −0.021]
    - AEV-MARS: −0.143 [−0.185, −0.104]
  - **H2 "confirmed",** at −0.502 [−0.735, −0.265]. This result is not valid; see the defect below.
  - **H3a confirmed:** pooled AUROC 0.534 [0.482, 0.587].
  - **H3b confirmed:** 69.8% of the answers the gate would block were correct, CI [0.621, 0.768], n = 215.
- **Defect found in SC only:**
  - Mistral writes SC answers as "Verdict: X. <reasoning>" on one line.
    - `reasoning_sentences` drops any line that starts with "Verdict", so 140 of 200 SC explanations lost all their sentences. Only 55 of 200 SC claims had a checkable sentence, against 189–193 for the other methods.
    - `parse_verdict` misread 51 of the 193 shown SC chains, e.g. "Verdict: REFUTE. … does not support" was read as NEI.
  - **RAG (BM25), RAG (Dense) and AEV-MARS have zero parse mismatches,** with multi-line output.
  - Only one SC chain is saved per claim, so the SC majority vote can't be re-parsed.
  - **Consequences:**
    - The SC F1 (0.457), SC hallucination (from 44 sentences) and H2 vs SC are artifacts and must not be presented as evidence.
    - AEV-MARS vs SC accuracy (+0.106) is not interpretable either.
- **H3 without SC (sensitivity check, post hoc):** AUROC 0.531 [0.456, 0.608]; blocked answers 70.4% correct [0.588, 0.811], n = 98. Both still pass.
- **AEV-MARS with Mistral:**
  - before-gate F1 0.564, gated 0.491, so the gate cost 0.073 again
  - no-sentence-left rate 10.9%, against 10.0% for RAG (Dense), CI [−0.055, 0.073], and 16.1% for RAG (BM25)
  - F1 against Dense and BM25: no significant difference
- **Paper wording:** report H1 and H3 as replicated, and H2 as not testable for this model because of the SC output-format defect. Do not claim H2 replicated.
- **Second LLM section written in both papers (18 Nov 2026):**
  - **Reported as replicated:**
    - H1: −0.138 to −0.151, all intervals below 0
    - H3a: AUROC 0.534 [0.482, 0.587]
    - H3b: 69.8% of blocked answers correct [0.621, 0.768], n = 215
    - gate cost for AEV-MARS: 0.564 → 0.491
  - **H2 is stated as not testable,** with the SC format defect explained: 55/200 claims had a checkable sentence and 51/193 verdicts were misparsed. H3 without SC (post hoc) is reported: 0.531 [0.456, 0.608].
  - **Journal version only:**
    - Table `tab:model2`, with the SC row in parentheses and marked as not interpreted
    - one sentence stating that the AEV-MARS no-sentence-left advantage over the RAG baselines did not replicate (10.9% vs 10.0% and 16.1%)
  - **Limitations (both):** "pending" replaced by what the second model did and did not show.
  - **Conclusion (both):** now cites both AUROCs.
  - **Conference length:** about 140 more words than the 6-page version, so the user is to recompile and check the page count.
- **Conference version trimmed again (18 Nov 2026):** the Mistral section pushed it to 7 pages.
  - **Tightened wording, with no result removed:**
    - the verifier/critic paragraph, the Data paragraph and the grounding-signal measure
    - the Mistral section, which still covers H1 and H3 replicated, the gate cost, the H2 defect and H3 without SC
    - the baseline descriptions and the confidence-threshold sentence
    - the Table II footnote
  - **Removed as repeats:** "We use RAG, SC and MAD as baselines" (stated in the Method) and "plan released with the code" (stated in Data availability).
  - **Fig. 2:** width 0.85 → 0.8 of the page.
  - **Length:** about 4,130 words, matching the earlier 6-page version.
- **Correction (18 Nov 2026):** the "7 pages" report was about the journal version, which IEEE Access allows because it has no page limit. The conference version was still 6 pages. At the user's request, the fuller Mistral paragraph is restored in the conference version (with seed 44, n = 215 and the CI for H3 without SC). The other wording trims stay, as space for the real author block.

**IEEE Access Word version built (18 Nov 2026, user chose the Word template over the LaTeX Access template):**
- **What:** `paper/aev_mars_access.docx`, made by `paper/build_access_docx.py` from `paper/aev_mars_ieee.tex` inside `paper/Access_Word_Template.docx`. It runs to 8 pages when rendered by Word 16. To change text or numbers, edit the .tex and rerun the script; don't edit numbers in Word.
- **Kept from the template:** the title block, styles, two-column layout and section setup. The template's instruction text, sample references and stock photos are removed.
- **IEEE Access rules applied, all from the template's own instructions:**
  - "Fig." even at the start of a sentence
  - Roman section numbers ("Section V-C") and table numbers
  - figure captions numbered automatically by the template
  - native Word equations, numbered at the right in a borderless row
  - references in IEEE style with DOIs, numbered by first citation (41)
  - index terms capitalised and alphabetical
  - serial commas: 22 lists fixed in the journal .tex first, so the LaTeX and Word versions match
- **Figures:** redrawn one column wide (3.45 in) with 7.5–8 pt Arial labels: the pipeline at 600 dpi (`access_fig1_pipeline.png`) and risk-coverage at 300 dpi with panels stacked (`access_fig2_risk_coverage.png`). The data comes from `paper_numbers.json`.
- **Equation (4)** is shown as three rows (NEI if g < 0.5; NEI if y ≠ NEI and c < 0.5; y otherwise) so it fits one column. The logic is identical to the .tex.
- **Template fixes:**
  - The footer had page numbers typed in as plain text ("7" on every page). They are now real PAGE fields.
  - The running header title is replaced.
- **Checks:**
  - rendered with Word to PDF and every page inspected
  - all 293 distinct numbers in the .tex appear in the Word text
  - no undefined references, no conversion warnings
- **Placeholders, in red:** authors, affiliation, corresponding author, funding, biographies and photos, repository link, guide's name, and the AI-policy check.
- **Also fixed:** the journal .tex Acknowledgment said "conference's" policy; it now says "journal's".
- **Tool installed:** PyMuPDF (user-level pip), only to render pages for checking.

**Q1 readiness review and the 3-day plan (23 Nov 2026):**
- **The review** (`paper/Q1 Publication Readiness Review.docx`, written by another Claude chat) was checked against our files.
  - Its science points (A–G) are mostly fair.
  - Most of its quoted writing errors ("ROCC", "hallucation", "1.077", the broken intro sentence, wrong section numbers) appear in none of our files (`aev_mars_access.docx`, both .tex files, `paper.pdf`, `aipaper (1).pdf`).
  - The real writing issues are the template footer "VOLUME XX, 2017" and the placeholders.
- **Offline checks** (`AEV_MARS_review_checks.py` → `review_checks.json`), which reproduce the paper's pooled numbers exactly:
  - **Per-method AUROC with claim-bootstrap intervals (point F):**
    - On the unseen claims, gate AUROC is 0.584 / 0.411 / 0.536 / 0.487 for RAG (BM25) / RAG (Dense) / SC / AEV-MARS.
    - The highest grounding AUROC in any method, set or judge is 0.611.
    - For RAG (Dense), evaluator 1 gives 0.331 [0.241, 0.434], which is below chance.
  - **What pruning leaves (point B):**
    - Words kept on the unseen claims: AEV-MARS 60% (whole explanation kept in 34%, none left in 10.7%); SC 37% (13%, 37.8%).
    - **The keep-the-best-sentence fallback was rejected:** evaluator 1 supports that sentence only about half the time (evaluator 2: 26–43%), and it raises SC's hallucination from 0.084 to 0.185. The paper should say "show no explanation" instead.
  - **Bug found and fixed in the script:** answers without sentences were first treated as missing an evaluator-2 score. Now fixed; Climate-FEVER evaluator 2 = 0.568 as in the paper.
- **Stronger checkers (point A):** `AEV_MARS_stronger_checker.py`, run on the laptop GPU (RTX 3050 Ti).
  - **Checkers:** DeBERTa-v3-large NLI and MiniCheck-DeBERTa-v3-Large. Plan in `PREREGISTRATION_confirm.md` (23 Nov), written before any study data was scored.
  - **The MiniCheck download stalled twice** in the hub client, so it was downloaded with curl into the scratchpad (1,740,386,738 bytes).
  - **Toy probes:** large NLI gives entailment 0.997 / contradiction 1.00; MiniCheck gives supported 0.975 / 0.018. Label 1 = supported.
  - Installed `sentencepiece` (`--user`) for the slow DeBERTa tokenizer.
- **Mistral SC repair:**
  - Stripping the "Verdict: X." prefix instead of dropping the line gives sentences for 191 claims instead of 55.
  - **Verdicts can't be repaired:** only one chain is saved, so the vote can't be redone.
- **Kaggle notebooks for point D,** built by `make_kaggle_q1_notebooks.py` from the Mistral notebook:
  - **`AEV_MARS_Kaggle_model3.ipynb`:** Qwen2.5-14B on the same 200 claims as Mistral, `MAX_BATCH_TOKENS` 8000.
  - **`AEV_MARS_Kaggle_climate.ipynb`:** Qwen-7B on 300 unused Climate-FEVER claims, seed 45. It checks that the loader's test split equals v3's 307 claims.
  - **Both carry the Mistral-format repair,** verified to change none of the 6,642 saved Qwen answers.
  - Every edit asserts that it hits exactly one place, and every cell parses.
- **Backup:** `paper/old_drafts/PREREGISTRATION_confirm_before_23nov.md`.
- **Stronger-checker run, first attempt lost (23 Nov 2026):**
  - It crashed at the last step because evaluator 1 was not in the laptop's model cache (offline mode), and all scores were held in memory, so 3.5 hours of scoring were lost.
  - **Fixes:**
    - evaluator 1 downloaded with curl
    - every model's scores are now saved to the scratchpad as soon as it finishes
    - the small models run first
  - **Rerun check passed:** re-scoring 25 saved Mistral AEV-MARS answers matches the saved gate exactly (gap 0.0000) and evaluator 1 within 0.0017.
- **Second-round human check prepared** (`make_annotator_pack.py` → `AEV_MARS_human_audit_round2/`), for 2 labellers who are not authors:
  - **Part 1:** the same 150 blind sentences Annotator 1 (an author) labelled, so agreement among three people is measured on identical items.
  - **Part 2:** 40 pruned explanations from the unseen claims (10 per method, seed 46, shuffled). Each is rated for "still explains the verdict" (Yes/Partly/No) and "lost a key reason" (Yes/No). The method is hidden in `explanation_key_DO_NOT_OPEN.csv`.
  - **Part 2 shows the model's own wording.** The gate's trimmed sentences read as fragments ("s indicate that…"), so the original wording is used instead. An assert checks that exactly the gate's sentences are selected.
  - **Format:** Excel files with dropdowns (`openpyxl` installed `--user`). The instructions say to work alone, by hand, with no AI tools.
- **Stronger-checker result (24 Nov 2026, finished 01:50, post hoc; `stronger_checker.json`):** unseen PubHealth, 669 answers.
  - **H3S-a:** S1 AUROC 0.422 [0.355, 0.497], confirmed. S2 (MiniCheck) 0.589 [0.516, 0.658], **not confirmed** (upper bound 0.658, limit 0.65).
  - **H3S-b:** both confirmed. S1 blocks 89, accuracy 0.843 [0.750, 0.921]. S2 blocks 223, accuracy 0.700 [0.615, 0.782] (passed answers 0.803).
  - **Title rule applied:** H3S-a fails for one checker, so the title and abstract are narrowed to the small NLI gate, and MiniCheck's AUROC is reported as evidence that better checkers carry signal.
  - **Against the claim (exploratory):** on v3 Climate-FEVER the answers blocked by S2 are 0.480 correct [0.410, 0.549] and by S1 0.509 [0.431, 0.587]; MiniCheck AUROC there is 0.621.
  - **Mistral SC repair:** none left, AEV 0.109 vs SC 0.534 (stored verdict) or 0.504 (chain label); difference CIs [-0.532, -0.327] and [-0.498, -0.292].
- **14B run:** memory splits seen; deviation noted in `PREREGISTRATION_confirm.md` (24 Nov). Earlier advice to the user that other methods were unaffected was wrong.
- **Laptop shutdown watcher:** set at the user's request; it copied the log and caches to `stronger_checker_backup/`.
- **14B result (24 Nov 2026, `AEV_MARS_Results_model3/`):** same 200 claims as Mistral (checked), 200 answers for each of 4 methods, none empty.
  - **H1** confirmed for all 4: BM25 0.352 to 0.052, Dense 0.242 to 0.050, SC 0.359 to 0.064, AEV-MARS 0.193 to 0.032.
  - **H2** confirmed: none left 0.095 vs SC 0.386, difference -0.291 [-0.406, -0.178]. Not below BM25 or Dense.
  - **H3a** confirmed: AUROC 0.452 [0.321, 0.591], wide because only 49 of 289 answers are wrong. **H3b** confirmed: blocked 135, 116 correct, 0.859 [0.768, 0.936]; passed 0.805. Recomputed separately, same values.
  - **Limits:** abstains heavily (NEI on 117 to 135 of 200, AEV-MARS 126 before the gate; only 44 claims are truly NEI). Macro-F1 before the gate: AEV-MARS 0.480, SC 0.494, Dense 0.436, BM25 0.411. With the gate, AEV-MARS is 0.399 and SC is ahead by 0.094 [0.022, 0.168]; McNemar p 0.076, Holm 0.228.
  - **Open:** final memory-split count; S1 and S2 on these outputs (planned, exploratory).
- **14B log received (24 Nov 2026):** one session, 22,966 s (6.4 h), 26 memory splits, peak 15.3 of 15.6 GB. Its H1, H2, H3 and F1 lines match the result files. Also: AEV-MARS blocked minus passed accuracy -0.128 [-0.320, 0.046], 24 blocked, not significant. The 8 to 12 hour estimate given to the user was wrong.
- **Climate-FEVER confirmation result (24 Nov 2026, `AEV_MARS_Results_climate/`, 11,104 s, 0 memory splits):** 300 unique claims, no overlap with v3's 307, 300 answers per method, none empty. H1 and H2 point values and H3 recomputed separately and equal to the notebook's; H1, H2 and F1 intervals not recomputed.
  - **H1** confirmed for all 4: BM25 0.544 to 0.152, Dense 0.460 to 0.140, SC 0.586 to 0.173, AEV-MARS 0.396 to 0.138.
  - **H2** confirmed: none left 0.114 vs SC 0.457, difference -0.343 [-0.414, -0.269]. Secondary: also below BM25 (-0.132 [-0.216, -0.043]), not below Dense (-0.048 [-0.111, 0.018]).
  - **H3a** confirmed: AUROC 0.562 [0.517, 0.607]. The interval is above 0.5, so the gate carries a weak signal here.
  - **H3b NOT confirmed:** blocked 357, 201 correct, 0.563 [0.493, 0.634]; passed 383, 0.606; all 740, 0.585. Blocked minus passed -0.043 [-0.118, 0.035] (post hoc, claim bootstrap, seed 7).
  - 239 of the 307 wrong answers are claims whose true label is NEI.
  - **F1:** no significant difference from any baseline, before or after the gate (0.561 before, 0.475 with the gate).
  - **Consequence (preregistered reporting rule):** the paper must say the H3b finding depends on the dataset.
- **Simpler annotator files (25 Nov 2026):** `make_annotator_pack_simple.py` writes `human_check_simple_A.xlsx` and `_B.xlsx`. Why: the two labellers could not understand the task. Items verified identical to the first files; old files kept. Logged in `PREREGISTRATION_confirm.md` (25 Nov).
- **100-row annotator files (25 Nov 2026):** `make_annotator_pack_final.py` writes `human_check_FINAL_A.xlsx` and `_B.xlsx` (PubHealth and Climate-FEVER rows only, before any label). Why: the labellers rely on simple English, and the stated 2 hours was wrong (nearly 5 hours of reading for 150 rows). Logged in `PREREGISTRATION_confirm.md` first.
- **Journal rewrite (26 Nov 2026), `paper/aev_mars_ieee.tex` -> `paper/aev_mars_access.docx` + `.pdf` (10 pages, Word export).** Old files are in `paper/old_drafts/*_before_26nov*`.
  - **Title narrowed by the 23 Nov rule** (MiniCheck failed H3S-a): "Prune Explanations, Do Not Block Verdicts: How Well a Small Entailment Gate Predicts Correctness in LLM Fact Verification". The paper is framed as an evaluation study.
  - **New content:**
    - the four runs on unseen claims (Tables IV-V); the stronger checkers (Table VIII, Fig. 2)
    - per-method AUROC (Table VII); what pruning leaves, plus the rejected fallback (Table IX)
    - the Mistral repair; the 14B NEI and memory-split disclosures; Climate-FEVER H3b failure
    - the second-round human check, marked red as pending
    - expanded Limitations (no fine-tuned verifier, fixed settings, label mapping, plans not in a public registry)
  - **Numbers:** new figures come from `AEV_MARS_journal_numbers.py` -> `journal_numbers.json`. It recomputes the 14B and Climate-FEVER H1, H2 and F1 with the notebook's own functions. All matched the saved reports ("problems: none").
  - **Checks:** abstract 247 words; 44 citations, all in the bib; no undefined refs; no em/en dashes in prose; builder warnings none.
  - **References:** added MiniCheck (EMNLP 2024) and Laurer et al. 2024 (*Political Analysis*), both checked online; Fleiss 1971 from the standard citation. The 5 arXiv-only references have no published version that I know of.
  - **Builder (`paper/build_access_docx.py`):**
    - Fig. 3 drawing; the figure map
    - the new running header; footer and DOI year set to 2026 (the official 2024 template carries "VOLUME XX, 2017")
    - fairer column shrinking; 7 pt for dense tables
  - **Template:** the downloaded official `Access-Template-2024.docx` has the same structure as `paper/Access_Word_Template.docx`.
  - **Cover letter draft:** `paper/make_cover_letter.py` -> `paper/submission/cover_letter.docx`, with red placeholders.
  - **Still open, by the user:** author names, affiliations, e-mails, ORCID, bios, funding, repository link, guide's AI-policy check, second-round human labels.

- **Release folder (27 Nov 2026):** `make_release.py` writes `release/` (92 files, 39.4 MB, none over 25 MB) for the public GitHub repository. The first annotator's name is replaced in released copies; round-2 material, AI-written label sheets, duplicate checkpoints, datasets and the manuscript are left out. Tested by rerunning the 5 no-GPU scripts in a copy: all exit 0, and all 5 outputs are byte-identical to the released ones (journal_numbers: problems none).
- **Repository live (27 Nov 2026):** https://github.com/rjn-rahul/aev-mars, public, MIT. All 92 release files are identical on GitHub (git blob hashes compared), plus LICENSE. Link added to the paper's Data and Code Availability section and to the cover letter; Word file, PDF and letter rebuilt.
- **Second-round human check analysed (27 Nov 2026; `AEV_MARS_audit_round2_analysis.py` -> `audit_round2_results.json`; plan in `PREREGISTRATION_confirm.md` 27 Nov):**
  - **Files:** Annotators 2 and 3 (not authors) returned complete files (`human_check_Ko.xlsx`, `human_check_As.xlsx`), made in Google Sheets from the first 150-row version. The text matches the sheet; three claims carry a leading apostrophe added by Sheets.
  - **Primary, 100 PubHealth + Climate-FEVER rows:**
    - Fleiss kappa 0.273 [0.119, 0.418] over 3 annotators, n 95.
    - Pairwise Cohen kappa: A1-A2 0.247, A1-A3 0.187, A2-A3 0.450.
    - Humans vs the gate: kappa 0.10 to 0.21.
    - Human-judged hallucination before and after pruning: A1 0.280 to 0.229 (CI includes 0); A2 0.207 to 0.083 [-0.206, -0.038]; A3 0.187 to 0.084 [-0.193, -0.019]; majority 0.207 to 0.064 [-0.228, -0.053]. Evaluator 1 shows 0.398 to 0.061.
  - **Exploratory, all 150 rows:** Fleiss 0.171; majority 0.171 to 0.057 [-0.176, -0.050].
  - **Part 2, 40 pruned explanations:**
    - Still gives a reason: Yes 26 and 27, Partly 7 and 7, No 7 and 6. A needed sentence was lost in 28% and 30%.
    - AEV-MARS was rated lowest (Yes 5 and 4 of 10; lost 40% and 50%).
    - A2-A3 agreement: Q1 90% (kappa 0.80); Q2 98% (kappa 0.94, 39 of 40 identical).
  - **Caution:** the A2-A3 agreement in Part 2 is much higher than in Part 1 or any earlier pair. Independence and no-AI use cannot be checked from the files, so the user is asking the annotators directly before anything enters the paper.
- **Round-2 reporting (27 Nov 2026):** both annotators said they worked alone and without AI. The user chose cautious reporting (see `PREREGISTRATION_confirm.md`, 27 Nov later). Paper updated: human-check section and Table XIII, abstract, contributions, discussion, limitations, conclusion.
- **Human evidence weighting (27 Nov 2026):** at the user's request, the paper treats Annotator 3's sentence labels as the main human evidence and the rest of round 2 as supplementary, stated as a post-results decision (`PREREGISTRATION_confirm.md`). Abstract, contributions, human-check section, Table XIII note, discussion, limitations and conclusion updated.

- **32B run prepared (27 Nov 2026, evening):** plan entry written first in `PREREGISTRATION_confirm.md` (27 Nov, evening).
  - **Notebook:** `AEV_MARS_Kaggle_model4.ipynb`, built by `make_kaggle_model4_notebook.py` from the 14B notebook. Cells changed: 0, 3, 10, 11, 21, 30-33; code cells parse.
  - **Model:** `unsloth/Qwen2.5-32B-Instruct-bnb-4bit` (NF4, double quant), with the official `Qwen/Qwen2.5-32B-Instruct` tokenizer. Checked against the official repo: same generation_config (repetition_penalty 1.05, temperature 0.7, top_p 0.8, top_k 20), same architecture (64 layers, hidden 5120, vocab 152,064; sliding window off in both).
  - **Loading:** fp16 compute is forced on every 4-bit layer (the saved copy says bf16). Split across both T4s (8 / 12 GiB caps). `MAX_BATCH_TOKENS` 6000.
  - **Not tested on a GPU yet.** The first session will show speed, memory and splits. Expected time is about 15-20 h (2 sessions), scaled from the 14B run's 6.4 h.
- **32B session 1 failed at model loading (27 Nov 2026, night):** `device_map="auto"` with 8/12 GiB caps tried to place modules on the CPU (bnb 4-bit refuses). Fixed with an explicit split (layers 0-23 on GPU 0, 24-63 plus norm and lm_head on GPU 1). Notebook rebuilt; plan note added. No claims had run.
- **32B run finished (28 Nov 2026, from the Kaggle log the user pasted):** one session, 26,660 s (7.4 h), 0 out-of-memory splits, peak 10.5 GB on GPU 0 and 13.5 GB on GPU 1. 200 claims, 0 overlap with v3 or the confirmation run.
  - **H1:** confirmed for all 4 methods (BM25 -0.153, Dense -0.116, SC -0.228, AEV-MARS -0.122; all intervals below 0).
  - **H2:** confirmed vs SC (-0.444, CI [-0.518, -0.371]).
  - **H3a:** confirmed, pooled grounding AUROC 0.525, CI [0.457, 0.606].
  - **H3b:** confirmed, blocked-answer accuracy 0.730 (n=141), CI [0.641, 0.812].
  - **F1:** no significant difference between AEV-MARS and any baseline. SC has the highest accuracy (0.600).
  - **Note:** Dense grounding AUROC 0.402, CI of the difference [-0.41, -0.018], so grounding is inversely related to correctness for that method.
  - These are from the log only. The result files still have to be downloaded and checked, including that the claims are the same 200 as the 14B run.
- **32B result files checked and added to the paper (28 Nov 2026):**
  - **Files:** `AEV_MARS_Results_model4/` has the same 200 claims, in the same order and with the same gold labels, as the Mistral and 14B runs. 200 answers per method, none empty.
  - **Numbers:** `AEV_MARS_journal_numbers.py` now also recomputes model4. "problems: none", and the earlier runs' numbers are unchanged.
  - **Correction to what I told the user from the log:** the RAG (Dense) interval [-0.41, -0.018] is grounding AUROC *minus confidence* AUROC, not grounding against 0.5. Grounding at 0.402 is below 0.5 as a point estimate only.
  - **Paper (`paper/aev_mars_ieee.tex`; backup `old_drafts/aev_mars_ieee_before_32B.tex`):**
    - five runs and four LLMs throughout; H1 range now 11.6 to 41.3 points, 20 intervals
    - Table IV row and Table V column for Qwen-32B; Fig. 2 row (builder)
    - gate cost 0.024 with 32B, which blocked only 9 answers; 32B paragraph on NEI answers
    - per-method AUROCs 0.380 / 0.402
    - AEV-MARS confidence did not beat grounding with 14B (tie) or 32B (0.368 vs 0.482), so the discussion and conclusion no longer recommend confidence without checking it on the target model
    - limitations updated; abstract 247 words
  - **Build:** Word file rebuilt, PDF 11 pages.
  - **Release:** 111 files. All scripts reproduce from the release copy. The annotator xlsx files differ from GitHub only by save time; their values are identical.
- **Gemini run prepared (29 Nov 2026):**
  - **Plan:** entry written first in `PREREGISTRATION_confirm.md` (29 Nov). Model `gemini-3.5-flash-lite`, free tier (15 RPM, 500 RPD on the user's AI Studio). The stronger free models allow only 20 a day.
  - **Notebook:** `AEV_MARS_Kaggle_model5.ipynb`, built by `make_kaggle_model5_notebook.py` from the 32B notebook. Cells changed: 0, 3, 10, 11, 21, 30-33.
  - **API calls:** REST `generateContent` with thinking "minimal", temperature 0 for greedy calls, 0.7 / top-p 0.8 / top-k 20 for SC, a per-call seed, output limit +1,024, safety filters off.
  - **Reply cache:** `llm_cache.jsonl`, appended per call and merged from earlier sessions. Stops safely at the daily limit or after 490 calls per session. Records `modelVersion` and stops if it changes.
  - **Offline test** (scratchpad `test_gemini_cache.py`, fake API): a run stopped 3 times by the limit and resumed gave identical replies to an uninterrupted run, with no repeated calls. One 503 error was retried. SC chains are distinct, and thought parts are dropped.
  - **Not tested against the real API.** The first session shows whether `thinkingLevel` is accepted.
- **Gemini session 1 (29 Nov 2026):** settings accepted, `modelVersion` gemini-3.5-flash-lite on all replies. 489 API calls, 0 empty replies, 0 replies longer than the open-model limit. Stopped by the free daily limit (429, 500 RPD) at claim 56/200; all replies are cached. About 8.7 calls per claim, so roughly 3 more sessions are needed. The end message says "time limit", which is generic wording; the stop was the daily limit.
- **DeepSeek-V4-Pro run prepared (29 Nov 2026, later):**
  - **Plan:** entry written first in `PREREGISTRATION_confirm.md`. The user chose DeepSeek over OpenAI because thinking can be fully off.
  - **API details** (from DeepSeek's official docs, read 29 Nov): `"thinking": {"type": "disabled"}`; temperature and top_p work in non-thinking mode; no top_k or seed; no RPM limit, 500 concurrent; 402 means balance out; peak hours 01:00-04:00 and 06:00-10:00 UTC on weekdays.
  - **Notebook:** `AEV_MARS_Kaggle_model6.ipynb` (builder `make_kaggle_model6_notebook.py`, from the 32B notebook). It uses the same reply cache as the Gemini run, plus a cost guard ($8 at peak prices) and a safe stop on 402. It records `model`, `system_fingerprint` and any thinking text (should be none).
  - **Offline test** (scratchpad `test_deepseek_cache.py`, fake API): a run stopped on 402, then by the cost guard, with one 503 retry, finished with greedy replies identical to an uninterrupted run and no repeated calls.
  - **Not tested against the real API yet.**
- **DeepSeek run withdrawn (29 Nov 2026):** the user decided against the prepaid top-up. No request was sent. The plan entry stays, with a dated withdrawal note. The notebook and builder were moved to `old_drafts/withdrawn_deepseek/`. A third-party "free" DeepSeek-Flash offer (TokenRouter, self-hosted) was considered and rejected: a different, smaller model on an unverifiable host.
- **Gemini session 2 (29-30 Nov 2026):** the first attempt failed with 403 ("billing account has an outstanding balance") on project Cproj, after UPI autopay was cancelled; no reply was received or saved. The user disabled billing on Cproj (spend ₹0). The rerun on the same project and key restored 489 cached replies, resumed at claim 56/200, made 490 API calls (plus 31 cache hits) and stopped at the daily limit at claim 112/200. 979 replies saved in total, all `modelVersion` gemini-3.5-flash-lite, 0 empty, 2 longer than the open-model limit, 0 errors after resume. About 2 more sessions needed.
- **Kaggle Benchmarks probe (1 Dec 2026):** `kbench_probe.ipynb` (builder `make_kbench_probe_notebook.py`) lists the models available to the account, tests which per-call settings are accepted (reasoning none, temperature, max tokens, top_p, seed) and prints usage. It uses about 12 short test prompts and no study claims. This only decides whether the free $10/day credit is usable; nothing is planned for the study yet.
- **Gemini 4 Hydrogen run prepared (1 Dec 2026):**
  - **Plan:** entry written first in `PREREGISTRATION_confirm.md` (1 Dec).
  - **Notebook:** `AEV_MARS_Kaggle_model7.ipynb` (builder `make_kaggle_model7_notebook.py`, from the 32B notebook). Calls go through `kaggle_benchmarks` with `reasoning="none"`, temperature 0 (SC: 0.7 plus top_p 0.8), and a per-call seed.
  - **Startup checks:** finds which `extra_api_params` key applies the output limit, and whether top_p is accepted.
  - **Saving and stops:** the same reply cache. A quota or credit error is a safe stop, and the cost guard is $9 per session (estimated from text length). Reasoning traces are counted.
  - **Offline test** (scratchpad `test_kbench_cache.py`, fake module): the startup check picks the working key; a credit stop then resume, with one retried error, gave identical replies and no repeated study calls.
  - **Not tested on the real service yet.**

## Gemini 4 Hydrogen notebook: install fix (1 Dec 2026)
- **What:** the first commit stopped in the setup cell with "No module named 'matplotlib'". The Kaggle Benchmarks environment is missing some standard libraries. No model call was made, so nothing was spent.
- **Fix:** cell 3 now also installs matplotlib, seaborn, scikit-learn, scipy, pandas and tqdm. The study logic is unchanged, and the offline test still passes.

## Gemini 4 Hydrogen: empty-reply fix (1 Dec 2026)
- **What:** run 1 gave empty replies, because a tight max_tokens leaves no room for visible text. The user cancelled it, and its output is discarded.
- **Fix:**
  - The limit is now the cap + 1024.
  - The startup check needs real text.
  - Empty replies are retried with seed + 1 or + 2 and never cached.
  - Cached empties are ignored.
  - The run stops itself if more than 10% of replies are empty.
- **Checks:** the plan correction was written first, and the offline test passes.

## Gemini 4 Hydrogen: backup two-session notebook (2 Dec 2026)
- **What:** run 1 was still scoring on CPU at 39,500 s, close to the 12-hour limit.
- **Backup notebook:** `AEV_MARS_Kaggle_model7.ipynb`, rebuilt. The run 1 version is saved in `old_drafts/`.
  - In Benchmarks, it makes the calls, then stops and saves the replies.
  - In a normal GPU notebook, it replays the saved replies and scores them.
  - The cost estimate is multiplied by 3.5.
- **Checks:** the plan note was written first, and the offline test passes.

## Gemini 4 Hydrogen run 1: outcome (2 Dec 2026)
- **Calls:** complete. 1,606 replies, none empty. 200 claims × 4 methods, with the same claims, order and gold labels as the 32B run.
- **Kaggle cost:** about $7.95.
- **Not done:** the run hit Kaggle's 12-hour limit during the CPU scoring. H1/H2/H3 analysis and final_metrics were never written.
- **Next:** a scoring session on a normal Kaggle GPU notebook, using the two-session notebook from the 2 Dec plan note. It only replays the saved replies and makes no new calls.
- **Gemini session 3 (2 Dec 2026):** resumed at claim 112/200, made 490 API calls (61 cache hits, the saved replies of the interrupted claim) and stopped at the daily limit at claim 176/200. One per-minute 429, waited 60 s and continued. 1,469 replies saved in total, all `modelVersion` gemini-3.5-flash-lite, 0 empty, 0 longer than the open-model limit this session (2 in total). One more session needed.

## Gemini 4 Hydrogen: scoring session done (2 Dec 2026)
- **Run:** a normal Kaggle GPU notebook replayed the saved replies. It made 0 calls ($0), took about 10 minutes, and skipped the 200 claims that were already complete.
- **Results:** H1 was confirmed for all 4 methods. H2 primary (vs SC −0.381) was confirmed. H3a was confirmed (AUROC 0.568, CI [0.497, 0.641]), and so was H3b (0.691, CI [0.581, 0.805]).
- **Files:** in `AEV_MARS_Results_model7/`, with the same claims and gold labels as the 32B run.

## Gemini 4 Hydrogen added to the paper (2 Dec 2026)
- **Numbers:** `AEV_MARS_journal_numbers.py` now includes model7. Every saved number recomputes ("problems: none").
- **Paper** (`paper/aev_mars_ieee.tex`; backup in `old_drafts/aev_mars_ieee_before_gemini.tex`): now 6 runs and 5 LLMs (4 open, 1 proprietary).
  - **Ranges:** H1 now runs from −3.6 to −41.3 points across 24 intervals. AUROC runs 0.452–0.568, and blocked-answer accuracy 69.1–85.9%.
  - **Tables:** Table IV has a Gemini-H row, and Table V a Gemini-H column.
  - **Text:**
    - Method text on the Benchmarks settings and the +1024 output limit.
    - A new run paragraph: low hallucination before pruning, so pruning had less to remove; the strongest grounding signal of the runs; 6 answers blocked.
    - The secondary H2 vs RAG (BM25) went against AEV-MARS (3.7% vs 0.0%), and the paper says so.
    - Confidence vs grounding: 0.627 vs 0.685.
    - Gate cost 0.009–0.088.
  - **Limitations:** one proprietary model on one dataset; its version can change; it needed a looser output limit.
  - **Abstract:** 249 words.
- **Builds:** Fig. 2 has a Gemini-H row. The docx and PDF are rebuilt (11 pages, no build warnings).
- **Release:** 124 files, with no name left in. `upload_to_github_gemini/` holds the changed and new files for GitHub.
- **Cost note (for the record):** run 1 was charged about $7.95 of Kaggle's free AI credit. The scoring session made 0 calls.
- **Gemini session 4 (2 Dec 2026): run finished.** Resumed at claim 176/200, made 169 API calls, 1,638 replies in total, all gemini-3.5-flash-lite, 0 empty, 2 longer than the open-model limit (session 2). From the Kaggle log: H1 confirmed for all four methods (BM25 -0.054, Dense -0.065, SC -0.241, AEV-MARS -0.083); H2 vs SC -0.542 [-0.622, -0.454] confirmed; H3a 0.495 [0.436, 0.554] confirmed; H3b 0.762 (n=105) [0.679, 0.844] confirmed. SC again has the best F1 (0.581 vs AEV-MARS 0.503 before the gate, Holm p 0.004). The gate blocked 5 answers. To be rechecked from the files with `AEV_MARS_journal_numbers.py`.
- **Gemini Flash-Lite numbers recomputed (2 Dec 2026):** `AEV_MARS_journal_numbers.py` now includes model5 (backups `old_drafts/journal_numbers_before_model5.json`, `old_drafts/AEV_MARS_journal_numbers_before_model5.py`). Recomputed from the files, the numbers match the Kaggle log; earlier keys unchanged. Same 200 claims and gold labels as the 32B and Gemini-H runs. Not yet in the paper.

## Gemini 3.5 Flash-Lite added to the paper (2 Dec 2026)
- **Paper** (`paper/aev_mars_ieee.tex`; backup `old_drafts/aev_mars_ieee_before_flashlite.tex`; edits by scratchpad `add_flashlite.py`): now 7 runs and 6 LLMs (4 open, 2 proprietary).
  - **Ranges unchanged:** H1 −3.6 to −41.3 points (now 28 intervals), AUROC 0.452–0.568, blocked accuracy 69.1–85.9%, AEV-MARS none-left 0–11.4%. SC none-left range now 37.8–55.9%. Gate cost now 0.002–0.088.
  - **Tables:** Table IV has a Gemini-FL row, Table V a Gemini-FL column.
  - **Text:**
    - Pipeline note (free tier, minimal thinking, four sessions, 2 of 1,638 replies over the open-model limit).
    - New run paragraph.
    - SC beat AEV-MARS significantly with Flash-Lite, stated in the introduction, results and discussion.
    - Per-method AUROC (0.474/0.594).
    - Confidence vs grounding 0.614 vs 0.483.
    - Limitations: Flash-Lite gave the lowest AUROC and ran with minimal rather than no thinking.
  - **Abstract:** 249 words.
- **Builds:** Fig. 2 has a Gemini-FL row (backup `old_drafts/build_access_docx_before_flashlite.py`). The docx and PDF are rebuilt with no warnings, now **12 pages** (was 11); the planned writing pass should bring it back.
- **Release:** 137 files with no name or API key left in; the numbers reproduce from `release/` ("problems: none"). GitHub was also missing the Gemini 4 Hydrogen files, so `upload_to_github_dec2/` holds all 34 changed and new files for both runs.
- **GitHub check (2 Dec 2026):** after the user's upload, 135 of 137 release files match GitHub byte for byte (git blob hashes). The two annotator xlsx files differ only by save time (values identical, as before); LICENSE exists only on GitHub. Nothing missing.
- **Cleanup (2 Dec 2026):** with the user's OK, deleted the upload helper folders `upload_to_github/`, `upload_to_github_gemini/` and `upload_to_github_dec2/` (copies of release files, all on GitHub).

## Writing pass (2 Dec 2026)
- **Why:** the paper grew to 12 pages after the Flash-Lite run. The user approved a tightening pass (30 Nov) to be done after the Gemini results were in.
- **What** (`paper/aev_mars_ieee.tex`; backup `old_drafts/aev_mars_ieee_before_tighten.tex`; edits by scratchpad `tighten.py`). No number changed and no result was added or removed:
  - **Table II dropped** (v3 differences with CIs). Table I already marks the significant comparisons, the text gives the SC difference, and the full values stay in `paper_numbers.json`. Later tables renumber automatically.
  - **Run paragraphs merged:** 14B with 32B, and the two Gemini runs.
  - **RAG comparison moved:** the H2-vs-RAG comparison across runs is now one short paragraph of its own.
  - **Shortened:**
    - the per-run H1 range list (now the overall range with its two end points)
    - the API details in the pipeline section
    - the per-method AUROC and confidence sentences
    - contributions 1 and 3
    - the model-scale limitation
  - **Reworded:** "Accuracy did not single out any method" became "No method was the most accurate across runs" (SC wins with Flash-Lite).
- **Result:** 9,131 → 8,732 words outside comments, **11 pages**, abstract 249 words, no banned words or dashes, build warnings none.
- **Results folder restored (2 Dec 2026):** `AEV_MARS_Results_model5/` was found missing from the project folder after the writing pass (a copy, dated 14:28, sits one level up in Downloads; not moved by me). I copied it back; the numbers recompute ("problems: none") and the release files match GitHub byte for byte. The Downloads copy is left in place. Release back to 137 files; GitHub needs only the new `CHANGE_LOG_v2.md`, `paper/aev_mars_ieee.tex` and `paper/fig_auroc.pdf`.
