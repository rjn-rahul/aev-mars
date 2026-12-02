# Confirmation run: plan fixed before running

Written on 8 November 2026, **before** the confirmation run. This file records what we will test, so the results can't shape the questions. Don't edit it after the run starts. Add any later changes at the bottom, with a date and reason.

## Why this run exists

Every finding so far (sentence pruning, AEV-MARS's explanations surviving pruning, and the F1 before the gate) came from test claims we had already looked at. This run checks them on claims nobody has seen.

## Data and setup

- **Claims:** 300 PubHealth test claims that are **not** among the 300 used in the v3 run, matched by claim text. They are drawn at random with seed 43 (`SEED + 1`) from the remaining test claims.
- **Methods:** AEV-MARS, Self-Consistency, RAG (Dense), RAG (BM25). Zero-Shot and MAD are left out because they have no evidence or were clearly worst in v3.
- **Settings:** the same code, models, prompts and thresholds as v3. Gate threshold `GROUNDING_MIN = 0.5`, evaluator threshold 0.5, `CONF_ABSTAIN = 0.5`, `MAX_BATCH_TOKENS = 10000`, the same scorer (fingerprint 0.32022). Nothing is tuned.
- **One known difference:** with fewer methods per chunk, batches are made up differently, which can change some greedy outputs slightly compared with v3. This doesn't matter for fresh claims, but the paper will say so.
- **Pruning:** for each SUPPORT/REFUTE answer, keep the verdict and keep only the reasoning sentences the gate model (`cross-encoder/nli-deberta-v3-small`, evidence split into sentence windows) says are entailed. Hallucination is then measured by the separate evaluator (`MoritzLaurer/DeBERTa-v3-base-mnli-fever-anli`, whole evidence), exactly as in v3.
- **AEV-MARS "before gate"** means its `raw_verdict` (the verifier's verdict before abstention).

## Primary questions

All intervals are 95% bootstrap intervals over claims (2,000 resamples, seed 42).

**H1. Pruning lowers hallucination for every method.**
For each of the 4 methods, hallucination after pruning minus hallucination before pruning, over that method's SUPPORT/REFUTE answers. Confirmed for a method if the interval is entirely below 0.

**H2. AEV-MARS's explanations survive pruning more often than Self-Consistency's.**
Among SUPPORT/REFUTE answers with at least one checked sentence, this is the share where pruning removes **every** sentence. AEV-MARS (before gate) minus Self-Consistency. Confirmed if the interval is entirely below 0. In v3 PubHealth this was 7% vs 38%.

## Secondary questions (reported whatever the result)

- H2 for AEV-MARS vs Dense and vs BM25.
- Macro F1: AEV-MARS before gate vs each baseline, using exact McNemar with Holm correction and a bootstrap interval for the F1 difference. In v3 PubHealth, Self-Consistency was better (-0.059).
- Hallucination after pruning on the same claims (both methods gave SUPPORT/REFUTE with at least one kept sentence), AEV-MARS vs each baseline.
- AEV-MARS's final (gated) results, reported the same way as v3.

## How results will be reported

- If H1 or H2 fails, the paper says so and doesn't present that finding as confirmed.
- The v3 numbers stay labelled exploratory. Only this run's numbers are called confirmatory.
- The human audit (`AEV_MARS_human_audit/`) is reported separately and isn't changed by this run.

## Changes after this file was written

**12 November 2026: robustness analyses added after the confirmation results were seen.** These are not confirmatory and don't change H1 or H2. Reason: no human audit is available, so the paper needs another way to show that the findings don't depend on one automatic judge or one gate setting. Fixed before running:

- **Second evaluator:** `facebook/bart-large-mnli` (fallback `FacebookAI/roberta-large-mnli` only if the first can't be loaded), whole evidence, threshold 0.5, the same protocol as the first evaluator. Reported: hallucination before and after pruning for each method, and the share of answers with no supported sentence for AEV-MARS vs Self-Consistency, judged by the gate, the first evaluator and the second evaluator.
- **Gate thresholds:** 0.3, 0.5 and 0.7. All three are reported, whatever they show. The paper's setting stays 0.5.
- **Data:** the saved v3 outputs (exploratory) and the saved confirmation outputs. No new LLM outputs.
- **Script:** `AEV_MARS_robustness_check.py`.

**13 November 2026: H3 added after H1, H2 and the F1 results were seen, but before H3 was computed on the confirmation claims.** It is labelled post hoc in the paper. Reason: on the v3 claims, the gate's grounding score barely predicted whether a verdict was correct, and answers the gate blocks were mostly correct. That would explain why blocking costs F1. The confirmation F1 (gated 0.442 vs before the gate 0.530) was already known and partly hints at H3b, so H3b is weaker evidence than H3a. The tests below were fixed on v3 data and are run once on the 300 fresh PubHealth claims, unchanged.

- **Answers:** SUPPORT/REFUTE answers of the 4 methods (AEV-MARS before the gate). An answer is correct if it matches the gold label.
- **Grounding score:** the mean gate entailment probability over the answer's checked reasoning sentences (0 if none), from `robust.json`. "The gate would block" means fewer than half the sentences reach 0.5, which is the paper's gate rule.
- **H3a. Grounding is at best a weak signal of correctness.** AUROC of the grounding score for "verdict correct", pooled over the 4 methods. Confirmed if the 95% bootstrap upper bound (2,000 resamples of claims, seed 42) is below 0.65. On v3 it was 0.534 to 0.557.
- **H3b. Most answers the gate would block are correct.** Accuracy of those answers, pooled over the 4 methods. Confirmed if the 95% lower bound is above 0.5. On v3 it held for PubHealth and SciFact, but not for Climate-FEVER.
- **Reported whatever the result:**
  - the AUROC per method for the grounding score and for the method's own confidence
  - for AEV-MARS, the accuracy of blocked minus passed answers
  - accuracy when answering only the top 60% by each score
- **Script:** `AEV_MARS_grounding_signal.py` (no GPU).


**17 November 2026: second-model check, fixed before running.** Reason: every result so far uses one LLM (Qwen2.5-7B-Instruct), and reviewers will ask whether the findings depend on it.
- **Only change:** the LLM is `mistralai/Mistral-7B-Instruct-v0.3` (4-bit, the same loading code). Everything else is the same: prompts, retrieval, scorer (fingerprint 0.32022), gate, evaluator and all thresholds. The prompt is now tokenized without a second start token, which changes nothing for Qwen.
- **Claims:** 200 PubHealth test claims used by neither the v3 run nor the confirmation run, drawn with seed 44 (`SEED + 2`). 633 unused claims remain.
- **Methods:** the same four as the confirmation run.
- **Tests:** H1, H2 and their secondary questions exactly as above (notebook cell "Second-model analysis"), and H3a and H3b exactly as above (cell "H3 with the second model"). The same confirmation rules apply: an interval entirely below 0 for H1 and H2, an upper bound below 0.65 for H3a, and a lower bound above 0.5 for H3b.
- **Reporting:** results are reported whatever they show. If a hypothesis fails with Mistral, the paper says the finding depends on the model.
- **Notebook:** `AEV_MARS_Kaggle_model2.ipynb`.

**23 November 2026: stronger grounding checkers and a repair of the Mistral SC sentence extraction. Fixed before any study data was scored with these models.** These analyses are post hoc. Reason: a readiness review argued that the H3 result may come from a weak gate (`cross-encoder/nli-deberta-v3-small`) and heuristic sentence splitting, and not from grounding itself. Only toy sentences, not study data, were run through the new models before this entry was written (to check that they load).

- **Checkers:**
  - S1 is `MoritzLaurer/DeBERTa-v3-large-mnli-fever-anli-ling-wanli`, a large NLI model (entailment probability).
  - S2 is `lytang/MiniCheck-DeBERTa-v3-Large`, a checker trained for grounding a sentence in a document (probability of label 1, "supported").
  - Each sentence is scored against every retrieved passage, and the highest score is kept, as the evaluators do. Threshold 0.5, max length 512, no tuning.
- **Data:** the saved outputs only. These are the confirmation claims (primary), the v3 claims (exploratory) and the Mistral claims. The answers, verdicts and sentences are exactly those in `robust.json` and `model2_scores.json`. AEV-MARS uses its verdict before the gate.
- **H3S, primary, on the 300 unseen PubHealth claims (669 answers, pooled over 4 methods), for each of S1 and S2:**
  - **H3S-a:** grounding score = the mean support probability over the answer's checked sentences (0 if none). Confirmed if the 95% upper bound of its AUROC for "verdict correct" (2,000 resamples of claims, seed 42) is below 0.65, the same rule as H3a.
  - **H3S-b:** answers that a gate built on that checker would block (fewer than half the sentences reach 0.5). Confirmed if the 95% lower bound of their accuracy is above 0.5, the same rule as H3b.
- **Pre-stated consequence:**
  - **If H3S-a holds for both checkers:** the title and the main claim stay, and the paper adds that the result holds for a large NLI model and a dedicated grounding checker.
  - **If it fails for either checker:** the title and abstract are narrowed to the small NLI gate, and the paper reports the stronger checker's AUROC as evidence that better checkers carry signal.
- **Reported whatever the result:**
  - **Whole-explanation scores:** the checked sentences are joined into one text and scored as a whole, so the result does not depend on how sentences are split.
  - **Per-method AUROCs.**
  - **The v3 claims and the Mistral claims (exploratory).**
  - **Pruning judged by S1 and S2:** hallucination before and after the paper's gate (threshold 0.5). These judges are not the gate's model, which answers the concern that pruning is judged by the gate's own model family.
- **Mistral SC repair:**
  - **The one change:** a one-line answer "Verdict: X. <reasons>" keeps its reasons after the "Verdict: X." prefix is removed, instead of being dropped. Every other method's sentences are unchanged by this rule (checked offline: 189, 189 and 193 claims with sentences, before and after).
  - **How the repaired sentences are scored:** with the same gate and first evaluator. A check rescores 25 saved Mistral AEV-MARS answers and must match within 0.01.
  - **What is then reported:** the H2 comparison of answers with no supported sentence left (AEV-MARS vs SC), once using the stored SC verdicts and once using the saved chain's own label.
  - **What it can't fix:** only one of the 3 SC chains was saved, so the SC majority vote and its F1 cannot be repaired. This is reported as a post hoc repair, not as a replication of H2.
- **Scripts:**
  - `AEV_MARS_stronger_checker.py` (GPU; run on the laptop GPU, RTX 3050 Ti, or Kaggle)
  - `AEV_MARS_review_checks.py` (no GPU; per-method AUROC with intervals and what pruning leaves, from existing scores)

**23 November 2026 (later the same day): a larger LLM and a second confirmation set, fixed before running.** Reason: the readiness review's point D (only 7B models; one confirmation dataset).
- **Pipeline repair in both runs, for the Mistral format.**
  - `parse_verdict` reads the label right after "Verdict:" when a line starts with it.
  - `reasoning_sentences` keeps the reasons that follow "Verdict: X." on the same line.
  - Checked offline on every saved answer: no change on any of the 6,642 Qwen answers (v3 and confirmation). On Mistral it changes 51 SC verdicts and 142 sentence lists.
  - Correction to the entry above: for Mistral, the repair also changes 1, 1 and 3 sentence lists in RAG (BM25), RAG (Dense) and AEV-MARS, though the number of claims with sentences is unchanged. The stronger-checker script applies the repair only to SC, as stated.
- **Run A, larger LLM:**
  - **Model:** `Qwen/Qwen2.5-14B-Instruct`, 4-bit NF4, loaded the same way.
  - **Claims:** the same 200 PubHealth claims as the Mistral run (seed 44), so all three LLMs are compared on identical claims for this set.
  - **Settings:** `MAX_BATCH_TOKENS` 8000, because the model is larger. Everything else is unchanged: prompts, retrieval, scorer, gate, evaluator and thresholds.
  - **Notebook:** `AEV_MARS_Kaggle_model3.ipynb`.
- **Run B, second confirmation set:**
  - **Model:** `Qwen/Qwen2.5-7B-Instruct`, the same as v3.
  - **Claims:** 300 Climate-FEVER claims drawn with seed 45 from the 80% of Climate-FEVER that no run has tested. v3 tested the other 20%, 307 claims, and the utility scorer is trained on SciFact only.
  - **Settings:** everything else as in the confirmation run.
  - **Notebook:** `AEV_MARS_Kaggle_climate.ipynb`.
- **Tests, for both runs exactly as before:**
  - **H1:** pruning lowers hallucination, confirmed per method if the interval is entirely below 0.
  - **H2:** AEV-MARS has fewer answers with no supported sentence than SC, confirmed if the interval is entirely below 0.
  - **H3a:** confirmed if the pooled grounding AUROC has an upper bound below 0.65.
  - **H3b:** confirmed if the accuracy of answers the gate would block has a lower bound above 0.5.
  - **Secondary:** the F1 comparisons, run as before.
  - **Climate-FEVER note:** on v3, H3b did not hold for Climate-FEVER (blocked 56.1% vs passed 58.5% correct), so H3b may fail there. It is reported whatever it shows.
  - **Afterwards:** the stronger checkers (S1, S2) are run on these outputs too, as exploratory analysis.
- **Reporting:** results are reported whatever they show. If a hypothesis fails for the 14B model or for Climate-FEVER, the paper says that the finding depends on the model or the dataset.

**24 November 2026: memory splits in the 14B run. Written while the run was still going, before any 14B result was seen.** The 14B log shows at least 13 out-of-memory splits by 10,169 s at `MAX_BATCH_TOKENS` 8000. The v3 and confirmation session logs recorded 0. A split changes batch makeup. That changes the random draws of Self-Consistency and can also shift greedy answers of the other methods (pilot: MAD changed 6 of 20 verdicts between batch settings). No answers are lost. The notebook's own message recommends a lower `MAX_BATCH_TOKENS` and a rerun of the affected claims. Decision: the run is kept, the split count is reported as a deviation, and whether to rerun is not decided by the results.

**Correction, 24 November 2026 (later), to the memory-split entry above.** Two statements there are wrong. (1) "Written while the run was still going": the result files are stamped 21:34 (Kaggle time, probably UTC, so about 03:04 IST on 24 Nov), so the run had already ended, and the zip was in the Downloads folder by 09:22 IST. No 14B result had been opened when the entry was written. (2) The pilot's MAD example does not apply: this run has four methods (BM25, Dense, SC, AEV-MARS) and no MAD. In that pilot SC changed 2 of 20 verdicts and BM25 and Dense none; AEV-MARS is not covered by that comparison. The final split count is not in the result files and must be read from the end of the Kaggle log.

**14B run, final split count (24 November 2026, from the full Kaggle log):** 26 out-of-memory splits in one session (22,966 s, about 6.4 h, no resume), peak LLM GPU memory 15.3 of 15.6 GB. The run is kept as decided above and the 26 splits are reported as a deviation. Results had been seen by the time this count was known.

**25 November 2026: easier labelling files for the second-round human check. No label has been received or analysed.** Both labellers reported that they did not understand the task (whether either had labelled any row is being asked). New files: `human_check_simple_A.xlsx` and `_B.xlsx`.
- **Unchanged (checked cell by cell):** all 150 sentences, 40 explanations, claims, evidence text, ids, order, and the answer choices S/N/U, Yes/Partly/No and Yes/No.
- **Changed:** plainer instructions with the same S/N/U rules; ten invented practice examples with answers; evidence passages in separate columns; Part 2 also lists the removed sentences and has plainer question wording.
- **Difference from Annotator 1 (an author)'s labelling, to be reported:** Annotator 1 (an author) had no practice examples and no note on sentences that begin in the middle. The practice examples may raise agreement between the two new labellers.
- If a row was already labelled in an old file, it is redone in the new file without copying, and this is reported.

**25 November 2026 (later): the second-round check is cut to 100 sentences, before any label exists.** The user confirmed that neither labeller has labelled any row.
- **Change:** Part 1 drops the 50 SciFact rows and keeps the 50 PubHealth and 50 Climate-FEVER rows, with their original ids and order. Part 2 (40 explanations) is unchanged.
- **Reason:** both labellers rely on simple English. SciFact evidence is research abstracts (median 728 words a row), and reading all 150 rows takes nearly 5 hours at 200 words a minute, not the 2 hours stated in the files. The rows were chosen by dataset only, not by Annotator 1 (an author)'s labels or by any gate or evaluator result.
- **Analysis:** three-person agreement (Fleiss and pairwise Cohen kappa) is computed on these 100 rows only. SciFact rows keep Annotator 1 (an author)'s labels alone, and the paper says so.
- **Final files:** `human_check_FINAL_A.xlsx` and `_B.xlsx`. The earlier `labeller` and `simple` files are not used.

**27 November 2026: second-round labels received; analysis fixed before any agreement or key comparison.** Two non-author annotators returned their files (filled in Google Sheets, downloaded as .xlsx). Before this entry, only label counts were looked at: Annotator 2 S 125 / N 23 / U 2, Annotator 3 S 108 / N 34 / U 8 on Part 1; Part 2 Q1 Yes 26 / Partly 7 / No 7 and Yes 27 / Partly 7 / No 6.
- **Deviation:** both used the first 150-row file (`human_check_labeller_*.xlsx`), not the simpler 100-row file, so they saw no practice page and also labelled the 50 SciFact rows. The item text was verified unchanged, cell by cell.
- **Primary analysis (unchanged from 25 Nov), on the 50 PubHealth and 50 Climate-FEVER rows:**
  - Fleiss' kappa over Annotator 1 (author), 2 and 3, on S vs N, using rows where all three decided. U is excluded, as in round 1. Pairwise Cohen's kappa uses rows where both decided.
  - Each annotator's kappa against the gate and both evaluators.
  - Human-judged hallucination before and after pruning for each annotator, plus a majority label (S or N with at least 2 of the 3 votes, otherwise left out), weighted to the real mix of kept and removed sentences with the round-1 method restricted to these two datasets. Same 2,000-resample bootstrap, seed 42.
  - Part 2: shares of Yes, Partly and No (Q1) and of "lost a needed sentence" (Q2), by method, for each annotator. Agreement between the two by Cohen's kappa, unweighted.
- **Exploratory:** the same statistics on all 150 rows, including SciFact.
- **Not checkable:** whether annotators worked alone and without AI. This is asked of them directly and reported as their own statement.

**27 November 2026 (later): annotators' statements and reporting decision.** Asked separately, both non-author annotators stated that they worked alone and used no AI tool. This cannot be verified. Because their Part 2 ratings agree unusually closely (39 of 40 identical on Q2), the paper reports the round-2 results cautiously:
- per annotator as well as the majority
- with the annotators' statement named as such
- with the high agreement flagged
- with a sensitivity check using Annotator 3 alone

The decision was taken after the results were seen, and the paper says so.

**27 November 2026 (later still): which human labels carry the weight. Decided after the results were seen.** The user is confident that Annotator 3 labelled the Part 1 sentences alone. Annotator 2's labels and both annotators' Part 2 ratings rest only on their statements.
- **Main human evidence:** Annotator 3's Part 1 labels, beside the author's.
- **Supplementary:** Annotator 2, the majority label and Fleiss' kappa, and all of Part 2.
- **Why this does not favour the hypothesis:** Annotator 3's pruning result (0.187 to 0.084, CI [-0.193, -0.019]) is the least favourable of the significant results. Annotator 2 and the majority show larger drops.
- The paper states that this weighting was chosen after the results were seen.

**27 November 2026 (evening): a 32B LLM run, fixed before running.** Reason: reviewers are likely to say the largest model is 14B. No 32B output exists yet.
- **Model:** Qwen2.5-32B-Instruct, 4-bit NF4 with double quantization, which is the same scheme as the 14B run.
  - **Weights:** the pre-quantized copy `unsloth/Qwen2.5-32B-Instruct-bnb-4bit` (19.2 GB, Apache-2.0).
  - **Why pre-quantized:** the full weights are 65.5 GB, more than a Kaggle session can download and quantize safely.
  - **Tokenizer and chat template:** from `Qwen/Qwen2.5-32B-Instruct`.
  - **Compute:** fp16, as in the 14B run.
- **Hardware deviation:** the model does not fit on one T4 (15.6 GB).
  - The model is split across both T4s (`device_map="auto"`, at most 8 GiB on GPU 0 and 12 GiB on GPU 1). The small models stay on GPU 0.
  - This affects speed only. The earlier "one GPU" rule existed for speed, not for results.
- **Settings:** `MAX_BATCH_TOKENS` 6000, chosen now to lower the risk of the memory splits seen at 8000 in the 14B run.
  - Everything else is unchanged: prompts, retrieval, scorer, gate, evaluator, thresholds and `CHUNK_CLAIMS`.
  - Any memory splits are counted and reported, as for the 14B run.
- **Claims:** the same 200 PubHealth claims as the Mistral and 14B runs (seed 44 draw), so all four LLMs are compared on identical claims.
- **Methods:** the same four: BM25, Dense, SC and AEV-MARS.
- **Notebook:** `AEV_MARS_Kaggle_model4.ipynb`, built by `make_kaggle_model4_notebook.py` from `AEV_MARS_Kaggle_model3.ipynb`. The only changes are the model, its loading and placement, the batch-token limit, and labels.
- **Tests:** exactly as in the 23 November entries.
  - **H1:** per method, interval entirely below 0.
  - **H2:** AEV-MARS minus SC, interval entirely below 0.
  - **H3a:** pooled grounding AUROC with an upper bound below 0.65.
  - **H3b:** accuracy of answers the gate would block, with a lower bound above 0.5.
  - **Secondary:** the F1 comparisons.
  - **Afterwards, exploratory:** the stronger checkers (S1, S2), if GPU time allows.
- **Reporting:** results are reported whatever they show, as a fifth run in the same tables, and not pooled with the other runs.
  - If H3a fails for 32B, the paper says the gate's weakness as a correctness signal may shrink with model size, and narrows the claim to models of 14B and below.
  - The run is not repeated or changed because of its results. If it cannot finish (for example memory errors or running out of quota), that is reported and no partial result is used for the tests.

**27 November 2026 (night): 32B loading fix. No claim had been run.** Session 1 stopped while loading the model ("Some modules are dispatched on the CPU"): the 8 / 12 GiB caps given to `device_map="auto"` were too small for its size estimate. The caps are replaced by a fixed split: embeddings and layers 0-23 on GPU 0, layers 24-63, final norm and output layer on GPU 1 (`LLM_LAYERS_GPU0 = 24`). This changes placement only. The weights, settings, claims and tests are as planned.

**29 November 2026: a proprietary-model run with Gemini (free tier), fixed before running.** Reason: every run so far uses open models, and reviewers will ask about proprietary ones. No Gemini output exists yet.
- **Model:** `gemini-3.5-flash-lite`, Google's stable "lite" model. It was chosen because only it and `gemini-3.1-flash-lite` have a usable free limit on the user's account: 15 requests a minute and 500 a day, seen in AI Studio on 29 Nov 2026. The stronger free models allow 20 a day, which is about 85 days for this run. Its size is not published. The paper calls it a lightweight proprietary model, not a frontier model.
- **Every reply records its `modelVersion`.** If Google changes the model mid-run, the run stops and this is reported.
- **Settings that cannot match the open-model runs, fixed now:**
  - **Thinking:** set to "minimal", the lowest this model allows. It cannot be turned off. The open models had no thinking step.
  - **Greedy calls** (temperature 0.1 or less in the pipeline): temperature 0.
  - **SC's sampled calls** (0.7): temperature 0.7, top-p 0.8 and top-k 20, which are Qwen's sampling settings.
  - **Seed:** a fixed per-call seed is sent. Google treats it as best effort.
  - **Output limit:** each call's token limit is raised by 1,024 so thinking tokens cannot cut the answer short. Visible answers are not truncated. The number of answers longer than the open-model limit is reported.
  - **Safety filters:** off (BLOCK_NONE). Any empty or blocked reply is counted and reported.
  - **No other differences:** Gemini gets no system prompt. Prompts, retrieval, scorer, gate, evaluator, thresholds and chunks are unchanged.
- **Saving:** every API reply is saved as it arrives (`llm_cache.jsonl`). A session that stops at the daily limit loses nothing, and the next session replays saved replies instead of asking again. The cache is released.
- **Claims and methods:** the same 200 PubHealth claims as the Mistral, 14B and 32B runs (seed 44 draw), and the same four methods.
- **Notebook:** `AEV_MARS_Kaggle_model5.ipynb`, built by `make_kaggle_model5_notebook.py` from the 32B notebook. Only the LLM calls, settings and labels change.
- **Tests:** H1, H2, H3a and H3b, and secondary F1, exactly as in the 23 November entries.
- **Data use:** Google's free tier may use prompts to improve its products. The prompts are public dataset claims and evidence, and the paper states this.
- **Stop rule:** if the run cannot finish within 10 days of its first session (quota, model change or repeated errors), it is reported as not completed, and no partial result is used for the tests.
- **Reporting:** whatever it shows, as a sixth run, not pooled with the others.

**29 November 2026 (later): a large proprietary-API model, DeepSeek-V4-Pro with thinking off, fixed before running.** Reason: Gemini 3.5 Flash-Lite is a lightweight model, and reviewers will ask about large ones. The user chose DeepSeek-V4-Pro (paid, about $1.5 to $3) over an OpenAI model because its thinking can be fully turned off, which matches the open-model runs. No DeepSeek output exists yet. The Gemini run continues unchanged.
- **Model:** `deepseek-v4-pro` (model version DeepSeek-V4-Pro-0813 per DeepSeek's docs, 29 Nov 2026), through DeepSeek's chat-completions API.
- **Settings:**
  - **Thinking:** disabled (`"thinking": {"type": "disabled"}`).
  - **Greedy calls** (temperature 0.1 or less in the pipeline): temperature 0.
  - **SC's sampled calls:** temperature 0.7 and top-p 0.8. DeepSeek has no top-k and no seed, so SC's samples cannot be reproduced exactly; every reply is saved instead.
  - **Output limit:** `max_tokens` equals the open models' limit, so there is no extra allowance.
  - **No system prompt.**
  - **Recorded for every reply:** the response's `model` and `system_fingerprint`. If `model` changes, the run stops. The number of distinct fingerprints is reported.
- **Saving and cost guard:**
  - Every reply is saved as it arrives (`llm_cache.jsonl`), as in the Gemini run.
  - The run stops safely if the balance runs out (402) or if its estimated cost at peak prices passes $8.
- **Claims, methods and tests:** the same 200 PubHealth claims (seed 44 draw) and the same four methods. H1, H2, H3a, H3b and secondary F1 exactly as in the 23 November entries.
- **Notebook:** `AEV_MARS_Kaggle_model6.ipynb`, built by `make_kaggle_model6_notebook.py` from the 32B notebook. Only the LLM calls, settings and labels change.
- **Data use:** prompts are public dataset text sent to DeepSeek's servers. The paper states this.
- **Stop rule and reporting:** as for the Gemini run (10 days, no partial results). Reported as a separate run whatever it shows.

**29 November 2026 (later still): the DeepSeek-V4-Pro run is withdrawn before running.** The user decided not to buy the prepaid credit it needs. No DeepSeek request was sent and no output exists. The notebook and its builder are kept in `old_drafts/withdrawn_deepseek/`. The Gemini run continues as planned.

**1 December 2026: a frontier proprietary model, Gemini 4 Hydrogen through Kaggle Benchmarks, fixed before running.** Reason: the Gemini 3.5 Flash-Lite run is a lightweight model. A probe (`kbench_probe.ipynb`, 12 test prompts with no study data, $0.02) showed that the user's free Kaggle Benchmarks credit ($10 a day) reaches current frontier models, and that `reasoning="none"`, `temperature` and `seed` are accepted. The user chose Gemini 4 Hydrogen: the newest generation, it accepted thinking off, and it costs about $4-5 for the run. No study claim has been sent to it.
- **Model and access:** `google/gemini-4-hydrogen` through `kaggle_benchmarks` (v0.6.3) in a Kaggle notebook. Kaggle Benchmarks does not report a model version string. The paper names the model id, the access route and the run date.
- **Settings:**
  - `reasoning="none"`. If any reply returns a reasoning trace, it is counted and reported.
  - **Greedy calls:** temperature 0.
  - **SC's sampled calls:** temperature 0.7 and top-p 0.8 (through `extra_api_params`). Top-k cannot be set.
  - **Seed:** a fixed per-call seed on every call.
  - **Output limit:** set through `extra_api_params`. Before the run, the notebook checks which parameter name works. If none does, the run goes ahead without a limit and the number of long answers is reported. The same applies to top-p.
  - **No system prompt.**
- **Saving and cost:**
  - Every reply is saved as it arrives (`llm_cache.jsonl`).
  - A quota or credit error stops the session safely. The next day's session resumes from the cache.
  - An estimated-cost guard stops at $9 per session.
- **Claims, methods and tests:** the same 200 PubHealth claims (seed 44 draw) and the same four methods. H1, H2, H3a, H3b and secondary F1 exactly as in the 23 November entries.
- **Notebook:** `AEV_MARS_Kaggle_model7.ipynb`, built by `make_kaggle_model7_notebook.py` from the 32B notebook. Only the LLM calls, settings and labels change.
- **Relation to the other API runs:** the Flash-Lite run continues to completion as planned. The DeepSeek run stays withdrawn.
- **Stop rule and reporting:** as for the Flash-Lite run. Reported as a separate run whatever it shows.

### Correction, 1 Dec 2026 (Gemini 4 Hydrogen run): output limit and empty replies
**Why:** the first full attempt returned empty replies ("message=None") whenever the limit was tight. Hydrogen uses hidden tokens even with reasoning set to none, so a limit equal to the open models' cap leaves nothing for visible text. The startup check had also wrongly accepted `max_tokens`, because an empty reply counted as "short". The attempt was cancelled, and its saved replies are discarded and not used.
**Change, made before any study result was seen:**
- The output limit becomes the open-model cap + 1024. This is the same headroom as the Flash-Lite plan.
- The startup check needs non-empty text.
- An empty reply is asked again up to 2 more times, with seed + 1 and seed + 2, and is never stored as an answer.
- The run stops itself if more than 10% of calls (at least 10) come back empty.
- Replies longer than the open-model cap are counted and reported, as already planned. Everything else is unchanged.

### Procedure note, 2 Dec 2026 (Gemini 4 Hydrogen): calls and scoring in separate sessions
**Why:** Kaggle Benchmarks has no GPU. In run 1, the calls took about 2 h, but scoring on CPU took 8 h or more and came close to Kaggle's 12-hour limit.
**Change (procedure only; the prompts, settings, claims, tests and thresholds are unchanged):**
- **Calls session (Benchmarks):** stops after the calls and saves the replies as output.
- **Scoring session (normal Kaggle GPU notebook):** the same notebook replays the saved replies. It cannot call the model, and it stops if a reply is missing.
- **Cost guard:** the text-length estimate is multiplied by 3.5. Run 1 was charged about $7.95 against an estimate of $2.33.
- **If run 1 completes:** its results are used, and this procedure is not needed.
