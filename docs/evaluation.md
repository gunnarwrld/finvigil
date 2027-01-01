# Evaluation

This page describes how FinVigil is evaluated. The README links here.

## The 60-case eval suite

`python -m evals.runner` runs 60 investigations against the seeded ledger:

| Group | Cases | Expected result |
| :--- | :--- | :--- |
| Curated golden cases (`evals/golden_cases.json`) | 10 | As listed in each case |
| Held-out `LAYERING_MULE` fraud accounts 9111 to 9130 | 20 | `FREEZE_ACCOUNT`, paused at `AWAITING_HUMAN_APPROVAL`, score from 0.65 to 1.00 |
| Held-out benign accounts 9201 to 9230 | 30 | `DISMISS_ALERT`, `COMPLETED_NO_FREEZE`, score below 0.65 |

A case passes only if all eleven checks in `judge_case_output` pass. The checks are: the action, the status, the score range, the required transaction citations, at least one policy citation, the cited model version, a 64-character `case_file_sha256`, the expected prompt-injection flag, both the cost and step budgets, and that every claim citation is supported.

The runner prints the pass rate, precision, recall, the confusion matrix, the citation support rate, and the average tokens, cost and steps per investigation. It writes the full results to `evals/latest_results.json`, which is git-ignored. It exits with an error when the pass rate is below 90%, or when the citation support rate is below `FINVIGIL_CITATION_SUPPORT_MIN_RATE`.

Citation support is a deterministic word-overlap check without a model or the network. Claims are the sentences of the executive summary and the key findings that name a policy id or a transaction id, word for word.

- A claim that names a policy is compared with that passage in `data/aml_policies.json`.
- A claim that names transactions is compared with those ledger rows. Inbound and outbound totals are compared with the totals computed from all rows, each with its own direction.
- `mis_cited`: the id does not exist, or another passage fits clearly better. `unsupported`: the source exists but does not back the text, or an amount differs.

**How to read the rate.** In offline mode the case writer quotes a sentence of each policy that it cites, so its policy claims match by construction and 100% is the expected value. The gate shows that ids, amounts and quotes stay correct when the code changes. It does not show that a policy applies to a case. With a live model the summary is free text, and there the check can find invented ids, wrong amounts and wrong policies; no measured rate for a live model exists yet.

Statements that name no source, such as the model drivers, and the lines that quote untrusted memo text are left out. `citation_omitted_statements` counts them, so that the rate is not read as a check of every sentence.

When the policy lookup is skipped, the case writer still cites `EU-AI-ACT-2024-1689-ART-14`. That fallback claim is checked against the AI Act passage like any other regulatory claim.

`test_60_case_holdout_eval_suite_passes_ci_gate` runs the same suite in offline LLM mode. It asserts exactly 60 cases, a pass rate of at least 90%, precision of at least 90%, recall of at least 85%, an average cost of at most €0.15, and a citation support rate at least as high as the configured minimum.

## Last CI result

No result file is committed, but each CI run prints the summary. The [run on `main` at commit 4e4bdb2](https://github.com/gunnarwrld/finvigil/actions/runs/51372840684) (23 December 2026) printed:

| Measure | Value |
| :--- | :--- |
| Cases passed | 56 of 60 (93.33%) |
| Precision and recall | 92.31% and 92.31% |
| Confusion matrix | 24 true positives, 2 false positives, 32 true negatives, 2 false negatives |
| Average steps | 8.0 |
| Average tokens | 2,370.4, estimated |
| Average cost | €0.001144, estimated |

No LLM server runs in CI, so this run used the deterministic fallback text. The token and cost figures are estimates for that text, not a measured bill.

## Cost and token figures

`src/finvigil/agents/budget.py` adds up tokens and cost for each step. Cost uses the configured prices: €0.00027 per 1,000 input tokens and €0.00110 per 1,000 output tokens. In offline mode, or when an LLM call fails, the token counts come from a regex estimate in `src/finvigil/llm.py`, not from a real tokenizer. Treat any cost figure as an estimate under those prices, not as a measured bill.

## XGBoost model metrics

`python -m ml.train` trains a logistic-regression baseline and the XGBoost model. The split is chronological by `step_hour`, and the `LAYERING_MULE` typology is held out of training. Training writes the model and `ml/artifacts/model_metadata.json`. The committed metadata for `xgb-paysim-v2.0.0`, with 417 train, 90 validation and 83 test samples, reports:

| Split | Precision | Recall | F1 | PR-AUC | Brier |
| :--- | :--- | :--- | :--- | :--- | :--- |
| XGBoost, chronological test | 1.0 | 0.9444 | 0.9714 | 1.0 | 0.006 |
| XGBoost, unseen `LAYERING_MULE` holdout | 1.0 | 0.9455 | 0.972 | 0.9865 | 0.018 |
| Logistic-regression baseline, chronological test | 0.8571 | 1.0 | 0.9231 | 0.98 | 0.0275 |

These numbers come from a synthetic ledger with a fixed seed. Retraining overwrites the committed metadata, and the new numbers can differ.
