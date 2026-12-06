# Tata Play Subscriber Retention & Support Copilot

## Overview

An offline, reproducible capstone pipeline built on the supplied synthetic Tata Play data. It completes data cleaning and SQL analytics (Part A), churn modelling (Part B), subscriber segmentation and recharge prediction (Part C), and mock LLM ticket, policy retrieval, and retention workflows (Part D). All currency is INR. The supplied `generate_data.py` and `mock_llm.py` are preserved unchanged. No web app or unrequested runtime service is used.

## Reproduce

From the project root in Windows Command Prompt:

1. Create the environment once: `py -3.12 -m venv .venv` (skip if `.venv` already exists).
2. Activate it: `.venv\Scripts\activate.bat`.
3. Install dependencies: `python -m pip install --timeout 300 --retries 5 -r requirements.txt`.
4. Generate the supplied data: `python generate_data.py`.
5. Run every part: `python run_all.py`.

If the prompt already begins with `(.venv)`, do not create the environment again. Continue at step 3. If pip times out during downloads, repeat step 3; the longer timeout and retries allow slow package transfers to complete.

The generator should report `generated: subscribers=2415 recharges_raw=13055 tickets=150 policy_files=5`. The pipeline writes cleaned tables and SQLite to `data/`, SQL statements to `sql/queries.sql`, and reports, scores, model files, evaluations, and JSONL briefs to `outputs/`.

## Part A

The raw subscriber file has 2,415 rows and 17 columns; the recharge file has 13,055 rows and 6 columns. The audit in `outputs/part_a_audit.json` records every raw column's dtype and missing count and percentage. Raw subscribers have 15 exact duplicate rows, 99 missing ages (4.10%), 116 missing payment modes (4.80%), and 516 missing next-cycle recharge values (21.37%). Raw recharges have 60 exact duplicates. Cleaning removes those duplicates and 10 rows for unknown subscriber IDs, leaving 2,400 subscribers and 12,985 recharges. It normalizes city, auto-renew, and status spellings; parses dates; treats out-of-range ages as missing; and reconstructs 364 malformed recharge amounts from the subscriber's monthly plan amount. The six out-of-range ages become missing; missing ages and payment modes are retained as missing.

The cleaned subscriber city counts are Mumbai 524, Delhi 436, Chennai 391, Bengaluru 386, Hyderabad 262, Pune 245, and Kolkata 156. Auto-renew counts are 1,355 No and 1,045 Yes. The cleaned churn target has 514 churners among 2,400 subscribers (21.42%). Recharge status counts are 11,442 successful, 1,422 failed, and 121 pending; successful recharge value totals INR 6,457,573.

Clean CSVs are in `data/clean/`; `data/tataplay.db` contains the SQLite tables. The four executable queries and their result CSVs are provided. Q1: Premium has the highest successful recharge revenue (INR 1,471,199 across 339 subscribers; average INR 860.35). Q2: 76 subscribers have no successful recharge, including 68 with tenure zero. Q3: the number of rank-1 subscribers by city is Bengaluru 10, Chennai 10, Delhi 5, Hyderabad 5, Kolkata 2, Mumbai 6, Pune 4. Q4: TP00010 has five successful recharges and a final running total of INR 2,490. Query outputs are `outputs/query_1.csv` through `outputs/query_4.csv`.

## Part B

The target is `churned` for the April 2026 snapshot. The stratified train/validation/test split is 1,440/480/480 (308/103/103 churners), with random state 42. `closure_request_logged` and `next_cycle_recharge_inr` are excluded from features because they leak outcome information. A leakage demonstration scored 0.983 accuracy and 0.961 F1, which supports excluding them. The single `ColumnTransformer` is fitted on training data only: numeric fields are median-imputed and scaled, and categorical fields are most-frequent-imputed and one-hot encoded. There are 31 transformed features; training median age is 38. Missing recency for 76 subscribers remains missing before preprocessing.

The majority validation baseline has 0.785 accuracy; logistic regression validation F1 is 0.557 and default random forest validation F1 is 0.514. Five-fold stratified logistic regression using the liblinear solver selected C=1 (mean F1 0.508, standard deviation 0.035). The forest grid selected depth 8, max features 7, and minimum leaf size 3 (mean F1 0.469, standard deviation 0.065). The validation cost rule assigns INR 1,200 per missed churner and INR 300 per unnecessary offer. At the selected thresholds, logistic cost was INR 56,700 and forest cost INR 52,800, so the random forest at threshold 0.25 was selected. Evaluated once on the held-out test set, it achieved recall 0.786, F1 0.607, accuracy 0.781, and cost INR 51,300. The saved model is `outputs/churn_model.joblib`; the 480 test scores are in `outputs/test_scores.csv`. The five largest forest importances are support calls, recency, tenure, successful recharges, and weekly viewing hours. In the logistic model, auto-renew Yes and tenure have negative coefficients, while support calls have a positive coefficient. Full results and leakage comparison are in `outputs/part_b_metrics.json`.

## Part C

K-means uses standardized tenure, weekly viewing hours, and monthly recharge. The K=2 through K=8 inertia and silhouette results are in `outputs/kmeans_sweep.csv`. K=3 is retained for interpretable groups: Premium (651; mean tenure 34.19 months, 31.73 viewing hours/week, INR 872.60 recharge; 11.1% churn), Value Seekers (717; 32.42 months, 13.36 hours, INR 404.24; 16.0% churn), and At-Risk (1,032; 8.15 months, 13.40 hours, INR 464.75; 31.7% churn). The example subscriber (4 months, 15 hours/week, INR 520) is assigned to segment 2 by both nearest-centroid distance and `predict`.

The strongest pairs above 0.9 correlation include viewing hours with HD hours (0.979), sports hours (0.947), and channels watched (0.938). Linear, Ridge, and Lasso models predict next-cycle recharge; their test R² values are approximately 0.993 and RMSE values approximately INR 24.65. Lasso sets tenure, viewing hours, channels watched, and add-on count to zero. Under the repeated standardized subsample comparison, the population standard deviation of the viewing-hours coefficient is 1.986 for Linear and 0.908 for Ridge. Metrics and correlation pairs are in `outputs/spend_model_metrics.csv` and `outputs/correlated_pairs.csv`.

The retention priority list ranks 15 held-out subscribers by churn probability times predicted recharge; 13 have churned labels in this evaluation cohort. This is an evaluation artifact because those outcomes are known, not a prospective production contact list. Segment assignments and profiles are in `outputs/segments.csv` and `outputs/segment_profiles.csv`; the ranking is `outputs/retention_priority.csv`.

## Part D

The deterministic supplied mock client demonstrates missing-auth 401, wrong-URL 404, length termination, retained memory, and 30 successful calls with 3 rate-limit retries (33 total HTTP calls). Ticket classification evaluated 146 readable tickets: weak prompting produced 0 valid labels, zero-shot produced 146 valid labels and 123 correct (84.25%), and 13-example few-shot produced 146 valid and 142 correct (97.26%). There are four remaining multi-intent classification errors; production use should preserve multiple intents for review instead of forcing a single label. The extraction pipeline produced 118 first-pass valid records, 28 retry-valid records, and 4 manual-review records. It recorded 22 HTTP 429 retries across extraction calls. Field coercion and invalid urgency/category examples are in `outputs/pydantic_validation_examples.json`.

Policy retrieval uses a local TF-IDF vectorizer with a Chroma cosine index and 400-character chunks with 60-character overlap (13 chunks). Among 12 answerable evaluation questions, the correct policy file is in the top three for all 12, and all 12 policy facts are present in the retrieved top three. Four unanswerable questions are rejected with the required sentence: `I don't have enough information to answer that.` The measured minimum answerable similarity was 0.291 and maximum unanswerable similarity was 0.000; the run's midpoint threshold was 0.145. The 200/30 chunk comparison produces 25 chunks and retains all 12 facts in the top three. The complete 16-question record is in `outputs/rag_eval.csv`.

Retention briefs are generated for all 15 priority subscribers as validated JSONL. All 15 probabilities match the saved churn model and all 15 offers pass the policy rule checks. Retrieval uses the subscriber's actual risk, tenure, and recharge details so it fetches the applicable policy before offer generation. The first full run exposed a missing loyalty-policy context for TP02228; the corrected retrieval now supplies that policy and the end-to-end run completes. Briefs are in `outputs/retention_briefs.jsonl`; aggregate checks are in `outputs/part_d_metrics.json`.

## Limitations and Next Steps

- The supplied data and mock language model are synthetic and deterministic; results do not establish real-world customer or model performance.
- The churn model uses one snapshot and one month. Validate with later, time-ordered data and monitor calibration and subgroup performance.
- Threshold costs are assumed values. Confirm offer costs, missed-churn costs, and operational capacity with the business before deployment.
- The priority list is based on a held-out cohort with observed labels. For live outreach, score a future cohort before outcomes are known.
- Local TF-IDF retrieval is a lightweight baseline. Review borderline answers and policy changes with a human before any customer-facing use.
- The remaining multi-intent ticket errors show that a single-label taxonomy can lose information; assess multi-label classification and human escalation on real tickets.
