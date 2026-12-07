# Report skeleton (written by you; every number comes from `results/`)

Structure follows the project rubric. Delete the prompts as you fill each section. Do not copy numbers by hand
when a table in `results/tables/` already has them; cite the file.

## 1. Problem and question (rubric 1)
* Application, intended users, why it matters (from `docs/preregistration.md` §1; put it in your own words).
* Input/output, language, domain; data source; **primary metric (accuracy)**; success criteria H1-H3 **as pre-registered**.
* Time/compute budget: fill in the measured values from `results/run_metadata.json` and `results/compute.csv`.

## 2. Approach tied to the course (rubric 2)
One short paragraph per design decision explaining the *mechanism*, not just the chapter number.
Fill in the weeks from the syllabus (at least two different weeks are required) and check chapter numbers against the
August 2026 draft; the numbers below are the ones used in the proposal.

| Decision | Mechanism you must explain | Chapter / week |
|---|---|---|
| Tokenization / normalization (PTB-style, lowercasing) | what is lost or kept; why train and inference text must match | ? |
| TF-IDF bag-of-words + logistic regression (baseline) | sigmoid, cross-entropy, L2 and the role of C; why tf is sublinear | Ch. 4 / week ? |
| Mean-pooled GloVe | what pretraining on co-occurrence buys; why a mean is order-invariant | Ch. 5 / week ? |
| Feedforward network on pooled features | hidden layer, ReLU, dropout, backprop (my NumPy implementation) | Ch. 6 / week ? |
| Fine-tuned DistilBERT | self-attention, attention mask for padding, subword tokens, pretrain-then-fine-tune | Ch. 7 and 9 / week ? |
| Evaluation | precision/recall/F1, macro-F1, paired bootstrap | Ch. 4 / week ? |

State which components are **implemented by you** (tokenizer/normalizer, pooling, NumPy FFN, training loop, bootstrap,
analysis), **trained** (all classifiers), and **used unchanged** (GloVe vectors, DistilBERT weights/tokenizer, scikit-learn LR).

## 3. Implementation (rubric 3)
Pipeline diagram or list of scripts 01-05, split/leakage rules, where the test set is guarded, how predictions with ids are
saved, boundary-case policy (`src/sentproj/predict.py`) and the demo table (`results/demo_outputs.csv`).

## 4. Experiments (rubric 4)
* Table: `results/tables/main_results.csv` (accuracy, 95% CI, seed sd, macro-F1, P/R/F1, compute).
* Table: `results/tables/comparisons.csv` (C1-C4, difference in points with 95% CI). State the resampling unit
  (test sentence) and what the interval does **not** capture (hyperparameter-selection variance, dataset shift).
* Did H1 hold? Quote the pre-registered threshold and the `H1_met` column.
* Disclose differences: DistilBERT sees the same normalized text but subword-tokenizes it; GloVe/DistilBERT are pretrained on outside text.

## 5. Interpretation and diagnostics (rubric 5)
* H2: `results/tables/negation_gap.csv` and `subsets.csv`.
* H3: `results/tables/shuffle_diagnostic.csv`. Order-free models must show exactly 0 change (sanity check of the
  pooling assumption); explain what DistilBERT's drop does and does not show (order use vs. other effects).
* Tradeoffs: accuracy gain vs. fit time, prediction time, parameters (`compute.csv`).
* **Failure analysis:** inspect at least five examples from `results/failure_analysis.csv` (successes and failures).
  Group the errors by mechanism (negation, sarcasm/irony, mixed sentiment, out-of-vocabulary words, label noise) and tie
  each group to the representation that failed. Add your own notes in the `error_type_notes` column.
* If H1 failed: say so plainly and use H2/H3/failure analysis to explain why.

## 6. Limitations
Single dataset and domain; one pretrained transformer size; 3 seeds; dev set also used for early stopping of the FFN;
sarcasm cannot be detected automatically so it is judged by hand; SST labels are noisy near the neutral boundary.

## 7. Reproducibility and acknowledgments
Point to README commands, `results/run_metadata.json` (hardware, versions, model revision), `ACKNOWLEDGMENTS.md`.
