# Pre-registration: what counts as a finding (written before any test-set evaluation)

This file is committed **before** `scripts/03_final_eval.py` is ever run. If anything in it changes
afterwards, the change must be a separate commit and be disclosed in the report.

## 1. Problem and experimental question

**Application.** Triage short English movie-review sentences as positive or negative (a stand-in for
opinion mining on review text). Intended user: an analyst who wants a cheap, explainable classifier
and needs to know whether a heavier pretrained model is worth its cost.

**Input / output.** One English sentence (movie-review domain) -> binary label {negative=0, positive=1}.

**Single experimental question.**
> On sentence-level SST-2, how much accuracy does a fine-tuned pretrained transformer (DistilBERT)
> gain over classifiers built on *order-free pooled* representations (TF-IDF bag-of-words and
> mean-pooled GloVe, with linear and one-hidden-layer classifiers), and is the gain concentrated on
> sentences where word order matters (negation)?

## 2. Data, splits, leakage control

| Item | Decision |
|---|---|
| Source | `SetFit/sst2` on Hugging Face: Stanford Sentiment Treebank, binary, **sentence level** (Socher et al., 2013). Dataset card states no license; used for coursework only and **not redistributed** in this repo (download script + hashes instead). |
| Splits | Official: train 6,920 / dev 872 (HF `validation`) / test 1,821. No phrase-level training data is used, so phrases of a test sentence cannot appear in train. |
| Ids | `{split}-{row index in HF split order}` (e.g. `test-00042`); dataset revision and SHA-256 per split in `data/manifest.json`. |
| Duplicates | Exact normalized-text overlap across splits is counted and reported in the manifest and the report (not removed, to keep official splits). |
| Fit-on-train-only | TF-IDF vocabulary/IDF, feature scaler, and all model weights are fit on train only. |
| Dev use | All hyperparameters, early stopping, and "best pooled model" selection use dev only (`scripts/02_tune_dev.py` cannot load test: guarded in code). |
| Test use | Loaded only by `03_final_eval.py`, `04_analyze.py`, `05_demo_inference.py` (`allow_test=True`). |
| External knowledge | GloVe (Wikipedia + Gigaword) and DistilBERT (pretraining corpus) are pretrained on outside text and are used as provided. |

## 3. Models (what is implemented vs reused)

| Id | Description | Mine / reused |
|---|---|---|
| `tfidf_uni_lr` | **Baseline.** Unigram TF-IDF (sublinear tf) + logistic regression | scikit-learn LR; my tokenizer |
| `tfidf_bi_lr` | Unigram+bigram TF-IDF + LR (adds *local* order) | scikit-learn; my tokenizer |
| `glove_pool_lr` | Mean-pooled frozen GloVe-100d + standardization + LR | GloVe unchanged; my pooling |
| `glove_pool_ffn` | Same pooled features -> 1 hidden layer (ReLU, dropout) -> sigmoid | **FFN + Adam + backprop written from scratch in NumPy**, gradient-checked in tests |
| `distilbert` | `distilbert-base-uncased` fine-tuned end to end | Hugging Face weights/tokenizer; my training loop |

## 4. Metrics and uncertainty

* **Primary metric:** accuracy on the test set (classes are near balanced). Secondary: macro-F1,
  precision / recall / F1 of the positive class, confusion matrices, accuracy on the negation subset.
* **Negation subset (fixed now):** a sentence is "negation" if, after tokenization, it contains any of
  `no, not, never, none, nothing, nobody, nowhere, neither, nor, cannot, hardly, barely, scarcely`
  or any token ending in `n't`.
* **Uncertainty:** paired bootstrap over **test sentences** (the resampling unit), B = 10,000,
  percentile 95% interval. For models trained with several seeds, each resample averages the metric over
  seeds. This captures test-sample variability only. Training variability is reported separately as the
  across-seed standard deviation (3 seeds: 13, 42, 2026) for stochastic models. Neither captures
  dataset shift or the variance of hyperparameter selection.

## 5. Hypotheses and success criteria (decided before looking at test results)

* **H1 (primary success criterion).** DistilBERT's seed-averaged test accuracy exceeds that of the
  *best pooled-embedding model* (the better of `glove_pool_lr` / `glove_pool_ffn` by **dev** accuracy)
  by **>= 3.0 accuracy points**, and the paired-bootstrap 95% interval of the difference excludes 0.
* **H2 (localization).** The gain in H1 is larger on negation sentences than on non-negation sentences:
  the bootstrap 95% interval of (gain on negation) - (gain on non-negation) excludes 0 and is positive.
* **H3 (order diagnostic).** Randomly shuffling the words of each test sentence (3 fixed shuffles) leaves
  order-free models exactly unchanged (a sanity check of the pooling assumption) and lowers DistilBERT's
  accuracy by >= 3 points with an interval excluding 0.
* **Negative or mixed outcomes are reportable.** If H1 fails, the report must say so and use the
  diagnostics (H2, H3, failure analysis) to explain why.

## 6. Controlled comparisons (each changes one named factor)

| Id | A -> B | Factor isolated |
|---|---|---|
| C1 | `tfidf_uni_lr` -> `tfidf_bi_lr` | local word order (bigrams), same classifier |
| C2 | `tfidf_uni_lr` -> `glove_pool_lr` | sparse BoW -> dense pretrained pooled embedding, same classifier family |
| C3 | `glove_pool_lr` -> `glove_pool_ffn` | linear -> nonlinear classifier, identical features |
| C4 (primary) | best pooled -> `distilbert` | contextual pretrained encoder. **Several factors change together** (pretraining scale, subword tokens, context, fine-tuning every weight), so H2 and H3 act as the diagnostic that localizes the order/context component. It cannot separate it from pretraining scale. |

## 7. Scope and budget

Target environment: free Google Colab. The classical models and the NumPy FFN need only a CPU and finish
in minutes. DistilBERT x 3 seeds is intended for a Colab GPU; measured runtimes and hardware are written
to `results/run_metadata.json` and `results/tables/main_results.csv` (replace any estimate here with
those values in the report).

## 8. Boundary cases the inference path must handle

Empty or whitespace-only text, non-string input, all-unknown tokens (e.g. emoji only), mostly-unknown
tokens, very long input. Policy: abstain (label `None`) for empty / non-string / no known tokens; flag
and still predict for partly unknown or truncated input. See `src/sentproj/predict.py`.
