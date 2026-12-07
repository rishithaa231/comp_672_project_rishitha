# Sentiment classification: pooled embeddings vs. a fine-tuned transformer (SST-2)

**Question.** On sentence-level SST-2, how much accuracy does a fine-tuned DistilBERT gain over classifiers that use
*order-free pooled* representations (TF-IDF bag-of-words, mean-pooled GloVe), and is the gain concentrated on sentences
where word order matters (negation)? Success criteria were fixed **before** test evaluation in
[`docs/preregistration.md`](docs/preregistration.md).

| Model | Representation -> classifier | Controlled comparison |
|---|---|---|
| `tfidf_uni_lr` (baseline) | unigram TF-IDF -> logistic regression | |
| `tfidf_bi_lr` | unigram+bigram TF-IDF -> LR | C1: adds local word order |
| `glove_pool_lr` | mean-pooled GloVe-100d -> LR | C2: sparse BoW -> dense pretrained pooling |
| `glove_pool_ffn` | same pooled features -> 1-hidden-layer FFN (NumPy) | C3: linear -> nonlinear |
| `distilbert` | fine-tuned `distilbert-base-uncased` | C4 (primary): contextual pretrained encoder, diagnosed by H2 negation gap and H3 word-shuffle test |

## Layout
```
configs/default.yaml        all settings (seeds, grids, thresholds); local_synthetic_test.yaml is plumbing-only
docs/preregistration.md     question, hypotheses, success criteria, splits, negation rule, uncertainty method
docs/report_skeleton.md     report outline mapped to the rubric
src/sentproj/               text, data (test-split guard), features, ffn (NumPy), models, transformer, metrics, predict
scripts/01..05_*.py         prepare data -> tune on dev -> final eval -> analyze -> demo   (run_all.sh runs them in order)
tests/                      30+ tests: gradient check, bootstrap, order-invariance, boundary cases, synthetic end-to-end
notebooks/colab_run.ipynb   guided Colab runner (GPU recommended for DistilBERT only)
results/                    best_configs.json, predictions/ (with ids), tables/, figures/, summary.md, run_metadata.json
```

## Setup and run (Google Colab)
1. On your computer, zip the project folder so the archive is named `sst2-pooled-vs-transformer.zip`
   and contains one top-level folder `sst2-pooled-vs-transformer/` (with `src/`, `requirements.txt`, ...).
2. In Colab choose Runtime > Change runtime type > **T4 GPU** (only DistilBERT needs it).
3. Upload the zip in the Files panel (left sidebar) and wait for the upload to finish.
4. Open the Colab notebook and run the cells top to bottom. The first cell unzips the project, installs
   `requirements.txt`, adds `src` to the Python path and prints the GPU name; it should show a GPU, not NONE.
5. When the run finishes, run the last cell to download `results_bundle.zip` (figures, tables, predictions,
   run metadata) and unzip it into the repo root.

## Experimental protocol (summary)
* **Splits:** official sentence-level train 6,920 / dev 872 / test 1,821; ids `{split}-{row}`; hashes in `data/manifest.json`.
  Exact-duplicate sentences across splits are counted in the manifest. TF-IDF vocabulary and feature scalers are fit on train only.
* **Selection:** every hyperparameter, early-stopping decision, and the "best pooled model" use **dev only**. `02_tune_dev.py`
  cannot load test (`data.load_split` raises unless `allow_test=True`; a test checks the script never asks).
* **Seeds:** 13, 42, 2026 for stochastic models (FFN, DistilBERT). LR models are deterministic and run once.
* **Uncertainty:** paired bootstrap over test **sentences** (B = 10,000, 95% percentile), seeds averaged inside each resample;
  across-seed SD is reported separately. Neither captures hyperparameter-selection variance or dataset shift.
* **Metrics:** accuracy (primary), macro-F1, positive-class precision/recall/F1, confusion counts, negation-subset accuracy.
* **Diagnostics:** H2 negation gap (bootstrap CI of the difference in gains); H3 word-order shuffling (3 deterministic shuffles).
* **Failure analysis:** `results/failure_analysis.csv` samples 4 sentences from each agreement category between the best pooled
  model and DistilBERT; you fill the `error_type_notes` column.
* **Boundary cases:** `predict_safe` abstains on empty / non-string / all-unknown input and flags partly unknown or truncated input.

## Chapter mapping
See the table in [`docs/report_skeleton.md`](docs/report_skeleton.md) (chapter numbers follow the proposal; verify them and add
the week numbers from the syllabus; at least two weeks are required).

## Reproducibility record
`results/run_metadata.json` stores the config, seeds, hardware (CPU/GPU), exact package versions, git commit, dataset revision,
and the DistilBERT hub revision at run time. To pin it, copy that sha into `models.distilbert.revision` in the config.
Fine-tuned DistilBERT weights (seed 13) are saved to `results/artifacts/distilbert/` but git-ignored; retrain with
`python scripts/03_final_eval.py --models distilbert`. Small classic models in `results/artifacts/` are tracked.

## Data provenance and conditions
Stanford Sentiment Treebank (Socher et al., 2013), binary sentence-level version mirrored as `SetFit/sst2` on Hugging Face.
The dataset card states no license, so the CSVs are **not committed**; regenerate them with `scripts/01_prepare_data.py` and check
them with `--verify`. Use here is coursework only.

## Status
Code and tests were run locally on a synthetic stand-in dataset (plumbing only). Real results come from running the notebook;
nothing in `results/` is a reported result until you generate it. See [`ACKNOWLEDGMENTS.md`](ACKNOWLEDGMENTS.md).
