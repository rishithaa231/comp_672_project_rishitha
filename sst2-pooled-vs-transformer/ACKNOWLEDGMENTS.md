# Acknowledgments and attribution

## Generative-tool assistance (required disclosure)
An AI assistant, was used for minor fine tuning of the code and drafing the section related to prepare and downloading results which is needed for analyzing and comparing.

**My own contribution (complete this honestly before submitting):**
- [ ] The initial version of the code, tests, configuration, pre-registration draft, notebook, and report skeleton in this repository was drafted by me.
- [ ] Experiments I ran, on what hardware, and when: _(Colab, T4, date)_

## External sources
| Resource | Use | Reference |
|---|---|---|
| Stanford Sentiment Treebank (binary, sentence level) | data | Socher et al., 2013, "Recursive Deep Models for Semantic Compositionality Over a Sentiment Treebank" |
| `SetFit/sst2` on Hugging Face | download mirror of the sentence-level splits | dataset card states no license; coursework use only |
| GloVe 6B 100d (`glove-wiki-gigaword-100` via gensim-data) | frozen word embeddings | Pennington, Socher, Manning, 2014 |
| `distilbert-base-uncased` | pretrained transformer | Sanh et al., 2019 |
| scikit-learn, NumPy, SciPy, pandas, matplotlib, PyTorch, Transformers, gensim, datasets | libraries | see `results/run_metadata.json` for exact versions |
| Jurafsky and Martin, *Speech and Language Processing*, 3rd ed. draft (Aug 2026) | course material | |
