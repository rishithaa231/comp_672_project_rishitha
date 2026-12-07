"""Fine-tuned pretrained transformer classifier (Chapters 7 and 9 in the proposal's numbering).

Plain PyTorch loop (no Trainer) so behavior does not depend on Hugging Face Trainer argument names.
Padding uses the attention mask, so padded positions never influence the representation. torch and
transformers are imported lazily so the rest of the package works without them.
"""
from __future__ import annotations

import json
from pathlib import Path

import numpy as np

from .text import normalize
from .utils import set_seed


class TransformerModel:
    kind = "transformer"

    def __init__(self, hf_name="distilbert-base-uncased", revision=None, lr=5e-5, epochs=3, batch_size=32,
                 max_length=128, warmup_ratio=0.1, weight_decay=0.01, fp16=False, seed=0):
        self.hf_name, self.revision, self.lr, self.epochs = hf_name, revision, lr, epochs
        self.batch_size, self.max_length, self.warmup_ratio = batch_size, max_length, warmup_ratio
        self.weight_decay, self.fp16, self.seed = weight_decay, fp16, seed
        self.history: list = []
        self.model = self.tok = None

    # ---- helpers ------------------------------------------------------------------------------
    @staticmethod
    def _device():
        import torch

        return torch.device("cuda" if torch.cuda.is_available() else "cpu")

    def _encode(self, texts):
        # Same PTB-style normalization the other models see (matches the SST/GLUE text style).
        clean = [normalize(t) if isinstance(t, str) else "" for t in texts]
        enc = self.tok(clean, truncation=True, max_length=self.max_length)
        return enc["input_ids"], enc["attention_mask"]

    def _batch(self, ids, masks, rows):
        import torch

        padded = self.tok.pad([{"input_ids": ids[i], "attention_mask": masks[i]} for i in rows],
                              return_tensors="pt")
        dev = self._device()
        return padded["input_ids"].to(dev), padded["attention_mask"].to(dev)

    # ---- training -----------------------------------------------------------------------------
    def fit(self, texts, y, dev_texts=None, dev_y=None):
        import torch
        from transformers import AutoModelForSequenceClassification, AutoTokenizer, get_linear_schedule_with_warmup

        set_seed(self.seed)
        dev = self._device()
        self.tok = AutoTokenizer.from_pretrained(self.hf_name, revision=self.revision)
        self.model = AutoModelForSequenceClassification.from_pretrained(
            self.hf_name, revision=self.revision, num_labels=2).to(dev)
        ids, masks = self._encode(texts)
        y_t = torch.tensor(np.asarray(y), dtype=torch.long)
        n = len(ids)
        steps = self.epochs * ((n + self.batch_size - 1) // self.batch_size)
        no_decay = ("bias", "LayerNorm.weight")
        groups = [
            {"params": [p for k, p in self.model.named_parameters() if not any(s in k for s in no_decay)],
             "weight_decay": self.weight_decay},
            {"params": [p for k, p in self.model.named_parameters() if any(s in k for s in no_decay)],
             "weight_decay": 0.0},
        ]
        opt = torch.optim.AdamW(groups, lr=self.lr)
        sched = get_linear_schedule_with_warmup(opt, int(self.warmup_ratio * steps), steps)
        use_amp = bool(self.fp16 and dev.type == "cuda")
        scaler = torch.amp.GradScaler("cuda", enabled=use_amp)
        gen = torch.Generator().manual_seed(self.seed)
        self.history = []
        for epoch in range(self.epochs):
            self.model.train()
            perm = torch.randperm(n, generator=gen).tolist()
            total = 0.0
            for s in range(0, n, self.batch_size):
                rows = perm[s:s + self.batch_size]
                inp, att = self._batch(ids, masks, rows)
                labels = y_t[rows].to(dev)
                opt.zero_grad(set_to_none=True)
                with torch.autocast(device_type=dev.type, dtype=torch.float16, enabled=use_amp):
                    loss = self.model(input_ids=inp, attention_mask=att, labels=labels).loss
                scaler.scale(loss).backward()
                scaler.unscale_(opt)
                torch.nn.utils.clip_grad_norm_(self.model.parameters(), 1.0)
                scaler.step(opt)
                scaler.update()
                sched.step()
                total += float(loss.item()) * len(rows)
            rec = {"epoch": epoch + 1, "train_loss": total / n}
            if dev_texts is not None:
                p = self.predict_proba(dev_texts)
                rec["dev_acc"] = float(((p >= 0.5) == np.asarray(dev_y)).mean())
            self.history.append(rec)
        return self                      # last-epoch weights are kept (no checkpoint picking on test)

    # ---- inference ----------------------------------------------------------------------------
    def predict_proba(self, texts, batch_size=128):
        import torch

        self.model.eval()
        ids, masks = self._encode(texts)
        order = sorted(range(len(ids)), key=lambda i: len(ids[i]))      # length-sorted batches = less padding
        out = np.zeros(len(ids))
        with torch.no_grad():
            for s in range(0, len(order), batch_size):
                rows = order[s:s + batch_size]
                inp, att = self._batch(ids, masks, rows)
                probs = torch.softmax(self.model(input_ids=inp, attention_mask=att).logits.float(), dim=-1)[:, 1]
                out[rows] = probs.cpu().numpy()
        return out

    def known_fraction(self, texts):
        """Share of word pieces that are not [UNK] (0.0 if the text has no tokens)."""
        unk = self.tok.unk_token_id
        res = []
        for t in texts:
            piece_ids = self.tok(normalize(t) if isinstance(t, str) else "", add_special_tokens=False)["input_ids"]
            res.append(1.0 - sum(i == unk for i in piece_ids) / len(piece_ids) if piece_ids else 0.0)
        return np.array(res)

    def n_params(self):
        return int(sum(p.numel() for p in self.model.parameters()))

    # ---- persistence --------------------------------------------------------------------------
    def save(self, path):
        path = Path(path)
        path.mkdir(parents=True, exist_ok=True)
        self.model.save_pretrained(path)
        self.tok.save_pretrained(path)
        meta = {k: getattr(self, k) for k in ("hf_name", "revision", "lr", "epochs", "batch_size", "max_length",
                                              "warmup_ratio", "weight_decay", "fp16", "seed")}
        (path / "sentproj_meta.json").write_text(json.dumps(meta, indent=2))

    @classmethod
    def load(cls, path):
        from transformers import AutoModelForSequenceClassification, AutoTokenizer

        path = Path(path)
        meta = json.loads((path / "sentproj_meta.json").read_text())
        m = cls(**meta)
        m.tok = AutoTokenizer.from_pretrained(path)
        m.model = AutoModelForSequenceClassification.from_pretrained(path).to(cls._device())
        return m
