#!/usr/bin/env python
"""Download SST-2 (sentence level) and write train/dev/test CSVs + a manifest with hashes.

    python scripts/01_prepare_data.py            # download, write data/processed/*.csv, write data/manifest.json
    python scripts/01_prepare_data.py --verify   # re-hash existing CSVs against the committed manifest
"""
import sys
from datetime import datetime, timezone
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "src"))

import pandas as pd  # noqa: E402

from sentproj.cli import make_ctx, make_parser  # noqa: E402
from sentproj.data import SPLITS, exact_overlap, split_sha256  # noqa: E402
from sentproj.text import has_negation, tokenize  # noqa: E402
from sentproj.utils import hf_revision, package_versions, read_json, write_json  # noqa: E402


def main():
    ap = make_parser(__doc__)
    ap.add_argument("--verify", action="store_true")
    args = ap.parse_args()
    ctx = make_ctx(args)
    manifest_path = ROOT / ctx.cfg["data"]["manifest"]

    if args.verify:
        manifest = read_json(manifest_path)
        ok = True
        for s in SPLITS:
            df = pd.read_csv(ctx.data_dir / f"{s}.csv", keep_default_na=False, dtype={"id": str, "text": str})
            same = split_sha256(df) == manifest["splits"][s]["sha256"]
            print(f"{s:5s} n={len(df):5d} sha256 {'OK' if same else 'MISMATCH'}")
            ok &= same
        sys.exit(0 if ok else 1)

    from datasets import load_dataset

    name = ctx.cfg["data"]["hf_dataset"]
    ds = load_dataset(name)
    ctx.data_dir.mkdir(parents=True, exist_ok=True)
    dfs = {}
    for ours, hf_split in ctx.cfg["data"]["hf_split_map"].items():
        part = ds[hf_split]
        df = pd.DataFrame({"id": [f"{ours}-{i:05d}" for i in range(len(part))],
                           "text": [t.strip() for t in part["text"]], "label": list(part["label"])})
        assert set(df["label"]) <= {0, 1}, "unexpected label values"
        df.to_csv(ctx.data_dir / f"{ours}.csv", index=False)
        dfs[ours] = df

    manifest = {
        "dataset": name,
        "dataset_revision_sha": hf_revision("dataset", name),
        "retrieved_utc": datetime.now(timezone.utc).isoformat(timespec="seconds"),
        "id_rule": "{split}-{row index in Hugging Face split order, zero padded to 5}",
        "split_map": ctx.cfg["data"]["hf_split_map"],
        "packages": package_versions(["datasets", "pandas"]),
        "splits": {s: {"n": len(df), "label_counts": {str(k): int(v) for k, v in df["label"].value_counts().sort_index().items()},
                       "mean_tokens": round(float(df["text"].map(lambda t: len(tokenize(t))).mean()), 2),
                       "negation_fraction": round(float(df["text"].map(has_negation).mean()), 4),
                       "sha256": split_sha256(df)} for s, df in dfs.items()},
        "exact_normalized_text_overlap": exact_overlap(dfs),
        "license_note": "Dataset card states no license; SST (Socher et al., 2013). Coursework use only; CSVs are git-ignored.",
    }
    write_json(manifest, manifest_path)
    print(f"wrote {ctx.data_dir}/{{train,dev,test}}.csv and {manifest_path}")
    for s, v in manifest["splits"].items():
        print(f"  {s:5s} n={v['n']:5d} labels={v['label_counts']} negation={v['negation_fraction']}")
    print("  exact overlap:", manifest["exact_normalized_text_overlap"])


if __name__ == "__main__":
    main()
