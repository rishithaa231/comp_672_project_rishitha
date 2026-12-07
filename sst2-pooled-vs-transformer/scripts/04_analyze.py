#!/usr/bin/env python
"""Tables, paired-bootstrap comparisons, subset and shuffle diagnostics, failure-analysis sheet, figures.

Reads results/predictions/*.csv (written by 03_final_eval.py); regenerates everything under
results/tables, results/figures, results/failure_analysis.csv and results/summary.md.
"""
import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "src"))

import matplotlib  # noqa: E402

matplotlib.use("Agg")
import matplotlib.pyplot as plt  # noqa: E402
import numpy as np  # noqa: E402
import pandas as pd  # noqa: E402

from sentproj.cli import make_ctx, make_parser  # noqa: E402
from sentproj.data import load_split, subsample  # noqa: E402
from sentproj.metrics import (binary_report, bootstrap_ci, bootstrap_subset_gap,  # noqa: E402
                              paired_bootstrap)
from sentproj.text import has_negation  # noqa: E402

# Validated with the dataviz skill's validate_palette.js (light mode, surface #ffffff).
INK, INK2, GRID, AXIS = "#191919", "#666666", "#e7e7e7", "#c2c2c2"
BLUE, ORANGE, GREEN, VIOLET = "#257de0", "#f47230", "#008a17", "#6a4ce2"


def style_axes(ax):
    for s in ("top", "right"):
        ax.spines[s].set_visible(False)
    for s in ("left", "bottom"):
        ax.spines[s].set_color(AXIS)
    ax.tick_params(colors=INK2, labelsize=9)
    ax.yaxis.grid(True, color=GRID, linewidth=0.8)
    ax.set_axisbelow(True)
    ax.xaxis.label.set_color(INK2)
    ax.yaxis.label.set_color(INK2)


def df_to_md(df: pd.DataFrame, floatfmt="{:.4f}") -> str:
    cols = list(df.columns)
    def fmt(v):
        if isinstance(v, (float, np.floating)):
            return "–" if np.isnan(v) else floatfmt.format(v)
        return "–" if v is None else str(v)
    lines = ["| " + " | ".join(cols) + " |", "|" + "|".join("---" for _ in cols) + "|"]
    lines += ["| " + " | ".join(fmt(v) for v in row) + " |" for row in df.itertuples(index=False)]
    return "\n".join(lines)


def pred_matrix(df, split, variant, ids):
    """(S, n) int8 matrix of predictions, rows = seeds, columns in the order of `ids`."""
    sub = df[(df["split"] == split) & df["variant"].isin([variant] if isinstance(variant, str) else variant)]
    rows = []
    for (v, s), g in sub.groupby(["variant", "seed"]):
        rows.append(g.set_index("id").loc[ids, "pred"].values.astype(np.int8))
    return np.stack(rows)


def main():
    args = make_parser(__doc__).parse_args()
    ctx = make_ctx(args)
    cfg, an = ctx.cfg, ctx.cfg["analysis"]
    n_boot, bseed, margin = an["n_boot"], an["bootstrap_seed"], an["success_margin_points"] / 100.0
    tables, figs = ctx.results_dir / "tables", ctx.results_dir / "figures"
    tables.mkdir(parents=True, exist_ok=True)
    figs.mkdir(parents=True, exist_ok=True)

    test = load_split("test", ctx.data_dir, allow_test=True)
    dev = load_split("dev", ctx.data_dir)
    if ctx.smoke:
        test, dev = subsample(test, cfg["smoke"]["n_test"]), subsample(dev, cfg["smoke"]["n_dev"])
    ids, y = list(test["id"]), test["label"].values.astype(np.int8)
    dev_ids, dev_y = list(dev["id"]), dev["label"].values.astype(np.int8)
    neg = test["text"].map(has_negation).values

    preds = {m: pd.read_csv(ctx.results_dir / "predictions" / f"{m}.csv") for m in ctx.models
             if (ctx.results_dir / "predictions" / f"{m}.csv").exists()}
    models = [m for m in ctx.models if m in preds]
    shuffle_variants = [v for v in next(iter(preds.values()))["variant"].unique() if v.startswith("shuffled")]
    P = {m: pred_matrix(preds[m], "test", "orig", ids) for m in models}
    PD = {m: pred_matrix(preds[m], "dev", "orig", dev_ids) for m in models}
    PSv = {m: {v: pred_matrix(preds[m], "test", v, ids) for v in shuffle_variants} for m in models}   # v -> (S, n)
    PS = {m: np.concatenate([PSv[m][v] for v in shuffle_variants]) for m in models}                 # (S*K, n)
    compute = pd.read_csv(ctx.results_dir / "compute.csv") if (ctx.results_dir / "compute.csv").exists() else None

    # ---- 1. main results ---------------------------------------------------------------------
    rows = []
    for m in models:
        ci = bootstrap_ci(y, P[m], "accuracy", n_boot, bseed)
        reps = [binary_report(y, p) for p in P[m]]
        accs = [r["accuracy"] for r in reps]
        row = {"model": m, "n_seeds": len(P[m]), "dev_acc": float(np.mean([(p == dev_y).mean() for p in PD[m]])),
               "test_acc": ci["value"], "acc_ci_low": ci["ci_low"], "acc_ci_high": ci["ci_high"],
               "acc_sd_over_seeds": float(np.std(accs, ddof=1)) if len(accs) > 1 else float("nan"),
               "macro_f1": float(np.mean([r["macro_f1"] for r in reps])),
               "precision_pos": float(np.mean([r["precision_pos"] for r in reps])),
               "recall_pos": float(np.mean([r["recall_pos"] for r in reps])),
               "f1_pos": float(np.mean([r["f1_pos"] for r in reps])),
               "tn": float(np.mean([r["tn"] for r in reps])), "fp": float(np.mean([r["fp"] for r in reps])),
               "fn": float(np.mean([r["fn"] for r in reps])), "tp": float(np.mean([r["tp"] for r in reps]))}
        if compute is not None and (compute["model"] == m).any():
            c = compute[compute["model"] == m]
            row.update({"fit_seconds_mean": c["fit_seconds"].mean(), "predict_test_seconds_mean": c["predict_test_seconds"].mean(),
                        "n_params": int(c["n_params"].iloc[0])})
        rows.append(row)
    main_df = pd.DataFrame(rows)
    main_df[["tn", "fp", "fn", "tp"]] = main_df[["tn", "fp", "fn", "tp"]].round(1)    # seed-averaged counts
    main_df.to_csv(tables / "main_results.csv", index=False)

    # ---- 2. paired comparisons ---------------------------------------------------------------
    cand = [m for m in an["pooled_candidates"] if m in models]
    best_pooled = max(cand, key=lambda m: main_df.set_index("model").loc[m, "dev_acc"]) if cand else None
    resolve = lambda m: best_pooled if m == "BEST_POOLED" else m  # noqa: E731
    comp_rows = []
    for c in an["comparisons"]:
        a, b = resolve(c["a"]), resolve(c["b"])
        if a not in models or b not in models:
            continue
        r = paired_bootstrap(y, P[a], P[b], "accuracy", n_boot, bseed)
        rf = paired_bootstrap(y, P[a], P[b], "macro_f1", n_boot, bseed)
        row = {"id": c["id"], "a": a, "b": b, "what_changes": c["desc"], "acc_a": r["a"], "acc_b": r["b"],
               "diff_points": 100 * r["diff"], "ci_low_points": 100 * r["ci_low"], "ci_high_points": 100 * r["ci_high"],
               "macro_f1_diff_points": 100 * rf["diff"], "macro_f1_ci_low": 100 * rf["ci_low"], "macro_f1_ci_high": 100 * rf["ci_high"]}
        if c.get("primary"):
            row["H1_met"] = bool(r["diff"] >= margin and r["ci_low"] > 0)
        comp_rows.append(row)
    comp_df = pd.DataFrame(comp_rows)
    comp_df.to_csv(tables / "comparisons.csv", index=False)

    # ---- 3. negation subset + H2 gap ---------------------------------------------------------
    sub_rows = []
    for m in models:
        for name, mask in (("negation", neg), ("no_negation", ~neg), ("all", np.ones_like(neg))):
            ci = bootstrap_ci(y, P[m], "accuracy", n_boot, bseed, mask=mask)
            sub_rows.append({"model": m, "subset": name, "n": ci["n"], "accuracy": ci["value"],
                             "ci_low": ci["ci_low"], "ci_high": ci["ci_high"]})
    sub_df = pd.DataFrame(sub_rows)
    sub_df.to_csv(tables / "subsets.csv", index=False)
    gap = None
    ng = an["negation_gap"]
    a, b = resolve(ng["a"]), resolve(ng["b"])
    if a in models and b in models and 0 < neg.sum() < len(neg):
        gap = {"a": a, "b": b, **bootstrap_subset_gap(y, P[a], P[b], neg, n_boot, bseed)}
        gap["H2_met"] = bool(gap["ci_low"] > 0)
        pd.DataFrame([gap]).to_csv(tables / "negation_gap.csv", index=False)

    # ---- 4. word-shuffle diagnostic (H3) -----------------------------------------------------
    sh_rows = []
    for m in models:
        r = paired_bootstrap(y, P[m], PS[m], "accuracy", n_boot, bseed)
        # share of test sentences whose predicted label changes under shuffling (same seed, each shuffle)
        changed = float(100 * np.mean([(PSv[m][v][s] != P[m][s]).mean()
                                       for v in shuffle_variants for s in range(len(P[m]))]))
        sh_rows.append({"model": m, "acc_original": r["a"], "acc_shuffled": r["b"], "change_points": 100 * r["diff"],
                        "ci_low_points": 100 * r["ci_low"], "ci_high_points": 100 * r["ci_high"],
                        "pct_predictions_changed": changed})
        if m == "distilbert":
            sh_rows[-1]["H3_met"] = bool(-r["diff"] >= margin and r["ci_high"] < 0)
    sh_df = pd.DataFrame(sh_rows)
    sh_df.to_csv(tables / "shuffle_diagnostic.csv", index=False)

    # ---- 5. failure-analysis sheet -----------------------------------------------------------
    fa_path = ctx.results_dir / "failure_analysis.csv"
    if best_pooled and "distilbert" in models:
        correct = {m: (P[m] == y).mean(0) >= 0.5 for m in (best_pooled, "distilbert")}   # majority over seeds
        cat = np.where(correct[best_pooled] & correct["distilbert"], "both_correct",
              np.where(~correct[best_pooled] & ~correct["distilbert"], "both_wrong",
              np.where(correct["distilbert"], "only_transformer_correct", "only_pooled_correct")))
        rng = np.random.default_rng(0)
        picked = []
        for c in ["both_correct", "both_wrong", "only_transformer_correct", "only_pooled_correct"]:
            idx = np.where(cat == c)[0]
            take = rng.choice(idx, size=min(an["failure_examples_per_category"], len(idx)), replace=False)
            picked += [(c, int(i)) for i in sorted(take)]
        fa = pd.DataFrame([{"id": ids[i], "category": c, "label": int(y[i]), "negation": bool(neg[i]),
                            "text": test["text"].iloc[i],
                            **{f"{m}_prob_pos": float(preds[m][(preds[m]["split"] == "test") & (preds[m]["variant"] == "orig")]
                                                       .set_index("id").loc[ids[i], "prob_pos"].mean()) for m in (best_pooled, "distilbert")},
                            "error_type_notes": ""} for c, i in picked])
        fa.to_csv(fa_path, index=False)
        cat_counts = pd.Series(cat).value_counts().rename_axis("category").reset_index(name="n")
        cat_counts.to_csv(tables / "agreement_categories.csv", index=False)

    # ---- 6. figures (matplotlib, light mode; palette validated with the dataviz validator) -----
    short = {m: m.replace("_", "\n", 1) for m in models}
    fig, ax = plt.subplots(figsize=(7.5, 3.6), dpi=150)
    x = np.arange(len(models))
    acc = main_df["test_acc"].values * 100
    err = np.vstack([acc - main_df["acc_ci_low"].values * 100, main_df["acc_ci_high"].values * 100 - acc])
    ax.bar(x, acc, width=0.55, color=BLUE, yerr=err, ecolor=INK2, capsize=3, error_kw={"linewidth": 1})
    ax.set_xticks(x, [short[m] for m in models])
    ax.set_ylabel("Test accuracy (%)")
    ax.set_ylim(0, 100)                                  # bars start at zero (no truncated baseline)
    ax.axhline(50, color=AXIS, linewidth=0.8, linestyle=(0, (4, 3)))
    ax.text(len(models) - 0.45, 51, "chance", color=INK2, fontsize=8, ha="right")
    ax.set_title("Test accuracy by model (95% paired-bootstrap interval over sentences)", loc="left", fontsize=10, color=INK)
    style_axes(ax)
    fig.tight_layout()
    fig.savefig(figs / "accuracy_by_model.png")
    plt.close(fig)

    def grouped(df, key_a, key_b, col_a, col_b, labels, colors, title, ylabel, fname):
        fig, ax = plt.subplots(figsize=(7.5, 3.8), dpi=150)
        w = 0.36
        ax.bar(x - w / 2 - 0.01, df[key_a].values * 100, width=w, color=colors[0], label=labels[0], edgecolor="white", linewidth=1)
        ax.bar(x + w / 2 + 0.01, df[key_b].values * 100, width=w, color=colors[1], label=labels[1], edgecolor="white", linewidth=1)
        ax.set_xticks(x, [short[m] for m in models])
        ax.set_ylabel(ylabel)
        ax.set_ylim(0, 100)                              # bars start at zero (no truncated baseline)
        ax.axhline(50, color=AXIS, linewidth=0.8, linestyle=(0, (4, 3)))
        ax.set_title(title, loc="left", fontsize=10, color=INK)
        leg = ax.legend(frameon=False, fontsize=9, loc="upper center", bbox_to_anchor=(0.5, -0.2), ncol=2)
        for t in leg.get_texts():
            t.set_color(INK2)
        style_axes(ax)
        fig.tight_layout()
        fig.savefig(figs / fname)
        plt.close(fig)

    grouped(sh_df.set_index("model").loc[models].reset_index(), "acc_original", "acc_shuffled", None, None,
            ["Original word order", "Words shuffled"], [BLUE, ORANGE],
            "Shuffling the words of each test sentence (order-free models should not move)", "Test accuracy (%)",
            "shuffle_diagnostic.png")
    piv = sub_df.pivot(index="model", columns="subset", values="accuracy").loc[models].reset_index()
    grouped(piv, "negation", "no_negation", None, None, ["Sentences with negation", "Sentences without negation"],
            [VIOLET, GREEN], "Accuracy on negation vs. non-negation test sentences", "Test accuracy (%)", "negation_subset.png")

    # ---- summary.md --------------------------------------------------------------------------
    parts = ["# Results summary (generated by scripts/04_analyze.py)\n",
             f"Smoke run: **{ctx.smoke}**. Resampling unit: test sentence; B = {n_boot}; seeds averaged inside each resample.\n",
             "## Main results (test)\n", df_to_md(main_df), "\n",
             "## Controlled comparisons (B minus A, accuracy points, paired bootstrap 95% CI)\n", df_to_md(comp_df) if len(comp_df) else "_none available_",
             "\n", "## Accuracy on negation vs. non-negation sentences\n", df_to_md(sub_df)]
    if gap:
        parts += ["\n## H2: is the gain larger on negation sentences?\n", df_to_md(pd.DataFrame([gap]))]
    parts += ["\n## H3: word-shuffle diagnostic\n", df_to_md(sh_df)]
    (ctx.results_dir / "summary.md").write_text("\n".join(parts) + "\n")
    print((ctx.results_dir / "summary.md").read_text())


if __name__ == "__main__":
    main()
