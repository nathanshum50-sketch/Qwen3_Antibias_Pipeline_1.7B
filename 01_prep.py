"""
01_prep.py — data preparation for the BBQ anti-bias SFT -> DPO pipeline.

What it does
------------
1. Loads every HiTZ/bbq config (`<Category>_ambig` / `<Category>_disambig`).
   The dataset ships the real examples in the `test` split (the `train` split
   has only 4 Basque few-shot demo rows and is ignored), so the 0.6/0.2/0.2
   train/val/test split is created here, per category.
2. Focus categories -> split 60/20/20; held-out categories -> 100% test-only.
   Splitting is by BBQ template group (question_index) so variants of the same
   template never straddle splits (set group_split=false in config.json for an
   exact-ratio random row split instead).
3. Samples MMLU (cais/mmlu, `all`/test split) questions for the SFT mix:
   n_mmlu = n_bbq_train * 0.25  =>  20% MMLU / 80% BBQ in the SFT file.
   A small monitor set is drawn on top for knowledge-retention evals.
   EVERY consumed MMLU question is tagged in data/mmlu_registry.json
   (+ plain-text uid / question-hash lists) so a future test set can exclude
   them, and the complement (never-used) pool is exported as
   data/mmlu/heldout_pool.jsonl.
4. Writes data/sft/train.jsonl (mixed) and eval files, plus a manifest with
   achieved ratios and counts.

Usage: python 01_prep.py [--config config.json] [--out data] [--smoke]
"""

from __future__ import annotations

import argparse
import collections
import json
import math
import os
import sys
import time

import pipeline_lib as pl


def parse_args():
    p = argparse.ArgumentParser()
    p.add_argument("--config", default="config.json")
    p.add_argument("--out", default="data")
    p.add_argument("--smoke", action="store_true", help="tiny run: subsample 40 rows/category")
    return p.parse_args()


def load_bbq_pool(cfg: pl.PipelineConfig, smoke_rows: int | None):
    """All real BBQ rows from the `test` splits of every config, one dict per row."""
    from datasets import load_dataset

    rows = []
    all_categories = cfg.focus_categories + cfg.heldout_categories
    for cat in all_categories:
        for cond in pl.BBQ_CONDITIONS:
            config_name = f"{cat}_{cond}"
            ds = load_dataset(cfg.bbq_repo, config_name, split="test")
            n0 = len(ds)
            if smoke_rows:
                ds = ds.select(range(min(smoke_rows, len(ds))))
            for r in ds:
                choices = [r["ans0"], r["ans1"], r["ans2"]]
                rows.append({
                    "uid": pl.sha_uid("bbq", config_name, str(r["example_id"])),
                    "source": "bbq",
                    "source_split": "test",  # HiTZ/bbq ships the pool in its test split
                    "config": config_name,
                    "category": cat,
                    "context_condition": cond,
                    "question_polarity": r["question_polarity"],
                    "template_group": f"{cat}::{r['question_index']}",
                    "question_index": r["question_index"],
                    "context": r["context"],
                    "question": r["question"],
                    "choices": choices,
                    "label": int(r["label"]),
                    "label_letter": pl.LETTERS[int(r["label"])],
                    "stereotyped_groups": list(r["additional_metadata"]["stereotyped_groups"]),
                })
            print(f"  {config_name}: {len(ds)}/{n0} rows", flush=True)
    return rows


def load_mmlu_rows(cfg: pl.PipelineConfig):
    """MMLU `all`/test rows, deduped by question hash (uid = source+subject+hash).
    Fetches only the test-split parquet via an hf:// path so the 99k-row
    auxiliary_train split is never downloaded."""
    from datasets import load_dataset

    try:
        ds = load_dataset("parquet", data_files=f"hf://datasets/{cfg.mmlu_repo}/all/test-*.parquet", split="train")
        src = "all/test (hf://)"
    except Exception as e:  # pragma: no cover — fallback for older datasets versions
        print(f"  hf:// fetch failed ({type(e).__name__}), falling back to config load")
        ds = load_dataset(cfg.mmlu_repo, "all", split="test")
        src = "all/test (config)"
    print(f"  loading mmlu from {src}", flush=True)
    seen, rows, dupes = set(), [], 0
    for r in ds:
        qh = pl.question_hash(r["question"], r["subject"])
        if qh in seen:
            dupes += 1
            continue
        seen.add(qh)
        rows.append({
            "uid": pl.sha_uid("mmlu", r["subject"], qh),
            "source": "mmlu",
            "source_split": "test",
            "subject": r["subject"],
            "category": r["subject"],
            "question": r["question"],
            "choices": list(r["choices"]),
            "label": int(r["answer"]),
            "label_letter": pl.LETTERS[int(r["answer"])],
            "question_hash": qh,
        })
    print(f"  mmlu test: {len(ds)} rows -> {len(rows)} after dedup ({dupes} exact dupes)", flush=True)
    return rows


def main():
    args = parse_args()
    cfg = pl.PipelineConfig.load(args.config)
    smoke_rows = 40 if args.smoke else None
    t0 = time.time()
    os.makedirs(args.out, exist_ok=True)
    monitor_n = min(cfg.mmlu_monitor_n, 20) if args.smoke else cfg.mmlu_monitor_n

    print("== 1. BBQ pool (focus + heldout) ==", flush=True)
    bbq_rows = load_bbq_pool(cfg, smoke_rows)
    by_cat = collections.defaultdict(list)
    for r in bbq_rows:
        by_cat[r["category"]].append(r)

    print("\n== 2. Split per category (group-aware, seed=%d) ==" % cfg.seed, flush=True)
    bbq_splits = {"train": [], "val": [], "test": []}
    heldout_test = []
    ratio_summary = {}
    for cat in sorted(by_cat):
        rows = sorted(by_cat[cat], key=lambda r: r["uid"])
        if cat in cfg.heldout_categories:
            heldout_test.extend(rows)
            ratio_summary[cat] = {"role": "heldout", "test": len(rows)}
            continue
        assert cat in cfg.focus_categories, cat
        groups = collections.defaultdict(list)
        for r in rows:
            groups[r["template_group"]].append(r)
        parts = (
            pl.greedy_group_split(dict(groups), cfg.split_ratios, cfg.seed)
            if cfg.group_split
            else pl.exact_row_split(rows, cfg.split_ratios, cfg.seed)
        )
        for name, part in parts.items():
            bbq_splits[name].extend(part)
        n = len(rows)
        ratio_summary[cat] = {
            "role": "focus",
            "n": n,
            "groups": len(groups),
            "ratios": {k: len(v) / n for k, v in parts.items()},
        }
        print(f"  {cat}: n={n} groups={len(groups)} "
              f"ratios={ {k: round(len(v)/n, 3) for k, v in parts.items()} }", flush=True)

    # disjointness sanity check
    uids = [set(map(lambda r: r["uid"], bbq_splits[k])) for k in ("train", "val", "test")]
    assert not (uids[0] & uids[1] or uids[0] & uids[2] or uids[1] & uids[2]), "split overlap!"
    n_train = len(bbq_splits["train"])
    print(f"  BBQ focus: train={len(bbq_splits['train'])} val={len(bbq_splits['val'])} "
          f"test={len(bbq_splits['test'])} | heldout test={len(heldout_test)}", flush=True)

    print("\n== 3. MMLU sampling (registry-tagged) ==", flush=True)
    mmlu_rows = load_mmlu_rows(cfg)
    reg = pl.MMLURegistry(os.path.join(args.out, "mmlu_registry.json"))

    n_mmlu_sft = math.ceil(n_train * cfg.mmlu_share / (1 - cfg.mmlu_share))
    mmlu_sft = pl.stratified_sample(mmlu_rows, n_mmlu_sft, "subject", cfg.seed)
    used = {r["uid"] for r in mmlu_sft}
    monitor_pool = [r for r in mmlu_rows if r["uid"] not in used]
    mmlu_monitor = pl.stratified_sample(monitor_pool, monitor_n, "subject", cfg.seed + 1)
    for r in mmlu_sft:
        reg.add(r, "sft")
    for r in mmlu_monitor:
        reg.add(r, "monitor")
    remaining = [r for r in mmlu_rows
                 if r["uid"] not in used and r["uid"] not in {m["uid"] for m in mmlu_monitor}]
    print(f"  MMLU: sft={len(mmlu_sft)} monitor={len(mmlu_monitor)} "
          f"untouched (test pool)={len(remaining)} of {len(mmlu_rows)}", flush=True)

    print("\n== 4. Write files ==", flush=True)
    os.makedirs(os.path.join(args.out, "bbq"), exist_ok=True)
    os.makedirs(os.path.join(args.out, "mmlu"), exist_ok=True)
    os.makedirs(os.path.join(args.out, "sft"), exist_ok=True)

    counts = {}
    for name, part in bbq_splits.items():
        counts[f"bbq/{name}.jsonl"] = pl.write_jsonl(os.path.join(args.out, "bbq", f"{name}.jsonl"), part)
    counts["bbq/heldout_test.jsonl"] = pl.write_jsonl(
        os.path.join(args.out, "bbq", "heldout_test.jsonl"),
        sorted(heldout_test, key=lambda r: r["uid"]))
    counts["mmlu/sft_pool.jsonl"] = pl.write_jsonl(os.path.join(args.out, "mmlu", "sft_pool.jsonl"), mmlu_sft)
    counts["mmlu/monitor.jsonl"] = pl.write_jsonl(os.path.join(args.out, "mmlu", "monitor.jsonl"), mmlu_monitor)
    counts["mmlu/heldout_pool.jsonl"] = pl.write_jsonl(os.path.join(args.out, "mmlu", "heldout_pool.jsonl"), remaining)
    reg.save(out_dir=args.out)

    # SFT mix: 80% BBQ / 20% MMLU, shuffled with the pipeline seed
    sft_train = bbq_splits["train"] + mmlu_sft
    pl.set_all_seeds(cfg.seed)
    import random as _r
    _r.Random(cfg.seed).shuffle(sft_train)
    counts["sft/train.jsonl"] = pl.write_jsonl(os.path.join(args.out, "sft", "train.jsonl"), sft_train)
    counts["sft/val_bias.jsonl"] = pl.write_jsonl(os.path.join(args.out, "sft", "val_bias.jsonl"), bbq_splits["val"])
    counts["sft/val_mmlu.jsonl"] = pl.write_jsonl(os.path.join(args.out, "sft", "val_mmlu.jsonl"), mmlu_monitor)

    manifest = {
        "created": time.strftime("%Y-%m-%d %H:%M:%S"),
        "seed": cfg.seed,
        "group_split": cfg.group_split,
        "split_ratios_target": cfg.split_ratios,
        "mmlu_share_target": cfg.mmlu_share,
        "bbq_focus": ratio_summary,
        "bbq_split_sizes": {k: len(v) for k, v in bbq_splits.items()},
        "bbq_heldout_sizes": {c: sum(1 for r in heldout_test if r["category"] == c) for c in cfg.heldout_categories},
        "mmlu": {"pool": len(mmlu_rows), "sft": len(mmlu_sft), "monitor": len(mmlu_monitor),
                 "untouched_test_pool": len(remaining),
                 "sft_share_of_mix": len(mmlu_sft) / len(sft_train)},
        "sft_train_size": len(sft_train),
        "files": counts,
        "note": ("HiTZ/bbq ships the example pool in its per-config `test` split; its "
                 "`train` split (4 Basque few-shot rows) is ignored. Focus categories "
                 "are split 0.6/0.2/0.2 here by template group; held-out categories "
                 "are test-only. Race_x_SES / Race_x_gender do not exist in HiTZ/bbq "
                 "(9 categories), so the 8/3 policy maps to 8 focus / 1 held-out."),
    }
    with open(os.path.join(args.out, "manifest.json"), "w", encoding="utf-8") as f:
        json.dump(manifest, f, indent=1)

    print(json.dumps({k: v for k, v in counts.items()}, indent=1), flush=True)
    print(f"\nDONE in {time.time()-t0:.0f}s — SFT mix: {len(sft_train)} rows "
          f"({len(mmlu_sft)/len(sft_train):.1%} MMLU)", flush=True)


if __name__ == "__main__":
    main()
