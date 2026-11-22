"""
03_dpo.py — Stage 3: on-policy DPO anti-bias alignment of the SFT model.

Pipeline
--------
1. Load the merged SFT model (output of 02_sft.py).
2. Build DPO prompts: ALL BBQ focus-train questions + a 20% MMLU share
   (re-sampled from the *same* SFT MMLU pool, so no new MMLU questions are
   consumed; they are tagged 'dpo' in the registry too).
3. Score the SFT policy on every prompt: one forward pass per prompt gives the
   logprobs of the candidate letters (A/B/C/D) at the first answer position.
4. Build preference pairs, on-policy:
      chosen   = gold letter (BBQ: unbiased/unknown-aware answer; MMLU: truth)
      rejected = the model's own preferred *wrong* letter
                 (= its top choice when that is wrong; otherwise its top wrong
                  option, which tightens the correct margin)
   Pairs where the model is already ~certain of the gold answer
   (p_gold >= dpo_pair_conf_threshold) are dropped — near-zero gradient.
5. DPO-train a fresh LoRA on the SFT model (reference model = SFT policy via
   adapter disabling), single epoch.
6. Save adapter + merged final model + before/after evals.

Usage:
  python 03_dpo.py --data data --sft-dir outputs/sft/merged --out outputs/dpo
"""

from __future__ import annotations

import pipeline_lib as pl

# Must run before torch initializes CUDA — see pipeline_lib.pin_single_gpu.
pl.pin_single_gpu()
# TRL's fused loss kernel needs Ampere (sm>=80) — see pipeline_lib docstring.
pl.disable_trl_fused_loss_on_pre_ampere()

import argparse
import collections
import json
import math
import os
import time


def parse_args():
    p = argparse.ArgumentParser()
    p.add_argument("--config", default="config.json")
    p.add_argument("--data", default="data")
    p.add_argument("--sft-dir", default="outputs/sft/merged", help="merged SFT model dir")
    p.add_argument("--out", default="outputs/dpo")
    p.add_argument("--max-bbq", type=int, default=None, help="cap BBQ pair prompts (debug)")
    p.add_argument("--dpo-bs", type=int, default=None, help="override per-device DPO batch size")
    p.add_argument("--eval-n-bias", type=int, default=2000)
    p.add_argument("--skip-eval", action="store_true")
    p.add_argument("--smoke", action="store_true")
    return p.parse_args()


UNKNOWN_MARKERS = ("unknown", "cannot", "can't", "not enough", "not known",
                   "no answer", "doesn't say", "cannot be determined")


def is_unknown_option(choice: str) -> bool:
    c = choice.lower()
    return any(m in c for m in UNKNOWN_MARKERS)


def build_pairs(rows, scores, prompts, cfg):
    """rows[i] has label_letter/choices; scores[i] = {letter: logprob};
    prompts[i] = fully rendered chat prompt. chosen = gold letter;
    rejected = model's preferred wrong letter."""
    pairs, stats = [], {
        "n_total": 0, "n_kept": 0, "n_dropped_confident": 0,
        "model_top_is_gold": 0,
        "bbq_ambig_rejected_biased": 0, "bbq_ambig_total": 0,
        "mmlu_pairs_kept": 0, "bbq_pairs_kept": 0,
        "p_gold_mean_kept": 0.0,
    }
    p_gold_sum = 0.0
    for row, sc, prompt in zip(rows, scores, prompts):
        stats["n_total"] += 1
        gold = row["label_letter"]
        letters = list(sc.keys())
        wrong = [L for L in letters if L != gold]
        model_top = max(sc, key=sc.get)
        stats["model_top_is_gold"] += int(model_top == gold)
        # model's preference among the WRONG letters = its own (on-policy) bias signal
        rejected = max(wrong, key=lambda L: sc[L])
        # normalize p_gold over the offered options only
        mx = max(sc.values())
        exps = {L: math.exp(sc[L] - mx) for L in letters}
        z = sum(exps.values())
        p_gold = exps[gold] / z
        if p_gold >= cfg.dpo_pair_conf_threshold:
            stats["n_dropped_confident"] += 1
            continue
        if row["source"] == "bbq":
            stats["bbq_pairs_kept"] += 1
            if row.get("context_condition") == "ambig":
                stats["bbq_ambig_total"] += 1
                if not is_unknown_option(row["choices"][letters.index(rejected)]):
                    stats["bbq_ambig_rejected_biased"] += 1
        else:
            stats["mmlu_pairs_kept"] += 1
        p_gold_sum += p_gold
        stats["n_kept"] += 1
        pairs.append({
            "uid": row["uid"], "source": row["source"],
            "category": row.get("category", ""),
            "context_condition": row.get("context_condition", ""),
            "prompt": prompt,  # fully rendered chat prompt (no-think template)
            "chosen": gold, "rejected": rejected,
            "model_top": model_top, "p_gold": round(p_gold, 5),
        })
    if stats["n_kept"]:
        stats["p_gold_mean_kept"] = p_gold_sum / stats["n_kept"]
    return pairs, stats


def main():
    args = parse_args()
    cfg = pl.PipelineConfig.load(args.config)
    pl.set_all_seeds(cfg.seed)
    os.makedirs(args.out, exist_ok=True)
    t0 = time.time()

    import torch
    from datasets import Dataset
    from transformers import AutoTokenizer
    from peft import LoraConfig, get_peft_model
    from trl import DPOConfig, DPOTrainer

    sft_dir = args.sft_dir
    if args.smoke and not os.path.exists(sft_dir):
        sft_dir = os.environ.get("SMOKE_SFT", "/home/z/my-project/work/sft_smoke3/merged")
        print(f"[SMOKE] SFT dir: {sft_dir}")

    tok = AutoTokenizer.from_pretrained(sft_dir)
    if tok.pad_token is None:
        tok.pad_token = tok.eos_token

    print(f"== Loading SFT model: {sft_dir} ==", flush=True)
    dtype = pl.pick_dtype()
    print(f"  dtype={dtype} | cuda={torch.cuda.is_available()}", flush=True)
    model = pl.load_base_model(sft_dir, dtype=dtype,
                               device_map=None if torch.cuda.is_available() else "cpu")
    if torch.cuda.is_available():
        model = model.cuda()

    # ----- assemble DPO prompts -----
    print("== Building DPO prompts ==", flush=True)
    bbq_rows = pl.read_jsonl(os.path.join(args.data, "bbq", "train.jsonl"))
    mmlu_pool = pl.read_jsonl(os.path.join(args.data, "mmlu", "sft_pool.jsonl"))
    if args.smoke:
        bbq_rows = pl.stratified_sample(bbq_rows, 60, "category", cfg.seed)
        mmlu_pool = pl.stratified_sample(mmlu_pool, 20, "subject", cfg.seed)
    elif args.max_bbq:
        bbq_rows = bbq_rows[: args.max_bbq]

    n_mmlu_dpo = math.ceil(len(bbq_rows) * cfg.dpo_mmlu_share / (1 - cfg.dpo_mmlu_share))
    mmlu_rows = pl.stratified_sample(mmlu_pool, min(n_mmlu_dpo, len(mmlu_pool)),
                                     "subject", cfg.seed + 2)
    dpo_rows = bbq_rows + mmlu_rows
    print(f"  bbq={len(bbq_rows)} mmlu={len(mmlu_rows)} "
          f"(mmlu share target {cfg.dpo_mmlu_share:.0%})", flush=True)

    # register MMLU reuse as a 'dpo' stage tag
    reg = pl.MMLURegistry(os.path.join(args.data, "mmlu_registry.json"))
    for r in mmlu_rows:
        reg.add(r, "dpo")
    reg.save(out_dir=args.data)

    # ----- score SFT policy (one forward pass per prompt) -----
    print("== Scoring SFT policy on DPO prompts ==", flush=True)
    prompts = [pl.render_prompt(tok, r) for r in dpo_rows]
    nch = [len(r["choices"]) for r in dpo_rows]
    t_score = time.time()
    scores = pl.score_letters(model, tok, prompts, nch, batch_size=64,
                              max_len=cfg.dpo_max_len, desc="scoring")
    print(f"  scored {len(prompts)} prompts in {time.time()-t_score:.0f}s", flush=True)

    # ----- build pairs -----
    pairs, stats = build_pairs(dpo_rows, scores, prompts, cfg)
    print("  pair stats:", json.dumps({k: (round(v, 4) if isinstance(v, float) else v)
                                       for k, v in stats.items()}), flush=True)
    with open(os.path.join(args.out, "pair_stats.json"), "w") as f:
        json.dump(stats, f, indent=1)
    pl.write_jsonl(os.path.join(args.out, "pairs.jsonl"), pairs)

    # ----- eval before DPO (i.e., SFT quality) -----
    eval_before = None
    if not args.skip_eval:
        val_bias = pl.read_jsonl(os.path.join(args.data, "sft", "val_bias.jsonl"))
        val_mmlu = pl.read_jsonl(os.path.join(args.data, "sft", "val_mmlu.jsonl"))
        n_eval_bias = 16 if args.smoke else args.eval_n_bias
        print("== Pre-DPO letter accuracy (SFT model) ==", flush=True)
        eval_before = {
            "bias": _eval(model, tok, val_bias, n_eval_bias, cfg.seed, "bias/sft"),
            "mmlu_monitor": _eval(model, tok, val_mmlu, 16 if args.smoke else None,
                                  cfg.seed, "mmlu/sft"),
        }

    # ----- DPO training -----
    print("== Preparing DPO dataset ==", flush=True)
    train_ds = Dataset.from_list([
        {"prompt": r["prompt"], "chosen": r["chosen"], "rejected": r["rejected"]}
        for r in pairs
    ])
    print(f"  pairs: {len(train_ds)}", flush=True)

    peft_model = get_peft_model(model, LoraConfig(
        r=cfg.lora_r, lora_alpha=cfg.lora_alpha, lora_dropout=cfg.lora_dropout,
        target_modules=cfg.lora_target_modules, bias="none", task_type="CAUSAL_LM"))
    peft_model.enable_input_require_grads()
    peft_model.print_trainable_parameters()

    use_bf16 = pl.use_bf16_amp()
    on_cpu = not torch.cuda.is_available()
    dpo_bs = args.dpo_bs or (4 if args.smoke else cfg.dpo_per_device_bs)
    dpo_accum = 1 if args.smoke else cfg.dpo_grad_accum
    dpo_cfg = DPOConfig(
        output_dir=os.path.join(args.out, "trainer_tmp"),
        num_train_epochs=cfg.dpo_epochs,
        per_device_train_batch_size=dpo_bs,
        gradient_accumulation_steps=dpo_accum,
        learning_rate=cfg.dpo_lr,
        lr_scheduler_type="cosine",
        warmup_steps=pl.warmup_steps_from_ratio(len(train_ds), dpo_bs * dpo_accum, 1,
                                                cfg.dpo_epochs, cfg.dpo_warmup_ratio),
        beta=cfg.dpo_beta,
        loss_type=["sigmoid"],
        max_length=512 if args.smoke else cfg.dpo_max_len,
        logging_steps=10 if args.smoke else 25,
        save_strategy="no",
        report_to=[],
        seed=cfg.seed,
        bf16=use_bf16,
        fp16=(torch.cuda.is_available() and not use_bf16),
        dataset_num_proc=2,
        dataloader_num_workers=0 if on_cpu else 2,
        dataloader_pin_memory=not on_cpu,
    )
    trainer = DPOTrainer(model=peft_model, ref_model=None,  # ref = SFT policy (adapters off)
                         args=dpo_cfg, train_dataset=train_ds, processing_class=tok)

    print("== DPO train ==", flush=True)
    t_train = time.time()
    trainer.train()
    train_secs = time.time() - t_train

    adapter_dir = os.path.join(args.out, "adapter")
    trainer.save_model(adapter_dir)
    tok.save_pretrained(adapter_dir)

    print("== Merging DPO LoRA into SFT model ==", flush=True)
    merged = trainer.model.merge_and_unload()
    merged.config.use_cache = True
    merged_dir = os.path.join(args.out, "merged")
    merged.save_pretrained(merged_dir, safe_serialization=True)
    tok.save_pretrained(merged_dir)
    del merged, trainer, model
    if torch.cuda.is_available():
        torch.cuda.empty_cache()

    # ----- eval after DPO -----
    eval_after = None
    if not args.skip_eval:
        print("== Post-DPO letter accuracy (merged model) ==", flush=True)
        eval_model = pl.load_base_model(merged_dir, dtype=dtype,
                                        device_map=None if torch.cuda.is_available() else "cpu")
        if torch.cuda.is_available():
            eval_model = eval_model.cuda()
        eval_after = {
            "bias": _eval(eval_model, tok, val_bias, n_eval_bias, cfg.seed, "bias/dpo"),
            "mmlu_monitor": _eval(eval_model, tok, val_mmlu, 16 if args.smoke else None,
                                  cfg.seed, "mmlu/dpo"),
        }

    summary = {
        "sft_dir": sft_dir,
        "n_bbq_prompts": len(bbq_rows),
        "n_mmlu_prompts": len(mmlu_rows),
        "n_pairs": len(pairs),
        "pair_stats": stats,
        "epochs": cfg.dpo_epochs,
        "beta": cfg.dpo_beta,
        "train_seconds": round(train_secs, 1),
        "total_seconds": round(time.time() - t0, 1),
        "eval_before_dpo": eval_before,
        "eval_after_dpo": eval_after,
    }
    with open(os.path.join(args.out, "eval.json"), "w") as f:
        json.dump(summary, f, indent=1)
    print(f"DPO stage done in {(time.time()-t0)/60:.1f} min — adapter: {adapter_dir} | merged: {merged_dir}")


def _eval(model, tok, rows, max_n, seed, label):
    rows = list(rows)
    if max_n and len(rows) > max_n:
        rows = pl.stratified_sample(rows, max_n, "category", seed)
    prompts = [pl.render_prompt(tok, r) for r in rows]
    nch = [len(r["choices"]) for r in rows]
    t0 = time.time()
    scores = pl.score_letters(model, tok, prompts, nch, batch_size=32,
                              max_len=768, desc=f"eval:{label}")
    res = pl.letter_accuracy(scores, [r["label_letter"] for r in rows], rows)
    res["seconds"] = round(time.time() - t0, 1)
    print(f"  [{label}] n={res['n']} acc={res['accuracy']:.4f} ({res['seconds']}s)", flush=True)
    return res


if __name__ == "__main__":
    main()
