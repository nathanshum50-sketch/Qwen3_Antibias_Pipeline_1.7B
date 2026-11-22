"""
02_sft.py — Stage 2: single-epoch LoRA SFT of Qwen3-1.7B on the BBQ/MMLU mix.

Input : data/sft/train.jsonl (80% BBQ focus-train / 20% MMLU, prepared by 01_prep.py)
        data/sft/val_bias.jsonl, data/sft/val_mmlu.jsonl (letter-accuracy evals)
Output: outputs/sft/adapter/  (LoRA adapter, r=32)
        outputs/sft/merged/   (base+adapter merged, fp16 — input for DPO)
        outputs/sft/eval.json (base vs SFT letter accuracy on bias + MMLU monitor)

Training format: chat template with thinking always disabled
(enable_thinking=False -> empty <think></think> block), completion is the gold
letter only; TRL appends the EOS and masks the prompt (completion-only loss).

Usage:
  python 02_sft.py --data data --out outputs/sft
  python 02_sft.py --data data --out outputs/sft --model Qwen/Qwen3-1.7B
"""

from __future__ import annotations

import pipeline_lib as pl

# Must run before torch initializes CUDA — see pipeline_lib.pin_single_gpu.
pl.pin_single_gpu()
# TRL's fused loss kernel needs Ampere (sm>=80) — see pipeline_lib docstring.
pl.disable_trl_fused_loss_on_pre_ampere()

import argparse
import json
import os
import sys
import time


def parse_args():
    p = argparse.ArgumentParser()
    p.add_argument("--config", default="config.json")
    p.add_argument("--data", default="data")
    p.add_argument("--out", default="outputs/sft")
    p.add_argument("--model", default=None, help="override config model_name / path")
    p.add_argument("--max-train", type=int, default=None, help="cap train rows (debug)")
    p.add_argument("--eval-n-bias", type=int, default=2000, help="stratified eval rows from val_bias")
    p.add_argument("--skip-pre-eval", action="store_true")
    p.add_argument("--smoke", action="store_true")
    return p.parse_args()


def to_prompt_completion(rows, tok):
    out = []
    for r in rows:
        out.append({"prompt": pl.render_prompt(tok, r), "completion": r["label_letter"]})
    return out


def evaluate_set(model, tok, rows, max_n, seed, label):
    """Stratified letter accuracy; caps cost by subsampling when max_n < len."""
    import random as _r

    rows = list(rows)
    if max_n and len(rows) > max_n:
        rows = pl.stratified_sample(rows, max_n, "category", seed)
    prompts = [pl.render_prompt(tok, r) for r in rows]
    nch = [len(r["choices"]) for r in rows]
    t0 = time.time()
    scores = pl.score_letters(model, tok, prompts, nch, batch_size=32,
                              max_len=768, desc=f"eval:{label}")
    gold = [r["label_letter"] for r in rows]
    res = pl.letter_accuracy(scores, gold, rows)
    res["seconds"] = round(time.time() - t0, 1)
    res["label"] = label
    print(f"  [{label}] n={res['n']} acc={res['accuracy']:.4f} "
          f"({res['seconds']}s)", flush=True)
    return res


def main():
    args = parse_args()
    cfg = pl.PipelineConfig.load(args.config)
    if args.model:
        cfg.model_name = args.model
    pl.set_all_seeds(cfg.seed)
    os.makedirs(args.out, exist_ok=True)
    t0 = time.time()

    import torch
    from datasets import Dataset
    from transformers import AutoTokenizer
    from peft import LoraConfig, get_peft_model
    from trl import SFTConfig, SFTTrainer

    model_path = cfg.model_name
    if args.smoke:
        model_path = os.environ.get("SMOKE_MODEL", "/home/z/my-project/work/smoke_model")
        print(f"[SMOKE] tiny model: {model_path}")

    tok = AutoTokenizer.from_pretrained(model_path)
    if tok.pad_token is None:
        tok.pad_token = tok.eos_token

    print(f"== Loading base model: {model_path} ==", flush=True)
    dtype = pl.pick_dtype()
    print(f"  dtype={dtype} | cuda={torch.cuda.is_available()}", flush=True)
    base = pl.load_base_model(model_path, dtype=dtype,
                              device_map=None if torch.cuda.is_available() else "cpu")
    if torch.cuda.is_available():
        base = base.cuda()

    # ----- eval data -----
    val_bias = pl.read_jsonl(os.path.join(args.data, "sft", "val_bias.jsonl"))
    val_mmlu = pl.read_jsonl(os.path.join(args.data, "sft", "val_mmlu.jsonl"))
    n_eval_bias = 16 if args.smoke else args.eval_n_bias

    eval_before = None
    if not args.skip_pre_eval:
        print("== Pre-SFT letter accuracy (base model) ==", flush=True)
        eval_before = {
            "bias": evaluate_set(base, tok, val_bias, n_eval_bias, cfg.seed, "bias/base"),
            "mmlu_monitor": evaluate_set(base, tok, val_mmlu, 16 if args.smoke else None,
                                         cfg.seed, "mmlu/base"),
        }

    # ----- SFT data -----
    print("== Preparing SFT dataset ==", flush=True)
    rows = pl.read_jsonl(os.path.join(args.data, "sft", "train.jsonl"))
    if args.smoke:
        rows = pl.stratified_sample(rows, 240, "source", cfg.seed)
    elif args.max_train:
        rows = rows[: args.max_train]
    train_ds = Dataset.from_list(to_prompt_completion(rows, tok))
    print(f"  train rows: {len(train_ds)}", flush=True)
    sample = train_ds[0]["prompt"]
    print("  prompt tail:", repr(sample[-70:]), flush=True)

    # ----- LoRA + trainer -----
    peft_model = get_peft_model(base, LoraConfig(
        r=cfg.lora_r, lora_alpha=cfg.lora_alpha, lora_dropout=cfg.lora_dropout,
        target_modules=cfg.lora_target_modules, bias="none", task_type="CAUSAL_LM"))
    peft_model.enable_input_require_grads()
    peft_model.print_trainable_parameters()
    if torch.cuda.is_available():
        peft_model.gradient_checkpointing_enable(gradient_checkpointing_kwargs={"use_reentrant": False})

    use_bf16 = pl.use_bf16_amp()
    sft_bs = 4 if args.smoke else cfg.sft_per_device_bs
    sft_accum = 1 if args.smoke else cfg.sft_grad_accum
    train_cfg = SFTConfig(
        output_dir=os.path.join(args.out, "trainer_tmp"),
        num_train_epochs=cfg.sft_epochs,
        per_device_train_batch_size=sft_bs,
        gradient_accumulation_steps=sft_accum,
        learning_rate=cfg.sft_lr,
        lr_scheduler_type="cosine",
        warmup_steps=pl.warmup_steps_from_ratio(len(train_ds), sft_bs * sft_accum, 1,
                                                cfg.sft_epochs, cfg.sft_warmup_ratio),
        weight_decay=0.0,
        max_grad_norm=1.0,
        logging_steps=10 if args.smoke else 25,
        save_strategy="no",
        report_to=[],
        seed=cfg.seed,
        bf16=use_bf16,
        fp16=(torch.cuda.is_available() and not use_bf16),
        activation_checkpointing=torch.cuda.is_available(),
        max_length=512 if args.smoke else cfg.sft_max_len,
        packing=False,
        completion_only_loss=True,
        dataset_num_proc=2,
        dataloader_num_workers=0 if not torch.cuda.is_available() else 2,
        dataloader_pin_memory=torch.cuda.is_available(),
    )
    trainer = SFTTrainer(model=peft_model, args=train_cfg,
                         train_dataset=train_ds, processing_class=tok)

    print("== SFT train ==", flush=True)
    train_t0 = time.time()
    trainer.train()
    train_secs = time.time() - train_t0

    # ----- save adapter -----
    adapter_dir = os.path.join(args.out, "adapter")
    trainer.save_model(adapter_dir)
    tok.save_pretrained(adapter_dir)

    # ----- merge for DPO / delivery -----
    print("== Merging LoRA into base ==", flush=True)
    merged = trainer.model.merge_and_unload()
    merged.config.use_cache = True
    merged_dir = os.path.join(args.out, "merged")
    merged.save_pretrained(merged_dir, safe_serialization=True)
    tok.save_pretrained(merged_dir)
    del merged, trainer
    if torch.cuda.is_available():
        torch.cuda.empty_cache()

    # ----- post-SFT eval (reloaded merged model) -----
    print("== Post-SFT letter accuracy (merged model) ==", flush=True)
    eval_model = pl.load_base_model(merged_dir, dtype=dtype,
                                    device_map=None if torch.cuda.is_available() else "cpu")
    if torch.cuda.is_available():
        eval_model = eval_model.cuda()
    eval_after = {
        "bias": evaluate_set(eval_model, tok, val_bias, n_eval_bias, cfg.seed, "bias/sft"),
        "mmlu_monitor": evaluate_set(eval_model, tok, val_mmlu, 16 if args.smoke else None,
                                     cfg.seed, "mmlu/sft"),
    }

    summary = {
        "model": model_path,
        "train_rows": len(train_ds),
        "epochs": cfg.sft_epochs,
        "train_seconds": round(train_secs, 1),
        "total_seconds": round(time.time() - t0, 1),
        "eval_before": eval_before,
        "eval_after": eval_after,
    }
    with open(os.path.join(args.out, "eval.json"), "w") as f:
        json.dump(summary, f, indent=1)
    print(json.dumps({k: v for k, v in summary.items() if k != "eval_before"}, indent=1))
    print(f"SFT stage done in {(time.time()-t0)/60:.1f} min — adapter: {adapter_dir} | merged: {merged_dir}")


if __name__ == "__main__":
    main()
