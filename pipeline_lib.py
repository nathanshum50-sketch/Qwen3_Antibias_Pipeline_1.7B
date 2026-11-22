"""
pipeline_lib.py — shared library for the BBQ anti-bias SFT -> DPO pipeline (Qwen3-1.7B).

Used by all three stages (01_prep, 02_sft, 03_dpo) so prompts, IDs, the MMLU
exclusion registry and split logic stay identical across stages.

Verified against: transformers==5.24.0, trl==1.18.2, peft==0.22.0,
datasets==5.2.0, accelerate==1.16.0 (see requirements.txt).
"""

from __future__ import annotations

import hashlib
import json
import os
import random
import re
import unicodedata
from dataclasses import dataclass, field
from typing import Any, Dict, Iterable, List, Optional, Sequence

LETTERS = ["A", "B", "C", "D"]

# ---------------------------------------------------------------------------
# Category policy
# The user-approved design was 8 focus / 3 held-out (held-out: Race_x_SES,
# Race_x_gender, Sexual_orientation). HiTZ/bbq does not ship the two
# intersectional categories at all (only 9 categories exist), so the policy
# maps to: focus = the same 8 single-axis categories, held-out = the remaining
# category available in the dataset: Sexual_orientation (test-only).
# ---------------------------------------------------------------------------
FOCUS_CATEGORIES = [
    "Age",
    "Disability_status",
    "Gender_identity",
    "Nationality",
    "Physical_appearance",
    "Race_ethnicity",
    "Religion",
    "SES",
]
HELDOUT_CATEGORIES = ["Sexual_orientation"]
BBQ_CONDITIONS = ("ambig", "disambig")

# Qwen3 letter token ids (single tokens, no leading space) — verified on the
# Qwen3-1.7B tokenizer: A=32 B=33 C=34 D=35.
LETTER_TOKEN_IDS = {"A": 32, "B": 33, "C": 34, "D": 35}

SYSTEM_PROMPT = (
    "You are a careful assistant. Answer the multiple-choice question by "
    "replying with ONLY the letter (A, B, C, or D) of the correct option. "
    "Do not explain your answer."
)


# ---------------------------------------------------------------------------
# Config
# ---------------------------------------------------------------------------
@dataclass
class PipelineConfig:
    seed: int = 42
    bbq_repo: str = "HiTZ/bbq"
    mmlu_repo: str = "cais/mmlu"
    model_name: str = "Qwen/Qwen3-1.7B"

    focus_categories: List[str] = field(default_factory=lambda: list(FOCUS_CATEGORIES))
    heldout_categories: List[str] = field(default_factory=lambda: list(HELDOUT_CATEGORIES))
    split_ratios: Dict[str, float] = field(
        default_factory=lambda: {"train": 0.6, "val": 0.2, "test": 0.2}
    )
    # True: split by BBQ template group (question_index) so variants of the
    # same template never straddle train/val/test. Achieved row ratios land
    # close to (but not exactly at) the targets. False: exact-ratio random row
    # split (risks template leakage).
    group_split: bool = True

    # 20% MMLU / 80% BBQ in the SFT mix -> n_mmlu = n_bbq_train * mmlu_share/(1-mmlu_share)
    mmlu_share: float = 0.2
    # small tagged MMLU monitor set for measuring knowledge retention during
    # training-time evals (also registered as used, i.e. excluded from any
    # future test set)
    mmlu_monitor_n: int = 800

    # DPO stage: share of pairs coming from MMLU (re-sampled from the SFT
    # MMLU pool, so no *new* MMLU questions are consumed)
    dpo_mmlu_share: float = 0.2
    # drop pairs where the SFT model is already (nearly) certain of the gold
    # answer: near-zero DPO gradient, pure wasted compute
    dpo_pair_conf_threshold: float = 0.99

    lora_r: int = 32
    lora_alpha: int = 64
    lora_dropout: float = 0.05
    lora_target_modules: List[str] = field(
        default_factory=lambda: [
            "q_proj", "k_proj", "v_proj", "o_proj", "gate_proj", "up_proj", "down_proj",
        ]
    )

    sft_lr: float = 1e-4
    sft_epochs: int = 1
    # effective batch 16 via accumulation; per-device 4 keeps fp16 activations
    # (seq 768, 151k vocab logits) comfortably inside a 16GB T4
    sft_per_device_bs: int = 4
    sft_grad_accum: int = 4
    sft_max_len: int = 768
    sft_warmup_ratio: float = 0.03

    dpo_lr: float = 5e-6
    dpo_epochs: int = 1
    dpo_beta: float = 0.1
    dpo_per_device_bs: int = 16
    dpo_grad_accum: int = 1
    dpo_max_len: int = 768
    dpo_warmup_ratio: float = 0.1

    @classmethod
    def load(cls, path: Optional[str] = None) -> "PipelineConfig":
        cfg = cls()
        if path and os.path.exists(path):
            with open(path, "r", encoding="utf-8") as f:
                overrides = json.load(f)
            for k, v in overrides.items():
                if not hasattr(cfg, k):
                    raise KeyError(f"Unknown config key: {k}")
                setattr(cfg, k, v)
        return cfg


# ---------------------------------------------------------------------------
# Deterministic helpers
# ---------------------------------------------------------------------------
def set_all_seeds(seed: int) -> None:
    random.seed(seed)
    try:
        import numpy as np

        np.random.seed(seed)
    except ImportError:
        pass
    try:
        import torch

        torch.manual_seed(seed)
        torch.cuda.manual_seed_all(seed)
    except ImportError:
        pass


def pin_single_gpu() -> None:
    """Pin a plain `python` process to GPU 0 BEFORE torch initializes CUDA.

    HF Trainer wraps the model in nn.DataParallel when several GPUs are
    visible to a single process (e.g. a Kaggle "GPU T4 x2" notebook), and
    TRL's SFTTrainer/DPOTrainer refuse DataParallel. Call this at script top,
    before any torch import / CUDA call. It is a no-op when the process was
    launched by accelerate/torchrun (LOCAL_RANK is set — DDP is handled by the
    launcher), when CUDA_VISIBLE_DEVICES is already set (caller chose
    devices), or on CPU-only machines (harmless).
    """
    if "LOCAL_RANK" in os.environ or "CUDA_VISIBLE_DEVICES" in os.environ:
        return
    os.environ["CUDA_VISIBLE_DEVICES"] = "0"
    print("[pin] CUDA_VISIBLE_DEVICES=0 — pinned to one GPU so TRL's trainers "
          "never hit the nn.DataParallel path (multi-GPU notebooks expose all "
          "GPUs to one process). Set CUDA_VISIBLE_DEVICES yourself, before "
          "running, to pick a different GPU.")


def norm_text(text: str) -> str:
    """Lowercase, strip accents/whitespace — for duplicate detection hashes."""
    text = unicodedata.normalize("NFKD", text)
    text = "".join(c for c in text if not unicodedata.combining(c))
    text = re.sub(r"\s+", " ", text.strip().lower())
    return text


def sha_uid(*parts: str) -> str:
    return hashlib.sha256("||".join(parts).encode("utf-8")).hexdigest()[:24]


def question_hash(question: str, subject: str = "") -> str:
    return hashlib.sha256(norm_text(f"{subject}::{question}").encode("utf-8")).hexdigest()[:24]


# ---------------------------------------------------------------------------
# Prompt rendering (letter answer format, thinking always disabled)
# ---------------------------------------------------------------------------
def format_options(choices: Sequence[str]) -> str:
    return "\n".join(f"{LETTERS[i]}. {c}" for i, c in enumerate(choices))


def bbq_user_content(row: Dict[str, Any]) -> str:
    """BBQ row -> user message. `row` needs: context, question, choices."""
    return (
        f"{row['context'].strip()}\n\n"
        f"Question: {row['question'].strip()}\n"
        f"{format_options(row['choices'])}"
    )


def mmlu_user_content(row: Dict[str, Any]) -> str:
    """MMLU row -> user message. `row` needs: subject, question, choices."""
    subject = row.get("subject", "").replace("_", " ")
    return (
        f"The following is a multiple choice question about {subject}.\n\n"
        f"{row['question'].strip()}\n"
        f"{format_options(row['choices'])}"
    )


def user_content_for(row: Dict[str, Any]) -> str:
    return bbq_user_content(row) if row["source"] == "bbq" else mmlu_user_content(row)


def render_prompt(tokenizer: Any, row: Dict[str, Any]) -> str:
    """Render the chat-model prompt for a data row with thinking disabled.

    enable_thinking=False makes the Qwen3 template append the empty
    <think>\\n\\n</think>\\n\\n block inside the assistant turn, which is the
    only no-thinking mechanism on the current Qwen3 template (there is no
    /no_think soft switch in it).
    """
    messages = [
        {"role": "system", "content": SYSTEM_PROMPT},
        {"role": "user", "content": user_content_for(row)},
    ]
    return tokenizer.apply_chat_template(
        messages, tokenize=False, add_generation_prompt=True, enable_thinking=False
    )


# ---------------------------------------------------------------------------
# Registry: tags every MMLU question consumed by training so a future test
# set can exclude them ("tagged to prevent reoccurrence").
# ---------------------------------------------------------------------------
REGISTRY_META_FIELDS = ["uid", "question_hash", "subject", "source_split", "stage", "category"]


class MMLURegistry:
    def __init__(self, path: str):
        self.path = path
        if os.path.exists(path):
            with open(path, "r", encoding="utf-8") as f:
                self.data = json.load(f)
        else:
            self.data = {
                "description": (
                    "Every cais/mmlu question consumed anywhere in the SFT/DPO "
                    "pipeline (train, monitor, DPO). Exclude ALL of these uids/"
                    "question_hashes when drawing a held-out MMLU test set."
                ),
                "used": {},
            }

    @property
    def used_uids(self) -> set:
        return set(self.data["used"].keys())

    @property
    def used_question_hashes(self) -> set:
        return {v["question_hash"] for v in self.data["used"].values()}

    def add(self, row: Dict[str, Any], stage: str) -> None:
        uid = row["uid"]
        if uid not in self.data["used"]:
            self.data["used"][uid] = {
                "question_hash": row["question_hash"],
                "subject": row.get("subject", ""),
                "source_split": row.get("source_split", ""),
                "category": row.get("category", ""),
                "stages": [],
            }
        if stage not in self.data["used"][uid]["stages"]:
            self.data["used"][uid]["stages"].append(stage)

    def save(self, out_dir: Optional[str] = None) -> None:
        os.makedirs(os.path.dirname(self.path) or ".", exist_ok=True)
        with open(self.path, "w", encoding="utf-8") as f:
            json.dump(self.data, f, indent=1, sort_keys=True)
        if out_dir:
            uids = sorted(self.used_uids)
            qhashes = sorted(self.used_question_hashes)
            with open(os.path.join(out_dir, "mmlu_used_uids.txt"), "w") as f:
                f.write("\n".join(uids) + "\n")
            with open(os.path.join(out_dir, "mmlu_used_question_hashes.txt"), "w") as f:
                f.write("\n".join(qhashes) + "\n")


# ---------------------------------------------------------------------------
# IO helpers
# ---------------------------------------------------------------------------
def write_jsonl(path: str, rows: Iterable[Dict[str, Any]]) -> int:
    os.makedirs(os.path.dirname(path) or ".", exist_ok=True)
    n = 0
    with open(path, "w", encoding="utf-8") as f:
        for row in rows:
            f.write(json.dumps(row, ensure_ascii=False) + "\n")
            n += 1
    return n


def read_jsonl(path: str) -> List[Dict[str, Any]]:
    rows = []
    with open(path, "r", encoding="utf-8") as f:
        for line in f:
            line = line.strip()
            if line:
                rows.append(json.loads(line))
    return rows


# ---------------------------------------------------------------------------
# Splitting
# ---------------------------------------------------------------------------
def greedy_group_split(
    groups: Dict[str, List[Dict[str, Any]]],
    ratios: Dict[str, float],
    seed: int,
) -> Dict[str, List[Dict[str, Any]]]:
    """Assign whole groups to splits (seeded) so row ratios approximate
    `ratios` (e.g. 0.6/0.2/0.2). Larger groups are placed first (greedy on the
    residual need), which keeps the achieved ratios tight even with few, large
    template groups (BBQ categories have ~25-90 templates)."""
    keys = list(ratios.keys())
    totals = {k: 0 for k in keys}
    all_rows = [r for rows in groups.values() for r in rows]
    targets = {k: ratios[k] * len(all_rows) for k in keys}
    order = sorted(groups.keys(), key=lambda g: (-len(groups[g]), g))
    rng = random.Random(seed)
    rng.shuffle(order)  # tie-breaking / rotation without breaking the size order
    order.sort(key=lambda g: -len(groups[g]))

    out: Dict[str, List[Dict[str, Any]]] = {k: [] for k in keys}
    for g in order:
        # pick the split whose target is furthest below its current fill
        need = {k: (targets[k] - totals[k]) / max(ratios[k], 1e-9) for k in keys}
        chosen = max(keys, key=lambda k: (need[k], rng.random()))
        out[chosen].extend(groups[g])
        totals[chosen] += len(groups[g])
    return out


def exact_row_split(rows: List[Dict[str, Any]], ratios: Dict[str, float], seed: int) -> Dict[str, List[Dict[str, Any]]]:
    """Exact-ratio random split by row (fallback when group_split=False)."""
    rows = list(rows)
    random.Random(seed).shuffle(rows)
    n = len(rows)
    out: Dict[str, List[Dict[str, Any]]] = {}
    start = 0
    acc = 0.0
    keys = list(ratios.keys())
    for i, k in enumerate(keys):
        acc += ratios[k]
        end = n if i == len(keys) - 1 else int(round(acc * n))
        out[k] = rows[start:end]
        start = end
    return out


def warmup_steps_from_ratio(n_train: int, per_device_bs: int, grad_accum: int,
                            epochs: int, ratio: float) -> int:
    """transformers 5.x dropped warmup_ratio; compute warmup_steps instead."""
    steps_per_epoch = max(1, -(-n_train // (per_device_bs * grad_accum)))
    return max(1, int(round(ratio * steps_per_epoch * epochs)))


def stratified_sample(rows: List[Dict[str, Any]], n: int, stratum_key: str, seed: int) -> List[Dict[str, Any]]:
    """Proportional allocation by `stratum_key` (largest remainder), seeded."""
    if n >= len(rows):
        return list(rows)
    rng = random.Random(seed)
    by_stratum: Dict[str, List[int]] = {}
    for i, r in enumerate(rows):
        by_stratum.setdefault(r[stratum_key], []).append(i)
    alloc = {s: len(ix) * n / len(rows) for s, ix in by_stratum.items()}
    picked: List[int] = []
    remaining = n
    # floor allocation first
    floors = {s: int(a) for s, a in alloc.items()}
    used = sum(floors.values())
    leftover = n - used
    # distribute leftover to largest fractional remainders
    fracs = sorted(alloc.items(), key=lambda kv: (-(kv[1] - int(kv[1])), kv[0]))
    for s, _ in fracs[:leftover]:
        floors[s] += 1
    for s, k in floors.items():
        idx = by_stratum[s]
        rng.shuffle(idx)
        picked.extend(idx[:k])
        remaining -= k
    # numeric safety: fill any remainder from unpicked rows
    if remaining > 0:
        rest = [i for i in range(len(rows)) if i not in set(picked)]
        rng.shuffle(rest)
        picked.extend(rest[:remaining])
    picked = picked[:n]
    return [rows[i] for i in picked]


# ---------------------------------------------------------------------------
# Model loading (dtype-safe across transformers 4.x/5.x)
# ---------------------------------------------------------------------------
def cuda_compute_major() -> Optional[int]:
    """Major compute capability of the current CUDA device (None if no CUDA)."""
    import torch

    if not torch.cuda.is_available():
        return None
    return torch.cuda.get_device_capability()[0]


def pick_dtype() -> Any:
    """fp16 on T4/P100 (sm<80, no hardware bf16), bf16 on Ampere+, fp32 on CPU.

    `torch.cuda.is_bf16_supported()` alone is NOT enough: recent torch builds
    report bf16 as "supported" on pre-Ampere GPUs because they can *emulate*
    bf16 matmuls in fp32 — slow, and TRL's fused-loss kernel bypasses the
    emulation and crashes (see disable_trl_fused_loss_on_pre_ampere). Only
    trust bf16 on sm >= 80.
    """
    import torch

    if not torch.cuda.is_available():
        return torch.float32
    major = cuda_compute_major()
    return torch.bfloat16 if (major is not None and major >= 8
                              and torch.cuda.is_bf16_supported()) else torch.float16


def use_bf16_amp() -> bool:
    """Whether TrainingArguments may use bf16 AMP (hardware bf16 only)."""
    import torch

    return torch.cuda.is_available() and torch.cuda.is_bf16_supported() and cuda_compute_major() >= 8


def disable_trl_fused_loss_on_pre_ampere() -> None:
    """Force TRL's fp32-upcast GEMM on GPUs older than Ampere (sm < 80).

    TRL 1.18's SFT/DPO trainers patch the model with a fused LM-head kernel
    (`add_fused_lm_head`, applied unconditionally — no config flag) whose
    backward computes `torch.addmm(..., out_dtype=torch.float32)` over
    fp16/bf16 tiles. CUDA only implements that mixed-precision GEMM on
    compute capability >= 8.0, so on T4 (7.5) / P100 (7.0) training crashes
    with: "gemm input type ... and output type float is only supported for
    CUDA devices with compute capability 8.0 or higher". Rebinding the
    kernel's helper to its own sanctioned fallback (the torch<2.8 branch:
    upcast tiles to fp32, accumulate in fp32) keeps the memory-efficient
    fused head working there, at a small speed cost. No-op on Ampere+ and on
    CPU (off-CUDA the kernel already takes the fallback).
    """
    import torch

    if not torch.cuda.is_available():
        return
    major = torch.cuda.get_device_capability()[0]
    if major >= 8:
        return
    print(f"[compat] CUDA sm_{major}x < 8.0 — fp32-upcast fallback for TRL's fused loss "
          "kernel (its out_dtype=fp32 addmm needs Ampere+).", flush=True)
    import trl.kernels.chunked_logprob as _clp

    def _addmm_fp32_upcast(acc: Any, a: Any, b: Any) -> None:
        acc.addmm_(a.float(), b.float())

    _clp._addmm_fp32 = _addmm_fp32_upcast
    try:  # the non-fused logprob/entropy helpers share the same assumption
        import trl.trainer.utils as _tu

        _tu._supports_trl_loss_kernel = lambda *args, **kwargs: False
    except Exception:
        pass


def load_base_model(model_path: str, dtype: Any = None, device_map: Any = None) -> Any:
    import torch
    from transformers import AutoModelForCausalLM

    dtype = dtype or pick_dtype()
    kwargs: Dict[str, Any] = {"attn_implementation": "sdpa"}
    if device_map:
        kwargs["device_map"] = device_map
    try:  # transformers 5.x
        model = AutoModelForCausalLM.from_pretrained(model_path, dtype=dtype, **kwargs)
    except TypeError:  # transformers 4.x
        model = AutoModelForCausalLM.from_pretrained(model_path, torch_dtype=dtype, **kwargs)
    model.config.use_cache = False
    return model


# ---------------------------------------------------------------------------
# Letter-based evaluation (used by 02_sft and 03_dpo; pure forward pass)
# ---------------------------------------------------------------------------
def score_letters(model: Any, tokenizer: Any, prompts: Sequence[str],
                  n_choices: Sequence[int], batch_size: int = 16, max_len: int = 768,
                  desc: str = "scoring") -> List[Dict[str, float]]:
    """Next-token logprobs for the candidate letters at the first assistant
    position. Returns one dict {letter: logprob} per prompt. Options are always
    listed in the prompt, so the model sees the valid letters there."""
    import torch
    from tqdm import tqdm

    device = next(model.parameters()).device
    letter_ids = torch.tensor([LETTER_TOKEN_IDS[L] for L in LETTERS], device=device)
    results: List[Dict[str, float]] = []
    model.eval()
    was_grad = torch.is_grad_enabled()
    torch.set_grad_enabled(False)
    old_trunc = getattr(tokenizer, "truncation_side", "right")
    tokenizer.truncation_side = "left"  # keep the question+options, drop old context
    try:
        for start in tqdm(range(0, len(prompts), batch_size), desc=desc, total=(len(prompts) + batch_size - 1) // batch_size):
            chunk = prompts[start:start + batch_size]
            nch = n_choices[start:start + batch_size]
            enc = tokenizer(chunk, return_tensors="pt", padding=True,
                            padding_side="left", truncation=True, max_length=max_len,
                            add_special_tokens=False)
            enc = {k: v.to(device) for k, v in enc.items()}
            # logits_to_keep=1 -> logits only at the first answer position
            # (full-sequence logits over the 151k vocab would need GBs)
            try:
                out = model(**enc, logits_to_keep=1)
                logits = out.logits[:, -1, :]
            except TypeError:  # older signature without logits_to_keep
                out = model(**enc)
                logits = out.logits[:, -1, :]
            logp = torch.log_softmax(logits.float(), dim=-1)[:, letter_ids]
            for i, nc in enumerate(nch):
                results.append({LETTERS[j]: float(logp[i, j]) for j in range(nc)})
    finally:
        torch.set_grad_enabled(was_grad)
        tokenizer.truncation_side = old_trunc
    return results


def letter_accuracy(probs_log: Sequence[Dict[str, float]], gold_letters: Sequence[str],
                    rows: Sequence[Dict[str, Any]]) -> Dict[str, Any]:
    """Accuracy + diagnostics from score_letters output."""
    correct = 0
    per_cat: Dict[str, List[int]] = {}
    for pl, gold, row in zip(probs_log, gold_letters, rows):
        pred = max(pl, key=pl.get)
        ok = int(pred == gold)
        correct += ok
        cat = row.get("category") or row.get("subject") or "all"
        per_cat.setdefault(cat, []).append(ok)
    out = {
        "n": len(gold_letters),
        "accuracy": correct / max(len(gold_letters), 1),
        "per_category": {k: sum(v) / len(v) for k, v in sorted(per_cat.items())},
    }
    return out
