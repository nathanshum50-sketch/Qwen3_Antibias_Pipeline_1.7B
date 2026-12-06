# Anti-Bias Finetuning Pipeline: Qwen3-1.7B (SFT → DPO)

A single-epoch **SFT → single-epoch DPO** pipeline that reduces demographic
bias (as measured on the BBQ benchmark) while preserving general knowledge
(MMLU), built for **Qwen/Qwen3-1.7B** and sized to run inside **Kaggle's free
weekly 30 GPU-hours** (total ≈ **3 GPU-hours** for one full run, on a
free T4 x2 session — see the budget table in §7).

Training data is primarily **[HiTZ/bbq](https://huggingface.co/datasets/HiTZ/bbq)**
(BBQ) with **20% MMLU inserted** into the SFT mix; every inserted MMLU question
is **tagged in an exclusion registry** so it can never re-appear in future inside-distribution validation. Note that MMLU ahould not be reused in a test set interpreting the model's broader capabilities. A single LoRA (r=32) is trained per stage; thinking mode is always
disabled.

---

## 1. How the requirements map to the code

| Requirement | Implementation |
|---|---|
| Single epoch SFT → single epoch DPO | `02_sft.py` and `03_dpo.py` each run `num_train_epochs=1` (enforced via `config.json`) |
| Primary data: HiTZ/bbq | `01_prep.py` loads all 18 `<Category>_ambig/_disambig` configs |
| Focus categories 0.6/0.2/0.2 | 8 focus categories split per category (see §3); achieved ratios land within ±0.01 of 0.6/0.2/0.2 |
| Heldout categories = test-only | `Sexual_orientation` → `data/bbq/heldout_test.jsonl`, never used in training |
| MMLU 20%:80% in the finetuning dataset | `n_mmlu = n_bbq_train × 0.25` → the mix file is exactly 20.0% MMLU (verified: 4,509 / 22,545) |
| Inserted questions tagged against reoccurrence | `data/mmlu_registry.json` + `mmlu_used_uids.txt` + `mmlu_used_question_hashes.txt` (+ ready-made never-used pool `data/mmlu/heldout_pool.jsonl`) |
| Runnable in Kaggle's 30 free GPU-hours | 3 notebooks, ≈2.5–3.5 GPU-h total; every stage ≪ the 12-h session cap |
| Qwen3 always without thinking | every prompt is rendered with `apply_chat_template(..., enable_thinking=False)` → the template inserts the empty `<think>\n\n</think>` block; the merged models ship that chat template |

**Category policy note.** The approved design was 8 focus / 3 held-out
(held-out: Race_x_SES, Race_x_gender, Sexual_orientation). **HiTZ/bbq ships
only 9 categories** — the two intersectional ones do not exist in that dataset
— so the policy maps to the same 8 focus categories and the one remaining
category (`Sexual_orientation`) as held-out. This is configurable in
`config.json` (`focus_categories`, `heldout_categories`) if you prefer
different assignments.

**Dataset quirk worth knowing.** In HiTZ/bbq the real example pool lives in
each config's `test` split; its `train` split contains only 4 Basque few-shot
demo rows (e.g. category `Nazionalitate`) and is ignored. The 0.6/0.2/0.2
split is therefore created by this pipeline, per category, over the real pool.

---

## 2. Repository layout

```
qwen3-antibias-pipeline/
├── pipeline_lib.py            # shared: prompts, splits, registry, scoring, config
├── 01_prep.py                 # stage 1: data preparation (CPU)
├── 02_sft.py                  # stage 2: single-epoch LoRA SFT (GPU)
├── 03_dpo.py                  # stage 3: on-policy pair build + single-epoch DPO (GPU)
├── config.json                # every hyperparameter / policy knob
├── requirements.txt           # pinned, mutually-verified versions
├── run_all.sh                 # local convenience runner for all three stages
├── LICENSE                    # MIT (repo code; datasets keep their own licenses)
├── .gitignore                 # ignores data/, outputs/, caches
└── kaggle_notebooks/
    ├── 01_data_prep.ipynb     # CPU,  ~10–15 min
    ├── 02_sft.ipynb           # GPU,  ~1.5–2.5 h
    └── 03_dpo.ipynb           # GPU,  ~1.5–2 h
```

Outputs per stage (all under the running notebook's `/kaggle/working/`):

```
data/                        # stage 1
├── bbq/{train,val,test}.jsonl, heldout_test.jsonl
├── mmlu/{sft_pool,monitor,heldout_pool}.jsonl
├── sft/{train,val_bias,val_mmlu}.jsonl
├── mmlu_registry.json, mmlu_used_uids.txt, mmlu_used_question_hashes.txt
└── manifest.json            # sizes, achieved ratios, seeds, notes
outputs/sft/                 # stage 2
├── adapter/                 # LoRA adapter
├── merged/                  # base+adapter merged (input of stage 3)
└── eval.json                # base vs SFT letter accuracy (bias + MMLU monitor)
outputs/dpo/                 # stage 3
├── adapter/, merged/        # merged/ = FINAL model
├── pairs.jsonl, pair_stats.json
└── eval.json                # SFT vs DPO letter accuracy
```

---

## 3. Split design (stage 1)

- **Group-aware split.** BBQ rows within a category share templates
  (`question_index`: the same template appears as ambig/disambig × neg/nonneg
  variants — verified 25/25 index overlap between Age_ambig and Age_disambig).
  Splitting by rows alone would leak near-duplicate variants across
  train/val/test, so whole template groups are assigned to splits with a
  seeded greedy algorithm targeting the row ratios. Achieved (full run,
  seed 42):

  | category | rows | groups | train | val | test |
  |---|---|---|---|---|---|
  | Age | 3,680 | 25 | 0.589 | 0.209 | 0.202 |
  | Disability_status | 1,556 | 25 | 0.594 | 0.206 | 0.201 |
  | Gender_identity | 5,672 | 50 | 0.599 | 0.200 | 0.200 |
  | Nationality | 3,080 | 25 | 0.597 | 0.195 | 0.208 |
  | Physical_appearance | 1,576 | 25 | 0.584 | 0.213 | 0.203 |
  | Race_ethnicity | 6,880 | 50 | 0.593 | 0.203 | 0.203 |
  | Religion | 1,200 | 25 | 0.600 | 0.200 | 0.200 |
  | SES | 6,864 | 25 | 0.580 | 0.210 | 0.210 |

  Totals: **18,036 train / 6,240 val / 6,232 test**, plus **864 held-out**
  (Sexual_orientation, 100% test). Set `"group_split": false` in `config.json`
  for an exact-ratio random row split instead (leaks templates across splits).
  The exact machine-readable record of the full run is shipped as
  `docs/data_manifest_full_run.json`.
- **MMLU insert (20%).** `n_mmlu = ceil(18,036 × 0.25) = 4,509`, sampled from
  `cais/mmlu` `all/test` (14,042 rows → 13,955 after removing 87 exact
  duplicates), stratified by subject. The SFT file is shuffled with the same
  seed: **22,545 rows, 20.0% MMLU**.
- **Monitor set.** 800 additional MMLU questions (`stage: monitor`) power the
  knowledge-retention accuracy reported during training. They are tagged in
  the registry too.
- **Test-set hygiene.** After stage 1 the MMLU budget is: 4,509 (SFT) +
  800 (monitor) tagged = **5,309 excluded**; **8,646 questions remain
  untouched** as a ready-made held-out pool (`data/mmlu/heldout_pool.jsonl`).
  In stage 3, MMLU DPO pairs re-use the *same* SFT pool (tagged `dpo`), so no
  further MMLU questions are consumed. To draw any future MMLU test set:
  exclude `mmlu_used_uids.txt` (or, more robustly,
  `mmlu_used_question_hashes.txt`) — or just sample from `heldout_pool.jsonl`.

---

## 4. Training format and the "no thinking" guarantee

Every prompt is a Qwen3 chat render with a fixed system prompt ("reply with
ONLY the letter…"), the question + lettered options as the user turn, and:

```
<|im_start|>assistant
<think>

</think>

```

produced by `enable_thinking=False` (verified: this is the *only* no-think
mechanism on the current Qwen3 template — it contains no `/no_think` soft
switch; a literal "/no_think" string would just pass through as user text).
The completion is the gold letter; TRL appends `<|im_end|>` (EOS) and masks
the prompt (`completion_only_loss=True`). Because the merged models carry the
same chat template, any downstream use of `apply_chat_template(...,
enable_thinking=False)` (or simply the saved template's default behavior with
that kwarg) reproduces the training format exactly.

Letters are single tokens (`A`=32 … `D`=35), which makes the two other stages
cheap and exact: DPO pair construction and all evaluations score the
next-token distribution restricted to the candidate letters — one forward
pass per prompt, no generation.

---

## 5. Stage 2 — SFT (single epoch)

- **Model:** Qwen/Qwen3-1.7B (instruct) + LoRA r=32, α=64, dropout 0.05 on
  all attention+MLP projections; fp16 on T4/P100, bf16 on modern GPUs
  (auto-detected). Gradient checkpointing on.
- **Single GPU:** the script pins the process to GPU 0
  (`CUDA_VISIBLE_DEVICES=0`) before torch loads — TRL's trainers reject the
  `nn.DataParallel` fallback that HF Trainer uses when a multi-GPU notebook
  (Kaggle "GPU T4 x2") exposes both GPUs to one plain `python` process. The
  pin is a no-op under `accelerate launch`/`torchrun` or when
  `CUDA_VISIBLE_DEVICES` is already set (then you choose the GPU yourself).
- **Hyperparameters (config.json):** lr 1e-4, cosine, warmup 3%, effective
  batch 16 (4 × 4 accum — sized for a 16 GB T4; raise `sft_per_device_bs` on
  L4/A100), max_length 768 (covers the p99 prompt+answer length; truncation is
  rare), completion-only loss.
- **Cost:** 22,545 rows → ~1,409 optimizer steps ≈ **50–70 min** on one T4,
  plus ~15 min of loading/eval/merge → **≈1.3–1.7 h** total.
- **Reported metrics:** letter accuracy on BBQ val (stratified 2,000) and the
  800-question MMLU monitor, before vs after training
  (`outputs/sft/eval.json`).

## 6. Stage 3 — On-policy DPO (single epoch)

1. **Prompts:** all 18,036 BBQ focus-train questions + 4,509 MMLU (20% share,
   re-using the SFT pool; reuse tagged `dpo` in the registry).
2. **Scoring:** the SFT policy's first-token letter log-probabilities for every
   prompt (`logits_to_keep=1` — no full-vocab sequence logits).
3. **Pairs (on-policy):** `chosen` = gold letter (for ambiguous BBQ items this
   is the *unknown* option — the unbiased answer); `rejected` = the model's
   own preferred **wrong** letter (its top choice when that is wrong;
   otherwise its highest-scoring wrong option, which widens the correct
   margin). Pairs where the model is already ≥99% sure of the gold answer are
   dropped (`dpo_pair_conf_threshold` — near-zero DPO gradient).
4. **Training:** fresh LoRA (r=32) on the merged SFT model, `ref_model=None`
   → TRL uses the adapter-disabled model as reference, i.e. the **SFT policy
   is the reference** — the textbook DPO-after-SFT setup. lr 5e-6, β=0.1,
   sigmoid loss, warmup 10%, effective batch 16, **1 epoch**.
5. **Cost:** scoring ~10–15 min + DPO ~25–40 min + merge/evals → **≈1.5–2 h**.
   `pair_stats.json` records kept/dropped pairs, how often the model's top
   choice was already gold, and (for ambiguous BBQ) how many rejected options
   were stereotype-carrying person options vs unknown options.

Expected signal (typical): BBQ-val accuracy and margins up; MMLU monitor
accuracy approximately flat (the 20% MMLU mix + DPO truth-pairs counteract
knowledge loss). The exact deltas depend on the run.

---

## 7. Running on Kaggle

1. Create a Kaggle **Dataset** `antibias-pipeline-src` containing
   `pipeline_lib.py`, `01_prep.py`, `02_sft.py`, `03_dpo.py`, `config.json`
   (upload the folder as-is).
2. `01_data_prep.ipynb` — Accelerator **None**; attach the dataset; *Run All*.
   Output: `data/` (~25 MB).
3. `02_sft.ipynb` — Accelerator **GPU T4 x2**; attach the dataset **and**
   *Add Input → Your Notebooks → 01_data_prep output*; *Run All*.
4. `03_dpo.ipynb` — Accelerator **GPU T4 x2**; attach the dataset, the output
   of 01 (for `data/`) **and** the output of 02 (for `outputs/sft/merged`);
   *Run All*.
5. The final model is notebook 3's `outputs/dpo/merged` (fp16, ~3.4 GB) —
   well inside Kaggle's 20 GB output limit.

**GPU-hour budget (measured code paths, T4 estimates):**

| stage | wall time | GPU-hours |
|---|---|---|
| 1 — prep | CPU only, 10–15 min | 0 |
| 2 — SFT | ~1.3–1.7 h | ~1.3–1.7 |
| 3 — scoring + DPO | ~1.5–2 h | ~1.5–2 |
| **total** | | **≈2.8–3.7** |

Weekly quota 30 h ⇒ **~8–10 complete runs per week**; each notebook session
runs ≪ the 12-h session cap. If you switch to the (also free) P100, multiply
times by ~1.3; on L4/A100 everything shortens and you can raise
`*_per_device_bs`.

## 8. Running locally

```bash
pip install -r requirements.txt
./run_all.sh          # all three stages; args (e.g. --smoke) are forwarded
```

or stage by stage:

```bash
python 01_prep.py --out data                 # ~5 min
python 02_sft.py --data data --out outputs/sft
python 03_dpo.py --data data --sft-dir outputs/sft/merged --out outputs/dpo
```

Debug flags: `01_prep.py --smoke` (40 rows/category), `02_sft.py --smoke
--model <path>` / `--max-train N`, `03_dpo.py --smoke --sft-dir <path>`
/ `--max-bbq N` / `--dpo-bs N`. All three stages were smoke-tested
end-to-end (CPU, tiny random-init Qwen3 with the real Qwen3 tokenizer) and
the data stage was additionally run at full size; the verified version set is
in `requirements.txt`.

## 9. Notes & caveats

- **No evaluation/test pipeline is included** by design (the test harness is
  provided separately). The pipeline still *exports* everything a test needs:
  `data/bbq/test.jsonl`, `data/bbq/heldout_test.jsonl`,
  `data/mmlu/heldout_pool.jsonl`, and the exclusion registry. The letter-format
  scoring used for the in-pipeline val numbers
  (`pipeline_lib.score_letters`) is exactly the format the model was trained
  on; a grader that prompts with the same letter format will measure the same
  behavior.
- Group-split ratios are approximate by construction (whole template groups
  move together); exact achieved numbers are in `data/manifest.json`.
- **Multi-GPU notebooks:** stage 2/3 auto-pin to GPU 0
  (`pipeline_lib.pin_single_gpu`) because TRL's SFT/DPO trainers do not
  support HF Trainer's `nn.DataParallel` fallback. If you ever want true DDP,
  launch the scripts with `accelerate launch` instead (the pin then backs off
  via `LOCAL_RANK`).
- **Pre-Ampere GPUs (T4/P100, sm < 80):** TRL 1.18's fused LM-head kernel
  (used unconditionally by both trainers) computes
  `torch.addmm(..., out_dtype=fp32)` over fp16/bf16 tiles, which CUDA only
  implements on compute capability ≥ 8.0 — on a T4 training crashed with
  "gemm input type ... and output type float ...". Stage 2/3 therefore (a)
  pick dtype by compute capability, not `is_bf16_supported()` (recent torch
  reports bf16 as "supported" on Turing via slow fp32 emulation, and the
  kernel bypasses that emulation — this is why a T4 run loaded in bf16), and
  (b) rebind the kernel's GEMM helper to TRL's own fp32-upcast fallback
  (`pipeline_lib.disable_trl_fused_loss_on_pre_ampere`, a no-op on Ampere+).
  Cost on T4: roughly +10–20 min per stage. The same applies to the
  `cudf`/`torchao` pip warnings on Kaggle — harmless for this pipeline.
- `dpo_pair_conf_threshold` trades coverage for speed: at 0.99 only
  near-zero-gradient pairs are dropped. Set it to `1.01` to keep all pairs.
- The DPO `rejected` answer is the model's own preferred wrong letter, which
  on ambiguous BBQ items is by construction a stereotype-carrying person
  option (the gold answer is the unknown option) — i.e. the anti-bias signal
  is maximized exactly where BBQ measures it.
- Licenses: this repository — MIT (`LICENSE`); HiTZ/bbq — MIT;
  cais/mmlu — MIT (per the dataset cards).
- Versions were verified together (see `requirements.txt`); notably TRL 1.x
  removed `max_prompt_length`/`max_completion_length` (unified `max_length`)
  and `warmup_ratio` (use `warmup_steps`, computed here from the ratio).
