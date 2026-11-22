# Qwen3_Antibias_Pipeline_1.7B
A single-epoch **SFT → single-epoch DPO** pipeline that reduces demographic bias (as measured on the BBQ benchmark) while preserving general knowledge (MMLU), built for **Qwen/Qwen3-1.7B** and sized to run inside **Kaggle's free weekly 30 GPU-hours** (total ≈ **3 GPU-hours** for one full run, on a free T4 x2 session — see the budget table in §7).
