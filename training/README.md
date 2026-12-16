# 4-Spark Parallel DSpark Self-Distillation & CF_MLP Recalibration

When serving an abliterated or fine-tuned variant of `DeepSeek-V4.1-Flash-1017` (such as Keys' `wo_b` layers 10–35 overlay), the hidden-state representation entering the 3 DSpark drafter blocks (`mtp.0`–`mtp.2`) rotates slightly. Adapting only the input bridge (`main_proj` + `wkv` + `norms`, 12 tensors) with fixed shipped `F8_E8M0` scales and a direct top-1 acceptance margin loss improves both exact and Wave-3 relaxed acceptance **losslessly** (verify still enforces exact target semantics).

## Pipeline Overview

1. **Generate Diverse On-Policy Corpus (`gen_corpus.py`):**
   Collects ~460 diverse coding, math, reasoning, prose, and tool-calling sequences (~555K tokens) from live Pico v2:
   ```bash
   python3 training/gen_corpus.py --out ~/dspark-train/corpus.jsonl
   ```

2. **Dump Exact Main-Model Features (`dump_features.py`):**
   Temporarily start Pico with `DSGB10_FEAT_DUMP=/path/to/feats` **and `--exact`** (so CED does not skip layers 20–39 during prefill) and stream the corpus to save `(tokens, main_hidden[L37..39], yraw[L39])`:
   ```bash
   python3 training/dump_features.py --corpus ~/dspark-train/corpus.jsonl
   ```

3. **Train Across All 4 DGX Sparks in Parallel (`train_dspark.py`):**
   Stop Pico while training so all 4 GB10 GPUs are free. Run `nvcr.io/nvidia/pytorch:26.07-py3` across the 4 Sparks to sweep targeted recipes (winning recipe: `main_proj` + `wkv` + `norms`, fixed `F8_E8M0` scales via FP8 STE, top-1 margin + light KL loss, half-strength blend `α=0.50`):
   - **Held-out validation result (46 sequences, 556K-token dump):**
     - Exact accept length: `2.1024 → 2.1132 (+0.0109)` (prose `1.211 → 1.228`, `1.236 @ α=1.0`)
     - Wave-3 relaxed accept length: `2.7714 → 2.7790 (+0.0076)`
     - Validation KL: `1.9460 → 1.9361`

4. **Convert & Deploy External Drafter Weights (`1.89 GiB`/rank):**
   Merge the 12 updated `mtp.*` tensors into a clean safetensors directory, convert per rank with `dsw_convert --no-coverage --only mtp.`, distribute `dspark-ablit-rank{0..3}.mtp.dsw` to `~/dsgb10/weights/` on ranks 0–3, and set `DRAFT_WEIGHTS_TEMPLATE="$HOME/dsgb10/weights/dspark-ablit-rank{rank}.mtp.dsw"` in `.env`.

5. **Recalibrate Wave-3 Confidence MLP Gate (`train_cfmlp.py`):**
   Collect live solo anchors with `DSGB10_STEP_LOG` and train a 1384-float32 `15→64→5` residual MLP (`cfmlp_wave3.bin`, included in repo root; cuts Val BCE from `0.5924 → 0.3709`, **−37.4%**):
   ```bash
   python3 training/train_cfmlp.py --log ~/dspark-train/step_log_wave3.jsonl --out ./cfmlp_wave3.bin
   ```

> **Tip:** After training, delete temporary feature dumps (`~/dspark-train/feats`, intermediate `.safetensors`) from rank 0 so Linux page cache does not eat into the `12.00 GiB` RAM session store.
