# Pico v2 Nighttime Dreaming (`pico-dream`)

Three-tier overnight self-improvement for 4x NVIDIA DGX Spark (`DeepSeek-V4.1-Flash`).

| Tier | Default? | Downtime? | Weight Risk | What It Does |
|---:|---|---|---|---|
| **Tier 1** | Included in Tier 2 | **Zero** | **0%** | Consolidates daily scrubbed traces into episodic memory & durable facts; pre-warms top recurring KV prefixes |
| **Tier 2** | **YES (DEFAULT)** | **Zero** | **0% (100% lossless)** | Runs Tier 1 + specializes `DSGB10_CF_MLP` on your real prompt distribution; shadow-gated promotion across `spark1..4` |
| **Tier 3** | **Opt-In Only** | **Yes** *(nightly maintenance window)* | **Strict Canary-Gated** | Runs Tier 1 + Tier 2 + trains isolated rank-16 stem LoRA on verified trajectories + 50% anti-forgetting anchor replay; **base weights stay read-only**; promotes ONLY if API (20/20) + KL + IQ Canary pass, else automatic rollback |

## Quick Start

```bash
# Inspect status (creates ~/dsgb10/dreaming.toml defaulting to Tier 2)
python3 dreaming/pico_dream.py status

# Run default Tier 2 (zero downtime, 100% lossless)
python3 dreaming/pico_dream.py run

# Opt into Tier 3 (explicit maintenance-window acknowledgement required!)
python3 dreaming/pico_dream.py run --tier 3 --accept-downtime-window

# Instant rollback to previous CF-MLP / clean base model
python3 dreaming/pico_dream.py rollback

# Install nightly 02:30 systemd user timer
python3 dreaming/pico_dream.py install-schedule
```
