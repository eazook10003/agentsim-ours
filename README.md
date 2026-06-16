# agentsim-ours

Our additions on top of **JishDas/agentSimulator** — feeding our HotpotQA
multi-agent system into the latency simulator.

> These are ONLY our new files. The base simulator is a separate repo
> (`https://github.com/JishDas/agentSimulator`). To reconstruct the full setup:
>
> 1. `git clone https://github.com/JishDas/agentSimulator`
>    (base commit at backup time: `62d3266d362b12f63e1e8bb7b1b4ce84b29e30f1`)
> 2. `git submodule update --init --recursive` (GenZ)
> 3. Copy these files into the clone (same relative paths).
> 4. Build an isolated venv with GenZ deps (seaborn/matplotlib/IPython/plotly/plotnine/scipy/...).
> 5. Run `python ours_hotpotqa/make_summaries.py` then `python ours_hotpotqa/predict.py`.

## Files

| Path | Role |
|---|---|
| `configs/hw/a40_tp1.yaml` | A40 hardware spec (documentation; not auto-read by sim) |
| `profiles/corrections.json` | correction factors (empty → ×1.0, no calibration yet) |
| `profiles/hotpotqa/*.summary.json` | per-role profiles generated from our bench data |
| `ours_hotpotqa/make_summaries.py` | bench_<job>.jsonl → summary.json converter |
| `ours_hotpotqa/predict.py` | runs prediction; saves results/hotpotqa/prediction.json |
| `ours_hotpotqa/a40_genz.py` | A40 GenZ adapter (overrides hardcoded A5000 specs) |
| `results/hotpotqa/prediction.json` | latest predicted vs measured |

Status: hybrid prediction (GenZ base_ms × measured calls + measured tool_ms).
Gap vs measured ~6× (serving/contention not modeled). Next: fit corrections.
