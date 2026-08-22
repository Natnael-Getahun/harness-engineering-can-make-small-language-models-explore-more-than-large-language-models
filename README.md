# Harness Engineering Can Make Small Language Models Explore More than Large Language Models

Reproduction repo for the paper by Natnael G. Mengistu.

On ExploreBench, a benchmark built from how human analysts work through data,
the Axum harness gets Gemma 4 31B to cover 51.9% of the human move space.
The best baseline (Codex) on the same model covers 30.2%. Axum with the 31B
model also beats the best baseline running MiniMax M3, a model with roughly
14x the parameters (44.4%), at $0.24 per run versus $0.60.

This repo ships everything to verify those numbers and regenerate every
figure: the results database, the human reference population, all three task
datasets, the figure-generating notebook, and the harness code.

## Quickstart

```bash
pip install -r requirements.txt
python verify_reproduction.py
jupyter notebook notebooks/final_analysis.ipynb
```

`verify_reproduction.py` recomputes 18 claims from the paper (coverage means,
the Arm A sweep, cost comparison). All should print PASS. No API keys, no
network. A few minutes.

To build the paper PDF: `cd paper && pdflatex axum_paper.tex && pdflatex axum_paper.tex`. Standard LaTeX packages only, no conference style file.

## Repo layout

```
data/axum_research.db       255 runs (42 MB; full 301 MB DB available via
                            scripts/download_full_db.sh)
data/explorebench.db        Human reference population (3.7 MB)
data/datasets/              Three task datasets + anonymized versions + map
figures/                    Pre-rendered figures; the notebook regenerates here
notebooks/final_analysis.ipynb
verify_reproduction.py      Recomputes the paper's headline numbers
axum/                       The harness package
  main.py                   Experiment entry point (--full-matrix)
  run_matrix.py             The 255-run matrix and resume logic
  model_config.py           Model ids, thinking level, context limits
  llm_provider.py           Ollama Cloud client, retries, think=high injection
  pricing.py                Per-model token rates for cost accounting
  COMMANDMENTS.md           Instruction sheet every harness received (SHA-256
                            hash stored in each run row for provenance)
  agents/                   Moira, Kratos, Delphi, Daemon
  harness_runners/          One runner per harness, CLI setup, thinking proxy
  extraction/               Move extraction and coverage scoring
  taxonomy/move_schema.py   Static move taxonomy (42 categories, 163 subcats)
  db/                       Schema and live DB writer
tests/                      Four test files, all use temp databases
scripts/                    link_paper_figures.sh, download_full_db.sh,
                            recover_opencode_extraction.py
docs/taxonomy.md            Move taxonomy reference
paper/                      LaTeX source and linked figures
results/                   Where new runs land on re-run
```

## The experiment

255 runs = 135 Axum + 120 baseline.

- Axum: 9 daemon configs (auto, n=1..5, 10, 15, 20) x 3 datasets x 5 repeats,
  all on Gemma 4 31B.
- Baselines: {Claude Code, Codex, OpenCode, Pi} x {Gemma 4 31B, MiniMax M3}
  x 3 datasets x 5 repeats.

Each run gives an agent one of three datasets (Framingham, mtcars, Ames
Housing) with anonymized column names, then scores which human reference
moves the agent performed. Coverage drops trivial moves (imports, previews,
exports) and excludes moves performed by fewer than 3 human analysts.

Per dataset: Axum covers 49.9% / 64.3% / 41.6% vs baselines at 28.8% /
38.2% / 27.1%.

## The shipped database

The full DB was 301 MB. 284 MB of that was raw CLI transcripts and 22 MB
was execution stdout/stderr, none of which the notebook or verify script
reads. The shipped 42 MB copy has all 255 runs, 155,853 moves, 28,758 LLM
calls, 20,209 code executions, and 3,506 daemon lifecycle records. For raw
transcripts: `bash scripts/download_full_db.sh`.

## Re-running experiments

Costs real money, takes days. Needs `OLLAMA_API_KEY` and the four CLI agents
(`claude`, `codex`, `opencode`, `pi`).

```bash
python axum/main.py --full-matrix --db-path /tmp/my_runs.db
```

`--full-matrix` resumes if interrupted (skips completed run_ids). The Ollama
Pro tier caps at 3 concurrent instances, so high-n Axum configs queue and
average 43 minutes vs 23 at low n.

Two token accountings exist by design: per-call sums from `agent_calls` give
the paper's cost headline ($0.24 vs $0.60); run totals drive Figure 3's
x-axis. OpenCode has no token accounting and is excluded from cost figures.

## Limits

The notebook recomputes Figures 1-18 from the database. Nine supplementary
figures display from pre-rendered PNGs; their analysis scripts are not in
this repo. ExploreBench's outputs ship here, but the pipeline that mined
Kaggle notebooks and papers to build them does not.

## AI tool usage

Most of the harness scaffolding was built with OpenCode and Pi, running
Ollama Cloud models (DeepSeek V4 Flash, Kimi K2.6, GLM 5.2).

## Citation

```bibtex
@inproceedings{mengistu2026harness,
  title     = {Harness Engineering Can Make Small Language Models Explore
               More than Large Language Models},
  author    = {Mengistu, Natnael G.},
  year      = {2026}
}
```