# Harness Engineering Can Make Small Language Models Explore Like Large Language Models

Reproduction repo for the paper by Natnael G. Mengistu and Amanuel Gizachew Abebe.

On ExploreBench, a benchmark built from how human analysts work through data,
the Axum harness gets Gemma 4 31B to cover 51.9% of the human move space,
against 30.2% for the best baseline (Codex) on the same model. That aggregate
pools every worker count from 1 to 20, so the controlled result is the scaling
curve: coverage rises from 33.2% at one worker to 64.7% at fifteen, saturating
after three, and it survives a union-of-k repeated-sampling control at matched
token budgets. Five independent Codex runs union to 41.9% at 0.94M tokens;
Axum at five workers reaches 56.1% at 1.07M.

A second, descriptive comparison runs the same baselines on MiniMax M3, a model
with roughly 14x the total parameter count. Axum with the 31B model covers more
of the move space than the strongest baseline on MiniMax M3 (51.9% vs 44.4%)
at lower estimated cost ($0.24 vs $1.21 per run, 5.1x). Because that comparison
changes model and harness together, the paper reports it as descriptive rather
than as evidence that harness design substitutes for model scale.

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

To build the paper PDF: `cd paper && pdflatex axum_paper.tex`, three passes, the
third fills in the page range in the header. The paper uses the `jmlr` class in
PMLR mode, so run `tlmgr install jmlr` once, or compile on Overleaf.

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
paper/                      PMLR camera-ready source, .bbl and figures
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

Coverage moves are matched on the level-2 subcategory label. Path matching
(category/subcategory) is not used because the level-1 assignment differs
between the human-extraction and harness-extraction sides for three labels,
which is a taxonomy defect rather than a difference in behaviour.

## Controls in the paper

Two controls in the paper are computed from the runs in this database, so they
can be re-derived without new experiments:

- **Union-of-k repeated sampling.** The union of moves over every k-subset of
  the five per-dataset baseline runs, compared against Axum at matched token
  budgets. This is the direct test of whether orchestration adds coverage
  beyond sampling the same agent several times.
- **Role ablations.** The goal-holder removed entirely (64.2% -> 54.9%,
  Welch t = 5.09) and the advisor removed (56.2% -> 54.4%, t = 0.79), on
  Framingham at the same worker budget.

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
the paper's cost headline ($0.24 vs $1.21); run totals drive Figure 3's
x-axis. OpenCode has no token accounting and is excluded from cost figures.

## Limits

The notebook recomputes Figures 1-18 from the database. Nine supplementary
figures display from pre-rendered PNGs; their analysis scripts are not in
this repo. ExploreBench's outputs ship here, but the pipeline that mined
Kaggle notebooks and papers to build them does not.

Correctness of the analyses was not evaluated, and neither was correctness of
subcategory assignment: extraction verifies that a quoted evidence span exists
in the source, but not that the move was tagged into the right category.

## AI tool usage

Most of the harness scaffolding was built with OpenCode and Pi, running
Ollama Cloud models (DeepSeek V4 Flash, Kimi K2.6, GLM 5.2).

## Citation

```bibtex
@inproceedings{mengistu2026harness,
  title     = {Harness Engineering Can Make Small Language Models Explore Like Large Language Models},
  author    = {Mengistu, Natnael G. and Abebe, Amanuel Gizachew},
  booktitle = {1st Workshop on Small Language Models for Agentic Systems (SLM-Agents) at NeurIPS 2026},
  series    = {Proceedings of Machine Learning Research},
  volume    = {351},
  year      = {2026},
  note      = {To appear}
}
```

Volume and page numbers get filled in once the PMLR proceedings are live.
