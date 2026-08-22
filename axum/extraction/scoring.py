"""
Scores agent moves against the benchmark's population table.

Mirrors the benchmark's scoring/scoring.go:
- Reads the population table (human analyst ground truth)
- Compares an AI agent's moves against it
- Produces a coverage overlap score

Mirrors the benchmark repo at internal/scoring/scoring.go.
"""
import os
import sys
import json
import sqlite3
from typing import List, Dict, Optional
from dataclasses import dataclass, asdict


@dataclass
class AgentMove:
    """A move extracted from an agent's execution trace."""
    category: str
    subcategory: Optional[str]
    move_label: str
    evidence_span: str = ""
    is_plot: bool = False
    span_verified: bool = True


@dataclass
class AgentTrace:
    """Full trace of an agent's actions on a dataset."""
    agent_name: str
    dataset_id: str
    moves: List[AgentMove]


@dataclass
class SubcategoryScore:
    """Score for a single subcategory."""
    subcategory: str
    category: str
    human_coverage_pct: float
    agent_performed: bool
    total_human_sources: int
    sources_with_move: int


@dataclass
class DatasetScore:
    """Aggregate score for a single dataset."""
    dataset_id: str
    dataset_name: str
    agent_name: str
    total_subcategories: int
    agent_matched: int
    coverage_score: float  # agent_matched / total_subcategories * 100
    plot_score: float      # did agent visualize?
    weighted_score: float  # weighted by human coverage importance
    subcategory_scores: List[SubcategoryScore] = None
    statistically_thin: bool = False


@dataclass
class Leaderboard:
    """Scores across multiple datasets and/or agents."""
    scores: List[DatasetScore]
    summary: Dict  # mean scores


class Scorer:
    """Scorer that reads the population table and scores agent traces against it."""

    def __init__(self, benchmark_db_path: str):
        """Initialize with path to the benchmark database (data/explorebench.db)."""
        self.db_path = benchmark_db_path

    def score_dataset(self, trace: AgentTrace) -> DatasetScore:
        """Score a single agent trace against the population for a dataset."""
        pop_rows = self._get_population(trace.dataset_id)
        if not pop_rows:
            raise ValueError(
                f"No population data for dataset {trace.dataset_id} — "
                f"run population computation first"
            )

        dataset_name = self._get_dataset_name(trace.dataset_id)

        agent_subcats = set()
        agent_plots = False
        for m in trace.moves:
            if m.subcategory:
                agent_subcats.add(m.subcategory)
            if m.is_plot:
                agent_plots = True

        scores = []
        matched = 0
        total_weight = 0.0
        weighted_match = 0.0
        thin_count = 0

        for pop in pop_rows:
            performed = pop["subcategory"] in agent_subcats
            ss = SubcategoryScore(
                subcategory=pop["subcategory"],
                category=pop["category"],
                human_coverage_pct=pop["coverage_pct"],
                agent_performed=performed,
                total_human_sources=pop["total_sources"],
                sources_with_move=pop["sources_with_move"],
            )
            scores.append(ss)

            if performed:
                matched += 1
                weighted_match += pop["coverage_pct"]
            total_weight += pop["coverage_pct"]

            if pop["statistically_thin"]:
                thin_count += 1

        coverage_score = (matched / len(pop_rows) * 100) if pop_rows else 0.0
        weighted_score = (weighted_match / total_weight * 100) if total_weight > 0 else 0.0
        plot_score = 100.0 if agent_plots else 0.0

        scores.sort(key=lambda s: s.human_coverage_pct, reverse=True)

        return DatasetScore(
            dataset_id=trace.dataset_id,
            dataset_name=dataset_name,
            agent_name=trace.agent_name,
            total_subcategories=len(pop_rows),
            agent_matched=matched,
            coverage_score=coverage_score,
            plot_score=plot_score,
            weighted_score=weighted_score,
            subcategory_scores=scores,
            statistically_thin=thin_count > len(pop_rows) / 2,
        )

    def score_trace_file(self, path: str) -> DatasetScore:
        """Score an agent trace from a JSON file."""
        with open(path) as f:
            data = json.load(f)

        trace = AgentTrace(
            agent_name=data.get("agent_name", "unknown"),
            dataset_id=data.get("dataset_id", ""),
            moves=[AgentMove(**m) for m in data.get("moves", [])],
        )

        if not trace.dataset_id:
            raise ValueError("Trace missing dataset_id")

        return self.score_dataset(trace)

    def score_multiple_traces(self, paths: List[str]) -> Leaderboard:
        """Score multiple trace files and produce a leaderboard."""
        scores = []
        for p in paths:
            try:
                score = self.score_trace_file(p)
                scores.append(score)
            except Exception as e:
                print(f"Warning: skip {p}: {e}")

        summary = {}
        if scores:
            total_cov = sum(s.coverage_score for s in scores)
            total_plot = sum(s.plot_score for s in scores)
            total_weighted = sum(s.weighted_score for s in scores)
            n = len(scores)
            summary = {
                "agent_name": scores[0].agent_name,
                "datasets_scored": n,
                "mean_coverage_score": total_cov / n,
                "mean_plot_score": total_plot / n,
                "mean_weighted_score": total_weighted / n,
            }

        return Leaderboard(scores=scores, summary=summary)

    def _get_population(self, dataset_id: str) -> List[Dict]:
        """Get population rows for a dataset from the benchmark database."""
        if not os.path.exists(self.db_path):
            return []

        conn = sqlite3.connect(self.db_path)
        conn.row_factory = sqlite3.Row
        cursor = conn.cursor()

        cursor.execute("""
            SELECT subcategory, category, total_sources, sources_with_move,
                   coverage_pct, statistically_thin
            FROM population
            WHERE dataset_id = ?
            ORDER BY category, subcategory
        """, (dataset_id,))

        results = [dict(row) for row in cursor.fetchall()]
        conn.close()
        return results

    def _get_dataset_name(self, dataset_id: str) -> str:
        """Get dataset display name from the benchmark database."""
        if not os.path.exists(self.db_path):
            return dataset_id

        conn = sqlite3.connect(self.db_path)
        cursor = conn.cursor()

        cursor.execute(
            "SELECT display_name FROM datasets WHERE id = ?",
            (dataset_id,)
        )
        row = cursor.fetchone()
        conn.close()

        return row[0] if row else dataset_id

    def print_summary(self, score: DatasetScore, file=None):
        """Print a human-readable summary of a dataset score."""
        out = file or sys.stdout

        print(f"\n{score.dataset_name} ({score.dataset_id}):", file=out)
        print(f"  Agent: {score.agent_name}", file=out)
        print(
            f"  Coverage score: {score.coverage_score:.1f}% "
            f"({score.agent_matched}/{score.total_subcategories} subcategories matched)",
            file=out,
        )
        print(
            f"  Weighted score: {score.weighted_score:.1f}% "
            f"(weighted by human coverage importance)",
            file=out,
        )
        print(
            f"  Plot score: {score.plot_score:.1f}% "
            f"(visualization before concluding)",
            file=out,
        )
        if score.statistically_thin:
            print(
                "  ⚠ Statistically thin population — scores may be unreliable",
                file=out,
            )

        matched = [s for s in (score.subcategory_scores or []) if s.agent_performed]
        missed = [s for s in (score.subcategory_scores or []) if not s.agent_performed]

        print(f"\n  Top matched moves ({len(matched)}):", file=out)
        for i, s in enumerate(matched[:10]):
            print(f"    ✓ {s.subcategory} ({s.human_coverage_pct:.1f}% human coverage)", file=out)
        if len(matched) > 10:
            print(f"    ... and {len(matched) - 10} more", file=out)

        print(f"\n  Top missed moves ({len(missed)}):", file=out)
        for i, s in enumerate(missed[:10]):
            print(
                f"    ✗ {s.subcategory} ({s.human_coverage_pct:.1f}% human coverage, "
                f"{s.sources_with_move} sources)",
                file=out,
            )
        if len(missed) > 10:
            print(f"    ... and {len(missed) - 10} more", file=out)

    def export_json(self, leaderboard: Leaderboard) -> str:
        """Export leaderboard as JSON."""
        return json.dumps(
            {
                "scores": [asdict(s) for s in leaderboard.scores],
                "summary": leaderboard.summary,
            },
            indent=2,
            default=str,
        )
