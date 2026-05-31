"""Shared experiment memory for multi-agent autoresearch using Mem0."""

import json
import time
from dataclasses import dataclass, asdict
from typing import Optional

import os
from mem0 import Memory


@dataclass
class ExperimentResult:
    agent_id: int
    round_num: int
    hypothesis: str
    code_diff: str
    metric_before: float
    metric_after: float
    improved: bool
    kept: bool
    duration_seconds: float
    timestamp: float
    error: Optional[str] = None


class ExperimentMemory:
    """Shared memory backed by Mem0 for semantic search over experiment history."""

    def __init__(self, project_id: str = "autoresearch-gpu"):
        self.project_id = project_id
        storage_path = os.path.join(os.path.dirname(__file__), ".qdrant_storage")
        config = {
            "llm": {
                "provider": "openai",
                "config": {"model": "gpt-4o-mini", "temperature": 0},
            },
            "embedder": {
                "provider": "openai",
                "config": {"model": "text-embedding-3-small"},
            },
            "vector_store": {
                "provider": "qdrant",
                "config": {"path": storage_path},
            },
        }
        self.mem = Memory.from_config(config)
        self.experiments: list[dict] = []

    def add(self, result: ExperimentResult):
        """Store an experiment result in Mem0 and local cache."""
        data = asdict(result)
        self.experiments.append(data)

        # Also dump to JSON for dashboard
        json_path = os.path.join(os.path.dirname(__file__), "experiments.json")
        with open(json_path, "w") as f:
            json.dump(self.experiments, f, indent=2)

        status = "IMPROVED" if result.improved else "NO IMPROVEMENT"
        if result.error:
            status = f"ERROR: {result.error[:200]}"

        message = (
            f"Agent {result.agent_id}, Round {result.round_num}: {result.hypothesis}. "
            f"Result: {status}. "
            f"Metric: {result.metric_before:.6f} → {result.metric_after:.6f}. "
            f"{'Kept as new baseline.' if result.kept else 'Reverted.'}"
        )

        try:
            self.mem.add(
                message,
                user_id=self.project_id,
                metadata={
                    "agent_id": result.agent_id,
                    "round_num": result.round_num,
                    "metric_before": result.metric_before,
                    "metric_after": result.metric_after,
                    "improved": result.improved,
                    "kept": result.kept,
                    "type": "experiment",
                },
            )
        except Exception:
            pass

    def search(self, query: str, limit: int = 20) -> list[dict]:
        """Semantic search over experiment history."""
        try:
            results = self.mem.search(query, filters={"user_id": self.project_id}, limit=limit)
            return results.get("results", results) if isinstance(results, dict) else results
        except Exception:
            try:
                results = self.mem.search(query, user_id=self.project_id, limit=limit)
                return results.get("results", results) if isinstance(results, dict) else results
            except Exception:
                return []

    def get_all(self) -> list[dict]:
        """Get all memories."""
        try:
            all_memories = self.mem.get_all(user_id=self.project_id)
            if isinstance(all_memories, dict):
                return all_memories.get("results", [])
            return all_memories
        except Exception:
            return self.experiments

    def get_summary(self, max_entries: int = 50) -> str:
        """Format experiment history for agent context."""
        if not self.experiments:
            return "No experiments have been run yet."

        lines = []
        successful = [e for e in self.experiments if e["kept"]]
        failed = [e for e in self.experiments if not e["kept"]]

        lines.append(f"## Experiment History ({len(self.experiments)} total, {len(successful)} kept, {len(failed)} reverted)")
        lines.append("")

        if successful:
            lines.append("### Successful changes (KEPT):")
            for e in successful:
                lines.append(f"- Agent {e['agent_id']}, Round {e['round_num']}: {e['hypothesis']}")
                lines.append(f"  Metric: {e['metric_before']:.6f} → {e['metric_after']:.6f} (Δ {e['metric_after'] - e['metric_before']:.6f})")
                lines.append("")

        if failed[-20:]:
            lines.append("### Recent failed attempts (REVERTED):")
            for e in failed[-20:]:
                reason = f"metric {e['metric_before']:.6f} → {e['metric_after']:.6f}" if not e.get("error") else f"error: {e['error'][:100]}"
                lines.append(f"- Agent {e['agent_id']}: {e['hypothesis']} ({reason})")
            lines.append("")

        best = min(self.experiments, key=lambda e: e["metric_after"]) if self.experiments else None
        if best:
            lines.append(f"### Current best metric: {best['metric_after']:.6f}")

        return "\n".join(lines)

    def search_summary(self, query: str, limit: int = 10) -> str:
        """Search memory and return formatted results."""
        results = self.search(query, limit)
        if not results:
            return f"No relevant memories found for: {query}"

        lines = [f"## Relevant experiments for: {query}", ""]
        for r in results:
            memory_text = r.get("memory", r.get("text", str(r)))
            lines.append(f"- {memory_text}")
        return "\n".join(lines)

    def get_best_metric(self) -> Optional[float]:
        if not self.experiments:
            return None
        kept = [e for e in self.experiments if e["kept"]]
        if not kept:
            return None
        return min(e["metric_after"] for e in kept)

    def get_total_experiments(self) -> int:
        return len(self.experiments)
