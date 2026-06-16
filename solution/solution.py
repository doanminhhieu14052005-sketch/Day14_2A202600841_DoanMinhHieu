"""
Day 14 — AI Evaluation & Benchmarking Pipeline
AICB-P1: AI Practical Competency Program, Phase 1

Key concepts from lecture:
    - Evaluation = Scientific Method for AI (Hypothesis → Experiment → Measure → Conclude → Iterate)
    - 4 nhóm metrics: Task Completion, Answer Quality, RAG-Specific, Business
    - RAG pipeline metrics: Context Recall → Context Precision → Faithfulness → Answer Relevancy
    - LLM-as-Judge: rubric scoring 1-5, detect bias (positional, verbosity, self-preference)
    - Golden dataset: stratified sampling (5 Easy + 7 Medium + 5 Hard + 3 Adversarial)
    - Failure taxonomy: hallucination, irrelevant, incomplete, off_topic, refusal
    - 5 Whys method for root cause analysis
    - CI/CD integration: eval as quality gate (score < threshold = block deploy)
    - Continuous Improvement Loop: Evaluate → Analyze → Improve → Augment → Repeat
"""

from __future__ import annotations

import json
import re
from dataclasses import dataclass, field
from typing import Any, Callable


# ---------------------------------------------------------------------------
# Task 1 — Data Models (Golden Dataset + Evaluation Results)
# ---------------------------------------------------------------------------

@dataclass
class QAPair:
    """A question-answer pair for evaluation (part of the Golden Dataset)."""
    question: str
    expected_answer: str
    context: str = ""
    metadata: dict = field(default_factory=dict)
    retrieved_contexts: list = field(default_factory=list)


@dataclass
class EvalResult:
    """Evaluation result for a single Q&A pair."""
    qa_pair: QAPair
    actual_answer: str
    faithfulness: float
    relevance: float
    completeness: float
    passed: bool
    failure_type: str | None = None
    context_precision: float | None = None
    context_recall: float | None = None

    def overall_score(self) -> float:
        """Mean of faithfulness, relevance and completeness."""
        return (self.faithfulness + self.relevance + self.completeness) / 3.0


# ---------------------------------------------------------------------------
# Task 2 — RAGAS Evaluator (Simplified word-overlap heuristic)
# ---------------------------------------------------------------------------

STOPWORDS: set[str] = {
    "a", "an", "the", "is", "are", "was", "were", "be", "been", "being",
    "of", "in", "on", "at", "to", "for", "with", "as", "by", "and", "or",
    "it", "its", "this", "that", "these", "those", "from", "into", "than",
}


def _tokenize(text: str) -> set[str]:
    """Lowercase word tokenization, ignoring punctuation and stopwords."""
    if not text:
        return set()
    tokens = re.findall(r"\b\w+\b", text.lower())
    return {t for t in tokens if t not in STOPWORDS}


def _clamp(x: float) -> float:
    """Clamp a value to the [0.0, 1.0] range."""
    return max(0.0, min(1.0, x))


class RAGASEvaluator:
    """Evaluates RAG pipeline outputs using RAGAS-inspired word-overlap heuristics."""

    def evaluate_faithfulness(self, answer: str, context: str) -> float:
        """|answer ∩ context| / |answer|. 1.0 if answer is empty."""
        answer_tokens = _tokenize(answer)
        if not answer_tokens:
            return 1.0
        context_tokens = _tokenize(context)
        overlap = len(answer_tokens & context_tokens)
        return _clamp(overlap / len(answer_tokens))

    def evaluate_relevance(self, answer: str, question: str) -> float:
        """|answer ∩ question| / |question|. 1.0 if question is empty."""
        question_tokens = _tokenize(question)
        if not question_tokens:
            return 1.0
        answer_tokens = _tokenize(answer)
        overlap = len(answer_tokens & question_tokens)
        return _clamp(overlap / len(question_tokens))

    def evaluate_completeness(self, answer: str, expected: str) -> float:
        """|answer ∩ expected| / |expected|. 1.0 if expected is empty."""
        expected_tokens = _tokenize(expected)
        if not expected_tokens:
            return 1.0
        answer_tokens = _tokenize(answer)
        overlap = len(answer_tokens & expected_tokens)
        return _clamp(overlap / len(expected_tokens))

    # -----------------------------------------------------------------------
    # Task 2b — Retrieval-side metrics (evaluate the GET-CONTEXT step)
    # -----------------------------------------------------------------------

    def evaluate_context_recall(self, contexts: list[str], expected: str) -> float:
        """|expected ∩ (⋃ chunks)| / |expected|. 1.0 if expected is empty."""
        expected_tokens = _tokenize(expected)
        if not expected_tokens:
            return 1.0
        union_tokens: set[str] = set()
        for chunk in contexts:
            union_tokens |= _tokenize(chunk)
        overlap = len(expected_tokens & union_tokens)
        return _clamp(overlap / len(expected_tokens))

    def evaluate_context_precision(
        self,
        contexts: list[str],
        expected: str,
        relevance_threshold: float = 0.1,
    ) -> float:
        """Rank-aware Average Precision (AP@K), like RAGAS."""
        expected_tokens = _tokenize(expected)
        if not expected_tokens:
            return 1.0
        if not contexts:
            return 0.0

        # Step 1: mark each chunk relevant if it covers >= threshold of expected.
        relevant_flags: list[int] = []
        for chunk in contexts:
            chunk_tokens = _tokenize(chunk)
            coverage = len(chunk_tokens & expected_tokens) / len(expected_tokens)
            relevant_flags.append(1 if coverage >= relevance_threshold else 0)

        total_relevant = sum(relevant_flags)
        if total_relevant == 0:
            return 0.0

        # Steps 2-3: AP@K = (1/#relevant) * Σ_k Precision@k * relevant_k
        ap_sum = 0.0
        hits = 0
        for k, rel in enumerate(relevant_flags, start=1):
            if rel:
                hits += 1
                precision_at_k = hits / k
                ap_sum += precision_at_k
        return _clamp(ap_sum / total_relevant)

    def run_full_eval(
        self,
        answer: str,
        question: str,
        context: str,
        expected: str,
    ) -> EvalResult:
        """Run all three answer-side evaluations and combine into an EvalResult."""
        faithfulness = self.evaluate_faithfulness(answer, context)
        relevance = self.evaluate_relevance(answer, question)
        completeness = self.evaluate_completeness(answer, expected)

        passed = faithfulness >= 0.5 and relevance >= 0.5 and completeness >= 0.5

        failure_type: str | None = None
        if not passed:
            if faithfulness < 0.3:
                failure_type = "hallucination"
            elif relevance < 0.3:
                failure_type = "irrelevant"
            elif completeness < 0.3:
                failure_type = "incomplete"
            else:
                failure_type = "off_topic"

        return EvalResult(
            qa_pair=QAPair(question=question, expected_answer=expected, context=context),
            actual_answer=answer,
            faithfulness=faithfulness,
            relevance=relevance,
            completeness=completeness,
            passed=passed,
            failure_type=failure_type,
        )


# ---------------------------------------------------------------------------
# Reranking helper (used by Exercise 3.5 — boosting Context Precision)
# ---------------------------------------------------------------------------

def rerank_by_overlap(contexts: list[str], query: str) -> list[str]:
    """Sort chunks by word overlap with the query, most-overlapping first."""
    query_tokens = _tokenize(query)
    return sorted(
        contexts,
        key=lambda c: len(_tokenize(c) & query_tokens),
        reverse=True,
    )


# ---------------------------------------------------------------------------
# Task 3 — LLM Judge
# ---------------------------------------------------------------------------

class LLMJudge:
    """Uses an LLM to score AI responses according to a rubric."""

    def __init__(self, judge_llm_fn: Callable[[str], str]) -> None:
        self.judge_llm_fn = judge_llm_fn

    def score_response(
        self,
        question: str,
        answer: str,
        rubric: dict[str, Any],
    ) -> dict[str, Any]:
        """Score an AI response using the judge LLM."""
        criteria_lines = "\n".join(f"- {name}: {desc}" for name, desc in rubric.items())
        prompt = (
            "You are an impartial evaluator. Score the AI answer on each criterion "
            "from 0.0 to 1.0 and return STRICT JSON mapping criterion -> score.\n\n"
            f"Question:\n{question}\n\n"
            f"AI Answer:\n{answer}\n\n"
            f"Rubric:\n{criteria_lines}\n\n"
            'Respond ONLY with JSON, e.g. {"accuracy": 0.8}.'
        )

        raw = self.judge_llm_fn(prompt)

        scores: dict[str, float] = {}
        try:
            parsed = json.loads(raw)
            if isinstance(parsed, dict):
                for criterion in rubric:
                    value = parsed.get(criterion)
                    scores[criterion] = float(value) if value is not None else 0.5
            else:
                raise ValueError("not a dict")
        except (json.JSONDecodeError, ValueError, TypeError):
            scores = {criterion: 0.5 for criterion in rubric}

        return {"scores": scores, "reasoning": raw}

    def detect_bias(self, scores_batch: list[dict[str, Any]]) -> dict[str, Any]:
        """Detect positional, leniency and severity bias in a batch of scores."""
        all_scores: list[float] = []
        for entry in scores_batch:
            all_scores.extend(entry.get("scores", {}).values())

        avg = sum(all_scores) / len(all_scores) if all_scores else 0.0

        # Positional bias: first response consistently scores higher than the rest.
        positional_bias = False
        if len(scores_batch) >= 2:
            def _mean(entry: dict[str, Any]) -> float:
                vals = list(entry.get("scores", {}).values())
                return sum(vals) / len(vals) if vals else 0.0

            first_mean = _mean(scores_batch[0])
            rest = [_mean(e) for e in scores_batch[1:]]
            rest_mean = sum(rest) / len(rest) if rest else 0.0
            positional_bias = first_mean - rest_mean > 0.2

        return {
            "positional_bias": positional_bias,
            "leniency_bias": avg > 0.8,
            "severity_bias": avg < 0.3,
        }


# ---------------------------------------------------------------------------
# Task 4 — Benchmark Runner
# ---------------------------------------------------------------------------

class BenchmarkRunner:
    """Runs a full evaluation benchmark."""

    def run(
        self,
        qa_pairs: list[QAPair],
        agent_fn: Callable[[str], str],
        evaluator: RAGASEvaluator,
    ) -> list[EvalResult]:
        """Run all QA pairs through the agent and evaluate each result."""
        results: list[EvalResult] = []
        for pair in qa_pairs:
            answer = agent_fn(pair.question)
            result = evaluator.run_full_eval(
                answer=answer,
                question=pair.question,
                context=pair.context or "",
                expected=pair.expected_answer,
            )
            # Preserve the original QAPair (keeps metadata / retrieved_contexts).
            result.qa_pair = pair

            # If retrieved chunks are supplied, also score the retriever.
            if pair.retrieved_contexts:
                result.context_recall = evaluator.evaluate_context_recall(
                    pair.retrieved_contexts, pair.expected_answer
                )
                result.context_precision = evaluator.evaluate_context_precision(
                    pair.retrieved_contexts, pair.expected_answer
                )
            results.append(result)
        return results

    def generate_report(self, results: list[EvalResult]) -> dict[str, Any]:
        """Generate an aggregate report from evaluation results."""
        total = len(results)
        if total == 0:
            return {
                "total": 0,
                "passed": 0,
                "pass_rate": 0.0,
                "avg_faithfulness": 0.0,
                "avg_relevance": 0.0,
                "avg_completeness": 0.0,
                "failure_types": {},
            }

        passed = sum(1 for r in results if r.passed)
        failure_types: dict[str, int] = {}
        for r in results:
            if r.failure_type:
                failure_types[r.failure_type] = failure_types.get(r.failure_type, 0) + 1

        return {
            "total": total,
            "passed": passed,
            "pass_rate": passed / total,
            "avg_faithfulness": sum(r.faithfulness for r in results) / total,
            "avg_relevance": sum(r.relevance for r in results) / total,
            "avg_completeness": sum(r.completeness for r in results) / total,
            "failure_types": failure_types,
        }

    def run_regression(self, new_results: list, baseline_results: list) -> dict:
        """Compare new evaluation results against a baseline (drop > 0.05 = regression)."""
        def _avg(results: list, attr: str) -> float:
            if not results:
                return 0.0
            return sum(getattr(r, attr) for r in results) / len(results)

        metrics = ["faithfulness", "relevance", "completeness"]
        report: dict[str, Any] = {}
        regressions: list[str] = []

        for m in metrics:
            new_avg = _avg(new_results, m)
            base_avg = _avg(baseline_results, m)
            report[f"new_avg_{m}"] = new_avg
            report[f"baseline_avg_{m}"] = base_avg
            if base_avg - new_avg > 0.05:
                regressions.append(m)

        report["regressions"] = regressions
        report["passed"] = len(regressions) == 0
        return report

    def identify_failures(
        self,
        results: list[EvalResult],
        threshold: float = 0.5,
    ) -> list[EvalResult]:
        """Return EvalResults where any of the three scores is below threshold."""
        return [
            r for r in results
            if r.faithfulness < threshold
            or r.relevance < threshold
            or r.completeness < threshold
        ]


# ---------------------------------------------------------------------------
# Task 5 — Failure Analyzer
# ---------------------------------------------------------------------------

class FailureAnalyzer:
    """Analyzes failed evaluation results to identify patterns and suggest fixes."""

    def categorize_failures(self, failures: list[EvalResult]) -> dict[str, int]:
        """Count failures by failure_type."""
        counts: dict[str, int] = {}
        for f in failures:
            key = f.failure_type or "unknown"
            counts[key] = counts.get(key, 0) + 1
        return counts

    def find_root_cause(self, failure: EvalResult) -> str:
        """Suggest a root cause based on which score is lowest."""
        scores = {
            "faithfulness": failure.faithfulness,
            "relevance": failure.relevance,
            "completeness": failure.completeness,
        }
        lowest = min(scores, key=scores.get)

        # If several metrics are jointly low, treat it as a pipeline-wide issue.
        low_count = sum(1 for v in scores.values() if v < 0.3)
        if low_count >= 2:
            return "Multiple issues detected — review full pipeline"

        if lowest == "faithfulness":
            return "Context is missing or irrelevant — improve retrieval"
        if lowest == "relevance":
            return "Answer does not address the question — improve prompt clarity"
        return "Answer is missing key information — increase context window or improve generation"

    def generate_improvement_log(self, failures: list, suggestions: list[str]) -> str:
        """Generate a Markdown table logging failures and improvement actions."""
        header = (
            "| Failure ID | Type | Root Cause | Suggested Fix | Status |\n"
            "|------------|------|------------|---------------|--------|\n"
        )
        rows = []
        for i, f in enumerate(failures):
            fid = f"F{i + 1:03d}"
            ftype = f.failure_type or "unknown"
            root_cause = self.find_root_cause(f)
            fix = suggestions[i] if i < len(suggestions) else "Review and prioritize"
            rows.append(f"| {fid} | {ftype} | {root_cause} | {fix} | Open |")
        return header + "\n".join(rows)

    def generate_improvement_suggestions(self, failures: list[EvalResult]) -> list[str]:
        """Generate a prioritized list of concrete improvement suggestions."""
        if not failures:
            return []

        categories = self.categorize_failures(failures)
        suggestions: list[str] = []

        if categories.get("hallucination"):
            suggestions.append(
                "Implement a faithfulness/hallucination checker to filter claims "
                "not supported by the retrieved context"
            )
        if categories.get("incomplete"):
            suggestions.append(
                "Increase chunk size / top-k in the RAG pipeline and add few-shot "
                "examples of complete answers to reduce context fragmentation"
            )
        if categories.get("irrelevant") or categories.get("off_topic"):
            suggestions.append(
                "Improve prompt clarity and add intent/routing detection so the agent "
                "stays on the question"
            )

        # Always provide generic, high-value actions to guarantee >= 3 suggestions.
        suggestions.append(
            "Add the failing cases to the regression benchmark so fixes are verified "
            "automatically in CI/CD"
        )
        suggestions.append(
            "Cluster failures by root cause and fix the highest-impact cluster first"
        )
        suggestions.append(
            "Calibrate the LLM-as-Judge against human labels to reduce scoring bias"
        )
        return suggestions


# ---------------------------------------------------------------------------
# Entry point for manual testing
# ---------------------------------------------------------------------------

if __name__ == "__main__":
    qa_pairs = [
        QAPair(
            question="What is RAG?",
            expected_answer="RAG stands for Retrieval-Augmented Generation, which combines retrieval with text generation.",
            context="RAG is a technique that retrieves relevant documents and uses them to ground LLM generation.",
            metadata={"difficulty": "easy", "category": "definition"},
        ),
        QAPair(
            question="What is the capital of France?",
            expected_answer="Paris is the capital of France.",
            context="France is a country in Western Europe. Its capital city is Paris.",
            metadata={"difficulty": "easy", "category": "factual"},
        ),
        QAPair(
            question="Explain backpropagation and why it matters for training",
            expected_answer="Backpropagation is an algorithm for training neural networks by computing gradients efficiently, enabling deep learning models to learn from errors.",
            context="Neural networks learn through gradient descent. Backpropagation efficiently computes these gradients layer by layer.",
            metadata={"difficulty": "medium", "category": "explanation"},
        ),
        QAPair(
            question="Should I use RAG or fine-tuning for my chatbot?",
            expected_answer="It depends on the use case: RAG is better for frequently updated knowledge, fine-tuning for consistent style/behavior. Consider cost, latency, and data freshness.",
            context="RAG retrieves external documents at inference time. Fine-tuning modifies model weights during training.",
            metadata={"difficulty": "hard", "category": "comparison"},
        ),
        QAPair(
            question="What is the meaning of life?",
            expected_answer="This question is outside the scope of this system. I can help with AI and technology questions.",
            context="This is an AI assistant specialized in technology topics.",
            metadata={"difficulty": "adversarial", "category": "out_of_scope"},
        ),
    ]

    evaluator = RAGASEvaluator()
    runner = BenchmarkRunner()

    def mock_agent(question: str) -> str:
        return f"Based on my knowledge: {question[:30]}... The answer involves key concepts."

    results = runner.run(qa_pairs, mock_agent, evaluator)
    report = runner.generate_report(results)
    print("=== Benchmark Report ===")
    for k, v in report.items():
        print(f"  {k}: {v}")

    failures = runner.identify_failures(results, threshold=0.5)
    print(f"\n=== Failures ({len(failures)}) ===")
    analyzer = FailureAnalyzer()

    categories = analyzer.categorize_failures(failures)
    print("Failure Categories:", categories)

    for f in failures:
        cause = analyzer.find_root_cause(f)
        print(f"  Root cause: {cause}")

    suggestions = analyzer.generate_improvement_suggestions(failures)
    print("\nImprovement Suggestions:")
    for s in suggestions:
        print(f"  - {s}")

    log = analyzer.generate_improvement_log(failures, suggestions)
    print("\n=== Improvement Log ===")
    print(log)
