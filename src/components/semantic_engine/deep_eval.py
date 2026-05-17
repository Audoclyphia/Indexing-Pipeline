from deepeval.metrics import GEval
from deepeval.test_case import LLMTestCase, LLMTestCaseParams
from deepeval.models import DeepEvalBaseLLM
from typing import Dict, List, Optional, Union
import asyncio
import json
from src.schemas.node import SemanticSummary
from src.services.llm.openrouter import OpenRouter


class OpenRouterDeepEvalAdapter(DeepEvalBaseLLM):
    """Adapter to use the project's OpenRouter service as a DeepEval model."""

    def __init__(self, llm: OpenRouter):
        self._llm = llm
        super().__init__(model=llm.model)

    def load_model(self) -> OpenRouter:
        return self._llm

    def generate(self, prompt: str, *args, **kwargs) -> str:
        return self.model.call(prompt)

    async def a_generate(self, prompt: str, *args, **kwargs) -> str:
        return await asyncio.to_thread(self.model.call, prompt)

    def get_model_name(self, *args, **kwargs) -> str:
        model_name = getattr(self.model, "model", None) or "openrouter"
        return f"{model_name} (OpenRouterAdapter)"


def _to_deepeval_model(
    model: Optional[Union[str, OpenRouter, DeepEvalBaseLLM]],
) -> Optional[Union[str, DeepEvalBaseLLM]]:
    if isinstance(model, OpenRouter):
        return OpenRouterDeepEvalAdapter(model)
    return model


def create_all_metrics(
    model: Optional[Union[str, OpenRouter, DeepEvalBaseLLM]],
) -> Dict[str, GEval]:
    """
    Create one GEval metric per semantic summary field.
    Each metric focuses on a specific validation concern.
    
    Returns dict of metric_name → GEval instance
    """
    
    evaluation_model = _to_deepeval_model(model)

    # ── 1. Purpose Accuracy ──────────────────────────────────────
    purpose_metric = GEval(
        name="Purpose Accuracy",
        criteria="""
        You are evaluating the 'purpose' field of a semantic summary 
        generated for a code snippet.
        
        The INPUT is the code snippet.
        The ACTUAL OUTPUT is the full semantic summary JSON.
        
        Focus ONLY on the 'purpose' field and evaluate:
        
        1. ACCURACY: Does it correctly describe what the code does?
        - No false statements about the code's behavior
        - No hallucinated functionality
        - Technically correct description
        
        2. COMPLETENESS: Does it cover the main behavior?
        - Main logic is mentioned
        - Key inputs/outputs are referenced
        - No critical functionality is omitted
        
        3. CLARITY: Is it understandable?
        - Written in plain language
        - Not just a restatement of variable names
        - Clear to someone unfamiliar with the code
        
        Score 0-1 where:
        1.0 = Accurate, complete, and clearly written purpose
        0.8 = Accurate and clear but missing minor details
        0.6 = Mostly correct but vague or partially incomplete
        0.4 = Partially correct with notable inaccuracies
        0.0 = Inaccurate, hallucinated, or missing entirely
        """,
        evaluation_params=[
            LLMTestCaseParams.INPUT,        # Code snippet
            LLMTestCaseParams.ACTUAL_OUTPUT # Full summary JSON
        ],
        model=evaluation_model,
        threshold=0.7
    )
    
    # ── 2. Feature Domain Correctness ────────────────────────────
    domain_metric = GEval(
        name="Feature Domain Correctness",
        criteria="""
        You are evaluating the 'feature_domain' field of a semantic 
        summary generated for a code snippet.
        
        The INPUT is the code snippet.
        The ACTUAL OUTPUT is the full semantic summary JSON.
        
        Focus ONLY on the 'feature_domain' field and evaluate:
        
        1. RELEVANCE: Does the domain label match what the code does?
        - "Payment Processing" for payment-related code ✅
        - "User Management" for auth/user code ✅
        - "Reporting" for code that fetches payment data ❌
        
        2. SPECIFICITY: Is it specific enough to be useful?
        - "Data Processing" is too vague for payment code ❌
        - "Payment Processing" is appropriately specific ✅
        
        3. CONSISTENCY: Does the domain align with the purpose field?
        - Both fields should point to the same functional area
        
        If feature_domain is empty, score 0.3 unless the code is 
        genuinely ambiguous, in which case score 0.6.
        
        Score 0-1 where:
        1.0 = Domain is perfectly accurate and specific
        0.7 = Domain is correct but could be more specific
        0.4 = Domain is too generic or partially wrong
        0.0 = Domain is completely wrong or misleading
        """,
        evaluation_params=[
            LLMTestCaseParams.INPUT,
            LLMTestCaseParams.ACTUAL_OUTPUT
        ],
        model=evaluation_model,
        threshold=0.7
    )
    
    # # ── 3. Complexity Score Justification ────────────────────────
    # complexity_metric = GEval(
    #     name="Complexity Score Justification",
    #     criteria="""
    #     You are evaluating the 'complexity_score' field (1-10) of a 
    #     semantic summary generated for a code snippet.
        
    #     The INPUT is the code snippet.
    #     The ACTUAL OUTPUT is the full semantic summary JSON.
        
    #     Focus ONLY on the 'complexity_score' field and evaluate 
    #     whether the score is JUSTIFIED given the code.
        
    #     Consider these complexity indicators:
        
    #     LOW complexity (1-3):
    #     - Simple functions with linear flow
    #     - No external calls, no error handling
    #     - Trivial logic (getters, setters, simple transforms)
        
    #     MEDIUM complexity (4-6):
    #     - Some conditional logic or loops
    #     - 1-2 external calls (DB query, single API call)
    #     - Basic error handling
    #     - Moderate number of operations
        
    #     HIGH complexity (7-9):
    #     - Complex branching logic or nested conditions
    #     - Multiple external calls (multiple APIs, DB + cache)
    #     - Significant error handling and edge cases
    #     - Orchestrates multiple operations
        
    #     VERY HIGH complexity (10):
    #     - Extremely complex algorithms
    #     - Heavy orchestration across many systems
    #     - Deep nesting, recursion, or complex state management
        
    #     If complexity_score is None, score 0.5 (neutral — not wrong).
        
    #     Score 0-1 where:
    #     1.0 = Score perfectly matches observed code complexity
    #     0.7 = Score is slightly off (±2) but defensible
    #     0.4 = Score is notably wrong (±3-4)
    #     0.0 = Score is completely unjustified
    #     """,
    #     evaluation_params=[
    #         LLMTestCaseParams.INPUT,
    #         LLMTestCaseParams.ACTUAL_OUTPUT
    #     ],
    #     model=model,
    #     threshold=0.6   # Slightly lenient — complexity is somewhat subjective
    # )
    
    # # ── 4. Cross-Repo Candidate Correctness ──────────────────────
    # cross_repo_metric = GEval(
    #     name="Cross Repo Candidate Correctness",
    #     criteria="""
    #     You are evaluating the 'is_cross_repo_candidate' field ('T'/'F') 
    #     of a semantic summary for a code snippet.
        
    #     The INPUT is the code snippet.
    #     The ACTUAL OUTPUT is the full semantic summary JSON.
        
    #     A code node IS a cross-repo candidate ('T') if it:
    #     - Makes outbound HTTP/REST/gRPC calls to external services
    #     - Implements a public API endpoint consumed by other services
    #     - Contains shared utilities used across multiple repositories
    #     - Defines data contracts (schemas, interfaces) used externally
    #     - Acts as an integration layer between systems
    #     - Is a generic utility that could benefit multiple projects
        
    #     A code node is NOT a cross-repo candidate ('F') if it:
    #     - Contains only internal business logic
    #     - Is tightly coupled to a specific module with no external value
    #     - Is a private helper used only within its own module
    #     - Has no external integrations or shared interfaces
        
    #     Also verify CONSISTENCY:
    #     - If outbound_calls is non-empty → is_cross_repo_candidate 
    #       should likely be 'T'
    #     - If inbound_contracts is non-empty → should likely be 'T'
    #     - If both are empty → should likely be 'F'
        
    #     Score 0-1 where:
    #     1.0 = Value is correct and consistent with calls/contracts
    #     0.5 = Value might be correct but inconsistent with other fields
    #     0.0 = Value is clearly wrong given the code evidence
    #     """,
    #     evaluation_params=[
    #         LLMTestCaseParams.INPUT,
    #         LLMTestCaseParams.ACTUAL_OUTPUT
    #     ],
    #     model=model,
    #     threshold=0.7
    # )
    
    # ── 5. Outbound Calls Completeness ───────────────────────────
    outbound_metric = GEval(
        name="Outbound Calls Completeness",
        criteria="""
        You are evaluating the 'outbound_calls' field of a semantic 
        summary generated for a code snippet.
        
        The INPUT is the code snippet.
        The ACTUAL OUTPUT is the full semantic summary JSON.
        
        outbound_calls should list ALL external calls the code makes.
        External calls include:
        - HTTP/REST API calls (e.g., "HTTP POST /api/payments")
        - gRPC calls (e.g., "gRPC GetUserProfile")
        - Database queries (e.g., "DB SELECT users")
        - Message queue operations (e.g., "MQ PUBLISH order.created")
        - External SDK calls (e.g., "SDK Stripe.Charge.create")
        - Cache operations (e.g., "CACHE GET user_session")
        
        Evaluate:
        1. COMPLETENESS: Are ALL outbound calls from the code captured?
        - Missing calls = incomplete ❌
        - All present = complete ✅
        
        2. ACCURACY: Are the descriptors correct?
        - Right HTTP method and path
        - Correct service/system name
        - No fabricated calls not in the code
        
        3. FORMAT: Are descriptors concise and structured?
        - "HTTP POST /api/login" ✅
        - "calls the login API" ❌ (too vague)
        
        If code has NO external calls and outbound_calls is empty → score 1.0
        If code HAS external calls and outbound_calls is empty → score 0.0
        
        Score 0-1 where:
        1.0 = All calls captured with accurate, well-formatted descriptors
        0.7 = Most calls captured, minor formatting issues
        0.4 = Some calls missing or inaccurately described
        0.0 = Calls exist in code but list is empty, or completely wrong
        """,
        evaluation_params=[
            LLMTestCaseParams.INPUT,
            LLMTestCaseParams.ACTUAL_OUTPUT
        ],
        model=evaluation_model,
        threshold=0.7
    )
    
    # ── 6. Inbound Contracts Completeness ────────────────────────
    inbound_metric = GEval(
        name="Inbound Contracts Completeness",
        criteria="""
        You are evaluating the 'inbound_contracts' field of a semantic 
        summary generated for a code snippet.
        
        The INPUT is the code snippet.
        The ACTUAL OUTPUT is the full semantic summary JSON.
        
        inbound_contracts should describe HOW other systems call INTO 
        this code — its exposed interface/contract.
        
        This includes:
        - HTTP endpoints this code exposes 
        (e.g., "HTTP endpoint POST /api/login")
        - gRPC service methods it implements
        (e.g., "gRPC service AuthService.Login")
        - Message queue topics it consumes
        (e.g., "MQ CONSUME order.placed")
        - Event listeners it registers
        (e.g., "EVENT LISTENER user.created")
        
        Evaluate:
        1. COMPLETENESS: Are ALL inbound contracts captured?
        - All exposed endpoints/interfaces listed ✅
        - Missing endpoints = incomplete ❌
        
        2. ACCURACY: Are the contracts correctly described?
        - Correct HTTP method and endpoint path
        - Correct service/method names
        - No fabricated contracts
        
        3. FORMAT: Are descriptors concise and structured?
        - "HTTP endpoint POST /users/register" ✅
        - "receives user data" ❌ (too vague)
        
        If code exposes NO inbound interface and list is empty → score 1.0
        If code IS an endpoint/handler and list is empty → score 0.0
        
        Score 0-1 where:
        1.0 = All contracts captured with accurate, structured descriptors
        0.7 = Most contracts captured, minor issues
        0.4 = Some contracts missing or inaccurately described
        0.0 = Contracts exist but list is empty, or completely wrong
        """,
        evaluation_params=[
            LLMTestCaseParams.INPUT,
            LLMTestCaseParams.ACTUAL_OUTPUT
        ],
        model=evaluation_model,
        threshold=0.7
    )
    
    # ── 7. Cross-Field Consistency ───────────────────────────────
    # NEW: Validates that all fields are coherent with each other
    consistency_metric = GEval(
        name="Cross Field Consistency",
        criteria="""
        You are evaluating the OVERALL CONSISTENCY of a semantic summary
        generated for a code snippet. All fields should tell a coherent story.
        
        The INPUT is the code snippet.
        The ACTUAL OUTPUT is the full semantic summary JSON.
        
        Check these consistency rules:
        
        1. PURPOSE ↔ FEATURE_DOMAIN consistency:
        - A purpose describing "payment charging" should have 
            feature_domain "Payment Processing" ✅
        - A purpose describing "payment charging" with 
            feature_domain "User Management" is inconsistent ❌
        
        2. OUTBOUND_CALLS ↔ IS_CROSS_REPO_CANDIDATE consistency:
        - Non-empty outbound_calls → is_cross_repo_candidate should be 'T'
        - Empty outbound_calls + empty inbound_contracts 
            → is_cross_repo_candidate should be 'F'
        
        3. INBOUND_CONTRACTS ↔ IS_CROSS_REPO_CANDIDATE consistency:
        - Non-empty inbound_contracts → is_cross_repo_candidate 
            should be 'T'
        
        4. PURPOSE ↔ OUTBOUND_CALLS/INBOUND_CONTRACTS consistency:
        - If purpose mentions "sends notification", 
            outbound_calls should reflect that
        - If purpose mentions "API endpoint", 
            inbound_contracts should reflect that
        
        Score 0-1 where:
        1.0 = All fields are perfectly consistent with each other
        0.7 = Minor inconsistencies that don't affect overall meaning
        0.4 = Notable inconsistencies between key fields
        0.0 = Fields contradict each other significantly
        """,
        evaluation_params=[
            LLMTestCaseParams.INPUT,
            LLMTestCaseParams.ACTUAL_OUTPUT
        ],
        model=evaluation_model,
        threshold=0.7
    )
    
    return {
        "purpose_accuracy": purpose_metric,
        "feature_domain_correctness": domain_metric,
        # "complexity_score_justification": complexity_metric,
        # "cross_repo_candidate_correctness": cross_repo_metric,
        "outbound_calls_completeness": outbound_metric,
        "inbound_contracts_completeness": inbound_metric,
        "cross_field_consistency": consistency_metric
    }

   
class DeepEvaluator:
    def __init__(self, model: OpenRouter):
        self.model = model
        self.deepeval_model = _to_deepeval_model(model)
        self.metrics = create_all_metrics(self.deepeval_model)

    @staticmethod
    def build_summary_context(summary: SemanticSummary) -> str:
        """
        Format the full semantic summary as context string
        for the LLM judge — makes it easy to reference all fields.
        """
        return f"""
        purpose: {summary.purpose}
        feature_domain: {summary.feature_domain or 'Not provided'}
        complexity_score: {summary.complexity_score or 'Not provided'}
        is_cross_repo_candidate: {summary.is_cross_repo_candidate}
        outbound_calls: {json.dumps(summary.outbound_calls)}
        inbound_contracts: {json.dumps(summary.inbound_contracts)}
        """

    def evaluate_semantic_summary(
        self,
        code_snippet: str,
        summary: SemanticSummary,
        verbose: bool = True
    ) -> dict:
        """
        Full evaluation of a SemanticSummary against its source code.
        
        Runs:
        1. Rule-based validation (format/structure/range checks)
        2. GEval LLM-as-Judge (per-field semantic accuracy)
        3. Aggregated report with per-field results
        """

        report = {
            # "rule_based": {}, # not implemented
            "llm_judge": {},
            "overall_passed": True,
            "field_scores": {},
            "failures": [],
            "warnings": []
        }

        if verbose:
            print("Running LLM-as-Judge evaluation...")

        # Format summary as JSON string for the judge
        summary_json = json.dumps(summary.model_dump(), indent=2)

        test_case = LLMTestCase(
            input=code_snippet,        # Code = ground truth context
            actual_output=summary_json # Full summary JSON = what we evaluate
        )

        metrics = create_all_metrics(self.deepeval_model)

        for metric_name, metric in metrics.items():
            metric.measure(test_case)
            metric_passed = bool(
                getattr(metric, "passed", getattr(metric, "success", False))
            )
            
            report["llm_judge"][metric_name] = {
                "score": round(metric.score, 4),
                "passed": metric_passed,
                "reason": getattr(metric, "reason", ""),
                "threshold": metric.threshold
            }
            report["field_scores"][metric_name] = metric.score
            
            if not metric_passed:
                report["overall_passed"] = False
                report["failures"].append(
                    f"[{metric_name}] Score {metric.score:.2f} "
                    f"< threshold {metric.threshold}: {metric.reason}"
                )

        scores = list(report["field_scores"].values())
        report["aggregate_score"] = round(sum(scores) / len(scores), 4) if scores else 0

        return report

    def evaluate_batch(
        self,
        code_snippets: List[str],
        summaries: List[SemanticSummary],
        verbose: bool = True,
    ) -> dict:
        if len(code_snippets) != len(summaries):
            raise ValueError(
                "code_snippets and summaries must have the same length"
            )

        item_reports = []
        for idx, (code_snippet, summary) in enumerate(zip(code_snippets, summaries)):
            if verbose:
                print(f"Evaluating summary {idx + 1}/{len(summaries)}...")
            item_reports.append(
                self.evaluate_semantic_summary(
                    code_snippet=code_snippet,
                    summary=summary,
                    verbose=False,
                )
            )

        batch_report = {
            "llm_judge": {},
            "overall_passed": all(r["overall_passed"] for r in item_reports),
            "field_scores": {},
            "failures": [],
            "warnings": [],
            "items": item_reports,
            "aggregate_score": 0.0,
        }

        if not item_reports:
            return batch_report

        metric_buckets: Dict[str, List[float]] = {}
        metric_thresholds: Dict[str, float] = {}
        metric_passes: Dict[str, List[bool]] = {}
        metric_reasons: Dict[str, List[str]] = {}

        aggregate_scores: List[float] = []

        for idx, report in enumerate(item_reports):
            aggregate_scores.append(report.get("aggregate_score", 0.0))
            batch_report["warnings"].extend(report.get("warnings", []))

            for failure in report.get("failures", []):
                batch_report["failures"].append(f"[item {idx + 1}] {failure}")

            for metric_name, result in report.get("llm_judge", {}).items():
                metric_buckets.setdefault(metric_name, []).append(result["score"])
                metric_thresholds[metric_name] = result["threshold"]
                metric_passes.setdefault(metric_name, []).append(result["passed"])
                if not result["passed"] and result.get("reason"):
                    metric_reasons.setdefault(metric_name, []).append(
                        f"item {idx + 1}: {result['reason']}"
                    )

        batch_report["aggregate_score"] = round(
            sum(aggregate_scores) / len(aggregate_scores), 4
        )

        for metric_name, scores in metric_buckets.items():
            avg_score = round(sum(scores) / len(scores), 4)
            passed = all(metric_passes.get(metric_name, []))
            reasons = metric_reasons.get(metric_name, [])

            batch_report["llm_judge"][metric_name] = {
                "score": avg_score,
                "passed": passed,
                "reason": "; ".join(reasons),
                "threshold": metric_thresholds[metric_name],
            }
            batch_report["field_scores"][metric_name] = avg_score

        return batch_report
   

    @staticmethod
    def _print_summary_report(report: dict):
        status = "✅ PASSED" if report["overall_passed"] else "❌ FAILED"
        
        print(f"\n{'='*65}")
        print(f"Semantic Summary Evaluation — {status}")
        print(f"Aggregate Score: {report['aggregate_score']:.2f}/1.00")
        print(f"{'='*65}")
        
        # print("\n📋 Rule-Based Validation:")
        # for field, result in report["rule_based"]["fields"].items():
        #     icon = "✅" if result["passed"] else "❌"
        #     print(f"  {icon} {field}")
        #     for issue in result["issues"]:
        #         print(f"     ❌ {issue}")
        #     for warning in result["warnings"]:
        #         print(f"     ⚠️  {warning}")
        
        print("\n🤖 LLM Judge Scores:")
        for metric_name, result in report["llm_judge"].items():
            icon = "✅" if result["passed"] else "❌"
            print(f"  {icon} {metric_name}: {result['score']:.2f}")
            if not result["passed"]:
                print(f"     └─ {result['reason']}")
        
        if report["failures"]:
            print("\n❌ Failures:")
            for failure in report["failures"]:
                print(f"  → {failure}")
        
        if report["warnings"]:
            print("\n⚠️  Warnings:")
            for warning in report["warnings"]:
                print(f"  → {warning}")