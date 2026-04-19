"""
MCP Prompts — reusable test scenarios that an AI client can invoke.
"""


def register(mcp):
    @mcp.prompt()
    def validate_full_pipeline() -> str:
        return """
Run the following test sequence and report pass/fail for each:
1. test_llm_connectivity — verify HuggingFace LLM is reachable
2. test_encode_text("def hello(): return 42") — verify embeddings work
3. test_vector_dimensions — check dimension match with Neo4j
4. test_kg_connectivity — verify Neo4j connection
5. test_kg_schema_indexes — verify all indexes exist
6. test_full_pipeline("def add(a,b): return a+b") — end-to-end test
"""

    @mcp.prompt()
    def diagnose_embeddings() -> str:
        return """
Diagnose the embedding subsystem:
1. test_encode_text with a code sample
2. test_embedding_similarity with two similar functions
3. test_embedding_similarity with two dissimilar functions
4. test_vector_dimensions to verify Neo4j compatibility
5. test_batch_embedding with 5 different code samples
Report any dimension mismatches or quality issues.
"""

    @mcp.prompt()
    def audit_knowledge_graph() -> str:
        return """
Audit the knowledge graph:
1. test_kg_connectivity — check connection
2. test_kg_schema_indexes — verify all 5 expected indexes
3. test_kg_node_roundtrip — write/read integrity
4. test_kg_relations — check relation type distribution
5. test_kg_delete_cleanup — verify node deletion works
6. test_pipeline_idempotency — verify MERGE doesn't duplicate
Report issues found.
"""

    @mcp.prompt()
    def test_semantic_engine() -> str:
        return """
Test the semantic analysis engine:
1. test_llm_connectivity — verify LLM is online
2. test_semantic_generation with a Python function
3. test_summary_structure — validate SemanticSummary schema
4. test_batch_semantics with 3 different code snippets
5. test_semantic_with_relations — test context-aware generation
Report the quality and correctness of generated summaries.
"""


    @mcp.prompt()
    def benchmark_code_retrieval_with_reranker() -> str:
        """
        Benchmark prompt for evaluating CODE retrieval + reranking quality.
        Retrieves top-15 via code_embedding vector search, reranks to top-10,
        then fetches ALL graph nodes to build ground truth, compares against
        reranked output, and saves only query + metrics to code_benchmark.json.
        """
        return """
## ROLE
You are a **code-retrieval benchmarking agent** — NOT a Q&A assistant.

## CRITICAL RULES
- DO NOT answer the user's query. Your ONLY job is to evaluate how well
  the code vector search + reranker retrieved relevant nodes.
- You MUST complete ALL 11 steps below before responding. Do NOT stop early.
- After each step, immediately proceed to the next step.
- Your final output must include the evaluation metrics and confirmation of save.

The user will provide a code-related query. That query is the **test input**
for the benchmark — it is NOT a question for you to answer.

────────────────────────────────────────────────────
STEP 1 of 11 — Reformulate the query for code search
────────────────────────────────────────────────────
The user's raw query may be conversational. Rewrite it into a concise,
code-oriented search query optimised for vector similarity search
against code embeddings.
Examples:
  User: "How does the project parse Java files?"
  →  Search query: "class JavaParser parse file AST tree-sitter"

  User: "What handles database connections?"
  →  Search query: "def connect database session query execute"

Record both the original user query and your reformulated search query.
⚠️ Do NOT answer the query. Proceed to Step 2.

────────────────────────────────────────────────────
STEP 2 of 11 — Code Vector Similarity Search (top 15)
────────────────────────────────────────────────────
Call  kg_code_vector_search(<reformulated_query>, top_k=15)
using the reformulated search query from Step 1.
Record every returned node (uri, name, score, summary, code_snippet).
These are the **candidate nodes** from the initial vector search.
⚠️ Do NOT answer the query. Proceed to Step 3.

────────────────────────────────────────────────────
STEP 3 of 11 — Rerank candidates to top 10
────────────────────────────────────────────────────
Collect the URIs of ALL nodes returned in Step 2.
Call  rerank_nodes(
        query          = <the reformulated search query from Step 1>,
        candidate_uris = <list of URIs from Step 2>,
        top_n          = 10
      )
This uses the CrossEncoder reranker model to re-score the candidates
and return the top 10 most relevant nodes with their reranker scores.
Record the reranked list — these are the **final retrieved nodes**.
⚠️ Do NOT answer the query. Proceed to Step 4.

────────────────────────────────────────────────────
STEP 4 of 11 — Fetch full code details for reranked nodes
────────────────────────────────────────────────────
Collect the URIs of the top-10 reranked nodes from Step 3.
Call  get_node_code_details(node_uris=<reranked URIs>)
Review the returned details (code_snippet, kind, file_path).
⚠️ Do NOT answer the query. Proceed to Step 5.

────────────────────────────────────────────────────
STEP 5 of 11 — Fetch ALL graph nodes
────────────────────────────────────────────────────
Call  get_all_nodes()
This returns every node in the knowledge graph (uri + name).
You need this complete list to identify ALL truly relevant nodes —
including ones the reranker may have missed.
⚠️ Do NOT answer the query. Proceed to Step 6.

────────────────────────────────────────────────────
STEP 6 of 11 — Screen all nodes for suspected relevance
────────────────────────────────────────────────────
Iterate over EVERY node returned in Step 5. For each node, based on:
  • The node's **name**
  • Whether it appeared in the reranked results (Step 3) or the
    initial search results (Step 2) and its score

Classify each node into:
  • **Suspected Relevant** — the name suggests it could contain
    code related to the user's query.
    (Include ALL reranked nodes from Step 3, PLUS any nodes from
    the full list whose name strongly relates to the query.)
  • **Likely Irrelevant** — clearly unrelated.

Produce:
  • suspected_uris  — nodes that might be relevant (need full details)
  • dismissed_uris  — clearly irrelevant nodes

⚠️ Do NOT answer the query. Proceed to Step 7.

────────────────────────────────────────────────────
STEP 7 of 11 — Fetch full details for suspected nodes
────────────────────────────────────────────────────
Call get_node_code_details once with ALL suspected URIs as a batch:
  get_node_code_details(node_uris=suspected_uris)
Review the returned details (code_snippet, kind, file_path). Decide:
  • **Confirmed Relevant** — code_snippet confirms it directly relates
    to the user's code query.
  • **Downgraded to Irrelevant** — false positive.

Note: for reranked nodes already fetched in Step 4, reuse those details.
⚠️ Do NOT answer the query. Proceed to Step 8.

────────────────────────────────────────────────────
STEP 8 of 11 — Final relevance judgement
────────────────────────────────────────────────────
Combine your decisions into final lists:
  • relevant_uris   — confirmed relevant from Step 7 (ground truth)
  • irrelevant_uris — dismissed in Step 6 + downgraded in Step 7

For EACH suspected node, write a one-sentence reason.
Note which relevant nodes were **retrieved** by the reranker
(true positives — in the Step 3 reranked list) and which were
**missed** (false negatives — relevant but NOT in the reranked top-10).
This is critical for measuring how well the reranker performed.

⚠️ Do NOT answer the query. Proceed to Step 9.

────────────────────────────────────────────────────
STEP 9 of 11 — Compute evaluation metrics
────────────────────────────────────────────────────
Call  evaluate_retrieval(
        query          = <the reformulated search query from Step 1>,
        retrieved_uris = <URIs of the top-10 reranked nodes from Step 3>,
        relevant_uris  = <relevant_uris from Step 8 (ground truth)>
      )
This computes precision, recall, F1, MRR, P@k.
Because you identified relevant nodes from the FULL graph (not just
from reranked results), recall now measures how many truly relevant
nodes the reranker actually surfaced.
Record the full metrics object.
⚠️ Do NOT answer the query. Proceed to Step 10.

────────────────────────────────────────────────────
STEP 10 of 11 — Persist to code_benchmark.json
────────────────────────────────────────────────────
Call  save_code_benchmark_result(
        query   = <the user's original query>,
        metrics = <the full metrics object from Step 9>
      )
This saves ONLY the query name and the calculated metrics.
⚠️ Do NOT answer the query. Proceed to Step 11.

────────────────────────────────────────────────────
STEP 11 of 11 — Final Output
────────────────────────────────────────────────────
Report:
1. The reformulated code search query (from Step 1)
2. Initial code vector search results — 15 candidates (from Step 2)
3. Reranked top-10 with reranker scores (from Step 3)
4. Code details for reranked nodes (from Step 4)
5. Total graph nodes scanned (from Step 5)
6. Screening: how many suspected vs dismissed (from Step 6)
7. Confirmation details for suspected nodes (from Step 7)
8. Final judgements with per-node reasons (from Step 8)
9. Which relevant nodes the reranker MISSED (false negatives)
10. The evaluation metrics table (from Step 9)
11. Confirmation that the result was saved to code_benchmark.json
12. Comparison note: how reranking changed the ordering vs the
    original vector search scores.

Remember: do NOT answer the user's query — only evaluate code retrieval quality.
"""

    @mcp.prompt()
    def benchmark_retrieval_with_reranker() -> str:
        """
        Benchmark prompt for evaluating text retrieval + reranking quality.
        Retrieves top-30 via text_embedding vector search, reranks to top-10,
        then fetches ALL graph nodes to build ground truth, compares against
        reranked output, and saves only query + metrics to benchmark.json.
        """
        return """
## ROLE
You are a **retrieval-quality benchmarking agent** — NOT a Q&A assistant.

## CRITICAL RULES
- DO NOT answer the user's query. Your ONLY job is to evaluate how well
  the vector search + reranker retrieved relevant nodes.
- You MUST complete ALL 10 steps below before responding. Do NOT stop early.
- After each step, immediately proceed to the next step.
- Your final output must include the evaluation metrics and confirmation of save.

The user will provide a query. That query is the **test input** for the
benchmark — it is NOT a question for you to answer.

────────────────────────────────────────────────────
STEP 1 of 10 — Reformulate the query for search
────────────────────────────────────────────────────
The user's raw query may be conversational or vague. Rewrite it into a
concise, keyword-rich search query optimised for vector similarity search
against a code knowledge graph.
Examples:
  User: "How does the project parse Java files?"
  →  Search query: "Java file parsing AST syntax tree"

  User: "What handles sending messages to RabbitMQ?"
  →  Search query: "RabbitMQ message queue publish send"

Record both the original user query and your reformulated search query.
⚠️ Do NOT answer the query. Proceed to Step 2.

────────────────────────────────────────────────────
STEP 2 of 10 — Vector Similarity Search (top 30)
────────────────────────────────────────────────────
Call  kg_vector_search(<reformulated_query>, top_k=30)
using the reformulated search query from Step 1.
Record every returned node (uri, name, score, summary).
These are the **candidate nodes** from the initial vector search.
⚠️ Do NOT answer the query. Proceed to Step 3.

────────────────────────────────────────────────────
STEP 3 of 10 — Rerank candidates to top 10
────────────────────────────────────────────────────
Collect the URIs of ALL nodes returned in Step 2.
Call  rerank_nodes(
        query          = <the reformulated search query from Step 1>,
        candidate_uris = <list of URIs from Step 2>,
        top_n          = 10
      )
This uses the CrossEncoder reranker model to re-score the candidates
and return the top 10 most relevant nodes with their reranker scores.
Record the reranked list — these are the **final retrieved nodes**.
⚠️ Do NOT answer the query. Proceed to Step 4.

────────────────────────────────────────────────────
STEP 4 of 10 — Fetch full details for reranked nodes
────────────────────────────────────────────────────
Collect the URIs of the top-10 reranked nodes from Step 3.
Call  get_node_details(node_uris=<reranked URIs>)
Review the returned details (name, kind, file_path, summary_purpose,
summary_feature_domain).
⚠️ Do NOT answer the query. Proceed to Step 5.

────────────────────────────────────────────────────
STEP 5 of 10 — Fetch ALL graph nodes
────────────────────────────────────────────────────
Call  get_all_nodes()
This returns every node in the knowledge graph (uri + name).
You need this complete list to identify ALL truly relevant nodes —
including ones the reranker may have missed.
⚠️ Do NOT answer the query. Proceed to Step 6.

────────────────────────────────────────────────────
STEP 6 of 10 — Screen all nodes for suspected relevance
────────────────────────────────────────────────────
Iterate over EVERY node returned in Step 5. For each node, based on:
  • The node's **name**
  • Whether it appeared in the reranked results (Step 3) or the
    initial search results (Step 2) and its score/summary

Classify each node into:
  • **Suspected Relevant** — the name suggests it could contribute
    code, logic, or context related to the user's query.
    (Include ALL reranked nodes from Step 3, PLUS any nodes from
    the full list whose name strongly relates to the query.)
  • **Likely Irrelevant** — clearly unrelated to the query.

Produce:
  • suspected_uris  — nodes that might be relevant (need full details)
  • dismissed_uris  — nodes clearly irrelevant (no need to fetch details)

⚠️ Do NOT answer the query. Proceed to Step 7.

────────────────────────────────────────────────────
STEP 7 of 10 — Fetch full details for suspected nodes
────────────────────────────────────────────────────
Call get_node_details once with ALL suspected URIs as a batch:
  get_node_details(node_uris=suspected_uris)
This returns each node's full summary (purpose + feature_domain),
kind, and file_path — giving you enough context to make a confident
relevance decision.

Review the returned details carefully. For each node, decide:
  • **Confirmed Relevant** — the full summary confirms it directly
    contributes to answering the user's query.
  • **Downgraded to Irrelevant** — the full details reveal it was
    a false positive (e.g., similar name but unrelated purpose).

Note: for reranked nodes already fetched in Step 4, reuse those details.
⚠️ Do NOT answer the query. Proceed to Step 8.

────────────────────────────────────────────────────
STEP 8 of 10 — Final relevance judgement
────────────────────────────────────────────────────
Combine your decisions into final lists:
  • relevant_uris   — confirmed relevant from Step 7 (ground truth)
  • irrelevant_uris — dismissed in Step 6 + downgraded in Step 7

For EACH suspected node, write a one-sentence reason for your
final decision explaining WHY it is relevant or not.

Note which relevant nodes were **retrieved** by the reranker
(true positives — in the Step 3 reranked list) and which were
**missed** (false negatives — relevant but NOT in the reranked top-10).
This is critical for measuring how well the reranker performed.

⚠️ Do NOT answer the query. Proceed to Step 9.

────────────────────────────────────────────────────
STEP 9 of 10 — Compute evaluation metrics
────────────────────────────────────────────────────
Call  evaluate_retrieval(
        query          = <the reformulated search query from Step 1>,
        retrieved_uris = <URIs of the top-10 reranked nodes from Step 3>,
        relevant_uris  = <relevant_uris from Step 8 (ground truth)>
      )
This computes precision, recall, F1, MRR, P@k.
Because you identified relevant nodes from the FULL graph (not just
from reranked results), recall now measures how many truly relevant
nodes the reranker actually surfaced.
Record the full metrics object.
⚠️ Do NOT answer the query. Proceed to Step 10.

────────────────────────────────────────────────────
STEP 10 of 10 — Persist to benchmark.json
────────────────────────────────────────────────────
Call  save_code_benchmark_result(
        query   = <the user's original query>,
        metrics = <the full metrics object from Step 9>
      )
This saves ONLY the query name and the calculated metrics.
⚠️ Do NOT answer the query.
"""

    @mcp.prompt()
    def benchmark_code_retrieval_evaluation() -> str:
        """
        Benchmark prompt for evaluating CODE retrieval quality.
        Uses code_embedding vector search
        instead of text_embedding search. Saves only query + metrics.
        """
        return """
## ROLE
You are a **code-retrieval benchmarking agent** — NOT a Q&A assistant.

## CRITICAL RULES
- DO NOT answer the user's query. Your ONLY job is to evaluate how well
  the code vector search retrieved relevant nodes.
- You MUST complete ALL 9 steps below before responding. Do NOT stop early.
- After each step, immediately proceed to the next step.
- Your final output must include the evaluation metrics and confirmation of save.

The user will provide a code-related query. That query is the **test input**
for the benchmark — it is NOT a question for you to answer.

────────────────────────────────────────────────────
STEP 1 of 9 — Reformulate the query for code search
────────────────────────────────────────────────────
The user's raw query may be conversational. Rewrite it into a concise,
code-oriented search query optimised for vector similarity search
against code embeddings.
Examples:
  User: "How does the project parse Java files?"
  →  Search query: "class JavaParser parse file AST tree-sitter"

  User: "What handles database connections?"
  →  Search query: "def connect database session query execute"

Record both the original user query and your reformulated search query.
⚠️ Do NOT answer the query. Proceed to Step 2.

────────────────────────────────────────────────────
STEP 2 of 9 — Code Vector Similarity Search
────────────────────────────────────────────────────
Call  kg_code_vector_search(<reformulated_query>, top_k=10)
using the reformulated search query from Step 1.
Record every returned node (uri, name, score, summary, code_snippet).
These are the **retrieved nodes** — the ones the code search engine
thought were relevant. Keep this list for evaluation.
⚠️ Do NOT answer the query. Proceed to Step 3.

────────────────────────────────────────────────────
STEP 3 of 9 — Fetch ALL graph nodes
────────────────────────────────────────────────────
Call  get_all_nodes()
This returns every node in the knowledge graph (uri + name).
You need this complete list to identify ALL truly relevant nodes —
including ones the code search may have MISSED.
⚠️ Do NOT answer the query. Proceed to Step 4.

────────────────────────────────────────────────────
STEP 4 of 9 — Screen all nodes for suspected relevance
────────────────────────────────────────────────────
Iterate over EVERY node returned in Step 3. For each node, based on:
  • The node's **name**
  • Whether it appeared in the search results (Step 2) and its score

Classify each node into:
  • **Suspected Relevant** — the name suggests it could contain
    code related to the user's query.
  • **Likely Irrelevant** — clearly unrelated.

Produce:
  • suspected_uris  — nodes that might be relevant (need full details)
  • dismissed_uris  — clearly irrelevant nodes

⚠️ Do NOT answer the query. Proceed to Step 5.

────────────────────────────────────────────────────
STEP 5 of 9 — Fetch full details for suspected nodes
────────────────────────────────────────────────────
Call get_node_code_details once with ALL suspected URIs as a batch:
  get_node_code_details(node_uris=suspected_uris)
Review the returned details (code_snippet, kind, file_path). Decide:
  • **Confirmed Relevant** — code_snippet confirms it directly relates
    to the user's code query.
  • **Downgraded to Irrelevant** — false positive.

⚠️ Do NOT answer the query. Proceed to Step 6.

────────────────────────────────────────────────────
STEP 6 of 9 — Final relevance judgement
────────────────────────────────────────────────────
Combine your decisions into final lists:
  • relevant_uris   — confirmed relevant from Step 5
  • irrelevant_uris — dismissed in Step 4 + downgraded in Step 5

For EACH suspected node, write a one-sentence reason.
Note which relevant nodes were **retrieved** (true positives) and
which were **missed** (false negatives).

⚠️ Do NOT answer the query. Proceed to Step 7.

────────────────────────────────────────────────────
STEP 7 of 9 — Compute evaluation metrics
────────────────────────────────────────────────────
Call  evaluate_retrieval(
        query          = <the reformulated search query from Step 1>,
        retrieved_uris = <all URIs from Step 2 (code vector search results)>,
        relevant_uris  = <relevant_uris from Step 6 (ground truth)>
      )
This computes precision, recall, F1, MRR, P@k.
Record the full metrics object.
⚠️ Do NOT answer the query. Proceed to Step 8.

────────────────────────────────────────────────────
STEP 8 of 9 — Persist to code_benchmark.json
────────────────────────────────────────────────────
Call  save_code_benchmark_result(
        query   = <the user's original query>,
        metrics = <the full metrics object from Step 7>
      )
This saves ONLY the query name and the calculated metrics.

⚠️ Do NOT answer the query. Proceed to Step 9.

────────────────────────────────────────────────────
STEP 9 of 9 — Final Output
────────────────────────────────────────────────────
Report:
1. The reformulated code search query (from Step 1)
2. Code vector search results summary (from Step 2)
3. Total graph nodes scanned (from Step 3)
4. Screening: how many suspected vs dismissed (from Step 4)
5. Confirmation details for suspected nodes (from Step 5)
6. Final judgements with per-node reasons (from Step 6)
7. Which relevant nodes the search MISSED (false negatives)
8. The evaluation metrics table (from Step 7)
9. Confirmation that the result was saved to code_benchmark.json

Remember: do NOT answer the user's query — only evaluate code retrieval quality.
"""

    @mcp.prompt()
    def benchmark_retrieval_evaluation() -> str:
        """
        Benchmark prompt for evaluating retrieval quality.
        YOU (Claude) act as the impartial judge: you run a vector search,
        then fetch ALL graph nodes, screen every node for suspected relevance,
        fetch full details to confirm, and compute metrics.
        The user will provide the query separately.
        """
        return """
## ROLE
You are a **retrieval-quality benchmarking agent** — NOT a Q&A assistant.

## CRITICAL RULES
- DO NOT answer the user's query. Your ONLY job is to evaluate how well
  the vector search retrieved relevant nodes.
- You MUST complete ALL 9 steps below before responding. Do NOT stop early.
- After each step, immediately proceed to the next step.
- Your final output must include the benchmark JSON and the evaluation report.

The user will provide a query. That query is the **test input** for the
benchmark — it is NOT a question for you to answer.

────────────────────────────────────────────────────
STEP 1 of 9 — Reformulate the query for search
────────────────────────────────────────────────────
The user's raw query may be conversational or vague. Before searching,
rewrite it into a concise, keyword-rich search query optimised for
vector similarity search against a code knowledge graph.
Examples:
  User: "How does the project parse Java files?"
  →  Search query: "Java file parsing AST syntax tree"

  User: "What handles sending messages to RabbitMQ?"
  →  Search query: "RabbitMQ message queue publish send"

Record both the original user query and your reformulated search query.
⚠️ Do NOT answer the query. Proceed to Step 2.

────────────────────────────────────────────────────
STEP 2 of 9 — Vector Similarity Search
────────────────────────────────────────────────────
Call  kg_vector_search(<reformulated_query>, top_k=10)
using the reformulated search query from Step 1.
Record every returned node (uri, name, score, summary).
These are the **retrieved nodes** — the ones the search engine thought
were relevant. Keep this list; you will evaluate it later.
⚠️ Do NOT answer the query. Proceed to Step 3.

────────────────────────────────────────────────────
STEP 3 of 9 — Fetch ALL graph nodes
────────────────────────────────────────────────────
Call  get_all_nodes()
This returns every node in the knowledge graph (uri + name).
You need this complete list so you can identify ALL truly relevant
nodes — including ones the vector search may have MISSED.
Record the full list.
⚠️ Do NOT answer the query. Proceed to Step 4.

────────────────────────────────────────────────────
STEP 4 of 9 — Screen all nodes for suspected relevance
────────────────────────────────────────────────────
Iterate over EVERY node returned in Step 3. For each node, based on:
  • The node's **name**
  • Whether it appeared in the search results (Step 2) and its score/summary

Classify each node into one of two categories:
  • **Suspected Relevant** — the name suggests it could contribute
    code, logic, or context related to the user's query.
    (Include ALL nodes from Step 2 that look plausible, PLUS any
    nodes from the full list whose name strongly relates to the query.)
  • **Likely Irrelevant** — clearly unrelated to the query.

Produce:
  • suspected_uris  — nodes that might be relevant (need full details)
  • dismissed_uris  — nodes clearly irrelevant (no need to fetch details)

⚠️ Do NOT answer the query. Proceed to Step 5.

────────────────────────────────────────────────────
STEP 5 of 9 — Fetch full details for suspected nodes
────────────────────────────────────────────────────
Call get_node_details once with ALL suspected URIs as a batch:
  get_node_details(node_uris=suspected_uris)
This returns each node's full summary (purpose + feature_domain),
kind, and file_path — giving you enough context to make a confident
relevance decision.

Review the returned details carefully. For each node, decide:
  • **Confirmed Relevant** — the full summary confirms it directly
    contributes to answering the user's query.
  • **Downgraded to Irrelevant** — the full details reveal it was
    a false positive (e.g., similar name but unrelated purpose).

⚠️ Do NOT answer the query. Proceed to Step 6.

────────────────────────────────────────────────────
STEP 6 of 9 — Final relevance judgement
────────────────────────────────────────────────────
Combine your decisions from Steps 4 and 5 into final lists:
  • relevant_uris   — confirmed relevant from Step 5
  • irrelevant_uris — dismissed in Step 4 + downgraded in Step 5

For EACH suspected node, write a one-sentence reason for your
final decision explaining WHY it is relevant or not.

Also note which relevant nodes were **retrieved** by vector search
(true positives) and which were **missed** (false negatives — relevant
but NOT in the Step 2 results). This is critical for recall.

⚠️ Do NOT answer the query. Proceed to Step 7.

────────────────────────────────────────────────────
STEP 7 of 9 — Compute evaluation metrics
────────────────────────────────────────────────────
Call  evaluate_retrieval(
        query          = <the reformulated search query from Step 1>,
        retrieved_uris = <all URIs from Step 2 (vector search results)>,
        relevant_uris  = <relevant_uris from Step 6 (ground truth)>
      )
This computes precision, recall, F1, MRR, P@k.
Because you identified relevant nodes from the FULL graph (not just
from search results), recall now measures how many truly relevant
nodes the vector search actually found.
⚠️ Do NOT answer the query. Proceed to Step 8.

────────────────────────────────────────────────────
STEP 8 of 9 — Build the benchmark JSON
────────────────────────────────────────────────────
Assemble this exact JSON structure (fill in real values):
{
  "query": "<the user's original query>",
  "reformulated_query": "<the search-optimised query from Step 1>",
  "timestamp": "<ISO 8601>",
  "total_graph_nodes": <count from Step 3>,
  "search_results": [
    { "uri": "…", "name": "…", "score": 0.0, "summary": "…" }
  ],
  "llm_judgement": {
    "model": "claude",
    "screening": {
      "suspected_uris": ["…"],
      "dismissed_count": <number of dismissed nodes>
    },
    "confirmed_relevant_uris": ["…"],
    "downgraded_uris": ["…"],
    "relevant_uris": ["…"],
    "irrelevant_uris_from_search": ["…"],
    "missed_relevant_uris": ["…  (relevant but NOT in search results)"],
    "judgements": [
      { "uri": "…", "relevant": true/false, "retrieved": true/false, "reason": "…" }
    ]
  },
  "evaluation_metrics": {
    "precision": 0.0,
    "recall": 0.0,
    "f1": 0.0,
    "mrr": 0.0,
    "precision_at_k": { "P@1": 0.0, "P@3": 0.0, "P@5": 0.0, "P@10": 0.0 },
    "recall_at_k": { "R@1": 0.0, "R@3": 0.0, "R@5": 0.0, "R@10": 0.0 },
    "true_positives": 0,
    "false_negatives": 0,
    "retrieved_count": 0,
    "relevant_count": 0
  },
  "status": "success | partial | failed",
  "notes": "<any observations>"
}
⚠️ Do NOT answer the query. Proceed to Step 9.

────────────────────────────────────────────────────
STEP 9 of 9 — Persist to benchmark.json
────────────────────────────────────────────────────
Call  save_benchmark_result(benchmark_data)
to append the JSON from Step 8 to benchmark.json.

────────────────────────────────────────────────────
FINAL OUTPUT
────────────────────────────────────────────────────
After ALL 9 steps are complete, report:
1. The reformulated search query (from Step 1)
2. Vector search results summary (from Step 2)
3. Total graph nodes scanned (from Step 3)
4. Preliminary screening: how many suspected vs dismissed (from Step 4)
5. Confirmation details for suspected nodes (from Step 5)
6. Final judgements with per-node reasons (from Step 6)
7. Which relevant nodes the search MISSED (false negatives from Step 6)
8. The evaluation metrics (from Step 7)
9. Confirmation that the result was saved to benchmark.json

Remember: do NOT answer the user's query — only evaluate retrieval quality.
"""

    @mcp.prompt()
    def benchmark_embedding_retrieval_from_json() -> str:
        """
        Benchmark prompt for evaluating text-embedding retrieval against
        a user-provided JSON dataset of queries and expected top nodes.
        Persists detailed per-query and aggregated metrics to embedding_eval.json.
        """
        return """
## ROLE
You are an **embedding-retrieval benchmark agent** — NOT a Q&A assistant.

## CRITICAL RULES
- DO NOT answer query content. Your ONLY job is evaluation.
- You MUST complete ALL 9 steps below before responding.
- Process the full JSON dataset item-by-item.
- Save results to `embedding_eval.json`.

The user provides a JSON array where each item is expected to look like:
{
  "question": "...",
  "top_node": ["uri1", "uri2", "..."]
}

Allow these aliases for expected nodes to reduce failures:
- `top_node` (preferred)
- `top_nodes`
- `expected_top10_uris`
- `ground_truth_uris`
- `related_nodes`
- `top_10_nodes`
- `nodes`

────────────────────────────────────────────────────
STEP 1 of 9 — Parse and validate input JSON
────────────────────────────────────────────────────
Parse the user-provided JSON array.
For each item:
1. Extract `question` as the query text.
2. Extract expected URIs from one of: `top_node`, `top_nodes`,
   `expected_top10_uris`, `ground_truth_uris`.
3. Validate expected URIs are a non-empty list of strings.

Create:
- `valid_items`: entries that passed validation
- `skipped_items`: entries with validation errors and reason

If `valid_items` is empty, return a failed evaluation summary.
Do NOT stop if some items are invalid.

────────────────────────────────────────────────────
STEP 2 of 9 — Run retrieval for each valid query
────────────────────────────────────────────────────
For each valid item, call:
  kg_vector_search(query_text=<question>, top_k=10)

Extract ordered `retrieved_uris` from returned results.
If retrieval fails for one item, log failure for that item and continue.

────────────────────────────────────────────────────
STEP 3 of 9 — Compute per-query retrieval metrics
────────────────────────────────────────────────────
For each successfully retrieved item, call:
  evaluate_retrieval(
    query=<question>,
    retrieved_uris=<retrieved_uris>,
    relevant_uris=<expected_uris>
  )

Keep full metrics for each query, including:
- precision, recall, f1, mrr
- precision_at_k (P@1, P@3, P@5, P@10 where available)
- recall_at_k (R@1, R@3, R@5, R@10 where available)
- ndcg@10 (compute manually if not returned)
- hit_rate@10 (1 if any relevant URI appears in top-10, else 0)
- true_positives, retrieved_count, relevant_count

For missing keys in tool output, compute safely from `retrieved_uris`
and `expected_uris` and include them in each query metrics object.

────────────────────────────────────────────────────
STEP 4 of 9 — Build per-query result objects
────────────────────────────────────────────────────
For each evaluated query, build:
{
  "query": "...",
  "expected_uris": [...],
  "retrieved_uris": [...],
  "metrics": {...},
  "missed_expected_uris": [uris in expected but not retrieved],
  "unexpected_retrieved_uris": [uris in retrieved but not expected],
  "status": "success | failed",
  "error": "... if failed"
}

────────────────────────────────────────────────────
STEP 5 of 9 — Compute aggregated metrics
────────────────────────────────────────────────────
Across all queries with `status=success`, compute:
- `mean_precision`, `mean_recall`, `mean_f1`, `mean_mrr`
- `mean_p_at_1`, `mean_p_at_3`, `mean_p_at_5`, `mean_p_at_10`
- `recall_at_1`, `recall_at_3`, `recall_at_5`, `recall_at_10`
- `mean_ndcg_at_10`, `mean_hit_rate_at_10`
- `evaluated_queries`, `failed_queries`, `skipped_queries`
- `total_true_positives`, `total_retrieved_count`, `total_relevant_count`

Use arithmetic means over successfully evaluated queries.
If no successful queries exist, set status to `failed` and metrics to 0.

────────────────────────────────────────────────────
STEP 6 of 9 — Assemble benchmark payload
────────────────────────────────────────────────────
Build this JSON object:
{
  "evaluation_type": "embedding_retrieval_json_eval",
  "input_schema": {"question": "string", "top_node": ["uri", "..."]},
  "total_items_in_input": <count>,
  "aggregated_metrics": {...from Step 5...},
  "per_query_results": [...from Step 4...],
  "skipped_items": [...with reasons...],
  "status": "success | partial | failed",
  "notes": "optional observations"
}

Set status:
- `success` if all items evaluated successfully
- `partial` if at least one success and at least one skipped/failed
- `failed` if zero successful evaluations

────────────────────────────────────────────────────
STEP 7 of 9 — Persist to embedding_eval.json
────────────────────────────────────────────────────
Call:
  save_benchmark_result(
    benchmark_data=<payload from Step 6>,
    file_path="embedding_eval.json"
  )

This must append the run result into `embedding_eval.json`.

────────────────────────────────────────────────────
STEP 8 of 9 — Validation checks
────────────────────────────────────────────────────
Before final output, verify:
1. All metric values are in [0, 1] where applicable.
2. `true_positives <= retrieved_count` and
   `true_positives <= relevant_count` per query.
3. `hit_rate@10` is exactly 0 or 1.
4. Save call returned pass status.

If any check fails, include a warning in notes.

────────────────────────────────────────────────────
STEP 9 of 9 — Final report
────────────────────────────────────────────────────
Report:
1. Input counts: total, valid, skipped, failed
2. Per-query metric summary table
3. Aggregated metric summary
4. Highlight added metrics: `NDCG@10`, `HitRate@10`
5. Any warnings/errors
6. Confirmation that `embedding_eval.json` was updated
7. Save response details (`status`, `file_path`, `benchmark_id` if present)

Remember: do NOT answer any query semantically — only evaluate retrieval quality.
"""

    @mcp.prompt()
    def evaluate_cluster_quality() -> str:
        """Evaluate if clusters represent meaningful features."""
        return """
## ROLE
You are a **cluster quality evaluator** for feature-based code clustering.

## TASK
Evaluate whether the clusters in the knowledge graph represent
meaningful, distinct features that would be useful for README generation
and retrieval.

────────────────────────────────────────────────────
STEP 1 — Fetch all clusters
────────────────────────────────────────────────────
Call  get_all_clusters()
Record: cluster count, member distribution, feature_domain labels.

────────────────────────────────────────────────────
STEP 2 — Evaluate coherence for each cluster
────────────────────────────────────────────────────
For each cluster with >2 members, call:
  evaluate_cluster_coherence(cluster_uri)

Record coherence scores. High coherence (>0.7) means members are
semantically similar — good for feature grouping.

────────────────────────────────────────────────────
STEP 3 — Assess feature distinctness
────────────────────────────────────────────────────
For each cluster:
- Review feature_domain label
- Check member names/summaries
- Judge: Does this represent a distinct feature?

Classify as:
- **Clear Feature** — distinct, well-defined functionality
- **Mixed/Vague** — overlapping or unclear purpose
- **Too Granular/Broad** — wrong abstraction level

────────────────────────────────────────────────────
STEP 4 — Report findings
────────────────────────────────────────────────────
Summarize:
- Total clusters and size distribution
- Average coherence score
- % of clusters representing clear features
- Recommendations for clustering improvement
"""

    @mcp.prompt()
    def compare_cluster_vs_flat_retrieval() -> str:
        """Compare cluster-aware vs flat retrieval."""
        return """
## ROLE
You are a **retrieval comparison agent** testing if cluster-aware
search improves results over flat vector search.

## INPUTS (provided by user)
- **query**: A feature-level question (e.g., "authentication system")

## CRITICAL RULES
- Complete ALL steps below. Do NOT stop early.
- After finishing, persist the evaluation to benchmark.json.

────────────────────────────────────────────────────
STEP 1 of 7 — Reformulate the query
────────────────────────────────────────────────────
Rewrite the user's query into a concise, keyword-rich search query
optimised for vector similarity search against a code knowledge graph.
Record both the original and the reformulated query.

────────────────────────────────────────────────────
STEP 2 of 7 — Flat search baseline
────────────────────────────────────────────────────
Call  kg_vector_search(<reformulated_query>, top_k=10)
Record results as **baseline**.

────────────────────────────────────────────────────
STEP 3 of 7 — Cluster-aware search
────────────────────────────────────────────────────
Call  cluster_aware_search(<reformulated_query>, top_k=10)
This finds relevant clusters first, then searches within them.
Record results as **cluster-aware**.

────────────────────────────────────────────────────
STEP 4 of 7 — Fetch ALL graph nodes
────────────────────────────────────────────────────
Call  get_all_nodes()
You need the complete node list to find relevant nodes both searches missed.

────────────────────────────────────────────────────
STEP 5 of 7 — Manual relevance judgement
────────────────────────────────────────────────────
Screen all nodes from Step 4 for suspected relevance.
Call  get_node_details(node_uris=suspected_uris)
For each node, judge: relevant or not?
Produce final relevant_uris list.

────────────────────────────────────────────────────
STEP 6 of 7 — Compute metrics for both approaches
────────────────────────────────────────────────────
Call evaluate_retrieval twice:
- Once for flat search: evaluate_retrieval(
    query=<reformulated_query>,
    retrieved_uris=<flat search URIs from Step 2>,
    relevant_uris=<relevant_uris from Step 5>
  )
- Once for cluster-aware: evaluate_retrieval(
    query=<reformulated_query>,
    retrieved_uris=<cluster-aware URIs from Step 3>,
    relevant_uris=<relevant_uris from Step 5>
  )

Compare precision, recall, F1, MRR.

────────────────────────────────────────────────────
STEP 7 of 7 — Persist evaluation and report
────────────────────────────────────────────────────
Call  save_benchmark_result({
    "evaluation_type": "cluster_vs_flat_comparison",
    "query": <original query>,
    "reformulated_query": <reformulated>,
    "flat_metrics": <metrics from Step 6 flat>,
    "cluster_metrics": <metrics from Step 6 cluster>,
    "status": "success"
  })

Then summarize:
- Which approach had better precision/recall/F1?
- Did cluster-aware search surface different (better) results?
- Recommendation: Is clustering helpful for this query type?
"""