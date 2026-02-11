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