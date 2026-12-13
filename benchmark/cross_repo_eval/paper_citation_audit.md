# Audoclyphia paper citation and external-claim audit

Audit date: 2026-09-09

Source audited: `Audoclyphia_camera_ready_merged_revised.tex`

Scope: primary publication pages, authors' papers, and official project documentation for RepoAgent, DocAgent, CodeWiki, RepoDoc, Neo4j, Protocol Buffers, Sentence-BERT/`all-mpnet-base-v2`, LangGraph, ReAct, LangMem, RAGAS, and CLEAR. This report evaluates whether each citation exists, whether its metadata is correct, and whether it supports the manuscript claim. It does not validate Audoclyphia implementation claims from local code; those require a separate code/artifact audit.

## Findings requiring correction

### 1. RepoAgent bibliography is superseded

**Paper claim:** RepoAgent generates and maintains Python documentation using repository structure and Git hooks; Table I lists 9 repositories, one language, and a qualitative maintenance demonstration.

**Verdict:** **Supported.** The paper evaluates nine Python repositories, filters to Python files, and describes a Git pre-commit update mechanism. Its update evidence is a case demonstration; its broader documentation-generation evaluation also includes quantitative and human results.

**Bibliographic verdict:** **Outdated/incomplete.** The manuscript cites only the 2024 arXiv record, but a final EMNLP 2024 System Demonstrations paper exists.

**Recommended citation:** Q. Luo *et al.*, “RepoAgent: An LLM-Powered Open-Source Framework for Repository-level Code Documentation Generation,” in *Proc. 2024 Conf. Empirical Methods in Natural Language Processing: System Demonstrations*, Miami, FL, USA, pp. 436–464, 2024, doi: 10.18653/v1/2024.emnlp-demo.46.

Primary source: <https://aclanthology.org/2024.emnlp-demo.46/>

### 2. CodeWiki bibliography is superseded; comparison wording should be tightened

**Paper claims:** CodeWiki covers seven repositories and seven languages, reports `68.79% ± 3.84`, and has no maintenance evaluation. Audoclyphia's 74.35% is 5.56 points higher.

**Verdict:** **Supported with an interpretation warning.** The final paper evaluates seven repositories representing Python, Java, JavaScript, TypeScript, C, C++, and C#. It reports an average score of `68.79 ± 3.84`; the `3.84` is an average assessment standard deviation, not a confidence interval. Version-aware documentation is future work, so “no” maintenance evaluation is supported. The arithmetic `74.35 - 68.79 = 5.56` is correct.

**Wording verdict:** **Risky in the abstract.** “Numerically outperforming” still suggests a valid head-to-head comparison despite the different corpora, rubrics, judges, and aggregation rules. Use **“numerically exceeding CodeWiki's author-reported 68.79% by 5.56 percentage points”** and keep the non-comparability qualification in the evaluation section.

**Bibliographic verdict:** **Outdated.** The manuscript cites the 2025 arXiv record even though CodeWiki is now a peer-reviewed Findings of ACL 2026 paper.

**Recommended citation:** A. N. Hoang, M. Le-Anh, B. Le, and N. D. Q. Bui, “CodeWiki: Evaluating AI's Ability to Generate Holistic Documentation for Large-Scale Codebases,” in *Findings of the Association for Computational Linguistics: ACL 2026*, San Diego, CA, USA, pp. 5812–5827, 2026, doi: 10.18653/v1/2026.findings-acl.288.

Primary sources:

- <https://aclanthology.org/2026.findings-acl.288/>
- Score and uncertainty table: <https://aclanthology.org/2026.findings-acl.288.pdf>

### 3. Neo4j citation is not traceable enough

**Paper claim:** Audoclyphia stores project-scoped code entities and relations in Neo4j.

**Verdict:** **The product description is supported; Audoclyphia's use of it is not validated by the citation.** Official documentation establishes that Neo4j is a graph database and documents nodes, relationships, and Cypher. Whether Audoclyphia uses it as described must be verified from the five allowed codebases and artifacts.

**Bibliographic verdict:** **Too vague.** `Neo4j, Inc., "Neo4j Graph Database Management System," 2025` lacks a URL, edition/version, and access date.

**Recommended citation:** Neo4j, Inc., “The Neo4j Operations Manual,” 2026. [Online]. Available: <https://neo4j.com/docs/operations-manual/current/>. Accessed: Sep. 9, 2026.

Primary sources:

- <https://neo4j.com/docs/>
- <https://neo4j.com/docs/operations-manual/current/>

### 4. The Protocol Buffers citation is indirect and incomplete

**Paper claim:** Protocol Buffers define inter-service messages.

**Verdict:** **Supported by official documentation.** Google describes Protocol Buffers as a language- and platform-neutral mechanism for serializing typed structured data and notes their use for inter-server communications.

**Citation verdict:** **The cited paper exists, but it is not the most direct source.** It evaluates migration from JSON to Protobuf; the manuscript makes no serialization-performance claim. Prefer the official Protocol Buffers overview.

**Recommended citation:** Google, “Protocol Buffers Documentation: Overview.” [Online]. Available: <https://protobuf.dev/overview/>. Accessed: Sep. 9, 2026.

If the ICSOFT citation is retained, correct it to include pp. 193–200 and doi: `10.5220/0013459500003964`.

Primary sources:

- <https://protobuf.dev/overview/>
- <https://www.scitepress.org/PublishedPapers/2025/134595/>

### 5. Sentence-BERT does not by itself identify `all-mpnet-base-v2`

**Paper claim:** Each node receives a 768-dimensional `all-mpnet-base-v2` sentence embedding, cited to Sentence-BERT.

**Verdict:** **Partially supported.** The Sentence-BERT paper correctly supports bi-encoder sentence embeddings and cosine-similarity retrieval. It predates and does not document the exact `all-mpnet-base-v2` checkpoint. The official Sentence Transformers model card explicitly states that `all-mpnet-base-v2` maps sentences and paragraphs to a 768-dimensional vector space.

**Recommended action:** Keep Reimers and Gurevych for the method, but add or substitute the official model-card citation for the exact checkpoint and dimensionality. Whether this checkpoint was used by Audoclyphia must be established from code/configuration and the run manifest, not from the model card.

Primary sources:

- Sentence-BERT metadata and method: <https://aclanthology.org/D19-1410/>
- Exact model and dimension: <https://huggingface.co/sentence-transformers/all-mpnet-base-v2>

### 6. LangGraph and LangMem references are informal, invented-looking titles

**Paper claims:** LangGraph orchestrates stateful agent workflows; LangMem stores repository-scoped feedback examples for future prompts.

**Verdict:** **Framework capabilities are supported, but Audoclyphia's exact use is a local implementation claim.** Official LangGraph documentation describes it as a low-level orchestration framework/runtime for long-running stateful agents. Official LangMem documentation describes memory extraction, management, semantic retrieval, prompt optimization, and integration with LangGraph stores.

**Bibliographic verdict:** **Needs correction.** The entries `"LangGraph: Stateful orchestration for agents," 2025` and `"LangMem: A long-term memory layer for AI agents," 2025` are not identifiable papers and provide no URL or access date.

**Recommended citations:**

- LangChain, “LangGraph overview.” [Online]. Available: <https://docs.langchain.com/oss/python/langgraph/overview>. Accessed: Sep. 9, 2026.
- LangChain, “LangMem documentation.” [Online]. Available: <https://langchain-ai.github.io/langmem/>. Accessed: Sep. 9, 2026.

The official LangMem docs support storing/searching memories and prompt refinement. The more specific manuscript statement that a `FEEDBACK` intent stores a repository-scoped good/bad example should be cited to or verified from Audoclyphia's implementation.

### 7. RAGAS metadata is correct, but the methodological attribution is weak

**Paper claim:** Archived artifact evidence includes “RAGAS-inspired AI-judged quality,” with judges assessing accuracy, completeness, clarity, usefulness, coverage, actionability, and concordance.

**Verdict:** **Only partially supported.** The RAGAS paper introduces reference-free evaluation of retrieval-augmented generation and evaluates retrieval relevance/focus, faithful use of context, and generation quality. It does not define the manuscript's listed seven dimensions as a RAGAS metric suite. “RAGAS-inspired” is defensible only if archived prompts or evaluation code demonstrate that lineage.

**Recommended action:** If that provenance is not explicit in the evaluator artifacts, replace “RAGAS-inspired AI-judged quality” with **“archived AI-judged quality”** and cite RAGAS only when explaining the broader motivation for reference-free RAG evaluation.

**Bibliographic verdict:** **Correct.** Authors, EACL 2024 System Demonstrations venue, and pp. 150–158 match the primary record. Add doi: `10.18653/v1/2024.eacl-demo.16` if space permits.

Primary source: <https://aclanthology.org/2024.eacl-demo.16/>

### 8. CLEAR name and default equal weighting are supported

**Paper claim:** CLEAR equally weights Cost, Latency, Efficacy, Assurance, and Reliability.

**Verdict:** **Supported for the framework's default.** The preprint defines those five dimensions and specifies default equal weights of 0.2, while allowing application-specific weights. This external citation does not establish that Audoclyphia's archived computation implemented each dimension or normalization correctly; that must be checked against local evaluation code and raw data.

**Bibliographic verdict:** **Correct but should be labeled a preprint.** The title, sole author Sushant Mehta, arXiv identifier, and 2025 date match v1.

Primary source: <https://arxiv.org/abs/2511.14136> (framework definition and default weighting are in Section 3.2 of the HTML/PDF).

## Findings supported as written

### DocAgent

**Verdict:** **Supported.** DocAgent uses dependency-aware topological processing and specialized Reader, Searcher, Writer, Verifier, and Orchestrator agents. Its evaluation selected nine Python repositories. The paper reports no update or maintenance mechanism/evaluation, and identifies the Python focus as a limitation.

**Bibliographic verdict:** The manuscript's author/title/venue/year/pages are correct. Add the full venue details and doi: `10.18653/v1/2025.acl-demo.44` if space permits.

Primary source: <https://aclanthology.org/2025.acl-demo.44/>

### RepoDoc

**Verdict:** **Supported.** The v1 paper describes a repository knowledge graph, graph-based clustering/generation, semantic impact propagation, and selective incremental regeneration. It evaluates 24 repositories across eight languages; its incremental-update experiment is quantitative and restricted to Python repositories.

**Bibliographic verdict:** The manuscript's authors, title, arXiv identifier, and year are correct. As of the audit date, it remains an arXiv preprint.

Primary source: <https://arxiv.org/abs/2604.26523>

### ReAct

**Verdict:** **The conceptual citation is supported, with wording caveat.** ReAct interleaves reasoning traces and task-specific actions. The manuscript's phrase “think-then-act loop” is an informal simplification; “interleaved reasoning-and-action loop” is closer to the paper. The citation does not support Audoclyphia's “capped self-correction,” which must be verified from local implementation.

**Bibliographic verdict:** The 2023 ICLR citation is correct, though the complete author list is S. Yao, J. Zhao, D. Yu, N. Du, I. Shafran, K. Narasimhan, and Y. Cao.

Primary sources:

- <https://iclr.cc/virtual/2023/poster/11003>
- <https://arxiv.org/abs/2210.03629>

## Cross-system negative claim

**Paper claim:** “None of these four papers reports ground-truth validation of dependencies between separately versioned repositories.”

**Verdict:** **Supported within the named set, but phrase as a bounded literature finding.** The published evaluations of RepoAgent, DocAgent, CodeWiki, and RepoDoc use individual repositories and do not report cross-repository dependency ground truth.

**Recommended wording:** “The published evaluations of these four systems do not report ground-truth validation of dependencies between separately versioned repositories.” Avoid extending this to an absolute “no existing system” novelty claim.

## Priority summary

1. Replace or supplement the Sentence-BERT citation with the official `all-mpnet-base-v2` model card; separately verify which embedding model the archived generation runs and cross-repository benchmark used.
2. Update CodeWiki to its Findings of ACL 2026 publication and change “numerically outperforming” to “numerically exceeding.”
3. Update RepoAgent to its EMNLP 2024 publication.
4. Replace the vague LangGraph, LangMem, Neo4j, and Protocol Buffers entries with traceable official-documentation citations.
5. Remove “RAGAS-inspired” unless archived evaluator evidence explicitly supports that attribution.
6. Treat CLEAR's five dimensions/equal default weighting as externally supported, but validate Audoclyphia's implementation and data separately.

