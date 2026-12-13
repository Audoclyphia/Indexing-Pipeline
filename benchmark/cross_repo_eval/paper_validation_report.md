# Audoclyphia camera-ready validation report

Validated manuscript: `Audoclyphia_camera_ready_merged_revised.tex`

Validation date: 2026-09-10

## Overall result

The manuscript was checked against the five in-scope codebases, the saved evaluation JSON files, the PetClinic benchmark manifest and raw runs, the supplied human-evaluation workbook, and primary publication or official documentation sources. Material implementation overstatements were corrected. The resulting PDF compiles to exactly four A4 pages with no unresolved citations, unresolved references, overfull boxes, annotations, attachments, encryption, or unembedded fonts.

Two author-controlled facts remain outside independent verification: the anonymous A/B key for the human study and author/acknowledgment metadata. The cross-repository reference set also remains explicitly provisional pending the recorded second-author review.

## Embedding-model finding

- The old manuscript named `nomic-embed-text-v1.5` for all node embeddings.
- The current embedding service is configuration-driven. Its fallback is `all-MiniLM-L6-v2`, while the checked-in `.env` selects `sentence-transformers/all-mpnet-base-v2` for both text and code embeddings.
- Repository history contains a Nomic embedding evaluation, but no preserved run manifest proves that Nomic produced the archived documentation artifacts.
- The PetClinic cross-repository benchmark independently records `sentence-transformers/all-mpnet-base-v2` in its ground truth, manifest, results, and all three raw run files.
- The paper now states that the general backend is configurable, that the checked-in configuration selects the 768-dimensional MPNet checkpoint, and that the PetClinic benchmark used MPNet. It does not attribute the archived artifact runs to either Nomic or MPNet.

## Corrected implementation claims

1. Replaced the claim that every documentation agent follows ReAct. The code uses distinct LangGraph workflows; selected paths use tool calling, reflection, or QA retries.
2. Replaced the universal Pydantic-validation claim. Shared state is primarily `TypedDict`; Pydantic and schema validation are applied selectively.
3. Changed PR feedback from a repository-scoped “good/bad example” to repository-scoped corrective memory. FEEDBACK is stored through the negative/correction path; positive examples are written elsewhere after successful QA.
4. Qualified the README bound: each retrieval pass permits up to two gap-filling rounds, while a bounded remediation edge can repeat the pass.
5. Removed generic structural `CALLS` edges. The implemented structural relations include containment, use, inheritance, and implementation; inferred cross-repository calls use `EXTERNAL_REPO_CALL`.
6. Replaced broad schema-validation language with the implemented lightweight, document-specific checks, including OpenAPI structure and Mermaid syntax.
7. Qualified a “complete repository subgraph” as a subgraph built from supported, non-ignored files.

The event-driven RabbitMQ/Protobuf architecture, PostgreSQL metadata store, Neo4j graph store, four evaluated programming-language adapters, incremental URI/hash comparison, topology/token-aware semantic batching, Leiden/PageRank community context, project-scoped linker, thresholds, fan-out/fan-in execution, specialized artifact roles, and three verifier stages are supported by the checked-in code.

## Evaluation validation

### Archived artifacts and composite

- Deterministic category means were reproduced from seven canonical initialization snapshots and five nonempty update scenarios: README 0.696957 (`n=7`), API 0.808000 (`n=6`), UML 0.772700 (`n=6`), orchestration 0.988100 (`n=7`), comments 0.384420 (`n=5`), and changelog 0.712480 (`n=5`).
- Applying the stored category weights gives `S_det = 0.716242`.
- Archived AI-judge reports give `S_AI = 0.763764`; their judge-model identifier was not preserved.
- Nine internally consistent CLEAR records give `S_CLEAR = 0.757644`. Three records were excluded because total latency is zero while per-agent timings are nonzero. The local CLEAR implementation maps document-generation success and milestone completion to its last two stored dimensions.
- `0.40*S_det + 0.40*S_AI + 0.20*S_CLEAR = 0.743531`, reported as 74.35%.
- CodeWiki's final paper reports 68.79% with an average assessment standard deviation of 3.84. The arithmetic difference is 5.56 percentage points. Because the corpora and evaluation protocols differ, the paper now calls this a numerical/descriptive gap rather than a controlled superiority result.
- “RAGAS-inspired” was removed from the composite description. The archived lanes use custom rubric judges, and several health records explicitly state that no RAGAS LLM was active.

### Cross-repository benchmark

- The ground-truth file contains exactly three directed repository links and six direct client-method-to-endpoint HTTP links.
- The manifest records four pinned PetClinic revisions, one project identifier, MPNet embeddings, Gemini 2.5 Flash-Lite, temperature zero, thresholds 0.70 and 0.25, no pair cap, and three completed repetitions.
- Every run reports repository-level `TP=3, FP=0, FN=0, F1=1.0` and endpoint-level `TP=5, FP=2, FN=1, F1=0.76923`; candidate recall is `5/6`.
- The two false positives and one false negative match the saved manual error audit.
- The reference-set metadata records zero completed human annotators and status `pending_two_author_consensus`; the manuscript therefore labels the results provisional.

### Human study

- The supplied workbook contains 20 participants: nine students, nine junior developers, and two senior developers.
- The 60 preference responses contain six “No difference” selections.
- Under the project key Black=A, PetClinic=B, spdlog=A, the workbook reproduces Audoclyphia mean 4.1542, baseline mean 3.8833, paired difference 0.2708, 34 Audoclyphia preferences, 20 baseline preferences, and six ties.
- A 200,000-replicate participant-cluster bootstrap with seed 20260909 reproduces the rating-difference interval `[0.0500, 0.5125]` and non-tie preference interval `[0.4783, 0.7778]`, rounded in the paper.
- **Author confirmation required:** the workbook itself anonymizes Systems A and B and does not preserve the project-level key. No independent A/B key was located within the allowed files. The paper's system-attributed human results are valid only if Black=A, PetClinic=B, spdlog=A is the actual study assignment.

## Citation corrections

- Updated RepoAgent to its EMNLP 2024 System Demonstrations publication.
- Updated CodeWiki to its Findings of ACL 2026 publication; its 68.79 score and seven-repository/seven-language scope were confirmed.
- Added DocAgent's DOI.
- Replaced vague Neo4j, Protocol Buffers, LangGraph, and LangMem entries with official documentation citations.
- Added the official `all-mpnet-base-v2` model-card citation.
- Removed unused or misleading ReAct, Sentence-BERT, and RAGAS citations after the associated claims were corrected.

## Author-controlled metadata requiring confirmation

- Author names, affiliations, corresponding-author email, and the statement that Dr. Ahmed Moro, PhD, is Program Director at Siemens are treated as author-supplied metadata; they are not established by the software artifacts.
- IEEE allows one corresponding-author email, but the conference's own camera-ready instructions should determine whether all author emails are required.

## Final PDF checks

- Pages: 4
- Page size: A4
- PDF version: 1.7
- Fonts: all embedded/subset
- Overfull boxes: 0
- Undefined citations/references: 0
- Annotations/bookmarks/attachments: 0/0/0
- Encryption: none
- Visual review: all four pages render without clipping or overlap; both supplied figures remain intact.
