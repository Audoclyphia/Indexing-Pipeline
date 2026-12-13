# Audoclyphia Four-Page Paper Rebalance Implementation Plan

> **For agentic workers:** REQUIRED SUB-SKILL: Use superpowers:subagent-driven-development (recommended) or superpowers:executing-plans to implement this plan task-by-task. Steps use checkbox (`- [ ]`) syntax for tracking.

**Goal:** Produce an evidence-backed revision of `Codex Paper Edited.tex` that preserves the accepted paper's technical contribution and compiles to exactly four A4 IEEE pages.

**Architecture:** Treat `Paper Before Edits.tex` as an immutable authority for voice, metadata, and original technical structure, then surgically replace unsupported claims and evaluation material using the frozen evidence package. Fit the result by compacting optional prose and tables in a predetermined order, never by changing IEEE margins or body font size.

**Tech Stack:** IEEEtran LaTeX, Tectonic 0.17.0, Poppler (`pdfinfo`, `pdftoppm`), Python/pypdf, JSON evidence under `indexing-pipeline/benchmark/cross_repo_eval/`.

**Spec:** `indexing-pipeline/benchmark/cross_repo_eval/2026-09-09-paper-rebalance-design.md`

## Global Constraints

- `Paper Before Edits.tex` must remain byte-identical with SHA-256 `4B03244068DC582798C1B2F655CCA7C80E862B152CC95A8FC744A766DD6A6775`.
- Modify only `Codex Paper Edited.tex` and reproducibility/verification artifacts inside `indexing-pipeline/benchmark/cross_repo_eval/`.
- Write the final PDF to `output/pdf/Codex Paper Edited.pdf`.
- The final PDF must contain exactly four A4 pages; any other count fails acceptance.
- Use `IEEEtran[conference,a4paper]` with its normal body and bibliography sizes; do not change margins.
- Keep `ArchDiagram.png` and `indexing-pipeline-overview.png` unchanged and render both as wide figures preserving aspect ratio.
- Restore only code-verified technical details and claim-supported references.
- Preserve corrected deterministic, cross-repository, and human-study values exactly.
- Do not identify the blind-study baseline, restore CLEAR/AI-judge scores, or claim synchronization, general superiority, or language agnosticism.
- Do not commit or push; the paper source is outside a Git repository and the five repositories contain unrelated user changes.

---

### Task 1: Freeze inputs and establish the baseline

**Files:**
- Read: `Paper Before Edits.tex`
- Read: `Codex Paper Edited.tex`
- Read: `indexing-pipeline/benchmark/cross_repo_eval/reproducibility_manifest.json`
- Read: `indexing-pipeline/benchmark/cross_repo_eval/results.json`
- Read: `indexing-pipeline/benchmark/cross_repo_eval/petclinic_ground_truth.json`
- Read: `indexing-pipeline/benchmark/cross_repo_eval/manual_error_audit.json`
- Read: `Multi-AI-Agents-System/evals/output/camera_ready_deterministic_all.json`

**Interfaces:**
- Consumes: frozen source and evidence files.
- Produces: verified input hashes and a page-count baseline.

- [ ] **Step 1: Verify all frozen hashes**

Run `Get-FileHash -Algorithm SHA256` on the accepted source and all evidence files. Require exact agreement with the hashes in the specification.

- [ ] **Step 2: Compile the current edited source**

Run Tectonic 0.17.0 against `Codex Paper Edited.tex`, writing to `output/pdf/`. Record the current page count with `pdfinfo`.

- [ ] **Step 3: Render the baseline**

Render all pages at 160 DPI to `tmp/pdfs/codex-paper-baseline-*` and inspect title/author layout, both figures, tables, references, and column transitions.

### Task 2: Restore accepted-paper identity and narrative frame

**Files:**
- Modify: `Codex Paper Edited.tex`
- Authority: `Paper Before Edits.tex:31-99`

**Interfaces:**
- Consumes: accepted title, complete author block, concise corrected abstract, original introduction voice.
- Produces: camera-ready front matter and introduction without unsupported claims.

- [ ] **Step 1: Restore metadata verbatim**

Restore the accepted title `Audoclyphia: Automating Cross-Repository Documentation Using Knowledge Graphs` and the complete accepted author block, including four affiliations, Mohammad El-Ramly's ORCID, and all listed email addresses.

- [ ] **Step 2: Retain the corrected abstract**

Keep a 130--150 word abstract covering the maintenance problem, graph-and-agent design, seven-snapshot deterministic evidence, exploratory human difference with interval, and PetClinic linker result. Describe the reference set as source-audited and not independently adjudicated.

- [ ] **Step 3: Reconstruct the introduction conservatively**

Use the accepted living-document motivation and three system contributions, but replace exact unsupported productivity/decay percentages and RQ superiority language with cited qualitative motivation and narrowly evaluated contributions.

- [ ] **Step 4: Compile and check page count**

Compile immediately. Four pages is preferred; five pages triggers prose compaction before any further additions.

### Task 3: Restore the technical system contribution

**Files:**
- Modify: `Codex Paper Edited.tex`
- Verify against: `indexing-pipeline/src/`
- Verify against: `Multi-AI-Agents-System/app/`

**Interfaces:**
- Consumes: code-verified architecture, indexer, linker, agent, QA, and memory behavior.
- Produces: a technically explanatory `Audoclyphia Approach` section occupying approximately one full page plus the two wide figures.

- [ ] **Step 1: Restore architecture boundaries**

Describe GitHub event ingestion, RabbitMQ with Protobuf contracts, the Indexing Pipeline and Multi-Agent services, Platform Backend/Frontend, PostgreSQL metadata, and Neo4j project-scoped graph storage. Do not claim Protobuf speed or payload improvements.

- [ ] **Step 2: Restore repository indexing mechanics**

Explain file/dependency triage, parser routing for Python/Java/JavaScript/C++, stable URIs, structural relations, relation validation, code-hash comparison, added/modified/deleted entities, and stale-relation replacement.

- [ ] **Step 3: Restore semantic and community mechanics**

Explain topology-aware bounded batching, structured summaries with outbound/inbound signals, bounded validation/regeneration, configurable node embeddings, Leiden partitioning, PageRank representatives, cluster nodes, and incremental community maintenance. Do not state a production embedding dimension or fixed batch limits.

- [ ] **Step 4: Restore cross-repository linking mechanics**

Explain candidate flags, outbound/inbound signal separation, embedding prefiltering, LLM validation for explicit evidence, and confidence-scored `EXTERNAL_REPO_CALL` persistence within one project.

- [ ] **Step 5: Restore multi-agent mechanics**

Describe the Orchestrator, DocSynthesizer, README, UML, API, Comment, Changelog, and QA agents; typed LangGraph state; schema-constrained outputs; fan-out/aggregation; graph retrieval; and bounded repair loops. Describe repository-scoped feedback memory as implemented but unevaluated.

- [ ] **Step 6: Restore the QA sequence accurately**

Describe entity/structural/security/link checks, document-aware verification using claim/NLI or graph-structural strategies, and an LLM judge with newly retrieved peripheral graph context. Omit old millisecond timings, thresholds, class names, and skip behavior.

- [ ] **Step 7: Compile and enforce four pages**

If the source reaches five pages, compact duplicated system prose and agent examples before removing any mechanism listed above.

### Task 4: Preserve corrected evaluation with compact presentation

**Files:**
- Modify: `Codex Paper Edited.tex`
- Authority: frozen JSON and workbook statistics listed in the specification.

**Interfaces:**
- Consumes: corrected results and limitations.
- Produces: traceable deterministic, cross-repository, and human-study reporting.

- [ ] **Step 1: Merge deterministic evidence into one table**

Show README `0.697 (n=7)`, API `0.808 (n=6)`, UML `0.773 (n=6)`, orchestration `0.988 (n=7)`, comments `0.384 (n=5)`, and changelog `0.712 (n=5)`. Visually separate snapshot and update rows; do not compute a combined score.

- [ ] **Step 2: Retain the PetClinic protocol and errors**

Report the four pinned linker SHAs, fixed model/settings, three identical temperature-zero runs, repository confusion `3/0/0`, endpoint confusion `5/2/1`, candidate recall `5/6`, and the exact two service-confusion false positives plus `searchOwners` false negative. Preserve the six-client-method endpoint universe and state that repetitions test stability, not independent corpora.

- [ ] **Step 3: Retain corrected human results**

Report 20 participants (9 students, 9 junior, 2 senior), means `4.15` and `3.88`, paired difference `+0.27` with `[0.05,0.51]`, preferences `34/20/6`, non-tie share `63.0%`, all-judgment share `56.7%`, and non-tie interval `[47.8%,77.8%]`. Call the study exploratory.

- [ ] **Step 4: Preserve limitations and latency strategy**

Retain language, repository, participant, artifact-provenance, reference-set adjudication, API-parameter, and latency limitations. List debouncing, code-hash incremental parsing, embedding caching, bounded candidate pairing, and parallel agents as optimization directions.

- [ ] **Step 5: Compile and enforce four pages**

If over length, remove repeated metric definitions and convert the corpus table to one sentence before shortening corrected results.

### Task 5: Rebuild claim-driven related work and bibliography

**Files:**
- Modify: `Codex Paper Edited.tex`
- Read: `indexing-pipeline/benchmark/cross_repo_eval/literature_sources.md`

**Interfaces:**
- Consumes: retained claims and primary-source bibliographic metadata.
- Produces: resolved citations using IEEEtran's default bibliography font.

- [ ] **Step 1: Keep citations attached to retained claims**

Retain accepted citations for motivation, Neo4j, LangGraph, LangMem, ReAct, Doxygen/Sphinx, and related academic systems only where their claims remain. Do not restore the commercial-product capability matrix.

- [ ] **Step 2: Verify new literature metadata**

Verify RepoAgent, DocAgent, CodeWiki, and RepoDoc authors, titles, venues/years, and arXiv or DOI identifiers against the primary-source audit. Use the current CodeWiki title.

- [ ] **Step 3: Prefer prose to the literature table under pressure**

Keep the protocol-aware table only if the compiled paper remains four pages with readable text. Otherwise express corpus/language/maintenance/cross-repository-validation distinctions in compact prose.

- [ ] **Step 4: Check citation resolution**

Compile twice and scan the log for undefined citations or references. Require zero unresolved keys.

### Task 6: Four-page fit and final verification

**Files:**
- Modify: `Codex Paper Edited.tex`
- Create: `output/pdf/Codex Paper Edited.pdf`
- Update: `indexing-pipeline/benchmark/cross_repo_eval/reproducibility_manifest.json`

**Interfaces:**
- Consumes: complete revised manuscript.
- Produces: final source, four-page PDF, refreshed hashes, and verification evidence.

- [ ] **Step 1: Apply the deterministic cut order if needed**

Cut duplicated protocol/limitation prose, then convert the corpus table to prose, then convert the related-work table to prose, then remove agent examples and optional constants. Never cut corrected numerical results, uncertainty, endpoint scope, core system mechanics, accepted metadata, either figure, or claim-supporting citations.

- [ ] **Step 2: Run final compilation twice**

Compile with Tectonic 0.17.0 until cross-references stabilize. Require `pdfinfo` to report exactly `Pages: 4` and A4 dimensions.

- [ ] **Step 3: Inspect the complete final rendering**

Render every page at 160 DPI and inspect for clipping, overlaps, broken glyphs, unreadable tables, column-order errors, and figure-label legibility.

- [ ] **Step 4: Validate PDF internals**

Use pypdf and Poppler to require embedded/subset fonts, zero annotations/bookmarks/attachments/forms/JavaScript, and no encryption. Scan the LaTeX log for overfull boxes, font warnings, missing characters, and unresolved references.

- [ ] **Step 5: Validate claims and frozen source**

Require the accepted source hash to remain `4B03244068DC582798C1B2F655CCA7C80E862B152CC95A8FC744A766DD6A6775`. Check every paper number against the evidence package and scan the human-study section for named competitors and prohibited claims.

- [ ] **Step 6: Refresh final hashes**

Record SHA-256 hashes for `Codex Paper Edited.tex` and `output/pdf/Codex Paper Edited.pdf` in the reproducibility manifest without altering frozen raw evidence hashes.

- [ ] **Step 7: Deliver both artifacts**

Provide clickable access to `Codex Paper Edited.tex` and a final PDF citation. State that IEEE PDF eXpress remains the author's conference-account action and that independent reference-set adjudication remains outstanding unless the authors complete it.
