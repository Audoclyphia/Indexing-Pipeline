# Audoclyphia Camera-Ready Rebalance Design

## Authority and outputs

- `Paper Before Edits.tex` is the authoritative accepted-paper source and must remain unchanged. Its frozen SHA-256 is `4B03244068DC582798C1B2F655CCA7C80E862B152CC95A8FC744A766DD6A6775`.
- `Codex Paper Edited.tex` is the editable camera-ready source.
- The compiled deliverable is `D:/FCAI materials/Graduation Project/Code/output/pdf/Codex Paper Edited.pdf`.
- The PDF must be exactly four A4 IEEEtran conference pages. Five pages is a failed build, not an acceptable draft.
- Restore the accepted title and complete author block verbatim, including affiliations, ORCID, and email addresses, unless an author explicitly approves a documented change.

## Revision strategy

Use a surgical merge rather than a new narrative. Preserve the accepted paper's section order, terminology, and explanatory voice. Replace only material required by the reviews or contradicted by preserved evidence. The result should read as the accepted paper strengthened for camera-ready submission.

The paper must make the system technically comprehensible and make every evaluation claim traceable to the saved evidence package. Full experimental reproduction is delegated to the manifest and benchmark files rather than being claimed from four pages of prose alone.

## Content allocation

1. **Abstract and introduction.** Keep the concise 130--150 word abstract and the accepted paper's living-document motivation. State the implemented four-language scope and narrow cross-repository contribution. Do not restore unsupported superiority, synchronization, or language-agnostic claims.
2. **Related work.** Keep the compact protocol-aware comparison. Retain every accepted citation whose supported claim remains in the paper, and remove a reference only when its claim is removed. Restore foundational citations where the text uses them: Neo4j/property graphs, LangGraph, LangMem, ReAct, embedding methods, traditional documentation tools, and closely related repository-documentation systems. Verify metadata for new sources such as RepoAgent and RepoDoc from primary publications. Do not restore commercial-product lists merely to increase the count.
3. **Architecture overview.** Preserve the accepted event-driven description: GitHub Integration Service, RabbitMQ, Protobuf message contracts, Indexing Pipeline Service, Multi-Agent Service, Platform Backend/Frontend, PostgreSQL for account/project metadata, and Neo4j for project-scoped code entities and relations. Preserve repository and project identifiers on graph nodes. Do not attach performance claims to Protobuf.
4. **Indexing pipeline.** Restore an explanatory progression from repository events to project graph:
   - file triage and parser routing for Python, Java, JavaScript, and C++;
   - stable URIs, code hashes, added/modified/deleted handling, relation validation, and stale-edge removal;
   - topology-aware, token-bounded semantic batches, structured summaries, bounded validation/regeneration, and node embeddings; numeric batch limits are configuration-dependent and must not be hard-coded in the paper;
   - Leiden communities with PageRank-selected representatives and incremental community updates;
   - outbound/inbound interaction signals, embedding prefilter, LLM validation, and persisted `EXTERNAL_REPO_CALL` edges.
5. **Multi-agent service.** Restore agent responsibilities and coordination:
   - orchestrator and DocSynthesizer boundaries;
   - README, UML, API, comment, and changelog specialization;
   - typed LangGraph states, schema-constrained outputs, fan-out/aggregation, and bounded correction loops;
   - the implemented QA sequence: entity/structural/security/link checks; document-type-aware verification using claim decomposition and NLI for prose or graph/structural strategies for structured artifacts; and an LLM judge supplied with newly retrieved peripheral graph context. Do not restore fixed timings, thresholds, strategy-class names, or conditional-skip claims;
   - repository-scoped feedback memory as an implemented mechanism whose learning effect was not evaluated.
6. **Evaluation.** Preserve the corrected deterministic denominators, five valid update scenarios, three PetClinic linker runs, false-positive/false-negative audit, exploratory human statistics and cluster-bootstrap intervals, corpus provenance, and latency trade-off discussion. State that the identical temperature-zero repetitions test execution stability rather than independent corpora. Distinguish the seven archived artifact snapshot SHAs from the four PetClinic linker SHAs and preserve the six-client-method endpoint universe and exclusions. Describe the link set in publication-facing prose as a `source-audited reference set that was not independently adjudicated`; do not publish internal workflow wording such as `pending two-author confirmation`.
7. **Conclusion and limitations.** Keep claims no broader than the evidence. Restore the accepted acknowledgment's sponsorship program, supervisor, and mentor names; minor grammatical correction is allowed, but its substantive content must not be removed.

## Factual policy

Every restored implementation detail must be checked against the five authorized codebases. Configuration-dependent values must be described as defaults or evaluation settings. Remove or qualify values that conflict with code. In particular:

- Do not restore fixed Protobuf performance improvements.
- Do not restore the 20,000-token/20-node semantic-batch claim. The checked-in environment and multiple batcher implementations expose different limits, so describe batching qualitatively as topology-aware and bounded.
- Distinguish embedding scopes. The accepted Nomic node-embedding claim is stale relative to the checked-in configuration, which selects `sentence-transformers/all-mpnet-base-v2`; the PetClinic benchmark independently freezes that same model. State the benchmark model exactly, but describe production embeddings as configurable unless a frozen run artifact establishes the model and dimensionality. Do not silently retain the Nomic model or its dimensionality.
- Do not restore fixed QA tier timings.
- Do not call the system language/framework agnostic.
- Do not claim synchronized sibling-document propagation or measured preference-learning improvement.
- Do not identify the anonymous human-study baseline by product name. Product names may appear in related work only when they support a separately cited technical comparison.
- Do not report the legacy combined deterministic score or CLEAR/AI-judge table.

## Four-page typesetting policy

- Keep `IEEEtran[conference,a4paper]`; do not change margins or base font size.
- Keep both supplied PNGs unchanged: `ArchDiagram.png` labeled as the overall Audoclyphia architecture and `indexing-pipeline-overview.png` labeled as the indexing flow. Render each as `figure*` at approximately `0.98\textwidth`, preserve its natural aspect ratio, and keep each figure-plus-caption footprint at or below `0.29\textheight`.
- Recover space first by removing repetition, shortening captions, merging adjacent explanatory paragraphs, compacting tables, and using concise bibliography entries.
- Never reduce body text below IEEEtran's normal conference setting. Use IEEEtran's class-default bibliography size; shorten entries instead of shrinking references. Tables may use `\scriptsize` but nothing smaller, and must pass the rendered-legibility gate.
- Compile after every material section merge. If the build reaches five pages, reduce prose before adding further content.

Mandatory retention order under page pressure:

1. corrected quantitative evidence, uncertainty, endpoint-universe definition, and limitations;
2. accepted title/author metadata, abstract, acknowledgment, and both figures;
3. architecture boundaries, incremental graph construction, cross-repository linker, agent orchestration, and QA sequence;
4. claim-supporting references.

Cut or compact in this order before touching mandatory material: duplicated protocol/limitation prose; the standalone corpus table (convert to compact prose); the related-work table (convert to protocol-aware prose); agent-specific examples; optional implementation constants. The deterministic snapshot and update tables may be merged into one compact table, but their denominators and separate category values must remain visible.

## Evidence authorities

Implementation revisions are checked against these repositories and frozen component revisions:

- `indexing-pipeline` — `c2339e8cee429ca0da410c2758cf3fcf9848fe3f`
- `Github-Integration-Service` — `eb2297d130dc14f9efb33b7631958542dacd8cea`
- `Multi-AI-Agents-System` — `7201613f6009d7dac2361a21fd6366880bab6119`
- `Platform-Backend` — `7e013819ee726ac11c8964f67269a35fc510c1da`
- `Platform-Frontend` — `fb0e3cb73a5faa29d40e916624a2b77b31ff62a0`

Numerical authorities are:

- `Multi-AI-Agents-System/evals/output/camera_ready_deterministic_all.json` — SHA-256 `98300C03EE4B1A170FDD359E2C8A4E4C3213163B82BA4243B8E7EF75797F6D3F`;
- `C:/Users/Daniel Sameh/Downloads/Audoclyphia_ Automating Cross-Repository Software Documentation Human Evaluation (Responses) (2).xlsx` — SHA-256 `78AA1E77A98225C3E98C45CF2C6DDDD48CD51F4BFAE3A885556B9AE9111F7603`;
- `indexing-pipeline/benchmark/cross_repo_eval/results.json` — SHA-256 `59CEA693A02B624F62DEEBF5B697D997374A1CFE810B924E8FDCC5C9F6ECD01B`;
- `indexing-pipeline/benchmark/cross_repo_eval/petclinic_ground_truth.json` — SHA-256 `83B75507C47A45AC3A6A8643DBB7F2DBDDF249BD033A36C1A06D02BB65C45382`;
- `indexing-pipeline/benchmark/cross_repo_eval/manual_error_audit.json` — SHA-256 `FC33218DD37ABCF20E5C263D91DB002A106826DB2BA546D7A8FD381DB46F14F6`;
- `indexing-pipeline/benchmark/cross_repo_eval/reproducibility_manifest.json` — SHA-256 `C51237AAE87652A39773D249E03C7C437D7EC9AA7ED4B6AD7000993BBB603A53`.

## Verification gates

The revision is complete only when all gates pass:

1. `Paper Before Edits.tex` still hashes to `4B03244068DC582798C1B2F655CCA7C80E862B152CC95A8FC744A766DD6A6775`.
2. `pdfinfo` reports exactly four A4 pages.
3. No overfull boxes, clipping, broken citations, missing glyphs, or unresolved references occur.
4. All PDF fonts are embedded/subset; there are no annotations, bookmarks, attachments, forms, JavaScript, or encryption.
5. Both figures and all tables are legible in rendered page images.
6. Every numerical claim matches the saved deterministic, cross-repository, or human-study artifacts.
7. A context-aware static scan confirms prohibited claims and named human-study competitors are absent from the human-study description; legitimate, cited related-work mentions remain allowed.
8. The final `.tex` and matching PDF are both delivered.
9. Every citation key resolves. For every source newly added to the accepted bibliography, authors, title, venue, year, and DOI or arXiv identifier (when one exists) are verified against the primary publication.

IEEE PDF eXpress submission remains an external author action because it requires conference-specific access.
