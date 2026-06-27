# Agentic IDE Retrieval Benchmark Prompt

*Instructions: Copy and paste the text below into your Agentic IDE (like Cursor, Cline, or GitHub Copilot Workspace) to have the agent run the benchmark evaluation autonomously without needing an MCP server.*

---

**Prompt:**

Please help me evaluate the retrieval quality of our indexing pipeline. I need you to act as an automated benchmarking pipeline. We will evaluate how well our vector search retrieves relevant nodes from our knowledge graph.

**Inputs:**
- Queries CSV: `<insert_path_to_queries.csv>`
- All Nodes JSON: `<insert_path_to_nodes.json>`
- Target Repo ID: `<insert_repo_id>`

Please execute this evaluation autonomously by following these exact steps. You are encouraged to write and run temporary Python scripts to accomplish the data processing tasks.

### Step 1: Run Vector Searches
Write and execute a Python script that:
1. Loads the queries from the CSV file.
2. Imports our internal vector search function (e.g., `kg_vector_search` from `mcp_test.tools.kg_tools` or directly from the `src` modules).
3. For each query, runs the vector search `top_k=10` passing the specified `repo_id`.
4. Saves the results (query and its `retrieved_uris`) into a temporary JSON file (`temp_search_results.json`).

### Step 2: Relevance Judgement (LLM-as-a-Judge)
You will now act as the impartial judge. For each query:
1. Review the query and the retrieved nodes.
2. Search through the loaded `nodes.json` data to find any nodes that are **truly relevant** to the query. You can write a small script to pre-filter nodes by keyword if the graph is large, but ultimately use your own semantic understanding to decide which URIs are "Confirmed Relevant" (this forms the ground truth).
3. Record the ground truth `relevant_uris` for each query.

### Step 3: Compute Metrics
Write and execute a Python script to calculate the final metrics:
1. Load the `temp_search_results.json` and your judged `relevant_uris`.
2. For each query, calculate Precision, Recall, F1 score, and MRR. (You can import `evaluate_retrieval` from our codebase or implement it manually).
3. Calculate the aggregated means for these metrics across all queries.

### Step 4: Save the Final Report
Format the final results into a JSON structure containing:
- `timestamp`
- `repo_id`
- `total_queries`
- `aggregated_metrics` (mean precision, recall, f1, mrr)
- `per_query_results` (showing the query, retrieved_uris, relevant_uris, and individual metrics)

Write this JSON structure to a file named `agentic_benchmark.json` and provide a brief summary of the results in the chat.
