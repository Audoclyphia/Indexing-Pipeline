import os
import json
import re
from dotenv import load_dotenv
from src.services.llm.openrouter import OpenRouter

# Load environment variables
load_dotenv()

# Check and extract OpenRouter configuration
api_key = os.getenv("OPENROUTER_API_KEY")
model = os.getenv("OPENROUTER_MODEL", "meta-llama/llama-4-scout") # Fallback if not specified

if not api_key:
    print("WARNING: OPENROUTER_API_KEY is not set in the environment. The LLM calls will fail.")

# Initialize OpenRouter LLM
llm = OpenRouter(api_key=api_key, model=model)

# Evaluation dimensions & weights
DIMENSIONS = {
    "R": "Member Resolution (Is it clear who the members are and what they represent?)",
    "V": "Coverage (Does the summary cover all elements/nodes or leave major ones out?)",
    "M": "Member Relatedness (Are the elements in this cluster semantically and logically related?)",
    "A": "Summary Alignment (How well does the summary match the actual contents of the community?)",
    "B": "Boundary Precision (Are boundaries clean, or does the cluster include unrelated/leaked entities?)",
    "D": "Dependency Connectedness (Do elements inside have strong dependency links like imports/calls?)",
    "C": "Abstraction Consistency (Are the elements at the same level of abstraction?)"
}

WEIGHTS = {
    "R": 0.27,
    "V": 0.08,
    "M": 0.20,
    "A": 0.08,
    "B": 0.12,
    "D": 0.12,
    "C": 0.13
}

EVALUATION_PROMPT = """You are an LLM-as-a-judge designed to assess the quality of a community detected in a software codebase.
You will evaluate the community based on its name and its semantic summary.

Community Name: {name}
Community Summary: {summary}

Rate this community on a scale of 0.0 to 1.0 (where 0.0 is poor/unrelated and 1.0 is excellent/highly cohesive) across the following seven dimensions:
1. R (Member Resolution): Are the members and their role clearly defined and understandable from this description?
2. V (Coverage): Does the summary represent a broad and comprehensive coverage of the domain?
3. M (Member Relatedness): Are the concepts described related to each other semantically?
4. A (Summary Alignment): Is the summary aligned with what a single codebase module or layer should do?
5. B (Boundary Precision): Does the scope of the summary feel precise (not too broad or too narrow)?
6. D (Dependency Connectedness): Does the summary imply high logical dependency or interaction between its components?
7. C (Abstraction Consistency): Are the concepts at the same level of abstraction (e.g., not mixing low-level helper details with high-level system entry points)?

Format your response strictly as a JSON object with keys "R", "V", "M", "A", "B", "D", "C" mapping to float values between 0.0 and 1.0. Do not write any explanations, code blocks, or preamble. Example response:
{{
  "R": 0.85,
  "V": 0.75,
  "M": 0.90,
  "A": 0.80,
  "B": 0.85,
  "D": 0.70,
  "C": 0.95
}}"""

def evaluate_clusters(file_path):
    print(f"Reading clusters from {file_path}...")
    with open(file_path, "r", encoding="utf-8") as f:
        clusters = json.load(f)
    
    total_scores = {k: 0.0 for k in WEIGHTS.keys()}
    count = len(clusters)
    
    print(f"Evaluating {count} clusters...")
    for idx, cluster in enumerate(clusters):
        name = cluster.get("name", f"Cluster_{idx}")
        summary = cluster.get("summary", "")
        
        prompt = EVALUATION_PROMPT.format(name=name, summary=summary)
        
        try:
            response = llm.call(prompt).strip()
            scores = {}
            
            # Robust Regex Extraction: bypass JSON parsing entirely
            # Looks for "R": 0.85, R: 0.85, 'R': 0.85, R=0.85, etc.
            for key in WEIGHTS.keys():
                pattern = rf'["\']?{key}["\']?\s*[:=]?\s*([0-9]*\.?[0-9]+)'
                match = re.search(pattern, response, re.IGNORECASE)
                if match:
                    scores[key] = float(match.group(1))
                else:
                    scores[key] = 0.5 # Default fallback

            for k in WEIGHTS.keys():
                total_scores[k] += scores[k]
                
        except Exception as e:
            print(f"Error evaluating {name}: {e}. Raw response: {response}")
            # Fallback to default neutral scores on error
            for k in WEIGHTS.keys():
                total_scores[k] += 0.5
                
    # Compute averages
    avg_scores = {k: v / count for k, v in total_scores.items()}
    
    # Calculate Aggregate Score: S_cluster = sum(weight * score)
    s_cluster = sum(WEIGHTS[k] * avg_scores[k] for k in WEIGHTS.keys())
    
    return avg_scores, s_cluster, count

def main():
    leiden_path = "src/components/community_detection/LeidenClusters.json"
    louvain_path = "src/components/community_detection/LuovainClusters.json"
    
    print("=" * 60)
    print("EVALUATING LEIDEN CLUSTERS")
    print("=" * 60)
    leiden_scores, leiden_s, leiden_count = evaluate_clusters(leiden_path)
    
    print("\n" + "=" * 60)
    print("EVALUATING LOUVAIN CLUSTERS")
    print("=" * 60)
    louvain_scores, louvain_s, louvain_count = evaluate_clusters(louvain_path)
    
    print("\n" + "=" * 60)
    print("FINAL RESULTS COMPARISON")
    print("=" * 60)
    print(f"{'Metric / Dimension':<35} | {'Leiden (N=' + str(leiden_count) + ')':<15} | {'Louvain (N=' + str(louvain_count) + ')':<15}")
    print("-" * 72)
    for k in WEIGHTS.keys():
        desc = DIMENSIONS[k].split(" (")[0]
        print(f"{desc:<35} | {leiden_scores[k]:<15.4f} | {louvain_scores[k]:<15.4f}")
    print("-" * 72)
    print(f"{'Aggregate Score (S_cluster)':<35} | {leiden_s:<15.4f} | {louvain_s:<15.4f}")
    print("=" * 72)
    
    recommendation = "Equal"
    if leiden_s > louvain_s:
        recommendation = "Leiden"
        print("\nRecommendation: LEIDEN is the optimal algorithm based on aggregate cluster quality.")
    elif louvain_s > leiden_s:
        recommendation = "Louvain"
        print("\nRecommendation: LOUVAIN is the optimal algorithm based on aggregate cluster quality.")
    else:
        print("\nRecommendation: Scores are equal. Choose based on other criteria.")

    # Save results to JSON
    output_data = {
        "metadata": {
            "model_used": model,
            "weights": WEIGHTS
        },
        "leiden": {
            "count": leiden_count,
            "dimension_scores": leiden_scores,
            "aggregate_score": leiden_s
        },
        "louvain": {
            "count": louvain_count,
            "dimension_scores": louvain_scores,
            "aggregate_score": louvain_s
        },
        "recommendation": recommendation
    }

    output_file = "cluster_eval/features_eval/evaluation_results.json"
    with open(output_file, "w", encoding="utf-8") as f:
        json.dump(output_data, f, indent=4)
    print(f"\n✓ Saved evaluation results to {output_file}")

if __name__ == "__main__":
    main()
