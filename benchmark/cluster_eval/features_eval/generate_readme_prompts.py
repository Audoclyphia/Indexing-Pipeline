import json
from src.core.config import Settings

# Path to the comparison file
data_path = 'benchmark/cluster_eval/features_eval/readme_comparison.json'

# Load the data
def load_data(path):
    with open(path, 'r', encoding='utf-8') as f:
        return json.load(f)


def build_prompt(features):
    """
    features: list of strings, each describing one feature (from cluster summaries or nodes)
    """
    feature_list = "\n".join(f"- {desc}" for desc in features)  # simple bullet list for context
    
    prompt = f"""You are an expert technical writer creating a "Features" section for a software project's README.
You will receive a list of raw feature descriptions, which may contain overlapping or very granular points.
Your task is to synthesize these into a polished, cohesive features section that would appeal to developers reading the README.

**Guidelines:**
- Start with a level‑2 heading: `## Features`.
- Optionally include a brief introductory sentence.
- Write a series of bullet points (using markdown `- `) that capture the **key capabilities** of the project.
- **Do not simply copy the input list.** Use it as context to understand what the project does. Then craft your own descriptions that are clear, benefit‑oriented, and engaging.
- You may combine related features, rephrase, or omit redundancies. The final list should be concise yet comprehensive.
- Use parallel structure and active voice. Each bullet should typically have a bolded feature name followed by a colon and a description (e.g., `- **Fast Indexing**: Quickly scans code and builds a knowledge graph.`).
- Aim for 5–10 bullets, but adjust based on the project's complexity.
- Output **only** the markdown section, with no extra commentary.

**Example:**

Input raw descriptions:
- JWT-based authentication
- User login and registration
- Token refresh mechanism
- WebSocket support for real-time updates
- Live data sync across clients
- CSV export
- PDF report generation
- Customizable report templates

Output:
## Features

- **JWT Authentication**: Secure user authentication with login, registration, and token refresh, providing stateless access control.
- **Real-time Sync**: Leverage WebSockets to synchronize data across clients instantly, enabling live collaboration.
- **Report Export**: Generate and download reports in CSV or PDF formats, with support for customizable templates.

Now, generate the features section for the following raw descriptions. Be creative and professional.

Raw descriptions:
{feature_list}

Output:
"""
    return prompt

def main():
    data = load_data(data_path)
    clustering_features = data['clustering']['features']
    # directory_features = data['directory_based']['features']
    # flat_features = data['flat_important']['features']

    clustering_prompt = build_prompt(clustering_features)
    # directory_prompt = build_prompt(directory_features)
    # flat_prompt = build_prompt(flat_features)
    
    config = Settings()
    llm = config.get_llm()

    print("Calling LLM for clustering prompt...")
    clustering_response = llm.call(clustering_prompt)
    # print("Calling LLM for directory-based prompt...")
    # directory_response = llm.call(directory_prompt)
    # print("Calling LLM for flat important prompt...")
    # flat_response = llm.call(flat_prompt)

    with open('benchmark/cluster_eval/features_eval/readme_features_clustering.txt', 'w', encoding='utf-8') as f:
        f.write(clustering_response)
    # with open('cluster_eval/features_eval/readme_features_directory_based.txt', 'w', encoding='utf-8') as f:
    #     f.write(directory_response)
    # with open('cluster_eval/features_eval/readme_features_flat_important.txt', 'w', encoding='utf-8') as f:
    #     f.write(flat_response)

    print('LLM responses saved:')
    print('readme_features_clustering.txt')
    # print('readme_features_directory_based.txt')
    # print('readme_features_flat_important.txt')

if __name__ == '__main__':
    main()
