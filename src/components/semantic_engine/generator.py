from src.core.config import Settings

from src.schemas.node import Node

class SemanticEngine:
    def __init__(self, config: Settings = None):
        self.config = config if config else Settings()

    def generate(self, node: Node):
        llm = self.config.get_llm()
        prompt_content = f"""You are an AI technical writer. Your task is to provide a high-level semantic analysis of the following code snippet. This analysis will be used as context to help write project documentation.

    Your analysis MUST:
    1.  Describe the code's purpose, functionality, and business logic in clear, plain English.
    2.  Focus only on what the code is intended to *do* and its role within a system.

    Your analysis MUST NOT:
    1.  Identify, mention, or allude to any potential code errors, bugs, or syntax issues.
    2.  Provide any suggestions, optimizations, refactoring ideas, or critiques of code style or quality.
    3.  Include any code snippets in your analysis.

    Based *only* on these rules, analyze the following code:

    ```
    {node.code_snippet}
    ```
    """
        return llm.call(prompt_content)