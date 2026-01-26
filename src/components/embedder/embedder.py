from src.schemas.node import Node
from src.core.config import Settings

class Embedder:
    def __init__(self, config: Settings = None):
        self.config = config if config else Settings()
        self.embed_model = self.config.get_embed_model()
        
    def code_embedding(self, node: Node):
        code_content = node.code_snippet
        embedding = self.embed_model.encode(code_content)
        return embedding
        
        
    def seemantic_embed(self, node: Node):
        semantic_content = node.summary
        embedding = self.embed_model.encode(semantic_content)
        return embedding