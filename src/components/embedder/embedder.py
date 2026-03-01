from src.schemas.node import Node
from src.core.config import Settings

class Embedder:
    def __init__(self, config: Settings = None):
        self.config = config if config else Settings()
        self.embed_model = self.config.get_embed_model()
        self.code_embed_model = self.config.get_code_embed_model()
        
    def code_embedding(self, node: Node):
        code_content = node.code_snippet
        embedding = self.code_embed_model.encode(code_content)
        return embedding
        
        
    def seemantic_embed(self, node: Node):
        feature = node.summary.feature_domain or ""
        purpose = node.summary.purpose
        
        # Feature domain repeated to increase its weight in the embedding
        composite = f"{feature}. {feature}. {purpose}"
        embedding = self.embed_model.encode(composite)
        return embedding
    
    def embed(self, node: Node):
        composite = f"""
Name: {node.name}
URI: {node.uri}
Kind: {node.kind}
Path: {node.file_path}

Summary: {node.summary.purpose}


Feature Domain: {node.summary.feature_domain}


Code Snippet: {node.code_snippet}
        """
        
        embedding = self.embed_model.encode(composite)
        return embedding
    
    def embed_text(self, node: Node):
        text = f"""
Name: {node.name}
URI: {node.uri}
Kind: {node.kind}

Summary: {node.summary.purpose}
        """
        embedding = self.embed_model.encode(text)
        return embedding