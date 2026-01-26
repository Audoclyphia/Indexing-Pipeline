from src.schemas.node import Node
from src.core.config import Settings

class FileChecker:
    def __init__(self, config: Settings = None):
        self.config = config if config else Settings()
        self.supported_languages = self.config.supported_languages
        self.dependency_file_names = self.config.dependency_file_names
        self.irrelevent_directories = self.config.irrelevant_directories
        
    def is_irrelevent(self, file_path: str) -> bool:
        if any(dep_file in file_path for dep_file in self.irrelevent_directories):
            return True
        return False
    
    
    def get_file_language(self, file_path: str):
        extension = file_path.split('.')[-1]
        for lang, exts in self.supported_languages.items():
            if extension in exts:
                return lang
        return None
    
    def is_dependency_file(self, file_path: str) -> bool:
        if any(dep_file in file_path for dep_file in self.dependency_file_names):
            return True
        return False