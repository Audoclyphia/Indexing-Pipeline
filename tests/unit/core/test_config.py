"""
Unit tests for Settings and RabbitMQSettings.
"""
import pytest
from unittest.mock import MagicMock, patch

from src.core.config import Settings, RabbitMQSettings, get_settings


class TestRabbitMQSettings:
    """Tests for RabbitMQSettings."""
    
    def test_rabbitmq_settings_default_values(self):
        """Test RabbitMQSettings with default values (without .env overrides).

        NOTE: RabbitMQSettings inherits SettingsConfigDict(env_file=".env", ...),
        so simply clearing os.environ is NOT enough — pydantic-settings still
        reads the project .env. We must also disable the env file via _env_file=None.
        """
        with patch.dict("os.environ", {}, clear=True):
            settings = RabbitMQSettings(_env_file=None)

            assert settings.url == "amqp://guest:guest@localhost:5672/"
            assert settings.heartbeat_seconds == 60
            assert settings.blocked_connection_timeout_seconds == 300
            assert settings.input_queue == "audoc_indexing"
            assert settings.output_queue == "audoc_generation"
            assert settings.backend_queue == "audoc_backend"
            assert settings.prefetch_count == 1
            assert settings.retry_delay_seconds == 5
            assert settings.publish_retry_count == 3
    
    def test_rabbitmq_settings_custom_values(self):
        """Test RabbitMQSettings with custom values."""
        settings = RabbitMQSettings(
            url="amqp://user:pass@example.com:5672/vhost",
            heartbeat_seconds=120,
            blocked_connection_timeout_seconds=600,
            input_queue="custom_input",
            output_queue="custom_output",
            backend_queue="custom_backend",
            prefetch_count=5,
            retry_delay_seconds=10,
            publish_retry_count=5
        )
        
        assert settings.url == "amqp://user:pass@example.com:5672/vhost"
        assert settings.heartbeat_seconds == 120
        assert settings.blocked_connection_timeout_seconds == 600
        assert settings.input_queue == "custom_input"
        assert settings.output_queue == "custom_output"
        assert settings.backend_queue == "custom_backend"
        assert settings.prefetch_count == 5
        assert settings.retry_delay_seconds == 10
        assert settings.publish_retry_count == 5
    
    @patch.dict("os.environ", {
        "RABBITMQ_URL": "amqp://env:pass@env.com:5672/",
        "RABBITMQ_HEARTBEAT_SECONDS": "90",
        "RABBITMQ_INPUT_QUEUE": "env_input"
    })
    def test_rabbitmq_settings_env_prefix_parsing(self):
        """Test RabbitMQSettings reads from environment with RABBITMQ_ prefix."""
        settings = RabbitMQSettings()
        
        assert settings.url == "amqp://env:pass@env.com:5672/"
        assert settings.heartbeat_seconds == 90
        assert settings.input_queue == "env_input"


class TestSettings:
    """Tests for Settings."""
    
    def test_settings_default_values(self):
        """Test Settings with default values."""
        settings = Settings()
        
        assert isinstance(settings.rabbitmq, RabbitMQSettings)
        assert settings._llm_model is None
        assert settings._embed_model is None
        assert settings._knowledge_graph is None
        assert settings._code_embed_model is None
        assert settings.repository is None
        assert settings.semantic_validation_enabled is True
        assert settings.semantic_validation_faithfulness_threshold == 0.75
        assert settings.semantic_validation_truthfulness_threshold == 0.75
        assert settings.semantic_validation_rubric_threshold == 0.70
        assert settings.semantic_validation_max_retries == 1
        assert settings.semantic_validation_max_nodes_per_call == 10
        assert settings.semantic_validation_fail_open is True
        assert settings.semantic_validation_max_code_chars == 5000
        assert settings.semantic_validation_rubric_path == ""
        assert settings.semantic_validation_max_workers == 3
    
    def test_settings_supported_languages(self):
        """Test Settings has expected supported languages."""
        settings = Settings()
        
        assert "python" in settings.supported_languages
        assert "java" in settings.supported_languages
        assert "javascript" in settings.supported_languages
        assert "cpp" in settings.supported_languages
        assert "html" in settings.supported_languages
        
        assert settings.supported_languages["python"] == ["py"]
        assert settings.supported_languages["java"] == ["java"]
        assert "js" in settings.supported_languages["javascript"]
        assert "cpp" in settings.supported_languages["cpp"]
        assert settings.supported_languages["html"] == ["html"]
    
    def test_settings_dependency_file_names(self):
        """Test Settings contains expected dependency file names."""
        settings = Settings()
        
        expected_files = [
            "requirements.txt",
            "package.json",
            "pom.xml",
            "Pipfile",
            "pyproject.toml",
            "package-lock.json",
            "yarn.lock",
            "pnpm-lock.yaml",
            "Dockerfile",
            "Makefile"
        ]
        
        for expected_file in expected_files:
            assert expected_file in settings.dependency_file_names
    
    def test_settings_irrelevant_directories(self):
        """Test Settings contains irrelevant directories."""
        settings = Settings()
        
        assert "__pycache__" in settings.irrelevant_directories
        assert ".venv" in settings.irrelevant_directories
        assert "venv" in settings.irrelevant_directories
        assert ".git" in settings.irrelevant_directories
    
    @patch("src.services.llm.openrouter.OpenRouter")
    def test_get_llm_lazy_loads(self, mock_openrouter_class):
        """Test get_llm() lazy-loads and returns LLM instance."""
        mock_llm_instance = MagicMock()
        mock_openrouter_class.return_value = mock_llm_instance
        
        settings = Settings()
        assert settings._llm_model is None
        
        llm = settings.get_llm()
        
        assert llm == mock_llm_instance
        assert settings._llm_model == mock_llm_instance
        mock_openrouter_class.assert_called_once()
    
    @patch("src.services.llm.openrouter.OpenRouter")
    def test_get_llm_returns_same_instance_on_repeated_calls(self, mock_openrouter_class):
        """Test get_llm() returns same instance on repeated calls."""
        mock_llm_instance = MagicMock()
        mock_openrouter_class.return_value = mock_llm_instance
        
        settings = Settings()
        
        llm1 = settings.get_llm()
        llm2 = settings.get_llm()
        
        assert llm1 is llm2
        mock_openrouter_class.assert_called_once()
    
    @patch("src.services.embedding.sentence_transformer.SentenceTransformerEmbedding")
    def test_get_embed_model_lazy_loads(self, mock_embedding_class):
        """Test get_embed_model() lazy-loads and returns embedding instance."""
        mock_embed_instance = MagicMock()
        mock_embedding_class.return_value = mock_embed_instance
        
        settings = Settings()
        assert settings._embed_model is None
        
        embed = settings.get_embed_model()
        
        assert embed == mock_embed_instance
        assert settings._embed_model == mock_embed_instance
        mock_embedding_class.assert_called_once()
    
    @patch("src.services.embedding.sentence_transformer.SentenceTransformerEmbedding")
    def test_get_embed_model_returns_same_instance_on_repeated_calls(self, mock_embedding_class):
        """Test get_embed_model() returns same instance on repeated calls."""
        mock_embed_instance = MagicMock()
        mock_embedding_class.return_value = mock_embed_instance
        
        settings = Settings()
        
        embed1 = settings.get_embed_model()
        embed2 = settings.get_embed_model()
        
        assert embed1 is embed2
        mock_embedding_class.assert_called_once()
    
    @patch.dict("os.environ", {"CODE_EMBEDDING_MODEL_NAME": "custom-code-model"})
    @patch("src.services.embedding.sentence_transformer.SentenceTransformerEmbedding")
    def test_get_code_embed_model_uses_env_variable(self, mock_embedding_class):
        """Test get_code_embed_model() uses CODE_EMBEDDING_MODEL_NAME from env."""
        mock_code_embed_instance = MagicMock()
        mock_embedding_class.return_value = mock_code_embed_instance
        
        settings = Settings()
        code_embed = settings.get_code_embed_model()
        
        assert code_embed == mock_code_embed_instance
        mock_embedding_class.assert_called_once_with(model_name="custom-code-model")
    
    @patch("src.services.knowledge_graph.neo4j.Neo4jKnowledgeGraph")
    def test_get_knowledge_graph_lazy_loads(self, mock_kg_class):
        """Test get_knowledge_graph() lazy-loads and returns KG instance."""
        mock_kg_instance = MagicMock()
        mock_kg_class.return_value = mock_kg_instance
        
        settings = Settings()
        settings.repository = None
        assert settings._knowledge_graph is None
        
        kg = settings.get_knowledge_graph()
        
        assert kg == mock_kg_instance
        assert settings._knowledge_graph == mock_kg_instance
        mock_kg_class.assert_called_once_with(repo_id=None)
    
    @patch("src.services.knowledge_graph.neo4j.Neo4jKnowledgeGraph")
    def test_get_knowledge_graph_with_repository(self, mock_kg_class):
        """Test get_knowledge_graph() passes repo_id when repository is set."""
        from src.schemas.entities.repository import Repository
        
        mock_kg_instance = MagicMock()
        mock_kg_class.return_value = mock_kg_instance
        
        repo = Repository(
            name="repo",
            owner="test",
            full_name="test/repo",
            clone_url="https://github.com/test/repo.git",
            html_url="https://github.com/test/repo",
            default_branch="main"
        )
        
        settings = Settings()
        settings.repository = repo
        
        kg = settings.get_knowledge_graph()
        
        mock_kg_class.assert_called_once_with(repo_id="test/repo")
    
    def test_get_settings_caching(self):
        """Test get_settings() returns cached instance."""
        # Clear the cache first
        get_settings.cache_clear()
        
        settings1 = get_settings()
        settings2 = get_settings()
        
        assert settings1 is settings2
