"""
Configuration management for NeuroQuery AI.
Centralizes all application settings with environment variable support.
"""
import os
from dotenv import load_dotenv
from dataclasses import dataclass, field
from typing import Optional, List
from pathlib import Path

load_dotenv()


@dataclass
class PineconeConfig:
    """Pinecone vector database configuration."""
    api_key: str = field(default_factory=lambda: os.getenv("PINECONE_API_KEY", ""))
    environment: str = field(default_factory=lambda: os.getenv("PINECONE_ENVIRONMENT", "us-east-1"))
    index_name: str = field(default_factory=lambda: os.getenv("INDEX_NAME", "gen-ai-rag"))
    vector_dimension: int = field(default_factory=lambda: int(os.getenv("VECTOR_DIMENSION", "384")))
    similarity_metric: str = field(default_factory=lambda: os.getenv("SIMILARITY_METRIC", "cosine"))
    top_k: int = field(default_factory=lambda: int(os.getenv("TOP_K", "5")))
    namespace: str = field(default_factory=lambda: os.getenv("PINECONE_NAMESPACE", "neuroquery-default"))
    cloud_provider: str = "aws"
    region: str = "us-east-1"


@dataclass
class ModelConfig:
    """LLM and embedding model configuration."""
    llm_model: str = field(default_factory=lambda: os.getenv("LLM_MODEL", "llama-2-7b-chat"))
    embedding_model: str = field(default_factory=lambda: os.getenv(
        "EMBEDDING_MODEL", "sentence-transformers/all-MiniLM-L6-v2"
    ))
    chunk_size: int = field(default_factory=lambda: int(os.getenv("CHUNK_SIZE", "500")))
    chunk_overlap: int = field(default_factory=lambda: int(os.getenv("CHUNK_OVERLAP", "50")))
    max_new_tokens: int = field(default_factory=lambda: int(os.getenv("MAX_NEW_TOKENS", "512")))
    temperature: float = field(default_factory=lambda: float(os.getenv("TEMPERATURE", "0.7")))
    repetition_penalty: float = 1.1
    model_type: str = "llama"
    huggingface_api_key: str = field(default_factory=lambda: os.getenv("HUGGINGFACE_API_KEY", ""))


@dataclass
class ServerConfig:
    """Flask server configuration."""
    host: str = field(default_factory=lambda: os.getenv("HOST", "0.0.0.0"))
    port: int = field(default_factory=lambda: int(os.getenv("PORT", "5000")))
    debug: bool = field(default_factory=lambda: os.getenv("FLASK_DEBUG", "True").lower() == "true")
    secret_key: str = field(default_factory=lambda: os.getenv(
        "SECRET_KEY", "dev-secret-key-change-in-production"
    ))
    workers: int = field(default_factory=lambda: int(os.getenv("WORKERS", "4")))


@dataclass
class LoggingConfig:
    """Logging configuration."""
    level: str = field(default_factory=lambda: os.getenv("LOG_LEVEL", "INFO"))
    format: str = "%(asctime)s - %(name)s - %(levelname)s - %(message)s"
    file: str = "logs/app.log"


@dataclass
class AppConfig:
    """Main application configuration aggregating all sub-configs."""
    pinecone: PineconeConfig = field(default_factory=PineconeConfig)
    model: ModelConfig = field(default_factory=ModelConfig)
    server: ServerConfig = field(default_factory=ServerConfig)
    logging: LoggingConfig = field(default_factory=LoggingConfig)
    
    # Project paths
    base_dir: Path = Path(__file__).resolve().parent.parent
    data_dir: Path = field(default_factory=lambda: Path(__file__).resolve().parent.parent / "data")
    model_dir: Path = field(default_factory=lambda: Path(__file__).resolve().parent.parent / "models")
    log_dir: Path = field(default_factory=lambda: Path(__file__).resolve().parent.parent / "logs")
    
    # Supported file formats
    supported_formats: List[str] = field(default_factory=lambda: [".pdf", ".txt", ".docx", ".md"])
    
    # API keys for optional cloud models
    openai_api_key: str = field(default_factory=lambda: os.getenv("OPENAI_API_KEY", ""))
    anthropic_api_key: str = field(default_factory=lambda: os.getenv("ANTHROPIC_API_KEY", ""))
    
    def validate(self) -> None:
        """Validate critical configuration values."""
        if not self.pinecone.api_key:
            raise ValueError("PINECONE_API_KEY is required")
        if not self.model.embedding_model:
            raise ValueError("EMBEDDING_MODEL is required")
        
        # Create necessary directories
        self.data_dir.mkdir(parents=True, exist_ok=True)
        self.model_dir.mkdir(parents=True, exist_ok=True)
        self.log_dir.mkdir(parents=True, exist_ok=True)


# Global configuration instance
config = AppConfig()
