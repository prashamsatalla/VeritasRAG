"""
Configuration Management for VeritasRAG Pipeline
Supports OpenAI, Anthropic, and HuggingFace models
"""
import os
from pathlib import Path
from dotenv import load_dotenv
from typing import Optional, Literal

# Load environment variables
load_dotenv()

class Config:
    """Central configuration class for the RAG pipeline"""
    
    # Project Paths
    PROJECT_ROOT = Path(__file__).parent.parent.parent
    DATA_DIR = PROJECT_ROOT / "data"
    UPLOADS_DIR = DATA_DIR / "uploads"
    VECTORDB_DIR = DATA_DIR / "vectordb"
    
    # Create directories if they don't exist
    UPLOADS_DIR.mkdir(parents=True, exist_ok=True)
    VECTORDB_DIR.mkdir(parents=True, exist_ok=True)
    
    # LLM Provider Selection
    # PLACEHOLDER: Choose your provider - 'openai', 'anthropic', or 'huggingface'
    LLM_PROVIDER: Literal['openai', 'anthropic', 'huggingface','google'] = os.getenv(
        "LLM_PROVIDER", "google"
    )
    
    # Embedding Provider Selection
    # PLACEHOLDER: Choose your embedding provider - 'openai' or 'huggingface'
    EMBEDDING_PROVIDER: Literal['openai', 'huggingface','google'] = os.getenv(
        "EMBEDDING_PROVIDER", "huggingface"
    )
    
    # API Keys
    OPENAI_API_KEY: Optional[str] = os.getenv("OPENAI_API_KEY")
    ANTHROPIC_API_KEY: Optional[str] = os.getenv("ANTHROPIC_API_KEY")
    HUGGINGFACE_API_KEY: Optional[str] = os.getenv("HUGGINGFACE_API_KEY")
    GOOGLE_GENAI_API_KEY: Optional[str] = os.getenv("GOOGLE_GENAI_API_KEY")
    
    # OpenAI Models
    OPENAI_LLM_MODEL: str = os.getenv("OPENAI_LLM_MODEL", "gpt-4o-mini")
    OPENAI_EMBEDDING_MODEL: str = os.getenv("OPENAI_EMBEDDING_MODEL", "text-embedding-3-small")
    
    # Anthropic Models
    ANTHROPIC_MODEL: str = os.getenv("ANTHROPIC_MODEL", "claude-3-5-sonnet-20241022")
    
    #Google Models
    GOOGLE_LLM_MODEL: str = os.getenv("GOOGLE_LLM_MODEL", "gemini-1.5-turbo")
    GOOGLE_EMBEDDING_MODEL: str = os.getenv("GOOGLE_EMBEDDING_MODEL", "gemini-embedding-001")

    # HuggingFace Models
    # PLACEHOLDER: Experiment with different HuggingFace models
    HUGGINGFACE_LLM_MODEL: str = os.getenv(
        "HUGGINGFACE_LLM_MODEL", 
        "mistralai/Mistral-7B-Instruct-v0.2"
    )
    HUGGINGFACE_EMBEDDING_MODEL: str = os.getenv(
        "HUGGINGFACE_EMBEDDING_MODEL",
        "sentence-transformers/all-MiniLM-L6-v2"
    )
    
    # HuggingFace Settings
    USE_LOCAL_MODELS: bool = os.getenv("USE_LOCAL_MODELS", "false").lower() == "true"
    HUGGINGFACE_CACHE_DIR: Optional[str] = os.getenv("HUGGINGFACE_CACHE_DIR")
    
    # RAG Parameters
    # PLACEHOLDER: Tune these for optimal performance
    CHUNK_SIZE: int = int(os.getenv("CHUNK_SIZE", "1000"))
    CHUNK_OVERLAP: int = int(os.getenv("CHUNK_OVERLAP", "200"))
    TOP_K_RETRIEVAL: int = int(os.getenv("TOP_K_RETRIEVAL", "5"))
    
    # Chunking Strategy
    # PLACEHOLDER: Choose between semantic (meaning-based) or recursive (fixed-size)
    USE_SEMANTIC_CHUNKING: bool = os.getenv("USE_SEMANTIC_CHUNKING", "true").lower() == "true"
    
    # Question Generation for Better Retrieval
    # PLACEHOLDER: Enable hypothetical question generation for query-to-question matching
    USE_QUESTION_GENERATION: bool = os.getenv("USE_QUESTION_GENERATION", "true").lower() == "true"
    NUM_QUESTIONS_PER_CHUNK: int = int(os.getenv("NUM_QUESTIONS_PER_CHUNK", "5"))

    # Relevance Scoring Thresholds
    # PLACEHOLDER: Adjust based on your use case
    RELEVANCE_THRESHOLD: float = float(os.getenv("RELEVANCE_THRESHOLD", "0.7"))
    FACT_CHECK_THRESHOLD: float = float(os.getenv("FACT_CHECK_THRESHOLD", "0.8"))
    
    # Agent Configuration
    MAX_RETRIEVAL_ATTEMPTS: int = 3
    TEMPERATURE: float = 0.1  # Low temperature for factual responses
    MAX_TOKENS: int = 2000

    # Query Rewriting
    # PLACEHOLDER: Enable/disable query rewriting for retrieval optimization
    USE_QUERY_REWRITE: bool = os.getenv("USE_QUERY_REWRITE", "true").lower() == "true"
    
    # Vector Store Configuration
    VECTOR_STORE_TYPE: str = os.getenv("VECTOR_STORE_TYPE", "chroma")  # chroma or faiss
    COLLECTION_NAME: str = "rag_documents"
    
    # Streamlit Configuration
    STREAMLIT_PAGE_TITLE: str = "VeritasRAG - Truth-Verified RAG"
    STREAMLIT_PAGE_ICON: str = "🛡️"
    STREAMLIT_LAYOUT: str = "wide"
    
    @classmethod
    def validate_config(cls) -> bool:
        """Validate that required configuration is present"""
        if cls.LLM_PROVIDER == "openai" and not cls.OPENAI_API_KEY:
            raise ValueError("OPENAI_API_KEY is required when using OpenAI provider")
        
        if cls.LLM_PROVIDER == "anthropic" and not cls.ANTHROPIC_API_KEY:
            raise ValueError("ANTHROPIC_API_KEY is required when using Anthropic provider")
        
        if cls.LLM_PROVIDER == "huggingface" and not cls.USE_LOCAL_MODELS:
            if not cls.HUGGINGFACE_API_KEY:
                raise ValueError(
                    "HUGGINGFACE_API_KEY is required for HuggingFace API, "
                    "or set USE_LOCAL_MODELS=true for local models"
                )
        if cls.LLM_PROVIDER == "google" and not cls.GOOGLE_GENAI_API_KEY:
            raise ValueError("GOOGLE_GENAI_API_KEY is required when using Google provider")

        if cls.EMBEDDING_PROVIDER == "google" and not cls.GOOGLE_GENAI_API_KEY:
            raise ValueError("GOOGLE_GENAI_API_KEY is required for Google embeddings")
        
        if cls.EMBEDDING_PROVIDER == "openai" and not cls.OPENAI_API_KEY:
            raise ValueError("OPENAI_API_KEY is required for OpenAI embeddings")
        
        return True
    
    @classmethod
    def get_llm_config(cls) -> dict:
        """Get LLM configuration dictionary based on provider"""
        base_config = {
            "temperature": cls.TEMPERATURE,
            "max_tokens": cls.MAX_TOKENS,
        }
        
        if cls.LLM_PROVIDER == "openai":
            return {
                **base_config,
                "model": cls.OPENAI_LLM_MODEL,
                "api_key": cls.OPENAI_API_KEY,
            }
        elif cls.LLM_PROVIDER == "anthropic":
            return {
                **base_config,
                "model": cls.ANTHROPIC_MODEL,
                "api_key": cls.ANTHROPIC_API_KEY,
            }
        elif cls.LLM_PROVIDER == "google":
            return {
                **base_config,
                "model": cls.GOOGLE_LLM_MODEL,
                "api_key": cls.GOOGLE_GENAI_API_KEY,
            }
        elif cls.LLM_PROVIDER == "huggingface":
            config = {
                **base_config,
                "model": cls.HUGGINGFACE_LLM_MODEL,
            }
            if not cls.USE_LOCAL_MODELS:
                config["huggingfacehub_api_token"] = cls.HUGGINGFACE_API_KEY
            if cls.HUGGINGFACE_CACHE_DIR:
                config["cache_folder"] = cls.HUGGINGFACE_CACHE_DIR
            return config
        
        raise ValueError(f"Unsupported LLM provider: {cls.LLM_PROVIDER}")
    
    @classmethod
    def get_embedding_config(cls) -> dict:
        """Get embedding configuration dictionary based on provider"""
        if cls.EMBEDDING_PROVIDER == "openai":
            return {
                "model": cls.OPENAI_EMBEDDING_MODEL,
                "api_key": cls.OPENAI_API_KEY,
            }
        elif cls.EMBEDDING_PROVIDER == "huggingface":
            config = {
                "model_name": cls.HUGGINGFACE_EMBEDDING_MODEL,
            }
            if cls.HUGGINGFACE_CACHE_DIR:
                config["cache_folder"] = cls.HUGGINGFACE_CACHE_DIR
            return config
        elif cls.EMBEDDING_PROVIDER == "google":
            return {
                "model": cls.GOOGLE_EMBEDDING_MODEL,
                "api_key": cls.GOOGLE_GENAI_API_KEY,
            }
        
        raise ValueError(f"Unsupported embedding provider: {cls.EMBEDDING_PROVIDER}")
    
    @classmethod
    def get_active_model_info(cls) -> dict:
        """Get information about currently active models"""
        return {
            "llm_provider": cls.LLM_PROVIDER,
            "llm_model": cls.get_active_llm_model(),
            "embedding_provider": cls.EMBEDDING_PROVIDER,
            "embedding_model": cls.get_active_embedding_model(),
        }
    
    @classmethod
    def get_active_llm_model(cls) -> str:
        """Get the active LLM model name"""
        if cls.LLM_PROVIDER == "openai":
            return cls.OPENAI_LLM_MODEL
        elif cls.LLM_PROVIDER == "anthropic":
            return cls.ANTHROPIC_MODEL
        elif cls.LLM_PROVIDER == "huggingface":
            return cls.HUGGINGFACE_LLM_MODEL
        elif cls.LLM_PROVIDER == "google":
            return cls.GOOGLE_LLM_MODEL
        return "unknown"
    
    @classmethod
    def get_active_embedding_model(cls) -> str:
        """Get the active embedding model name"""
        if cls.EMBEDDING_PROVIDER == "openai":
            return cls.OPENAI_EMBEDDING_MODEL
        elif cls.EMBEDDING_PROVIDER == "huggingface":
            return cls.HUGGINGFACE_EMBEDDING_MODEL
        elif cls.EMBEDDING_PROVIDER == "google":
            return cls.GOOGLE_EMBEDDING_MODEL
        return "unknown"


# Validate configuration on import
Config.validate_config()