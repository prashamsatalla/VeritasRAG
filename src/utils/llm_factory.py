"""
LLM Factory - Creates LLM instances based on provider
Supports OpenAI, Anthropic, and HuggingFace
"""
import logging
from typing import Any

from langchain_openai import ChatOpenAI
from langchain_anthropic import ChatAnthropic
from langchain_huggingface import HuggingFaceEndpoint, ChatHuggingFace
from langchain_google_genai import ChatGoogleGenerativeAI

from .config import Config

logging.basicConfig(level=logging.INFO)
logger = logging.getLogger(__name__)


class LLMFactory:
    """Factory class for creating LLM instances"""
    
    @staticmethod
    def create_llm(temperature: float = None, max_tokens: int = None) -> Any:
        """
        Create an LLM instance based on the configured provider
        
        Args:
            temperature: Override default temperature
            max_tokens: Override default max tokens
            
        Returns:
            LLM instance
        """
        provider = Config.LLM_PROVIDER
        llm_config = Config.get_llm_config()
        
        # Override with provided values
        if temperature is not None:
            llm_config["temperature"] = temperature
        if max_tokens is not None:
            llm_config["max_tokens"] = max_tokens
        
        try:
            if provider == "openai":
                llm = ChatOpenAI(
                    model=llm_config["model"],
                    temperature=llm_config["temperature"],
                    max_tokens=llm_config["max_tokens"],
                    api_key=llm_config["api_key"],
                )
                logger.info(f"Created OpenAI LLM: {llm_config['model']}")
                
            elif provider == "anthropic":
                llm = ChatAnthropic(
                    model=llm_config["model"],
                    temperature=llm_config["temperature"],
                    max_tokens=llm_config["max_tokens"],
                    api_key=llm_config["api_key"],
                )
                logger.info(f"Created Anthropic LLM: {llm_config['model']}")
            elif provider == "google":
                llm = ChatGoogleGenerativeAI(
                    model=llm_config["model"],
                    temperature=llm_config["temperature"],
                    max_tokens=llm_config["max_tokens"],
                    google_api_key=llm_config["api_key"],
                )
                logger.info(f"Created Google Generative AI LLM: {llm_config['model']}")
                
            elif provider == "huggingface":
                # Create HuggingFace endpoint
                if Config.USE_LOCAL_MODELS:
                    # For local models, use HuggingFacePipeline
                    from langchain_huggingface import HuggingFacePipeline
                    from transformers import AutoTokenizer, AutoModelForCausalLM, pipeline
                    
                    model_id = llm_config["model"]
                    tokenizer = AutoTokenizer.from_pretrained(model_id)
                    model = AutoModelForCausalLM.from_pretrained(
                        model_id,
                        device_map="auto",
                        cache_dir=llm_config.get("cache_folder"),
                    )
                    
                    pipe = pipeline(
                        "text-generation",
                        model=model,
                        tokenizer=tokenizer,
                        max_new_tokens=llm_config["max_tokens"],
                        temperature=llm_config["temperature"],
                    )
                    
                    llm = HuggingFacePipeline(pipeline=pipe)
                    logger.info(f"Created local HuggingFace LLM: {model_id}")
                else:
                    # Use HuggingFace Inference API
                    endpoint_kwargs = {
                        "max_new_tokens": llm_config["max_tokens"],
                        "temperature": llm_config["temperature"],
                    }
                    
                    llm_endpoint = HuggingFaceEndpoint(
                        repo_id=llm_config["model"],
                        huggingfacehub_api_token=llm_config.get("huggingfacehub_api_token"),
                        **endpoint_kwargs
                    )
                    
                    # Wrap in ChatHuggingFace for better compatibility
                    llm = ChatHuggingFace(llm=llm_endpoint)
                    logger.info(f"Created HuggingFace API LLM: {llm_config['model']}")
            
            else:
                raise ValueError(f"Unsupported LLM provider: {provider}")
            
            return llm
            
        except Exception as e:
            logger.error(f"Error creating LLM: {str(e)}")
            raise
    
    @staticmethod
    def create_scoring_llm() -> Any:
        """
        Create an LLM specifically for scoring tasks
        Uses zero temperature for consistency
        """
        return LLMFactory.create_llm(temperature=0.0)
    
    @staticmethod
    def create_generation_llm() -> Any:
        """
        Create an LLM specifically for generation tasks
        Uses configured temperature
        """
        return LLMFactory.create_llm(temperature=Config.TEMPERATURE)
    
    @staticmethod
    def test_llm_connection() -> bool:
        """
        Test if LLM connection works
        
        Returns:
            True if successful, False otherwise
        """
        try:
            llm = LLMFactory.create_llm()
            response = llm.invoke("Hello")
            logger.info("LLM connection test successful")
            return True
        except Exception as e:
            logger.error(f"LLM connection test failed: {str(e)}")
            return False