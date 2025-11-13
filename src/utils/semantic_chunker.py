"""
Semantic Chunking using LlamaIndex
Splits documents by semantic meaning rather than fixed size
Compatible with existing packages - no experimental dependencies
"""
from typing import List, Any, Optional
import logging

from llama_index.core.node_parser import SemanticSplitterNodeParser
from llama_index.core import Document as LlamaDocument
from llama_index.embeddings.openai import OpenAIEmbedding
from llama_index.embeddings.huggingface import HuggingFaceEmbedding
from langchain_core.documents import Document

from .config import Config

logging.basicConfig(level=logging.INFO)
logger = logging.getLogger(__name__)


class SemanticDocumentChunker():
    """
    Semantic-aware document chunking using LlamaIndex
    Splits at natural topic/meaning boundaries instead of character count
    """
    
    def __init__(
        self,
        buffer_size: int = 1,
        breakpoint_percentile_threshold: int = 95,
    ):
        """
        Initialize semantic chunker using LlamaIndex
        
        Args:
            buffer_size: Number of sentences to group before splitting
            breakpoint_percentile_threshold: Percentile of cosine dissimilarity 
                                            that must be exceeded for a split (0-100)
        """
        self.buffer_size = buffer_size
        self.breakpoint_percentile_threshold = breakpoint_percentile_threshold
        
        # Initialize embeddings based on provider
        self.embed_model = self._init_embeddings()
        print(f"Using embeddings: {self.embed_model}")
        # Initialize LlamaIndex semantic splitter
        self.splitter = self._init_splitter()
    
    def _init_embeddings(self):
        """Initialize embeddings for semantic chunking"""
        try:
            if Config.EMBEDDING_PROVIDER == "openai":
                embed_model = OpenAIEmbedding(
                    model=Config.OPENAI_EMBEDDING_MODEL,
                    api_key=Config.OPENAI_API_KEY,
                )
                logger.info(f"Initialized OpenAI embeddings for semantic chunking")
                
            elif Config.EMBEDDING_PROVIDER == "huggingface":
                embed_model = HuggingFaceEmbedding(
                    model_name=Config.HUGGINGFACE_EMBEDDING_MODEL,
                    cache_folder=Config.HUGGINGFACE_CACHE_DIR,
                )
                logger.info(f"Initialized HuggingFace embeddings for semantic chunking")
            
            else:
                raise ValueError(f"Unsupported embedding provider: {Config.EMBEDDING_PROVIDER}")
            
            return embed_model
            
        except Exception as e:
            logger.error(f"Error initializing embeddings: {str(e)}")
            raise

    def _init_splitter(self):
        """Initialize LlamaIndex semantic splitter"""
        try:
            # PLACEHOLDER: Adjust thresholds based on your needs
            splitter = SemanticSplitterNodeParser(
                buffer_size=self.buffer_size,
                breakpoint_percentile_threshold=self.breakpoint_percentile_threshold,
                embed_model=self.embed_model,
            )
            
            logger.info(
                f"Initialized SemanticSplitter with threshold={self.breakpoint_percentile_threshold}"
            )
            return splitter
            
        except Exception as e:
            logger.error(f"Error initializing semantic splitter: {str(e)}")
            raise
    
    def chunk_documents(self, documents: List[Any]) -> List[Any]:
        """
        Split documents using semantic chunking
        
        Args:
            documents: List of LangChain documents to chunk
            
        Returns:
            List of semantically chunked LangChain documents
        """
        try:
            logger.info(f"Semantic chunking {len(documents)} documents...")
            
            # Convert LangChain documents to LlamaIndex documents
            llama_docs = []
            for doc in documents:
                if hasattr(doc, 'page_content'):
                    llama_doc = LlamaDocument(
                        text=doc.page_content,
                        metadata=doc.metadata if hasattr(doc, 'metadata') else {},
                    )
                    llama_docs.append(llama_doc)
            
            # Get nodes (chunks) from splitter
            nodes = self.splitter.get_nodes_from_documents(llama_docs)
            
            # Convert back to LangChain documents
            chunks = []
            for idx, node in enumerate(nodes):
                chunk = Document(
                    page_content=node.get_content(),
                    metadata={
                        **node.metadata,
                        'chunk_id': idx,
                        'chunk_type': 'semantic',
                        'chunk_size': len(node.get_content()),
                        'node_id': node.node_id,
                    }
                )
                chunks.append(chunk)
            
            logger.info(f"Created {len(chunks)} semantic chunks")
            return chunks
            
        except Exception as e:
            logger.error(f"Error during semantic chunking: {str(e)}")
            raise
    
    def chunk_text(self, text: str) -> List[str]:
        """
        Split raw text using semantic chunking
        
        Args:
            text: Raw text to chunk
            
        Returns:
            List of text chunks
        """
        try:
            # Create a LlamaIndex document
            llama_doc = LlamaDocument(text=text)
            
            # Get nodes
            nodes = self.splitter.get_nodes_from_documents([llama_doc])
            
            # Extract text
            chunks = [node.get_content() for node in nodes]
            
            logger.info(f"Split text into {len(chunks)} semantic chunks")
            return chunks
            
        except Exception as e:
            logger.error(f"Error chunking text: {str(e)}")
            raise
    
    @staticmethod
    def get_chunk_statistics(chunks: List[Any]) -> dict:
        """
        Get statistics about semantic chunks
        
        Args:
            chunks: List of chunks
            
        Returns:
            Dictionary with chunk statistics
        """
        chunk_sizes = []
        
        for chunk in chunks:
            if hasattr(chunk, 'page_content'):
                chunk_sizes.append(len(chunk.page_content))
            elif isinstance(chunk, str):
                chunk_sizes.append(len(chunk))
        
        if not chunk_sizes:
            return {}
        
        import statistics
        
        stats = {
            'total_chunks': len(chunks),
            'avg_chunk_size': statistics.mean(chunk_sizes),
            'min_chunk_size': min(chunk_sizes),
            'max_chunk_size': max(chunk_sizes),
            'median_chunk_size': statistics.median(chunk_sizes),
        }
        
        if len(chunk_sizes) > 1:
            stats['std_dev'] = statistics.stdev(chunk_sizes)
        
        return stats


class HybridChunker:
    """
    Hybrid approach: Semantic chunking with size constraints
    Best of both worlds
    """
    
    def __init__(
        self,
        max_chunk_size: int = 2000,
        min_chunk_size: int = 200,
    ):
        """
        Initialize hybrid chunker
        
        Args:
            max_chunk_size: Maximum chunk size (characters)
            min_chunk_size: Minimum chunk size (characters)
        """
        self.max_chunk_size = max_chunk_size
        self.min_chunk_size = min_chunk_size
        self.semantic_chunker = SemanticDocumentChunker()
    
    def chunk_documents(self, documents: List[Any]) -> List[Any]:
        """
        Chunk documents using hybrid approach
        
        Args:
            documents: Documents to chunk
            
        Returns:
            List of hybrid-chunked documents
        """
        logger.info("Using hybrid chunking (semantic + size constraints)...")
        
        # First, do semantic chunking
        semantic_chunks = self.semantic_chunker.chunk_documents(documents)
        
        # Then, enforce size constraints
        final_chunks = []
        
        for chunk in semantic_chunks:
            chunk_text = chunk.page_content if hasattr(chunk, 'page_content') else str(chunk)
            chunk_meta = chunk.metadata if hasattr(chunk, 'metadata') else {}
            
            # If chunk is too large, split it
            if len(chunk_text) > self.max_chunk_size:
                # Split at sentence boundaries
                sentences = chunk_text.split('. ')
                current_chunk = []
                current_size = 0
                
                for sentence in sentences:
                    sentence = sentence.strip() + '. '
                    
                    if current_size + len(sentence) > self.max_chunk_size and current_chunk:
                        # Save current chunk
                        final_chunks.append(self._create_chunk(
                            ''.join(current_chunk),
                            {**chunk_meta, 'split_from_semantic': True}
                        ))
                        current_chunk = [sentence]
                        current_size = len(sentence)
                    else:
                        current_chunk.append(sentence)
                        current_size += len(sentence)
                
                # Add remaining
                if current_chunk:
                    final_chunks.append(self._create_chunk(
                        ''.join(current_chunk),
                        {**chunk_meta, 'split_from_semantic': True}
                    ))
            
            # If chunk is too small, mark it but keep it
            elif len(chunk_text) < self.min_chunk_size:
                chunk_meta['small_chunk'] = True
                final_chunks.append(chunk)
            
            else:
                # Chunk is good size
                final_chunks.append(chunk)
        
        logger.info(f"Hybrid chunking: {len(semantic_chunks)} → {len(final_chunks)} chunks")
        return final_chunks
    
    def _create_chunk(self, text: str, metadata: dict) -> Document:
        """Create a LangChain Document chunk"""
        return Document(page_content=text, metadata=metadata)