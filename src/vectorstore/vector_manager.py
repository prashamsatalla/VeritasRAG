"""
Vector Store Management
Handles vector database creation, updates, and retrieval
Supports OpenAI and HuggingFace embeddings
"""
from pathlib import Path
from typing import List, Dict, Any, Optional
import logging
import traceback

from langchain_openai import OpenAIEmbeddings
from langchain_huggingface import HuggingFaceEmbeddings
from langchain_google_genai import GoogleGenerativeAIEmbeddings
from langchain_community.vectorstores import Chroma, FAISS
from langchain_core.documents import Document
from langchain_community.vectorstores.utils import filter_complex_metadata

from ..utils.config import Config
from ..utils.question_generator import QuestionGenerator

logging.basicConfig(level=logging.INFO)
logger = logging.getLogger(__name__)


class VectorStoreManager:
    """Manages vector store operations for the RAG pipeline"""
    
    def __init__(
        self,
        store_type: str = None,
        persist_directory: Path = None,
        use_question_search: bool = None,
    ):
        self.store_type = store_type or Config.VECTOR_STORE_TYPE
        self.persist_directory = persist_directory or Config.VECTORDB_DIR
        self.use_question_search = use_question_search if use_question_search is not None else Config.USE_QUESTION_GENERATION
        
        self.vectorstore = None
        
        # Initialize embeddings based on provider
        self._init_embeddings()

        # Question generator for retrieval
        if self.use_question_search:
            self.question_generator = QuestionGenerator()
            logger.info("Question-based search enabled")
    
    def _init_embeddings(self):
        """Initialize embedding models based on provider"""
        try:
            embedding_config = Config.get_embedding_config()
            
            if Config.EMBEDDING_PROVIDER == "openai":
                self.embeddings = OpenAIEmbeddings(
                    model=embedding_config["model"],
                    openai_api_key=embedding_config["api_key"],
                )
                logger.info(f"Initialized OpenAI embeddings: {embedding_config['model']}")
            
            elif Config.EMBEDDING_PROVIDER == "google":
                
                self.embeddings = GoogleGenerativeAIEmbeddings(
                    model=embedding_config["model"],
                    google_api_key=embedding_config["api_key"],
                )
                logger.info(f"Initialized Google embeddings: {embedding_config['model']}")
                
            elif Config.EMBEDDING_PROVIDER == "huggingface":
                # HuggingFace embeddings
                embed_kwargs = {
                    "model_name": embedding_config["model_name"],
                }
                
                # Add cache folder if specified
                if "cache_folder" in embedding_config:
                    embed_kwargs["cache_folder"] = embedding_config["cache_folder"]
                
                self.embeddings = HuggingFaceEmbeddings(**embed_kwargs)
                logger.info(f"Initialized HuggingFace embeddings: {embedding_config['model_name']}")
            
            else:
                raise ValueError(f"Unsupported embedding provider: {Config.EMBEDDING_PROVIDER}")
            
        except Exception as e:
            logger.error(f"Error initializing embeddings: {str(e)}")
            raise

        return self.embeddings
    
    def create_vectorstore(
        self,
        documents: List[Document],
        collection_name: str = None,
    ) -> Any:
        """
        Create a new vector store from documents
        
        Args:
            documents: List of document chunks
            collection_name: Name for the collection
            
        Returns:
            Vector store instance
        """
        collection_name = collection_name or Config.COLLECTION_NAME
        
        try:
            # Check if documents have questions for question-based search
            
            if self.use_question_search:
                # Check if questions already generated
                has_questions = any(
                    hasattr(doc, 'metadata') and 'generated_questions' in doc.metadata
                    for doc in documents
                )
                
                if has_questions:
                    logger.info("Converting chunks to question documents for indexing...")
                    # Convert to question documents
                    question_docs = self.question_generator.create_question_documents(documents)
                    
                    # Convert to Document objects
                    docs_to_index = [
                        Document(
                            page_content=qd['page_content'],
                            metadata=qd['metadata']
                        )
                        for qd in question_docs
                    ]
                    logger.info(f"Created {len(docs_to_index)} question documents for indexing")
                else:
                    logger.warning("Question search enabled but no questions found in documents")
            
            docs = documents if not self.use_question_search else docs_to_index
            docs_to_index = filter_complex_metadata(docs)
            if self.store_type == "chroma":
                self.vectorstore = Chroma.from_documents(
                    documents=docs_to_index,
                    embedding=self.embeddings,
                    collection_name=collection_name,
                    persist_directory=str(self.persist_directory / "chroma"),
                )
                logger.info(f"Created Chroma vector store with {len(documents)} documents")
                
            elif self.store_type == "faiss":
                self.vectorstore = FAISS.from_documents(
                    documents=docs_to_index,
                    embedding=self.embeddings,
                )
                # Save FAISS index
                save_path = self.persist_directory / "faiss"
                save_path.mkdir(parents=True, exist_ok=True)
                self.vectorstore.save_local(str(save_path))
                logger.info(f"Created FAISS vector store with {len(documents)} documents")
                
            else:
                raise ValueError(f"Unsupported vector store type: {self.store_type}")
            
            return self.vectorstore
            
        except Exception as e:
            logger.error(f"Error creating vector store: {str(e)}")
            raise
    
    def load_vectorstore(self, collection_name: str = None) -> Optional[Any]:
        """
        Load an existing vector store
        
        Args:
            collection_name: Name of the collection to load
            
        Returns:
            Vector store instance or None
        """
        collection_name = collection_name or Config.COLLECTION_NAME
        
        try:
            if self.store_type == "chroma":
                persist_path = self.persist_directory / "chroma"
                if persist_path.exists():
                    self.vectorstore = Chroma(
                        collection_name=collection_name,
                        embedding_function=self.embeddings,
                        persist_directory=str(persist_path),
                    )
                    logger.info(f"Loaded Chroma vector store: {collection_name}")
                    return self.vectorstore
                    
            elif self.store_type == "faiss":
                load_path = self.persist_directory / "faiss"
                if load_path.exists():
                    self.vectorstore = FAISS.load_local(
                        str(load_path),
                        self.embeddings,
                        allow_dangerous_deserialization=True,
                    )
                    logger.info("Loaded FAISS vector store")
                    return self.vectorstore
            
            logger.warning("No existing vector store found")
            return None
            
        except Exception as e:
            logger.error(f"Error loading vector store: {str(e)}")
            return None
    
    def add_documents(self, documents: List[Document]) -> bool:
        """
        Add documents to existing vector store
        
        Args:
            documents: List of document chunks to add
            
        Returns:
            True if successful, False otherwise
        """
        try:
            if self.vectorstore is None:
                logger.warning("No vector store exists, creating new one")
                self.create_vectorstore(documents)
                return True
            
            if self.store_type == "chroma":
                self.vectorstore.add_documents(documents)
                
            elif self.store_type == "faiss":
                # For FAISS, we need to merge indices
                temp_store = FAISS.from_documents(documents, self.embeddings)
                self.vectorstore.merge_from(temp_store)
                # Save updated index
                save_path = self.persist_directory / "faiss"
                self.vectorstore.save_local(str(save_path))
            
            logger.info(f"Added {len(documents)} documents to vector store")
            return True
            
        except Exception as e:
            logger.error(f"Error adding documents: {str(e)}")
            return False
    
    def similarity_search(
        self,
        query: str,
        k: int = None,
        filter_dict: Dict[str, Any] = None,
    ) -> List[Document]:
        """
        Perform similarity search
        
        Args:
            query: Search query
            k: Number of results to return
            filter_dict: Metadata filters
            
        Returns:
            List of relevant documents
        """
        k = k or Config.TOP_K_RETRIEVAL
        
        try:
            if self.vectorstore is None:
                logger.error("No vector store available for search")
                return []
            
            if filter_dict:
                results = self.vectorstore.similarity_search(
                    query,
                    k=k * 2 if self.use_question_search else k,
                    filter=filter_dict,
                )
            else:
                results = self.vectorstore.similarity_search(
                    query, 
                    k=k * 2 if self.use_question_search else k
                    )
            
            # If question-based search, extract original chunks
            if self.use_question_search and results:
                original_chunks = self._extract_chunks_from_question_matches(results)
                # Deduplicate by chunk_index and take top k
                seen_chunks = set()
                unique_chunks = []
                for chunk in original_chunks:
                    chunk_idx = chunk.metadata.get('chunk_index', id(chunk))
                    if chunk_idx not in seen_chunks:
                        seen_chunks.add(chunk_idx)
                        unique_chunks.append(chunk)
                        if len(unique_chunks) >= k:
                            break
                results = unique_chunks

            logger.info(f"Retrieved {len(results)} documents for query")
            return results
            
        except Exception as e:
            logger.error(f"Error during similarity search: {str(e)}")
            return []
    
    def _extract_chunks_from_question_matches(
        self,
        question_docs: List[Document],
    ) -> List[Document]:
        """
        Extract original chunks from matched question documents
        
        Args:
            question_docs: Matched question documents
            
        Returns:
            Original chunk documents
        """
        chunks = []
        
        for q_doc,score in question_docs:
            if q_doc.metadata.get('type') == 'question':
                # Extract original chunk
                chunk = Document(
                    page_content=q_doc.metadata.get('original_chunk_text', ''),
                    metadata={
                        **q_doc.metadata.get('original_metadata', {}),
                        'matched_question': q_doc.page_content,
                        'chunk_index': q_doc.metadata.get('chunk_index', -1),
                    }
                )
                chunks.append(( chunk, score ))
            else:
                # Already a chunk, keep as is
                chunks.append(( q_doc, score ))
        
        return chunks
    
    def similarity_search_with_score(
        self,
        query: str,
        k: int = None,
    ) -> List[tuple]:
        """
        Perform similarity search with relevance scores
        
        Args:
            query: Search query
            k: Number of results to return
            
        Returns:
            List of (document, score) tuples
        """
        k = k or Config.TOP_K_RETRIEVAL
        
        try:
            if self.vectorstore is None:
                logger.error("No vector store available for search")
                return []
            
            results = self.vectorstore.similarity_search_with_score(query, k=k)
            # If question-based search, extract original chunks
            if self.use_question_search and results:
                original_chunks = self._extract_chunks_from_question_matches(results)
                # Deduplicate by chunk_index and take top k
                seen_chunks = set()
                unique_chunks = []
                for chunk,score in original_chunks:
                    chunk_idx = chunk.metadata.get('chunk_index', id(chunk))
                    if chunk_idx not in seen_chunks:
                        seen_chunks.add(chunk_idx)
                        unique_chunks.append((chunk, score))
                        if len(unique_chunks) >= k:
                            break
                results = unique_chunks
            logger.info(f"Retrieved {len(results)} documents with scores")
            return results
            
        except Exception as e:
            logger.error(f"Error during similarity search with scores: {str(e)}")
            return []
    
    def delete_collection(self, collection_name: str = None) -> bool:
        """
        Delete a collection from the vector store
        
        Args:
            collection_name: Name of collection to delete
            
        Returns:
            True if successful, False otherwise
        """
        collection_name = collection_name or Config.COLLECTION_NAME
        
        try:
            if self.store_type == "chroma":
                persist_path = self.persist_directory / "chroma"
                if persist_path.exists():
                    import shutil
                    shutil.rmtree(persist_path)
                    logger.info(f"Deleted Chroma collection: {collection_name}")
                    
            elif self.store_type == "faiss":
                load_path = self.persist_directory / "faiss"
                if load_path.exists():
                    import shutil
                    shutil.rmtree(load_path)
                    logger.info("Deleted FAISS index")
            
            self.vectorstore = None
            return True
            
        except Exception as e:
            logger.error(f"Error deleting collection: {str(e)}")
            return False
    
    def get_stats(self) -> Dict[str, Any]:
        """
        Get statistics about the vector store
        
        Returns:
            Dictionary containing vector store statistics
        """
        stats = {
            "store_type": self.store_type,
            "exists": self.vectorstore is not None,
            "embedding_provider": Config.EMBEDDING_PROVIDER,
            "embedding_model": Config.get_active_embedding_model(),
        }
        
        if self.vectorstore:
            if self.store_type == "chroma":
                try:
                    collection = self.vectorstore._collection
                    stats["document_count"] = collection.count()
                except Exception as e:
                    stats["document_count"] = "Unknown"
                    
        return stats