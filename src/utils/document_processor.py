"""
Document Processing Utilities
Handles document upload, parsing, and chunking
"""
from pathlib import Path
from typing import List, Dict, Any
import logging

from langchain_text_splitters import RecursiveCharacterTextSplitter
from langchain_community.document_loaders import (
    PyPDFLoader,
    Docx2txtLoader,
    TextLoader,
    UnstructuredMarkdownLoader,
)
from llama_index.core import Document as LlamaDocument
from llama_index.core.node_parser import SimpleNodeParser

from .config import Config
from .semantic_chunker import SemanticDocumentChunker, HybridChunker
from .question_generator import QuestionGenerator

logging.basicConfig(level=logging.INFO)
logger = logging.getLogger(__name__)


class DocumentProcessor:
    """Handles document loading, parsing, and chunking"""
    
    def __init__(self, chunk_size: int = None,
                  chunk_overlap: int = None,
                use_semantic_chunking: bool = None):
        
        self.chunk_size = chunk_size or Config.CHUNK_SIZE
        self.chunk_overlap = chunk_overlap or Config.CHUNK_OVERLAP
        self.use_semantic_chunking = use_semantic_chunking if use_semantic_chunking is not None else Config.USE_SEMANTIC_CHUNKING

        if self.use_semantic_chunking:
            logger.info("Using SEMANTIC chunking (meaning-based)")
            self.chunker = SemanticDocumentChunker()
            # Also keep hybrid chunker as option
            self.hybrid_chunker = HybridChunker(
                max_chunk_size=self.chunk_size * 2,
                min_chunk_size=200,
            )
        else:
            logger.info("Using RECURSIVE chunking (fixed-size)")
            # LangChain text splitter (recursive - fixed size)
            self.text_splitter = RecursiveCharacterTextSplitter(
                chunk_size=self.chunk_size,
                chunk_overlap=self.chunk_overlap,
                separators=["\n\n", "\n", " ", ""],
            )
        
        # LlamaIndex node parser
        self.node_parser = SimpleNodeParser.from_defaults(
            chunk_size=self.chunk_size,
            chunk_overlap=self.chunk_overlap,
        )

        # Question generator for hypothetical questions
        self.question_generator = QuestionGenerator()
    
    def load_document(self, file_path: Path) -> List[Dict[str, Any]]:
        """
        Load a document based on its file extension
        
        Args:
            file_path: Path to the document
            
        Returns:
            List of document chunks with metadata
        """
        file_extension = file_path.suffix.lower()
        
        try:
            if file_extension == ".pdf":
                loader = PyPDFLoader(str(file_path))
            elif file_extension in [".docx", ".doc"]:
                loader = Docx2txtLoader(str(file_path))
            elif file_extension == ".txt":
                loader = TextLoader(str(file_path))
            elif file_extension == ".md":
                loader = UnstructuredMarkdownLoader(str(file_path))
            else:
                raise ValueError(f"Unsupported file type: {file_extension}")
            
            documents = loader.load()
            logger.info(f"Loaded {len(documents)} document(s) from {file_path.name}")
            return documents
            
        except Exception as e:
            logger.error(f"Error loading document {file_path}: {str(e)}")
            raise
    
    def chunk_documents(self, documents: List[Any]) -> List[Dict[str, Any]]:
        """
        Split documents into chunks
        
        Args:
            documents: List of loaded documents
            
        Returns:
            List of chunked documents with metadata
        """
        try:
            if self.use_semantic_chunking:
                # Use semantic chunking
                logger.info("Applying semantic chunking...")
                chunks = self.chunker.chunk_documents(documents)
                
                # Log statistics
                stats = SemanticDocumentChunker.get_chunk_statistics(chunks)
                logger.info(f"Semantic chunking stats: {stats}")
            else:
                # Use recursive chunking
                logger.info("Applying recursive chunking...")
                chunks = self.text_splitter.split_documents(documents)
            
            logger.info(f"Split into {len(chunks)} chunks")
            
            # Add chunk metadata
            for idx, chunk in enumerate(chunks):
                if not hasattr(chunk, 'metadata'):
                    chunk.metadata = {}
                chunk.metadata["chunk_id"] = idx
                chunk.metadata["chunk_size"] = len(chunk.page_content)
                chunk.metadata["chunking_method"] = "semantic" if self.use_semantic_chunking else "recursive"
            
            return chunks
            
        except Exception as e:
            logger.error(f"Error chunking documents: {str(e)}")
            raise
    
    def process_uploaded_file(self, file_path: Path,generate_questions: bool = None) -> List[Dict[str, Any]]:
        """
        Complete pipeline: load and chunk a document
        
        Args:
            file_path: Path to the uploaded file
            
        Returns:
            List of processed document chunks
        """
        logger.info(f"Processing file: {file_path.name}")
        
        # Use config default if not specified
        if generate_questions is None:
            generate_questions = Config.USE_QUESTION_GENERATION
        
        # Load document
        documents = self.load_document(file_path)
        
        # Chunk documents
        chunks = self.chunk_documents(documents)
        
        # Generate hypothetical questions for each chunk
        if generate_questions:
            logger.info("Generating hypothetical questions for chunks...")
            chunks = self.question_generator.generate_questions_batch(chunks)
        
        logger.info(
            f"Successfully processed {file_path.name}: "
            f"{len(chunks)} chunks"
            f"{' with questions' if generate_questions else ''}"
        )
        return chunks
    
    def process_multiple_files(self, file_paths: List[Path],generate_questions: bool = None) -> List[Dict[str, Any]]:
        """
        Process multiple documents
        
        Args:
            file_paths: List of file paths
            
        Returns:
            Combined list of all document chunks
        """
        all_chunks = []
        
        for file_path in file_paths:
            try:
                chunks = self.process_uploaded_file(file_path,generate_questions)
                all_chunks.extend(chunks)
            except Exception as e:
                logger.error(f"Failed to process {file_path}: {str(e)}")
                continue
        
        logger.info(f"Processed {len(file_paths)} files: {len(all_chunks)} total chunks")
        return all_chunks
    
    def convert_to_llama_documents(self, chunks: List[Any]) -> List[LlamaDocument]:
        """
        Convert LangChain documents to LlamaIndex documents
        
        Args:
            chunks: List of LangChain document chunks
            
        Returns:
            List of LlamaIndex documents
        """
        llama_docs = []
        
        for chunk in chunks:
            llama_doc = LlamaDocument(
                text=chunk.page_content,
                metadata=chunk.metadata,
            )
            llama_docs.append(llama_doc)
        
        return llama_docs
    
    @staticmethod
    def get_supported_extensions() -> List[str]:
        """Return list of supported file extensions"""
        return [".pdf", ".txt", ".docx", ".doc", ".md"]
    
    @staticmethod
    def validate_file(file_path: Path) -> bool:
        """
        Validate if a file can be processed
        
        Args:
            file_path: Path to the file
            
        Returns:
            True if file is valid, False otherwise
        """
        if not file_path.exists():
            logger.error(f"File does not exist: {file_path}")
            return False
        
        if file_path.suffix.lower() not in DocumentProcessor.get_supported_extensions():
            logger.error(f"Unsupported file type: {file_path.suffix}")
            return False
        
        return True
    

if __name__ == "__main__":
    # Example usage
    processor = DocumentProcessor()
    test_file = Path("sample_document.pdf")  # Replace with actual file path
    
    if processor.validate_file(test_file):
        chunks = processor.process_uploaded_file(test_file)
        print(f"Processed {len(chunks)} chunks from {test_file.name}")
    else:
        print(f"File validation failed for {test_file}")