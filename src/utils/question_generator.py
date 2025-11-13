"""
Hypothetical Question Generator
Generates 4-5 questions per chunk for better semantic retrieval
"""
from typing import List, Dict, Any
import logging
import json

from langchain_core.prompts import ChatPromptTemplate

from .config import Config
from .llm_factory import LLMFactory
from .misc import parse_json

logging.basicConfig(level=logging.INFO)
logger = logging.getLogger(__name__)


class QuestionGenerator:
    """
    Generates hypothetical questions that a document chunk could answer
    Used for query-to-question semantic matching (better than query-to-content)
    """
    
    def __init__(self):
        # Initialize LLM for question generation
        self.llm = LLMFactory.create_scoring_llm()
        
        # Question generation prompt
        self.question_prompt = ChatPromptTemplate.from_messages([
            ("system", """You are an expert at generating diverse questions that a text passage could answer.

Your task: Generate 3-4 different questions that someone might ask where this text would be the answer.

Guidelines:
1. Questions should be DIVERSE (different angles, aspects, levels of detail)
2. Questions should be NATURAL (how real users would ask)
3. Include a mix of:
   - Direct/specific questions ("What is X?")
   - How/why questions ("How does X work?")
   - Comparison questions ("What's the difference between X and Y?")
   - Application questions ("When should I use X?")
4. Questions should CLEARLY point to this content as the answer
5. Vary question length and complexity

Return ONLY a JSON array of question strings:
["question 1", "question 2", "question 3", "question 4", "question 5"]

Example:
Text: "Machine learning is a subset of artificial intelligence that enables systems to learn and improve from experience without being explicitly programmed."

Output:
[
    "What is machine learning?",
    "How does machine learning differ from traditional programming?",
    "What is the relationship between ML and AI?",
    "How do machine learning systems improve over time?",
    "Do you need to explicitly program machine learning systems?"
]"""),
            ("user", """Generate 4-5 diverse questions for this text:

{text}

Return questions as JSON array:""")
        ])
    
    def generate_questions(
        self,
        text: str,
        num_questions: int = 3,
    ) -> List[str]:
        """
        Generate hypothetical questions for a text chunk
        
        Args:
            text: The document chunk text
            num_questions: Number of questions to generate (default: 5)
            
        Returns:
            List of generated questions
        """
        try:
            # Truncate very long text
            # text_sample = text[:1500] if len(text) > 1500 else text
            text_sample = text
            
            # Generate questions
            messages = self.question_prompt.format_messages(text=text_sample)
            response = self.llm.invoke(messages)
            print(f"LLM response for question generation: {response.content}")
            # Parse JSON response
            try:
                questions = json.loads(response.content)
            except Exception as parse_err:
                questions = parse_json(response.content)
            
            # Validate and limit
            if isinstance(questions, list):
                questions = [q for q in questions if isinstance(q, str) and len(q) > 10]
                questions = questions[:num_questions]
                
                logger.debug(f"Generated {len(questions)} questions for chunk")
                return questions
            else:
                logger.warning("Invalid question format received")
                return self._generate_fallback_questions(text)
                
        except json.JSONDecodeError as e:
            logger.error(f"Failed to parse questions JSON: {str(e)}")
            return self._generate_fallback_questions(text)
            
        except Exception as e:
            logger.error(f"Error generating questions: {str(e)}")
            return self._generate_fallback_questions(text)
    
    def _generate_fallback_questions(self, text: str) -> List[str]:
        """
        Generate simple fallback questions if LLM fails
        
        Args:
            text: Document chunk text
            
        Returns:
            List of basic questions
        """
        # Extract first sentence or first 100 chars
        first_part = text[:100].split('.')[0] if '.' in text[:100] else text[:100]
        
        fallback = [
            f"What is discussed in this section?",
            f"What information does this contain?",
            f"What does this text explain?",
        ]
        
        return fallback
    
    def generate_questions_batch(
        self,
        chunks: List[Dict[str, Any]],
        batch_size: int = 10,
    ) -> List[Dict[str, Any]]:
        """
        Generate questions for multiple chunks
        
        Args:
            chunks: List of document chunks
            batch_size: Process in batches for progress tracking
            
        Returns:
            List of chunks with generated questions added
        """
        logger.info(f"Generating questions for {len(chunks)} chunks...")
        
        enriched_chunks = []
        
        for i, chunk in enumerate(chunks):
            try:
                # Get chunk text
                if hasattr(chunk, 'page_content'):
                    text = chunk.page_content
                else:
                    text = chunk.get('page_content', str(chunk))
                
                # Generate questions
                questions = self.generate_questions(text)
                
                # Add questions to chunk metadata
                if hasattr(chunk, 'metadata'):
                    chunk.metadata['generated_questions'] = questions
                    chunk.metadata['num_questions'] = len(questions)
                else:
                    chunk['generated_questions'] = questions
                    chunk['num_questions'] = len(questions)
                
                enriched_chunks.append(chunk)
                
                # Progress logging
                if (i + 1) % batch_size == 0:
                    logger.info(f"Processed {i + 1}/{len(chunks)} chunks")
                    
            except Exception as e:
                logger.error(f"Error processing chunk {i}: {str(e)}")
                enriched_chunks.append(chunk)  # Add without questions
                continue
        
        logger.info(f"✅ Generated questions for {len(enriched_chunks)} chunks")
        return enriched_chunks
    
    def create_question_documents(
        self,
        chunks: List[Any],
    ) -> List[Dict[str, Any]]:
        """
        Create separate documents for each question linked to its chunk
        
        Args:
            chunks: List of chunks with generated questions
            
        Returns:
            List of question documents with chunk references
        """
        question_docs = []
        
        for chunk_idx, chunk in enumerate(chunks):
            # Get questions from metadata
            if hasattr(chunk, 'metadata'):
                questions = chunk.metadata.get('generated_questions', [])
                chunk_text = chunk.page_content
                chunk_metadata = chunk.metadata
            else:
                questions = chunk.get('generated_questions', [])
                chunk_text = chunk.get('page_content', '')
                chunk_metadata = chunk.get('metadata', {})
            
            # Create a document for each question
            for q_idx, question in enumerate(questions):
                question_doc = {
                    'page_content': question,  # The question is the searchable content
                    'metadata': {
                        'type': 'question',
                        'chunk_index': chunk_idx,
                        'question_index': q_idx,
                        'original_chunk_text': chunk_text,
                        'original_metadata': chunk_metadata,
                    }
                }
                question_docs.append(question_doc)
        
        logger.info(f"Created {len(question_docs)} question documents from {len(chunks)} chunks")
        return question_docs
    
    def get_chunk_from_question_match(
        self,
        question_doc: Dict[str, Any],
    ) -> Dict[str, Any]:
        """
        Retrieve the original chunk from a matched question document
        
        Args:
            question_doc: The matched question document
            
        Returns:
            Original chunk information
        """
        metadata = question_doc.get('metadata', {})
        
        return {
            'page_content': metadata.get('original_chunk_text', ''),
            'metadata': metadata.get('original_metadata', {}),
            'matched_question': question_doc.get('page_content', ''),
            'chunk_index': metadata.get('chunk_index', -1),
        }
    

if __name__ == "__main__":
    # Simple test
    qg = QuestionGenerator()
    sample_text = (
        "Artificial intelligence (AI) is the simulation of human intelligence processes "
        "by machines, especially computer systems. These processes include learning "
        "(the acquisition of information and rules for using the information), reasoning "
        "(using rules to reach approximate or definite conclusions), and self-correction. "
        "AI applications include expert systems, natural language processing, speech recognition, "
        "and machine vision."
    )
    
    questions = qg.generate_questions(sample_text, num_questions=5)
    print("Generated Questions:")
    for q in questions:
        print(f"- {q}")
    

