import os
import sys
from pathlib import Path
from typing import List, Dict, Any

# Get the current directory and add parent to system path
current_dir = Path(__file__).parent
parent_dir = current_dir.parent
sys.path.append(str(parent_dir))

from langchain_community.vectorstores import Chroma
from langchain_openai import OpenAIEmbeddings, ChatOpenAI
from langchain.prompts import ChatPromptTemplate
from langchain.schema.runnable import RunnablePassthrough
from langchain.schema.output_parser import StrOutputParser
from langchain.text_splitter import RecursiveCharacterTextSplitter
from dotenv import load_dotenv
from constants import (
    PERSIST_DIRECTORY,
    COLLECTION_NAME,
    CHUNK_SIZE,
    CHUNK_OVERLAP,
    MODEL_NAME,
    MODEL_TEMPERATURE
)

# Load environment variables
load_dotenv()

class ResumeRAG:
    def __init__(self):
        """Initialize the RAG system with vector store and LLM."""
        self.embeddings = OpenAIEmbeddings()
        self.vector_store = Chroma(
            persist_directory=PERSIST_DIRECTORY,
            embedding_function=self.embeddings,
            collection_name=COLLECTION_NAME
        )
        self.llm = ChatOpenAI(
            model_name=MODEL_NAME,
            temperature=MODEL_TEMPERATURE
        )
        self._setup_chain()

    def _setup_chain(self):
        """Set up the RAG chain with prompt template and processing steps."""
        # Define the prompt template
        template = """You are a helpful AI assistant that answers questions based on the provided context.
        Use the following pieces of context to answer the question at the end.
        If you don't know the answer, just say that you don't know, don't try to make up an answer.
        
        Context: {context}
        
        Question: {question}
        
        Answer: Let me help you with that. """
        
        self.prompt = ChatPromptTemplate.from_template(template)
        
        # Set up the RAG chain
        self.chain = (
            {"context": self.vector_store.as_retriever(), "question": RunnablePassthrough()}
            | self.prompt
            | self.llm
            | StrOutputParser()
        )

    def query(self, question: str, k: int = 4) -> str:
        """
        Query the RAG system with a question.
        
        Args:
            question (str): The question to ask
            k (int): Number of relevant documents to retrieve
            
        Returns:
            str: The generated answer
        """
        # Configure retriever
        retriever = self.vector_store.as_retriever(
            search_type="similarity",
            search_kwargs={"k": k}
        )
        
        # Get relevant documents using invoke
        docs = retriever.invoke(question)
        
        # Generate response
        response = self.chain.invoke(question)
        return response

    def get_similar_documents(self, query: str, k: int = 4) -> List[Dict[str, Any]]:
        """
        Get similar documents from the vector store.
        
        Args:
            query (str): The query to search for
            k (int): Number of documents to retrieve
            
        Returns:
            List[Dict[str, Any]]: List of similar documents with metadata
        """
        docs = self.vector_store.similarity_search_with_score(query, k=k)
        return [
            {
                "content": doc.page_content,
                "metadata": doc.metadata,
                "score": score
            }
            for doc, score in docs
        ]

def main():
    # Initialize RAG system
    rag = ResumeRAG()
    
    # Example usage
    question = "What are the key skills mentioned in the resume?"
    print(f"\nQuestion: {question}")
    
    # Get answer
    answer = rag.query(question)
    print(f"\nAnswer: {answer}")
    
    # Get similar documents
    print("\nSimilar Documents:")
    similar_docs = rag.get_similar_documents(question)
    for i, doc in enumerate(similar_docs, 1):
        print(f"\nDocument {i}:")
        print(f"Content: {doc['content'][:200]}...")  # Print first 200 chars
        print(f"Score: {doc['score']}")

if __name__ == "__main__":
    main()
