import os
import sys
from pathlib import Path

# Get the current directory and add parent to system path
current_dir = Path(__file__).parent
parent_dir = current_dir.parent
sys.path.append(str(parent_dir))

from typing import List
from langchain_community.document_loaders import PyPDFLoader
from langchain.text_splitter import RecursiveCharacterTextSplitter
from langchain_community.vectorstores import Chroma
from langchain_openai import OpenAIEmbeddings
from dotenv import load_dotenv
from constants import (
    DOCS_DIRECTORY,
    PERSIST_DIRECTORY,
    CHUNK_SIZE,
    CHUNK_OVERLAP,
    COLLECTION_NAME,
    EMBEDDING_MODEL
)

# Load environment variables
load_dotenv()

def load_pdf_documents(directory_path: str) -> List:
    """
    Load all PDF documents from the specified directory.
    
    Args:
        directory_path (str): Path to the directory containing PDF files
        
    Returns:
        List: List of loaded documents
    """
    documents = []
    for filename in os.listdir(directory_path):
        if filename.endswith('.pdf'):
            file_path = os.path.join(directory_path, filename)
            loader = PyPDFLoader(file_path)
            documents.extend(loader.load())
    return documents

def split_documents(documents: List):
    """
    Split documents into smaller chunks for processing.
    
    Args:
        documents (List): List of documents to split
        
    Returns:
        List: List of split documents
    """
    text_splitter = RecursiveCharacterTextSplitter(
        chunk_size=CHUNK_SIZE,
        chunk_overlap=CHUNK_OVERLAP,
        length_function=len,
    )
    return text_splitter.split_documents(documents)

def create_vector_store(documents: List):
    """
    Create and persist a vector store from the documents.
    
    Args:
        documents (List): List of documents to create embeddings for
    """
    embeddings = OpenAIEmbeddings(model=EMBEDDING_MODEL)
    
    # Create and persist the vector store
    vector_store = Chroma.from_documents(
        documents=documents,
        embedding=embeddings,
        persist_directory=PERSIST_DIRECTORY,
        collection_name=COLLECTION_NAME
    )
    
    # Persist the vector store
    vector_store.persist()
    return vector_store

def main():
    # Load documents
    print("Loading PDF documents...")
    documents = load_pdf_documents(DOCS_DIRECTORY)
    
    if not documents:
        print("No PDF documents found in the specified directory.")
        return
    
    # Split documents into chunks
    print("Splitting documents into chunks...")
    split_docs = split_documents(documents)
    
    # Create and persist vector store
    print("Creating vector store...")
    vector_store = create_vector_store(split_docs)
    print("Vector store created and persisted successfully!")

if __name__ == "__main__":
    main()
