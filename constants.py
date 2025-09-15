import os
from pathlib import Path

# Get the resumeagent directory as root
AGENT_ROOT = Path(__file__).parent

# Directory paths
DOCS_DIRECTORY = os.path.join(AGENT_ROOT, "data/docs")
PERSIST_DIRECTORY = os.path.join(AGENT_ROOT, "data/chroma_db")

# Document processing settings
CHUNK_SIZE = 500
CHUNK_OVERLAP = 50

# Vector store settings
COLLECTION_NAME = "resume_collection"

# Model settings
MODEL_NAME = "gpt-3.5-turbo"
MODEL_TEMPERATURE = 0.7
EMBEDDING_MODEL = "text-embedding-ada-002"

# Ensure directories exist
os.makedirs(DOCS_DIRECTORY, exist_ok=True)
os.makedirs(PERSIST_DIRECTORY, exist_ok=True)
