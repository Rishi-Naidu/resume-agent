# ResumeAgent

A RAG (Retrieval-Augmented Generation) based chatbot that can answer questions about resumes using natural language processing.

## Features

- **Document Processing**: Automatically processes PDF resumes and extracts text
- **Vector Search**: Uses ChromaDB for efficient document retrieval
- **Natural Language Queries**: Ask questions about resume content in plain English
- **Streamlit Interface**: User-friendly web interface for interaction

## Setup

### Prerequisites

- Python 3.7+
- OpenAI API Key

### Installation

1. Clone the repository:
```bash
git clone <your-repo-url>
cd resumeagent
```

2. Install dependencies:
```bash
pip install -r requirements.txt
```

3. Set up environment variables:
Create a `.env` file with your OpenAI API key:
```
OPENAI_API_KEY=your_openai_api_key_here
```

4. Process your resume documents:
```bash
python data/ingestion.py
```

5. Run the application:
```bash
streamlit run front-end/chat.py
```

## Usage

1. Open your browser and go to `http://localhost:8501`
2. Ask questions about the resume content, such as:
   - "What is the candidate's experience with Python?"
   - "What are the key skills mentioned?"
   - "What projects has this person worked on?"

## Project Structure

```
resumeagent/
├── agent/
│   └── rag.py          # RAG implementation
├── data/
│   ├── docs/           # PDF documents
│   ├── ingestion.py    # Document processing
│   └── chroma_db/      # Vector database (auto-generated)
├── front-end/
│   └── chat.py         # Streamlit interface
├── constants.py        # Configuration
└── README.md
```

## Technologies Used

- **LangChain**: Framework for LLM applications
- **ChromaDB**: Vector database for embeddings
- **Streamlit**: Web interface
- **OpenAI**: Language model
- **PyPDF2**: PDF processing

## License

This project is for educational purposes.
