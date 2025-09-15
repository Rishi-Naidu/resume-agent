import streamlit as st
import sys
import os

# Add both project root and parent directory to Python path
sys.path.append(os.path.abspath(os.path.join(os.path.dirname(__file__), '../../..')))
sys.path.append(os.path.abspath(os.path.join(os.path.dirname(__file__), '../..')))
sys.path.append(os.path.abspath(os.path.join(os.path.dirname(__file__), '..')))

# Import RAG module using the correct path
from resumeagent.agent.rag import ResumeRAG

# Initialize session state for chat history
if "messages" not in st.session_state:
    st.session_state.messages = []

# Initialize RAG system
@st.cache_resource
def get_rag():
    return ResumeRAG()

# Set up the Streamlit page
st.title("Resume Assistant Chatbot")
st.write("Ask questions about the resume and get AI-powered responses!")

# Initialize RAG
rag = get_rag()

# Display chat messages
for message in st.session_state.messages:
    with st.chat_message(message["role"]):
        st.markdown(message["content"])
        # Display source documents if they exist
        if "sources" in message:
            st.markdown("**Sources:**")
            for source in message["sources"]:
                if "metadata" in source:
                    pdf_name = os.path.basename(source["metadata"].get("source", "Unknown"))
                    page = source["metadata"].get("page", "Unknown")
                    st.markdown(f"- {pdf_name} (Page {page})")

# Chat input
if prompt := st.chat_input("What would you like to know about the resume?"):
    # Add user message to chat history
    st.session_state.messages.append({"role": "user", "content": prompt})
    
    # Display user message
    with st.chat_message("user"):
        st.markdown(prompt)
    
    # Get AI response and source documents
    with st.chat_message("assistant"):
        with st.spinner("Thinking..."):
            # Get response and source documents
            response = rag.query(prompt)
            sources = rag.get_similar_documents(prompt)
            
            # Display response
            st.markdown(response)
            
            # Display source documents
            st.markdown("**Sources:**")
            for source in sources:
                if "metadata" in source:
                    pdf_name = os.path.basename(source["metadata"].get("source", "Unknown"))
                    page = source["metadata"].get("page", "Unknown")
                    st.markdown(f"- {pdf_name} (Page {page})")
    
    # Add assistant response and sources to chat history
    st.session_state.messages.append({
        "role": "assistant", 
        "content": response,
        "sources": sources
    })
