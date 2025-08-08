Simple RAG (Retrieval-Augmented Generation) Application
This is a Streamlit-based RAG app that can ingest and query content from multiple file formats (.txt, .pdf, .docx). It allows users to upload documents, ask questions about the content, and receive context-aware answers without hallucinations.

Features: Supports TXT, PDF, DOCX. Uses OpenAI embeddings (text-embedding-3-small) when an API key is provided, or free HuggingFace embeddings (all-MiniLM-L6-v2) as fallback. Stores embeddings in-memory using FAISS for similarity search. Built with a simple Streamlit UI. Answers are grounded strictly in retrieved context.

Installation:

Create and activate a virtual environment:
Windows:
py -3.11 -m venv .venv
..venv\Scripts\activate
Mac/Linux:
python3 -m venv .venv
source .venv/bin/activate

Install dependencies in VS Code terminal:
pip install streamlit
pip install pypdf
pip install python-docx
pip install langchain==0.2.16
pip install langchain-community==0.2.16
pip install faiss-cpu==1.8.0.post1
pip install openai>=1.44.0
pip install tiktoken
pip install sentence-transformers==2.7.0

Usage:
Run streamlit run app.py in the terminal. Open the local URL shown (e.g., http://localhost:8501) in your browser. Enter your OpenAI API key in the textbox for best results. Without a key, the app will automatically use HuggingFace embeddings.

Project Structure:

app.py – main application code

README.md – documentation

.venv – virtual environment (not submitted)

Notes: If OpenAI embedding quota or key is missing, the app will display a warning and switch to HuggingFace embeddings automatically. If faiss-cpu fails to install, Chroma can be used instead with minor code changes. Keep your API key private; do not hardcode it in code.

Example flow: Upload one or more documents, type your question, click "Build Index & Answer", and view the AI-generated answer plus the context it used.