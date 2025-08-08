import os, time
import streamlit as st
from pypdf import PdfReader
import docx  # from python-docx

from langchain.text_splitter import RecursiveCharacterTextSplitter
from langchain_community.vectorstores import FAISS
from langchain_community.embeddings import OpenAIEmbeddings, HuggingFaceEmbeddings

from openai import OpenAI, RateLimitError, APIStatusError

# ---------------- Config ----------------
EMBED_MODEL = "text-embedding-3-small"   # OpenAI (cheap)
CHAT_MODEL  = "gpt-4o-mini"              # or "gpt-3.5-turbo"
MAX_CHUNKS  = 50                         # cost guard
TOP_K       = 4                          # retrieve k docs

st.set_page_config(page_title="Simple RAG App", layout="wide")
st.title("📄 Simple RAG (Retrieval-Augmented Generation) App")

# API key (textbox + env fallback)
api_key = st.text_input("Enter your OpenAI API key", type="password") or os.getenv("OPENAI_API_KEY", "")

# --------------- File Readers ---------------
def extract_text_from_txt(file):
    return file.read().decode("utf-8", errors="ignore")

def extract_text_from_pdf(file):
    reader = PdfReader(file)
    pages = []
    for p in reader.pages:
        try:
            t = p.extract_text() or ""
            if t.strip():
                pages.append(t)
        except Exception:
            pass
    return "\n".join(pages)

def extract_text_from_docx(file):
    d = docx.Document(file)
    return "\n".join([p.text for p in d.paragraphs if p.text.strip()])

def split_text(text):
    return RecursiveCharacterTextSplitter(
        chunk_size=700, chunk_overlap=80
    ).split_text(text)

# --------------- Embeddings + Index ---------------
def build_index_with_openai(chunks, api_key):
    emb = OpenAIEmbeddings(model=EMBED_MODEL, openai_api_key=api_key)
    chunks = chunks[:MAX_CHUNKS]
    # simple retry for transient rate limits
    for attempt in range(3):
        try:
            return FAISS.from_texts(chunks, emb)
        except RateLimitError:
            if attempt == 2:
                raise
            time.sleep(2 * (attempt + 1))

def build_index_with_hf(chunks):
    emb = HuggingFaceEmbeddings(model_name="all-MiniLM-L6-v2")
    chunks = chunks[:MAX_CHUNKS]
    return FAISS.from_texts(chunks, emb)

def store_embeddings(chunks, api_key):
    """Try OpenAI embeddings; if quota/rate-limited/missing key, fall back to free HF embeddings."""
    try:
        if not api_key:
            raise ValueError("no_api_key")
        return build_index_with_openai(chunks, api_key)
    except (RateLimitError, APIStatusError, ValueError):
        st.warning("⚠ OpenAI embedding quota/rate-limit or missing key. Using free HuggingFace embeddings instead.")
        return build_index_with_hf(chunks)

def retrieve_context(vs, question, k=TOP_K):
    docs = vs.similarity_search(question, k=k)
    return "\n\n".join([d.page_content for d in docs])

# --------------- Answering ---------------
def generate_answer(context, question, api_key):
    """Use OpenAI for generation; if no key, tell the user."""
    if not api_key:
        return "No OpenAI API key provided, so I cannot generate an answer. (Embeddings still built for retrieval.)"

    client = OpenAI(api_key=api_key)
    system = (
        "Answer ONLY using the provided context. "
        "If it’s not in the context, reply exactly: 'I don't have that in the documents.'"
    )
    user = f"Context:\n{context}\n\nQuestion: {question}"

    for attempt in range(3):
        try:
            r = client.chat.completions.create(
                model=CHAT_MODEL,
                messages=[{"role": "system", "content": system},
                          {"role": "user", "content": user}],
                temperature=0,
            )
            return r.choices[0].message.content.strip()
        except RateLimitError:
            if attempt == 2:
                return "OpenAI rate limit hit while generating the answer. Try again shortly."
            time.sleep(2 * (attempt + 1))
        except APIStatusError as e:
            if getattr(e, "status_code", None) == 429:
                return "OpenAI quota exceeded while generating the answer. Add billing or use a different key."
            raise

# --------------- UI ---------------
uploads = st.file_uploader("Upload .txt, .pdf, or .docx files", accept_multiple_files=True)
question = st.text_input("Ask a question based on your documents")
go = st.button("Build Index & Answer")

if go:
    if not uploads:
        st.error("Please upload at least one document.")
        st.stop()

    texts = []
    for f in uploads:
        name = f.name.lower()
        try:
            if name.endswith(".txt"):
                texts.append(extract_text_from_txt(f))
            elif name.endswith(".pdf"):
                texts.append(extract_text_from_pdf(f))
            elif name.endswith(".docx"):
                texts.append(extract_text_from_docx(f))
            else:
                st.warning(f"Unsupported file type: {f.name}")
        except Exception as e:
            st.warning(f"Could not read {f.name}: {e}")

    combined = "\n\n".join(t for t in texts if t and t.strip())
    if not combined.strip():
        st.error("No readable text found in uploaded files.")
        st.stop()

    chunks = split_text(combined)
    st.info(f"Indexing {min(len(chunks), MAX_CHUNKS)} chunks (of {len(chunks)} total)...")

    try:
        vs = store_embeddings(chunks, api_key)
    except Exception as e:
        st.error(f"Failed to build the index: {e}")
        st.stop()

    if not question.strip():
        st.warning("Please enter a question.")
        st.stop()

    context = retrieve_context(vs, question)
    answer  = generate_answer(context, question, api_key)

    st.subheader("Answer")
    st.write(answer)

    with st.expander("Show Retrieved Context"):
        st.write(context)
