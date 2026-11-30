import os
import sqlite3
import uuid
import requests
import streamlit as st
import chromadb
from sentence_transformers import SentenceTransformer
from pypdf import PdfReader
import docx

# Optional Groq SDK for Streamlit Cloud deployment
try:
    from groq import Groq
except ImportError:
    Groq = None

st.set_page_config(page_title="DocuMind AI", page_icon="🧠", layout="wide")
st.title("🧠 DocuMind AI — Document Assistant")

# Initialize SQLite
os.makedirs("data", exist_ok=True)
conn = sqlite3.connect("data/documind.db", check_same_thread=False)
cursor = conn.cursor()
cursor.execute("""
    CREATE TABLE IF NOT EXISTS documents (
        id TEXT PRIMARY KEY,
        filename TEXT,
        chunk_count INTEGER
    )
""")
cursor.execute("""
    CREATE TABLE IF NOT EXISTS history (
        id INTEGER PRIMARY KEY AUTOINCREMENT,
        task TEXT,
        query TEXT,
        response TEXT,
        timestamp DATETIME DEFAULT CURRENT_TIMESTAMP
    )
""")
conn.commit()


# Cache heavy models so Streamlit Cloud runs fast
@st.cache_resource
def load_resources():
    client = chromadb.PersistentClient(path="data/chroma_db")
    coll = client.get_or_create_collection(name="documind_docs")
    emb = SentenceTransformer("all-MiniLM-L6-v2")
    return coll, emb


collection, embedder = load_resources()


def extract_text(uploaded_file) -> str:
    name = uploaded_file.name.lower()
    if name.endswith(".pdf"):
        reader = PdfReader(uploaded_file)
        content = ""
        for i, page in enumerate(reader.pages):
            content += f"\n[Page {i+1}]\n{page.extract_text() or ''}"
        return content
    elif name.endswith(".docx"):
        doc = docx.Document(uploaded_file)
        return "\n".join([p.text for p in doc.paragraphs])
    elif name.endswith(".txt"):
        return uploaded_file.read().decode("utf-8")
    return ""


def chunk_text(text: str, chunk_size: int = 800, overlap: int = 100):
    chunks = []
    start = 0
    while start < len(text):
        chunks.append(text[start : start + chunk_size])
        start += chunk_size - overlap
    return chunks


def generate_answer(prompt: str, mode: str, model_name: str, api_key: str = "") -> str:
    if mode == "Cloud Demo (Groq API)":
        if not api_key:
            return "⚠️ Please enter a Groq API key in the sidebar (or configure GROQ_API_KEY in Streamlit Secrets)."
        if Groq is None:
            return "⚠️ `groq` package not installed. Add `groq` to requirements.txt."
        try:
            client = Groq(api_key=api_key)
            chat_completion = client.chat.completions.create(
                messages=[{"role": "user", "content": prompt}],
                model=model_name,
            )
            return chat_completion.choices[0].message.content
        except Exception as e:
            return f"Groq API Error: {str(e)}"
    else:
        try:
            res = requests.post(
                "http://localhost:11434/api/generate",
                json={"model": model_name, "prompt": prompt, "stream": False},
                timeout=180,
            )
            res.raise_for_status()
            return res.json().get("response", "")
        except Exception as e:
            return f"Ollama Local Error: {str(e)} (Switch to 'Cloud Demo (Groq API)' in the sidebar if viewing online.)"


# Sidebar
with st.sidebar:
    st.header("⚙️ Engine Settings")
    default_groq_key = st.secrets.get("GROQ_API_KEY", "") if hasattr(st, "secrets") else ""
    default_mode_index = 0 if default_groq_key else 1

    engine_mode = st.radio(
        "Inference Mode",
        ["Cloud Demo (Groq API)", "Local Offline (Ollama)"],
        index=default_mode_index,
    )

    if engine_mode == "Cloud Demo (Groq API)":
        groq_key = st.text_input("Groq API Key", value=default_groq_key, type="password")
        selected_model = st.selectbox("Model", ["llama-3.1-8b-instant", "llama-3.3-70b-versatile"])
    else:
        groq_key = ""
        selected_model = st.selectbox("Ollama Model", ["llama3.2", "llama3.2:1b", "mistral", "gemma2"])

    st.divider()
    st.header("📂 Document Manager")
    uploaded_file = st.file_uploader("Upload PDF, DOCX, or TXT", type=["pdf", "docx", "txt"])
    if uploaded_file and st.button("Process & Index", use_container_width=True):
        with st.spinner("Chunking and embedding..."):
            text = extract_text(uploaded_file)
            chunks = chunk_text(text)
            if not chunks:
                st.error("No readable text found in document.")
            else:
                doc_id = str(uuid.uuid4())
                embeddings = embedder.encode(chunks).tolist()
                ids = [f"{doc_id}_{i}" for i in range(len(chunks))]
                metadatas = [{"source": uploaded_file.name, "chunk": i} for i in range(len(chunks))]

                collection.add(documents=chunks, embeddings=embeddings, metadatas=metadatas, ids=ids)
                cursor.execute("INSERT INTO documents VALUES (?, ?, ?)", (doc_id, uploaded_file.name, len(chunks)))
                conn.commit()
                st.success(f"Uploaded {uploaded_file.name} ({len(chunks)} chunks)")
                st.rerun()

    st.subheader("Indexed Files")
    cursor.execute("SELECT id, filename, chunk_count FROM documents")
    docs = cursor.fetchall()
    if not docs:
        st.caption("No documents indexed yet.")
    for doc_id, filename, chunks in docs:
        col1, col2 = st.columns([4, 1])
        col1.write(f"📄 **{filename}** ({chunks} chunks)")
        if col2.button("🗑️", key=f"del_{doc_id}", help="Delete document"):
            collection.delete(ids=[f"{doc_id}_{i}" for i in range(chunks)])
            cursor.execute("DELETE FROM documents WHERE id = ?", (doc_id,))
            conn.commit()
            st.rerun()

# Main Workspace Tabs
tab1, tab2, tab3, tab4, tab5, tab6 = st.tabs([
    "💬 Chat with Citations",
    "📝 Summarize",
    "⚖️ Compare Docs",
    "🔍 Semantic Search",
    "🎓 Generate Quiz",
    "🕒 Recent History",
])


def run_task(task_name: str, prompt_text: str):
    query_embedding = embedder.encode([prompt_text]).tolist()
    results = collection.query(query_embeddings=query_embedding, n_results=5)

    if not results["documents"] or not results["documents"][0]:
        st.warning("No documents found. Please upload and index a document in the sidebar first.")
        return

    docs_list = results["documents"][0]
    metas_list = results["metadatas"][0]

    if task_name == "search":
        st.subheader("Top Semantic Matches:")
        for meta, text in zip(metas_list, docs_list):
            st.markdown(f"**{meta['source']}** — Chunk {meta['chunk']}")
            st.info(text)
        return

    context = "\n\n".join(
        [f"Source: {m['source']} (Chunk {m['chunk']})\nContent: {d}" for m, d in zip(metas_list, docs_list)]
    )

    prompts = {
        "chat": f"Answer the question using ONLY the context below. Cite the source filename.\n\nContext:\n{context}\n\nQuestion: {prompt_text}",
        "summarize": f"Provide a clear, structured bullet-point summary of the following document excerpts:\n\n{context}\n\nFocus area: {prompt_text}",
        "compare": f"Compare and contrast the key points across the different sources provided below:\n\n{context}\n\nComparison focus: {prompt_text}",
        "quiz": f"Generate a 5-question multiple-choice quiz with options A-D and an answer key at the end based strictly on this text:\n\n{context}",
    }

    with st.spinner(f"Generating with {selected_model}..."):
        answer = generate_answer(prompts[task_name], engine_mode, selected_model, groq_key)
        st.markdown(answer)

        cursor.execute("INSERT INTO history (task, query, response) VALUES (?, ?, ?)", (task_name, prompt_text, answer))
        conn.commit()

        with st.expander("📚 View Source Citations"):
            for meta, text in zip(metas_list, docs_list):
                st.markdown(f"**{meta['source']}** — Chunk {meta['chunk']}")
                st.caption(text)


with tab1:
    q = st.text_input("Ask a question about your documents:")
    if st.button("Ask", key="chat_btn") and q:
        run_task("chat", q)

with tab2:
    topic = st.text_input("Topic or section to summarize:", value="overall summary")
    if st.button("Summarize", key="sum_btn"):
        run_task("summarize", topic)

with tab3:
    comp = st.text_input("What topic or theme would you like to compare across your files?")
    if st.button("Compare", key="comp_btn") and comp:
        run_task("compare", comp)

with tab4:
    search_q = st.text_input("Enter a concept or phrase to find matching passages:")
    if st.button("Search", key="search_btn") and search_q:
        run_task("search", search_q)

with tab5:
    quiz_topic = st.text_input("Topic for the quiz:", value="general")
    if st.button("Generate Quiz", key="quiz_btn"):
        run_task("quiz", quiz_topic)

with tab6:
    cursor.execute("SELECT task, query, response, timestamp FROM history ORDER BY id DESC LIMIT 10")
    history = cursor.fetchall()
    if not history:
        st.caption("No activity recorded yet.")
    for task, query, response, ts in history:
        with st.expander(f"[{task.upper()}] {query} ({ts})"):
            st.markdown(response)
