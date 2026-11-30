import streamlit as st
import requests

API_URL = "http://127.0.0.1:8000"

st.set_page_config(page_title="DocuMind AI", page_icon="🧠", layout="wide")
st.title("🧠 DocuMind AI — Local-First Document Assistant")

# Sidebar: Settings, Upload & Indexed Docs
with st.sidebar:
    st.header("⚙️ Model Settings")
    selected_model = st.selectbox("Ollama Model", ["llama3.2", "llama3.2:1b", "mistral", "gemma2"], index=0)

    st.divider()
    st.header("📂 Document Manager")
    uploaded_file = st.file_uploader("Upload PDF, DOCX, or TXT", type=["pdf", "docx", "txt"])
    if uploaded_file and st.button("Process & Index", use_container_width=True):
        with st.spinner("Chunking and embedding locally..."):
            files = {"file": (uploaded_file.name, uploaded_file.getvalue())}
            try:
                res = requests.post(f"{API_URL}/upload", files=files, timeout=60)
                if res.status_code == 200:
                    st.success(res.json()["message"])
                    st.rerun()
                else:
                    st.error(res.json().get("detail", res.text))
            except Exception as e:
                st.error(f"Upload failed: {e}")

    st.subheader("Indexed Files")
    try:
        res = requests.get(f"{API_URL}/documents", timeout=5)
        res.raise_for_status()
        docs = res.json()
        if not docs:
            st.caption("No documents indexed yet.")
        for d in docs:
            col1, col2 = st.columns([4, 1])
            col1.write(f"📄 **{d['filename']}** ({d['chunks']} chunks)")
            if col2.button("🗑️", key=f"del_{d['id']}", help="Delete document"):
                requests.delete(f"{API_URL}/documents/{d['id']}")
                st.rerun()
    except Exception as e:
        st.warning(f"Backend offline: {e}")

# Main Workspace: 6 Feature Tabs
tab1, tab2, tab3, tab4, tab5, tab6 = st.tabs([
    "💬 Chat with Citations",
    "📝 Summarize",
    "⚖️ Compare Docs",
    "🔍 Semantic Search",
    "🎓 Generate Quiz",
    "🕒 Recent History"
])


def run_task(task_name: str, prompt_text: str):
    with st.spinner(f"Running locally on {selected_model}..."):
        try:
            res = requests.post(
                f"{API_URL}/process",
                json={"query": prompt_text, "task": task_name, "model": selected_model},
                timeout=180
            )
            if res.status_code == 200:
                data = res.json()
                st.markdown(data["answer"])
                if data["citations"]:
                    with st.expander("📚 View Source Citations"):
                        for meta, text in data["citations"]:
                            st.markdown(f"**{meta['source']}** — Chunk {meta['chunk']}")
                            st.caption(text)
            else:
                st.error(res.json().get("detail", res.text))
        except Exception as e:
            st.error(f"Connection error: {e}")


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
    if st.button("Refresh History"):
        st.rerun()
    try:
        history = requests.get(f"{API_URL}/history", timeout=5).json()
        if not history:
            st.caption("No activity recorded yet.")
        for item in history:
            with st.expander(f"[{item['task'].upper()}] {item['query']} ({item['timestamp']})"):
                st.markdown(item["response"])
    except Exception:
        st.caption("History unavailable while backend is offline.")
