# 🧠 DocuMind AI — Local-First Offline Document Assistant
[![Live Demo](https://shields.io🚀_Live_Demo-Streamlit_App-FF4B4B?style=for-the-badge)](https://documind-offline-assistant-2sg7eq6xcwazeezgmfecvd.streamlit.app/)

**DocuMind AI** is a privacy-first Retrieval-Augmented Generation (RAG) document assistant built with **FastAPI**, **Streamlit**, **SQLite**, **ChromaDB**, **Sentence Transformers**, and **Ollama**. 

Upload PDF, DOCX, and UTF-8 TXT documents to chat with source citations, summarize content, compare multiple documents, perform semantic search, and auto-generate quizzes—100% offline with zero data leaving your device.

---

## ✨ Key Features
- **🔒 100% Local & Private:** No API keys, cloud uploads, or subscriptions required.
- **📄 Multi-Format Ingestion:** Parses and chunks `.pdf`, `.docx`, and UTF-8 `.txt` files.
- **💬 Citation-Backed Q&A:** Answers questions strictly from your uploaded sources with exact chunk citations.
- **📝 Smart Summarization:** Generates structured bullet-point summaries tailored to any topic.
- **⚖️ Cross-Document Comparison:** Contrasts concepts and details across multiple indexed files.
- **🔍 Semantic Vector Search:** Retrieves conceptually matching passages using dense embeddings.
- **🎓 Automated Quiz Generator:** Creates 5-question multiple-choice quizzes with answer keys for studying.
- **🕒 Persistent Activity History:** Logs past queries and AI responses locally using SQLite.

---

## 🏗️ System Architecture

```text
[Streamlit UI (frontend.py)]
        │
        ▼  REST API (HTTP / JSON)
[FastAPI Backend (backend.py)]
   ├──► [PyPDF / python-docx] ──► Text Extraction & Chunking
   ├──► [Sentence Transformers] ──► Dense Vector Embeddings (all-MiniLM-L6-v2)
   ├──► [ChromaDB] ──► Local Vector Storage & Similarity Search
   ├──► [SQLite] ──► Document Metadata & Query History
   └──► [Ollama (localhost:11434)] ──► Local LLM Inference (llama3.2)
```

---

## 🛠️ Tech Stack

| Component | Technology | Purpose |
| :--- | :--- | :--- |
| **Frontend** | Streamlit | Interactive web interface & document manager |
| **Backend** | FastAPI & Uvicorn | High-speed REST API endpoints |
| **LLM Runtime** | Ollama (`llama3.2`) | Local large language model inference |
| **Embeddings** | Sentence Transformers | Converts text chunks into 384-dim vectors |
| **Vector DB** | ChromaDB | Persistent local similarity search |
| **Relational DB** | SQLite | Tracks indexed document metadata and query history |

---

## 🚀 Setup & Installation

### 1. Prerequisites
- **Python 3.9+** installed on your machine.
- **[Ollama](https://ollama.com)** installed and running locally.

### 2. Clone & Install Dependencies
```bash
git clone https://github.com
cd documind-offline-assistant
pip install -r requirements.txt
```

### 3. Run the Application
Launch the app with one command (`run.py` automatically verifies/pulls `llama3.2` and starts both FastAPI and Streamlit):
```bash
python run.py
```
The web interface will open automatically at **`http://localhost:8501`**.

---

## 📡 API Endpoints (`FastAPI`)
- `POST /upload` — Extracts, chunks, embeds, and indexes an uploaded document.
- `GET /documents` — Lists all indexed files and chunk counts.
- `DELETE /documents/{doc_id}` — Removes a document from SQLite and ChromaDB.
- `POST /process` — Runs `chat`, `summarize`, `compare`, `search`, or `quiz` tasks against indexed vectors.
- `GET /history` — Fetches the 10 most recent AI interactions.

---

## 📄 License
This project is open-source and available under the [MIT License](LICENSE).
