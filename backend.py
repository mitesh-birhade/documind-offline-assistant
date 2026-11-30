import os
import sqlite3
import uuid
import requests
from fastapi import FastAPI, UploadFile, File, HTTPException
from pydantic import BaseModel
import chromadb
from sentence_transformers import SentenceTransformer
from pypdf import PdfReader
import docx

app = FastAPI(title="DocuMind AI Backend")

# 1. Initialize SQLite Database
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

# 2. Initialize ChromaDB & Local Embeddings
chroma_client = chromadb.PersistentClient(path="data/chroma_db")
collection = chroma_client.get_or_create_collection(name="documind_docs")
embedder = SentenceTransformer("all-MiniLM-L6-v2")

OLLAMA_URL = "http://localhost:11434/api/generate"


def extract_text(file: UploadFile) -> str:
    content = ""
    if file.filename.lower().endswith(".pdf"):
        reader = PdfReader(file.file)
        for i, page in enumerate(reader.pages):
            text = page.extract_text() or ""
            content += f"\n[Page {i+1}]\n{text}"
    elif file.filename.lower().endswith(".docx"):
        doc = docx.Document(file.file)
        content = "\n".join([p.text for p in doc.paragraphs])
    elif file.filename.lower().endswith(".txt"):
        content = file.file.read().decode("utf-8")
    else:
        raise HTTPException(status_code=400, detail="Unsupported file format. Use PDF, DOCX, or TXT.")
    return content


def chunk_text(text: str, chunk_size: int = 800, overlap: int = 100):
    chunks = []
    start = 0
    while start < len(text):
        end = start + chunk_size
        chunks.append(text[start:end])
        start += chunk_size - overlap
    return chunks


def ask_ollama(prompt: str, model: str) -> str:
    payload = {"model": model, "prompt": prompt, "stream": False}
    try:
        res = requests.post(OLLAMA_URL, json=payload, timeout=180)
        res.raise_for_status()
        return res.json().get("response", "")
    except requests.exceptions.ConnectionError:
        raise HTTPException(status_code=503, detail="Ollama is not running. Open Ollama first.")
    except Exception as e:
        raise HTTPException(status_code=500, detail=f"Ollama Error: {str(e)}")


class QueryRequest(BaseModel):
    query: str
    task: str = "chat"
    model: str = "llama3.2"


@app.post("/upload")
async def upload_document(file: UploadFile = File(...)):
    text = extract_text(file)
    chunks = chunk_text(text)
    if not chunks:
        raise HTTPException(status_code=400, detail="No readable text found in document.")

    doc_id = str(uuid.uuid4())
    embeddings = embedder.encode(chunks).tolist()
    ids = [f"{doc_id}_{i}" for i in range(len(chunks))]
    metadatas = [{"source": file.filename, "chunk": i} for i in range(len(chunks))]

    collection.add(documents=chunks, embeddings=embeddings, metadatas=metadatas, ids=ids)

    cursor.execute("INSERT INTO documents VALUES (?, ?, ?)", (doc_id, file.filename, len(chunks)))
    conn.commit()
    return {"message": f"Uploaded {file.filename}", "chunks": len(chunks)}


@app.get("/documents")
def list_documents():
    cursor.execute("SELECT id, filename, chunk_count FROM documents")
    return [{"id": r[0], "filename": r[1], "chunks": r[2]} for r in cursor.fetchall()]


@app.delete("/documents/{doc_id}")
def delete_document(doc_id: str):
    cursor.execute("SELECT chunk_count FROM documents WHERE id = ?", (doc_id,))
    row = cursor.fetchone()
    if not row:
        raise HTTPException(status_code=404, detail="Document not found.")

    chunk_ids = [f"{doc_id}_{i}" for i in range(row[0])]
    collection.delete(ids=chunk_ids)
    cursor.execute("DELETE FROM documents WHERE id = ?", (doc_id,))
    conn.commit()
    return {"message": "Document deleted."}


@app.get("/history")
def get_history():
    cursor.execute("SELECT task, query, response, timestamp FROM history ORDER BY id DESC LIMIT 10")
    return [{"task": r[0], "query": r[1], "response": r[2], "timestamp": r[3]} for r in cursor.fetchall()]


@app.post("/process")
def process_query(req: QueryRequest):
    query_embedding = embedder.encode([req.query]).tolist()
    results = collection.query(query_embeddings=query_embedding, n_results=5)

    if not results["documents"] or not results["documents"][0]:
        return {"answer": "No documents found. Please upload and index a document first.", "citations": []}

    docs = results["documents"][0]
    metas = results["metadatas"][0]

    if req.task == "search":
        return {"answer": "Top semantic matches found in your documents:", "citations": list(zip(metas, docs))}

    context = "\n\n".join(
        [f"Source: {m['source']} (Chunk {m['chunk']})\nContent: {d}" for m, d in zip(metas, docs)]
    )

    prompts = {
        "chat": f"Answer the question using ONLY the context below. Cite the source filename.\n\nContext:\n{context}\n\nQuestion: {req.query}",
        "summarize": f"Provide a clear, structured bullet-point summary of the following document excerpts:\n\n{context}\n\nFocus area: {req.query}",
        "compare": f"Compare and contrast the key points across the different sources provided below:\n\n{context}\n\nComparison focus: {req.query}",
        "quiz": f"Generate a 5-question multiple-choice quiz with options A-D and an answer key at the end based strictly on this text:\n\n{context}",
    }

    prompt = prompts.get(req.task, prompts["chat"])
    answer = ask_ollama(prompt, req.model)

    cursor.execute("INSERT INTO history (task, query, response) VALUES (?, ?, ?)", (req.task, req.query, answer))
    conn.commit()

    return {"answer": answer, "citations": list(zip(metas, docs))}
