import subprocess
import sys
import time


def main():
    print("🔍 Checking Ollama model (llama3.2)...")
    try:
        subprocess.run(["ollama", "pull", "llama3.2"], check=True)
    except Exception as e:
        print(f"⚠️ Could not auto-pull Ollama model: {e}\nMake sure Ollama is installed from https://ollama.com")

    print("🚀 Starting DocuMind AI Backend (FastAPI)...")
    backend = subprocess.Popen(
        [sys.executable, "-m", "uvicorn", "backend:app", "--host", "127.0.0.1", "--port", "8000"]
    )
    time.sleep(3)

    print("🧠 Starting DocuMind AI Frontend (Streamlit)...")
    frontend = subprocess.Popen(
        [sys.executable, "-m", "streamlit", "run", "frontend.py"]
    )

    try:
        backend.wait()
        frontend.wait()
    except KeyboardInterrupt:
        print("\n🛑 Shutting down DocuMind AI...")
        backend.terminate()
        frontend.terminate()


if __name__ == "__main__":
    main()
