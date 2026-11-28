# Book RAG Application

A Retrieval-Augmented Generation (RAG) application built with LangChain, ChromaDB, HuggingFace embeddings, and OpenRouter/Groq LLMs, including a RAGAS evaluation pipeline.

## Project Structure

- `create_database.py` — Loads a PDF document, splits it into chunks, generates embeddings with `sentence-transformers/all-MiniLM-L6-v2`, and persists them to a local Chroma vector store (`chroma__db/`).
- `main.py` — Interactive CLI Q&A loop that retrieves relevant chunks from ChromaDB using MMR search and answers questions via `ChatOpenRouter`.
- `evaluate_ragas.py` — Evaluates the RAG pipeline with RAGAS metrics (`faithfulness`, `answer_relevancy`, `context_recall`) using `ChatGroq` and HuggingFace embeddings.
- `requirements.txt` — Python dependencies.
- `.env.example` — Template for required environment variables.

## Setup

1. **Create and activate a virtual environment**

   ```bash
   python -m venv .venv
   # Windows (PowerShell)
   .venv\Scripts\Activate.ps1
   # macOS / Linux
   source .venv/bin/activate
   ```

2. **Install dependencies**

   ```bash
   pip install -r requirements.txt
   ```

3. **Configure environment variables**

   Copy `.env.example` to `.env` and add your API keys:

   ```bash
   cp .env.example .env
   ```

4. **Add your source PDF and build the vector database**

   Place your PDF document in the project root (update the filename in `create_database.py` if needed) and run:

   ```bash
   python create_database.py
   ```

5. **Run the RAG assistant**

   ```bash
   python main.py
   ```

   Type `0` to exit the interactive loop.

6. **Run RAGAS evaluation (optional)**

   ```bash
   python evaluate_ragas.py
   ```
