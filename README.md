# ⚡ The Millionaire Fastlane AI (RAG)

### Your personal AI interface to *The Millionaire Fastlane*

Ask questions. Retrieve relevant ideas from the book. Explore its principles through a Retrieval-Augmented Generation (RAG) pipeline instead of relying entirely on an LLM's pretrained knowledge.

<p align="center">

  ![Python](https://img.shields.io/badge/Python-3776AB?style=for-the-badge&logo=python&logoColor=white)
  ![LangChain](https://img.shields.io/badge/LangChain-1C3C3C?style=for-the-badge&logo=langchain&logoColor=white)
  ![ChromaDB](https://img.shields.io/badge/ChromaDB-Vector%20Store-5B4DDB?style=for-the-badge)
  ![Hugging Face](https://img.shields.io/badge/Hugging%20Face-Embeddings-FFD21E?style=for-the-badge&logo=huggingface&logoColor=black)

</p>

---

## ◈ The idea

What if you could ask a book questions instead of searching through hundreds of pages?

This project explores that idea using **Retrieval-Augmented Generation (RAG)**, a technique that combines semantic search with language model generation.

The application processes *The Millionaire Fastlane* by MJ DeMarco, indexes its content in a vector database, retrieves relevant passages for a query, and uses the retrieved context to generate an answer.

**The goal:** make knowledge retrieval more contextual, relevant, and useful.

## ⌁ How it works

```mermaid
flowchart TD
    A["📕 Book PDF"] --> B["PyPDFLoader"]
    B --> C["Text Splitting"]
    C --> D["Hugging Face Embeddings"]
    D --> E[("ChromaDB")]
    F["User Question"] --> G["Query Embedding"]
    G --> E
    E --> H["Relevant Context"]
    H --> I["LLM"]
    I --> J["Generated Answer"]
```

### The pipeline

| Stage | What happens |
|---|---|
| 01 · Ingestion | Extract text from the book PDF. |
| 02 · Chunking | Split the text into smaller, overlapping sections. |
| 03 · Embedding | Convert text chunks into numerical vector representations. |
| 04 · Indexing | Store the vectors and associated text in ChromaDB. |
| 05 · Retrieval | Find relevant passages using similarity-based retrieval with MMR. |
| 06 · Generation | Supply retrieved context to a language model to generate an answer. |

## 🧠 Technical highlights

- **RAG architecture** — ground responses in retrieved document content.
- **Semantic search** — retrieve passages based on vector representations rather than just exact keyword matches.
- **MMR retrieval** — balance relevance and diversity in retrieved passages.
- **Persistent vector storage** — keep an indexed document collection in ChromaDB.
- **Local embeddings** — use a Hugging Face sentence-transformer model for embedding generation.
- **Configurable LLM integration** — use a language model to synthesize responses from retrieved context.

## 🛠️ Tech stack

| Technology | Purpose |
|---|---|
| Python | Core application logic |
| LangChain | Document loading, retrieval, and LLM orchestration |
| PyPDFLoader | PDF text extraction |
| Hugging Face | Text embedding generation |
| `all-MiniLM-L6-v2` | Sentence embeddings |
| ChromaDB | Vector storage and retrieval |
| Google Generative AI | Language model integration |
| `python-dotenv` | Environment variable management |

## 🚀 Getting started

### 1. Clone the repository

```bash
git clone <YOUR_REPOSITORY_URL>
cd <YOUR_REPOSITORY_DIRECTORY>
```

### 2. Create a virtual environment

```bash
python -m venv .venv
```

Activate it on Windows:

```powershell
.\.venv\Scripts\Activate.ps1
```

On macOS or Linux:

```bash
source .venv/bin/activate
```

### 3. Install dependencies

```bash
pip install -r requirements.txt
```

If your repository doesn't contain a `requirements.txt` yet, create one containing the packages required by your actual imports.

### 4. Configure environment variables

Create a `.env` file in the project root:

```env
GOOGLE_API_KEY=your_google_api_key
```

Use the exact variable name expected by your code. Keep API keys private and never commit `.env` to GitHub.

### 5. Add the source document

Place your legally obtained PDF in the location expected by the ingestion script. Update the PDF path in `create_database.py` if necessary.

### 6. Build the vector database

```bash
python create_database.py
```

Run ingestion again whenever you need to rebuild the index after changing the source document or chunking configuration.

### 7. Start asking questions

```bash
python main.py
```

The commands above assume the scripts are located in the repository root and use these filenames.

## ⚙️ Retrieval configuration

The previously used retrieval configuration is:

| Parameter | Value | Purpose |
|---|---:|---|
| Chunk size | 1,000 characters | Controls the size of text chunks |
| Chunk overlap | 200 characters | Preserves context between neighboring chunks |
| Retrieval strategy | MMR | Balances relevance and diversity |
| `k` | 4 | Number of results returned |
| `fetch_k` | 10 | Candidate pool considered by MMR |
| `lambda_mult` | 0.5 | Balances relevance against diversity |

These values are starting points, not guaranteed optimal settings. Retrieval quality depends on the document, chunk boundaries, embedding model, and query.

## 📁 Project structure

```text
.
├── create_database.py   # Document ingestion and vector indexing
├── main.py              # Query, retrieval, and response pipeline
├── requirements.txt     # Python dependencies
├── .env                 # API credentials (not committed)
├── .gitignore
└── README.md
```

Adjust this structure to match the actual contents of your repository.

## 🔬 What this project explores

- How embeddings represent document meaning.
- Why document chunking affects retrieval quality.
- How vector databases support semantic search.
- How retrieval and generation work together in a RAG system.
- Why consistent embedding models matter between indexing and querying.
- How retrieval parameters influence answer relevance and diversity.

## ⚠️ Limitations

- Generated answers can still be incorrect or incomplete.
- Retrieval quality depends on the quality of the extracted text and the indexed chunks.
- A relevant passage may be missed even when it exists in the document.
- The model may generate unsupported claims unless the prompt and application enforce appropriate grounding.
- The project should not be treated as a substitute for reading the source material or verifying important claims.

## 🔐 Responsible use

*The Millionaire Fastlane* is copyrighted material. Use a lawfully obtained copy, respect the publisher's and author's rights, and do not redistribute the full book or copyrighted excerpts without permission.

This repository is an independent technical project and is not affiliated with or endorsed by MJ DeMarco or the publisher.

---

<p align="center">

  **Built to explore how retrieval makes LLMs more context-aware.**

  <sub>Python · RAG · Embeddings · Vector Search</sub>

</p>
