# LeetCode-RAG-Tutor 

### Local browser tutor

Use Python 3 with SQLite FTS5 support. Install the LangGraph orchestration
dependency:

```shell
pip install -r requirements.txt
```

Place your Markdown exports in `notes/` and set `GROQ_API_KEY` in the environment
or a project-local `.env`. The default model is `openai/gpt-oss-120b`.
Optionally set `GROQ_MODEL` to a Groq chat model that supports JSON mode.

```shell
python tutor_web.py
```

Open http://127.0.0.1:8765 and paste a problem, its constraints, or a question about
your code. The browser tutor ranks local note sections using SQLite BM25. Groq
can request up to two additional searches using revised terms, cite supporting
sections and solve the problem, or ask permission to answer from general knowledge.
LangGraph routes between the model, note search, citation checks, and terminal
responses. The question and selected excerpts go to Groq. The local index stays
on disk.

Save new UTF-8 Markdown files anywhere under `notes/`. The app checks content
hashes before each notes-based question and updates only changed files in one
transaction. Renames and deletions remove the old entries. The original
Chroma/LangChain terminal tutor is still available through `app.py` with separate
dependencies.

Built a small local RAG engine over a weekend to make LeetCode revision less painful. Instead of scrolling through long notes and old solutions, I wanted a way to search my personal DSA knowledge base and quickly retrieve patterns, dry-runs, code snippets, and mnemonics from my markdown notes.

### Legacy CLI (`app.py`)

The browser tutor uses SQLite FTS5 and LangGraph. The following stack and setup
describe only the original terminal CLI:

### What it does
* **Indexes structured Markdown/Notion exports**
* **Retrieves relevant problem-solving patterns** using semantic search
* **Preserves code blocks and note structure** for better context
* **Answers queries using an LLM** over the retrieved notes

### Tech Stack
* **Chunking:** `MarkdownHeaderTextSplitter`
* **Embeddings:** `all-MiniLM-L6-v2`
* **Vector Store:** ChromaDB
* **LLM:** GPT-OSS 120B via Groq
* **Framework:** LangChain

### Some things I added
* **MD5-based incremental sync** so only new/updated notes get re-indexed
* **Header-aware chunking** to avoid breaking code blocks
* **Persistent local vector database**
* **Fast inference through Groq** (usually around ~1 second response time)

### Quick Start

1. Install dependencies:
```bash
pip install langchain langchain-chroma langchain-huggingface langchain-groq sentence-transformers python-dotenv

```

2. Create a `/notes/` folder and drop your markdown files inside.
3. Add your API key in a local `.env` file:

```env
GROQ_API_KEY=your_key_here

```

4. Run the interactive tool:

```bash
python app.py

```

Still a small project, but it's already become my go-to tool for interview prep and revising old problem-solving patterns.

