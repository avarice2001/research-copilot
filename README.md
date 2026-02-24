# Research Copilot — Academic Paper Assistant

A conversational AI system for interacting with 20 academic papers using Retrieval-Augmented Generation (RAG), GPT-4o, and ChromaDB.

## Architecture

```
User Query
    │
    ▼
Streamlit App (app/)
    │
    ├── Chat Interface (conversation memory, strategy selector)
    ├── Paper Browser (search, filter, metadata view)
    └── Dashboard (visualizations, strategy comparison)
    │
    ▼
Prompt Strategy (prompts/strategy1-4.py)
    │
    ▼
GPT-4o ← src/generation.py
    │
    ├── src/retrieval.py ← ChromaDB semantic search
    │       ↑
    │   src/vectorstore.py ← PersistentClient
    │       ↑
    │   src/embedding.py ← text-embedding-3-small
    │       ↑
    │   src/chunking.py ← RecursiveCharacterTextSplitter
    │       ↑
    │   src/ingestion.py ← pypdf → PaperDocument
    │
    └── papers/ (20 PDFs + paper_catalog.json)
```

### Chunking Configurations

| Config | Chunk Size | Overlap | Use Case | Collection Name |
|--------|-----------|---------|----------|----------------|
| Config 1 | 256 tokens | 20 tokens | Precise factual questions | `research_papers` |
| Config 2 | 1024 tokens | 20 tokens | Complex multi-paper synthesis | `research_papers_1024` |

### Prompt Strategies

| # | Strategy | Technique | Best For |
|---|----------|-----------|----------|
| 1 | Clear Instructions + Delimiters | XML tags, explicit role, fallback rules | General questions |
| 2 | Structured JSON Output | Required schema: answer, citations, confidence | Programmatic use, dashboards |
| 3 | Few-Shot Learning | 3 domain-specific Q&A examples | Format consistency |
| 4 | Chain-of-Thought | Step-by-step reasoning framework | Complex synthesis |

---

## Installation

### Requirements
- Python 3.10+
- OpenAI API key

### One-command setup

```bash
# 1. Clone / navigate to the project
cd qlab_proyect_homework1

# 2. Create virtual environment
python -m venv venv
source venv/bin/activate       # macOS/Linux
# venv\Scripts\activate        # Windows

# 3. Install dependencies
pip install -r requirements.txt

# 4. Configure environment
cp .env.example .env
# Edit .env and add your OPENAI_API_KEY

# 5. Ingest papers and index into ChromaDB
python setup.py

# 6. Launch the app
streamlit run app/main.py
```

### Custom papers directory
If your PDFs are in a different location:
```bash
python setup.py --papers-dir /path/to/your/pdfs
```

### Full re-index
```bash
python setup.py --reset
```

---

## Usage

### Web Interface
```bash
streamlit run app/main.py
```

Navigate to `http://localhost:8501`

- **Chat**: Ask questions, select prompt strategy (1-4), view citations
- **Papers**: Browse, filter, and search the paper catalog
- **Dashboard**: View collection stats and strategy performance comparison

### Run Evaluation
```bash
python eval/evaluate.py
# Results saved to eval/results/
```

### Run Tests
```bash
pytest tests/ -v
```

---

## Project Structure

```
qlab_proyect_homework1/
├── README.md
├── requirements.txt
├── .env.example              ← copy to .env and add API key
├── .gitignore
├── setup.py                  ← one-command setup script
│
├── papers/
│   ├── paper_catalog.json    ← auto-populated by setup.py
│   └── *.pdf                 ← your 20 academic PDFs
│
├── src/
│   ├── ingestion.py          ← PDF → PaperDocument (pypdf)
│   ├── chunking.py           ← text splitting (tiktoken + langchain)
│   ├── embedding.py          ← OpenAI text-embedding-3-small
│   ├── vectorstore.py        ← ChromaDB PersistentClient
│   ├── retrieval.py          ← semantic search + source attribution
│   └── generation.py         ← GPT-4o + conversation memory
│
├── prompts/
│   ├── strategy1_clear_instructions.py
│   ├── strategy2_json_output.py
│   ├── strategy3_few_shot.py
│   └── strategy4_chain_of_thought.py
│
├── app/
│   ├── main.py               ← streamlit entry point
│   ├── chat.py               ← chat UI with memory
│   ├── paper_browser.py      ← paper search and filters
│   └── visualizations.py     ← plotly dashboard
│
├── eval/
│   ├── test_questions.json   ← 10 benchmark questions
│   └── evaluate.py           ← automated evaluation script
│
└── tests/
    ├── test_ingestion.py
    ├── test_chunking.py
    ├── test_retrieval.py
    └── test_generation.py
```

---

## Known Limitations

1. **Tables and figures not extracted**: `pypdf` extracts plain text only. Complex tables, mathematical formulas, and images from PDFs are lost during ingestion. *Mitigation*: For papers with critical tables, consider manually extracting key data into the abstract field in `paper_catalog.json`.

2. **Scanned PDFs not supported**: PDFs that are image-based (scanned) yield no extractable text. *Mitigation*: Use OCR tools like Tesseract or Adobe Acrobat to convert scanned PDFs to text-searchable PDFs before ingestion.

3. **Retrieval limited to indexed chunks**: The system cannot answer questions about papers not in the ChromaDB collection. Citation quality depends on chunk coverage. *Mitigation*: Ensure all 20 PDFs are successfully ingested by checking `ingested: true` in `paper_catalog.json`.

4. **Token cost per query**: Each query consumes ~1,000–3,000 tokens depending on context size and strategy. At GPT-4o pricing (~$0.005/1K input tokens), a full evaluation run costs approximately $3–8. *Mitigation*: Use Strategy 1 for routine queries; reserve Strategies 3–4 for complex synthesis questions.

5. **No real-time document updates**: Adding new papers requires re-running `python setup.py` to update the ChromaDB index. *Mitigation*: Future work could implement incremental indexing.

---

## Cost Estimation

| Task | Tokens | Cost (USD) |
|------|--------|-----------|
| Embedding 20 papers (256-tok chunks) | ~500K | ~$0.10 |
| Embedding 20 papers (1024-tok chunks) | ~500K | ~$0.10 |
| 100 chat queries (GPT-4o) | ~200K | ~$1.00 |
| Full evaluation (40 queries × 4 strategies) | ~400K | ~$2.00 |
| **Total development budget** | | **~$3–5** |

---

## Future Work

- Incremental PDF ingestion without full re-index
- OCR support for scanned documents
- Multi-modal support (figures, tables via GPT-4o vision)
- Export conversation as PDF report
- Hybrid search (BM25 + semantic) for better recall
