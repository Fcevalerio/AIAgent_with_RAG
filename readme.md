# AI Agent - MLOps Learning Assistant

An intelligent AI-powered tutoring agent that helps students learn Machine Learning Operations (MLOps) by answering questions based on course materials.

## Overview

This project implements a Retrieval-Augmented Generation (RAG) system that combines:
- **Document Processing**: Ingests PDF course materials from the `documents/` folder
- **Vector Embeddings**: Uses Ollama embeddings to vectorize documents
- **Vector Database**: Stores embeddings in Chroma for semantic search
- **LLM Integration**: Leverages Ollama's LLMs to generate contextual answers

The system acts as a knowledgeable MLOps professor, retrieving relevant course content and providing educational answers to student questions.

## Project Structure

```
.
├── main.py                    # Main agent loop for Q&A
├── vectorizer.py              # Document loading and vector store setup
├── requirements.txt           # Python dependencies
├── documents/                 # PDF course materials (IE MLOps sessions)
└── chrome_langchain_db/       # Chroma vector database
    ├── chroma.sqlite3
    └── [collection data]/
```

## Features

- **Semantic Search**: Uses embeddings to find relevant course content
- **RAG Pipeline**: Combines retrieval with LLM generation for accurate, context-aware answers
- **Interactive CLI**: Simple command-line interface for asking questions
- **Course Materials**: Pre-loaded with IE MLOps course content (Sessions 1, 10, 11, 12)
- **Persistent Storage**: Vector database persists across sessions

## Requirements

- Python 3.8+
- Ollama (running locally)
- Required models:
  - `llama3.2` (for LLM responses)
  - `mxbai-embed-large` (for embeddings)

## Installation

1. **Clone the repository**
   ```bash
   git clone <repository-url>
   cd AI-Agent
   ```

2. **Create a virtual environment**
   ```bash
   python -m venv venv
   venv\Scripts\activate
   ```

3. **Install dependencies**
   ```bash
   pip install -r requirements.txt
   ```

4. **Ensure Ollama is running**
   ```bash
   ollama serve
   ```

5. **Pull required models** (if not already available)
   ```bash
   ollama pull llama3.2
   ollama pull mxbai-embed-large
   ```

## Usage

### First Time Setup (Vectorize Documents)

```bash
python vectorizer.py
```

This will:
- Scan the `documents/` folder for PDF files
- Extract and chunk the content
- Generate embeddings using `mxbai-embed-large`
- Store vectors in Chroma database

### Start the Agent

```bash
python main.py
```

**Example interaction:**
```
--------------------------------------------
Please ask your question (Enter "q" to stop the agent): What is MLOps?

[Agent retrieves relevant course content and responds...]

--------------------------------------------
Please ask your question (Enter "q" to stop the agent): q
```

## How It Works

1. **vectorizer.py**: 
   - Loads PDFs from `documents` folder
   - Creates Document objects with metadata (source, page)
   - Initializes Chroma vector store with embeddings
   - Stores documents and creates a retriever

2. **main.py**:
   - Accepts student questions
   - Retrieves top-5 most relevant documents using semantic search
   - Sends retrieved context + question to LLM
   - Streams response from the model

## Configuration

### Adjust retrieval k-value

In `vectorizer.py`, line 36:
```python
retriever = vector_store.as_retriever(search_kwargs={"k": 5})
```
Change `k` to retrieve more/fewer documents.

### Change LLM model

In `main.py`, line 4:
```python
model = OllamaLLM(model="llama3.2")  # Change to other Ollama models
```

### Change embedding model

In `vectorizer.py`, line 10:
```python
embeddings = OllamaEmbeddings(model="mxbai-embed-large")
```

## Dependencies

See `requirements.txt` for the complete list. Key packages:
- `langchain` - LLM orchestration framework
- `langchain-ollama` - Ollama integration
- `langchain-chroma` - Vector database integration
- `pypdf` - PDF document loading

## Troubleshooting

**Issue**: "Connection refused" error
- Ensure Ollama is running: `ollama serve`

**Issue**: Model not found error
- Pull the missing model: `ollama pull <model-name>`

**Issue**: Vector database not found on first run
- This is expected. Run `python vectorizer.py` to initialize

## Future Enhancements

- [ ] Web UI (Streamlit/FastAPI)
- [ ] Multi-turn conversation memory
- [ ] Support for additional document formats
- [ ] Question answering confidence scores
- [ ] Document metadata filtering
- [ ] Fine-tuning on specific domains

## License

MIT License

## Author

Created as an MLOps learning tool

---

**Note**: This project requires a local Ollama installation. For production use, consider cloud-hosted LLM alternatives.