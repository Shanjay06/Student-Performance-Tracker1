# SECE RAG Chatbot

A Retrieval-Augmented Generation (RAG) chatbot for **Sri Eshwar College of Engineering (SECE), Coimbatore** powered by **Google Gemini**.

## Architecture

```
Knowledge Base → Chunking (150w / 20w overlap)
              → Gemini text-embedding-004
              → FAISS Index (cosine similarity)
              → Top-4 retrieval
              → Gemini 1.5 Flash (answer generation)
```

## Setup

```bash
# 1. Install dependencies
pip install -r requirements.txt

# 2. Set your Gemini API key
set GEMINI_API_KEY=your_key_here        # Windows
export GEMINI_API_KEY=your_key_here     # Linux/Mac
```

Get a free Gemini API key at https://aistudio.google.com/app/apikey

## Usage

### Run 5 sample test questions
```bash
python test_chatbot.py
```

### Interactive chat
```bash
python main.py
```

## Files

| File | Description |
|------|-------------|
| `knowledge_base.py` | SECE knowledge base text |
| `rag_chatbot.py` | Core RAG pipeline (chunk → embed → index → retrieve → generate) |
| `test_chatbot.py` | Runs 5 sample questions with retrieval scores |
| `main.py` | Interactive CLI chatbot |

## Sample Questions

- What is the TNEA code for SECE?
- Which departments are available at SECE?
- How can I apply for admission in 2025?
- What research facilities does SECE offer?
- What placement support does SECE provide?

## Links

- Website: https://sece.ac.in
- Alumni: https://alumni.sece.ac.in
- Campus Tour: https://campustour.sece.ac.in
