# 🤖 RAG Document Chatbot

An AI-powered chatbot that lets you upload any PDF and ask questions about it using Retrieval-Augmented Generation (RAG).

## 🚀 Live Demo
[Click here to try it live](https://h62tfnwwtdbh6ztj6qzkw9.streamlit.app/)

## 💡 What it does
- Upload any PDF document
- AI reads and indexes the entire document
- Ask questions in natural language
- Get accurate answers grounded in the document content

## 🛠️ Tech Stack
| Component | Technology |
|---|---|
| Framework | LangChain (LCEL) |
| LLM | Groq LLaMA 3.1 |
| Embeddings | HuggingFace (all-MiniLM-L6-v2) |
| Vector Store | FAISS |
| PDF Loader | PyPDF |
| Frontend | Streamlit |

## 🧠 Architecture
PDF → Text Extraction → Chunking → Embedding → FAISS Vector Store
↓
User Question → Embedding → Semantic Search → Relevant Chunks
↓
LLaMA 3.1 → Answer
## ⚙️ How to run locally

```bash
git clone https://github.com/abhisha23/rag-chatbot.git
cd rag-chatbot
python -m venv venv
venv\Scripts\activate
pip install -r requirements.txt
streamlit run app.py
```

Add your Groq API key in `app.py`:
```python
os.environ["GROQ_API_KEY"] = "your_key_here"
```

## 📌 Key Concepts
- **RAG (Retrieval-Augmented Generation)** — grounds LLM answers in real document content, reducing hallucinations
- **Vector Embeddings** — converts text to numerical representations for semantic search
- **FAISS** — Facebook's fast similarity search library for finding relevant chunks
- **LCEL** — LangChain Expression Language for building modular AI pipelines
