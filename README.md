# Intelligent RAG – Zyro Dynamics HR Help Desk

An AI-powered HR chatbot that helps employees get accurate answers to company policies using Retrieval-Augmented Generation (RAG).

## Live Demo
[Try the HR Assistant](https://intelligent-rag-hr-appdesk-cdw6ubfnsbkik7tqnjzkwk.streamlit.app/)

## GitHub Repository
[View Source Code](https://github.com/MoukthikaRamayanam/intelligent-rag-hr-helpdesk)

## Features
- Answers employee HR queries using company policy documents.
- Retrieves relevant information using FAISS vector search.
- Generates context-grounded responses using Groq LLM.
- Displays supporting document sources.
- Includes suggested questions and interactive chat.
- Avoids inventing answers when information is unavailable.

## Technology Stack
- Python
- Streamlit
- Sentence Transformers (all-MiniLM-L6-v2)
- FAISS
- Groq API (openai/gpt-oss-120b)
- PyPDF

## RAG Workflow
1. Load HR policy PDFs.
2. Extract and split text into chunks.
3. Generate vector embeddings.
4. Store embeddings in FAISS.
5. Retrieve relevant chunks for user questions.
6. Pass retrieved context to the Groq LLM.
7. Generate answers with supporting sources.

## Project Structure
```text
intelligent-rag-hr-helpdesk/
├── app.py
├── requirements.txt
├── data/
│   └── HR policy PDFs
└── .gitignore
```

## Run Locally
```bash
pip install -r requirements.txt
streamlit run app.py
```

Add your Groq API key to `.streamlit/secrets.toml`:

```toml
GROQ_API_KEY = "your_api_key"
```

Never commit API keys or secrets to GitHub.

## Author
**Ramayanam Venkata Krishna Moukthika**
