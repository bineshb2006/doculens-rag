# 🔎 DocuLens: Transparent RAG from Scratch

[![Live Demo](https://img.shields.io/badge/Live%20Demo-Streamlit-FF4B4B?logo=streamlit&logoColor=white)](https://doculens-rag-demo.streamlit.app/)
[![License: Apache 2.0](https://img.shields.io/badge/License-Apache%202.0-blue.svg)](LICENSE)
![Python](https://img.shields.io/badge/Python-3.12-3776AB?logo=python&logoColor=white)

A lightweight Retrieval-Augmented Generation (RAG) web app built from scratch in Python without heavy wrapper frameworks. Ask questions about my LinkedIn profile with one click, or upload any text-based PDF, and inspect the exact text chunks and cosine similarity scores behind every answer.

👉 **Try it live:** [doculens-rag-demo.streamlit.app](https://doculens-rag-demo.streamlit.app/)

![DocuLens: a cited answer with the RAG Inspector open](docs/screenshot.png)

## ✨ Features
- **One-click profile Q&A:** my profile is indexed automatically when the app opens, with suggested questions to get started
- **RAG Inspector:** every answer shows the retrieved chunks, their source page and cosine similarity score, so nothing is a black box
- **Page citations:** answers are grounded only in retrieved text and cite sources like `[Page 1]`
- **Bring your own PDF:** upload any text-based PDF (up to 20 pages / 10 MB) and query it the same way
- **Tunable retrieval:** adjust chunk size, overlap and Top-K live to see how retrieval changes
- **Safe by design:** the API key stays server-side, errors are shown as friendly messages, and the prompt ignores instructions hidden inside documents

### Try asking
- *What are the key skills?*
- *Summarise the career journey*
- *What experience is there in analytics and credit risk?*
- *How does this app work?*

## 🏗️ Architecture
1. **Extract:** Page-aware text extraction via `pypdf`
2. **Chunk:** Sliding-window word chunking within each page, with configurable chunk size & overlap
3. **Embed:** Asymmetric embeddings (`gemini-embedding-001` with `RETRIEVAL_DOCUMENT` / `RETRIEVAL_QUERY`)
4. **Retrieve:** L2-normalized NumPy cosine similarity search in RAM (profile index cached and shared via `@st.cache_resource`)
5. **Generate:** Grounded prompting with `[Page X]` citations + automatic multi-model fallback (`gemini-3.1-flash-lite` → `3.5-flash-lite` → `3.8-flash`)

## 🧰 Tech Stack
- **Frontend & Hosting:** Streamlit + Streamlit Community Cloud ($0)
- **LLM & Embeddings:** Google Gemini API (`google-genai` SDK)
- **Vector Search:** NumPy
- **PDF Parsing:** pypdf

## 💡 Why Transparent RAG? Beyond the Demo
DocuLens is a small demo, but the same pattern of **grounded, cited, auditable answers** applies to real business problems:

- **Self-service customer support:** Index policies, FAQs and past queries with their resolutions. Standard questions get instant answers with sources; low-similarity (low-confidence) queries are escalated to help-desk specialists, who focus on new or complex cases.
- **Explainable decisions in banking:** Give customers and business teams grounded answers to "why was this application decided this way?", drawn from the bank's actual policies and decision records, with the source shown. This builds transparency and confidence in the process.

**Design principles:** answer only from retrieved sources · always cite · show the evidence · hand off to humans when unsure.

## 📁 Project Structure
```
doculens-rag/
├── .streamlit/
│   └── config.toml      # upload size limit
├── app.py               # the whole RAG pipeline + Streamlit UI
├── Profile.pdf          # default knowledge source
├── requirements.txt
├── LICENSE
└── README.md
```

## 🚀 Run Locally

```bash
git clone https://github.com/bineshb2006/doculens-rag.git
cd doculens-rag
python -m venv venv
venv\Scripts\activate          # Windows  (macOS/Linux: source venv/bin/activate)
pip install -r requirements.txt
```

Add your Gemini API key in `.streamlit/secrets.toml` (this file is git-ignored):

```toml
GEMINI_API_KEY = "your-key-here"
```

Then start the app:

```bash
streamlit run app.py
```

Get a free key at [Google AI Studio](https://aistudio.google.com/).

## 📄 License
Licensed under the Apache License 2.0 – see [LICENSE](LICENSE).
