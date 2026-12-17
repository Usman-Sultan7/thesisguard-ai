# 🎓 ThesisGuard AI: RAG Assistant for Thesis Defense Preparation

[![Open in Streamlit](https://static.streamlit.io/badges/streamlit_badge_black_white.svg)](https://thesisguard-ai-1.streamlit.app/)
![Python](https://img.shields.io/badge/Python-3.10%2B-0F2742?style=flat-square&logo=python&logoColor=white)
![LangChain](https://img.shields.io/badge/LangChain-0F2742?style=flat-square&logo=langchain&logoColor=white)
![FAISS](https://img.shields.io/badge/FAISS-vector%20store-0F2742?style=flat-square)
![OpenAI](https://img.shields.io/badge/OpenAI-0F2742?style=flat-square&logo=openai&logoColor=white)
![Streamlit](https://img.shields.io/badge/Streamlit-0F2742?style=flat-square&logo=streamlit&logoColor=white)

Upload your thesis (PDF) or your results sheet (Excel) and question it the way a strict committee member would. ThesisGuard AI answers **only from your document**, cites the page or sheet, and shows you the exact text chunks it used.

**Live demo:** https://thesisguard-ai-1.streamlit.app/ (needs your own OpenAI API key; the free app may take ~30 seconds to wake up)

**Demo video, slides and notes:** in [`docs/`](docs/)

---

## Features

- **Two document types:**
  - **PDF** research papers, loaded with `PyPDFLoader`
  - **Excel** sheets (`.xlsx` / `.xls`) read with pandas; each sheet becomes a document
- **RAG settings you can tune live** from the sidebar:
  - chunk size (200–2000)
  - chunk overlap (0–300)
  - retrieved chunks, top-k (1–10)
- **Choice of model and review level:**
  - model: `gpt-4o-mini` or `gpt-4o`
  - academic level: Undergraduate Review, Master's Defense or PhD Dissertation
- **Grounded answers.** The prompt tells the model to answer only from the retrieved context, cite the page or sheet, and reply "I couldn't find that in the provided thesis documents" when the answer isn't there.
- **Source transparency.** Every answer has a **Sources** expander that lists each retrieved chunk with its file name, page or sheet, and an excerpt.
- **Chat history.** Your questions and answers stay on screen for the session.
- **Smart re-indexing.** The FAISS index is rebuilt only when the file, chunk size or overlap changes.
- **Session key gate.** The key is checked with a real OpenAI call before the app unlocks, and kept in your session only. The FAISS index is never shared between visitors. A *Lock / Clear Session* button wipes the key, the index and the chat.

## How it works

```mermaid
flowchart LR
    A[PDF or Excel upload] --> B[Load: PyPDFLoader / pandas]
    B --> C[RecursiveCharacterTextSplitter<br/>chunk size and overlap]
    C --> D[OpenAI embeddings]
    D --> E[(FAISS in memory)]
    Q[Your question] --> E
    E -->|top-k chunks| F[Reviewer prompt<br/>answer only from context]
    F --> G[ChatOpenAI]
    G --> H[Answer + Sources panel]
```

## Project structure

```text
thesisguard-ai/
├── app.py            # the whole app: key gate, sidebar controls, indexing, RAG chain, chat UI
├── docs/             # demo video, presentation and notes
└── requirements.txt
```

## Run it locally

```bash
git clone https://github.com/Usman-Sultan7/thesisguard-ai.git
cd thesisguard-ai
python -m venv .venv
.venv\Scripts\activate            # macOS/Linux: source .venv/bin/activate
pip install -r requirements.txt
streamlit run app.py
```

Open `http://localhost:8501`, paste your OpenAI API key, choose PDF or Excel in the sidebar and upload a file.

## Tech stack

| Layer | Tools |
|---|---|
| UI | Streamlit (chat input, chat messages, expanders) |
| RAG | LangChain LCEL, `RecursiveCharacterTextSplitter`, FAISS |
| Models | OpenAI embeddings, `gpt-4o-mini` / `gpt-4o` |
| Loaders | `pypdf`, pandas + `openpyxl` |

## Limitations and next steps

- One document at a time.
- Each question retrieves the chunks twice: once for the answer and once for the Sources panel.
- Planned: multi-file upload and conversation memory for follow-up questions.

## Author

**Usman Sultan**, Python & Generative AI Developer
[LinkedIn](https://www.linkedin.com/in/usman-sultan-b16a53356/) · [Portfolio](https://usman-sultan7.github.io/) · [GitHub](https://github.com/Usman-Sultan7)
