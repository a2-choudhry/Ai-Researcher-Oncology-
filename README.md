# 🧬 Oncology Research Assistant (RAG Chatbot)

A **context-aware Q&A chatbot** built for oncology research, leveraging **FAISS vector search** and **LLMs** (Mistral via HuggingFace or Groq).  
This tool enables **intelligent retrieval** of medical knowledge from oncology papers and studies, providing **APA-style referenced answers**.  
Easily accessible through a **Streamlit UI** and **Docker deployment**.  

---

## Project Layout

1. **Memory Setup**
   - Load oncology papers & studies  
   - Create text chunks  
   - Generate vector embeddings  
   - Store embeddings in **FAISS**

2. **LLM Connection**
   - Setup **Mistral** with HuggingFace  
   - Connect FAISS to LLM  
   - Build a retrieval chain

3. **UI Setup**
   - Interactive chatbot with **Streamlit**  
   - Cache vector store (FAISS)  
   - Implement **Retrieval-Augmented Generation (RAG)**  

---

## Tech stack

- **LangChain** → AI framework for LLM applications  
- **HuggingFace** → Model hub for ML/AI  
- **Mistral** → Lightweight open LLM model  
- **FAISS** → Vector database for embeddings  
- **Streamlit** → Simple UI for chatbot  
- **Python** → Core programming language  
- **Docker** → Containerized deployment  
- **Top-k Retriever** → For efficient and relevant results  

---

## Features

- Context-aware medical Q&A on oncology research  
- APA-style referencing for research-backed answers  
- RAG pipeline combining FAISS + LLMs  
- Lightweight Streamlit chatbot UI  
- Fully containerized with Docker  

---

## Quick Start

### Clone the repository
```bash
git clone https://github.com/your-username/ai-researcher-oncology.git
cd oncology-rag-chatbot
```

## Build Docker image and run the image
docker build -t ai-researcher-oncology .
docker run -p 8501:8501 ai-researcher-oncology


## Disclaimer
This tool is for educational and reference purposes only.
It does not provide medical advice, diagnosis, or treatment recommendations.
Always consult a licensed healthcare professional for medical decisions.
