# 🌾 Agricultural RAG System with LangServe

A Retrieval-Augmented Generation (RAG) system for agricultural knowledge, built with LangChain, LangServe, and FAISS.

## ✨ Features

- **RAG Architecture**: Combines retrieval (FAISS) with generation (FLAN-T5)
- **REST API**: Full API with LangServe for easy integration
- **Interactive UI**: Built-in web interface for testing
- **Streaming**: Support for streaming responses
- **Source Attribution**: Shows which documents were used
- **Agricultural Knowledge**: Comprehensive database about crops, pests, diseases, and farming practices

## 🚀 Quick Start

### 1. Clone and Setup

```bash
# Create project directory
mkdir agricultural-rag
cd agricultural-rag

# Create all the files as shown above
# (app.py, chain.py, vectorstore.py, requirements.txt, data/agriculture.txt)