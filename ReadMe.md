# Local RAG Chatbot

A Retrieval-Augmented Generation (RAG) chatbot built using local AI models, ChromaDB, and Ollama.

## Features

* PDF document ingestion
* Text chunking using LangChain
* Local embeddings using Qwen3-Embedding-0.6B
* Vector storage using ChromaDB
* Semantic retrieval
* Local answer generation using Qwen3.5
* Fully local execution (no external API calls)

## Project Structure

rag_chatbot_project/

├── data/

│   └── AI_Engineering_Book.pdf

├── chromadb/

├── utils/

│   ├── ingest.py

│   └── chat.py

├── requirements.txt

└── README.md

## Architecture

PDF
↓
Chunking
↓
Qwen3-Embedding-0.6B
↓
ChromaDB
↓
Semantic Retrieval
↓
Qwen3.5
↓
Answer

## Setup

### Install Dependencies

pip install -r requirements.txt

### Pull Models

ollama pull qwen3-embedding:0.6b

ollama pull qwen3.5:4b

### Place your files here
    data/test.pdf

### Create Embeddings

python utils/ingest.py

### Start Chatbot

python utils/chat.py

## Technologies Used

* Python
* Ollama
* Qwen3-Embedding-0.6B
* Qwen3.5
* ChromaDB
* LangChain Text Splitters
* PyPDF

## Future Improvements

* Retrieval evaluation
* Agentic RAG
* LangGraph integration
* MCP integration
* GraphRAG experiments
