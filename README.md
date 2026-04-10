# 🧠 NeuroQuery AI — Enterprise-Grade RAG Platform

[![License: Apache 2.0](https://img.shields.io/badge/License-Apache%202.0-blue.svg)](LICENSE)
[![Python 3.10+](https://img.shields.io/badge/python-3.10%2B-brightgreen.svg)](https://www.python.org/downloads/)
[![Code style: black](https://img.shields.io/badge/code%20style-black-000000.svg)](https://github.com/psf/black)
[![Docker](https://img.shields.io/badge/docker-%230db7ed.svg?logo=docker&logoColor=white)](https://www.docker.com/)
[![PRs Welcome](https://img.shields.io/badge/PRs-welcome-brightgreen.svg)](http://makeapullrequest.com)

> **A production-ready, scalable Retrieval-Augmented Generation (RAG) platform engineered for intelligent document understanding, semantic search, and context-aware question answering.**

---

## 📑 Table of Contents

- [Architecture Overview](#-architecture-overview)
- [Key Features](#-key-features)
- [System Requirements](#-system-requirements)
- [Quick Start](#-quick-start)
- [Detailed Setup](#-detailed-setup)
- [Configuration Reference](#-configuration-reference)
- [API Documentation](#-api-documentation)
- [Deployment](#-deployment)
- [Performance Tuning](#-performance-tuning)
- [Testing](#-testing)
- [Troubleshooting](#-troubleshooting)
- [Contributing](#-contributing)
- [License](#-license)

---

## 🏗 Architecture Overview

NeuroQuery AI implements a **three-tier RAG architecture**:

```
┌─────────────────────────────────────────────────────────────────┐
│                        Presentation Layer                        │
│  ┌──────────────┐  ┌──────────────┐  ┌──────────────────────┐  │
│  │  Flask Web   │  │  REST API    │  │  Interactive Chat UI │  │
│  │  Server      │  │  Endpoints   │  │  (SSE Streaming)     │  │
│  └──────┬───────┘  └──────┬───────┘  └──────────┬───────────┘  │
└─────────┼────────────────┼──────────────────────┼──────────────┘
          │                │                      │
┌─────────▼────────────────▼──────────────────────▼──────────────┐
│                     Orchestration Layer                         │
│  ┌──────────────────────────────────────────────────────────┐  │
│  │              LangChain RAG Pipeline                       │  │
│  │  ┌──────────┐  ┌──────────┐  ┌──────────┐  ┌─────────┐  │  │
│  │  │ Document │→ │  Chunk   │→ │Embedding │→ │ Vector  │  │  │
│  │  │ Ingestion│  │ Strategy │  │  Model   │  │  Store  │  │  │
│  │  └──────────┘  └──────────┘  └──────────┘  └────┬────┘  │  │
│  └───────────────────────────────────────────────────┼───────┘  │
│  ┌───────────────────────────────────────────────────┼───────┐  │
│  │              Query Processing Engine               │       │  │
│  │  ┌──────────┐  ┌──────────┐  ┌──────────┐        │       │  │
│  │  │  Query   │→ │Retrieval │→ │  LLM     │→ │Response│  │  │
│  │  │ Transform│  │ & Rerank │  │Inference │  │Generation│  │  │
│  │  └──────────┘  └──────────┘  └──────────┘  └─────────┘  │  │
│  └──────────────────────────────────────────────────────────┘  │
└────────────────────────────────────────────────────────────────┘
          │
┌─────────▼──────────────────────────────────────────────────────┐
│                       Storage Layer                            │
│  ┌──────────────────┐      ┌──────────────────────────────┐   │
│  │  Pinecone Vector │      │  PDF/Document Repository     │   │
│  │  DB (Embeddings) │      │  (Local or S3-backed)        │   │
│  └──────────────────┘      └──────────────────────────────┘   │
└────────────────────────────────────────────────────────────────┘
```

### Data Flow

1. **Ingestion**: PDFs/documents → chunking → embedding generation → vector storage
2. **Query**: User question → embedding → similarity search → context retrieval → LLM synthesis
3. **Response**: Generated answer with source attribution returned via streaming

---

## ✨ Key Features

| Feature | Description |
|---------|-------------|
| 🔄 **Multi-LLM Support** | Seamlessly switch between Llama 2, Mistral, Llama 3, GPT-4, and Claude |
| 📄 **Advanced Document Parsing** | Multi-format support: PDF, DOCX, TXT, Markdown with PyMuPDF |
| 🔍 **Semantic Search** | Hugging Face embeddings with configurable similarity thresholds |
| ⚡ **Streaming Responses** | Server-Sent Events (SSE) for real-time token-by-token streaming |
| 🐳 **Docker-First Design** | Production-grade containerization with docker-compose orchestration |
| 🔐 **Security Best Practices** | Environment-based secrets management, input sanitization, rate limiting |
| 📊 **Observability** | Structured logging, request tracing, and performance metrics |
| 🧪 **Test Coverage** | Unit, integration, and E2E tests with pytest |
| 🔄 **CI/CD Pipeline** | GitHub Actions for automated testing, linting, and deployment |
| 📈 **Scalable Architecture** | Horizontal scaling with namespace-based multi-tenancy |

---

## 💻 System Requirements

| Component | Minimum | Recommended |
|-----------|---------|-------------|
| **CPU** | 4 cores | 8+ cores |
| **RAM** | 8 GB | 16+ GB |
| **Storage** | 10 GB | 20+ GB SSD |
| **GPU** | Optional (CPU inference) | NVIDIA GPU (8GB+ VRAM) |
| **Python** | 3.10 | 3.11+ |
| **Docker** | 20.10+ | Latest stable |

---

## 🚀 Quick Start

### One-Command Launch with Docker

```bash
# Clone the repository
git clone https://github.com/your-username/NeuroQuery-AI.git
cd NeuroQuery-AI

# Configure environment
cp .env.example .env
# Edit .env with your API keys

# Launch the entire stack
docker-compose up --build
```

Access the application at: **http://localhost:5000**

---

## 📖 Detailed Setup

### 1. Environment Configuration

Create a `.env` file in the project root:

```env
# ==========================================
# API Keys & Authentication
# ==========================================
PINECONE_API_KEY=your_pinecone_api_key_here
PINECONE_ENVIRONMENT=us-east-1
HUGGINGFACE_API_KEY=your_huggingface_token_here

# Optional: For cloud model providers
OPENAI_API_KEY=sk-your_openai_key_here
ANTHROPIC_API_KEY=your_anthropic_key_here

# ==========================================
# Application Configuration
# ==========================================
FLASK_ENV=development
FLASK_DEBUG=True
SECRET_KEY=your_secret_key_change_in_production
LOG_LEVEL=INFO

# ==========================================
# Model Configuration
# ==========================================
LLM_MODEL=llama-2-7b-chat
EMBEDDING_MODEL=sentence-transformers/all-MiniLM-L6-v2
CHUNK_SIZE=500
CHUNK_OVERLAP=50
MAX_NEW_TOKENS=512
TEMPERATURE=0.7

# ==========================================
# Vector Database Configuration
# ==========================================
INDEX_NAME=gen-ai-rag
VECTOR_DIMENSION=384
SIMILARITY_METRIC=cosine
TOP_K=5

# ==========================================
# Server Configuration
# ==========================================
HOST=0.0.0.0
PORT=5000
WORKERS=4
```

### 2. Local Installation

```bash
# Create virtual environment
python -m venv venv
source venv/bin/activate  # Linux/macOS
# or
venv\Scripts\activate     # Windows

# Install dependencies
pip install -r requirements/production.txt

# Download model (one-time setup)
python setup.py download

# Initialize vector index
python store_index.py

# Run the application
python app.py
```

### 3. Verify Installation

```bash
# Run health check
curl http://localhost:5000/health

# Run test suite
pytest tests/ -v
```

---

## ⚙ Configuration Reference

### LLM Models

| Model | Size | Quantized | Best For |
|-------|------|-----------|----------|
| `llama-2-7b-chat` | 7B | ✅ Yes (Q4_K_M) | General QA, low-resource |
| `llama-2-13b-chat` | 13B | ✅ Yes (Q4_K_M) | Enhanced accuracy |
| `mistral-7b` | 7B | ✅ Yes (Q4_K_M) | Balanced performance |
| `llama-3-8b` | 8B | ✅ Yes (Q4_K_M) | Latest generation |
| `gpt-4` | Cloud | N/A | Maximum accuracy |
| `claude-3-sonnet` | Cloud | N/A | Enterprise workloads |

### Chunking Strategies

| Strategy | Chunk Size | Overlap | Use Case |
|----------|------------|---------|----------|
| **Character** | 500 | 50 | General documents |
| **Recursive** | 1000 | 200 | Complex structured docs |
| **Token-based** | 256 | 50 | Transformer-optimized |

---

## 🔌 API Documentation

### Health Check

```http
GET /health
```

**Response:**
```json
{
  "status": "healthy",
  "timestamp": "2026-04-11T10:30:00Z",
  "vector_db": "connected",
  "llm_model": "llama-2-7b-chat"
}
```

### Query Endpoint

```http
POST /api/query
Content-Type: application/json

{
  "query": "What is retrieval-augmented generation?",
  "top_k": 5,
  "stream": false
}
```

**Response:**
```json
{
  "answer": "Retrieval-Augmented Generation (RAG) is...",
  "sources": [
    {
      "document": "sidhya.pdf",
      "page": 3,
      "score": 0.92
    }
  ],
  "metadata": {
    "latency_ms": 245,
    "tokens_generated": 128
  }
}
```

### Upload Documents

```http
POST /api/upload
Content-Type: multipart/form-data

files: [PDF, DOCX, TXT]
```

---

## 🚢 Deployment

### Docker Compose (Recommended)

```yaml
# docker-compose.yml
services:
  app:
    build: .
    ports:
      - "5000:5000"
    env_file: .env
    volumes:
      - ./data:/app/data
      - ./models:/app/models
    deploy:
      resources:
        limits:
          cpus: '4'
          memory: 8G
    restart: unless-stopped
```

### Kubernetes (Production)

```yaml
apiVersion: apps/v1
kind: Deployment
metadata:
  name: neuroquery
spec:
  replicas: 3
  selector:
    matchLabels:
      app: neuroquery
  template:
    spec:
      containers:
      - name: api
        image: your-registry/neuroquery:latest
        ports:
        - containerPort: 5000
        resources:
          requests:
            memory: "4Gi"
            cpu: "2"
          limits:
            memory: "8Gi"
            cpu: "4"
        livenessProbe:
          httpGet:
            path: /health
            port: 5000
          initialDelaySeconds: 30
          periodSeconds: 10
```

---

## 📈 Performance Tuning

### Optimization Strategies

1. **GPU Acceleration**: Enable CUDA for embedding and inference
   ```python
   device = "cuda" if torch.cuda.is_available() else "cpu"
   ```

2. **Batch Embedding**: Process documents in batches of 32-64
3. **Connection Pooling**: Reuse vector DB connections across requests
4. **Caching**: Implement Redis for frequently queried questions
5. **Async Processing**: Use Celery for background indexing

### Benchmarking

```bash
# Run performance benchmarks
python benchmarks/run_benchmarks.py

# Expected throughput:
# CPU-only: ~5 queries/sec
# GPU (RTX 3090): ~25 queries/sec
```

---

## 🧪 Testing

```bash
# Run all tests
pytest tests/ -v --cov=src

# Run specific test categories
pytest tests/unit/ -v          # Unit tests
pytest tests/integration/ -v   # Integration tests
pytest tests/e2e/ -v           # End-to-end tests

# Generate coverage report
pytest --cov=src --cov-report=html
```

---

## 🛠 Troubleshooting

### Common Issues

| Issue | Solution |
|-------|----------|
| `Pinecone API 403` | Verify API key and environment variables |
| `CUDA out of memory` | Reduce batch size or use CPU mode |
| `Model download failed` | Check HuggingFace token validity |
| `Index not found` | Run `python store_index.py` first |

### Debug Mode

```bash
# Enable verbose logging
export LOG_LEVEL=DEBUG
python app.py

# Access detailed logs
tail -f logs/app.log
```

---

## 🤝 Contributing

We welcome contributions from the community!

1. **Fork** the repository
2. Create a **feature branch** (`git checkout -b feature/amazing-feature`)
3. **Commit** your changes (`git commit -m 'Add amazing feature'`)
4. **Push** to the branch (`git push origin feature/amazing-feature`)
5. Open a **Pull Request**

### Development Guidelines

- Follow [PEP 8](https://peps.python.org/pep-0008/) style guide
- Use [Black](https://github.com/psf/black) for code formatting
- Write tests for new features (minimum 80% coverage)
- Update documentation for API changes

---

## 📄 License

This project is licensed under the **Apache License 2.0** — see the [LICENSE](LICENSE) file for details.

---

## 🙏 Acknowledgments

- [LangChain](https://github.com/langchain-ai/langchain) — LLM orchestration framework
- [Pinecone](https://www.pinecone.io/) — Vector database platform
- [Hugging Face](https://huggingface.co/) — Open-source model hub
- [Llama 2](https://ai.meta.com/llama/) — Meta's open-weights LLM

---

<div align="center">

**Built with ❤️ for the AI community**

[⭐ Star this repo](https://github.com/your-username/NeuroQuery-AI) | [🐛 Report Bug](https://github.com/your-username/NeuroQuery-AI/issues) | [💡 Request Feature](https://github.com/your-username/NeuroQuery-AI/issues)

</div>
