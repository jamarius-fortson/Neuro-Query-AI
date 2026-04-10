"""
NeuroQuery AI - Enterprise-Grade RAG Platform
Production-ready Flask application with multi-LLM support, streaming, and advanced features.
"""
import os
import logging
import time
from datetime import datetime
from functools import wraps
from typing import Dict, Any, Optional

from flask import (
    Flask, render_template, request, jsonify, 
    Response, stream_with_context, g
)
from langchain.chains import RetrievalQA
from langchain_core.prompts import PromptTemplate
from langchain_pinecone import PineconeVectorStore
from langchain_huggingface.embeddings import HuggingFaceEmbeddings

from src.config import config
from src.prompt import prompt_template
from src.helper import download_hugging_face_embeddings

# ==========================================
# Application Initialization
# ==========================================

def create_app(config_obj=None) -> Flask:
    """Application factory pattern for Flask app creation."""
    app = Flask(
        __name__,
        template_folder='../templates',
        static_folder='../static'
    )
    
    # Load configuration
    app.config['SECRET_KEY'] = config.server.secret_key
    app.config['DEBUG'] = config.server.debug
    
    # Setup logging
    logging.basicConfig(
        level=getattr(logging, config.logging.level),
        format=config.logging.format
    )
    
    return app


app = create_app()
logger = logging.getLogger(__name__)

# ==========================================
# Global Resources (Initialized Once)
# ==========================================

class ResourceManager:
    """Manages singleton resources like embeddings and vector stores."""
    
    def __init__(self):
        self._embeddings = None
        self._vectorstore = None
        self._llm = None
        self._qa_chain = None
        self._initialized = False
    
    def initialize(self):
        """Initialize all resources."""
        if self._initialized:
            return
        
        logger.info("Initializing NeuroQuery AI resources...")
        
        try:
            # Load embeddings
            logger.info(f"Loading embedding model: {config.model.embedding_model}")
            self._embeddings = download_hugging_face_embeddings()
            
            # Connect to vector store
            logger.info(f"Connecting to Pinecone index: {config.pinecone.index_name}")
            self._vectorstore = PineconeVectorStore.from_existing_index(
                index_name=config.pinecone.index_name,
                embedding=self._embeddings
            )
            
            # Initialize LLM
            self._initialize_llm()
            
            # Build QA chain
            self._build_qa_chain()
            
            self._initialized = True
            logger.info("All resources initialized successfully")
            
        except Exception as e:
            logger.error(f"Failed to initialize resources: {e}")
            raise
    
    def _initialize_llm(self):
        """Initialize the language model based on configuration."""
        model_type = config.model.llm_model.lower()
        
        if model_type in ['llama-2-7b-chat', 'llama-2-13b-chat', 'mistral-7b', 'llama-3-8b']:
            # Local model using ctransformers
            from langchain_community.llms import CTransformers
            
            model_path = config.model_dir / f"{model_type}.gguf"
            
            self._llm = CTransformers(
                model=str(model_path),
                model_type=config.model.model_type,
                config={
                    'max_new_tokens': config.model.max_new_tokens,
                    'repetition_penalty': config.model.repetition_penalty,
                    'temperature': config.model.temperature
                }
            )
            logger.info(f"Loaded local model: {model_type}")
            
        elif model_type in ['gpt-4', 'gpt-3.5-turbo']:
            # OpenAI model
            from langchain_openai import ChatOpenAI
            
            self._llm = ChatOpenAI(
                model=model_type,
                temperature=config.model.temperature,
                api_key=config.openai_api_key
            )
            logger.info(f"Loaded OpenAI model: {model_type}")
            
        elif model_type in ['claude-3-sonnet', 'claude-3-opus']:
            # Anthropic model
            from langchain_anthropic import ChatAnthropic
            
            self._llm = ChatAnthropic(
                model=model_type,
                temperature=config.model.temperature,
                api_key=config.anthropic_api_key
            )
            logger.info(f"Loaded Anthropic model: {model_type}")
        
        else:
            raise ValueError(f"Unsupported model: {model_type}")
    
    def _build_qa_chain(self):
        """Build the Retrieval QA chain."""
        prompt = PromptTemplate(
            template=prompt_template, 
            input_variables=["context", "question"]
        )
        
        chain_type_kwargs = {"prompt": prompt}
        
        self._qa_chain = RetrievalQA.from_chain_type(
            llm=self._llm,
            chain_type="stuff",
            retriever=self._vectorstore.as_retriever(
                search_type="similarity",
                search_kwargs={"k": config.pinecone.top_k}
            ),
            chain_type_kwargs=chain_type_kwargs,
            return_source_documents=True
        )
    
    @property
    def qa_chain(self):
        if not self._initialized:
            self.initialize()
        return self._qa_chain
    
    @property
    def vectorstore(self):
        if not self._initialized:
            self.initialize()
        return self._vectorstore


# Global resource manager
resources = ResourceManager()

# ==========================================
# Middleware & Utilities
# ==========================================

@app.before_request
def before_request():
    """Execute before each request."""
    g.start_time = time.time()
    logger.info(f"Request: {request.method} {request.path}")


@app.after_request
def after_request(response):
    """Execute after each request."""
    if hasattr(g, 'start_time'):
        elapsed = time.time() - g.start_time
        response.headers['X-Response-Time'] = f"{elapsed:.3f}s"
        logger.info(f"Response: {response.status_code} ({elapsed:.3f}s)")
    return response


def require_api_key(f):
    """Decorator to require API key authentication."""
    @wraps(f)
    def decorated_function(*args, **kwargs):
        api_key = request.headers.get('X-API-Key')
        if not api_key or api_key != os.getenv('API_SECRET_KEY'):
            return jsonify({"error": "Unauthorized"}), 401
        return f(*args, **kwargs)
    return decorated_function


def format_response(answer: str, source_docs=None, latency: float = 0) -> Dict[str, Any]:
    """Format response with metadata and sources."""
    response = {
        "answer": answer,
        "timestamp": datetime.utcnow().isoformat(),
        "metadata": {
            "latency_ms": round(latency * 1000, 2),
            "model": config.model.llm_model,
            "index": config.pinecone.index_name
        }
    }
    
    if source_docs:
        response["sources"] = [
            {
                "content": doc.page_content[:200] + "...",
                "metadata": doc.metadata
            }
            for doc in source_docs
        ]
    
    return response


# ==========================================
# Web Routes
# ==========================================

@app.route('/')
def index():
    """Serve the main chat interface."""
    return render_template('chat.html')


@app.route('/health', methods=['GET'])
def health_check():
    """Health check endpoint."""
    try:
        # Test vector DB connection
        resources.vectorstore
        db_status = "connected"
    except Exception:
        db_status = "disconnected"
    
    return jsonify({
        "status": "healthy" if db_status == "connected" else "degraded",
        "timestamp": datetime.utcnow().isoformat(),
        "vector_db": db_status,
        "llm_model": config.model.llm_model,
        "embedding_model": config.model.embedding_model,
        "version": "1.0.0"
    })


@app.route('/api/query', methods=['POST'])
def query():
    """
    Main query endpoint.
    Expects JSON: {"query": "your question", "top_k": 5}
    """
    try:
        # Initialize resources if needed
        resources.initialize()
        
        data = request.get_json()
        if not data or 'query' not in data:
            return jsonify({"error": "Missing 'query' field"}), 400
        
        user_query = data['query']
        top_k = data.get('top_k', config.pinecone.top_k)
        
        logger.info(f"Processing query: {user_query[:100]}...")
        
        # Execute query
        start_time = time.time()
        result = resources.qa_chain.invoke({"query": user_query})
        latency = time.time() - start_time
        
        # Format response
        response = format_response(
            answer=result.get('result', ''),
            source_docs=result.get('source_documents', []),
            latency=latency
        )
        
        return jsonify(response)
        
    except Exception as e:
        logger.error(f"Query error: {e}", exc_info=True)
        return jsonify({
            "error": "Internal server error",
            "message": str(e)
        }), 500


@app.route('/api/query/stream', methods=['POST'])
def query_stream():
    """
    Streaming query endpoint with Server-Sent Events.
    """
    try:
        resources.initialize()
        
        data = request.get_json()
        if not data or 'query' not in data:
            return jsonify({"error": "Missing 'query' field"}), 400
        
        user_query = data['query']
        
        def generate():
            try:
                start_time = time.time()
                result = resources.qa_chain.invoke({"query": user_query})
                latency = time.time() - start_time
                
                # Send complete response
                response_data = {
                    "type": "complete",
                    "answer": result.get('result', ''),
                    "latency_ms": round(latency * 1000, 2)
                }
                yield f"data: {response_data}\n\n"
                
            except Exception as e:
                error_data = {
                    "type": "error",
                    "message": str(e)
                }
                yield f"data: {error_data}\n\n"
        
        return Response(
            stream_with_context(generate()),
            content_type='text/event-stream',
            headers={
                'Cache-Control': 'no-cache',
                'X-Accel-Buffering': 'no'
            }
        )
        
    except Exception as e:
        logger.error(f"Streaming query error: {e}", exc_info=True)
        return jsonify({"error": str(e)}), 500


@app.route('/api/stats', methods=['GET'])
def stats():
    """Get application statistics."""
    try:
        resources.initialize()
        
        index_stats = resources.vectorstore.index.describe_index_stats()
        
        return jsonify({
            "index_name": config.pinecone.index_name,
            "index_stats": index_stats,
            "model_config": {
                "llm": config.model.llm_model,
                "embedding": config.model.embedding_model,
                "chunk_size": config.model.chunk_size,
                "chunk_overlap": config.model.chunk_overlap
            }
        })
    except Exception as e:
        return jsonify({"error": str(e)}), 500


# ==========================================
# Error Handlers
# ==========================================

@app.errorhandler(404)
def not_found(error):
    return jsonify({"error": "Endpoint not found"}), 404


@app.errorhandler(500)
def internal_error(error):
    return jsonify({"error": "Internal server error"}), 500


# ==========================================
# Main Entry Point
# ==========================================

if __name__ == '__main__':
    logger.info(f"Starting NeuroQuery AI on {config.server.host}:{config.server.port}")
    logger.info(f"LLM Model: {config.model.llm_model}")
    logger.info(f"Embedding: {config.model.embedding_model}")
    
    app.run(
        host=config.server.host,
        port=config.server.port,
        debug=config.server.debug
    )
