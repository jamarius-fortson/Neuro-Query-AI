"""
Enhanced helper module for NeuroQuery AI.
Provides advanced document processing, embedding management, and caching utilities.
"""
import os
import logging
from typing import List, Optional, Dict, Any
from pathlib import Path
from functools import lru_cache
import hashlib

from langchain.document_loaders import DirectoryLoader
from langchain.document_loaders.pdf import PyMuPDFLoader
from langchain.document_loaders import TextLoader, UnstructuredWordDocumentLoader
from langchain_text_splitters import RecursiveCharacterTextSplitter, CharacterTextSplitter
from langchain_huggingface.embeddings import HuggingFaceEmbeddings

from src.config import config

# Configure logging
logger = logging.getLogger(__name__)


class DocumentProcessor:
    """Advanced document processing pipeline with caching and monitoring."""
    
    def __init__(
        self,
        chunk_size: int = None,
        chunk_overlap: int = None,
        use_recursive: bool = True
    ):
        self.chunk_size = chunk_size or config.model.chunk_size
        self.chunk_overlap = chunk_overlap or config.model.chunk_overlap
        self.use_recursive = use_recursive
        self.stats = {
            "documents_loaded": 0,
            "chunks_created": 0,
            "processing_time": 0
        }
    
    def load_documents(self, path: str) -> List:
        """Load documents from directory with multi-format support."""
        logger.info(f"Loading documents from: {path}")
        
        if not os.path.isdir(path):
            logger.error(f"Directory not found: {path}")
            return []
        
        all_documents = []
        
        try:
            # Load PDFs
            pdf_loader = DirectoryLoader(
                path, 
                glob="**/*.pdf", 
                loader_cls=PyMuPDFLoader
            )
            pdf_docs = pdf_loader.load()
            all_documents.extend(pdf_docs)
            logger.info(f"Loaded {len(pdf_docs)} PDF documents")
            
            # Load text files
            try:
                txt_loader = DirectoryLoader(
                    path, 
                    glob="**/*.txt", 
                    loader_cls=TextLoader
                )
                txt_docs = txt_loader.load()
                all_documents.extend(txt_docs)
                logger.info(f"Loaded {len(txt_docs)} text documents")
            except Exception as e:
                logger.warning(f"No text files found or error loading: {e}")
            
            # Load DOCX files
            try:
                docx_loader = DirectoryLoader(
                    path, 
                    glob="**/*.docx", 
                    loader_cls=UnstructuredWordDocumentLoader
                )
                docx_docs = docx_loader.load()
                all_documents.extend(docx_docs)
                logger.info(f"Loaded {len(docx_docs)} DOCX documents")
            except Exception as e:
                logger.warning(f"No DOCX files found or error loading: {e}")
            
            self.stats["documents_loaded"] = len(all_documents)
            logger.info(f"Total documents loaded: {len(all_documents)}")
            
        except Exception as e:
            logger.error(f"Error loading documents: {e}")
            raise
        
        return all_documents
    
    def split_documents(self, documents: List) -> List:
        """Split documents into chunks using configurable strategy."""
        logger.info(f"Splitting {len(documents)} documents into chunks")
        
        if self.use_recursive:
            splitter = RecursiveCharacterTextSplitter(
                chunk_size=self.chunk_size,
                chunk_overlap=self.chunk_overlap,
                length_function=len,
                separators=["\n\n", "\n", ". ", " ", ""]
            )
        else:
            splitter = CharacterTextSplitter(
                chunk_size=self.chunk_size,
                chunk_overlap=self.chunk_overlap
            )
        
        chunks = splitter.split_documents(documents)
        self.stats["chunks_created"] = len(chunks)
        
        logger.info(f"Created {len(chunks)} document chunks")
        return chunks
    
    def process(self, path: str) -> List:
        """Full processing pipeline: load and split."""
        import time
        start_time = time.time()
        
        documents = self.load_documents(path)
        if not documents:
            return []
        
        chunks = self.split_documents(documents)
        
        self.stats["processing_time"] = time.time() - start_time
        logger.info(f"Processing completed in {self.stats['processing_time']:.2f}s")
        
        return chunks
    
    def get_stats(self) -> Dict[str, Any]:
        """Return processing statistics."""
        return self.stats


@lru_cache(maxsize=1)
def download_hugging_face_embeddings(model_name: str = None) -> HuggingFaceEmbeddings:
    """
    Download and cache Hugging Face embeddings with singleton pattern.
    Uses LRU cache to ensure embeddings are loaded only once.
    """
    model = model_name or config.model.embedding_model
    logger.info(f"Loading embedding model: {model}")
    
    try:
        embeddings = HuggingFaceEmbeddings(model_name=model)
        logger.info("Embedding model loaded successfully")
        return embeddings
    except Exception as e:
        logger.error(f"Failed to load embedding model: {e}")
        raise


def compute_document_hash(document) -> str:
    """Compute SHA256 hash of a document for deduplication."""
    content = document.page_content.encode('utf-8')
    return hashlib.sha256(content).hexdigest()


def filter_duplicate_documents(documents: List) -> List:
    """Remove duplicate documents based on content hash."""
    seen_hashes = set()
    unique_docs = []
    
    for doc in documents:
        doc_hash = compute_document_hash(doc)
        if doc_hash not in seen_hashes:
            seen_hashes.add(doc_hash)
            unique_docs.append(doc)
    
    duplicates_removed = len(documents) - len(unique_docs)
    if duplicates_removed > 0:
        logger.info(f"Removed {duplicates_removed} duplicate documents")
    
    return unique_docs


# Legacy compatibility functions
def pdf_loader(path: str, glob_pattern: str = "*.pdf", loader_cls=PyMuPDFLoader) -> Optional[List]:
    """Legacy function for backward compatibility."""
    processor = DocumentProcessor()
    return processor.load_documents(path)


def text_split(data: List) -> List:
    """Legacy function for backward compatibility."""
    processor = DocumentProcessor()
    return processor.split_documents(data)
