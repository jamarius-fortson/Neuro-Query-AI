"""
NeuroQuery AI - Advanced Vector Indexing System
Features: Batch processing, progress monitoring, document deduplication, and error recovery.
"""
import os
import time
import logging
from typing import List, Optional
from pathlib import Path

from dotenv import load_dotenv
from langchain_pinecone import Pinecone, ServerlessSpec
from langchain_pinecone import PineconeVectorStore

from src.config import config
from src.helper import (
    DocumentProcessor, 
    download_hugging_face_embeddings,
    filter_duplicate_documents
)

# Configure logging
logging.basicConfig(
    level=getattr(logging, config.logging.level),
    format=config.logging.format
)
logger = logging.getLogger(__name__)


class IndexManager:
    """Manages vector index lifecycle with advanced features."""
    
    def __init__(self):
        self.pc = Pinecone(api_key=config.pinecone.api_key)
        self.index_name = config.pinecone.index_name
        self.dimension = config.pinecone.vector_dimension
        self.embeddings = None
        self.namespace = config.pinecone.namespace
    
    def create_index(self) -> bool:
        """Create Pinecone index if it doesn't exist."""
        try:
            existing_indexes = self.pc.list_indexes().names()
            
            if self.index_name in existing_indexes:
                logger.info(f"Index '{self.index_name}' already exists")
                return True
            
            logger.info(f"Creating index: {self.index_name}")
            logger.info(f"  Dimension: {self.dimension}")
            logger.info(f"  Metric: {config.pinecone.similarity_metric}")
            logger.info(f"  Cloud: {config.pinecone.cloud_provider}")
            logger.info(f"  Region: {config.pinecone.region}")
            
            self.pc.create_index(
                name=self.index_name,
                dimension=self.dimension,
                metric=config.pinecone.similarity_metric,
                spec=ServerlessSpec(
                    cloud=config.pinecone.cloud_provider,
                    region=config.pinecone.region
                )
            )
            
            # Wait for index to be ready
            logger.info("Waiting for index to be ready...")
            while not self.pc.describe_index(self.index_name).status['ready']:
                time.sleep(2)
            
            logger.info(f"✓ Index '{self.index_name}' created successfully")
            return True
            
        except Exception as e:
            logger.error(f"Failed to create index: {e}")
            raise
    
    def load_embeddings(self):
        """Load embedding model."""
        logger.info(f"Loading embedding model: {config.model.embedding_model}")
        self.embeddings = download_hugging_face_embeddings()
        logger.info("✓ Embedding model loaded")
    
    def ingest_documents(self, documents: List, batch_size: int = 32) -> dict:
        """
        Ingest documents into vector store with batch processing.
        
        Args:
            documents: List of LangChain Document objects
            batch_size: Number of documents to process per batch
            
        Returns:
            Dictionary with ingestion statistics
        """
        if not documents:
            logger.warning("No documents to ingest")
            return {"ingested": 0, "failed": 0}
        
        logger.info(f"Ingesting {len(documents)} documents in batches of {batch_size}")
        
        stats = {"ingested": 0, "failed": 0, "batches": 0}
        total_batches = (len(documents) + batch_size - 1) // batch_size
        
        for i in range(0, len(documents), batch_size):
            batch_num = (i // batch_size) + 1
            batch = documents[i:i + batch_size]
            
            try:
                logger.info(f"Processing batch {batch_num}/{total_batches} ({len(batch)} documents)")
                
                vectorstore = PineconeVectorStore.from_documents(
                    documents=batch,
                    index_name=self.index_name,
                    embedding=self.embeddings,
                    namespace=self.namespace
                )
                
                stats["ingested"] += len(batch)
                stats["batches"] += 1
                
                logger.info(f"✓ Batch {batch_num} completed")
                
            except Exception as e:
                logger.error(f"✗ Batch {batch_num} failed: {e}")
                stats["failed"] += len(batch)
        
        return stats
    
    def get_index_stats(self) -> dict:
        """Get statistics about the current index."""
        try:
            index = self.pc.Index(self.index_name)
            stats = index.describe_index_stats()
            return stats
        except Exception as e:
            logger.error(f"Failed to get index stats: {e}")
            return {}
    
    def delete_index(self):
        """Delete the current index."""
        try:
            if self.index_name in self.pc.list_indexes().names():
                logger.warning(f"Deleting index: {self.index_name}")
                self.pc.delete_index(self.index_name)
                logger.info(f"✓ Index '{self.index_name}' deleted")
            else:
                logger.info(f"Index '{self.index_name}' does not exist")
        except Exception as e:
            logger.error(f"Failed to delete index: {e}")
            raise


def main():
    """Main execution pipeline."""
    logger.info("=" * 60)
    logger.info("NeuroQuery AI - Vector Indexing Pipeline")
    logger.info("=" * 60)
    
    start_time = time.time()
    
    # Initialize index manager
    manager = IndexManager()
    
    # Step 1: Create or verify index
    logger.info("\n[1/5] Index Initialization")
    manager.create_index()
    
    # Step 2: Load embeddings
    logger.info("\n[2/5] Embedding Model Loading")
    manager.load_embeddings()
    
    # Step 3: Process documents
    logger.info("\n[3/5] Document Processing")
    data_path = str(config.data_dir)
    
    if not os.path.exists(data_path):
        logger.warning(f"Data directory '{data_path}' not found. Creating it.")
        config.data_dir.mkdir(parents=True, exist_ok=True)
        logger.warning("Please add your PDF/TXT/DOCX files to the data/ directory and run this again.")
        return
    
    processor = DocumentProcessor()
    all_chunks = processor.process(data_path)
    
    if not all_chunks:
        logger.warning("No documents found in data directory")
        return
    
    processing_stats = processor.get_stats()
    logger.info(f"  Documents loaded: {processing_stats['documents_loaded']}")
    logger.info(f"  Chunks created: {processing_stats['chunks_created']}")
    logger.info(f"  Processing time: {processing_stats['processing_time']:.2f}s")
    
    # Step 4: Deduplicate
    logger.info("\n[4/5] Document Deduplication")
    unique_chunks = filter_duplicate_documents(all_chunks)
    duplicates_removed = len(all_chunks) - len(unique_chunks)
    logger.info(f"  Duplicates removed: {duplicates_removed}")
    logger.info(f"  Unique chunks: {len(unique_chunks)}")
    
    # Step 5: Ingest into vector store
    logger.info("\n[5/5] Vector Store Ingestion")
    ingestion_stats = manager.ingest_documents(unique_chunks, batch_size=32)
    
    # Final summary
    elapsed = time.time() - start_time
    
    logger.info("\n" + "=" * 60)
    logger.info("INGESTION COMPLETE")
    logger.info("=" * 60)
    logger.info(f"  Total time: {elapsed:.2f}s")
    logger.info(f"  Documents processed: {processing_stats['documents_loaded']}")
    logger.info(f"  Chunks ingested: {ingestion_stats['ingested']}")
    logger.info(f"  Failed chunks: {ingestion_stats['failed']}")
    logger.info(f"  Index: {manager.index_name}")
    logger.info(f"  Namespace: {manager.namespace}")
    logger.info("=" * 60)
    
    # Show index stats
    try:
        index_stats = manager.get_index_stats()
        logger.info(f"\nIndex Statistics:")
        logger.info(f"  {index_stats}")
    except Exception:
        pass


if __name__ == '__main__':
    try:
        main()
    except KeyboardInterrupt:
        logger.warning("\n\nIndexing interrupted by user")
    except Exception as e:
        logger.error(f"\n\nIndexing failed with error: {e}", exc_info=True)
        raise
