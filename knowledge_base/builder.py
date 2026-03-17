import os
import sys
import pickle
from pathlib import Path
from langchain_community.document_loaders import PyPDFLoader
from langchain_text_splitters import RecursiveCharacterTextSplitter
from langchain_huggingface import HuggingFaceEmbeddings
from langchain_community.vectorstores import FAISS

# Add project root to sys path to import config
sys.path.append(str(Path(__file__).resolve().parent.parent))
import config

def build_knowledge_base():
    """Reads FSSAI PDFs, chunks text, creates embeddings, and saves to FAISS index."""
    
    print(f"Building FSSAI Knowledge Base...")
    
    docs_dir = config.KNOWLEDGE_BASE_DIR
    pdf_files = list(docs_dir.glob("*.pdf"))
    
    if not pdf_files:
        print(f"Error: No PDF files found in {docs_dir}")
        print("Please run python download_fssai_docs.py first.")
        return False
        
    print(f"Found {len(pdf_files)} PDF documents.")
    
    # 1. Load documents
    documents = []
    for pdf_path in pdf_files:
        print(f"Loading {pdf_path.name}...")
        try:
            loader = PyPDFLoader(str(pdf_path))
            docs = loader.load()
            
            # Enrich metadata
            for i, doc in enumerate(docs):
                doc.metadata["source_name"] = pdf_path.name
                doc.metadata["page"] = i + 1
            
            documents.extend(docs)
        except Exception as e:
            print(f"Warning: Failed to load {pdf_path.name}: {e}")
            
    if not documents:
        print("Error: Could not extract text from any PDFs.")
        return False
        
    print(f"Extracted {len(documents)} total pages.")
    
    # 2. Split text into chunks
    print(f"Splitting text (chunk size: {config.CHUNK_SIZE}, overlap: {config.CHUNK_OVERLAP})...")
    text_splitter = RecursiveCharacterTextSplitter(
        chunk_size=config.CHUNK_SIZE,
        chunk_overlap=config.CHUNK_OVERLAP,
        separators=["\n\n", "\n", " ", ""]
    )
    chunks = text_splitter.split_documents(documents)
    print(f"Generated {len(chunks)} chunks.")
    
    # 3. Create embeddings and build FAISS index
    print(f"Initializing embedding model: {config.EMBEDDING_MODEL}...")
    try:
        embeddings = HuggingFaceEmbeddings(model_name=config.EMBEDDING_MODEL)
    except Exception as e:
        print(f"Error loading embedding model: {e}")
        return False
        
    print("Building FAISS vector index (this may take a few minutes)...")
    try:
        # Build index from chunks
        vector_store = FAISS.from_documents(chunks, embeddings)
        
        # Save to disk
        print(f"Saving index to {config.VECTOR_STORE_DIR}...")
        vector_store.save_local(str(config.VECTOR_STORE_DIR))
        
        # Save metadata separately for easy access (optional, as FAISS saves it too)
        metadata = [{"source": c.metadata.get("source_name", "Unknown"), 
                     "page": c.metadata.get("page", 0)} for c in chunks]
        
        with open(config.METADATA_PATH, 'wb') as f:
            pickle.dump(metadata, f)
            
        print("✅ Knowledge Base successfully built and cached!")
        return True
        
    except Exception as e:
        print(f"Error building vector store: {e}")
        return False

if __name__ == "__main__":
    build_knowledge_base()
