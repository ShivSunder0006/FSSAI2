import os
from pathlib import Path
from dotenv import load_dotenv

# Load environment variables
load_dotenv()

# Project Paths
BASE_DIR = Path(__file__).resolve().parent
KNOWLEDGE_BASE_DIR = BASE_DIR / "knowledge_base" / "fssai_data"
VECTOR_STORE_DIR = BASE_DIR / "vector_store"
TEST_IMAGES_DIR = BASE_DIR / "test_images"

# Ensure directories exist
VECTOR_STORE_DIR.mkdir(parents=True, exist_ok=True)
TEST_IMAGES_DIR.mkdir(parents=True, exist_ok=True)
KNOWLEDGE_BASE_DIR.mkdir(parents=True, exist_ok=True)

# LLM Configuration (using Gemini API as requested)
LLM_PROVIDER = "gemini" 
GEMINI_MODEL = "gemini-2.5-flash" # Fast, cheap, and capable for reasoning

# Retrieve API Key safely
GEMINI_API_KEY = os.environ.get("GEMINI_API_KEY", "")

# RAG & Embedding Configuration
EMBEDDING_MODEL = "sentence-transformers/all-MiniLM-L6-v2"
CHUNK_SIZE = 600
CHUNK_OVERLAP = 100
RETRIEVER_K = 3
SIMILARITY_THRESHOLD = 0.50 # slightly lower threshold since documents are dense regulatory text

# File Paths for Caching
FAISS_INDEX_PATH = VECTOR_STORE_DIR / "faiss_index.bin"
METADATA_PATH = VECTOR_STORE_DIR / "metadata.pkl"

# OCR Configuration
ENABLE_TESSERACT_FALLBACK = True
