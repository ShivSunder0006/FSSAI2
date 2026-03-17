# 🔍 FSSAI Food Ingredient Compliance Checker

An end-to-end AI system that accepts food package images, extracts ingredient text via OCR, normalizes ingredients, and validates each against official FSSAI regulations using a RAG pipeline to generate citation-backed compliance reports.

---

## 🏗️ Architecture

```mermaid
graph TD;
    User[User / Streamlit UI] -->|Upload Image| Preprocessing[Image Preprocessing (OpenCV)]
    
    subgraph Computer Vision Phase
        Preprocessing -->|CLAHE & Denoise| OCR[EasyOCR + Tesseract Fallback]
        OCR -->|Raw Text| Normalizer[Ingredient Normalizer]
    end
    
    subgraph Regulatory Knowledge Base (Vector Store)
        PDFs[FSSAI Regulatory PDFs] -->|Chunking| Embedder[sentence-transformers]
        Embedder --> FAISS[(FAISS Vector DB)]
    end
    
    subgraph RAG & Reasoning
        Normalizer -->|Structured List| Retriever[FAISS Similarity Search]
        FAISS <-->|Retrieve Top-k| Retriever
        Retriever -->|Context + Query| LLM{Gemini 1.5 Reasoner}
    end
    
    LLM -->|JSON Report| UI_Report[Streamlit Compliance Dashboard]
```

---

## 🛠️ Technology Stack

| Component | Choice | Justification |
|-----------|--------|---------------|
| **OCR** | **EasyOCR** & **Tesseract** | EasyOCR provides state-of-the-art accuracy on varied fonts found on packaging. Tesseract acts as a robust fallback. |
| **Image Vision** | **OpenCV** | Used for Non-Local Means Denoising and CLAHE contrast enhancement, maximizing OCR legibility. |
| **Embedding** | `all-MiniLM-L6-v2` | Fast, compact (384-dim), runs purely locally without API costs, highly accurate for dense text. |
| **Vector DB** | **FAISS** | Facebook AI Similarity Search provides zero-latency similarity queries on CPU. Supports easy disk-caching. |
| **LLM Reasoning** | **Google Gemini** | Exceptionally fast, massive context window (1M+ tokens), deterministic structured JSON output. |
| **Interface** | **Streamlit** | Rapid creation of premium UI data dashboards. |

---

## ⚡ RAG Pipeline Detail

1. **Ingestion**: The `builder.py` script parses FSSAI `.pdf` compendiums, intelligently chunks text (600 tokens/100 overlap) and caches embeddings in FAISS.
2. **Retrieval**: For *each* normalized ingredient (e.g., `disodium guanylate`), a semantic query is fired to the local FAISS index.
3. **Generation**: The top 3 most relevant textual snippets, along with their source page & chapter, are sent to the Gemini LLM. The LLM acts purely as a structured reasoning engine, evaluating if the snippet text permits or prohibits the ingredient.

---

## 💰 Cost Estimation (100 Images)

100 images roughly implies:
- 100 images * 15 ingredients/image = **1,500 compliance checks**.
- Context passing: ~1,000 tokens per prompt = **1,500,000 input tokens**
- Generation: ~100 tokens per response = **150,000 output tokens**

Assuming Gemini 1.5 Flash (as defined in `config.py`):
- Input: `$0.075 / 1 million tokens` -> `$0.11`
- Output: `$0.30 / 1 million tokens` -> `$0.045`

**Total expected LLM API Cost for 100 processed images: ~$0.15**
*(Note: OpenCV, EasyOCR, and FAISS are 100% free and run locally, keeping costs infinitesimally small).*

---

## 📊 Evaluation Strategy

To properly measure system robustness before deployment:

1. **Accuracy (Ground Truth Comparison)**
   - Compile a dataset of 200 real food labels with human-verified compliance reports.
   - Run pipeline, comparing output statuses (`PERMITTED`, `RESTRICTED`, `PROHIBITED`).
   - *Metrics:* Precision, Recall, and F1-Score for the `NON-COMPLIANT` class.
   
2. **OCR / Normalization Quality**
   - Measure string matching algorithms (e.g. Levenshtein distance) between `normalizer.py` output and human-annotated ingredient lists.

3. **Latency Benchmarking**
   - Ensure the e2e pipeline operates under the Service Level Objective (Target < 60s per image). The Streamlit app natively tracks: `t_ocr`, `t_norm`, `t_rag_llm`.

---

## 🚀 Setup & Execution

### 1. Requirements
Install via conda:
```bash
conda create -n fssai python=3.10 -y
conda activate fssai
pip install -r requirements.txt
```

### 2. Prepare Knowledge Base
Run the builder to fetch simulated FSSAI PDFs and generate the FAISS Vector Database:
```bash
python download_fssai_docs.py
python knowledge_base/builder.py
```

### 3. Launch UI
```bash
export GEMINI_API_KEY="your_api_key_here"
streamlit run app.py
```
