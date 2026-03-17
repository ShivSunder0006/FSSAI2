import time
import os
from typing import Dict, Any, List
from pathlib import Path

import sys
sys.path.append(str(Path(__file__).resolve().parent.parent))

from pipeline.image_processing import process_pipeline
from pipeline.ocr_engine import extract_ingredients_text
from pipeline.normalizer import normalize_ingredients
from pipeline.retrieval import get_regulations_for_all
from pipeline.compliance import analyze_full_compliance

def process_food_label_image(image_path: str) -> Dict[str, Any]:
    """
    Main orchestrator function for the end-to-end FSSAI compliance pipeline.
    """
    start_time = time.time()
    metrics = {}
    
    print(f"\n--- Starting FSSAI Compliance Check pipeline for: {Path(image_path).name} ---")
    
    # 1. Image Preprocessing
    t0 = time.time()
    print("[1/5] Preprocessing image...")
    processed_image = process_pipeline(image_path)
    if processed_image is None:
        return {"error": "Failed to process image. Ensure the path is correct."}
    metrics['t_preprocess'] = round(time.time() - t0, 2)
        
    # 2. OCR Extraction
    t0 = time.time()
    print("[2/5] Running OCR extraction...")
    raw_text = extract_ingredients_text(processed_image)
    if not raw_text or len(raw_text.strip()) < 5:
        return {"error": "Failed to extract legible text from image. Try better lighting."}
    print(f"  Extracted {len(raw_text)} chars.")
    metrics['t_ocr'] = round(time.time() - t0, 2)
        
    # 3. Ingredient Normalization
    t0 = time.time()
    print("[3/5] Normalizing ingredients...")
    ingredients = normalize_ingredients(raw_text)
    if not ingredients:
        return {
            "error": "No recognizable ingredients found in the text.",
            "raw_text": raw_text
        }
    print(f"  Found {len(ingredients)} distinct ingredients.")
    metrics['t_norm'] = round(time.time() - t0, 2)

    # 4 & 5. RAG Retrieval and LLM Compliance Checking
    t0 = time.time()
    print(f"[4/5 & 5/5] Gathering context for {len(ingredients)} ingredients and analyzing (using ONE Gemini API call)...")
    
    # Retrieve all chunks combined and deduplicated
    all_chunks = get_regulations_for_all(ingredients)
    print(f"  -> Retrieved {len(all_chunks)} relevant regulation excerpts from FAISS vector store.")
    
    # Analyze complete ingredient text using Gemini LLM
    compliance = analyze_full_compliance(raw_text, all_chunks)
    
    # Results is now a list with just one item matching the tabular format
    results = [{
        "ingredient": compliance.get("ingredient_text", raw_text),
        "status": compliance.get("status", "UNKNOWN"),
        "prohibited_ingredient": compliance.get("prohibited_ingredient", "None"),
        "reason": compliance.get("reason", "No reason provided.")
    }]
        
    metrics['t_rag_llm'] = round(time.time() - t0, 2)
    metrics['t_total'] = round(time.time() - start_time, 2)
    
    print(f"--- Pipeline complete in {metrics['t_total']}s ---")
    
    # Final structured report
    return {
        "status": results[0]["status"],
        "raw_text": raw_text,
        "ingredients": results,
        "metrics": metrics
    }

