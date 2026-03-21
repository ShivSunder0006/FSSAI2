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
from pipeline.fopl import analyze_fopl
import config

def process_food_label_image(image_path: str) -> Dict[str, Any]:
    """
    Main orchestrator function for the end-to-end FSSAI compliance pipeline.
    """
    start_time = time.time()
    metrics = {"api_calls": 0}
    
    print(f"\n--- Starting FSSAI Compliance Check pipeline for: {Path(image_path).name} ---")
    
    # 1-3. Direct VLM Extraction (Bypassing OpenCV Cropping/EasyOCR)
    t0 = time.time()
    print("[1/6 to 3/6] Running Direct VLM Extraction & Normalization via Gemini...")
    try:
        from pipeline.vlm_extractor import extract_ingredients_vlm
        vlm_data = extract_ingredients_vlm(image_path)
        metrics["api_calls"] += 1
    except Exception as e:
        vlm_data = {"error": str(e)}
        print(f"  [!] VLM module failed: {e}")
    
    if "error" not in vlm_data and getattr(config, 'GEMINI_API_KEY', None):
        raw_text = vlm_data.get("raw_text", "")
        vlm_ingredients = vlm_data.get("ingredients_list", [])
        print(f"  VLM successfully extracted {len(vlm_ingredients)} ingredients.")
        
        # Apply local synonyms
        ingredients = []
        for item in vlm_ingredients:
            resolved = normalize_ingredients(item) # re-use single-item normalization logic
            if resolved and resolved[0] not in ingredients:
                ingredients.append(resolved[0])
            elif not resolved and item not in ingredients:
                ingredients.append(item)
                
        metrics['t_preprocess'] = 0
        metrics['t_ocr'] = 0
        metrics['t_norm'] = round(time.time() - t0, 2)
    else:
        print("  [!] VLM Extraction skipped or failed. Falling back to OpenCV/EasyOCR pipeline...")
        # 1. Image Preprocessing
        t1 = time.time()
        print("[1/6] Preprocessing image...")
        processed_image = process_pipeline(image_path)
        if processed_image is None:
            return {"error": "Failed to process image. Ensure the path is correct."}
        metrics['t_preprocess'] = round(time.time() - t1, 2)
            
        # 2. OCR Extraction
        t1 = time.time()
        print("[2/6] Running OCR extraction...")
        raw_text = extract_ingredients_text(processed_image)
        if not raw_text or len(raw_text.strip()) < 5:
            return {"error": "Failed to extract legible text from image. Try better lighting."}
        print(f"  Extracted {len(raw_text)} chars.")
        metrics['t_ocr'] = round(time.time() - t1, 2)
            
        # 3. Ingredient Normalization
        t1 = time.time()
        print("[3/6] Normalizing ingredients...")
        ingredients = normalize_ingredients(raw_text)
        if not ingredients:
            return {
                "error": "No recognizable ingredients found in the text.",
                "raw_text": raw_text
            }
        print(f"  Found {len(ingredients)} distinct ingredients.")
        metrics['t_norm'] = round(time.time() - t1, 2)

    # 4. FOPL HFSS Analysis via VLM
    t0 = time.time()
    print("[4/6] Running Front-of-Pack Labeling (FOPL) Analysis via Gemini...")
    fopl_results = analyze_fopl(image_path)
    metrics["api_calls"] += 1
    metrics['t_fopl'] = round(time.time() - t0, 2)

    # 5 & 6. RAG Retrieval and LLM Compliance Checking
    t0 = time.time()
    print(f"[5/6 & 6/6] Gathering context for {len(ingredients)} ingredients and analyzing (using ONE Gemini API call)...")
    
    # Retrieve all chunks combined and deduplicated
    all_chunks = get_regulations_for_all(ingredients)
    print(f"  -> Retrieved {len(all_chunks)} relevant regulation excerpts from FAISS vector store.")
    
    # Analyze complete ingredient text using Gemini LLM
    compliance = analyze_full_compliance(raw_text, all_chunks)
    metrics["api_calls"] += 1
    
    # Extract the detailed tabular assessment
    results = [{
        "ingredient": raw_text,
        "status": compliance.get("status", "UNKNOWN"),
        "prohibited_ingredient": compliance.get("prohibited_ingredient", "None"),
        "reason": compliance.get("reason", "Failed to parse compliance report.")
    }]
        
    metrics['t_rag_llm'] = round(time.time() - t0, 2)
    metrics['t_total'] = round(time.time() - start_time, 2)
    
    print(f"--- Pipeline complete in {metrics['t_total']}s ---")
    
    # Final structured report
    return {
        "status": compliance.get("overall_status", results[0]["status"]),
        "raw_text": raw_text,
        "ingredients": results,
        "fopl": fopl_results,
        "metrics": metrics
    }

