import json
from PIL import Image
from typing import Dict, Any

from google import genai
from google.genai import types

import sys
from pathlib import Path
sys.path.append(str(Path(__file__).resolve().parent.parent))
import config

def extract_ingredients_vlm(image_path: str) -> Dict[str, Any]:
    """
    Uses Gemini Vision to read the package and extract the raw ingredients string 
    AND a normalized JSON list of ingredients, bypassing classic OCR and Regex logic.
    """
    if not config.GEMINI_API_KEY:
        return {"error": "Gemini API key missing."}
        
    try:
        client = genai.Client(api_key=config.GEMINI_API_KEY)
        img = Image.open(image_path)
        
        prompt = """
        You are an expert FSSAI regulatory assistant. Analyze this food package image. 
        Carefully locate the exact "Ingredients" or "Ingredients list". Be sure not to confuse it with Allergen info, proprietary food info, or nutritional facts.
        
        Task:
        1. Extract the raw exact text of the ingredients list exactly as written (including typos if present). Include commas/parentheses exactly as they appear.
        2. Break the ingredients down into a clean, normalized JSON list of individual strings, properly splitting them by commas or logical separation.
        
        Return ONLY a JSON response in this exact format (no markdown block formatting, just the raw JSON):
        {
            "raw_text": "the exact raw ingredients string",
            "ingredients_list": ["ingredient 1", "ingredient 2", "ingredient 3"]
        }
        """
        
        response = client.models.generate_content(
            model=config.GEMINI_MODEL,
            contents=[prompt, img],
            config=types.GenerateContentConfig(temperature=0.0)
        )
        
        text = response.text.strip()
        if text.startswith("```json"): text = text[7:]
        elif text.startswith("```"): text = text[3:]
        if text.endswith("```"): text = text[:-3]
        
        return json.loads(text.strip())
        
    except Exception as e:
        print(f"VLM Extraction failed: {e}")
        return {"error": str(e)}
