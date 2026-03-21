import json
from google import genai
from google.genai import types
from PIL import Image
import sys
from pathlib import Path

sys.path.append(str(Path(__file__).resolve().parent.parent))
import config

def analyze_fopl(image_path: str) -> dict:
    """
    Analyzes the image for Front-of-Pack Labeling (FOPL) using Gemini.
    Specifically looks for HFSS (High Fat, Sugar, Salt) markers according to FSSAI guidelines.
    """
    if not config.GEMINI_API_KEY:
        return {"error": "Gemini API key not found. FOPL analysis skipped."}
        
    try:
        client = genai.Client(api_key=config.GEMINI_API_KEY)
        img = Image.open(image_path)
        
        prompt = """
        You are an expert FSSAI regulatory compliance assistant.
        Analyze this food package image, specifically looking for the Nutritional Information panel and the Ingredients list.
        Evaluate if the product triggers Front-of-Pack Labeling (FOPL) warnings for being High in Fat, Salt, or Sugar (HFSS).
        
        General FSSAI limits per 100g (Solid Food): 
        - Total Sugar > 10g
        - Sodium > 400mg
        - Saturated Fat > 4g
        
        Extract the per 100g values for Sugar, Sodium, and Saturated Fat if visible in the nutritional table. 
        If the table is not fully visible, infer conceptually from the ingredient list (e.g. if sugar/salt/oil is the primary ingredient).
        
        Return ONLY a JSON response in this exact format, with NO markdown block formatting:
        {
          "is_hfss": true or false,
          "high_sugar": true or false,
          "high_salt": true or false,
          "high_fat": true or false,
          "sugar_value": "extracted value or 'Unknown'",
          "sodium_value": "extracted value or 'Unknown'",
          "fat_value": "extracted value or 'Unknown'",
          "explanation": "Brief reasoning explaining why the product triggers HFSS warnings or why it does not."
        }
        """
        
        response = client.models.generate_content(
            model=config.GEMINI_MODEL,
            contents=[prompt, img], 
            config=types.GenerateContentConfig(temperature=0.1)
        )
        
        # Clean response string of possible markdown code blocks
        text = response.text.strip()
        if text.startswith("```json"): text = text[7:]
        elif text.startswith("```"): text = text[3:]
        if text.endswith("```"): text = text[:-3]
        
        return json.loads(text.strip())
        
    except Exception as e:
        print(f"FOPL Analysis failed: {e}")
        return {"error": f"FOPL Analysis Failed: {str(e)}"}
