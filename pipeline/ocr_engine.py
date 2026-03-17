import os
import easyocr
import pytesseract
from PIL import Image
import numpy as np

# Add project root to path for config
import sys
from pathlib import Path
sys.path.append(str(Path(__file__).resolve().parent.parent))
import config

class OCREngine:
    def __init__(self):
        """Initialize OCR models."""
        print("Initializing EasyOCR Model (English)...")
        # Initialize EasyOCR (runs on CPU or GPU automatically)
        self.reader = easyocr.Reader(['en'], gpu=True)
        self.use_tesseract_fallback = getattr(config, 'ENABLE_TESSERACT_FALLBACK', True)

    def extract_text_easyocr(self, image: np.ndarray) -> str:
        """
        Extract text using EasyOCR.
        Returns a single continuous string.
        """
        try:
            # detail=0 returns just the text, detail=1 returns bounding box and confidence
            results = self.reader.readtext(image, detail=1)
            
            # Filter low confidence results
            extracted_lines = []
            for (bbox, text, prob) in results:
                if prob > 0.35: # Min confidence threshold
                    extracted_lines.append(text)
                    
            text = " ".join(extracted_lines)
            return text
            
        except Exception as e:
            print(f"EasyOCR extraction failed: {e}")
            return ""

    def extract_text_tesseract(self, image: np.ndarray) -> str:
        """
        Extract text using Tesseract OCR as a fallback.
        """
        try:
            # Tesseract expects PIL Image or simple numpy array
            text = pytesseract.image_to_string(image, config='--psm 6')
            return text.strip()
        except Exception as e:
            print(f"Tesseract extraction failed (is it installed on PATH?): {e}")
            return ""

    def extract_text(self, image: np.ndarray) -> str:
        """
        Main extraction method. Tries EasyOCR first, falls back to Tesseract if needed.
        """
        print("Extracting text with EasyOCR...")
        # 1. Primary: EasyOCR
        text = self.extract_text_easyocr(image)
        
        # 2. Fallback: Tesseract (if EasyOCR returned nothing useful)
        if (not text or len(text.strip()) < 5) and self.use_tesseract_fallback:
            print("EasyOCR yielded poor results. Falling back to Tesseract...")
            tesseract_text = self.extract_text_tesseract(image)
            if len(tesseract_text) > len(text):
                text = tesseract_text
                
        return text

# Singleton instance for easy import
ocr_engine = OCREngine()

def extract_ingredients_text(image: np.ndarray) -> str:
    """Convenience wrapper for the OCR engine extraction."""
    return ocr_engine.extract_text(image)
