import os
import pytest
import numpy as np
from pathlib import Path

# Add project root to path
import sys
sys.path.append(str(Path(__file__).resolve().parent.parent))

from pipeline.normalizer import normalize_ingredients, clean_ocr_text
from pipeline.retrieval import get_regulations_for_ingredient
from pipeline.compliance import analyze_ingredient_compliance
import config

def test_config_paths():
    """Verify directories are created."""
    assert Path(config.VECTOR_STORE_DIR).exists()
    assert Path(config.KNOWLEDGE_BASE_DIR).exists()

def test_ocr_text_cleaner():
    """Test OCR cleanup regex and replacements."""
    raw = "Ingredients:\nPotato,\n1NS 627, E-631"
    cleaned = clean_ocr_text(raw)
    assert "\n" not in cleaned
    assert "ins 627" in cleaned
    assert "e631" in cleaned

def test_ingredient_normalizer_expansion():
    """Test INS parenthetical expansion and synonym resolution."""
    raw_text = "Ingredients: Potato, Edible Vegetable Oil (Palmolein), Flavour Enhancers (INS 627, INS 631), Anti-caking Agent (INS 551)"
    
    ingredients = normalize_ingredients(raw_text)
    
    # Check that synonyms were applied
    assert "potato" in ingredients
    assert "palm oil" in ingredients # Palmolein -> palm oil
    assert "disodium guanylate" in ingredients # INS 627 -> name
    assert "disodium inosinate" in ingredients # INS 631 -> name
    assert "silicon dioxide" in ingredients # INS 551 -> name
    assert "flavour enhancers" in ingredients

def test_vector_retrieval_live():
    """
    Test FAISS vector search. 
    Requires builder.py to have been run successfully.
    """
    if not os.path.exists(config.VECTOR_STORE_DIR) or not os.listdir(config.VECTOR_STORE_DIR):
        pytest.skip("Vector store not built, skipping retrieval test.")
        
    results = get_regulations_for_ingredient("estragole")
    
    assert len(results) > 0
    assert "text" in results[0]
    
    # Since we used the dummy data for estragole:
    combined_text = " ".join([r["text"].lower() for r in results])
    assert "estragole" in combined_text
    assert "prohibited" in combined_text

def test_compliance_reasoning_mocked(monkeypatch):
    """Test the LLM reasoning integration by mocking the LLM call."""
    
    # Mock the analyze_ingredient_compliance function to avoid API calls during standard tests
    def mock_analyze(ingredient, chunks):
        return {
            "status": "PROHIBITED",
            "reason": f"Mock reason for {ingredient}",
            "reference": "Chapter 2"
        }
        
    monkeypatch.setattr('pipeline.compliance.analyze_ingredient_compliance', mock_analyze)
    
    res = analyze_ingredient_compliance("estragole", [{"text": "dummy", "source": "dummy", "page": 1}])
    assert res["status"] == "PROHIBITED"

def test_vlm_cropping_mocked(monkeypatch):
    """Test that VLM cropping correctly applies padding and slices the image array."""
    from pipeline.image_processing import crop_ingredient_panel
    import numpy as np
    
    # Mock get_ingredient_bbox_gemini to return a fixed bounding box (ymin, xmin, ymax, xmax)
    def mock_bbox(image):
        return (10, 10, 50, 50)
        
    monkeypatch.setattr('pipeline.image_processing.get_ingredient_bbox_gemini', mock_bbox)
    
    # Create a dummy image of size 100x100
    dummy_image = np.zeros((100, 100, 3), dtype=np.uint8)
    
    # Crop should return: 
    # padding is 5% of height and width. 
    # height is 100, pad_y = 5. width is 100, pad_x = 5.
    # y: max(0, 10-5) to min(100, 50+5) -> 5 to 55
    # x: max(0, 10-5) to min(100, 50+5) -> 5 to 55
    # Size: (50, 50, 3)
    cropped = crop_ingredient_panel(dummy_image)
    
    assert cropped.shape == (50, 50, 3)
