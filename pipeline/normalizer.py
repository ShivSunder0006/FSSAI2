import re
from typing import List

# Import dictionary from synonyms
import sys
from pathlib import Path
sys.path.append(str(Path(__file__).resolve().parent.parent))
from knowledge_base.synonyms import resolve_ingredient_name

def clean_ocr_text(raw_text: str) -> str:
    """Basic cleanup of raw OCR text."""
    # Remove excessive newlines
    text = raw_text.replace('\n', ' ')
    # Fix common OCR typos for INS numbers
    text = text.replace('1NS', 'INS').replace('lNS', 'INS')
    text = text.replace('E-', 'E')
    # Convert to lowercase
    text = text.lower()
    return text

def extract_ingredients(text: str) -> List[str]:
    """
    Given a block of text, extract individual ingredients.
    This handles comma-separated lists and common parenthetical qualifiers.
    """
    # 1. Strip out the word "Ingredients:" or similar prefixes
    prefix_pattern = r'^(ingredients?|contains|made with)[\s\:\-]+'
    text = re.sub(prefix_pattern, '', text, flags=re.IGNORECASE).strip()

    # 2. Extract parenthetical ingredients (e.g. "Edible Vegetable Oil (Palmolein)")
    # We want both the main ingredient and the specific one in parens if it's an INS number or specific oil
    # But usually, the one in parens is the more specific/important one (e.g. "Acidity Regulator (INS 330)")
    # So we'll flatten these constructs. Let's just remove parentheses for simplicity and treat 
    # contents as separate ingredients, OR rely on our synonyms to map the whole string.
    
    # A cleaner approach is to just split the whole string by commas, and then clean up each piece.
    # But sometimes there are commas INSIDE parentheses: "Flavour Enhancers (INS 627, INS 631)"
    # We need to handle this carefully.
    
    # Let's split by commas that are NOT inside parentheses
    # A neat trick: split by comma, but keep track of parens depth
    ingredients_raw = []
    current_ing = []
    paren_depth = 0
    
    for char in text:
        if char == '(':
            paren_depth += 1
            current_ing.append(char)
        elif char == ')':
            paren_depth = max(0, paren_depth - 1)
            current_ing.append(char)
        elif char == ',' and paren_depth == 0:
            ingredients_raw.append("".join(current_ing))
            current_ing = []
        else:
            current_ing.append(char)
            
    if current_ing:
        ingredients_raw.append("".join(current_ing))
        
    return [i.strip() for i in ingredients_raw if i.strip()]

def expand_nested_ingredients(ingredient: str) -> List[str]:
    """
    Handle strings like: 
    - "Flavour Enhancers (INS 627, INS 631)" -> ["Flavour Enhancers", "INS 627", "INS 631"]
    - "Edible Vegetable Oil (Palmolein)" -> ["Edible Vegetable Oil", "Palmolein"]
    """
    # Look for ( ... ) blocks
    match = re.search(r'(.*?)\((.*?)\)', ingredient)
    if not match:
        return [ingredient]
        
    main_part = match.group(1).strip()
    inner_part = match.group(2).strip()
    
    # The inner part might be comma separated ("INS 627, INS 631")
    inner_items = [i.strip() for i in inner_part.split(',')]
    
    result = []
    if main_part:
        result.append(main_part)
    result.extend(inner_items)
    
    return result

def normalize_ingredients(raw_text: str) -> List[str]:
    """
    Full pipeline to convert OCR text into a clean list of normalized ingredients.
    """
    if not raw_text or len(raw_text) < 3:
        return []
        
    # 1. Clean
    cleaned_text = clean_ocr_text(raw_text)
    
    # 2. Extract raw comma-separated items
    raw_list = extract_ingredients(cleaned_text)
    
    # 3. Expand parentheticals and flatten
    expanded_list = []
    for item in raw_list:
        expanded_list.extend(expand_nested_ingredients(item))
        
    # 4. Resolve exact names using synonyms and INS mapping
    final_list = []
    for item in expanded_list:
        # Strip final trailing/leading punctuation
        item = item.strip('.:*#% ')
        
        # Resolve using our knowledge base mapping
        resolved = resolve_ingredient_name(item)
        
        # Don't add empty strings or meaningless single chars
        if len(resolved) > 1:
            final_list.append(resolved)
            
    # 5. Deduplicate while preserving order
    seen = set()
    deduped_list = []
    for item in final_list:
        if item not in seen:
            seen.add(item)
            deduped_list.append(item)
            
    return deduped_list
