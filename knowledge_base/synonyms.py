# Mapping of INS/E numbers to standard names
INS_MAP = {
    # Emulsifiers, Stabilizers, Thickeners
    "400": "alginic acid",
    "401": "sodium alginate",
    "402": "potassium alginate",
    "403": "ammonium alginate",
    "404": "calcium alginate",
    "406": "agar",
    "407": "carrageenan",
    "407a": "processed eucheuma seaweed",
    "410": "locust bean gum",
    "412": "guar gum",
    "414": "acacia gum",
    "415": "xanthan gum",
    "418": "gellan gum",
    "420": "sorbitol",
    "421": "mannitol",
    "422": "glycerin",
    "440": "pectin",
    "460": "cellulose",
    "466": "sodium carboxymethyl cellulose",
    
    # Preservatives
    "200": "sorbic acid",
    "201": "sodium sorbate",
    "202": "potassium sorbate",
    "210": "benzoic acid",
    "211": "sodium benzoate",
    "212": "potassium benzoate",
    "220": "sulfur dioxide",
    "250": "sodium nitrite",
    "251": "sodium nitrate",
    "280": "propionic acid",
    "281": "sodium propionate",
    "282": "calcium propionate",

    # Antioxidants
    "300": "ascorbic acid",
    "301": "sodium ascorbate",
    "307": "tocopherol",
    "319": "tbhq",
    "320": "bha",
    "321": "bht",
    "322": "lecithin",
    "330": "citric acid",
    "331": "sodium citrate",

    # Flavor Enhancers
    "620": "glutamic acid",
    "621": "monosodium glutamate",
    "622": "monopotassium glutamate",
    "627": "disodium guanylate",
    "631": "disodium inosinate",
    "635": "disodium ribonucleotides",

    # Sweeteners
    "950": "acesulfame potassium",
    "951": "aspartame",
    "953": "isomalt",
    "954": "saccharin",
    "955": "sucralose",
    "960": "steviol glycosides",
    "965": "maltitol",
    "968": "erythritol",

    # Colors
    "100": "curcumin",
    "101": "riboflavin",
    "102": "tartrazine",
    "110": "sunset yellow fcf",
    "120": "carmine",
    "122": "azorubine",
    "133": "brilliant blue fcf",
    "150": "caramel color",
    "150a": "plain caramel",
    "150c": "ammonia caramel",
    "150d": "sulfite ammonia caramel",
    "160a": "carotenes",
    "171": "titanium dioxide",
    
    # Anti-caking agents
    "551": "silicon dioxide",
    "552": "calcium silicate",
    "553": "magnesium silicate",
    "553b": "talc",
    "554": "sodium aluminosilicate",

    # Flour Treatment Agents
    "924a": "potassium bromate", # Often prohibited
    "928": "benzoyl peroxide",
}

# Add variants with 'E' prefix
E_MAP = {f"E{k}": v for k, v in INS_MAP.items()}

# Add variants with 'INS' prefix (with and without space)
INS_SPACE_MAP = {f"INS {k}": v for k, v in INS_MAP.items()}
INS_NOSPACE_MAP = {f"INS{k}": v for k, v in INS_MAP.items()}

# Combine all maps safely
ALL_NUMBER_MAPS = {}
ALL_NUMBER_MAPS.update(INS_MAP)
ALL_NUMBER_MAPS.update(E_MAP)
ALL_NUMBER_MAPS.update(INS_SPACE_MAP)
ALL_NUMBER_MAPS.update(INS_NOSPACE_MAP)

# Common synonyms
SYNONYMS = {
    "msg": "monosodium glutamate",
    "ajinomoto": "monosodium glutamate",
    "baking soda": "sodium bicarbonate",
    "baking powder": "sodium bicarbonate",
    "vitamin c": "ascorbic acid",
    "vitamin e": "tocopherol",
    "salt": "sodium chloride",
    "iodised salt": "sodium chloride",
    "sugar": "sucrose",
    "corn syrup": "glucose syrup",
    "hfcs": "high fructose corn syrup",
    "palmolein": "palm oil",
    "palmolein oil": "palm oil",
    "edible vegetable oil (palmolein)": "palm oil",
    "edible vegetable fat": "hydrogenated vegetable oil",
    "maida": "refined wheat flour",
    "atta": "whole wheat flour",
}

import json
import os

CUSTOM_SYNONYMS_FILE = os.path.join(os.path.dirname(__file__), 'custom_synonyms.json')

def load_custom_synonyms() -> dict[str, str]:
    if os.path.exists(CUSTOM_SYNONYMS_FILE):
        try:
            with open(CUSTOM_SYNONYMS_FILE, 'r') as f:
                data = json.load(f)
                return data if isinstance(data, dict) else {}
        except:
            return {}
    return {}

CUSTOM_SYNONYMS: dict[str, str] = load_custom_synonyms()
SYNONYMS.update(CUSTOM_SYNONYMS)

def add_synonym(bad_text: str, good_text: str) -> tuple[bool, str]:
    """Adds a custom synonym and saves it to custom_synonyms.json"""
    bad_text = bad_text.lower().strip()
    good_text = good_text.lower().strip()
    
    if not bad_text or not good_text:
        return False, "Invalid input"
        
    CUSTOM_SYNONYMS[bad_text] = good_text
    SYNONYMS[bad_text] = good_text
    
    try:
        with open(CUSTOM_SYNONYMS_FILE, 'w') as f:
            json.dump(CUSTOM_SYNONYMS, f, indent=4)
        return True, f"Successfully mapped '{bad_text}' -> '{good_text}'"
    except Exception as e:
        return False, f"Failed to save mapping: {e}"

def resolve_ingredient_name(name: str) -> str:
    """Normalize and resolve an ingredient name using INS maps and synonyms."""
    # Convert to lowercase and strip whitespace
    name = name.lower().strip()
    
    # Check exact match in numbers (e.g. "INS 621")
    if name in ALL_NUMBER_MAPS:
        return ALL_NUMBER_MAPS[name]
        
    # Check exact match in synonyms
    if name in SYNONYMS:
        return SYNONYMS[name]
        
    return name
