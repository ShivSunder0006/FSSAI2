import os
from typing import Dict, List, Any
import json

from langchain_google_genai import ChatGoogleGenerativeAI
from langchain_core.prompts import PromptTemplate
from langchain_core.output_parsers import JsonOutputParser
from pydantic import BaseModel, Field

import sys
from pathlib import Path
sys.path.append(str(Path(__file__).resolve().parent.parent))
import config

# Define expected structured output
class FullComplianceResult(BaseModel):
    ingredient_text: str = Field(description="The full original text of the ingredients list")
    status: str = Field(description="Must be exactly one of: PERMITTED, RESTRICTED, PROHIBITED, UNKNOWN")
    prohibited_ingredient: str = Field(description="The specific prohibited or restricted ingredient found. If none, output 'None'")
    reason: str = Field(description="Detailed explanation of the ruling with exact citation from the context (e.g. Chapter 3, Section 3.1, Page 12).")

def initialize_llm():
    """Setup Gemini model for compliance reasoning."""
    if not config.GEMINI_API_KEY:
        print("Warning: GEMINI_API_KEY is missing. Compliance reasoning will fail.")
        return None
        
    try:
        return ChatGoogleGenerativeAI(
            model=config.GEMINI_MODEL, 
            google_api_key=config.GEMINI_API_KEY,
            temperature=0.0 # Strict deterministic reasoning needed for compliance
        )
    except Exception as e:
        print(f"Error initializing Gemini: {e}")
        return None

# Compile Prompt
PROMPT_TEMPLATE = """
Act as an expert FSSAI Regulatory Compliance Officer.
Analyze the following ingredients list extracted from a food package against the provided FSSAI regulatory documents.

Full Ingredients List:
{ingredient_text}

FSSAI Regulations (Retrieved Context):
{context}

Rules for determination:
1. Scan the ingredients list against the retrieved context to identify ANY prohibited, banned, or heavily restricted substances.
2. If ANY ingredient is explicitly prohibited, forbidden, or banned, the overall status is "PROHIBITED". Set 'prohibited_ingredient' to that specific ingredient.
3. If ANY ingredient has specific usage conditions or limits that are violated, or restricted to other foods, the status is "RESTRICTED".
4. If ALL ingredients are permitted, generally recognized as safe, or are standard food additives (even if not explicitly detailed in the excerpt), the status is "PERMITTED".
5. If the provided context DOES NOT contain enough information, you may use your general knowledge of standard food ingredients (like Sugar, Peanuts, Chocolate, or common INS additives) to determine if they are safe. Only use "UNKNOWN" if an ingredient is completely ambiguous or novel.

Provide the final analysis as a JSON object matching the requested schema.
Be extremely specific in the reason, and always cite the document and page in the reason text.

{format_instructions}
"""

def analyze_full_compliance(ingredient_text: str, retrieved_chunks: List[Dict[str, Any]]) -> Dict[str, Any]:
    """
    Given the full ingredient text and all relevant FSSAI chunks, query the LLM to determine legality.
    """
    llm = initialize_llm()
    
    if not llm:
        return {
            "ingredient_text": ingredient_text,
            "status": "UNKNOWN",
            "prohibited_ingredient": "N/A",
            "reason": "System configuration error. Gemini API key is missing."
        }
        
    if not retrieved_chunks:
        return {
            "ingredient_text": ingredient_text,
            "status": "UNKNOWN",
            "prohibited_ingredient": "N/A",
            "reason": "No regulatory documents found in the database."
        }
        
    # Format context blocks
    context_str = ""
    for i, c in enumerate(retrieved_chunks):
        context_str += f"\n--- Source: {c['source']}, Page {c['page']} ---\n"
        context_str += f"{c['text']}\n"
        
    # Setup parser
    parser = JsonOutputParser(pydantic_object=FullComplianceResult)
    
    # Setup prompt
    prompt = PromptTemplate(
        template=PROMPT_TEMPLATE,
        input_variables=["ingredient_text", "context"],
        partial_variables={"format_instructions": parser.get_format_instructions()},
    )
    
    # Construct chain
    chain = prompt | llm | parser
    
    print(f"Analyzing complete ingredients list using Gemini LLM...")
    try:
        response = chain.invoke({
            "ingredient_text": ingredient_text,
            "context": context_str
        })
        return response
    except Exception as e:
        print(f"LLM API Call failed: {e}")
        return {
            "ingredient_text": ingredient_text,
            "status": "UNKNOWN",
            "prohibited_ingredient": "N/A",
            "reason": f"API error during reasoning: {str(e)}"
        }

