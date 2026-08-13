import spacy
from google import genai
from google.genai import types
import os

# Load spaCy models
@st_cache_resource_wrapper if 'st_cache_resource_wrapper' in globals() else lambda f: f
def load_spacy_models():
    try:
        nlp_en = spacy.load("en_core_web_sm")
    except Exception:
        nlp_en = spacy.blank("en")
        
    try:
        nlp_multi = spacy.load("xx_ent_wiki_sm")
    except Exception:
        nlp_multi = spacy.blank("xx")
        
    return nlp_en, nlp_multi

def process_spacy_analysis(text: str, nlp_model):
    """Processes text with spaCy for tokenization and NER extraction."""
    doc = nlp_model(text)
    
    tokens = [{"Text": token.text, "POS": token.pos_, "Lemma": token.lemma_} for token in doc]
    entities = [{"Entity": ent.text, "Label": ent.label_} for ent in doc.ents]
    
    return tokens, entities

def generate_multilingual_response(user_input: str, target_lang: str, api_key: str) -> str:
    """
    Understands input in Tamil, Sinhala, English, Tanglish, or Sinhlish
    and generates a natural reply in the selected target language.
    """
    if not api_key:
        return "⚠️ API Key missing. Please provide your Google Gemini API Key in the sidebar."

    try:
        client = genai.Client(api_key=api_key)
        
        system_instruction = (
            "You are a helpful multilingual NLP assistant proficient in Tamil, Sinhala, English, "
            "Tanglish (Tamil written in English/Latin script), and Sinhlish (Sinhala written in English/Latin script).\n"
            "1. Understand the user's intent regardless of script or code-mixing.\n"
            "2. Respond back in the user-requested target language and script format (e.g., Tanglish, Sinhlish, Tamil, Sinhala, or English)."
        )

        prompt = f"User Input: {user_input}\nTarget Output Language/Script: {target_lang}\n\nProvide a natural and accurate response:"

        response = client.models.generate_content(
            model='gemini-2.5-flash',
            contents=prompt,
            config=types.GenerateContentConfig(
                system_instruction=system_instruction,
                temperature=0.7,
            )
        )
        return response.text
    except Exception as e:
        return f"Error processing response: {str(e)}"
