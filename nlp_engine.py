import spacy
import streamlit as st
from spacy.cli import download as spacy_download


# ============================================================
# LOAD SPACY MODELS
# ============================================================

@st.cache_resource
def load_spacy_models():

    def load_or_download(model_name):

        try:

            return spacy.load(model_name)

        except OSError:

            st.info(
                f"Downloading spaCy model: {model_name}"
            )

            spacy_download(model_name)

            return spacy.load(model_name)

    # English model
    nlp_en = load_or_download(
        "en_core_web_sm"
    )

    # Multilingual model
    nlp_multi = load_or_download(
        "xx_ent_wiki_sm"
    )

    return nlp_en, nlp_multi


# ============================================================
# SPACY TEXT ANALYSIS
# ============================================================

def process_spacy_analysis(text, nlp):

    """
    Analyze text using a spaCy pipeline.

    Returns:
        tokens
        entities
    """

    doc = nlp(text)

    # Token information
    tokens = [

        {
            "Token": token.text,
            "Lemma": token.lemma_,
            "POS": token.pos_,
            "Tag": token.tag_,
        }

        for token in doc
    ]

    # Named entities
    entities = [

        {
            "Entity": ent.text,
            "Label": ent.label_,
            "Description": (
                spacy.explain(ent.label_)
                or ent.label_
            ),
        }

        for ent in doc.ents
    ]

    return tokens, entities


# ============================================================
# GEMINI MULTILINGUAL RESPONSE
# ============================================================

def generate_multilingual_response(
    user_input,
    target_lang,
    api_key,
):

    """
    Generate a multilingual response using Gemini.
    """

    if not api_key or not api_key.strip():

        raise ValueError(
            "Gemini API key is missing."
        )

    # Import Gemini SDK
    from google import genai
    from google.genai import types

    # Create Gemini client
    client = genai.Client(
        api_key=api_key.strip()
    )

    # Prompt
    prompt = f"""
You are a helpful multilingual assistant.

The user may write in:

- English
- Tamil
- Sinhala
- Tanglish
- Sinhlish

Tanglish means Tamil written using English/Latin letters.

Sinhlish means Sinhala written using English/Latin letters.

User message:
{user_input}

Reply in:
{target_lang}

Rules:

1. Preserve the user's intended meaning.
2. Give a natural and useful response.
3. If the requested language is Tanglish,
   use natural Latin-script Tamil.
4. If the requested language is Sinhlish,
   use natural Latin-script Sinhala.
5. If the requested language is Tamil,
   use Tamil script.
6. If the requested language is Sinhala,
   use Sinhala script.
7. If the requested language is English,
   use English.
8. Keep the response concise and natural.
9. Do not explain these instructions.
"""

    # Gemini request
    response = client.models.generate_content(

        model="gemini-2.5-flash",

        contents=prompt,

        config=types.GenerateContentConfig(

            temperature=0.7,

            max_output_tokens=500,
        ),
    )

    # Check response
    if not response.text:

        raise RuntimeError(
            "Gemini returned an empty response."
        )

    return response.text.strip()
