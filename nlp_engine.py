import spacy
import os
import streamlit as st

@st.cache_resource
def load_spacy_models():
    def load_or_download(model_name):
        try:
            return spacy.load(model_name)
        except OSError:
            # Fallback to download if model isn't installed yet
            os.system(f"python -m spacy download {model_name}")
            return spacy.load(model_name)

    nlp_en = load_or_download("en_core_web_sm")
    nlp_multi = load_or_download("xx_ent_wiki_sm")
    
    return nlp_en, nlp_multi
