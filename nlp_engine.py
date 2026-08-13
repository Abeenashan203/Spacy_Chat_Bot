import spacy
import streamlit as st

@st.cache_resource
def load_spacy_models():
    nlp_en = spacy.load("en_core_web_sm")
    nlp_multi = spacy.load("xx_ent_wiki_sm")
    return nlp_en, nlp_multi
