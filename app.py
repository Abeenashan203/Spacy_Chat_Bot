import streamlit as st
import pandas as pd
import spacy
from nlp_engine import load_spacy_models, process_spacy_analysis, generate_multilingual_response

# Page setup
st.set_page_config(
    page_title="Multilingual NLP App (Sinhala, Tamil, Tanglish, Sinhlish, English)",
    page_icon="🌐",
    layout="wide"
)

# Load spaCy pipelines
nlp_en, nlp_multi = load_spacy_models()

# Sidebar configuration
st.sidebar.title("⚙️ Settings & API")
api_key = st.sidebar.text_input("Gemini API Key", type="password", help="Get a key from Google AI Studio")

st.sidebar.markdown("---")
st.sidebar.subheader("Supported Languages")
st.sidebar.markdown("""
- **English** (Native)
- **Tamil** (தமிழ்)
- **Sinhala** (සිංහල)
- **Tanglish** (Tamil in Latin script)
- **Sinhlish** (Sinhala in Latin script)
""")

# App Header
st.title("🌐 Multilingual NLP & Chat Assistant")
st.caption("Analyze tokens & entities with spaCy | Chat & Translate across South Asian scripts & dialect variants.")

# Tabs
tab1, tab2 = st.tabs(["💬 Multilingual Chat & Reply", "🔍 spaCy Text Analyzer"])

# TAB 1: Chat Assistant
with tab1:
    st.subheader("Multilingual Assistant")
    
    col1, col2 = st.columns([3, 1])
    with col1:
        user_input = st.text_area(
            "Enter text in English, Tamil, Sinhala, Tanglish, or Sinhlish:",
            placeholder="E.g., 'Eppadi irukkinga?' or 'Kohomada oyata?' or 'வணக்கம்'",
            height=120
        )
    with col2:
        target_lang = st.selectbox(
            "Reply Language/Script:",
            ["Tanglish", "Sinhlish", "Tamil (தமிழ்)", "Sinhala (සිංහල)", "English"]
        )
        submit_btn = st.button("Generate Reply", type="primary", use_container_width=True)

    if submit_btn:
        if not user_input.strip():
            st.warning("Please enter some text.")
        else:
            with st.spinner("Understanding intent & generating response..."):
                reply = generate_multilingual_response(user_input, target_lang, api_key)
                st.markdown("### 🤖 Response:")
                st.info(reply)

# TAB 2: spaCy Analyzer
with tab2:
    st.subheader("spaCy Token & Entity Extraction")
    analyzer_text = st.text_area("Input text for linguistic extraction:", value=user_input if user_input else "", height=100)
    
    model_choice = st.radio("Select spaCy Model:", ["Multilingual (xx_ent_wiki_sm)", "English (en_core_web_sm)"], horizontal=True)
    selected_model = nlp_multi if "Multilingual" in model_choice else nlp_en

    if st.button("Analyze with spaCy"):
        if analyzer_text.strip():
            tokens, entities = process_spacy_analysis(analyzer_text, selected_model)
            
            col_a, col_b = st.columns(2)
            with col_a:
                st.write("**Tokens & POS Tags**")
                st.dataframe(pd.DataFrame(tokens), use_container_width=True)
                
            with col_b:
                st.write("**Named Entities (NER)**")
                if entities:
                    st.dataframe(pd.DataFrame(entities), use_container_width=True)
                else:
                    st.info("No entities detected in this sample.")
        else:
            st.warning("Please input text to analyze.")
