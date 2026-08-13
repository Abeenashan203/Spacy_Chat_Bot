import streamlit as st
import pandas as pd

from nlp_engine import (
    load_spacy_models,
    process_spacy_analysis,
    generate_student_response,
)


# ============================================================
# PAGE CONFIGURATION
# ============================================================

st.set_page_config(
    page_title="Student LMS Chatbot",
    page_icon="🎓",
    layout="wide",
)


# ============================================================
# HEADER
# ============================================================

st.title("🎓 Student LMS Chat Assistant")

st.caption(
    "Ask questions about assignments, courses, exams, "
    "lectures, LMS usage, and other basic student services."
)


# ============================================================
# SIDEBAR
# ============================================================

st.sidebar.title("⚙️ Chatbot Settings")

st.sidebar.markdown("---")

st.sidebar.subheader("Supported Languages")

st.sidebar.markdown("""
- 🇬🇧 **English**
- 🇱🇰 **Tamil**
- 🇱🇰 **Sinhala**
- 🔤 **Tanglish**
- 🔤 **Sinhlish**
""")

st.sidebar.markdown("---")

st.sidebar.info(
    "This chatbot currently works without an external AI API. "
    "It uses a built-in student FAQ knowledge base."
)


# ============================================================
# TABS
# ============================================================

tab1, tab2 = st.tabs(
    [
        "💬 Student Chatbot",
        "🔍 spaCy Text Analyzer",
    ]
)


# ============================================================
# TAB 1 - STUDENT CHATBOT
# ============================================================

with tab1:

    st.subheader("🤖 Student Assistant")

    st.write(
        "Ask me a basic question about your LMS, courses, "
        "assignments, exams, lecturers, or student services."
    )

    # Language selection
    target_lang = st.selectbox(
        "Response Language:",
        [
            "English",
            "Tamil (தமிழ்)",
            "Sinhala (සිංහල)",
            "Tanglish",
            "Sinhlish",
        ],
    )

    # User input
    user_input = st.text_area(
        "Ask your question:",
        placeholder=(
            "Examples:\n"
            "• How do I submit my assignment?\n"
            "• When is my exam?\n"
            "• How can I contact my lecturer?\n"
            "• Assignment eka submit karanne kohomada?\n"
            "• Assignment submit பண்ணுவது எப்படி?"
        ),
        height=140,
    )

    # Generate button
    generate_button = st.button(
        "💬 Ask Chatbot",
        type="primary",
        use_container_width=True,
    )

    if generate_button:

        if not user_input.strip():

            st.warning(
                "Please enter a question first."
            )

        else:

            with st.spinner(
                "Understanding your question..."
            ):

                try:

                    response = generate_student_response(
                        user_input,
                        target_lang,
                    )

                    st.markdown("### 🤖 Chatbot Response")

                    st.success(response)

                except Exception as exc:

                    st.error(
                        f"Unable to generate response: {exc}"
                    )


# ============================================================
# TAB 2 - SPACY ANALYZER
# ============================================================

with tab2:

    st.subheader(
        "🔍 spaCy Token & Entity Analyzer"
    )

    analyzer_text = st.text_area(
        "Enter text for linguistic analysis:",
        height=120,
        placeholder=(
            "Example: The University LMS assignment "
            "is due on Friday."
        ),
    )

    model_choice = st.radio(
        "Select spaCy Model:",
        [
            "English (en_core_web_sm)",
            "Multilingual (xx_ent_wiki_sm)",
        ],
        horizontal=True,
    )

    analyze_button = st.button(
        "🔍 Analyze Text",
        use_container_width=True,
    )

    if analyze_button:

        if not analyzer_text.strip():

            st.warning(
                "Please enter text to analyze."
            )

        else:

            try:

                with st.spinner(
                    "Loading spaCy model..."
                ):

                    nlp_en, nlp_multi = (
                        load_spacy_models()
                    )

                if "English" in model_choice:

                    selected_model = nlp_en

                else:

                    selected_model = nlp_multi

                tokens, entities = (
                    process_spacy_analysis(
                        analyzer_text,
                        selected_model,
                    )
                )

                # --------------------------------------------
                # TOKENS
                # --------------------------------------------

                col1, col2 = st.columns(2)

                with col1:

                    st.write(
                        "### 📝 Tokens & POS Tags"
                    )

                    if tokens:

                        token_df = pd.DataFrame(
                            tokens
                        )

                        st.dataframe(
                            token_df,
                            use_container_width=True,
                        )

                    else:

                        st.info(
                            "No tokens found."
                        )

                # --------------------------------------------
                # ENTITIES
                # --------------------------------------------

                with col2:

                    st.write(
                        "### 🏷️ Named Entities"
                    )

                    if entities:

                        entity_df = pd.DataFrame(
                            entities
                        )

                        st.dataframe(
                            entity_df,
                            use_container_width=True,
                        )

                    else:

                        st.info(
                            "No named entities detected."
                        )

            except Exception as exc:

                st.error(
                    "spaCy analysis failed."
                )

                st.exception(exc)


# ============================================================
# FOOTER
# ============================================================

st.markdown("---")

st.caption(
    "🎓 Student LMS Chat Assistant | "
    "Built with Streamlit and spaCy"
)
