import re
import difflib

import spacy
import streamlit as st
from spacy.cli import download as spacy_download


# ============================================================
# SPACY MODEL LOADING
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
# TEXT NORMALIZATION
# ============================================================

def normalize_text(text):

    text = text.lower().strip()

    # Remove unnecessary punctuation
    text = re.sub(
        r"[^\w\s]",
        " ",
        text,
        flags=re.UNICODE,
    )

    # Remove extra spaces
    text = re.sub(
        r"\s+",
        " ",
        text,
    )

    return text


# ============================================================
# KEYWORD MATCHING
# ============================================================

def keyword_score(user_text, keywords):

    user_words = set(
        normalize_text(user_text).split()
    )

    keyword_words = set(
        normalize_text(
            " ".join(keywords)
        ).split()
    )

    if not user_words or not keyword_words:

        return 0.0

    common_words = (
        user_words.intersection(
            keyword_words
        )
    )

    return len(common_words) / len(
        keyword_words
    )


# ============================================================
# FAQ KNOWLEDGE BASE
# ============================================================

FAQ_DATABASE = [

    # --------------------------------------------------------
    # ASSIGNMENTS
    # --------------------------------------------------------

    {
        "intent": "assignment_submit",

        "keywords": [
            "assignment",
            "submit",
            "submission",
            "hand in",
            "upload",
            "homework",
            "coursework",
            "assignment eka",
            "submit karanne",
            "submit krnne",
        ],

        "english": (
            "To submit your assignment, open the relevant "
            "course in the LMS, go to the Assignments section, "
            "select your assignment, upload your file, and "
            "click the Submit button."
        ),

        "tamil": (
            "உங்கள் assignment-ஐ சமர்ப்பிக்க, LMS-ல் "
            "தொடர்புடைய பாடநெறியைத் திறந்து Assignments "
            "பகுதிக்குச் செல்லவும். Assignment-ஐ தேர்வு செய்து "
            "கோப்பை upload செய்து Submit button-ஐ அழுத்தவும்."
        ),

        "sinhala": (
            "Assignment එක submit කිරීමට LMS එකේ අදාළ "
            "course එක open කර Assignments section එකට යන්න. "
            "Assignment එක තෝරා file එක upload කර Submit "
            "button එක click කරන්න."
        ),

        "tanglish": (
            "Assignment-a submit panna LMS-la relevant "
            "course-a open panni Assignments section-ku "
            "ponga. Assignment-a select panni file-a upload "
            "panni Submit button-a click pannunga."
        ),

        "sinhlish": (
            "Assignment eka submit karanna LMS eke adala "
            "course eka open karala Assignments section ekata "
            "yanna. File eka upload karala Submit button eka "
            "click karanna."
        ),
    },


    # --------------------------------------------------------
    # ASSIGNMENT DEADLINE
    # --------------------------------------------------------

    {
        "intent": "assignment_deadline",

        "keywords": [
            "assignment",
            "deadline",
            "due",
            "date",
            "last date",
            "submission date",
            "when",
            "deadline eka",
            "due date",
        ],

        "english": (
            "You can find the assignment deadline on the "
            "specific assignment page in your LMS. Please "
            "check the Due Date or Deadline displayed there."
        ),

        "tamil": (
            "Assignment-ன் deadline-ஐ LMS-ல் அந்த assignment "
            "page-ல் பார்க்கலாம். அங்கு காட்டப்படும் Due Date "
            "அல்லது Deadline-ஐ சரிபார்க்கவும்."
        ),

        "sinhala": (
            "Assignment එකේ deadline එක LMS එකේ අදාළ "
            "assignment page එකේ බලන්න පුළුවන්. එහි පෙන්වන "
            "Due Date හෝ Deadline එක පරීක්ෂා කරන්න."
        ),

        "tanglish": (
            "Assignment deadline-a LMS-la relevant assignment "
            "page-la check pannunga. Anga irukkura Due Date "
            "allathu Deadline-a paarunga."
        ),

        "sinhlish": (
            "Assignment deadline eka LMS eke adala assignment "
            "page eke balanna puluwan. Eke thiyena Due Date "
            "eka check karanna."
        ),
    },


    # --------------------------------------------------------
    # EXAMS
    # --------------------------------------------------------

    {
        "intent": "exam",

        "keywords": [
            "exam",
            "examination",
            "test",
            "quiz",
            "exam date",
            "exam time",
            "exam schedule",
            "pariksha",
            "exam eka",
        ],

        "english": (
            "You can find your exam date, time, and other "
            "exam information in the Exams or Academic "
            "Calendar section of the LMS."
        ),

        "tamil": (
            "உங்கள் தேர்வு தேதி மற்றும் நேரத்தை LMS-ன் "
            "Exams அல்லது Academic Calendar பகுதியில் "
            "பார்க்கலாம்."
        ),

        "sinhala": (
            "ඔබගේ විභාග දිනය සහ වේලාව LMS එකේ Exams හෝ "
            "Academic Calendar section එකෙන් බලන්න පුළුවන්."
        ),

        "tanglish": (
            "Unga exam date saha time-a LMS-la Exams allathu "
            "Academic Calendar section-la check pannunga."
        ),

        "sinhlish": (
            "Oyage exam date saha time eka LMS eke Exams "
            "nathnam Academic Calendar section eken balanna."
        ),
    },


    # --------------------------------------------------------
    # LECTURER
    # --------------------------------------------------------

    {
        "intent": "lecturer",

        "keywords": [
            "lecturer",
            "teacher",
            "instructor",
            "professor",
            "sir",
            "madam",
            "contact lecturer",
            "lecturer contact",
            "teacher contact",
        ],

        "english": (
            "You can find your lecturer's contact information "
            "on the relevant course page or the lecturer "
            "information section of the LMS."
        ),

        "tamil": (
            "உங்கள் lecturer-ன் தொடர்பு தகவலை தொடர்புடைய "
            "course page அல்லது lecturer information பகுதியில் "
            "பார்க்கலாம்."
        ),

        "sinhala": (
            "ඔබගේ lecturer ගේ contact details අදාළ course "
            "page එකේ හෝ lecturer information section එකේ "
            "බලන්න පුළුවන්."
        ),

        "tanglish": (
            "Unga lecturer-oda contact details-a relevant "
            "course page-la check pannunga."
        ),

        "sinhlish": (
            "Oyage lecturer ge contact details adala course "
            "page eke balanna puluwan."
        ),
    },


    # --------------------------------------------------------
    # COURSE
    # --------------------------------------------------------

    {
        "intent": "course",

        "keywords": [
            "course",
            "courses",
            "subject",
            "module",
            "class",
            "course list",
            "enrolled courses",
            "my courses",
        ],

        "english": (
            "You can view your available or enrolled courses "
            "from the My Courses or Courses section of the LMS."
        ),

        "tamil": (
            "உங்கள் courses-ஐ LMS-ல் My Courses அல்லது "
            "Courses பகுதியில் பார்க்கலாம்."
        ),

        "sinhala": (
            "ඔබගේ courses LMS එකේ My Courses හෝ Courses "
            "section එකෙන් බලන්න පුළුවන්."
        ),

        "tanglish": (
            "Unga courses-a LMS-la My Courses allathu "
            "Courses section-la paarkalaam."
        ),

        "sinhlish": (
            "Oyage courses LMS eke My Courses nathnam "
            "Courses section eken balanna puluwan."
        ),
    },


    # --------------------------------------------------------
    # LECTURE NOTES
    # --------------------------------------------------------

    {
        "intent": "lecture_notes",

        "keywords": [
            "lecture",
            "notes",
            "lecture notes",
            "materials",
            "study materials",
            "pdf",
            "slides",
            "lesson",
            "documents",
        ],

        "english": (
            "Lecture notes and learning materials are normally "
            "available inside the relevant course page under "
            "Materials, Resources, Lectures, or Documents."
        ),

        "tamil": (
            "Lecture notes மற்றும் learning materials-ஐ "
            "தொடர்புடைய course page-ல் Materials, Resources, "
            "Lectures அல்லது Documents பகுதியில் பார்க்கலாம்."
        ),

        "sinhala": (
            "Lecture notes සහ learning materials අදාළ course "
            "page එකේ Materials, Resources, Lectures හෝ "
            "Documents section එකේ තිබිය හැක."
        ),

        "tanglish": (
            "Lecture notes saha learning materials relevant "
            "course page-la Materials, Resources, Lectures "
            "allathu Documents section-la irukkum."
        ),

        "sinhlish": (
            "Lecture notes saha learning materials adala "
            "course page eke Materials, Resources, Lectures "
            "nathnam Documents section eke thiyenna puluwan."
        ),
    },


    # --------------------------------------------------------
    # PASSWORD
    # --------------------------------------------------------

    {
        "intent": "password",

        "keywords": [
            "password",
            "forgot password",
            "reset password",
            "login password",
            "password reset",
            "login",
            "can't login",
            "cannot login",
        ],

        "english": (
            "If you forgot your LMS password, use the "
            "Forgot Password option on the LMS login page. "
            "If that does not work, contact your LMS administrator."
        ),

        "tamil": (
            "LMS password மறந்துவிட்டால் login page-ல் "
            "Forgot Password option-ஐ பயன்படுத்தவும். "
            "பிரச்சினை தொடர்ந்தால் LMS administrator-ஐ தொடர்பு கொள்ளவும்."
        ),

        "sinhala": (
            "LMS password එක අමතක නම් login page එකේ "
            "Forgot Password option එක භාවිතා කරන්න. "
            "ගැටලුව විසඳෙන්නේ නැත්නම් LMS administrator අමතන්න."
        ),

        "tanglish": (
            "LMS password-a marandhuta login page-la "
            "Forgot Password option-a use pannunga. "
            "Problem eka thiyenawanam LMS administrator-a contact pannunga."
        ),

        "sinhlish": (
            "LMS password eka amathaka nam login page eke "
            "Forgot Password option eka use karanna. "
            "Prashne thiyenawanam LMS administrator contact karanna."
        ),
    },


    # --------------------------------------------------------
    # TECHNICAL SUPPORT
    # --------------------------------------------------------

    {
        "intent": "technical_support",

        "keywords": [
            "error",
            "not working",
            "problem",
            "issue",
            "bug",
            "website",
            "page not loading",
            "cannot open",
            "can't open",
            "system problem",
        ],

        "english": (
            "If the LMS is not working correctly, first refresh "
            "the page and check your internet connection. If "
            "the problem continues, contact your LMS technical "
            "support team and provide a screenshot of the error."
        ),

        "tamil": (
            "LMS சரியாக வேலை செய்யவில்லை என்றால் முதலில் "
            "page-ஐ refresh செய்து internet connection-ஐ "
            "சரிபார்க்கவும். பிரச்சினை தொடர்ந்தால் LMS technical "
            "support team-ஐ தொடர்பு கொண்டு error screenshot-ஐ அனுப்பவும்."
        ),

        "sinhala": (
            "LMS එක නිවැරදිව වැඩ නොකරන්නේ නම් පළමුව page එක "
            "refresh කර internet connection එක පරීක්ෂා කරන්න. "
            "ගැටලුව දිගටම තිබේ නම් LMS technical support team "
            "එකට error screenshot එකක් සමඟ සම්බන්ධ වන්න."
        ),

        "tanglish": (
            "LMS correct-a work aagala na first page-a refresh "
            "panni internet connection-a check pannunga. "
            "Problem continue aana technical support team-a contact pannunga."
        ),

        "sinhlish": (
            "LMS eka hariyata wada karanne nathnam mulin page "
            "eka refresh karala internet connection eka check karanna. "
            "Prashne digatama thiyenawanam technical support contact karanna."
        ),
    },


    # --------------------------------------------------------
    # GREETING
    # --------------------------------------------------------

    {
        "intent": "greeting",

        "keywords": [
            "hello",
            "hi",
            "hey",
            "good morning",
            "good afternoon",
            "good evening",
            "vanakkam",
            "ayubowan",
            "kohomada",
            "eppadi irukkinga",
        ],

        "english": (
            "Hello! 👋 I'm your student LMS assistant. "
            "You can ask me about assignments, courses, "
            "exams, lecture materials, lecturers, and basic LMS support."
        ),

        "tamil": (
            "வணக்கம்! 👋 நான் உங்கள் Student LMS Assistant. "
            "Assignments, courses, exams, lecture materials மற்றும் "
            "LMS support பற்றி என்னிடம் கேட்கலாம்."
        ),

        "sinhala": (
            "ආයුබෝවන්! 👋 මම ඔබගේ Student LMS Assistant. "
            "Assignments, courses, exams, lecture materials සහ "
            "LMS support ගැන මගෙන් අහන්න පුළුවන්."
        ),

        "tanglish": (
            "Vanakkam! 👋 Naan unga Student LMS Assistant. "
            "Assignments, courses, exams, lecture materials "
            "matrum LMS support pathi en kitta kekkalaam."
        ),

        "sinhlish": (
            "Ayubowan! 👋 Mama oyage Student LMS Assistant. "
            "Assignments, courses, exams, lecture materials saha "
            "LMS support gana mata ahanna puluwan."
        ),
    },
]


# ============================================================
# FIND BEST FAQ
# ============================================================

def find_best_faq(user_input):

    normalized_input = normalize_text(
        user_input
    )

    best_faq = None
    best_score = 0.0

    for faq in FAQ_DATABASE:

        # Keyword score
        score = keyword_score(
            normalized_input,
            faq["keywords"],
        )

        # Compare against keywords using fuzzy matching
        for keyword in faq["keywords"]:

            keyword_normalized = normalize_text(
                keyword
            )

            similarity = difflib.SequenceMatcher(
                None,
                normalized_input,
                keyword_normalized,
            ).ratio()

            if similarity > 0.65:

                score += similarity * 0.25

        if score > best_score:

            best_score = score
            best_faq = faq

    return best_faq, best_score


# ============================================================
# LANGUAGE SELECTION
# ============================================================

def get_language_key(target_lang):

    if "Tamil" in target_lang:

        return "tamil"

    if "Sinhala" in target_lang:

        return "sinhala"

    if "Tanglish" in target_lang:

        return "tanglish"

    if "Sinhlish" in target_lang:

        return "sinhlish"

    return "english"


# ============================================================
# GENERATE STUDENT RESPONSE
# ============================================================

def generate_student_response(
    user_input,
    target_lang="English",
):

    if not user_input.strip():

        return (
            "Please enter a question."
        )

    faq, score = find_best_faq(
        user_input
    )

    # --------------------------------------------------------
    # GOOD MATCH
    # --------------------------------------------------------

    if faq is not None and score >= 0.15:

        language_key = get_language_key(
            target_lang
        )

        return faq[language_key]

    # --------------------------------------------------------
    # NO MATCH
    # --------------------------------------------------------

    language_key = get_language_key(
        target_lang
    )

    fallback_messages = {

        "english": (
            "I'm sorry, I don't have an answer for that "
            "question yet. Please ask about assignments, "
            "courses, exams, lecture materials, lecturers, "
            "passwords, or LMS technical support."
        ),

        "tamil": (
            "மன்னிக்கவும். இந்த கேள்விக்கான பதில் தற்போது "
            "என்னிடம் இல்லை. Assignment, course, exam, "
            "lecture materials, lecturer அல்லது LMS support "
            "பற்றி கேட்கலாம்."
        ),

        "sinhala": (
            "සමාවන්න. මෙම ප්‍රශ්නයට පිළිතුරක් දැනට මා සතුව "
            "නැත. Assignment, course, exam, lecture materials, "
            "lecturer හෝ LMS support ගැන අහන්න."
        ),

        "tanglish": (
            "Sorry, indha question-ku answer en kitta "
            "tharpozhudhu illa. Assignment, course, exam, "
            "lecture materials, lecturer allathu LMS support "
            "pathi kekkalaam."
        ),

        "sinhlish": (
            "Samawenna. Me prashnayata pilithurak danata "
            "mama langa naha. Assignment, course, exam, "
            "lecture materials, lecturer nathnam LMS support "
            "gana ahanna."
        ),
    }

    return fallback_messages[
        language_key
    ]


# ============================================================
# SPACY TEXT ANALYSIS
# ============================================================

def process_spacy_analysis(
    text,
    nlp,
):

    doc = nlp(text)

    tokens = []

    for token in doc:

        tokens.append(
            {
                "Token": token.text,
                "Lemma": token.lemma_,
                "POS": token.pos_,
                "Tag": token.tag_,
            }
        )

    entities = []

    for ent in doc.ents:

        entities.append(
            {
                "Entity": ent.text,
                "Label": ent.label_,
                "Description": (
                    spacy.explain(
                        ent.label_
                    )
                    or ent.label_
                ),
            }
        )

    return tokens, entities
