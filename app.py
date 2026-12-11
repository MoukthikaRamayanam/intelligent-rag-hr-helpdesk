import os
import streamlit as st
import numpy as np
import faiss

from pypdf import PdfReader
from sentence_transformers import SentenceTransformer
from groq import Groq


# =========================================================
# 1. PAGE CONFIGURATION
# =========================================================
st.set_page_config(
    page_title="Zyro Dynamics | HR Help Desk",
    page_icon="Z",
    layout="wide",
    initial_sidebar_state="expanded",
)


# =========================================================
# 2. BRAND ASSETS
# =========================================================
logo_svg = """
<svg viewBox="0 0 100 100" xmlns="http://www.w3.org/2000/svg" role="img" aria-label="Zyro mark">
  <defs>
    <linearGradient id="zyroGradient" x1="0" y1="0" x2="1" y2="1">
      <stop offset="0%" stop-color="#A78BFA"/>
      <stop offset="100%" stop-color="#6D28D9"/>
    </linearGradient>
  </defs>
  <rect x="3" y="3" width="94" height="94" rx="25" fill="url(#zyroGradient)"/>
  <path d="M27 29 H73 V40 L43 70 H74 V82 H26 V70 L57 41 H27 Z" fill="#FFFFFF"/>
</svg>
"""
logo_html = f'<span class="brand-logo">{logo_svg}</span>'


# =========================================================
# 3. PROFESSIONAL UI STYLING
# =========================================================
st.markdown(
    """
<style>
@import url('https://fonts.googleapis.com/css2?family=DM+Sans:wght@400;500;600;700;800&display=swap');

:root {
    --ink: #20243A;
    --muted: #72778B;
    --purple: #6841C6;
    --purple-dark: #402477;
    --line: #E8E7F0;
    --surface: #FFFFFF;
    --canvas: #F7F7FB;
}

html, body, [class*="css"] {
    font-family: 'DM Sans', 'Segoe UI', sans-serif;
}

.stApp {
    background: var(--canvas);
    color: var(--ink);
}

.block-container {
    max-width: 1240px;
    padding-top: 1.65rem;
    padding-bottom: 5rem;
}

/* Brand mark */
.brand-logo {
    display: inline-flex;
    width: 43px;
    height: 43px;
    flex: 0 0 43px;
    vertical-align: middle;
}
.brand-logo svg { width: 100%; height: 100%; }

/* Main masthead */
.topbar {
    display: flex;
    align-items: center;
    justify-content: space-between;
    gap: 18px;
    background: #FFFFFF;
    border: 1px solid var(--line);
    border-radius: 18px;
    padding: 17px 22px;
    margin-bottom: 22px;
    box-shadow: 0 5px 18px rgba(35, 29, 67, 0.035);
}
.brand-lockup {
    display: flex;
    align-items: center;
    gap: 12px;
}
.brand-name {
    color: #29213F;
    font-size: 19px;
    line-height: 1.2;
    font-weight: 800;
    letter-spacing: -0.45px;
}
.brand-caption {
    color: #858196;
    font-size: 11px;
    font-weight: 700;
    letter-spacing: 1.35px;
    margin-top: 4px;
}
.secure-label {
    display: inline-flex;
    align-items: center;
    gap: 7px;
    padding: 8px 12px;
    border: 1px solid #DCEDE5;
    border-radius: 999px;
    background: #F4FBF7;
    color: #28734F;
    font-size: 12px;
    font-weight: 700;
    white-space: nowrap;
}
.secure-dot {
    width: 7px;
    height: 7px;
    border-radius: 50%;
    background: #2D9B67;
}

/* Welcome hero */
.hero-card {
    position: relative;
    overflow: hidden;
    background: linear-gradient(112deg, #F0EBFF 0%, #F8F6FF 58%, #FFFFFF 100%);
    border: 1px solid #E4DCF8;
    border-radius: 20px;
    padding: 27px 30px;
    margin-bottom: 24px;
}
.hero-eyebrow {
    color: #7555B8;
    font-size: 11px;
    font-weight: 800;
    letter-spacing: 1.55px;
    margin-bottom: 9px;
}
.hero-title {
    color: #30204F;
    font-size: 27px;
    line-height: 1.25;
    font-weight: 800;
    letter-spacing: -0.8px;
    margin-bottom: 9px;
}
.hero-copy {
    max-width: 760px;
    color: #6F6A80;
    font-size: 14px;
    line-height: 1.75;
}

/* Section headings and helper text */
.section-heading {
    color: #29243B;
    font-size: 17px;
    font-weight: 800;
    letter-spacing: -0.25px;
    margin: 3px 0 5px 0;
}
.section-caption {
    color: var(--muted);
    font-size: 12px;
    margin-bottom: 13px;
}

/* Sidebar */
[data-testid="stSidebar"] {
    background: #211638;
    border-right: 1px solid rgba(255,255,255,0.08);
}
[data-testid="stSidebar"] > div:first-child {
    background: linear-gradient(180deg, #211638 0%, #2B1B49 100%);
}
[data-testid="stSidebar"] [data-testid="stMarkdownContainer"] p,
[data-testid="stSidebar"] [data-testid="stMarkdownContainer"] li {
    color: #E7E1F2;
}
[data-testid="stSidebar"] hr {
    border-color: rgba(255,255,255,0.14);
    margin: 1.1rem 0;
}
.sidebar-brand {
    display: flex;
    align-items: center;
    gap: 10px;
    color: #FFFFFF;
    font-size: 18px;
    font-weight: 800;
    letter-spacing: -0.35px;
    margin: 5px 0 3px 0;
}
.sidebar-subtitle {
    color: #BEB1D8;
    font-size: 10px;
    font-weight: 700;
    letter-spacing: 1.45px;
    margin-left: 53px;
}
.sidebar-label {
    color: #BBA9E3;
    font-size: 10px;
    font-weight: 800;
    letter-spacing: 1.5px;
    margin: 5px 0 11px 0;
}
.sidebar-stat {
    background: rgba(255,255,255,0.065);
    border: 1px solid rgba(255,255,255,0.10);
    border-radius: 12px;
    padding: 12px 13px;
    margin-bottom: 9px;
}
.sidebar-stat-value {
    color: #FFFFFF;
    font-size: 22px;
    font-weight: 800;
    line-height: 1.15;
}
.sidebar-stat-name {
    color: #C7BBD9;
    font-size: 11px;
    margin-top: 4px;
}
.sidebar-policy {
    color: #E7E1F2;
    font-size: 12px;
    line-height: 1.7;
    padding: 2px 0;
}
.sidebar-footer {
    color: #AFA2C7;
    font-size: 10px;
    line-height: 1.6;
}

/* Streamlit buttons */
.stButton > button {
    min-height: 54px;
    width: 100%;
    border: 1px solid #E5E1EF;
    border-radius: 12px;
    background: #FFFFFF;
    color: #353047;
    font-size: 13px;
    font-weight: 600;
    text-align: left;
    justify-content: flex-start;
    padding: 10px 14px;
    box-shadow: 0 2px 7px rgba(37, 28, 68, 0.025);
    transition: border-color 0.15s ease, background 0.15s ease, transform 0.15s ease;
}
.stButton > button:hover {
    border-color: #BDA9EA;
    background: #FBF9FF;
    color: #4E2D91;
    transform: translateY(-1px);
}
.stButton > button:focus {
    box-shadow: 0 0 0 2px rgba(104,65,198,0.15);
    border-color: #8B6BD1;
}
[data-testid="stSidebar"] .stButton > button {
    min-height: 43px;
    background: rgba(255,255,255,0.10);
    color: #FFFFFF;
    border: 1px solid rgba(255,255,255,0.18);
    box-shadow: none;
    text-align: center;
    justify-content: center;
}
[data-testid="stSidebar"] .stButton > button:hover {
    background: rgba(255,255,255,0.17);
    color: #FFFFFF;
    border-color: rgba(255,255,255,0.32);
}

/* Chat bubbles */
[data-testid="stChatMessage"] {
    background: #FFFFFF;
    border: 1px solid #EAE8F1;
    border-radius: 16px;
    padding: 15px 17px;
    margin-bottom: 13px;
    box-shadow: 0 3px 12px rgba(36, 27, 65, 0.035);
}
[data-testid="stChatMessage"] p,
[data-testid="stChatMessage"] li {
    color: #343247;
    font-size: 14px;
    line-height: 1.7;
}
[data-testid="stChatInput"] {
    border: 1px solid #DAD3EB;
    border-radius: 15px;
    background: #FFFFFF;
    box-shadow: 0 4px 16px rgba(37, 28, 68, 0.04);
}
[data-testid="stChatInput"]:focus-within {
    border-color: #8B6BD1;
    box-shadow: 0 0 0 3px rgba(104,65,198,0.10);
}

/* Sources and expanders */
[data-testid="stExpander"] {
    background: #FFFFFF;
    border: 1px solid #E8E5F0;
    border-radius: 12px;
}
[data-testid="stExpander"] summary {
    color: #51436F;
    font-size: 12px;
    font-weight: 700;
}

/* Small screen adjustments */
@media (max-width: 768px) {
    .block-container { padding: 1rem 1rem 4rem 1rem; }
    .topbar { padding: 14px; }
    .brand-name { font-size: 16px; }
    .secure-label { display: none; }
    .hero-card { padding: 22px 20px; }
    .hero-title { font-size: 22px; }
}

footer { visibility: hidden; }
#MainMenu { visibility: hidden; }
</style>
""",
    unsafe_allow_html=True,
)


# =========================================================
# 4. LOAD HR DOCUMENTS AND BUILD THE VECTOR INDEX
# =========================================================
@st.cache_resource(show_spinner=False)
def load_rag_system():
    data_folder = os.path.join(os.path.dirname(os.path.abspath(__file__)), "data")

    if not os.path.isdir(data_folder):
        raise FileNotFoundError(
            "The data folder was not found. Keep the data folder beside app.py."
        )

    documents = []
    for filename in sorted(os.listdir(data_folder)):
        if filename.lower().endswith(".pdf"):
            pdf_path = os.path.join(data_folder, filename)
            reader = PdfReader(pdf_path)

            for page_number, page in enumerate(reader.pages):
                page_text = page.extract_text()
                if page_text and page_text.strip():
                    documents.append(
                        {
                            "source": filename,
                            "page": page_number + 1,
                            "content": page_text,
                        }
                    )

    if not documents:
        raise ValueError("No readable PDF pages were found in the data folder.")

    chunks = []
    chunk_size = 800
    overlap = 150

    for document in documents:
        text = document["content"]
        start = 0
        while start < len(text):
            chunk_text = text[start : start + chunk_size]
            chunks.append(
                {
                    "source": document["source"],
                    "page": document["page"],
                    "content": chunk_text,
                }
            )
            start += chunk_size - overlap

    embedding_model = SentenceTransformer("all-MiniLM-L6-v2")
    texts = [chunk["content"] for chunk in chunks]
    embeddings = embedding_model.encode(texts)
    embedding_array = np.asarray(embeddings, dtype="float32")

    vector_index = faiss.IndexFlatL2(embedding_array.shape[1])
    vector_index.add(embedding_array)

    return documents, chunks, embedding_model, vector_index


try:
    with st.spinner("Loading the HR knowledge base for your session..."):
        documents, chunks, model, index = load_rag_system()
except Exception as error:
    st.error(f"Unable to load the HR knowledge base: {error}")
    st.stop()


# =========================================================
# 5. CONNECT TO GROQ SECURELY
# =========================================================
if "GROQ_API_KEY" not in st.secrets:
    st.error(
        "Groq API key not found. Add GROQ_API_KEY to .streamlit/secrets.toml "
        "or to the Streamlit Cloud app secrets."
    )
    st.stop()

client = Groq(api_key=st.secrets["GROQ_API_KEY"])


# =========================================================
# 6. SESSION STATE AND SUGGESTED QUESTION CALLBACK
# =========================================================
if "messages" not in st.session_state:
    st.session_state.messages = []

if "pending_question" not in st.session_state:
    st.session_state.pending_question = None


def queue_question(question):
    """Save a suggested question so it is processed after Streamlit reruns."""
    st.session_state.pending_question = question


def clear_conversation():
    st.session_state.messages = []
    st.session_state.pending_question = None


# =========================================================
# 7. SIDEBAR
# =========================================================
with st.sidebar:
    st.markdown(
        f"""
        <div class="sidebar-brand">{logo_html}<span>Zyro Dynamics</span></div>
        <div class="sidebar-subtitle">INTELLIGENT HR HELP DESK</div>
        """,
        unsafe_allow_html=True,
    )

    st.divider()
    st.markdown('<div class="sidebar-label">KNOWLEDGE BASE</div>', unsafe_allow_html=True)
    st.markdown(
        f"""
        <div class="sidebar-stat">
            <div class="sidebar-stat-value">{len(documents)}</div>
            <div class="sidebar-stat-name">PDF pages indexed</div>
        </div>
        <div class="sidebar-stat">
            <div class="sidebar-stat-value">{len(chunks)}</div>
            <div class="sidebar-stat-name">Searchable text chunks</div>
        </div>
        <div class="sidebar-stat">
            <div class="sidebar-stat-value">{index.ntotal}</div>
            <div class="sidebar-stat-name">FAISS vectors available</div>
        </div>
        """,
        unsafe_allow_html=True,
    )

    st.divider()
    st.markdown('<div class="sidebar-label">POLICY CATEGORIES</div>', unsafe_allow_html=True)
    st.markdown(
        """
        <div class="sidebar-policy">Leave &amp; Attendance</div>
        <div class="sidebar-policy">Work From Home</div>
        <div class="sidebar-policy">Compensation &amp; Benefits</div>
        <div class="sidebar-policy">IT &amp; Data Security</div>
        <div class="sidebar-policy">Travel &amp; Expenses</div>
        <div class="sidebar-policy">Conduct &amp; Workplace Safety</div>
        """,
        unsafe_allow_html=True,
    )

    st.divider()
    st.markdown('<div class="sidebar-label">CONVERSATION</div>', unsafe_allow_html=True)
    st.button(
        "Clear conversation",
        icon=":material/delete_sweep:",
        use_container_width=True,
        on_click=clear_conversation,
    )

    st.divider()
    st.markdown(
        '<div class="sidebar-footer">Built with Retrieval-Augmented Generation<br>Sentence Transformers · FAISS · Groq</div>',
        unsafe_allow_html=True,
    )


# =========================================================
# 8. MAIN HEADER
# =========================================================
st.markdown(
    f"""
    <div class="topbar">
      <div class="brand-lockup">
        {logo_html}
        <div>
          <div class="brand-name">Zyro Dynamics HR Assistant</div>
          <div class="brand-caption">EMPLOYEE KNOWLEDGE &amp; POLICY SUPPORT</div>
        </div>
      </div>
      <div class="secure-label"><span class="secure-dot"></span>Knowledge base connected</div>
    </div>
    """,
    unsafe_allow_html=True,
)


# =========================================================
# 9. RAG QUESTION-ANSWERING FUNCTION
# =========================================================
def ask_hr(question):
    question_embedding = model.encode([question])
    question_embedding = np.asarray(question_embedding, dtype="float32")

    k = min(8, index.ntotal)
    distances, indices = index.search(question_embedding, k)

    relevant_chunks = [chunks[i] for i in indices[0] if i >= 0]
    if not relevant_chunks:
        return "I could not find relevant information in the available HR policies.", []

    context_parts = []
    for number, chunk in enumerate(relevant_chunks, start=1):
        context_parts.append(
            f"Retrieved section {number}\n"
            f"Source: {chunk['source']}\n"
            f"Page: {chunk['page']}\n\n"
            f"{chunk['content']}"
        )

    context = "\n\n".join(context_parts)

    response = client.chat.completions.create(
        model="openai/gpt-oss-120b",
        messages=[
            {
                "role": "system",
                "content": """
You are the official Zyro Dynamics HR Assistant.
Answer employee questions using only the provided HR policy context.

Instructions:
1. Read all retrieved sections carefully.
2. Identify information directly related to the question.
3. Combine relevant sections when necessary.
4. Do not invent or assume policy details.
5. If information is missing, clearly say that it is not specified in the available HR documents.
6. Give a clear, professional and structured answer.
""",
            },
            {
                "role": "user",
                "content": f"HR POLICY CONTEXT:\n\n{context}\n\nEMPLOYEE QUESTION:\n\n{question}",
            },
        ],
    )

    answer = response.choices[0].message.content or "I could not generate an answer. Please try again."

    source_list = list(
        dict.fromkeys(
            f"{chunk['source']} (Page {chunk['page']})"
            for chunk in relevant_chunks
        )
    )

    # Verify which retrieved pages directly support the generated answer.
    source_response = client.chat.completions.create(
        model="openai/gpt-oss-120b",
        messages=[
            {
                "role": "system",
                "content": """
You are a source verification assistant.
Select only the source pages that directly support the answer.
Use only the supplied source list. Do not invent source names.
Return exact source names, one per line. If none support the answer, return NONE.
""",
            },
            {
                "role": "user",
                "content": (
                    f"Question:\n{question}\n\nGenerated answer:\n{answer}\n\n"
                    f"Available sources:\n{chr(10).join(source_list)}"
                ),
            },
        ],
    )

    selected_text = (source_response.choices[0].message.content or "NONE").strip()
    sources = []
    if selected_text.upper() != "NONE":
        for source in source_list:
            if source in selected_text:
                sources.append(source)

    return answer, sources


# =========================================================
# 10. WELCOME SCREEN AND PROFESSIONAL SUGGESTED QUESTIONS
# =========================================================
if not st.session_state.messages:
    st.markdown(
        """
        <div class="hero-card">
          <div class="hero-eyebrow">YOUR WORKPLACE, MADE SIMPLER</div>
          <div class="hero-title">How can we help you today?</div>
          <div class="hero-copy">
            Get clear answers about Zyro Dynamics policies, benefits and workplace
            guidelines. Ask a question or choose a topic below. Responses are
            generated from the HR documents available in the knowledge base.
          </div>
        </div>
        """,
        unsafe_allow_html=True,
    )

    st.markdown('<div class="section-heading">Explore common questions</div>', unsafe_allow_html=True)
    st.markdown(
        '<div class="section-caption">Select a question to retrieve an answer from the HR knowledge base.</div>',
        unsafe_allow_html=True,
    )

    left_col, right_col = st.columns(2, gap="medium")

    with left_col:
        st.button(
            "Maternity leave eligibility and duration",
            icon=":material/event_available:",
            use_container_width=True,
            key="suggest_maternity",
            on_click=queue_question,
            args=("How many maternity leave days are available?",),
        )
        st.button(
            "Work-from-home eligibility",
            icon=":material/home_work:",
            use_container_width=True,
            key="suggest_wfh",
            on_click=queue_question,
            args=("Who is eligible for work from home?",),
        )
        st.button(
            "Employee medical insurance coverage",
            icon=":material/health_and_safety:",
            use_container_width=True,
            key="suggest_insurance",
            on_click=queue_question,
            args=("What is the medical insurance coverage?",),
        )

    with right_col:
        st.button(
            "Salary range for Grade L4",
            icon=":material/payments:",
            use_container_width=True,
            key="suggest_salary",
            on_click=queue_question,
            args=("What is the salary range for Grade L4?",),
        )
        st.button(
            "Travel expense submission deadline",
            icon=":material/luggage:",
            use_container_width=True,
            key="suggest_travel",
            on_click=queue_question,
            args=("What is the travel expense submission deadline?",),
        )
        st.button(
            "Employee password and security rules",
            icon=":material/lock:",
            use_container_width=True,
            key="suggest_password",
            on_click=queue_question,
            args=("What are the employee password rules?",),
        )


# =========================================================
# 11. DISPLAY CHAT HISTORY
# =========================================================
for message in st.session_state.messages:
    with st.chat_message(message["role"]):
        st.markdown(message["content"])
        if message["role"] == "assistant" and message.get("sources"):
            with st.expander("Supporting HR documents"):
                for source in message["sources"]:
                    st.markdown(f"- `{source}`")


# =========================================================
# 12. CHAT INPUT AND RESPONSE
# =================================================
typed_question = st.chat_input("Ask a question about HR policies, benefits or workplace guidelines...")
question = st.session_state.pending_question or typed_question

if question:
    # Clear the queued prompt immediately so it cannot be sent twice.
    st.session_state.pending_question = None

    st.session_state.messages.append({"role": "user", "content": question})
    with st.chat_message("user", avatar=":material/person:"):
        st.markdown(question)

    with st.chat_message("assistant", avatar=":material/support_agent:"):
        with st.spinner("Searching the HR knowledge base..."):
            try:
                answer, sources = ask_hr(question)
                st.markdown(answer)

                if sources:
                    with st.expander("Supporting HR documents"):
                        for source in sources:
                            st.markdown(f"- `{source}`")
                else:
                    st.caption("No directly supporting source pages were identified for this response.")

                st.session_state.messages.append(
                    {"role": "assistant", "content": answer, "sources": sources}
                )
            except Exception as error:
                st.error(f"The assistant could not complete this request: {error}")
