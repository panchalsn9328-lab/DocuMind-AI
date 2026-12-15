import hashlib
import streamlit as st
from dotenv import load_dotenv

from modules.pdf_processor import extract_pdf_text, create_chunks, find_relevant_chunks
from modules.ai_engine import AIEngine

load_dotenv()

st.set_page_config(
    page_title="DocuMind AI",
    page_icon="📄",
    layout="wide",
    initial_sidebar_state="expanded",
)

# -----------------------------
# UI THEME
# -----------------------------
st.markdown("""
<style>
@import url('https://fonts.googleapis.com/css2?family=Inter:wght@400;500;600;700;800&display=swap');
:root {
  --violet: #7952E8; --violet-dark: #5935BB; --ink: #241D38;
  --muted: #716A82; --line: #E8E1F2; --surface: #FFFFFF;
}
.stApp {
  background: radial-gradient(ellipse at 85% 0%, #EEE7FF 0%, transparent 34%),
              radial-gradient(ellipse at 0% 45%, #F1ECFF 0%, transparent 32%), #F8F7FC;
  color: var(--ink); font-family: 'Inter', sans-serif;
}
.block-container { max-width: 1320px; padding: 1.6rem 2rem 3rem; }
.stApp h1, .stApp h2, .stApp h3, .stApp h4 { color: var(--ink); font-weight: 750; letter-spacing: -0.025em; }
.stApp p, .stApp li, .stApp label { color: #383247; line-height: 1.7; }
.stCaption, [data-testid="stCaptionContainer"] { color: var(--muted) !important; }
section[data-testid="stSidebar"] {
  background: rgba(255,255,255,.92); border-right: 1px solid var(--line);
}
section[data-testid="stSidebar"] .block-container { padding: 1.2rem .9rem 2rem; }
.brand { padding: 14px 10px 22px; }
.brand-icon {
  display: inline-flex; width: 46px; height: 46px; align-items: center; justify-content: center;
  background: linear-gradient(135deg,#A78BFA,#6842D8); color: white; border-radius: 15px;
  font-size: 23px; box-shadow: 0 8px 25px #7952E844;
}
.brand-name { color: #49328D; font-size: 23px; font-weight: 800; margin-top: 12px; }
.brand-caption { color: #817991; font-size: 12px; margin-top: 4px; }
.hero {
  position: relative; overflow: hidden; padding: clamp(24px,4vw,38px);
  border-radius: 24px; background: linear-gradient(120deg,#5836B8 0%,#7952E8 55%,#A58AF6 100%);
  box-shadow: 0 16px 40px #6945C52A; margin-bottom: 26px;
}
.hero:after { content:""; position:absolute; width:260px; height:260px; right:-75px; top:-125px;
  border-radius:50%; background:rgba(255,255,255,.13); filter:blur(3px); }
.hero-tag { display:inline-block; padding:6px 12px; border-radius:30px; background:#FFFFFF24;
  color:white; border:1px solid #FFFFFF40; font-size:11px; font-weight:650; margin-bottom:14px; }
.hero h1 { color:white !important; font-size:clamp(27px,3.2vw,39px) !important; margin:0; }
.hero p { color:#F0EAFF !important; font-size:14px; margin:10px 0 0; max-width:720px; }
div[data-testid="stMetric"] { background:rgba(255,255,255,.94); border:1px solid var(--line);
  border-radius:16px; padding:16px 18px; box-shadow:0 5px 20px #45316C08; }
div[data-testid="stMetricLabel"] { color:var(--muted) !important; }
div[data-testid="stMetricValue"] { color:#6945C5 !important; font-weight:800 !important; }
.stButton > button, .stDownloadButton > button {
  background:linear-gradient(110deg,#6945C5,#8A63EA); color:white !important; border:0;
  border-radius:11px; min-height:43px; font-weight:650; box-shadow:0 5px 14px #7952E82B;
  transition:transform .18s ease, box-shadow .18s ease;
}
.stButton > button:hover, .stDownloadButton > button:hover {
  background:linear-gradient(110deg,#5733B3,#7650D7); color:white !important;
  transform:translateY(-1px); box-shadow:0 8px 18px #7952E844;
}
.stButton > button:focus-visible, .stDownloadButton > button:focus-visible { outline:3px solid #BBA9ED; outline-offset:2px; }
button[data-baseweb="tab"] { color:#716981; font-weight:650; }
button[data-baseweb="tab"][aria-selected="true"] { color:#6945C5; border-bottom:3px solid #7952E8; }
div[data-testid="stFileUploader"] { background:#FAF8FF; border:1.5px dashed #BBA9ED; border-radius:15px; padding:10px; }
div[data-testid="stVerticalBlockBorderWrapper"] { background:#FFFFFF; border:1px solid var(--line);
  border-radius:16px; box-shadow:0 5px 20px #49327D0A; }
div[data-testid="stChatMessage"] { background:#FFFFFF; border:1px solid var(--line); border-radius:15px; padding:13px; margin-bottom:10px; }
.stTextInput input, .stTextArea textarea { background:#FFFFFF; color:var(--ink); border:1px solid #DED6EF; border-radius:10px; }
div[data-testid="stAlert"] { border-radius:12px; }
.footer { text-align:center; color:#898198; font-size:12px; padding:24px 0 8px; }
@media (max-width: 800px) {
  .block-container { padding: 1rem 1rem 2rem; }
  .hero { border-radius:18px; margin-bottom:20px; }
  section[data-testid="stSidebar"] .block-container { padding: .8rem .7rem 1.5rem; }
}
@media (max-width: 520px) {
  .hero { padding:22px 18px; }
  div[data-testid="stMetric"] { padding:12px; }
}
</style>
""", unsafe_allow_html=True)

# -----------------------------
# SESSION STATE / ENGINE
# -----------------------------
DEFAULTS = {
    "document_id": None,
    "pages": [],
    "chunks": [],
    "messages": [],
    "summary": None,
    "extracted": None,
}
for key, value in DEFAULTS.items():
    if key not in st.session_state:
        st.session_state[key] = value


@st.cache_resource(show_spinner=False)
def get_ai_engine():
    return AIEngine()


def friendly_error(error: Exception, task: str) -> str:
    """Translate common technical failures into actionable user-facing guidance."""
    message = str(error).lower()
    if any(term in message for term in ("getaddrinfo", "name resolution", "dns", "11001")):
        return f"{task} couldn't connect to Gemini. Check your internet/DNS connection and try again."
    if any(term in message for term in ("429", "resource_exhausted", "rate limit")):
        return f"{task} was temporarily rate-limited by Gemini. Wait a little and try again."
    if any(term in message for term in ("401", "403", "api key", "unauthorized", "permission")):
        return f"{task} couldn't authenticate with Gemini. Check the API key and model settings in your local .env file."
    if any(term in message for term in ("503", "502", "504", "unavailable", "overloaded")):
        return f"Gemini is temporarily unavailable. Please wait a moment and retry {task.lower()}."
    if isinstance(error, (TimeoutError, ConnectionError)) or "timeout" in message:
        return f"{task} took too long because of a network delay. Check your connection and try again."
    return f"{task} couldn't be completed. Please try again. If it continues, check the technical details below."


def show_error(task: str, error: Exception):
    st.error(friendly_error(error, task))
    with st.expander("Technical details"):
        st.code(f"{type(error).__name__}: {error}")


def run_with_progress(label: str, operation):
    """Run a chunked AI task and update a Streamlit status/progress indicator."""
    progress_bar = st.progress(0, text=label)
    status = st.status(label, expanded=True)

    def update(current, total, message):
        fraction = 0 if total <= 0 else min(current / total, 1.0)
        progress_bar.progress(fraction, text=message)
        status.update(label=message, state="running", expanded=True)

    try:
        result = operation(update)
        progress_bar.progress(1.0, text="Complete")
        status.update(label="Completed successfully", state="complete", expanded=False)
        return result
    except Exception:
        status.update(label="Could not complete this task", state="error", expanded=True)
        raise


# -----------------------------
# SIDEBAR
# -----------------------------
with st.sidebar:
    st.markdown("""
    <div class="brand">
      <div class="brand-icon">✦</div>
      <div class="brand-name">DocuMind AI</div>
      <div class="brand-caption">Intelligent document workspace</div>
    </div>
    """, unsafe_allow_html=True)
    st.divider()
    st.markdown("### Your Documents")
    uploaded_file = st.file_uploader(
        "Upload a PDF document", type=["pdf"],
        help="Upload a PDF with selectable text. Scanned PDFs may require OCR."
    )
    if uploaded_file:
        st.success("PDF selected", icon="✅")
    st.divider()
    st.markdown("### Capabilities")
    st.markdown("📄 PDF Intelligence  \n🧠 AI Summarization  \n💬 Document Conversation  \n🔍 Information Extraction")
    st.divider()
    st.caption("POWERED BY GEMINI AI")

# -----------------------------
# HERO
# -----------------------------
st.markdown("""
<div class="hero">
  <div class="hero-tag">✦ AI DOCUMENT INTELLIGENCE</div>
  <h1>Think beyond documents.</h1>
  <p>Transform lengthy PDFs into clear insights. Summarize, explore and extract information
  with your intelligent AI assistant.</p>
</div>
""", unsafe_allow_html=True)

# -----------------------------
# DOCUMENT WORKSPACE
# -----------------------------
if uploaded_file:
    file_bytes = uploaded_file.getvalue()
    if len(file_bytes) > 15 * 1024 * 1024:
        st.error("This PDF exceeds the 15 MB upload limit. Please choose a smaller file.")
        st.stop()

    document_id = hashlib.sha256(file_bytes).hexdigest()
    if document_id != st.session_state.document_id:
        try:
            with st.spinner("Reading and processing your PDF..."):
                pages = extract_pdf_text(uploaded_file)
                if not pages or not any(page.get("text", "").strip() for page in pages):
                    st.session_state.document_id = None
                    st.session_state.pages = []
                    st.session_state.chunks = []
                    st.error("No selectable text was found. This may be a scanned/image-only PDF; OCR support is not enabled yet.")
                    st.stop()
                chunks = create_chunks(pages)

            st.session_state.pages = pages
            st.session_state.chunks = chunks
            st.session_state.document_id = document_id
            st.session_state.messages = []
            st.session_state.summary = None
            st.session_state.extracted = None
            st.toast("PDF processed successfully", icon="✅")
        except Exception as error:
            st.session_state.document_id = None
            show_error("PDF processing", error)
            st.stop()

    pages = st.session_state.pages
    chunks = st.session_state.chunks
    total_words = sum(len(page.get("text", "").split()) for page in pages)

    st.markdown("### Document Overview")
    metric1, metric2, metric3 = st.columns(3)
    metric1.metric("Total Pages", f"{len(pages):,}")
    metric2.metric("Total Words", f"{total_words:,}")
    metric3.metric("Text Chunks", f"{len(chunks):,}")
    st.caption(f"Currently analyzing: **{uploaded_file.name}** · {len(file_bytes) / 1024:.1f} KB")

    tab_summary, tab_chat, tab_extract = st.tabs(["✦  Summary", "💬  Ask Document", "⌕  Extract Information"])

    with tab_summary:
        st.markdown("### Document Intelligence")
        st.caption("Generate a structured summary of your document.")
        if st.button("✦ Generate AI Summary", type="primary", key="generate_summary"):
            document_text = "\n\n".join(
                f"[Page {page.get('page', index + 1)}]\n{page.get('text', '')}"
                for index, page in enumerate(pages)
            )
            try:
                ai = get_ai_engine()
                st.session_state.summary = run_with_progress(
                    "Preparing your document summary...",
                    lambda callback: ai.summarize_document(document_text, progress_callback=callback),
                )
                st.toast("Summary generated", icon="✅")
            except Exception as error:
                show_error("Summary generation", error)

        if st.session_state.summary:
            with st.container(border=True):
                st.markdown("### 📄 AI Generated Summary")
                st.markdown(st.session_state.summary)
            st.download_button(
                "⬇ Download Summary", data=st.session_state.summary,
                file_name="documind_summary.md", mime="text/markdown", key="download_summary"
            )
        else:
            st.info("Your AI-generated document summary will appear here.")

    with tab_chat:
        st.markdown("### Talk to your document")
        st.caption("Ask questions and explore information inside your PDF.")
        for message in st.session_state.messages:
            with st.chat_message(message["role"]):
                st.markdown(message["content"])

        question = st.chat_input("Ask something about your document...", key="document_question")
        if question and question.strip():
            relevant_chunks = find_relevant_chunks(question, chunks, limit=5)
            context = "\n\n".join(
                f"[Page {chunk.get('page', 'Unknown')}]\n{chunk.get('text', '')}"
                for chunk in relevant_chunks
            )
            st.session_state.messages.append({"role": "user", "content": question.strip()})
            with st.chat_message("user"):
                st.markdown(question.strip())
            with st.chat_message("assistant"):
                with st.spinner("Finding relevant passages and preparing an answer..."):
                    try:
                        ai = get_ai_engine()
                        answer = ai.ask_document(question.strip(), context)
                        st.markdown(answer)
                        st.session_state.messages.append({"role": "assistant", "content": answer})
                    except Exception as error:
                        show_error("Answer generation", error)
                        st.session_state.messages.append({
                            "role": "assistant",
                            "content": "I couldn't generate an answer just now. Please try your question again.",
                        })

    with tab_extract:
        st.markdown("### Extract Document Insights")
        st.caption("Identify important dates, names, figures and conclusions.")
        if st.button("⌕ Extract Key Information", type="primary", key="extract_information"):
            document_text = "\n\n".join(
                f"[Page {page.get('page', index + 1)}]\n{page.get('text', '')}"
                for index, page in enumerate(pages)
            )
            try:
                ai = get_ai_engine()
                st.session_state.extracted = run_with_progress(
                    "Preparing information extraction...",
                    lambda callback: ai.extract_information(document_text, progress_callback=callback),
                )
                st.toast("Information extracted", icon="✅")
            except Exception as error:
                show_error("Information extraction", error)

        if st.session_state.extracted:
            with st.container(border=True):
                st.markdown("### 🔍 Extracted Information")
                st.markdown(st.session_state.extracted)
            st.download_button(
                "⬇ Download Information", data=st.session_state.extracted,
                file_name="documind_extracted.md", mime="text/markdown", key="download_extracted"
            )
        else:
            st.info("Extracted insights will appear here.")
else:
    st.markdown("### Your AI workspace")
    st.caption("Upload a PDF from the sidebar to unlock your document tools.")
    card1, card2, card3 = st.columns(3)
    with card1:
        with st.container(border=True):
            st.markdown("### 📄")
            st.markdown("**Smart Summaries**")
            st.caption("Turn lengthy documents into organized summaries.")
    with card2:
        with st.container(border=True):
            st.markdown("### 💬")
            st.markdown("**Document Chat**")
            st.caption("Ask questions and find relevant information.")
    with card3:
        with st.container(border=True):
            st.markdown("### 🔍")
            st.markdown("**Insight Extraction**")
            st.caption("Identify important dates, figures and key details.")

st.markdown("""
<div class="footer">✦ DocuMind AI &nbsp; | &nbsp; Built with Python, Gemini AI and Streamlit</div>
""", unsafe_allow_html=True)
