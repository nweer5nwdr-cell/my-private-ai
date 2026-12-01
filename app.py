import os
import io
from operator import itemgetter
import fitz
import docx
import numpy as np
import streamlit as st
from google import genai
from google.genai import types

st.set_page_config(page_title="My Private AI", page_icon="🛡️", layout="centered")

# تحسين الواجهة للهواتف وإخفاء القوائم الزائدة
st.markdown("""
<style>
#MainMenu, footer, header {visibility: hidden;}
.block-container {padding-top: 1.5rem; padding-bottom: 2rem; max-width: 750px;}
.stButton>button {border-radius: 8px; font-weight: bold;}
</style>
""", unsafe_allow_html=True)

st.title("🛡️ My Private AI")
st.write("ارفع ملفاتك واسأل عنها بدلاً من نسخ محتواها إلى أدوات الذكاء الاصطناعي")

st.success("🔒 **Your Files, Your Data** — ملفاتك تبقى في جلستك الخاصة فقط، ولا تُستخدم الملفات لتدريب أي نموذج ذكاء اصطناعي.")

API_KEY = st.secrets.get("GEMINI_API_KEY", "")
if not API_KEY:
    st.error("⚠️ يرجى إضافة مفتاح GEMINI_API_KEY في إعدادات التطبيق (Secrets).")
    st.stop()

client = genai.Client(api_key=API_KEY)

@st.cache_resource
def get_models():
    all_models = [m.name for m in client.models.list()]
    emb = next(m for m in all_models if "embed" in m)
    chats = [m for m in all_models if "gemini" in m and "embed" not in m and "vision" not in m]
    return emb, chats

EMB_MODEL, CHAT_MODELS = get_models()

def get_embedding(text):
    res = client.models.embed_content(model=EMB_MODEL, contents=text)
    return np.array(next(iter(res.embeddings)).values)

def chunk_text(text, chunk_size=500, overlap=80):
    words = text.split()
    chunks = []
    for i in range(0, len(words), chunk_size - overlap):
        chunk = " ".join(words[i:i + chunk_size])
        if len(chunk.strip()) > 15:
            chunks.append(chunk.strip())
    return chunks

def extract_text(uploaded_file):
    _, ext = os.path.splitext(uploaded_file.name)
    ext = ext.lower()
    uploaded_file.seek(0)
    file_bytes = uploaded_file.read()
    pages_data = []

    if ext == ".pdf":
        doc = fitz.open(stream=file_bytes, filetype="pdf")
        for i, page in enumerate(doc):
            txt = page.get_text("text").strip()
            if txt:
                pages_data.append((f"صفحة {i+1}", txt))
        if not pages_data:
            for i in range(min(len(doc), 10)):
                pix = doc[i].get_pixmap(dpi=85)
                img_bytes = pix.tobytes("jpeg")
                for m_name in CHAT_MODELS:
                    try:
                        res = client.models.generate_content(
                            model=m_name,
                            contents=[
                                "استخرج النص العربي الموجود في هذه الصورة بدقة بدون أي إضافات:",
                                types.Part.from_bytes(data=img_bytes, mime_type="image/jpeg")
                            ]
                        )
                        if res.text and len(res.text.strip()) > 15:
                            pages_data.append((f"صفحة مصورة {i+1}", res.text.strip()))
                        break
                    except Exception:
                        continue
    elif ext == ".docx":
        doc = docx.Document(io.BytesIO(file_bytes))
        full_text = "\n".join([p.text for p in doc.paragraphs if p.text.strip()])
        if full_text:
            pages_data.append(("مستند Word", full_text))
    elif ext == ".txt":
        full_text = file_bytes.decode("utf-8", errors="ignore").strip()
        if full_text:
            pages_data.append(("ملف نصي", full_text))
    return pages_data

if "vector_db" not in st.session_state:
    st.session_state.vector_db = []
if "messages" not in st.session_state:
    st.session_state.messages = []
if "processed_files" not in st.session_state:
    st.session_state.processed_files = []

# قسم رفع الملفات
uploaded_files = st.file_uploader("📤 ارفع ملفاتك (PDF, Word, TXT)", accept_multiple_files=True)

if uploaded_files:
    current_names = [f.name for f in uploaded_files]
    if current_names != st.session_state.processed_files:
        with st.spinner("⏳ جاري تجهيز الملفات..."):
            try:
                new_db = []
                for f in uploaded_files:
                    pages_data = extract_text(f)
                    if not pages_data:
                        st.warning(f"⚠️ تعذر قراءة **{f.name}** (ارفع ملف PDF أو Word أو TXT نصي).")
                    for location, text in pages_data:
                        for ch in chunk_text(text):
                            new_db.append({
                                "source": f.name,
                                "location": location,
                                "text": ch,
                                "embedding": get_embedding(ch)
                            })
                st.session_state.vector_db = new_db
                st.session_state.processed_files = current_names
            except Exception as e:
                st.error(f"⚠️ خطأ في قراءة الملف: {str(e)}")

if st.session_state.vector_db:
    st.info(f"✅ جاهز! الملفات المرفوعة ({len(st.session_state.processed_files)}): {', '.join(st.session_state.processed_files)}")

if st.button("🗑️ حذف جميع الملفات والمحادثة", use_container_width=True):
    st.session_state.vector_db = []
    st.session_state.messages = []
    st.session_state.processed_files = []
    st.rerun()

st.divider()

# نموذج سؤال مستقر وسريع جداً على الموبايل (بدلاً من chat_input)
with st.form("ask_form", clear_on_submit=True):
    prompt_input = st.text_input("💬 اكتب سؤالك هنا:", placeholder="اسأل أي سؤال من داخل ملفاتك...")
    submitted = st.form_submit_button("إرسال السؤال ➤", type="primary", use_container_width=True)

if submitted and prompt_input.strip():
    if not st.session_state.vector_db:
        st.warning("⚠️ من فضلك ارفع ملفاً واحداً على الأقل في الأعلى أولاً.")
    else:
        with st.spinner("🔍 جاري البحث في ملفاتك..."):
            try:
                q_emb = get_embedding(prompt_input)
                scored = []
                for item in st.session_state.vector_db:
                    sim = np.dot(q_emb, item["embedding"]) / (np.linalg.norm(q_emb) * np.linalg.norm(item["embedding"]) + 1e-9)
                    scored.append((float(sim), item))
                scored.sort(key=itemgetter(0), reverse=True)
                top_chunks = [item for _, item in scored[:3]]
                
                context_text = "\n\n---\n\n".join([f"[{c['source']} - {c['location']}]:\n{c['text']}" for c in top_chunks])
                full_prompt = f"""أنت مساعد شخصي ذكي اسمك (My Private AI).
أجب على سؤال المستخدم بالاعتماد حصراً وبنسبة 100% على المقاطع المسترجعة من ملفاته أدناه.
قواعد صارمة:
1. لا تستخدم أي معلومات خارجية أو تخمن أي إجابة.
2. إذا لم تكن الإجابة موجودة بوضوح في المقاطع أدناه، يجب أن ترد بهذه الجملة حرفياً فقط:
"لم أجد هذه المعلومة في الملفات التي رفعتها"

المقاطع المسترجعة:
{context_text}

سؤال المستخدم: {prompt_input}"""

                ans = ""
                for m_name in CHAT_MODELS:
                    try:
                        res = client.models.generate_content(model=m_name, contents=full_prompt)
                        ans = res.text.strip()
                        break
                    except Exception:
                        continue

                if not ans or "لم أجد هذه المعلومة في الملفات التي رفعتها" in ans:
                    reply = "لم أجد هذه المعلومة في الملفات التي رفعتها"
                else:
                    sources = list(dict.fromkeys([f"{c['source']} ({c['location']})" for c in top_chunks]))
                    reply = f"{ans}\n\n---\n**📚 Sources:** {' , '.join(sources)}"
                
                st.session_state.messages.insert(0, {"q": prompt_input, "a": reply})
            except Exception as e:
                st.error(f"⚠️ حدث خطأ: {str(e)}")

# عرض الإجابات (الأحدث في الأعلى لسهولة القراءة على الموبايل)
for item in st.session_state.messages:
    with st.container(border=True):
        st.markdown(f"**🙋 سؤالك:** {item['q']}")
        st.markdown(item["a"])
