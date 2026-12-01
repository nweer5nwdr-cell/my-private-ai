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

st.title("🛡️ My Private AI")
st.subheader("ارفع ملفاتك واسأل عنها بدلاً من نسخ محتواها إلى أدوات الذكاء الاصطناعي")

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
            for i in range(min(len(doc), 15)):
                pix = doc[i].get_pixmap(dpi=120)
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
    elif ext in [".jpg", ".jpeg", ".png"]:
        mime = "image/png" if ext == ".png" else "image/jpeg"
        for m_name in CHAT_MODELS:
            try:
                res = client.models.generate_content(
                    model=m_name,
                    contents=[
                        "استخرج النص الموجود في هذه الصورة بدقة بدون أي إضافات:",
                        types.Part.from_bytes(data=file_bytes, mime_type=mime)
                    ]
                )
                if res.text and len(res.text.strip()) > 10:
                    pages_data.append(("صورة مرفوعة", res.text.strip()))
                break
            except Exception:
                continue
    return pages_data

if "vector_db" not in st.session_state:
    st.session_state.vector_db = []
if "messages" not in st.session_state:
    st.session_state.messages = []
if "processed_files" not in st.session_state:
    st.session_state.processed_files = []

uploaded_files = st.file_uploader("📤 Upload Files (PDF, Word, TXT)", accept_multiple_files=True)

if st.button("🗑️ حذف جميع الملفات والمحادثة", use_container_width=True):
    st.session_state.vector_db = []
    st.session_state.messages = []
    st.session_state.processed_files = []
    st.rerun()

if uploaded_files:
    current_names = [f.name for f in uploaded_files]
    if current_names != st.session_state.processed_files:
        with st.spinner("⏳ جاري قراءة الملفات وبناء قاعدة المعرفة (RAG)..."):
            try:
                new_db = []
                for f in uploaded_files:
                    pages_data = extract_text(f)
                    if not pages_data:
                        st.warning(f"⚠️ الملف **{f.name}** فارغ أو صيغته غير مدعومة (يرجى رفع PDF أو DOCX أو TXT).")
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
                st.error(f"⚠️ حدث خطأ أثناء معالجة الملف: {str(e)}")

if st.session_state.vector_db:
    st.info(f"✅ جاهز للأسئلة! الملفات النشطة ({len(st.session_state.processed_files)}): {', '.join(st.session_state.processed_files)}")

for msg in st.session_state.messages:
    with st.chat_message(msg["role"]):
        st.markdown(msg["content"])

if prompt_input := st.chat_input("اكتب سؤالك هنا حول محتوى ملفاتك..."):
    st.session_state.messages.append({"role": "user", "content": prompt_input})
    with st.chat_message("user"):
        st.markdown(prompt_input)

    with st.chat_message("assistant"):
        if not st.session_state.vector_db:
            reply = "⚠️ من فضلك ارفع ملفاً واحداً على الأقل من زر **Upload Files** في الأعلى أولاً."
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
                except Exception as e:
                    reply = f"⚠️ حدث خطأ أثناء البحث: {str(e)}"
        st.markdown(reply)
        st.session_state.messages.append({"role": "assistant", "content": reply})
