import os

# Mac kompyuterlari dagi paralel ishlash muammolari va xatolarni (Segmentation Fault) oldini olish
os.environ["TOKENIZERS_PARALLELISM"] = "false"
os.environ["KMP_DUPLICATE_LIB_OK"] = "TRUE"
os.environ["OMP_NUM_THREADS"] = "1"

import streamlit as st
import pandas as pd
import numpy as np
import faiss
from sentence_transformers import SentenceTransformer

# --- Web sahifa sozlamalari (Nomlari va ikonkani o'rnatish) ---
st.set_page_config(
    page_title="Kitobchi AI — Aqlli Kitob Tavsiyasi",
    page_icon="📚",
    layout="wide"
)

# --- Dizayn qismi (CSS kodlari yordamida sayt elementlarini chiroyli qilish) ---
st.markdown("""
<style>
@import url('https://fonts.googleapis.com/css2?family=Inter:wght@300;400;600;700&display=swap');

html, body, [class*="css"] {
    font-family: 'Inter', sans-serif;
}

.main { background-color: #0f1117; }

.sarlavha {
    font-size: 3rem;
    font-weight: 700;
    background: linear-gradient(135deg, #667eea 0%, #764ba2 100%);
    -webkit-background-clip: text;
    -webkit-text-fill-color: transparent;
    text-align: center;
    margin-bottom: 0.5rem;
}
.qisqacha_izoh {
    text-align: center;
    color: #9ca3af;
    font-size: 1.1rem;
    margin-bottom: 2.5rem;
}

.stTextInput > div > div > input {
    background-color: #1e2130;
    border: 2px solid #374151;
    border-radius: 12px;
    color: white;
    font-size: 1.05rem;
    padding: 0.75rem 1rem;
    transition: border-color 0.2s;
}
.stTextInput > div > div > input:focus {
    border-color: #667eea;
    box-shadow: 0 0 0 3px rgba(102, 126, 234, 0.2);
}

.kitob_kartasi {
    background: linear-gradient(135deg, #1e2130 0%, #252a40 100%);
    border-radius: 16px;
    padding: 1.4rem 1.6rem;
    margin-bottom: 1rem;
    border: 1px solid #2d3348;
    border-left: 4px solid #667eea;
    transition: transform 0.2s, box-shadow 0.2s;
}
.kitob_kartasi:hover {
    transform: translateY(-3px);
    box-shadow: 0 8px 24px rgba(102, 126, 234, 0.15);
}
.kitob_nomi {
    font-size: 1.15rem;
    font-weight: 700;
    color: #e2e8f0;
    margin-bottom: 0.4rem;
}
.kitob_malumoti { color: #9ca3af; font-size: 0.9rem; line-height: 1.8; }
.burchakdagi_belgi {
    display: inline-block;
    padding: 2px 10px;
    border-radius: 999px;
    font-size: 0.78rem;
    font-weight: 600;
    margin-right: 6px;
}
.belgi-reyting { background: #2d4a22; color: #86efac; }
.belgi-oxshashlik    { background: #1e3a5f; color: #93c5fd; }

.stButton > button {
    width: 100%;
    height: 3.2rem;
    border-radius: 12px;
    background: linear-gradient(135deg, #667eea, #764ba2);
    color: white;
    font-weight: 700;
    font-size: 1rem;
    border: none;
    cursor: pointer;
    transition: opacity 0.2s;
}
.stButton > button:hover { opacity: 0.88; }

.statistika_qutisi {
    background: #1e2130;
    border-radius: 12px;
    padding: 1rem 1.4rem;
    text-align: center;
    border: 1px solid #2d3348;
}
.st_raqam { font-size: 1.8rem; font-weight: 700; color: #667eea; }
.st_matn { font-size: 0.82rem; color: #9ca3af; }

footer { visibility: hidden; }
</style>
""", unsafe_allow_html=True)


# --- Resurslarni tizimga yuklash (st.cache orqali sayt yangilanganda bazani qayta yuklamaymiz) ---
@st.cache_resource
def suniy_idrok_resurslarini_yuklash():
    suniy_idrok_modeli = SentenceTransformer('all-MiniLM-L6-v2')
    
    # Fayllar mavjudligini tekshiramiz
    if os.path.exists('books_index.faiss') and os.path.exists('books_data.pkl'):
        # FAISS bazasi (faqat raqamlar – vektorlar saqlanadi)
        vektor_bazasi = faiss.read_index('books_index.faiss')
        # Pandas ma'lumotlar bazasi (kitob nomlari, avtorlar)
        kitoblar_jadvali = pd.read_pickle('books_data.pkl')
        return suniy_idrok_modeli, vektor_bazasi, kitoblar_jadvali
    return suniy_idrok_modeli, None, None


# Modellar va ma'lumotlarni o'zlashtiramiz
suniy_idrok_modeli, vektor_bazasi, kitoblar_jadvali = suniy_idrok_resurslarini_yuklash()

# --- Asosiy qism (Xuddi web-sayt sarlavhasi kabi) ---
st.markdown('<div class="sarlavha">📚 Kitobchi AI</div>', unsafe_allow_html=True)
st.markdown('<div class="qisqacha_izoh">O\'zingizga yoqqan kitob nomini kiriting — Sun\'iy Idrok (AI) sizga o\'xshashlarini topadi</div>', unsafe_allow_html=True)

# --- Sayt statistikalari panel qismi ---
if kitoblar_jadvali is not None:
    ustun_1, ustun_2, ustun_3 = st.columns(3)
    with ustun_1:
        st.markdown(f'<div class="statistika_qutisi"><div class="st_raqam">{len(kitoblar_jadvali):,}</div><div class="st_matn">📖 Kitoblar soni</div></div>', unsafe_allow_html=True)
    with ustun_2:
        st.markdown(f'<div class="statistika_qutisi"><div class="st_raqam">{kitoblar_jadvali["authors"].nunique():,}</div><div class="st_matn">✍️ Mualliflar</div></div>', unsafe_allow_html=True)
    with ustun_3:
        st.markdown(f'<div class="statistika_qutisi"><div class="st_raqam">{round(kitoblar_jadvali["average_rating"].mean(), 2)}</div><div class="st_matn">⭐ O\'rtacha reyting</div></div>', unsafe_allow_html=True)

st.markdown("---")

# --- Xatolik yuz bersa ekranga matn chiqarish ---
if vektor_bazasi is None:
    st.error("⚠️ Diqqat: Vektor bazasi topilmadi! Iltimos bazani yaratish uchun avval terminalda `python3 train_model.py` ni ishga tushiring.")
    st.stop()

# --- Qidiruv satri qismi ---
kiritish_ustuni, tugma_ustuni = st.columns([4, 1])
with kiritish_ustuni:
    qidiruv_matni = st.text_input(
        "",
        placeholder="Masalan: Garri Potter, Dengiz va Chol, Atomic Habits...",
        label_visibility="collapsed",
        key="qidiruv_qutisi"
    )
with tugma_ustuni:
    qidirish_tugmasi_bosildi = st.button("🔍 Qidirish")

# --- Natijalarni ko'rsatish ---
if qidirish_tugmasi_bosildi and qidiruv_matni:
    with st.spinner("Sun'iy Idrok o'xshash kitoblarni qidiryapti..."):
        
        # 1. Foydalanuvchi qidirgan so'zni RAG usuli uchun vektor raqamlarga aylantiramiz
        suhbat_vektori = suniy_idrok_modeli.encode([qidiruv_matni], normalize_embeddings=True).astype('float32')
        eng_oxshashlar_soni = 6 # (Eng yuqori bittasi odatda qidirilgan narsaning o'zi bo'ladi)
        
        # 2. Baza ichidan qidirib masofalarni va ketma-ketlik indekslarini olamiz
        masofalar, indekslar = vektor_bazasi.search(suhbat_vektori, eng_oxshashlar_soni)

    st.subheader(f"🎯 \"{qidiruv_matni}\" kitobi uchun tanlangan tavsiyalar:")

    # Kitoblarni chiroyli tarzda (HTML/CSS yordamida) ko'rsatamiz
    korsatilgan_soni = 0
    for orin, (indeks, masofa) in enumerate(zip(indekslar[0], masofalar[0])):
        if indeks == -1 or korsatilgan_soni >= 5:
            break
            
        kitob = kitoblar_jadvali.iloc[indeks]
        
        # Qanchalik mos ekanligini foyiz hisobida aniqlaymiz (Masofa o'lchovi teskari olinib, foyizga buriladi)
        oxshashlik_foyizi = max(0, round((1 - masofa / 2) * 100))

        st.markdown(f"""
        <div class="kitob_kartasi">
            <div class="kitob_nomi">#{orin+1}  {kitob['title']}</div>
            <div class="kitob_malumoti">
                ✍️ {kitob['authors']} &nbsp;|&nbsp; 🏢 Nashriyot: {kitob['publisher']}
            </div>
            <br>
            <span class="burchakdagi_belgi belgi-reyting">⭐ Reyting: {kitob['average_rating']}</span>
            <span class="burchakdagi_belgi belgi-oxshashlik">🎯 {oxshashlik_foyizi}% o'xshash</span>
        </div>
        """, unsafe_allow_html=True)
        korsatilgan_soni += 1

elif qidirish_tugmasi_bosildi and not qidiruv_matni:
    st.warning("Iltimos, avval biror kitob nomini yozing.")

# --- Saytning eng pastki qismi (Footer) ---
st.markdown("---")
st.markdown(
    "<div style='text-align:center; color:#4b5563; font-size:0.85rem;'>"
    "Loyha muallifi: Abdulvosit · RAG (Embeddings + FAISS) Texnologiyasi asosida qurildi."
    "</div>",
    unsafe_allow_html=True
)
