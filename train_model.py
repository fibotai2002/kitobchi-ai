import pandas as pd
import numpy as np
from sentence_transformers import SentenceTransformer
import faiss
import os

def modelni_oqitish_va_saqlash():
    print("🚀 Ma'lumotlarni o'qish boshlandi...")
    # Datasetni o'qish
    try:
        malumotlar_jadvali = pd.read_csv('books.csv', on_bad_lines='skip')
    except Exception as xato:
        print(f"❌ Xatolik: books.csv faylini o'qib bo'lmadi: {xato}")
        return

    # Kerakli ustunlarni ajratib olamiz va bo'sh joylarni tozalaymiz
    malumotlar_jadvali = malumotlar_jadvali[['title', 'authors', 'publisher', 'average_rating']].dropna()

    # Qidiruv uchun barcha kerakli matnlarni bitta ustunga birlashtiramiz
    malumotlar_jadvali['birlashtirilgan_matn'] = malumotlar_jadvali['title'] + " " + malumotlar_jadvali['authors'] + " " + malumotlar_jadvali['publisher']

    print(f"📊 Jami kitoblar soni: {len(malumotlar_jadvali)}")
    
    print("🧠 So'zlarni vektorga (embeddings) o'girish boshlandi... (Bu biroz vaqt oladi)")
    suniy_idrok_modeli = SentenceTransformer('all-MiniLM-L6-v2')
    vektorlar = suniy_idrok_modeli.encode(malumotlar_jadvali['birlashtirilgan_matn'].tolist(), show_progress_bar=True)
    
    print("✅ Vektorlar tayyor! Ularning o'lchami:", vektorlar.shape)

    # FAISS Vektor Bazasini yaratish (Tezkor qidiruv uchun)
    vektor_olchami = vektorlar.shape[1]
    qidiruv_indeksi = faiss.IndexFlatL2(vektor_olchami)
    qidiruv_indeksi.add(np.array(vektorlar).astype('float32'))

    # Fayllarni diskka saqlash
    print("💾 Fayllar saqlanmoqda (books_index.faiss va books_data.pkl)...")
    faiss.write_index(qidiruv_indeksi, "books_index.faiss")
    malumotlar_jadvali.to_pickle("books_data.pkl")
    
    print("🎉 Hammasi tayyor! Endi klaviatura orqali 'streamlit run app.py' ni ishga tushirishingiz mumkin.")

if __name__ == "__main__":
    modelni_oqitish_va_saqlash()
