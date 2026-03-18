---
title: Kitobchi AI - Book Recommendation System
emoji: 📚
colorFrom: indigo
colorTo: purple
sdk: streamlit
sdk_version: 1.31.0
app_file: app.py
pinned: false
license: mit
---

# 📚 Kitobchi AI - Aqlli Kitob Tavsiya Tizimi

Ushbu loyiha foydalanuvchilarga o'zlari yoqtirgan kitoblariga o'xshash yangi kitoblarni tavsiya qiladi.

## 🚀 Texnologiyalar
- **Embeddings**: `sentence-transformers` (all-MiniLM-L6-v2)
- **Vector DB**: `FAISS`
- **UI**: `Streamlit`
- **Logic**: RAG (Retriever-Augmented Generation) yondashuvi (faqat retrieval qismi)

## 🛠 O'rnatish
Agar lokal ishga tushirmoqchi bo'lsangiz:
```bash
pip install -r requirements.txt
python3 train_model.py
streamlit run app.py
```

## 📊 Dataset
Dataset: [Goodreads Books API (Kaggle)](https://www.kaggle.com/datasets/imtkaggleteam/book-recommendation-good-book-api)
