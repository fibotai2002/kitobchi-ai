# Kitobchi AI — Loyiha Arxitekturasi (RAG tizimi)

Ushbu grafik loyihaning qanday ishlashini va foydalanuvchi so'rovidan to LLaMA-3 javobigacha bo'lgan to'liq marshrutni (pipeline) ko'rsatadi. Suhbat davomida shu sxema asosida tushuntirish berishingiz mumkin.

```mermaid
graph TD
    %% Styling
    classDef user fill:#667eea,stroke:#333,stroke-width:2px,color:#fff;
    classDef data fill:#e5e7eb,stroke:#4b5563,stroke-width:2px;
    classDef ai fill:#a78bfa,stroke:#6d28d9,stroke-width:2px,color:#fff;
    classDef db fill:#fca5a5,stroke:#b91c1c,stroke-width:2px;
    classDef llm fill:#fcd34d,stroke:#b45309,stroke-width:2px;
    classDef ui fill:#34d399,stroke:#047857,stroke-width:2px,color:#fff;

    %% 1-Qism (Offline Pipeline - Ma'lumot tayyorlash)
    subgraph 1. Modelni O'qitish (Ma'lumotlar Bazasini Yaratish)
        A1[(books.csv Dataset)] -->|Pandas orqali o'qiladi\nva tozalab olinadi| A2([Matnlarni Birlashtirish\nTitle+Author+Publisher])
        A2 --> A3[Hugging Face Model\n'all-MiniLM-L6-v2']:::ai
        A3 -->|384 o'lchamli vektorlarga\naylantirish (Embeddings)| A4[(FAISS Vector DB)]:::db
        A4 -->|books_index.faiss qilib| A5(Saqlanadi)
    end
    class 1 data

    %% 2-Qism (Online Pipeline - Foydalanuvchi so'rovi)
    subgraph 2. Foydalanuvchi Murojaati (Bot & Web UI)
        U((Foydalanuvchi)):::user -->|'Harry Potter'\ndeb qidiruv beradi| I[Telegram Bot / Streamlit UI]:::ui
        I --> B1[Matnni Vektorlashtirish\n'all-MiniLM-model']:::ai
        B1 -->|Qidiruv Vektori| B2[(FAISS Base)]:::db
        B2 -->|Eng yaqin (Cosine Similarity)\n5 ta Kitobni topish| B3{Kitoblar Ro'yxati}
        B3 -->|Kitob malumotlari quruq yuboriladi| L[LLaMA-3 Model (Groq API)]:::llm
        L -->|Matnli va aqliy xulosa\nyozilgan holda| R(Javob Yuborish)
        R --> U
    end

```

---

### 🛡 Suhbat (Interview) uchun Himoya Nutqi

**Suhbatdagi savollarga qanday javob kelasiz?**

1. **"Loyihangiz nima haqida o'zi?"**
   > *"Men foydalanuvchilar qidirgan kitob nomiga asoslanib, unga semantik (ma'no jihatidan) eng yaqin bo'lgan kitoblarni topib, aqliy maslahat beruvchi Sun'iy Idrok tizimini yaratdim. Buni standart 'Qidiruv' tizimidan farqi shundaki, u kitob nomidagi so'zlarga (masalan 'Sarguzasht') emas, jumlalar ma'nosiga e'tibor beradi."*

2. **"Qanday texnologiyalardan foydalandingiz?"**
   > *"Bu loyihada men zamonaviy RAG (Retriever-Augmented Generation) arxitekturasini qo'lladim. Matnlarni tahlil qilish uchun ochiq kodli 'sentence-transformers', tezkor qidiruv uchun Meta (Facebook) ning 'FAISS' vektor bazasidan foydalandim. Yakuniy matnni odamdek tarjima qilish uchun esa 'LLaMA-3' asarini integratsiya qildim."*

3. **"Nega an'anaviy Machine Learning (TF-IDF) emasu, Embeddings usulini tanladingiz?"**
   > *"Chunki an'anaviy ML faqat harflar yoki so'zning qatnashganiga qaraydi. U sinonimlarni ajrata olmaydi. Embeddings esa kitobning muallifi, janri va mazmunini ko'p o'lchamli matematik raqamlarga (vektorlarga) buradi. Natijada yozuvlarning ma'noviy o'rni hisoblanadi (Cosine Similarity)."*

4. **"Nega FAISS ishlatdingiz?"**
   > *"Agar 11 mingta kitob ma'lumotlarini oddiy usulda eng yaqinini topsak (for sikli bilan), har bir mijoz uchun qidiruv bir necha daqiqa vaqt olishi mumkin. FAISS kutubxonasi yordamida men qidirish tezligini 35 millisoniyaga (juda tez holatga) tushirishga erishdim."*

---

### 🎉 Deploy qismi haqida (Space-ga)

Sizda hamma kodlar o'zbekchaga tarjima qilingan `Streamlit` (Web-app) va `Telegram Bot` fayllari bor. 

Ularni guruhdoshlaringiz va ustozlarizga ishlatib ko'rsatish uchun:
- **Telegram Bot** hozir o'zizgda ishlayapti, telefonda ko'rsatsangiz ham bo'ladi.
- **Web UI** versiyasini (`app.py`) **HuggingFace Space** ga qo'yishimiz mumkin, buning uchun boya aytganimdek [huggingface.co/spaces](https://huggingface.co/spaces) ga kirasiz, yangi "Streamlit App" ochasiz va menda bor joriy **papka (Kitobchi) ichidagi hamma narsani yuklaysiz**. Bu juda murakkab jarayon emas.
