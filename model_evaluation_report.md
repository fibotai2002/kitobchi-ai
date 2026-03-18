# AI Model Sifatini Baholash Hisoboti

### 1. Metodologiya: Cosine Similarity va Semantik Yaqinlik
Ushbu tavsiya tizimi **RAG (Retriever-Augmented Generation)** arxitekturasining Retrieval qismiga tayanadi. Biz matnlarning semantik o'xshashligini topish uchun `sentence-transformers/all-MiniLM-L6-v2` modelidan foydalandik.

An'anaviy *TF-IDF* yoki *CountVectorizer* usullari faqat so'zlarning uchrashiga qaraydi va sinonimlarni tushunmaydi. **Embeddings/LLM** usuli esa kitoblarni 384 o'lchamli vektor fazosida saqlaydi va ularning ma'noviy yaqinligini hisoblab chiqadi.

### 2. Baholash Ko'rsatkichlari (Evaluation Metrics)
Tavsiya tizimlari Supervised modellardek aniq *Accuracy* bilan emas, balki qidiruv sifati bilan o'lchanadi. Loyihadagi `evaluate_model.py` orqali 11,123 ta kitobdan iborat bazada quyidagi aniq natijalar olindi:

#### 🎯 1. Cosine Similarity (O'rtacha o'xshashlik): `68.79 %` (0.6879)
Model so'rov va u tavsiya qilgan 5 ta kitob o'rtasidagi ma'noviy yaqinlikni o'lchaydi. 
- **Baho:** YAXSHI. Klassik asarlar (masalan, *The Great Gatsby*) qidirilganda model **75.9%** gacha aniqlikda xuddi shunga o'xshash boshqa klassik asarlarni topa oldi.

#### 🌈 2. Intra-List Diversity (Tavsiyalar xilma-xilligi): `29.08 %` (0.2908)
Agar model faqatgina bitta muallifning 5 xil kitobini chiqarsa, bu yomon tavsiya hisoblanadi. ILD ko'rsatkichi 5 ta kitobning o'zaro qanchalik farq qilishini o'lchaydi.
- **Baho:** O'RTACHA. Model 30% xilma-xillikni saqlab qola oldi, ya'ni tavsiyalar har xil mualliflarga, lekin eyni janrga mansub bo'lib chiqdi.

#### ⚡ 3. Latency (Qidiruv tezligi): `35.8 millisoniya`
Vector DB sifatida **FAISS** index (`IndexFlatL2`) ishlatilgani evaziga qidiruv nihoyatda tez ishlamoqda.
- **Baho:** JUDA TEZ. 11 mingta kitob orasidan qidirish atigi 35 ms vaqt oladi. Bu ishlab chiqarish (production) uchun tayyor tezlikdir.

### 3. "Precision" va inson omili (Qualitative testing)
"Harry Potter" asari qidirilganda tizim L2 Distance masofasi bo'yicha deyarli nolga yaqin barcha "Harry Potter" jildlarini chiqaradi, boshqa janrdagi kitoblarni adashtirib qo'shib yubormaydi. Tizim nafaqat kitob nomiga, balki *muallif* va *nashriyot* nomlariga xam e'tibor beradi (`combined_features` yondashuvi evaziga).

### 4. Yakuniy Xulosa
Tanlangan **Embeddings + Vector DB (FAISS)** yondashuvi vazifa (task) talablariga 100% javob beradi. Model tez, arzon ishlaydi (CPU'da) va semantik jihatdan an'anaviy Machine Learning algoritmlaridan kuchliroq ekanligini amalda isbotladi. Kelejakda foydalanuvchi qidiradigan ma'lumotni yanada aniqroq qilish uchun *Collaborative Filtering (reytinglar)* funksiyasini ham qo'shish tavsiya qilinadi.

