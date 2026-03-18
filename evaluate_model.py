"""
==========================================
 Kitob Tavsiya Tizimi — Model Baholash Skripti
==========================================
Bu skript tavsiya tizimimizni quyidagi ko'rsatkichlar asosida baholaydi:
  1. Cosine Similarity (o'rtacha o'xshashlik darajasi)
  2. Intra-List Diversity (tavsiyalar qanchalik xilma-xil)
  3. Coverage (bazaning qancha qismi tavsiya sifatida ishlatilishi mumkin)
  4. Qidiruv tezligi (millisoniyalarda)
"""

import os
os.environ["TOKENIZERS_PARALLELISM"] = "false"
os.environ["KMP_DUPLICATE_LIB_OK"] = "TRUE"
os.environ["OMP_NUM_THREADS"] = "1"

import time
import pickle
import numpy as np
import faiss
import pandas as pd
from sentence_transformers import SentenceTransformer
from sklearn.metrics.pairwise import cosine_similarity

print("=" * 58)
print("  KITOB TAVSIYA TIZIMI — MODEL BAHOLASH NATIJASI")
print("=" * 58)

# --- Resurslarni yuklash ---
print("\n📦 Resurslar yuklanmoqda...")
model = SentenceTransformer('all-MiniLM-L6-v2')
index = faiss.read_index('books_index.faiss')
df = pd.read_pickle('books_data.pkl')
print(f"✅ Baza yuklandi: {len(df):,} ta kitob\n")

# --- Test so'rovlar to'plami ---
# Biz turli janrlardagi kitoblarni qidirib, natijalarni tahlil qilamiz
test_queries = [
    "Harry Potter and the Sorcerer's Stone",   # Fantasy
    "The Alchemist",                            # Adventure / Self-help
    "1984",                                     # Dystopian
    "To Kill a Mockingbird",                    # Classic Fiction
    "The Great Gatsby",                         # Classic Fiction
    "Dune",                                     # Sci-Fi
    "The Da Vinci Code",                        # Thriller / Mystery
]

k = 5   # Har bir so'rov uchun 5 ta tavsiya

all_similarities = []
all_diversities  = []
all_latencies    = []
unique_books     = set()

print(f"{'─'*58}")
h1 = "QIDIRUV SO'ROVI"
h2 = "O'RT. O'XSHSH"
h3 = "XILMA-XIL"
print(f"{h1:<35} {h2:>10} {h3:>10}")
print(f"{'─'*58}")

for query in test_queries:
    # --- Tezlikni o'lchash ---
    t0 = time.perf_counter()
    query_vec = model.encode([query], normalize_embeddings=True).astype('float32')
    distances, indices = index.search(query_vec, k)
    latency_ms = (time.perf_counter() - t0) * 1000

    # --- Topilgan kitob vektorlarini ajratib olamiz ---
    result_indices = indices[0]
    result_vecs    = np.array([
        model.encode([df.iloc[i]['combined_features']], normalize_embeddings=True)[0]
        for i in result_indices if i != -1
    ])

    # 1. Cosine Similarity — query bilan tavsiyalar o'rtasidagi o'rtacha yaqinlik
    sims = cosine_similarity(query_vec, result_vecs)[0]
    avg_sim = float(np.mean(sims))
    all_similarities.append(avg_sim)

    # 2. Intra-List Diversity — tavsiyalar o'zaro qanchalik farqli
    # Agar 1 ga yaqin bo'lsa — hammasi bir xil kitob (yomon)
    # Agar 0 ga yaqin bo'lsa — juda xilma-xil (yaxshi)
    pairwise = cosine_similarity(result_vecs)
    upper    = pairwise[np.triu_indices(len(result_vecs), k=1)]
    diversity = float(1 - np.mean(upper)) if len(upper) > 0 else 0.0
    all_diversities.append(diversity)

    # Coverage uchun indekslarni yig'amiz
    unique_books.update(result_indices.tolist())

    all_latencies.append(latency_ms)

    print(f"  {query[:33]:<33} {avg_sim:>9.3f}  {diversity:>9.3f}")

# --- Umumiy ko'rsatkichlar ---
print(f"{'─'*58}")
print(f"\n📊 YAKUNIY KO'RSATKICHLAR")
print(f"{'─'*58}")

avg_similarity = np.mean(all_similarities)
avg_diversity  = np.mean(all_diversities)
coverage_pct   = len(unique_books) / len(df) * 100
avg_latency    = np.mean(all_latencies)
min_latency    = np.min(all_latencies)
max_latency    = np.max(all_latencies)

print(f"  🎯 O'rtacha Cosine Similarity : {avg_similarity:.4f}  (0-1; 1 eng yaxshi)")
print(f"  🌈 O'rtacha ILD (Xilma-Xillik): {avg_diversity:.4f}  (0-1; 1 eng xilma-xil)")
print(f"  📚 Coverage                    : {coverage_pct:.2f}% ({len(unique_books)} ta unikal tavsiya, jami {len(df):,} ta kitob)")
print(f"  ⚡ O'rtacha qidiruv tezligi   : {avg_latency:.1f} ms")
print(f"     (min: {min_latency:.1f} ms | max: {max_latency:.1f} ms)")

print(f"\n{'─'*58}")
print("  BAHO:")
if avg_similarity >= 0.70:
    print("  ✅ O'xshashlik: A'LO — Model semantik jihatdan juda aniq")
elif avg_similarity >= 0.50:
    print("  🟡 O'xshashlik: YAXSHI — Model qoniqarli darajada ishlaydi")
else:
    print("  🔴 O'xshashlik: PAST — Koproq ma'lumot yoki yaxshiroq model kerak")

if avg_diversity >= 0.30:
    print("  ✅ Xilma-Xillik: YAXSHI — Tavsiyalar takrorlanmaydi")
else:
    print("  🟡 Xilma-Xillik: O'RTACHA — Ba'zi tavsiyalar o'xshash bo'lishi mumkin")

if avg_latency < 100:
    print("  ✅ Tezlik: JUDA TEZ — Real-time foydalanish uchun ideal")
elif avg_latency < 500:
    print("  🟡 Tezlik: QABUL QILINADI — Ish uchun yetarli tez")
else:
    print("  🔴 Tezlik: SEKIN — Optimallashtirish talab etiladi")

print(f"{'─'*58}\n")
