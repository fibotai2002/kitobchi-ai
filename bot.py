import os
from dotenv import load_dotenv

load_dotenv()

# Mac tizimidagi xatolarni (Segmentation Fault) oldini olish
os.environ["TOKENIZERS_PARALLELISM"] = "false"
os.environ["KMP_DUPLICATE_LIB_OK"] = "TRUE"
os.environ["OMP_NUM_THREADS"] = "1"

import logging
import asyncio
from concurrent.futures import ThreadPoolExecutor
import pandas as pd
import numpy as np
import faiss
from sentence_transformers import SentenceTransformer
from aiogram import Bot, Dispatcher, F
from aiogram.filters import Command
from aiogram.types import Message
from groq import Groq

# --- Asosiy Sozlamalar ---
TELEGRAM_BOT_TOKENI = os.getenv('TELEGRAM_BOT_TOKEN', '')
if not TELEGRAM_BOT_TOKENI:
    raise ValueError("TELEGRAM_BOT_TOKEN muhit o'zgaruvchisi topilmadi!")

logging.basicConfig(level=logging.INFO, format='%(asctime)s - %(levelname)s - %(message)s')

# Groq mijozi (Sun'iy irodk LLaMA-3 ga ulanish uchu)
groq_api_key = os.getenv('GROQ_API_KEY', '')
if not groq_api_key:
    raise ValueError("GROQ_API_KEY muhit o'zgaruvchisi topilmadi!")

suniy_idrok_api_mijozi = Groq(api_key=groq_api_key)

# --- Resurslarni tizimga yuklash (Dastur yonganda 1 marta bajariladi) ---
logging.info("🚀 AI Modellari va ma'lumotlar yuklanmoqda...")
matn_modeli = SentenceTransformer('all-MiniLM-L6-v2')

# Bazani tekshirish
if os.path.exists('books_index.faiss') and os.path.exists('books_data.pkl'):
    qidiruv_bazasi = faiss.read_index('books_index.faiss')
    kitoblar_jadvali = pd.read_pickle('books_data.pkl')
    logging.info(f"✅ Baza tayyor! Bazasida jami {len(kitoblar_jadvali)} ta kitob bor.")
else:
    logging.error("❌ Xatolik: Kitoblar bazasi topilmadi (books_index.faiss)!")
    exit(1)

# Mac kompyuterida model qotib qolmasligi uchun "Ishchilar oqimi"
vazifalar_oqimi = ThreadPoolExecutor(max_workers=1)

# --- Telegram Bot obyektlari ---
telegram_bot = Bot(token=TELEGRAM_BOT_TOKENI)
xabarlar_tarqatuvchi = Dispatcher()


def oyna_orqali_qidirish(qidiruv_sozi: str, qancha_kitob_kerak: int = 5) -> list[dict]:
    """
    Kiritilgan so'zni vektor (raqamlar) qilib, eng yaqin kitoblarni topadi.
    """
    suhbat_vektori = matn_modeli.encode([qidiruv_sozi], normalize_embeddings=True).astype('float32')
    masofalar, indekslar = qidiruv_bazasi.search(suhbat_vektori, qancha_kitob_kerak)
    
    natijalar = []
    # Topilgan indekslar bo'yicha kitob ma'lumotlarini bazadan (pandas'dan) sug'urib olamiz
    for i, qator_nomeri in enumerate(indekslar[0]):
        if qator_nomeri == -1: 
            continue
        kitob_malumoti = kitoblar_jadvali.iloc[qator_nomeri]
        
        natijalar.append({
            'nomi': kitob_malumoti['title'],
            'avtor': kitob_malumoti['authors'],
            'nashriyot': kitob_malumoti['publisher'],
            'reyting': kitob_malumoti['average_rating'],
            'oxshashligi': float(round(1 - masofalar[0][i] / 2, 2))  # 0 dan 1 gacha aniqlik
        })
    return natijalar


async def suniy_idroq_xabari(qidiruv_sozi: str, kitoblar_royxati: list[dict]) -> str:
    """
    LLaMA parametri orqali topilgan kitoblar ustida insondek tahlil yozish uchun.
    """
    buyurtma_xati = f"Siz 'Kitobchi' nomli aqlli o'zbek kutubxonachisiz. Foydalanuvchi '{qidiruv_sozi}' kitobiga o'xshash asarlarni so'radi. Men kutubxonadan mana bu 5 ta kitobni olib keldim:\n"
    
    for tartib_raqami, kitob in enumerate(kitoblar_royxati, 1):
        buyurtma_xati += f"{tartib_raqami}. {kitob['nomi']} (Muallif: {kitob['avtor']}, Reytingi: {kitob['reyting']})\n"
    
    buyurtma_xati += "\nIltimos, endi ushbu kitoblar haqida chiroyli va qiziqarli o'zbek tilida qisqacha tavsiya yozib bering. Hech qanday mantiqsiz so'z qo'shmang va ro'yxatni raqamlab bering. Faqat O'zbek tilida javob qo'ytaring."

    try:
        javob = suniy_idrok_api_mijozi.chat.completions.create(
            messages=[{"role": "user", "content": buyurtma_xati}],
            model="llama3-8b-8192", 
            temperature=0.7,
        )
        return javob.choices[0].message.content
    except Exception as xato:
        logging.error(f"LLaMA xatosi: {xato}")
        # Agar API bo'glanishda muammo bo'lsa, xatolik qaytarmay standart ro'yxatni beramiz
        zaxira_javob = "📚 *Sizga tavsiya etiladigan kitoblar:*\n\n"
        for i, kitob in enumerate(kitoblar_royxati, 1):
            zaxira_javob += f"*{i}. {kitob['nomi']}*\n   👤 {kitob['avtor']}\n   ⭐ Reyting: {kitob['reyting']}\n\n"
        return zaxira_javob


# --- Telegram Komandalar ---

@xabarlar_tarqatuvchi.message(Command("start"))
async def start_komandasi(xabar: Message):
    await xabar.answer(
        "📚 *Assalomu alaykum! Men Kitobchi Tavsiya Botiman.*\n\n"
        "Menga birorta o'zingizga yoqqan kitob nomini yozing.\n"
        "AI modelimiz (Llama 3) sizga unga o'xshash eng zo'r kitoblarni topadi va chiroyli tushuntirib beradi! ✨\n\n"
        "💡 *Masalan:* Harry Potter, O'tgan kunlar, Atomic Habits...",
        parse_mode="Markdown"
    )


@xabarlar_tarqatuvchi.message(Command("help"))
async def yordam_komandasi(xabar: Message):
    await xabar.answer(
        "🆘 *Yordam*\n\n"
        "Siz shunchaki o'qigan yoki eshitgan kitobingiz nomini yozasiz, "
        "men esa ma'lumotlar bazasidan qarab huddi o'sha janr va mantiqdagi eng mashhur 5 ta kitobni sizga ulashaman.\n\n"
        "/start — Boshlash\n",
        parse_mode="Markdown"
    )


@xabarlar_tarqatuvchi.message(F.text)
async def kitoblarni_tavsiya_etish(xabar: Message):
    izlanayotgan_matn = xabar.text.strip()

    if len(izlanayotgan_matn) < 2:
        await xabar.answer("✏️ Iltimos, kitob nomini to'liqroq yozing.")
        return

    # Foydalanuvchiga kutish xabari
    kutish_xati = await xabar.answer("🧠 Sun'iy Idrok bazani qidirmoqda va tahlil qilmoqda... Kuting...")

    try:
        # 1-qadam: Bazadan 5ta eng o'xshash kitobni olib kelish (parallel ravishda qotishni oldini olish uchun)
        asinxron_oqim = asyncio.get_event_loop()
        olingan_kitoblar = await asinxron_oqim.run_in_executor(vazifalar_oqimi, oyna_orqali_qidirish, izlanayotgan_matn)

        if not olingan_kitoblar:
            await kutish_xati.edit_text("😔 Afsuski, bazada bunday yo'nalishdagi kitob topilmadi. Boshqacha nom bilan urinib ko'ring.")
            return

        # 2-qadam: LLaMA ga maktub jo'natib, tahliliy javob yozdirish
        llama_yozgan_matn = await suniy_idroq_xabari(izlanayotgan_matn, olingan_kitoblar)

        await kutish_xati.edit_text(llama_yozgan_matn, parse_mode="Markdown")

    except Exception as muammo:
        logging.error(f"Xatolik ro'y berdi: {muammo}", exc_info=True)
        await kutish_xati.edit_text("😔 Serverda kichkina nosozlik ketti. Iltimos qaytadan urinib ko'ring.")


# --- Dasturni ishga tushiruvchi qism ---
async def botni_yurgizish():
    logging.info("🤖 Bot ishlamoqda... Llama-3 kutib olinmoqda!")
    await xabarlar_tarqatuvchi.start_polling(telegram_bot, allowed_updates=xabarlar_tarqatuvchi.resolve_used_update_types())


if __name__ == "__main__":
    asyncio.run(botni_yurgizish())
