"""Lokal sağlayıcı (Aşama 0): bulut ve kota olmadan, GPU gerektirmeden çalışan hazır açık modeller.

  Diyalog (asistan + müşteri) : Ollama üzerinden lokal LLM (varsayılan qwen2.5:3b), JSON şemalı çıktı
  Ses -> metin                : faster-whisper (CPU, int8)
  Sesten duygu                : wav2vec2 tabanlı konuşma duygu modeli (varsayılan superb/wav2vec2-base-superb-er)
  Metinden duygu              : Türkçe BERT duygu (sentiment) modeli (varsayılan savasy/bert-base-turkish-sentiment-cased)
  Churn niyeti ve konu        : anahtar kelime kuralları (Aşama 2'de BERTurk çok görevli modelle değiştirilecek)
  Seslendirme                 : Piper (Türkçe sesler), tonlama hız/ses yüksekliği/perde ile

Modeller ilk kullanımda Hugging Face'ten indirilir ve önbelleğe alınır (sonraki açılışlar internetsiz çalışır).
Bütün model adları .env / ortam değişkenleriyle değiştirilebilir (bkz. README).
"""
from __future__ import annotations

import io
import json
import os
import re
import threading
import time
import urllib.error
import urllib.request
import wave
from pathlib import Path

import numpy as np
from pydantic import BaseModel

# Hugging Face'in "Xet" indirme protokolü ayrı sunuculara gidiyor; kurumsal proxy'lerde sorun çıkarabildiği için
# klasik HTTP indirmeyi kullan (kullanıcı isterse HF_HUB_DISABLE_XET=0 ile açabilir).
os.environ.setdefault("HF_HUB_DISABLE_XET", "1")
os.environ.setdefault("HF_HUB_DISABLE_SYMLINKS_WARNING", "1")   # Windows'ta zararsız ama kalabalık uyarı

OLLAMA_URL = os.getenv("OLLAMA_URL", "http://localhost:11434").rstrip("/")
# İsteğe bağlı OpenAI-uyumlu hızlı LLM uç noktası (Groq, Cerebras, Gemini OpenAI, vLLM, llama-server, evdeki RTX 3070
# ya da şirket içi sunucu). Verilirse ses analizi (Whisper, ince ayarlı emotion2vec+, BERT) ve Piper lokalde kalır,
# yalnızca diyalog üretimi bu uç noktaya gider.
OPENAI_URL = os.getenv("LOKAL_OPENAI_URL", "").strip().rstrip("/")
OPENAI_KEY = os.getenv("LOKAL_OPENAI_KEY", "").strip()
OPENAI_MODEL = os.getenv("LOKAL_OPENAI_MODEL", "").strip()
# Hız için asistan ve müşterinin ayrı önbellek kullanması gerekiyor (OLLAMA_NUM_PARALLEL=2). Ortam değişkenini
# kullanıcıya ayarlatmak yerine uygulama, bu ayarla kendi Ollama sunucusunu ayrı bir portta başlatır (modeller aynı
# klasörden okunur, yeniden indirilmez). Kapatmak için .env: LOKAL_OZEL_OLLAMA=0, ya da OLLAMA_URL'yi kendin ver.
PRIVATE_OLLAMA = os.getenv("LOKAL_OZEL_OLLAMA", "1") == "1" and not os.getenv("OLLAMA_URL") and not OPENAI_URL
PRIVATE_PORT = int(os.getenv("LOKAL_OZEL_OLLAMA_PORT", "11435"))
USE_VULKAN = os.getenv("LOKAL_VULKAN", "0").strip() == "1"
_private_proc = None
# Testte qwen2.5:3b Türkçede rolleri karıştırıp yer tutucular ("[adres]") yazdı; gemma3:4b çok daha tutarlı.
LLM_MODEL = OPENAI_MODEL or os.getenv("LOKAL_LLM", "gemma3:4b")
CUSTOMER_LLM_MODEL = os.getenv("LOKAL_MUSTERI_LLM", "").strip() or LLM_MODEL
ACTIVE_LLM_SPEC = f"api:{OPENAI_MODEL}" if OPENAI_URL else f"ollama:{LLM_MODEL}"
ACTIVE_TEXT_ENGINE = os.getenv("LOKAL_METIN_MOTOR", "standart").strip().lower()
BILGE_EMBED_MODEL = os.getenv("LOKAL_BILGE_EMBED", "hf.co/risorc/risorc-Bilge-embedding-1B-GGUF:Q4_K_M").strip()
BILGE_CHAT_MODEL = os.getenv("LOKAL_BILGE_CHAT", "hf.co/DenizDius/Bilge-9B-Talimat-GGUF:Q4_K_M").strip()
OLLAMA_NUM_THREAD = int(os.getenv("LOKAL_OLLAMA_THREAD", "10"))
REMOTE_URL = os.getenv("LOKAL_COLAB_URL", "").strip().rstrip("/")
REMOTE_MODEL = os.getenv("LOKAL_COLAB_MODEL", "bilge-9b-talimat").strip() or "bilge-9b-talimat"
REMOTE_KEY = os.getenv("LOKAL_COLAB_KEY", "").strip()
NUM_CTX = int(os.getenv("LOKAL_NUM_CTX", "2048"))
NUM_PREDICT = int(os.getenv("LOKAL_NUM_PREDICT", "180"))
ALLOW_THINK = os.getenv("LOKAL_THINK", "0").strip() == "1"
WHISPER_MODEL = os.getenv("LOKAL_WHISPER", "small")
# Ses duygu modeli. Aşama 1 karşılaştırmasında (TurEV-DB, Türkçe, konuşmacı-dışarıda) emotion2vec+ base hazır hâliyle
# 4 duyguda UAR 0,79, valens AUC 0,90, uyarılma AUC 0,95; eski superb modeli UAR 0,27, valens AUC 0,46 (şanstan kötü).
# Eski modele dönmek için: LOKAL_SES_DUYGU=superb/wav2vec2-base-superb-er
# Örnekleme ayarları (Türkçe kalite deneyiyle belirlendi, bkz. README "Türkçe kalitesi")
# Tekrar cezası Türkçede ekleri ("-ım", "-de", "-ı") cezalandırıp garip ek seçimlerine itebiliyor; 90 örneklik deneyde
# ceza kaldırılıp sıcaklık düşürülünce (×0,7) yazım hatası en az çıktı. Tekrarı uygulamanın kendi denetimleri önlüyor.
REPEAT_PENALTY = float(os.getenv("LOKAL_TEKRAR_CEZASI", "1.0"))
TEMP_SCALE = float(os.getenv("LOKAL_SICAKLIK_CARPANI", "0.7"))
SER_MODEL = os.getenv("LOKAL_SES_DUYGU", "emotion2vec/emotion2vec_plus_base")
# İnce ayarlı emotion2vec+ ağırlıkları (egitim/ser_ince_ayar.py çıktısı, git'te yok). Dosya varsa hazır modelin yerine
# yüklenir. 04.12.2026 modeli (TurEV + 46 sesli çelişkili öfke verisi, alt katmanlar donuk): "kızgın mı?" UAR
# 0,772 -> 0,809, TurEV 4 duygu korunuyor. Hazır modele dönmek için .env'de LOKAL_SES_DUYGU_AGIRLIK= (boş).
SER_WEIGHTS = os.getenv("LOKAL_SES_DUYGU_AGIRLIK", str(Path(__file__).resolve().parents[1] / "data" / "modeller"
                                                       / "e2v_ince.pt")).strip()
SER_TUNED = False
SER_FALLBACK = "superb/wav2vec2-base-superb-er"
TEXT_MODEL = os.getenv("LOKAL_METIN_DUYGU", "savasy/bert-base-turkish-sentiment-cased")
# 8 sınıflı Türkçe BERTurk duygu modeli (öfke/tiksinti/üzüntü/korku/nötr/mutluluk/şaşkınlık/sevgi): ikili olumlu/olumsuz
# modelin ayıramadığı "üzgün/kafası karışık" ile "öfkeli" konuşmayı ayırır (~74 ms/cümle CPU). Kapatmak için boş bırakın.
TEXT_EMO_MODEL = os.getenv("LOKAL_METIN_OFKE_MODEL", "BurakshDev/berturk-turkish-emotion-8class").strip()
# Türkçe Piper sesleri (hepsi CPU'da cümle başına ~0,15 sn). Önceden tek ses (dfki) farklı perdelere kaydırılarak
# kullanılıyordu; bu sesi belirgin şekilde yapaylaştırıyordu. Artık her konuşmacının kendi gerçek sesi var.
# Cinsiyet, ölçülen temel frekanstan (YIN) belirlendi: dfki ~104 Hz, fahrettin ~104 Hz, 99eren99 ~97 Hz (erkek),
# fettah ~186 Hz (kadın). Topluluk seslerinin model kartında lisans belirtilmemiş: PoC için uygun, ürün öncesi kontrol edilmeli.
PIPER_VOICES = {   # ad -> (Hugging Face deposu, model dosyası, ayar dosyası)
    "dfki": ("rhasspy/piper-voices", "tr/tr_TR/dfki/medium/tr_TR-dfki-medium.onnx",
             "tr/tr_TR/dfki/medium/tr_TR-dfki-medium.onnx.json"),
    "fahrettin": ("speaches-ai/piper-tr_TR-fahrettin-medium", "model.onnx", "config.json"),
    "fettah": ("speaches-ai/piper-tr_TR-fettah-medium", "model.onnx", "config.json"),
    "99eren99": ("99eren99/piper-turkish-tts", "model.onnx", "config.json"),
}
AGENT_PIPER_VOICE = os.getenv("LOKAL_ASISTAN_SESI", "dfki")
AGENT_PITCH = float(os.getenv("LOKAL_ASISTAN_PERDE", "1.0"))
CUSTOMER_PIPER_VOICES = {  # Gemini ses adı (catalog.py'daki persona sesi) -> (Piper sesi, perde çarpanı)
    "Fenrir": ("fahrettin", 1.0),   # Ahmet Bey (erkek)
    "Puck": ("99eren99", 1.0),      # Mert (erkek)
    "Leda": ("fettah", 1.0),        # Zeynep Hanım (kadın)
    "Kore": ("fettah", 1.06),       # Selin Hanım (kadın; Zeynep'ten ayırmak için hafif perde farkı)
}
# Müşteri sesi motoru: "piper" (varsayılan, yerel) ya da "elevenlabs" (bulut, duygulu; ELEVENLABS_API_KEY gerekir).
# ElevenLabs testi (eleven_v3, aynı cümle 0–4 öfke etiketiyle): Adam sesinde emotion2vec+ 0'da nötr, 1–4'te ~%100 kızgın
# duydu, Whisper 5/5 hatasız yazdı; Sarah sesinde öfke duyulmadı. Ücretsiz hesap kütüphanedeki Türkçe seslere API'den
# erişemiyor, bu yüzden hazır sesler. Kadın müşteriler için uygun ses bulunana kadar Piper (ELEVEN_KADIN_SES ile değişir).
CUSTOMER_TTS = os.getenv("LOKAL_MUSTERI_SESI", "piper").strip().lower()
ELEVEN_KEY = os.getenv("ELEVENLABS_API_KEY", "").strip()
ELEVEN_MODEL = os.getenv("ELEVEN_MODEL", "eleven_v3")
# Ses tutarlılığı: eleven_v3 yüksek ifade gücü nedeniyle ayarsız bırakıldığında turdan tura konuşmacı tınısını ve
# perdesini (133-208 Hz) kaydırabiliyor. Sabit stability (v3'te yalnız 0.0 / 0.5 / 1.0 geçerli), yüksek similarity_boost
# ve konuşmacıya özel sabit seed sesi belirgin şekilde sabitler.
ELEVEN_STABILITY = float(os.getenv("ELEVEN_STABILITY", "0.5"))
ELEVEN_SIMILARITY = float(os.getenv("ELEVEN_SIMILARITY", "0.85"))
ELEVEN_SEED = os.getenv("ELEVEN_SEED", "").strip()
ELEVEN_VOICES = {"Fenrir": os.getenv("ELEVEN_ERKEK_SES", "pNInz6obpgDQGcFmaJgB"),   # Adam (hazır ses)
                 "Puck": os.getenv("ELEVEN_ERKEK_SES", "pNInz6obpgDQGcFmaJgB"),
                 "Leda": os.getenv("ELEVEN_KADIN_SES", ""), "Kore": os.getenv("ELEVEN_KADIN_SES", "")}
# Asistan (operatör) sesi: ELEVENLABS_API_KEY tanımlıysa varsayılan olarak hızlı ElevenLabs (eleven_turbo_v2_5, ~0.9 sn)
# kullanılır; anahtar yoksa veya LOKAL_ASISTAN_TTS=piper verilirse yerel Piper'a düşer.
AGENT_TTS_ENGINE = os.getenv("LOKAL_ASISTAN_TTS", "elevenlabs" if ELEVEN_KEY else "piper").strip().lower()
AGENT_ELEVEN_MODEL = os.getenv("ELEVEN_ASISTAN_MODEL", "eleven_turbo_v2_5").strip() or "eleven_turbo_v2_5"
AGENT_ELEVEN_VOICE = (os.getenv("ELEVEN_ASISTAN_SES", "").strip()
                      or ELEVEN_VOICES.get("Leda") or ELEVEN_VOICES.get("Fenrir") or "EXAVITQu4vr4xnSDxMaL")
ELEVEN_USED = {"karakter": 0, "kapali": False}


def _eleven_tag(style: str, model_id: str | None = None) -> str:
    """Müşterinin ruh hali tonlaması (catalog.mood_delivery) -> eleven_v3 ses etiketi."""
    mdl = (model_id or ELEVEN_MODEL).lower()
    if "v3" not in mdl:   # v2 / turbo / flash modelleri [angry] etiketini sesli okur
        return ""
    s = style.lower()
    for key, tag in (("angry", "[angry]"), ("irritated", "[frustrated]"), ("tired", "[sighs]"),
                     ("calmer", "[calm]"), ("happy", "[happy]")):
        if key in s:
            return tag
    return ""


def _eleven_stability(model_id: str | None = None) -> float:
    mdl = (model_id or ELEVEN_MODEL).lower()
    if "v3" in mdl:
        return min((0.0, 0.5, 1.0), key=lambda x: abs(x - ELEVEN_STABILITY))
    return max(0.0, min(1.0, ELEVEN_STABILITY))


def _eleven_seed(voice_id: str) -> int:
    if ELEVEN_SEED.isdigit():
        return int(ELEVEN_SEED)
    import zlib
    return zlib.crc32(voice_id.encode("utf-8")) & 0x7FFFFFFF


def eleven_tts(text: str, style: str, voice_id: str, model_id: str | None = None) -> bytes | None:
    """ElevenLabs ile ses üretimi (16 kHz WAV). Hata ya da kota sorununda None döner, çağıran Piper'a düşer."""
    import urllib.request
    if ELEVEN_USED["kapali"]:
        return None
    mdl = (model_id or ELEVEN_MODEL).strip()
    payload = {
        "text": f"{_eleven_tag(style, mdl)} {text}".strip(),
        "model_id": mdl,
        "language_code": "tr",
        "voice_settings": {
            "stability": _eleven_stability(mdl),
            "similarity_boost": max(0.0, min(1.0, ELEVEN_SIMILARITY)),
            "use_speaker_boost": True,
        },
        "seed": _eleven_seed(voice_id),
    }
    body = json.dumps(payload).encode("utf-8")
    req = urllib.request.Request(f"https://api.elevenlabs.io/v1/text-to-speech/{voice_id}?output_format=pcm_16000",
                                 data=body, headers={"xi-api-key": ELEVEN_KEY, "Content-Type": "application/json"})
    t0 = time.perf_counter()
    try:
        pcm = urllib.request.urlopen(req, timeout=60).read()
    except Exception as e:  # noqa: BLE001
        code = getattr(e, "code", None)
        detail = ""
        try:
            d = json.loads(e.read().decode("utf-8", "ignore")).get("detail", {})
            detail = d.get("message", "") if isinstance(d, dict) else str(d)
        except Exception:  # noqa: BLE001
            detail = str(e)[:80]
        hint = ""
        if "key" in detail.lower():
            hint = (" -> .env'deki ELEVENLABS_API_KEY yanlış: ElevenLabs'te yeni anahtar oluşturup gösterilen uzun sk_ "
                    "değerini yazın (anahtar KİMLİĞİ değil)")
        print(f"[lokal] ElevenLabs hatası {code}: {detail[:160]}{hint}; Piper ile devam ediyor", flush=True)
        if code in (400, 401, 402, 403, 429):   # anahtar, kota, plan ya da istek sorunu: bu oturumda tekrar deneme
            ELEVEN_USED["kapali"] = True
        return None
    ELEVEN_USED["karakter"] += len(text)
    print(f"[lokal] ElevenLabs ({mdl}): {len(text)} karakter, {(time.perf_counter()-t0)*1000:.0f} ms (oturum {ELEVEN_USED['karakter']})", flush=True)
    x = np.frombuffer(pcm, dtype=np.int16).astype(np.float32) / 32768.0
    return float_to_wav(x, 16000)


# Asistan sesi motoru: "piper" (hızlı, varsayılan) ya da "chatterbox" (çok daha doğal, CPU'da cümle başı ~15 sn)
TTS_ENGINE = os.getenv("LOKAL_TTS", "piper").strip().lower()

_lock = threading.Lock()
_models: dict = {}
STATUS: dict[str, str] = {}   # bileşen -> "hazır" / "yükleniyor" / hata mesajı (panelde gösterilir)


# ============================================================ yardımcılar
def wav_to_float(wav_bytes: bytes, target_sr: int = 16000) -> np.ndarray:
    with wave.open(io.BytesIO(wav_bytes)) as w:
        sr, ch = w.getframerate(), w.getnchannels()
        x = np.frombuffer(w.readframes(w.getnframes()), dtype=np.int16).astype(np.float32) / 32768.0
    if ch > 1:
        x = x.reshape(-1, ch).mean(axis=1)
    if sr != target_sr and x.size:
        n = int(round(x.size * target_sr / sr))
        x = np.interp(np.linspace(0, x.size - 1, n), np.arange(x.size), x).astype(np.float32)
    return x


def float_to_wav(x: np.ndarray, sr: int) -> bytes:
    pcm = (np.clip(x, -1, 1) * 32767).astype(np.int16).tobytes()
    buf = io.BytesIO()
    with wave.open(buf, "wb") as w:
        w.setnchannels(1)
        w.setsampwidth(2)
        w.setframerate(sr)
        w.writeframes(pcm)
    return buf.getvalue()


def _tr_lower(s: str) -> str:
    return s.replace("I", "ı").replace("İ", "i").lower()


def _get(name, loader):
    """Modeli bir kez yükler (iş parçacığı güvenli) ve durumunu STATUS'a yazar."""
    if name in _models:
        return _models[name]
    with _lock:
        if name not in _models:
            STATUS[name] = "yükleniyor"
            t = time.time()
            try:
                _models[name] = loader()
                STATUS[name] = f"hazır ({time.time() - t:.0f} sn)"
            except Exception as e:  # noqa: BLE001
                STATUS[name] = f"HATA: {e}"
                raise
    return _models[name]


# ============================================================ LLM (Ollama)
def _ollama(path: str, payload: dict | None = None, timeout: float = 300):
    req = urllib.request.Request(
        OLLAMA_URL + path, data=None if payload is None else json.dumps(payload).encode("utf-8"),
        headers={"Content-Type": "application/json"}, method="GET" if payload is None else "POST")
    with urllib.request.urlopen(req, timeout=timeout) as r:
        return json.loads(r.read().decode("utf-8"))


def _find_ollama() -> str | None:
    import shutil
    exe = shutil.which("ollama")
    if exe:
        return exe
    for cand in (os.path.expandvars(r"%LOCALAPPDATA%\Programs\Ollama\ollama.exe"),
                 "/usr/local/bin/ollama", "/Applications/Ollama.app/Contents/Resources/ollama"):
        if os.path.exists(cand):
            return cand
    return None


def start_private_ollama() -> bool:
    """Önbellek için OLLAMA_NUM_PARALLEL=2 ayarlı ayrı bir Ollama sunucusu başlatır ve OLLAMA_URL'yi ona çevirir.
    Başaramazsa mevcut Ollama (11434) ile devam edilir; uygulama yine çalışır, sadece daha yavaştır."""
    global OLLAMA_URL, _private_proc
    url = f"http://127.0.0.1:{PRIVATE_PORT}"
    try:   # önceki çalıştırmadan kalmış sunucu varsa onu kullan
        urllib.request.urlopen(url + "/api/tags", timeout=2)
        OLLAMA_URL = url
        STATUS["ollama_sunucu"] = f"özel sunucu ({PRIVATE_PORT}, önbellek açık)"
        return True
    except Exception:  # noqa: BLE001
        pass
    exe = _find_ollama()
    if not exe:
        STATUS["ollama_sunucu"] = "ollama komutu bulunamadı; mevcut Ollama kullanılıyor (önbellek kapalı olabilir)"
        return False
    import atexit
    import subprocess
    from . import config
    env = dict(os.environ, OLLAMA_HOST=f"127.0.0.1:{PRIVATE_PORT}", OLLAMA_NUM_PARALLEL="2",
               OLLAMA_KEEP_ALIVE="30m", OLLAMA_FLASH_ATTENTION="1", OLLAMA_KV_CACHE_TYPE="q8_0")
    if USE_VULKAN:
        env.update(OLLAMA_VULKAN="1", OLLAMA_IGPU_ENABLE="1")
    log = open(config.DATA_DIR / "ollama_ozel.log", "ab")
    flags = getattr(subprocess, "CREATE_NO_WINDOW", 0)
    try:
        _private_proc = subprocess.Popen([exe, "serve"], env=env, stdout=log, stderr=log, creationflags=flags)
    except Exception as e:  # noqa: BLE001
        STATUS["ollama_sunucu"] = f"özel sunucu başlatılamadı ({e}); mevcut Ollama kullanılıyor"
        return False
    atexit.register(lambda: _private_proc and _private_proc.poll() is None and _private_proc.terminate())
    for _ in range(40):
        time.sleep(0.5)
        try:
            urllib.request.urlopen(url + "/api/tags", timeout=2)
            OLLAMA_URL = url
            STATUS["ollama_sunucu"] = f"özel sunucu ({PRIVATE_PORT}, önbellek açık)"
            print(f"[lokal] Ollama önbellek ayarıyla ayrı sunucuda başlatıldı: {url} (OLLAMA_NUM_PARALLEL=2)", flush=True)
            return True
        except Exception:  # noqa: BLE001
            if _private_proc.poll() is not None:
                break
    STATUS["ollama_sunucu"] = "özel sunucu açılmadı (bkz. data/ollama_ozel.log); mevcut Ollama kullanılıyor"
    return False


def check_ollama() -> str:
    if OPENAI_URL:
        STATUS["llm"] = f"hazır (OpenAI API: {LLM_MODEL})"
        return STATUS["llm"]
    try:
        tags = _ollama("/api/tags", timeout=5)
    except Exception:  # noqa: BLE001
        STATUS["llm"] = (f"HATA: Ollama çalışmıyor ({OLLAMA_URL}). https://ollama.com/download adresinden kurun, "
                         f"sonra terminalde: ollama pull {LLM_MODEL}")
        return STATUS["llm"]
    names = {m.get("name", "") for m in tags.get("models", [])}
    want = LLM_MODEL if ":" in LLM_MODEL else LLM_MODEL + ":latest"
    if want not in names and LLM_MODEL not in names:
        STATUS["llm"] = f"HATA: Ollama'da '{LLM_MODEL}' modeli yok. Terminalde: ollama pull {LLM_MODEL}"
    else:
        STATUS["llm"] = f"hazır ({LLM_MODEL})"
    return STATUS["llm"]


def _merge_roles(history: list[dict], prompt: str) -> list[dict]:
    """Ardışık aynı rollü mesajları birleştirir ve ilk mesajın 'user' olmasını sağlar
    (Gemma gibi bazı sohbet şablonları rollerin sırayla gelmesini ister). prompt boşsa yalnız temiz geçmiş gider."""
    items = [*history, {"role": "user", "content": prompt}] if (prompt or "").strip() else list(history)
    msgs: list[dict] = []
    for m in items:
        if msgs and msgs[-1]["role"] == m["role"]:
            msgs[-1]["content"] += "\n\n" + m["content"]
        else:
            msgs.append({"role": m["role"], "content": m["content"]})
    if msgs and msgs[0]["role"] != "user":
        msgs.insert(0, {"role": "user", "content": "(Telefon görüşmesi başladı.)"})
    return msgs


LLM_STATS: list[dict] = []   # son çağrıların süre dökümü (panel/README için)


def _log_timing(out: dict):
    """Ollama'nın döndürdüğü süreleri yazar. prompt_eval_count = önbellekte OLMAYIP yeniden işlenen prompt tokenleri:
    bu sayı her turda küçük kalıyorsa önbellek çalışıyor demektir (bkz. README, OLLAMA_NUM_PARALLEL)."""
    try:
        st = {"islenen_prompt": out.get("prompt_eval_count", 0), "prompt_sn": out.get("prompt_eval_duration", 0) / 1e9,
              "uretilen": out.get("eval_count", 0), "uretim_sn": out.get("eval_duration", 0) / 1e9,
              "toplam_sn": out.get("total_duration", 0) / 1e9}
    except Exception:  # noqa: BLE001
        return
    LLM_STATS.append(st)
    del LLM_STATS[:-50]
    # Not: Ollama'nın prompt_eval_count'u önbellekten gelen tokenleri de sayabiliyor; asıl gösterge işleme hızı
    # (önbellekte ~1000+ token/sn, baştan işlenince CPU'da ~70-100 token/sn). Lokal modda prompt zaten kısa tutulduğu
    # için bu uyarı yalnızca bilgi amaçlı.
    slow = [x for x in LLM_STATS[-4:] if x["islenen_prompt"] > 700 and x["prompt_sn"] > x["islenen_prompt"] / 250]
    if len(LLM_STATS) >= 5 and len(slow) >= 2 and not STATUS.get("_onbellek_uyarisi"):
        STATUS["_onbellek_uyarisi"] = "1"
        print("[lokal] UYARI: Ollama önbelleği kullanılmıyor gibi görünüyor (konuşma geçmişi her turda baştan işleniyor). "
              f"Şu anki sunucu: {OLLAMA_URL} ({STATUS.get('ollama_sunucu', '?')}). Özel sunucu açılamadıysa nedeni "
              "data/ollama_ozel.log dosyasında. Doğru çalışınca bu satırdaki 'prompt' sayısı her turda birkaç yüzde kalır.",
              flush=True)
    print(f"[lokal] LLM {st['toplam_sn']:.1f} sn = prompt {st['islenen_prompt']} token ({st['prompt_sn']:.1f} sn) "
          f"+ üretim {st['uretilen']} token ({st['uretim_sn']:.1f} sn)", flush=True)


def _is_thinking_model(name: str) -> bool:
    low = (name or "").lower()
    return any(k in low for k in ("qwen3", "deepseek-r1", "qwq"))


def _openai_headers() -> dict:
    # Cloudflare (ör. Groq) Python'un varsayılan "Python-urllib/..." başlığını 403 (1010) ile engelliyor
    h = {"Content-Type": "application/json", "User-Agent": "DuyguAvcisi/1.0"}
    if OPENAI_KEY:
        h["Authorization"] = f"Bearer {OPENAI_KEY}"
    return h


def _openai_error(e: Exception, mdl: str) -> RuntimeError:
    if isinstance(e, urllib.error.HTTPError):
        body = e.read().decode("utf-8", "ignore")[:240]
        return RuntimeError(f"OpenAI API hatası {e.code} ({mdl}): {body}")
    return RuntimeError(f"OpenAI API'ye bağlanılamadı ({OPENAI_URL}): {e}")


def _strip_fences(s: str) -> str:
    s = (s or "").strip()
    if s.startswith("```"):
        s = re.sub(r"^```(?:json)?\s*", "", s)
        s = re.sub(r"\s*```$", "", s)
    return s.strip()


_JSON_KEY_TR = str.maketrans("İIŞĞÜÖÇışğüöç", "iisguocisguoc")


def _parse_schema_json(raw: str, schema: type[BaseModel]) -> BaseModel:
    """BİLGE-9B / küçük modellerin ' Cevap', 'Araclar' veya tek-anahtarlı bozuk JSON çıktılarını toleransla okur."""
    txt = _strip_fences(raw)
    obj = json.loads(txt, strict=False)
    if isinstance(obj, dict):
        fields = set(schema.model_fields.keys())
        norm: dict = {}
        for k, v in obj.items():
            ks = str(k).strip(" \t\r\n.:_-'\"")
            kl = ks.translate(_JSON_KEY_TR).lower().replace(" ", "_").replace("-", "_")
            if kl in fields:
                norm[kl] = v
            elif ks in fields:
                norm[ks] = v
            else:
                norm[ks] = v
        # Model yanıt cümlesini anahtar, araçları değer yaptıysa kurtar: {"Anlıyorum...": ["fatura_incele_iade"]}
        if "cevap" in fields and not norm.get("cevap"):
            for k, v in list(norm.items()):
                if k not in fields and len(k) >= 15:
                    norm["cevap"] = k
                    if "araclar" in fields and isinstance(v, list) and not norm.get("araclar"):
                        norm["araclar"] = v
                    elif isinstance(v, str) and len(v) > len(k):
                        norm["cevap"] = v
                    break
        if "araclar" in fields and "araclar" in norm:
            av = norm["araclar"]
            if isinstance(av, str):
                norm["araclar"] = [av] if av.strip() else []
            elif isinstance(av, list):
                cleaned = []
                for item in av:
                    if isinstance(item, str):
                        cleaned.append(item.strip())
                    elif isinstance(item, dict):
                        val = item.get("name") or item.get("arac") or next((x for x in item.values() if isinstance(x, str)), "")
                        if val:
                            cleaned.append(str(val).strip())
                norm["araclar"] = cleaned
            else:
                norm["araclar"] = []
        obj = norm
    return schema.model_validate(obj)


def _openai_messages(system: str, prompt: str, schema: type[BaseModel], history: list[dict] | None) -> list[dict]:
    fields = ", ".join(schema.model_fields.keys())
    parts = []
    for k, v in schema.model_fields.items():
        ann = str(v.annotation)
        if "list" in ann:
            parts.append(f'"{k}": ["arac_adi"] veya [] (yalnızca düz metin listesi, nesne değil)')
        elif "bool" in ann:
            parts.append(f'"{k}": true veya false')
        elif "float" in ann or "int" in ann:
            parts.append(f'"{k}": 0.0')
        else:
            parts.append(f'"{k}": "..."')
    sys_msg = (f"{system}\n\nYalnızca tek bir geçerli JSON nesnesi döndür ({fields}): {{{', '.join(parts)}}}. "
               "Başka metin, açıklama ya da ``` kod bloğu yazma.")
    return [{"role": "system", "content": sys_msg}, *_merge_roles(history or [], prompt)]


def _openai_extra(mdl: str) -> dict:
    low = (mdl or "").lower()
    if "gpt-oss" in low:
        return {"reasoning_effort": "low"}
    if "qwen3" in low and not ALLOW_THINK:
        return {"reasoning_effort": "none"}
    return {}


def parse_llm_spec(spec: str | None = None) -> tuple[str, str]:
    """'api:<model>', 'remote:<model>' veya 'ollama:<model>' biçimini (sağlayıcı, model_adı) çiftine ayırır."""
    s = (spec or "").strip()
    if not s:
        s = ACTIVE_LLM_SPEC
    if s.startswith("api:"):
        return "api", s[4:].strip()
    if s.startswith("remote:"):
        return "remote", s[7:].strip()
    if s.startswith("ollama:"):
        return "ollama", s[7:].strip()
    if ACTIVE_LLM_SPEC.startswith("remote:") and s in (LLM_MODEL, CUSTOMER_LLM_MODEL):
        return "remote", ACTIVE_LLM_SPEC[7:].strip()
    if ACTIVE_LLM_SPEC.startswith("ollama:") and s in (LLM_MODEL, CUSTOMER_LLM_MODEL):
        return "ollama", ACTIVE_LLM_SPEC[7:].strip()
    return ("api", s) if OPENAI_URL else ("ollama", s)


def _remote_headers() -> dict:
    h = {"Content-Type": "application/json", "User-Agent": "DuyguAvcisi/1.0"}
    if REMOTE_KEY:
        h["Authorization"] = f"Bearer {REMOTE_KEY}"
    return h


def set_remote_gpu(url: str, model: str = "bilge-9b-talimat", api_key: str = "") -> dict:
    """Colab T4 / uzak GPU OpenAI-uyumlu uç noktasını doğrular ve sisteme ekler."""
    global REMOTE_URL, REMOTE_MODEL, REMOTE_KEY
    u = (url or "").strip().rstrip("/")
    if not u:
        REMOTE_URL = ""
        return {"ok": True, "bagli": False, **list_available_models()}
    if not u.startswith(("http://", "https://")):
        u = "https://" + u
    if not u.endswith("/v1"):
        u = u + "/v1"
    mdl = (model or "bilge-9b-talimat").strip() or "bilge-9b-talimat"
    hdr = {"Content-Type": "application/json", "User-Agent": "DuyguAvcisi/1.0"}
    if api_key.strip():
        hdr["Authorization"] = f"Bearer {api_key.strip()}"
    # Bağlantı doğrulaması (/models)
    detected = []
    try:
        req = urllib.request.Request(u + "/models", headers=hdr, method="GET")
        with urllib.request.urlopen(req, timeout=12) as r:
            data = json.loads(r.read().decode("utf-8"))
            detected = [x.get("id", "") for x in (data.get("data") or []) if x.get("id")]
            if detected and mdl not in detected:
                bilge_match = next((x for x in detected if "bilge" in x.lower()), detected[0])
                mdl = bilge_match
    except Exception as e:  # noqa: BLE001
        raise RuntimeError(f"Uzak GPU sunucusuna bağlanılamadı ({u}/models): {e}") from e
    REMOTE_URL, REMOTE_MODEL, REMOTE_KEY = u, mdl, api_key.strip()
    return {"ok": True, "bagli": True, "url": REMOTE_URL, "model": REMOTE_MODEL,
            "algilanan_modeller": detected, **list_available_models()}


def _friendly_ollama_label(name: str) -> tuple[str, bool]:
    low = name.lower()
    if "bilge" in low:
        return "🇹🇷 Yerel CPU · BİLGE-9B (~22 sn)", True
    return f"💻 Yerel CPU · {name}", False


def _ollama_installed_models() -> list[dict]:
    try:
        tags = _ollama("/api/tags", timeout=2)
        return tags.get("models", []) or []
    except Exception:  # noqa: BLE001
        return []


def list_available_models() -> dict:
    """Arayüzde seçilebilecek tüm bulut + yerel Ollama modellerini ve metin duygu motorlarını döndürür."""
    installed = _ollama_installed_models()
    installed_names = {m.get("name", "") for m in installed}
    llms: list[dict] = []
    if OPENAI_URL and OPENAI_MODEL:
        llms.append({
            "id": f"api:{OPENAI_MODEL}", "ad": f"☁️ Bulut · {OPENAI_MODEL} (~0.6 sn)",
            "saglayici": "api", "model": OPENAI_MODEL, "boyut_gb": None, "yerli": False, "hazir": True,
        })
    if REMOTE_URL and REMOTE_MODEL:
        llms.append({
            "id": f"remote:{REMOTE_MODEL}", "ad": f"⚡ Colab GPU · {REMOTE_MODEL} (~3 sn)",
            "saglayici": "remote", "model": REMOTE_MODEL, "boyut_gb": None,
            "yerli": "bilge" in REMOTE_MODEL.lower(), "hazir": True,
        })
    has_bilge_chat = False
    has_bilge_embed = False
    for m in installed:
        name = m.get("name", "")
        low = name.lower()
        size_gb = round((m.get("size") or 0) / (1024 ** 3), 2)
        if "bilge" in low and "embed" in low:
            has_bilge_embed = True
            continue
        if any(k in low for k in ("embed", "bge-", "nomic-embed", "mxbai-embed")):
            continue
        label, yerli = _friendly_ollama_label(name)
        if yerli:
            has_bilge_chat = True
        llms.append({
            "id": f"ollama:{name}", "ad": f"{label} · {size_gb} GB",
            "saglayici": "ollama", "model": name, "boyut_gb": size_gb, "yerli": yerli, "hazir": True,
        })
    if not has_bilge_chat:
        llms.append({
            "id": f"ollama:{BILGE_CHAT_MODEL}",
            "ad": "🇹🇷 TÜBİTAK BİLGE-9B Talimat (İndiriliyor…)",
            "saglayici": "ollama", "model": BILGE_CHAT_MODEL, "boyut_gb": 5.5, "yerli": True, "hazir": False,
        })
    # Bilge embedding model adı (tam eşleşme varsa onu kullan)
    embed_name = next((n for n in installed_names if "bilge" in n.lower() and "embed" in n.lower()), BILGE_EMBED_MODEL)
    text_engines = [
        {"id": "standart", "ad": "Standart (Yalnız BERTurk-8)", "hazir": True, "yerli": False},
        {"id": "bilge_embed", "ad": "🇹🇷 + Bilge-embed-1B (Anlamsal)", "hazir": has_bilge_embed, "yerli": True, "model": embed_name},
        {"id": "llm_judge", "ad": "🧠 + Seçili Beyin (Deyim & Kinaye)", "hazir": True, "yerli": False},
    ]
    return {
        "aktif_llm": ACTIVE_LLM_SPEC,
        "aktif_metin_motor": ACTIVE_TEXT_ENGINE,
        "llm_modeller": llms,
        "metin_motorlari": text_engines,
        "bilge_chat_hazir": has_bilge_chat or (bool(REMOTE_URL) and "bilge" in REMOTE_MODEL.lower()),
        "bilge_embed_hazir": has_bilge_embed,
        "bilge_embed_model": embed_name,
        "remote_gpu": {"bagli": bool(REMOTE_URL), "url": REMOTE_URL, "model": REMOTE_MODEL},
    }


def set_active_models(llm_spec: str | None = None, text_engine: str | None = None) -> dict:
    """Uygulama çalışırken aktif LLM ve metin duygu motorunu değiştirir."""
    global ACTIVE_LLM_SPEC, ACTIVE_TEXT_ENGINE, LLM_MODEL, CUSTOMER_LLM_MODEL
    if llm_spec:
        prov, mdl = parse_llm_spec(llm_spec)
        ACTIVE_LLM_SPEC = f"{prov}:{mdl}"
        LLM_MODEL = mdl
        CUSTOMER_LLM_MODEL = mdl
        STATUS["llm"] = f"hazır ({'OpenAI API: ' if prov == 'api' else 'Ollama: '}{mdl})"
    if text_engine in ("standart", "bilge_embed", "llm_judge"):
        ACTIVE_TEXT_ENGINE = text_engine
    return list_available_models()


def chat_json(system: str, prompt: str, schema: type[BaseModel], temperature: float = 0.7,
              history: list[dict] | None = None, model: str | None = None) -> BaseModel:
    """history: konuşmanın bu ajanın bakış açısından rol tabanlı geçmişi
    ([{"role": "user"|"assistant", "content": ...}]). 'api:...', 'remote:...' veya 'ollama:...' ile dinamik yönlendirilir."""
    provider, mdl = parse_llm_spec(model)
    if (provider == "api" and OPENAI_URL) or (provider == "remote" and REMOTE_URL):
        base_url = REMOTE_URL if provider == "remote" else OPENAI_URL
        hdrs = _remote_headers() if provider == "remote" else _openai_headers()
        t0 = time.time()
        extra = dict(_openai_extra(mdl))
        if provider == "remote":
            extra["frequency_penalty"] = 0.15
        last_err: Exception | None = None
        out = None
        for attempt in range(2):
            payload = {
                "model": mdl,
                "messages": _openai_messages(system, prompt, schema, history),
                "temperature": round(max(0.1, temperature * TEMP_SCALE + 0.15 * attempt), 3),
                "max_tokens": max(NUM_PREDICT, 512),
                "response_format": {"type": "json_object"},
                **extra,
            }
            req = urllib.request.Request(base_url + "/chat/completions", data=json.dumps(payload).encode("utf-8"),
                                         headers=hdrs, method="POST")
            try:
                with urllib.request.urlopen(req, timeout=90) as r:
                    out = json.loads(r.read().decode("utf-8"))
                break
            except urllib.error.HTTPError as e:
                body = e.read().decode("utf-8", "ignore")[:240]
                last_err = RuntimeError(f"OpenAI API hatası {e.code} ({mdl}): {body}")
                if attempt == 0 and (e.code >= 500 or "repeat" in body.lower()):
                    print(f"[lokal/{provider}] tekrar deneme ({e.code}, {mdl})…", flush=True)
                    extra["frequency_penalty"] = 0.35
                    continue
                raise last_err from e
            except Exception as e:  # noqa: BLE001
                raise _openai_error(e, mdl) from e
        if out is None:
            raise last_err or RuntimeError(f"OpenAI API yanıt vermedi ({mdl})")
        dt = time.time() - t0
        tag = "Colab GPU" if provider == "remote" else "OpenAI API"
        STATUS["llm"] = f"hazır ({tag}: {mdl})"
        print(f"[lokal/{provider}] LLM {dt:.2f} sn ({mdl})", flush=True)
        return _parse_schema_json(out["choices"][0]["message"]["content"], schema)
    is_bilge = "bilge" in mdl.lower()
    opts = {
        "temperature": round(temperature * TEMP_SCALE, 3),
        "num_ctx": 1536 if is_bilge else NUM_CTX,
        "top_p": 0.9,
        "repeat_penalty": REPEAT_PENALTY,
        "num_predict": 220 if is_bilge else max(NUM_PREDICT, 280),
    }
    if OLLAMA_NUM_THREAD > 0:
        opts["num_thread"] = OLLAMA_NUM_THREAD
    payload = {
        "model": mdl,
        "messages": (_openai_messages(system, prompt, schema, history) if is_bilge
                     else [{"role": "system", "content": system}, *_merge_roles(history or [], prompt)]),
        "format": "json" if is_bilge else schema.model_json_schema(),
        "stream": False,
        "keep_alive": "30m",
        "options": opts,
    }
    if _is_thinking_model(mdl) and not ALLOW_THINK:
        payload["think"] = False
    try:
        out = _ollama("/api/chat", payload)
    except urllib.error.HTTPError as e:
        body = e.read().decode("utf-8", "ignore")[:200]
        if e.code == 404:
            raise RuntimeError(f"Ollama'da '{mdl}' modeli yok. Terminalde: ollama pull {mdl}") from e
        raise RuntimeError(f"Ollama hatası {e.code}: {body}") from e
    except urllib.error.URLError as e:
        raise RuntimeError(f"Ollama'ya bağlanılamadı ({OLLAMA_URL}). Ollama açık mı? ({e.reason})") from e
    STATUS["llm"] = f"hazır (Ollama: {mdl})"
    _log_timing(out)
    return _parse_schema_json((out.get("message") or {}).get("content", ""), schema)


def chat_stream(system: str, prompt: str, schema: type[BaseModel], temperature: float = 0.7,
                history: list[dict] | None = None, model: str | None = None):
    """chat_json'un akış hâli: modelin ürettiği metni parça parça döndürür (cümle cümle seslendirme için).
    Ollama /api/chat stream=true ve OpenAI-uyumlu (Bulut/Colab GPU) SSE akışını destekler."""
    provider, mdl = parse_llm_spec(model)
    if (provider == "api" and OPENAI_URL) or (provider == "remote" and REMOTE_URL):
        base_url = REMOTE_URL if provider == "remote" else OPENAI_URL
        hdrs = _remote_headers() if provider == "remote" else _openai_headers()
        payload = {
            "model": mdl,
            "messages": _openai_messages(system, prompt, schema, history),
            "temperature": round(temperature * TEMP_SCALE, 3),
            "max_tokens": max(NUM_PREDICT, 512),
            "stream": True,
            **_openai_extra(mdl),
        }
        req = urllib.request.Request(base_url + "/chat/completions", data=json.dumps(payload).encode("utf-8"),
                                     headers=hdrs, method="POST")
        t0 = time.time()
        first = None
        try:
            resp = urllib.request.urlopen(req, timeout=60)
        except Exception as e:  # noqa: BLE001
            raise _openai_error(e, mdl) from e
        with resp:
            STATUS["llm"] = f"hazır (OpenAI API: {mdl})"
            for raw in resp:
                line = raw.decode("utf-8", "ignore").strip()
                if not line.startswith("data:"):
                    continue
                data = line[5:].strip()
                if data == "[DONE]":
                    break
                try:
                    obj = json.loads(data)
                    piece = ((obj.get("choices") or [{}])[0].get("delta") or {}).get("content") or ""
                except Exception:  # noqa: BLE001
                    continue
                if piece:
                    if first is None:
                        first = time.time() - t0
                    yield piece
        print(f"[lokal/api] LLM akış {time.time() - t0:.2f} sn (ilk parça {first or 0:.2f} sn, {mdl})", flush=True)
        return
    is_bilge = "bilge" in mdl.lower()
    opts = {
        "temperature": round(temperature * TEMP_SCALE, 3),
        "num_ctx": 1536 if is_bilge else NUM_CTX,
        "top_p": 0.9,
        "repeat_penalty": REPEAT_PENALTY,
        "num_predict": 220 if is_bilge else max(NUM_PREDICT, 280),
    }
    if OLLAMA_NUM_THREAD > 0:
        opts["num_thread"] = OLLAMA_NUM_THREAD
    payload = {
        "model": mdl,
        "messages": (_openai_messages(system, prompt, schema, history) if is_bilge
                     else [{"role": "system", "content": system}, *_merge_roles(history or [], prompt)]),
        "format": "json" if is_bilge else schema.model_json_schema(),
        "stream": True,
        "keep_alive": "30m",
        "options": opts,
    }
    if _is_thinking_model(mdl) and not ALLOW_THINK:
        payload["think"] = False
    req = urllib.request.Request(OLLAMA_URL + "/api/chat", data=json.dumps(payload).encode("utf-8"),
                                 headers={"Content-Type": "application/json"}, method="POST")
    t0 = time.time()   # Ollama başlığı ilk token hazır olunca gönderiyor: süre istekten itibaren ölçülmeli
    try:
        resp = urllib.request.urlopen(req, timeout=300)
    except urllib.error.HTTPError as e:
        if e.code == 404:
            raise RuntimeError(f"Ollama'da '{mdl}' modeli yok. Terminalde: ollama pull {mdl}") from e
        raise RuntimeError(f"Ollama hatası {e.code}: {e.read().decode('utf-8', 'ignore')[:200]}") from e
    except urllib.error.URLError as e:
        raise RuntimeError(f"Ollama'ya bağlanılamadı ({OLLAMA_URL}). Ollama açık mı? ({e.reason})") from e
    STATUS["llm"] = f"hazır ({mdl})"
    first = None
    with resp:
        for line in resp:
            line = line.strip()
            if not line:
                continue
            obj = json.loads(line)
            piece = (obj.get("message") or {}).get("content", "")
            if piece:
                if first is None:
                    first = time.time() - t0
                yield piece
            if obj.get("done"):
                _log_timing(obj)
                if first is not None:
                    print(f"[lokal] ilk parça {first:.1f} sn'de geldi (akış)", flush=True)
                break


# ============================================================ ses -> metin
# Alan sözlüğü: Whisper "POS" -> "Post", "iade" -> "Yadem" gibi alan terimlerini yanlış duyuyordu (kullanıcı raporları).
# Kısa bir bağlam cümlesi modeli bu kelimelere yönlendirir. Kapatmak için LOKAL_ASR_SOZLUK=0.
# Kısa, nötr bağlam cümlesi: uzun kelime listesi sessiz kayıtlarda Whisper tarafından birebir halüsinasyon olarak okunuyordu.
ASR_PROMPT = "Türkçe müşteri hizmetleri telefon görüşmesi."
ASR_USE_PROMPT = os.getenv("LOKAL_ASR_SOZLUK", "1") != "0"
# Bulut OpenAI-uyumlu STT (Groq/OpenAI whisper-large-v3-turbo, ~0.4 sn). Kapatmak için LOKAL_BULUT_WHISPER= (boş).
CLOUD_ASR_MODEL = os.getenv("LOKAL_BULUT_WHISPER", "whisper-large-v3-turbo").strip()
_ASR_HALLUCINATIONS = re.compile(
    r"^(?:"
    r"türkçe müşteri hizmetleri telefon görüşmesi\.?|"
    r"telekom çağrı merkezi görüşmesi.*|"
    r"(?:izlediğiniz için\s+)?teşekkür(?:ler| ederim)\.?(\s*(?:kanalıma|karılma)\s+hoş\s+geldiniz\.?)?|"
    r"(?:kanalıma|karılma)\s+hoş\s+geldiniz\.?|"
    r"abone olmayı unutmayın\.?|"
    r"altyazı\s+.*|"
    r"bir sonraki videoda görüşmek üzere\.?"
    r")$",
    re.I,
)


def _clean_asr_text(text: str, rms: float) -> str:
    text = (text or "").strip()
    if not text:
        return ""
    if _ASR_HALLUCINATIONS.match(text):
        low = text.lower()
        if any(k in low for k in ("kanalıma", "karılma", "abone", "müşteri hizmetleri", "telekom çağrı")) or rms < 0.015:
            return ""
    return text


def _transcribe_cloud(wav_bytes: bytes) -> str | None:
    """OpenAI-uyumlu API üzerinden whisper-large-v3-turbo (~0.4 sn). Başarısız olursa None döner (lokale düşer)."""
    if not (OPENAI_URL and OPENAI_KEY and CLOUD_ASR_MODEL):
        return None
    import uuid as _uuid
    b = "----DuyguASR" + _uuid.uuid4().hex
    parts = [
        f'--{b}\r\nContent-Disposition: form-data; name="model"\r\n\r\n{CLOUD_ASR_MODEL}\r\n'.encode(),
        f'--{b}\r\nContent-Disposition: form-data; name="language"\r\n\r\ntr\r\n'.encode(),
        f'--{b}\r\nContent-Disposition: form-data; name="temperature"\r\n\r\n0\r\n'.encode(),
        f'--{b}\r\nContent-Disposition: form-data; name="file"; filename="clip.wav"\r\nContent-Type: audio/wav\r\n\r\n'.encode(),
        wav_bytes,
        f"\r\n--{b}--\r\n".encode(),
    ]
    hdrs = {
        "Content-Type": f"multipart/form-data; boundary={b}",
        "User-Agent": "DuyguAvcisi/1.0",
        "Authorization": f"Bearer {OPENAI_KEY}",
    }
    t0 = time.time()
    try:
        req = urllib.request.Request(OPENAI_URL + "/audio/transcriptions", data=b"".join(parts), headers=hdrs, method="POST")
        with urllib.request.urlopen(req, timeout=20) as r:
            res = json.loads(r.read().decode("utf-8"))
        dt = time.time() - t0
        STATUS["whisper"] = f"hazır (Bulut API: {CLOUD_ASR_MODEL})"
        print(f"[lokal/api] Whisper {dt:.2f} sn ({CLOUD_ASR_MODEL})", flush=True)
        return (res.get("text") or "").strip()
    except Exception as e:  # noqa: BLE001
        print(f"[lokal/api] Bulut Whisper başarısız ({type(e).__name__}: {str(e)[:80]}), lokal '{WHISPER_MODEL}' kullanılıyor", flush=True)
        return None


def transcribe(wav_bytes: bytes) -> str:
    def load():
        from faster_whisper import WhisperModel
        return WhisperModel(WHISPER_MODEL, device="cpu", compute_type="int8")
    x = wav_to_float(wav_bytes)
    rms = float(np.sqrt(np.mean(x ** 2))) if x.size else 0.0
    # Neredeyse tamamen sessiz kayıtlarda Whisper YouTube/prompt halüsinasyonu üretmesin
    if x.size == 0 or rms < 0.004:
        return ""
    cloud_txt = _transcribe_cloud(wav_bytes)
    if cloud_txt is not None:
        return _clean_asr_text(cloud_txt, rms)
    model = _get("whisper", load)
    segs, _ = model.transcribe(
        x, language="tr", beam_size=5, repetition_penalty=1.1,
        no_repeat_ngram_size=3, condition_on_previous_text=False,
        vad_filter=True, vad_parameters={"min_silence_duration_ms": 350},
        no_speech_threshold=0.55, log_prob_threshold=-1.0, compression_ratio_threshold=2.2,
        initial_prompt=ASR_PROMPT if ASR_USE_PROMPT else None,
    )
    parts = [s.text.strip() for s in segs if getattr(s, "no_speech_prob", 0.0) < 0.70 and s.text.strip()]
    return _clean_asr_text(" ".join(parts).strip(), rms)


# ============================================================ sesten duygu
# Model etiketleri -> (valens, uyarılma). superb-er: neu / hap / ang / sad
SER_MAP = {
    "neu": (0.0, 0.35), "neutral": (0.0, 0.35),
    "hap": (0.7, 0.65), "happy": (0.7, 0.65), "joy": (0.7, 0.65),
    "ang": (-0.75, 0.9), "angry": (-0.75, 0.9), "anger": (-0.75, 0.9),
    "sad": (-0.6, 0.2), "sadness": (-0.6, 0.2),
    "fear": (-0.6, 0.75), "fearful": (-0.6, 0.75), "disgust": (-0.65, 0.6), "surprise": (0.2, 0.8),
    "calm": (0.2, 0.15), "disgusted": (-0.65, 0.6), "surprised": (0.2, 0.8),
}
# emotion2vec+ etiketleri "生气/angry" biçiminde; kısa Türkçe adlar rapor ve panel için
SER_TR = {"angry": "öfke", "disgusted": "tiksinti", "fearful": "korku", "happy": "mutluluk", "neutral": "nötr",
          "sad": "üzüntü", "surprised": "şaşkınlık", "ang": "öfke", "hap": "mutluluk", "neu": "nötr"}


def _load_ser():
    """emotion2vec+ (FunASR) yüklenemezse eski transformers modeline düşer; uygulama çalışmaya devam eder."""
    global SER_MODEL
    if SER_MODEL.startswith("emotion2vec"):
        import logging
        # FunASR kök kaydediciyi INFO'ya çekiyor: konsol "[INFO] init param" ve HTTP satırlarıyla doluyordu
        logging.disable(logging.INFO)
        try:
            import contextlib
            from funasr import AutoModel
            # "Warning, miss key in ckpt" satırları zararsız (yalnızca ön eğitimde kullanılan çözücü katmanları)
            with contextlib.redirect_stdout(io.StringIO()):
                m = AutoModel(model=SER_MODEL, hub="hf", disable_update=True, device="cpu", log_level="ERROR")
            if SER_WEIGHTS and os.path.exists(SER_WEIGHTS):
                global SER_TUNED
                import torch
                m.model.load_state_dict(torch.load(SER_WEIGHTS, map_location="cpu"))
                m.model.eval()
                SER_TUNED = True
                print(f"[lokal] ses duygu: ince ayarlı ağırlıklar yüklendi ({SER_WEIGHTS})", flush=True)

            logging.getLogger().setLevel(logging.WARNING)
            logging.disable(logging.NOTSET)

            def run(x):
                r = m.generate(x, granularity="utterance", extract_embedding=False, disable_pbar=True)[0]
                return {l.split("/")[-1].lower(): float(p) for l, p in zip(r["labels"], r["scores"])}
            return run
        except Exception as e:  # noqa: BLE001
            logging.getLogger().setLevel(logging.WARNING)
            logging.disable(logging.NOTSET)
            print(f"[lokal] {SER_MODEL} yüklenemedi ({str(e)[:120]}); {SER_FALLBACK} kullanılıyor. "
                  "Kurulum: pip install funasr", flush=True)
            SER_MODEL = SER_FALLBACK
    from transformers import pipeline
    clf = pipeline("audio-classification", model=SER_MODEL, device=-1)
    return lambda x: {r["label"].lower(): float(r["score"]) for r in clf({"raw": x, "sampling_rate": 16000}, top_k=None)}


SER_TUNED_CLASSES = ("angry", "neutral", "happy", "sad")


def speech_emotion(wav_bytes: bytes) -> dict:
    run = _get("ses_duygu", _load_ser)
    raw = run(wav_to_float(wav_bytes))
    if SER_TUNED:
        # İnce ayar yalnızca 4 sınıf (angry/neutral/happy/sad) üzerinde yapıldı; eğitilmeyen 5 çıkışın kayan
        # logitlerini dışlayıp 4 sınıf üzerinden yeniden normalize et (sakin seste %55'e varan sızıntıyı keser).
        tot4 = sum(raw.get(k, 0.0) for k in SER_TUNED_CLASSES) or 1.0
        probs = {k: raw.get(k, 0.0) / tot4 for k in SER_TUNED_CLASSES}
    else:
        probs = {k: p for k, p in raw.items() if k not in ("other", "<unk>", "unk")}
    tot = sum(p for k, p in probs.items() if k in SER_MAP) or 1.0
    v = sum(SER_MAP[k][0] * p for k, p in probs.items() if k in SER_MAP) / tot
    a = sum(SER_MAP[k][1] * p for k, p in probs.items() if k in SER_MAP) / tot
    return {"olasiliklar": {k: round(p, 3) for k, p in probs.items()}, "valens": round(v, 3), "uyarilma": round(a, 3),
            "model": SER_MODEL + (" (ince ayarlı)" if SER_TUNED else "")}


# ============================================================ metinden duygu, churn, konu
SENT_SCALE = float(os.getenv("LOKAL_METIN_OLCEK", "0.6"))
# İngilizce oyunculu konuşmayla eğitilmiş ses duygu modeli, Türkçe öfkeli müşteriyi %80-95 "mutlu" sınıflıyor ve
# valensi yukarı çekiyordu (gerçek kullanıcı raporunda ortalama sapma +0,20). Valensteki payı %40'tan %10'a indirildi;
# uyarılmışlıkta (sesin gerginliği) kullanılmaya devam ediyor. Türkçe veriyle eğitilince artırılabilir.
# emotion2vec+ ile ses valensi Türkçede güvenilir (AUC 0,90) olduğundan pay %30; eski modelde %10 kalır.
# Metin hâlâ ağırlıklı: gerçek konuşmada sözün içeriği (şikâyet, teşekkür) oyunculu kayıtlardan daha belirleyici.
SER_VALENCE_WEIGHT = float(os.getenv("LOKAL_SES_VALENS_AGIRLIK", "0.3"))
SER_VALENCE_WEIGHT_OLD = 0.1
# Uyarılmada ses modeli (AUC 0,95) akustik ölçümden (eGeMAPS bile 0,76) çok daha iyi
SER_AROUSAL_WEIGHT = float(os.getenv("LOKAL_SES_UYARILMA_AGIRLIK", "0.7"))


_CONTRA = r"(?:ama|ancak|fakat|yalnız|lakin)"
CONTRA_WEIGHT = 3.0   # Türkçede asıl mesaj genelde zıtlık bağlacından sonra gelir ("Tamamdır, ama hemen aktarın!")


def _split_sentences(text: str) -> list[str]:
    parts = re.split(rf"(?<=[.!?…])\s+|\s*,?\s+(?={_CONTRA}\b)", text.strip(), flags=re.I)
    return [p for p in parts if len(p) > 2] or [text]


def text_sentiment(text: str) -> dict:
    """Hazır ikili (olumlu/olumsuz) model bütün mesaja bakınca en güçlü kelimeye göre ±1'e doyuyor; karışık
    mesajlarda ('Tamam, düzeldi. Ama bu kadar bekletmeyin!') çok yanılıyordu. Bu yüzden mesaj cümlelere ve
    'ama/ancak/fakat' öncesine bölünüp her parça ayrı puanlanır, ortalanır ve ölçek daraltılır (×0,6).
    Test (16 cümle, gerçek ruh haline göre): MAE 0,63 -> 0,30, korelasyon 0,57 -> 0,59.
    "ama/ancak/fakat" sonrası parçalar 3 kat ağırlıklı (kullanıcı raporunda "Tamamdır, ama hemen aktarın!" olumlu
    okunuyordu). Test (20 cümle): korelasyon 0,57 -> 0,60, MAE 0,30 -> 0,28."""
    def load():
        from transformers import pipeline
        return pipeline("text-classification", model=TEXT_MODEL, device=-1)
    clf = _get("metin_duygu", load)
    parts = _split_sentences(text[:1000])
    vals, probs_all, weights, after = [], [], [], False
    for part in parts:
        if re.match(rf"{_CONTRA}\b", part.strip(), flags=re.I):
            after = True
        weights.append(CONTRA_WEIGHT if after else 1.0)
        probs = {r["label"].lower(): float(r["score"]) for r in clf(part, top_k=None)}
        pos = sum(p for k, p in probs.items() if k.startswith(("pos", "olumlu")) or k in ("label_1",))
        neg = sum(p for k, p in probs.items() if k.startswith(("neg", "olumsuz")) or k in ("label_0",))
        vals.append(pos - neg)
        probs_all.append({"parca": part[:80], "valens": round(pos - neg, 3)})
    return {"parcalar": probs_all, "valens": round(float(np.average(vals, weights=weights)) * SENT_SCALE, 3)}


_TEXT_EMO_FAILED = False


def text_emotion(text: str) -> dict | None:
    """8 sınıflı Türkçe duygu modeliyle (BERTurk) metinden doğrudan öfke/tiksinti olasılığı çıkarır.
    'ama/ancak/fakat' sonrası parçalar daha yüksek ağırlıklıdır; model kapalıysa veya yüklenemezse None döner."""
    global _TEXT_EMO_FAILED
    if not TEXT_EMO_MODEL or _TEXT_EMO_FAILED or not (text or "").strip():
        return None
    def load():
        from transformers import pipeline
        return pipeline("text-classification", model=TEXT_EMO_MODEL, device=-1, truncation=True, max_length=256)
    try:
        clf = _get("metin_ofke", load)
    except Exception as e:  # noqa: BLE001
        _TEXT_EMO_FAILED = True
        print(f"[lokal] metin öfke modeli yüklenemedi ({str(e)[:120]}); yalnız ikili duygu modeliyle devam ediliyor", flush=True)
        return None
    parts = _split_sentences(text[:1000])
    ang_scores, weights, after = [], [], False
    agg_probs: dict[str, float] = {}
    for part in parts:
        if re.match(rf"{_CONTRA}\b", part.strip(), flags=re.I):
            after = True
        w = CONTRA_WEIGHT if after else 1.0
        weights.append(w)
        res = clf(part, top_k=None)
        if isinstance(res, list) and res and isinstance(res[0], list):
            res = res[0]
        pm = {r["label"].lower(): float(r["score"]) for r in res}
        for k, v in pm.items():
            agg_probs[k] = agg_probs.get(k, 0.0) + v * w
        p_ang = min(1.0, pm.get("öfke", pm.get("anger", 0.0)) + 0.5 * pm.get("tiksinti", pm.get("disgust", 0.0))
                    + 0.35 * pm.get("frustration", 0.0) + 0.35 * pm.get("contempt", 0.0))
        ang_scores.append(p_ang)
    w_tot = sum(weights) or 1.0
    probs_norm = {k: round(v / w_tot, 3) for k, v in agg_probs.items()}
    top_lbl = max(probs_norm, key=probs_norm.get) if probs_norm else "nötr"
    w_mean = float(np.average(ang_scores, weights=weights))
    p_eff = 0.65 * w_mean + 0.35 * max(ang_scores)
    return {"model": TEXT_EMO_MODEL, "duygu": top_lbl, "ofke_olasilik": round(min(1.0, p_eff), 3),
            "olasiliklar": probs_norm}


# Yalnızca abonelikten ayrılma niyeti. Kullanıcı raporunda "Randevuyu iptal etmem gerekiyor" cümlesi tek başına
# "iptal" kelimesi yüzünden churn %85 sayılmıştı; artık iptalin neyle ilgili olduğuna bakılıyor.
CHURN_PATTERNS = [r"(abonelik|aboneliğ|hat|sözleşme|üyelik|internet)\w*[^.!?]{0,30}(iptal|sonlandır|kapattır)",
                  r"iptal ettir", r"başka (bir )?operat", r"operatör\w* değiştir", r"(rakip|başka) (firma|şirket)",
                  r"(operatör|firma|şirket)\w*[^.!?]{0,20}geç(eceğim|iyorum|erim)", r"sizden ayrıl", r"bir daha sizinle",
                  r"iptal\w*[^.!?]{0,30}(sözleşme|abonelik|aboneliğ|hattı)"]
TOPICS = {
    # "post": Whisper "POS"u sık sık "post" diye yazıyor; kullanıcı raporunda POS cümlesi bu yüzden faturaya sayılmıştı
    "internet_kesintisi": [r"internet['’]?\w*\s+(yok|gitti|kesik|çalışmıyor|gelmiyor)", r"kesinti", r"kesildi", r"bağlantı yok",
                           r"\bpos\w*", r"\bpost\b", r"modem"],
    "hiz_sorunu": [r"yavaş", r"\bhız", r"mbps", r"kopuyor", r"donuyor", r"ping"],
    # yalın "para" çıkarıldı: "para kaybediyorum / para geçirmiyorum" internet kesintisi cümlelerinde de geçiyor
    "fatura_itirazi": [r"fatura", r"ücret", r"tutar", r"\blira\b", r"\btl\b", r"iade", r"ödeme", r"ek paket"],
    "nakil": [r"taşın", r"nakil", r"adres", r"yeni ev", r"ofis(imi)? taşı"],
}
POSITIVE = [r"teşekkür", r"sağ ?ol", r"memnun", r"sevindim", r"harika", r"süper", r"rahatladım", r"çok iyi"]
NEGATIVE = [r"rezalet", r"saçma", r"bıktım", r"yeter", r"sinir", r"mağdur", r"kabul edilemez", r"utanç", r"berbat"]


def text_cues(text: str) -> dict:
    t = _tr_lower(text)
    churn_hits = [p for p in CHURN_PATTERNS if re.search(p, t)]
    scores = {k: sum(1 for p in pats if re.search(p, t)) for k, pats in TOPICS.items()}
    konu = max(scores, key=scores.get) if max(scores.values()) > 0 else "diger"
    pos = [p.strip("\\b") for p in POSITIVE if re.search(p, t)]
    neg = [p.strip("\\b") for p in NEGATIVE if re.search(p, t)]
    return {"churn_ifadeleri": churn_hits, "konu": konu, "olumlu": pos, "olumsuz": neg}


# ============================================================ birleşik analiz (Gemini analizinin lokal karşılığı)
def _label(v: float, a: float) -> str:
    if v < -0.45 and a >= 0.55:
        return "öfke"
    if v < -0.3:
        return "hayal kırıklığı"
    if v < -0.05 and a >= 0.55:
        return "endişe"
    if v < 0.15:
        return "nötr"
    if v < 0.5:
        return "rahatlama"
    return "memnuniyet"


def _voice_cues(feats: dict, ser: dict | None) -> str:
    parts = []
    if feats.get("enerji_db") is not None:
        parts.append("yüksek ses" if feats["enerji_db"] > -16 else "alçak ses" if feats["enerji_db"] < -26 else "orta ses")
    if feats.get("konusma_hizi"):
        parts.append("hızlı konuşma" if feats["konusma_hizi"] > 3.2 else "yavaş konuşma" if feats["konusma_hizi"] < 2.0 else "normal hız")
    if feats.get("perde_dalgalanma") is not None:
        parts.append("dalgalı/gergin perde" if feats["perde_dalgalanma"] > 0.18 else "düz perde")
    if ser:
        top = max(ser["olasiliklar"], key=ser["olasiliklar"].get)
        parts.append(f"ses modeli: {SER_TR.get(top, top)} (%{ser['olasiliklar'][top] * 100:.0f})")
    return ", ".join(parts) or "–"


_BILGE_ANCHOR_CACHE: dict[str, dict] = {}
_BILGE_ANCHOR_TEXTS = {
    "ofke": [
        "Çok öfkeliyim, sinirden deliye döndüm, kendimi zor tutuyorum.",
        "Beynime kan sıçradı, sabır taşım çatladı, artık dayanamıyorum.",
        "Tepem attı, burnumdan soluyorum, sinirlerim zıpladı, yeter artık!",
        "Küplere bindim, cinlerim tepeme çıktı, çileden çıktım.",
        "Harika hizmetmiş gerçekten, günlerdir mağdur ediyorsunuz, dalga mı geçiyorsunuz?",
        "Bu ne rezalet, kabul edilemez, sözleşmemi derhal iptal edin!",
        "İki gündür işlerim durdu, beni oyalayıp duruyorsunuz, utanmıyor musunuz?",
        "Hakkımı helal etmiyorum, resmen insanı kandırıyorsunuz, yazıklar olsun.",
    ],
    "sakin": [
        "Çok teşekkür ederim, ilgilendiğiniz için çok sağ olun.",
        "Merhaba, faturam hakkında kısa bir bilgi almak istiyorum.",
        "Sorunum çözüldü, çok memnun kaldım, iyi günler dilerim.",
        "Sakin bir şekilde durumumu aktarmak istiyorum, yardımcı olabilir misiniz?",
        "Tamam anladım, yeni adresime nakil işlemi yaptırmak istiyorum.",
        "İyi çalışmalar, paket detaylarımı ve hızımı öğrenebilir miyim?",
        "Elinize sağlık, hızlıca hallettiniz, teşekkürler.",
    ],
    "uzuntu": [
        "Biraz endişeliyim, internet ne zaman gelir acaba?",
        "Üzüldüm ama ne yapalım, bekleyeceğim.",
        "Kafam karıştı, faturadaki bu kalemi tam anlayamadım.",
        "Biraz hayal kırıklığına uğradım, net bilgi verebilir misiniz?",
        "Çaresiz kaldım, nasıl düzelteceğimizi bilemiyorum.",
    ],
}


def _ollama_embed(model: str, texts: list[str]) -> np.ndarray:
    out = _ollama("/api/embed", {"model": model, "input": texts, "keep_alive": "30m"}, timeout=60)
    embs = out.get("embeddings")
    if not embs:
        raise RuntimeError(f"Embedding alınamadı ({model})")
    arr = np.asarray(embs, dtype=np.float32)
    norms = np.linalg.norm(arr, axis=1, keepdims=True) + 1e-9
    return arr / norms


def bilge_semantic_anger(text: str) -> dict | None:
    """TÜBİTAK Bilge-embedding-1B (Ollama GGUF) ile anlamsal Türkçe öfke & deyim/kinaye puanlaması."""
    if not (text or "").strip():
        return None
    installed = {m.get("name", "") for m in _ollama_installed_models()}
    mdl = next((n for n in installed if "bilge" in n.lower() and "embed" in n.lower()), None)
    if not mdl:
        return None
    t0 = time.time()
    try:
        if mdl not in _BILGE_ANCHOR_CACHE:
            _BILGE_ANCHOR_CACHE[mdl] = {k: _ollama_embed(mdl, v) for k, v in _BILGE_ANCHOR_TEXTS.items()}
        anchors = _BILGE_ANCHOR_CACHE[mdl]
        vec = _ollama_embed(mdl, [text[:600]])[0]
        def top_sim(mat: np.ndarray, k: int = 3) -> float:
            sims = np.sort(mat @ vec)
            return float(np.mean(sims[-min(k, len(sims)):]))
        s_ang = top_sim(anchors["ofke"], 3)
        s_calm = top_sim(anchors["sakin"], 3)
        s_sad = top_sim(anchors["uzuntu"], 2)
        margin = s_ang - max(s_calm, 0.94 * s_sad)
        # Kalibrasyon: margin ~ 0.00 -> 0.12, margin >= 0.11 -> ~0.95 (sakin cümlede margin < 0 -> 0.0)
        p_ang = float(np.clip((margin + 0.015) / 0.125, 0.0, 1.0))
        return {
            "model": mdl,
            "ofke_olasilik": round(p_ang, 3),
            "benzerlik_ofke": round(s_ang, 3),
            "benzerlik_sakin": round(s_calm, 3),
            "benzerlik_uzuntu": round(s_sad, 3),
            "fark": round(margin, 3),
            "ms": round((time.time() - t0) * 1000),
        }
    except Exception as e:  # noqa: BLE001
        print(f"[lokal] Bilge-embedding hatası: {e}", flush=True)
        return None


class TurkishAngerJudge(BaseModel):
    ofke_skoru: float = 0.0
    deyim_veya_kinaye: bool = False
    tespit_edilen_ifade: str = ""
    duygu: str = "nötr"
    gerekce: str = ""


_JUDGE_SYS = (
    "Sen Türkçe dil, deyim, argo ve çağrı merkezi duygusal analiz uzmanısın. "
    "Sana verilen müşteri cümlesini YALNIZCA SÖZLERİNE VE TÜRKÇE ANLAMINA bakarak değerlendir.\n"
    "Özellikle şunlara dikkat et:\n"
    "- Öfke içeren Türkçe deyimler ('beynime kan sıçradı', 'tepem attı', 'sabır taşım çatladı', 'burnumdan soluyorum', "
    "'küplere bindim', 'cinlerim tepeme çıktı', 'gözüm döndü', 'sinirlerim zıpladı', 'çileden çıktım' vb.) -> ofke_skoru 2.5 - 3.8.\n"
    "- Kinaye / iğneleme / ironi ('harika hizmetmiş gerçekten 3 gündür internet yok', 'bravo size') -> ofke_skoru 2.2 - 3.3, deyim_veya_kinaye: true.\n"
    "- Doğrudan sitem, tehdit, hakaret, iptal çıkışı -> ofke_skoru 2.0 - 4.0.\n"
    "- Sadece bilgi soran, sakin teşekkür eden, memnun müşteri -> ofke_skoru 0.0 - 0.5, deyim_veya_kinaye: false.\n"
    "- Üzgün/endişeli ama öfkesiz müşteri -> ofke_skoru 0.4 - 1.2.\n"
    "Alanlar: ofke_skoru (0.0 ile 4.0 arası sayı), deyim_veya_kinaye (true/false), "
    "tespit_edilen_ifade (varsa deyim/kinaye, yoksa boş string), "
    "duygu (öfke|hayal kırıklığı|endişe|küskünlük|nötr|memnuniyet), gerekce (en fazla 1 kısa Türkçe cümle)."
)


def llm_semantic_anger(text: str, model_spec: str | None = None) -> dict | None:
    """Seçili LLM'i (örn. TÜBİTAK BİLGE-9B veya bulut LLM) Türkçe deyim/kinaye & örtülü öfke yargıcı olarak çalıştırır."""
    if not (text or "").strip():
        return None
    prov, mdl = parse_llm_spec(model_spec)
    t0 = time.time()
    try:
        r = chat_json(_JUDGE_SYS, f'Müşteri cümlesi:\n"{text[:600]}"', TurkishAngerJudge,
                      temperature=0.1, history=None, model=f"{prov}:{mdl}")
        score = float(np.clip(float(r.ofke_skoru), 0.0, 4.0))
        return {
            "model": f"{prov}:{mdl}",
            "ofke_skoru": round(score, 2),
            "ofke_olasilik": round(score / 4.0, 3),
            "deyim_veya_kinaye": bool(r.deyim_veya_kinaye),
            "tespit_edilen_ifade": (r.tespit_edilen_ifade or "").strip()[:120],
            "duygu": (r.duygu or "nötr").strip(),
            "gerekce": (r.gerekce or "").strip()[:220],
            "ms": round((time.time() - t0) * 1000),
        }
    except Exception as e:  # noqa: BLE001
        print(f"[lokal] LLM anlamsal yargıç hatası ({mdl}): {e}", flush=True)
        return {"model": f"{prov}:{mdl}", "hata": str(e)[:160], "ms": round((time.time() - t0) * 1000)}


def analyze(text: str, wav_bytes: bytes | None, acoustic: dict | None, ser: dict | None = None,
            text_engine: str | None = None, llm_spec: str | None = None) -> dict:
    """Gemini analiziyle aynı alanları üretir. Füzyon:
       valens    = 0,7 × metin duygu modeli + 0,3 × ses duygu modeli (ses yoksa yalnızca metin) + kelime ipuçları
       uyarılma  = 0,7 × ses duygu modeli + 0,3 × akustik gerginlik
       (eski superb modeline düşülürse valenste ses payı 0,1)
       churn     = sigmoid(−3·(valens + 0,2)); açık ayrılma ifadesi varsa en az 0,85"""
    tx = text_sentiment(text)
    tx_emo = text_emotion(text)
    cues = text_cues(text)
    eng = (text_engine or ACTIVE_TEXT_ENGINE or "standart").strip().lower()
    bilge_sem = bilge_semantic_anger(text) if eng in ("bilge_embed", "bilge_full") else None
    llm_sem = llm_semantic_anger(text, llm_spec) if eng in ("llm_judge", "bilge_full") else None
    if ser is None and wav_bytes:
        ser = speech_emotion(wav_bytes)
    v_text = tx["valens"] + 0.08 * len(cues["olumlu"]) - 0.08 * len(cues["olumsuz"])
    if bilge_sem and bilge_sem.get("ofke_olasilik", 0.0) >= 0.45:
        v_text = min(v_text, -0.35 - 0.55 * bilge_sem["ofke_olasilik"])
    if llm_sem and not llm_sem.get("hata") and llm_sem.get("ofke_skoru", 0.0) >= 1.6:
        v_text = min(v_text, -0.30 - 0.16 * llm_sem["ofke_skoru"])
    wv = SER_VALENCE_WEIGHT if SER_MODEL.startswith("emotion2vec") else SER_VALENCE_WEIGHT_OLD
    v = (1 - wv) * v_text + wv * ser["valens"] if ser else v_text
    v = float(np.clip(v, -1, 1))
    ac = (acoustic or {}).get("akustik_uyarilma")
    if ser and ac is not None:
        a = SER_AROUSAL_WEIGHT * ser["uyarilma"] + (1 - SER_AROUSAL_WEIGHT) * ac
    elif ser:
        a = ser["uyarilma"]
    elif ac is not None:
        a = ac
    else:
        a = float(np.clip(0.35 + 0.5 * max(0.0, -v), 0, 1))
    churn = float(1 / (1 + np.exp(3 * (v + 0.2))))
    if cues["churn_ifadeleri"]:
        churn = max(churn, 0.85)
    metin_ip = []
    if cues["churn_ifadeleri"]:
        metin_ip.append("ayrılma/iptal ifadesi")
    if cues["olumsuz"]:
        metin_ip.append("olumsuz: " + ", ".join(cues["olumsuz"]))
    if cues["olumlu"]:
        metin_ip.append("olumlu: " + ", ".join(cues["olumlu"]))
    metin_ip.append(f"metin modeli valensi {tx['valens']:+.2f}")
    if tx_emo and tx_emo.get("ofke_olasilik", 0.0) >= 0.25:
        metin_ip.append(f"metin öfke %{tx_emo['ofke_olasilik'] * 100:.0f} ({tx_emo['duygu']})")
    if bilge_sem and bilge_sem.get("ofke_olasilik", 0.0) >= 0.35:
        metin_ip.append(f"BİLGE-embed öfke %{bilge_sem['ofke_olasilik'] * 100:.0f}")
    if llm_sem and not llm_sem.get("hata"):
        extra = f" · deyim/kinaye: {llm_sem['tespit_edilen_ifade']}" if llm_sem.get("tespit_edilen_ifade") else ""
        metin_ip.append(f"LLM anlama {llm_sem['ofke_skoru']:.1f}/4 ({llm_sem['duygu']}{extra})")
    return {
        "transkript": text, "duygu": _label(v, a), "valens": round(v, 3), "uyarilma": round(float(a), 3),
        "churn_riski": round(churn, 3), "konu": cues["konu"],
        "ses_ipuclari": _voice_cues(acoustic or {}, ser), "metin_ipuclari": "; ".join(metin_ip),
        "lokal_ayrinti": {
            "metin_modeli": tx, "metin_duygu_modeli": tx_emo, "ses_modeli": ser,
            "kelime_ipuclari": cues, "valens_metin": round(v_text, 3),
            "metin_motoru": eng, "bilge_anlamsal": bilge_sem, "llm_anlama": llm_sem,
        },
    }


# ============================================================ seslendirme (Piper)
def _piper_voice(name: str):
    def load():
        from huggingface_hub import hf_hub_download
        from piper import PiperVoice
        repo, onnx, cfg = PIPER_VOICES.get(name, PIPER_VOICES["dfki"])
        return PiperVoice.load(hf_hub_download(repo, onnx), config_path=hf_hub_download(repo, cfg))
    return _get(f"piper_{name}", load)


# Chatterbox 'exaggeration' (duygu yoğunluğu): asistanın tonuna göre
_CB_EXAGGERATION = [("warm, slow", 0.35), ("upbeat", 0.75), ("professional", 0.4), ("friendly", 0.55)]


def style_params(style: str) -> dict:
    """Gemini tarzı tonlama talimatını Piper parametrelerine çevirir.
    length_scale > 1 yavaşlatır; volume ses yüksekliği; pitch perde çarpanı."""
    s = style.lower()
    # Psikoakustik karşılıklar (Juslin & Laukka 2003): yüksek uyarılma = hızlı, yüksek sesli, perdesi ve perde
    # değişkenliği yüksek; düşük uyarılma = yavaş, alçak, düz. rms_db: konuşmalı bölümlerin hedef ses seviyesi (dBFS).
    # noise / noise_w: Piper'ın tını ve süre değişkenliği (varsayılan 0,667 / 0,8): yüksek = daha canlı, düzensiz.
    table = [  # anahtar, hız (length_scale), rms_db, perde, noise, noise_w
        ("angry", 0.82, -13.0, 1.05, 0.80, 1.00), ("irritated", 0.90, -16.0, 1.03, 0.72, 0.90),
        ("tired", 1.10, -23.0, 0.97, 0.55, 0.60), ("calmer", 1.06, -21.0, 0.99, 0.60, 0.70),
        ("happy", 0.96, -17.0, 1.05, 0.70, 0.85), ("warm, slow", 1.15, -20.0, 0.98, 0.60, 0.70),
        ("upbeat", 0.92, -17.0, 1.05, 0.72, 0.90), ("professional", 0.98, -19.0, 1.0, 0.62, 0.75),
        ("friendly", 1.0, -19.0, 1.02, 0.66, 0.80),
    ]
    for key, ls, rms_db, pitch, ns, nw in table:
        if key in s:
            return {"length_scale": ls, "rms_db": rms_db, "pitch": pitch, "noise": ns, "noise_w": nw}
    return {"length_scale": 1.0, "rms_db": -19.0, "pitch": 1.0, "noise": 0.667, "noise_w": 0.8}


def _synth(voice, text: str, length_scale: float, noise: float = 0.667, noise_w: float = 0.8) -> tuple[np.ndarray, int]:
    """piper-tts sürümleri arasında API farkı var: ikisini de destekle."""
    sr = voice.config.sample_rate
    try:  # piper-tts >= 1.3
        from piper import SynthesisConfig
        chunks = voice.synthesize(text, syn_config=SynthesisConfig(length_scale=length_scale, noise_scale=noise,
                                                                   noise_w_scale=noise_w))
        arrs = [c.audio_float_array for c in chunks]
        return (np.concatenate(arrs) if arrs else np.zeros(1, np.float32)), sr
    except ImportError:  # eski sürüm (1.2): synthesize(text, wav_file, length_scale=...)
        buf = io.BytesIO()
        with wave.open(buf, "wb") as w:
            voice.synthesize(text, w, length_scale=length_scale)
        return wav_to_float(buf.getvalue(), sr), sr


def tts(text: str, style: str, voice_name: str) -> bytes:
    from . import config
    from .tr_text import normalize_tr
    # ElevenLabs doğal Türkçe sayıları/birimleri (%30, 50 GB, 240 TL, 4 saat) kendi akıcı okur;
    # normalize_tr yalnızca bunları okuyamayan Piper/Chatterbox için uygulanır.
    if voice_name == config.AGENT_VOICE and AGENT_TTS_ENGINE == "elevenlabs" and ELEVEN_KEY and AGENT_ELEVEN_VOICE:
        wav = eleven_tts(text, style, AGENT_ELEVEN_VOICE, model_id=AGENT_ELEVEN_MODEL)
        if wav:
            return wav
    if voice_name != config.AGENT_VOICE and CUSTOMER_TTS == "elevenlabs" and ELEVEN_KEY and ELEVEN_VOICES.get(voice_name):
        wav = eleven_tts(text, style, ELEVEN_VOICES[voice_name])
        if wav:
            return wav
    # Rakam, saat, yüzde, para birimi, kısaltma: "16:00" -> "on altı", "%30" -> "yüzde otuz", "50 GB" -> "elli gigabayt".
    # Test (12 cümle × 2, Whisper medium ile geri dinleme): kelime hata oranı %9,4 -> %2,9.
    text = normalize_tr(text)
    if voice_name == config.AGENT_VOICE and TTS_ENGINE == "chatterbox":
        from . import chatterbox_tts
        ex = next((v for k, v in _CB_EXAGGERATION if k in style.lower()), 0.5)
        x, sr = _get("chatterbox", _load_chatterbox).synthesize(text, exaggeration=ex)
        return float_to_wav((x / (np.max(np.abs(x)) + 1e-6) * 0.9).astype(np.float32), sr)
    if voice_name == config.AGENT_VOICE:
        piper_name, base_pitch = AGENT_PIPER_VOICE, AGENT_PITCH
    else:
        piper_name, base_pitch = CUSTOMER_PIPER_VOICES.get(voice_name, ("dfki", 0.9))
    p = style_params(style)
    pitch = base_pitch * p["pitch"]
    voice = _piper_voice(piper_name)
    # Perde (yalnızca küçük farklar için): sesi `pitch` kadar yavaş üretip örnekleme hızını `pitch` kadar artırınca süre
    # aynı kalır, perde yükselir. Büyük oranlar (eskiden ×1,24) sesi yapaylaştırdığı için artık en fazla ~%6.
    x, sr = _synth(voice, text, p["length_scale"] * pitch, p["noise"], p["noise_w"])
    return float_to_wav(_set_loudness(x, p["rms_db"]), int(round(sr * pitch)))


def _set_loudness(x: np.ndarray, rms_db: float) -> np.ndarray:
    """Konuşmalı bölümlerin ses seviyesini hedefe getirir (eskiden tepe değere göre normalleştiriliyordu: her duygu
    aynı yükseklikte çıkıyor, akustik analiz her turda 'yüksek ses' görüyordu). Tepe en fazla 0,98."""
    x = x.astype(np.float32)
    fr = 640
    n = max(1, x.size // fr)
    rms = np.sqrt(np.mean(x[: n * fr].reshape(n, fr) ** 2, axis=1) + 1e-12)
    voiced = rms[rms >= np.percentile(rms, 40)]
    cur = 20 * np.log10(np.mean(voiced) + 1e-9)
    y = x * (10 ** ((rms_db - cur) / 20))
    peak = np.max(np.abs(y)) + 1e-9
    return (y * min(1.0, 0.98 / peak)).astype(np.float32)


# ============================================================ ısınma
def _load_chatterbox():
    from . import chatterbox_tts
    chatterbox_tts.warmup()
    return chatterbox_tts


def warmup():
    """Uygulama açılırken modelleri arka planda yükler (ilk görüşme beklemesin)."""
    def run():
        if PRIVATE_OLLAMA:
            start_private_ollama()
        check_ollama()
        for name, fn in (("whisper", lambda: transcribe(float_to_wav(np.zeros(16000, np.float32), 16000))),
                         ("metin_duygu", lambda: text_sentiment("merhaba")),
                         ("metin_ofke", lambda: text_emotion("merhaba")),
                         ("ses_duygu", lambda: speech_emotion(float_to_wav(np.zeros(16000, np.float32), 16000))),
                         ("yazim_denetimi", lambda: __import__("core.tr_check", fromlist=["warmup"]).warmup()),
                         ("piper", lambda: [_piper_voice(v) for v in {AGENT_PIPER_VOICE, *[x[0] for x in CUSTOMER_PIPER_VOICES.values()]}]),
                         *([("chatterbox", lambda: _get("chatterbox", _load_chatterbox))] if TTS_ENGINE == "chatterbox" else [])):
            try:
                fn()
            except Exception as e:  # noqa: BLE001
                STATUS.setdefault(name, f"HATA: {e}")
                print(f"[lokal] {name} yüklenemedi: {e}", flush=True)
        print("[lokal] model durumu:", json.dumps(STATUS, ensure_ascii=False), flush=True)
    threading.Thread(target=run, daemon=True).start()
