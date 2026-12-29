"""Duygu Avcısı - web sunucusu.  Çalıştırma:  python app.py   ->  http://localhost:8000"""
from __future__ import annotations

import json
import random
from contextlib import asynccontextmanager
import threading
import traceback

import uvicorn
from fastapi import FastAPI, HTTPException
from fastapi.responses import FileResponse, HTMLResponse, JSONResponse, Response, StreamingResponse
from fastapi.staticfiles import StaticFiles
from pydantic import BaseModel

from core import config, report
from core.call import Call, run_fast
from core.catalog import ISSUES, PERSONAS, STRATEGIES, TONES
from core.learner import GlobalModel

@asynccontextmanager
async def lifespan(_app):
    if config.default_mode() == "lokal":
        from core import local
        print("[lokal] modeller arka planda yükleniyor (ilk açılışta indirme birkaç dakika sürebilir)…", flush=True)
        local.warmup()
    yield


app = FastAPI(title="Duygu Avcısı", lifespan=lifespan)
GLOBAL = GlobalModel()
CALLS: dict[str, Call] = {}
RECORDINGS: dict[str, dict] = {}        # görüşme id -> {persona, events}
REC_DIR = config.DATA_DIR / "kayitlar"
REC_DIR.mkdir(exist_ok=True)


def _record(c: Call, tip: str, data: dict):
    """Sesli görüşmeleri kaydeder; panelden API kullanmadan tekrar oynatılabilir (demo güvencesi)."""
    rec = RECORDINGS.setdefault(c.id, {"id": c.id, "persona": c.persona_id, "ses": c.audio, "mod": c.mode, "events": []})
    rec["events"].append({"tip": tip, "data": data})
    if c.ended and tip == "asistan" and c.mode != "mock":
        rec["sonuc"] = c.outcome
        (REC_DIR / f"{c.id}.json").write_text(json.dumps(rec, ensure_ascii=False), encoding="utf-8")
LOCK = threading.Lock()
CALL_LOCKS: dict[str, threading.Lock] = {}


def _call_lock(cid: str) -> threading.Lock:
    with LOCK:
        return CALL_LOCKS.setdefault(cid, threading.Lock())


@app.exception_handler(Exception)
async def on_error(_, exc: Exception):
    traceback.print_exc()
    return JSONResponse(status_code=500, content={"hata": f"{type(exc).__name__}: {exc}"})


class StartReq(BaseModel):
    persona: str = "rastgele"
    ses: bool = True


class TrainReq(BaseModel):
    n: int = 60


MODE_NAMES = {"gemini": "GEMINI", "lokal": "LOKAL (Ollama + Hugging Face, kota yok)", "mock": "DEMO (API anahtarı yok)"}


def _models():
    if config.default_mode() == "lokal":
        from core import local
        ses = f"ElevenLabs ({local.AGENT_ELEVEN_MODEL})" if (local.AGENT_TTS_ENGINE == "elevenlabs" and local.ELEVEN_KEY) else "Piper"
        return {"metin": local.LLM_MODEL, "ses": ses}
    return {"metin": config.TEXT_MODEL, "ses": config.TTS_MODEL}


def _local_status():
    if config.default_mode() != "lokal":
        return None
    from core import local
    return local.STATUS


@app.get("/")
def index():
    return FileResponse(config.ROOT / "static" / "index.html")


@app.get("/api/info")
def info():
    return {
        "mod": config.default_mode(),
        "metin_modeli": _models()["metin"], "tts_modeli": _models()["ses"],
        "lokal_durum": _local_status(),
        "kayitlar": recordings(),
        "personalar": {k: {"ad": v["ad"], "ozet": v["ozet"], "sorunlar": [ISSUES[i]["ad"] for i in v["sorunlar"]],
                           "tercih_strateji": v["tercih_strateji"], "tercih_ton": v["tercih_ton"]}
                       for k, v in PERSONAS.items()},
        "stratejiler": {k: v["ad"] for k, v in STRATEGIES.items()},
        "tonlar": {k: v["ad"] for k, v in TONES.items()},
        "bolumler": GLOBAL.episodes[-200:],
    }


def _get(cid) -> Call:
    if cid not in CALLS:
        raise HTTPException(404, "Görüşme bulunamadı")
    return CALLS[cid]


@app.post("/api/call/start")
def start(req: StartReq):
    sim_pids = [k for k, v in PERSONAS.items() if not v.get("gercek_turlar")]
    pid = req.persona if req.persona in PERSONAS else random.choice(sim_pids or list(PERSONAS))
    c = Call(pid, GLOBAL, audio=req.ses)
    CALLS[c.id] = c
    turn = c.customer_turn()
    _record(c, "musteri", turn)
    return {"id": c.id, "persona": pid, "mod": c.mode, "ses": c.audio, "tur": turn}


@app.post("/api/call/{cid}/agent")
def agent(cid: str):
    c = _get(cid)
    with _call_lock(cid):
        out = c.agent_turn()
    _record(c, "asistan", out)
    return out


@app.post("/api/call/{cid}/agent_stream")
def agent_stream(cid: str):
    """Cümle cümle seslendirme (lokal + sesli mod): Server-Sent Events akışı. Olaylar için bkz. Call.agent_turn_stream."""
    c = _get(cid)

    def gen():
        with _call_lock(cid):
            try:
                for ev in c.agent_turn_stream():
                    if ev.get("tip") == "son":
                        _record(c, "asistan", {k: v for k, v in ev.items() if k != "tip"})
                    yield "data: " + json.dumps(ev, ensure_ascii=False, default=float) + "\n\n"
            except Exception as e:  # noqa: BLE001
                traceback.print_exc()
                yield "data: " + json.dumps({"tip": "hata", "hata": f"{type(e).__name__}: {e}"}, ensure_ascii=False) + "\n\n"

    return StreamingResponse(gen(), media_type="text/event-stream", headers={"Cache-Control": "no-cache"})


@app.post("/api/call/{cid}/customer")
def customer(cid: str):
    c = _get(cid)
    if c.ended:
        raise HTTPException(400, "Görüşme bitti")
    with _call_lock(cid):
        out = c.customer_turn()
    _record(c, "musteri", out)
    return out


@app.get("/api/recordings")
def recordings():
    out = []
    for f in sorted(REC_DIR.glob("*.json"), key=lambda f: f.stat().st_mtime, reverse=True):
        r = json.loads(f.read_text(encoding="utf-8"))
        out.append({"id": r["id"], "persona": r["persona"], "ad": PERSONAS[r["persona"]]["ad"], "sonuc": r.get("sonuc"),
                    "ses": r.get("ses"), "tur": sum(e["tip"] == "asistan" for e in r["events"]), "zaman": f.stat().st_mtime})
    return out


@app.get("/api/recordings/{rid}")
def recording(rid: str):
    f = REC_DIR / f"{rid}.json"
    if not f.exists():
        raise HTTPException(404, "Kayıt bulunamadı")
    report.ensure_from_recordings(REC_DIR)              # oynatılan kaydın raporu hazır olsun
    rec = json.loads(f.read_text(encoding="utf-8"))
    rec["rapor"] = f"/raporlar/{rid}"
    return rec


@app.get("/raporlar", response_class=HTMLResponse)
def reports_index():
    report.ensure_from_recordings(REC_DIR)
    return report.index_html()


def _report_file(rid: str, name: str):
    if rid.isalnum() and not (report.REPORT_DIR / rid / "rapor.html").exists() and (REC_DIR / f"{rid}.json").exists():
        report.ensure_from_recordings(REC_DIR)          # kayıtlı görüşmenin raporu henüz yoksa üret
    f = report.REPORT_DIR / rid / name
    if not rid.isalnum() or not f.exists():
        raise HTTPException(404, "Rapor bulunamadı")
    return f


@app.get("/raporlar/{rid}", response_class=HTMLResponse)
def report_html(rid: str):
    return _report_file(rid, "rapor.html").read_text(encoding="utf-8")


@app.get("/raporlar/{rid}/html")
def report_html_download(rid: str):
    """Raporu tek başına açılabilen HTML dosyası olarak indirir (CSS ve grafikler dosyanın içinde)."""
    data = _report_file(rid, "rapor.html").read_bytes()
    return Response(data, media_type="text/html; charset=utf-8",
                    headers={"Content-Disposition": f'attachment; filename="duygu-raporu-{rid}.html"'})


@app.get("/raporlar/{rid}/csv")
def report_csv(rid: str):
    data = _report_file(rid, "rapor.csv").read_bytes()
    return Response(data, media_type="text/csv; charset=utf-8",
                    headers={"Content-Disposition": f'attachment; filename="duygu-raporu-{rid}.csv"'})


@app.get("/raporlar/{rid}/json")
def report_json(rid: str):
    return FileResponse(_report_file(rid, "rapor.json"), media_type="application/json")


@app.post("/api/train")
def train(req: TrainReq):
    n = max(1, min(req.n, 500))
    seed = random.randint(0, 10**6)
    with LOCK:
        learned = run_fast(GLOBAL, n, seed=seed)
        baseline = run_fast(GLOBAL, n, seed=seed, policy="rastgele")
    return {"ogrenen": learned, "rastgele": baseline, "bolumler": GLOBAL.episodes[-200:]}


@app.post("/api/reset")
def reset():
    GLOBAL.reset()
    return {"ok": True}


# ------------------------------------------------------------------ test seti: kayıt + etiketleme (Aşama 1, A2)
from fastapi import Request  # noqa: E402
from core import etiket  # noqa: E402


@app.get("/etiket")
def etiket_page():
    return FileResponse(config.ROOT / "static" / "etiket.html")


@app.get("/api/etiket/kartlar")
def etiket_kartlar():
    return {"kartlar": [{"id": k, "kategori": c, "durum": d, "cumle": t} for k, c, d, t in etiket.KARTLAR],
            "kategoriler": etiket.KATEGORILER, "suc": etiket.SUC}


@app.post("/api/etiket/kayit")
async def etiket_kayit(request: Request, konusmaci: str = "", kart: str = "", hedef: str = "", not_: str = ""):
    wav = await request.body()
    if len(wav) < 1000 or wav[:4] != b"RIFF":
        raise HTTPException(400, "WAV bekleniyor")
    return etiket.save_recording(wav, konusmaci, kart or None, hedef or None, not_)


@app.get("/api/etiket/kayitlar")
def etiket_kayitlar():
    return {"kayitlar": etiket.recordings()}


@app.post("/api/etiket/puan")
async def etiket_puan(request: Request):
    return etiket.save_rating(await request.json())


@app.get("/api/etiket/ozet")
def etiket_ozet():
    return etiket.summary()


@app.get("/api/etiket/csv")
def etiket_csv():
    return Response(etiket.to_csv(), media_type="text/csv; charset=utf-8",
                    headers={"Content-Disposition": 'attachment; filename="etiketler.csv"'})


@app.post("/api/etiket/degerlendir")
def etiket_degerlendir(min_n: int = 1):
    with LOCK:
        return etiket.evaluate(min_raters=max(1, min_n))


etiket.AUDIO.mkdir(parents=True, exist_ok=True)
app.mount("/etiket-ses", StaticFiles(directory=etiket.AUDIO), name="etiket-ses")


# ------------------------------------------------------------------ canlı gerçek ses testi & demo (/canli)
import io as _io  # noqa: E402
import time as _time  # noqa: E402
import uuid as _uuid  # noqa: E402
from core import emotion as _emotion  # noqa: E402

DEMO_SENARYO_DIR = config.DATA_DIR / "demo_senaryo"
DEMO_SENARYO_DIR.mkdir(parents=True, exist_ok=True)
app.mount("/demo-ses", StaticFiles(directory=DEMO_SENARYO_DIR), name="demo-ses")

CANLI_SENARYO = {
    "ad": "İnternet Kesintisi · Gerçek Sesli Senaryo",
    "ozet": "4 turluk gerçek insan sesleri + canlı asistan yanıtları",
    "turlar": [
        {"tur": 1, "dosya": "tur1.wav", "baslik": "Tur 1 · Öfke Patlaması", "aciklama": "Gerçek insan açılış şikâyeti"},
        {"tur": 2, "dosya": "tur2.wav", "baslik": "Tur 2 · Kızgın Sitem", "aciklama": "Bekleme süresine tepki (25-30 dk)"},
        {"tur": 3, "dosya": "tur3.wav", "baslik": "Tur 3 · Yumuşama / Soru", "aciklama": "Kopukluğun nedenini sorguluyor"},
        {"tur": 4, "dosya": "tur4.wav", "baslik": "Tur 4 · Sakin & Teşekkür", "aciklama": "Çözüm sonrası memnun kapanış"},
    ],
}

CANLI_ORNEKLER = [
    {"id": "4fb76f961f", "etiket": "0 · Sakin", "aciklama": "Temiz bilgilendirme (FLEURS)"},
    {"id": "8eab9a9d23", "etiket": "1 · Huzursuz", "aciklama": "Hafif tepki (gerçek konuşma)"},
    {"id": "6d93300f44", "etiket": "2 · Kızgın", "aciklama": "Sert sitem (gerçek konuşma)"},
    {"id": "cc0d920eb4", "etiket": "3 · Çok Kızgın", "aciklama": "Yüksek öfke (gerçek konuşma)"},
]
CANLI_SESSIONS: dict[str, dict] = {}


def _get_canli_session(oturum: str) -> dict:
    from core.learner import CallLearner
    import numpy as np
    if oturum not in CANLI_SESSIONS:
        CANLI_SESSIONS[oturum] = {
            "hist": [],
            "events": [],
            "started_at": _time.time(),
            "last_user_ses": None,
            "learner": CallLearner(GLOBAL, np.random.default_rng()),
            "prev_ofke": None,
            "prev_valens": None,
            "last_move": None,
            "done_tools": {},          # tool_key -> {arac, ad, sonuc, kayit}
            "tool_counter": 48300 + random.randint(0, 600),
            "turns": 0,
        }
    return CANLI_SESSIONS[oturum]


def _to_16k_mono_wav(raw: bytes) -> bytes:
    """Tarayıcıdan veya dosyadan gelen herhangi bir WAV'ı güvenle 16 kHz mono PCM16 WAV'a çevirir."""
    import numpy as np
    import soundfile as sf
    from core.local import float_to_wav
    x, sr = sf.read(_io.BytesIO(raw), dtype="float32", always_2d=True)
    x = x.mean(axis=1)
    if sr != 16000:
        import librosa
        x = librosa.resample(x, orig_sr=sr, target_sr=16000)
    if x.size < 1600:
        raise HTTPException(400, "Ses kaydı çok kısa (en az 0,2 sn konuşun).")
    return float_to_wav(np.clip(x, -1.0, 1.0), 16000)


class CanliReply(BaseModel):
    cevap: str
    araclar: list[str] = []


CANLI_TOOL_META = {
    "ariza_kaydi_ac":      {"ad": "Arıza Kaydı",         "ikon": "🔧"},
    "teknisyen_randevusu": {"ad": "Teknisyen Randevusu", "ikon": "👷"},
    "hat_optimizasyonu":   {"ad": "Hat Optimizasyonu",   "ikon": "⚡"},
    "fatura_incele_iade":  {"ad": "Fatura İadesi",       "ikon": "💳"},
    "nakil_islemi":        {"ad": "Adres Nakli",         "ikon": "📦"},
    "kampanya_tanimla":    {"ad": "Telafi Kampanyası",   "ikon": "🎁"},
}

_TOOL_LEAK_SUBS = [
    (r"\bariza_kaydi_ac\s+ile\s+arıza\s+kaydı", "arıza kaydı"),
    (r"\bariza_kaydi_ac\b", "arıza kaydı"),
    (r"\bteknisyen_randevusu\s+ile\s+teknisyen\s+randevusu", "teknisyen randevusu"),
    (r"\bteknisyen_randevusu\b", "teknisyen randevusu"),
    (r"\bhat_optimizasyonu\b", "hat optimizasyonu"),
    (r"\bfatura_incele_iade\b", "fatura inceleme ve iade"),
    (r"\bnakil_islemi\b", "adres nakli"),
    (r"\bkampanya_tanimla\b", "telafi kampanyası"),
]


def _clean_tool_leaks(text: str) -> str:
    import re as _re
    t = (text or "").strip()
    for pat, rep in _TOOL_LEAK_SUBS:
        t = _re.sub(pat, rep, t, flags=_re.I)
    t = _re.sub(r"\s{2,}", " ", t).strip()
    return t[:1].upper() + t[1:] if t else t


_TOOL_CUST_CUES = {
    "ariza_kaydi_ac":      r"internet|kesik|kesinti|kesildi|bağlantı|baglanti|modem|pos\b|hat\b|çalışmıyor|calismiyor|gelmiyor|arıza|ariza",
    "teknisyen_randevusu": r"internet|kesik|kesinti|modem|teknisyen|ekip|randevu|arıza|ariza|gelmedi|adres",
    "hat_optimizasyonu":   r"internet|hız|hiz|yavaş|yavas|kopuyor|donuyor|ping|mbps|hat\b|kesinti",
    "fatura_incele_iade":  r"fatura|ücret|ucret|tutar|iade|paket|tl\b|lira|ödeme|odeme|fazla|kesmiş|kesmis",
    "nakil_islemi":        r"nakil|taşın|tasin|adres|yeni ev|ofis",
    "kampanya_tanimla":    r"iptal|ayrıl|ayril|başka operatör|baska operator|sözleşme|sozlesme|indirim|kampanya|telafi",
}


def _filter_relevant_tools(tools: list[str], cust_text: str, konu: str, ofke: float) -> list[str]:
    """Müşterinin gerçekte bahsetmediği bir sorun için modelin uydurduğu araçları (örn. 'Mabii' -> arıza kaydı) engeller."""
    import re as _re
    low = (cust_text or "").lower()
    has_any_telecom = (konu != "diger") or any(_re.search(p, low) for p in _TOOL_CUST_CUES.values())
    if not has_any_telecom:
        return []
    out = []
    for tk in tools:
        pat = _TOOL_CUST_CUES.get(tk)
        if pat and (_re.search(pat, low) or (tk == "kampanya_tanimla" and ofke >= 2.5 and has_any_telecom)):
            out.append(tk)
    return out


def _canli_reply(oturum: str, analiz: dict, senaryo: bool = False) -> dict | None:
    """Canlı operatör yanıtı: Bandit ödül/strateji güncellemesi + araç/işlem çalıştırma + tam hafızalı chatbot + ElevenLabs."""
    from core import llm, local
    from core.catalog import TOOLS
    from core.call import LOCAL_AGENT_SYSTEM, TOOL_HINTS, ascii_tr
    import re as _re

    sess = _get_canli_session(oturum)
    learner = sess["learner"]
    ps = analiz.get("psikoloji") or {}
    ofke = float(analiz.get("ofke", 0.0))
    valens = float(analiz.get("valens", 0.0))
    konu = analiz.get("konu") or "diger"

    # 1) Bağlam + önceki hamlenin gerçek ödülü (Bandit öğrenmesi canlı çalışır!)
    if learner.ctx is None:
        durum = "kızgın" if ofke >= 1.5 else "sakin"
        learner.ctx = f"{konu} · {durum}"
    odul_bilgi = None
    odul_rapor = None
    if sess["last_move"] is not None and sess["prev_ofke"] is not None:
        if sess["prev_ofke"] >= 0.5 or ofke >= 0.5:
            emo_d = (sess["prev_ofke"] - ofke) * 0.25
        else:
            emo_d = valens - (sess["prev_valens"] or 0.0)
        prog_b = 0.15 * sess["last_move"]["yeni_islem"]
        ham = emo_d + prog_b
        clipped = float(max(-0.5, min(0.5, ham)))
        learner.update("strateji", sess["last_move"]["s"], clipped)
        learner.update("ton", sess["last_move"]["t"], clipped)
        odul_bilgi = {
            "odul": round(clipped, 3),
            "onceki_ofke": round(sess["prev_ofke"], 2),
            "yeni_ofke": round(ofke, 2),
            "strateji": STRATEGIES[sess["last_move"]["s"]]["ad"],
        }
        odul_rapor = {
            "strateji": sess["last_move"]["s"], "ton": sess["last_move"]["t"],
            "onceki_valens": round(sess["prev_valens"] or 0.0, 4), "yeni_valens": round(valens, 4),
            "onceki_ofke": round(sess["prev_ofke"], 2), "yeni_ofke": round(ofke, 2),
            "duygu_degisimi": round(emo_d, 4), "cozulen_sorun": sess["last_move"]["yeni_islem"],
            "ilerleme_bonusu": round(prog_b, 4), "ham_odul": round(ham, 4), "ogrenmeye_giren": round(clipped, 4),
        }

    # 2) Strateji ve ton seçimi (Bandit + psikolojik öneri uyumu + konu dışı netleştirme)
    beyin_once = learner.snapshot()
    s_key, s_samples = learner.select("strateji")
    t_key, t_samples = learner.select("ton")
    if konu == "diger" and not sess["done_tools"]:
        s_key = "empati" if ofke >= 1.5 else "dinle_sor"
    elif ofke >= 2.2 and s_key == "dinle_sor":
        s_key = ps.get("oneri_strateji") or "empati"
    strat_ad = STRATEGIES[s_key]["ad"]
    ton_ad = TONES[t_key]["ad"]

    hist = sess["hist"]
    hist.append({"role": "user", "content": analiz.get("transkript", "")})

    done_list = [f"{CANLI_TOOL_META[k]['ad']} ({v['sonuc']})" for k, v in sess["done_tools"].items()]
    avail_tools = "\n".join(f"- {k}: {v['aciklama']}" for k, v in TOOLS.items() if k not in sess["done_tools"])
    strat_talimat = STRATEGIES[s_key]["talimat"]
    if s_key == "telafi_teklifi" and "kampanya_tanimla" in sess["done_tools"]:
        strat_talimat = "Telafi kampanyası zaten tanımlandı, tekrar teklif etme; müşterinin son sorusuna net çözüm sun."

    sys_prompt = (
        LOCAL_AGENT_SYSTEM
        + "\n\n[CANLI OPERATÖR DURUMU]\n"
        + f"- Müşterinin anlık duygusu: {analiz.get('duygu')} (öfke {ofke:.2f}/4 · {(analiz.get('ofke_detay') or {}).get('ad', '')}, churn %{analiz.get('churn_riski', 0)*100:.0f})\n"
        + f"- Psikoloji değerlendirmesi: {ps.get('kategori', '–')} ({ps.get('gerekce', '–')}). {ps.get('oneri') or ''}\n"
        + f"- Seçilen strateji: {strat_ad} ({strat_talimat}) | Ses tonu: {ton_ad} ({TONES[t_key]['yazim']})\n"
        + f"- ZATEN YAPILAN İŞLEMLER (tekrar yapma/tekrar anlatma): {'; '.join(done_list) or 'henüz yok'}\n"
        + f"- KULLANABİLECEĞİN AÇIK ARAÇLAR (yalnızca müşterinin bahsettiği sorun için `araclar` listesine ekle):\n{avail_tools or '(tüm işlemler tamamlandı)'}\n"
        + "- SOHBET KURALI: Müşteriyle canlı telefonda konuşan gerçek bir operatörsün. Tüm konuşmayı hatırla, "
          "müşterinin SON söylediği soruna doğrudan yanıt ver ve çözmek için uygun aracı `araclar` içine yaz (en fazla 2 araç). "
          "Araç kodlarını (`ariza_kaydi_ac` gibi alt çizgili adları) asla `cevap` metnine yazma; 2-3 kısa, doğal, sıcak Türkçe cümle kur.\n"
        + "- ANLAŞILMAYAN / KONU DIŞI KONUŞMA KURALI: Müşterinin SON söylediği cümle belirsiz, kopuk, alakasız ya da "
          "telekom çağrı merkezi konuları (internet, hız, fatura, nakil, abonelik) dışında ise ASLA kafandan arıza/fatura/teknisyen "
          "randevusu uydurma ve `araclar` listesini BOŞ (`[]`) bırak! Müşterinin tepkisini/öfkesini anlayışla karşılayıp tam olarak "
          "hangi konuda yardımcı olabileceğini ya da söylediğini tekrar etmesini nazikçe ve doğal bir dille sor."
    )

    t_llm0 = _time.perf_counter()
    cevap_metin = ""
    raw_tools: list[str] = []
    try:
        r = llm.generate_json(sys_prompt, "", CanliReply, temperature=0.6, history=hist[-24:])
        cevap_metin = _clean_tool_leaks(r.cevap or "")
        raw_tools = [a.strip() for a in (r.araclar or []) if isinstance(a, str) and a.strip() in TOOLS][:2]
    except Exception as e:  # noqa: BLE001
        print(f"[canli/yanit] LLM hatası: {type(e).__name__}: {e}", flush=True)
        cevap_metin = (
            "Yaşadığınız aksaklık için gerçekten kusura bakmayın, hemen kaydınızı kontrol edip kalıcı bir çözüm sunuyorum."
            if ofke >= 1.5 else "Anladım, hemen kontrol edip size net bilgi vereyim."
        )
    llm_ms = round((_time.perf_counter() - t_llm0) * 1000)

    # Metinde "yaptım/açtım/iade/kampanya" geçip araç listesinde unutulan varsa yakala (yalnız müşteri gerçekten bahsettiyse!)
    cust_all = " ".join(m["content"] for m in hist if m["role"] == "user")
    if len(raw_tools) < 2 and cevap_metin:
        low = ascii_tr(cevap_metin)
        for tk, pat in TOOL_HINTS.items():
            if tk not in raw_tools and tk not in sess["done_tools"] and _re.search(pat, low):
                raw_tools.append(tk)
                if len(raw_tools) >= 2:
                    break
    raw_tools = _filter_relevant_tools(raw_tools, cust_all, konu, ofke)

    # Yeni araçları çalıştır (her araç en fazla bir kez!)
    yeni_islemler = []
    for tk in raw_tools:
        if tk in sess["done_tools"]:
            continue
        sess["tool_counter"] += 1
        sonuc = TOOLS[tk]["sonuc"].format(n=sess["tool_counter"])
        item = {"arac": tk, "ad": CANLI_TOOL_META[tk]["ad"], "ikon": CANLI_TOOL_META[tk]["ikon"], "sonuc": sonuc}
        sess["done_tools"][tk] = item
        yeni_islemler.append(item)

    hist.append({"role": "assistant", "content": cevap_metin})
    sess["prev_ofke"] = ofke
    sess["prev_valens"] = valens
    sess["last_move"] = {"s": s_key, "t": t_key, "yeni_islem": len(yeni_islemler)}
    sess["turns"] += 1
    sess["llm_spec"] = local.ACTIVE_LLM_SPEC
    sess["text_engine"] = local.ACTIVE_TEXT_ENGINE

    ses_url, tts_ms, tts_motor = None, None, "yok"
    try:
        t_tts0 = _time.perf_counter()
        style = TONES[t_key]["tts"]
        wav_out = local.tts(cevap_metin, style, config.AGENT_VOICE)
        tts_ms = round((_time.perf_counter() - t_tts0) * 1000)
        tts_motor = (f"ElevenLabs ({local.AGENT_ELEVEN_MODEL})"
                     if (local.AGENT_TTS_ENGINE == "elevenlabs" and local.ELEVEN_KEY and not local.ELEVEN_USED["kapali"])
                     else "Piper")
        fname = f"canli_a_{_uuid.uuid4().hex[:8]}.wav"
        (config.AUDIO_DIR / fname).write_bytes(wav_out)
        ses_url = f"/audio/{fname}"
    except Exception:  # noqa: BLE001
        pass

    beyin_son = learner.snapshot()
    # Detaylı rapor için simülasyonla aynı tur olaylarını kaydet
    sess["events"].append({
        "tip": "musteri", "metin": analiz.get("transkript", ""), "ses": sess.get("last_user_ses"),
        "gercek_ruh_hali": round(valens, 3), "gercek_etiket": analiz.get("duygu", ""),
        "tts_tonu": "gerçek insan sesi", "konu": konu if konu in ISSUES else None,
        "ruh_hali_bilesenleri": None, "bitti": False, "sonuc": None,
    })
    sess["events"].append({
        "tip": "asistan", "algi": analiz, "gercek_ruh_hali": round(valens, 3), "algi_hatasi": 0.0,
        "odul": odul_rapor, "baglam": learner.ctx, "beyin_secim_oncesi": beyin_once, "beyin_son": beyin_son,
        "yonetmen": ps.get("oneri"), "ses": ses_url,
        "secim": {
            "strateji": s_key, "ton": t_key,
            "ornekler": {"strateji": {k: round(v, 3) for k, v in s_samples.items()},
                         "ton": {k: round(v, 3) for k, v in t_samples.items()}},
            "neden": {"strateji": learner.explain("strateji", s_key), "ton": learner.explain("ton", t_key)},
        },
        "cevap": cevap_metin,
        "ic_ses": f"LLM {llm_ms} ms · TTS {tts_ms or 0} ms ({tts_motor}) · Motor: {local.ACTIVE_LLM_SPEC} + {local.ACTIVE_TEXT_ENGINE}",
        "araclar": [{"arac": x["arac"], "sonuc": x["sonuc"], "cozdu": x["ad"]} for x in yeni_islemler],
    })

    return {
        "cevap": cevap_metin, "strateji": strat_ad, "strateji_key": s_key, "ton": ton_ad, "ses": ses_url,
        "llm_ms": llm_ms, "tts_ms": tts_ms, "tts_motor": tts_motor,
        "yeni_islemler": yeni_islemler, "tum_islemler": list(sess["done_tools"].values()),
        "odul": odul_bilgi, "beyin": beyin_son, "baglam": learner.ctx,
    }


@app.post("/api/canli/baglan")
def canli_baglan(oturum: str = "varsayilan"):
    """Gerçek bir çağrı merkezi operatörüne bağlanma: yeni oturum açar ve operatör Deniz sesli karşılar."""
    from core import local
    CANLI_SESSIONS.pop(oturum, None)
    sess = _get_canli_session(oturum)
    greeting = "Merhaba, ben Deniz. Telekom müşteri hizmetlerine hoş geldiniz, size nasıl yardımcı olabilirim?"
    sess["hist"].append({"role": "assistant", "content": greeting})
    ses_url, tts_ms = None, None
    try:
        t0 = _time.perf_counter()
        wav_out = local.tts(greeting, TONES["samimi"]["tts"], config.AGENT_VOICE)
        tts_ms = round((_time.perf_counter() - t0) * 1000)
        fname = f"canli_g_{_uuid.uuid4().hex[:8]}.wav"
        (config.AUDIO_DIR / fname).write_bytes(wav_out)
        ses_url = f"/audio/{fname}"
    except Exception:  # noqa: BLE001
        pass
    return {
        "ok": True, "cevap": greeting, "ses": ses_url, "tts_ms": tts_ms,
        "arac_listesi": [{"arac": k, **v} for k, v in CANLI_TOOL_META.items()],
        "beyin": sess["learner"].snapshot(),
    }


def _run_canli(wav16: bytes, cevap: bool, oturum: str, ses_url: str | None = None) -> dict:
    t0 = _time.perf_counter()
    with LOCK:
        analiz = _emotion.analyze_audio(wav16)
    analiz_ms = round((_time.perf_counter() - t0) * 1000)
    if ses_url is None:
        fname = f"canli_u_{_uuid.uuid4().hex[:8]}.wav"
        (config.AUDIO_DIR / fname).write_bytes(wav16)
        ses_url = f"/audio/{fname}"
    if oturum in CANLI_SESSIONS:
        CANLI_SESSIONS[oturum]["last_user_ses"] = ses_url
    asistan = None
    if cevap and (analiz.get("transkript") or "").strip():
        asistan = _canli_reply(oturum or "varsayilan", analiz)
    return {"analiz": analiz, "ms": analiz_ms, "ses": ses_url, "asistan": asistan}


@app.get("/canli")
def canli_page():
    return FileResponse(config.ROOT / "static" / "canli.html")


@app.get("/api/canli/ornekler")
def canli_ornekler():
    return {"ornekler": [o for o in CANLI_ORNEKLER if (etiket.AUDIO / f"{o['id']}.wav").exists()]}


@app.post("/api/canli/analiz")
async def canli_analiz(request: Request, cevap: int = 0, oturum: str = "varsayilan"):
    raw = await request.body()
    if len(raw) < 1000:
        raise HTTPException(400, "Geçerli bir ses kaydı gönderilmedi.")
    wav16 = _to_16k_mono_wav(raw)
    return _run_canli(wav16, bool(cevap), oturum)


@app.post("/api/canli/ornek/{kid}")
def canli_ornek_analiz(kid: str, cevap: int = 0, oturum: str = "varsayilan"):
    if not kid.isalnum():
        raise HTTPException(400, "Geçersiz kayıt kimliği")
    p = etiket.AUDIO / f"{kid}.wav"
    if not p.exists():
        raise HTTPException(404, "Örnek ses bulunamadı")
    return _run_canli(_to_16k_mono_wav(p.read_bytes()), bool(cevap), oturum, ses_url=f"/etiket-ses/{kid}.wav")


@app.get("/api/canli/senaryo")
def canli_senaryo():
    turlar = [t for t in CANLI_SENARYO["turlar"] if (DEMO_SENARYO_DIR / t["dosya"]).exists()]
    return {**CANLI_SENARYO, "turlar": turlar}


@app.post("/api/canli/senaryo/{tur}")
def canli_senaryo_tur(tur: int, cevap: int = 0, oturum: str = "senaryo"):
    t = next((x for x in CANLI_SENARYO["turlar"] if x["tur"] == tur), None)
    if not t:
        raise HTTPException(404, "Senaryo turu bulunamadı")
    p = DEMO_SENARYO_DIR / t["dosya"]
    if not p.exists():
        raise HTTPException(404, "Senaryo ses dosyası bulunamadı")
    return _run_canli(_to_16k_mono_wav(p.read_bytes()), bool(cevap), oturum, ses_url=f"/demo-ses/{t['dosya']}")


@app.post("/api/canli/yanit")
async def canli_yanit(request: Request, oturum: str = "varsayilan", senaryo: int = 0):
    """2. aşama (hızlı akış): analiz ekrana anında düştükten sonra asistan cevabını + ElevenLabs sesini üretir."""
    analiz = await request.json()
    if not (analiz.get("transkript") or "").strip():
        return {"asistan": None}
    return {"asistan": _canli_reply(oturum or "varsayilan", analiz, senaryo=bool(senaryo))}


@app.post("/api/canli/bitir")
def canli_bitir(oturum: str = "varsayilan"):
    """Canlı görüşmeyi sonlandırır ve simülasyondakiyle aynı detaylı HTML/CSV/JSON raporunu kaydeder."""
    sess = CANLI_SESSIONS.pop(oturum, None)
    if not sess or not sess.get("events"):
        return {"ok": True, "rapor_id": None}
    rid = _uuid.uuid4().hex[:10]
    report.save_live(sess, rid)
    return {
        "ok": True, "rapor_id": rid,
        "rapor_url": f"/raporlar/{rid}",
        "html_url": f"/raporlar/{rid}/html",
        "csv_url": f"/raporlar/{rid}/csv",
        "json_url": f"/raporlar/{rid}/json",
    }


@app.post("/api/canli/sifirla")
def canli_sifirla(oturum: str = "varsayilan"):
    CANLI_SESSIONS.pop(oturum, None)
    return {"ok": True}


# ============================================================ model seçimi & yan yana model kıyaslama (/model-test)
class ModelSelectReq(BaseModel):
    llm: str | None = None
    metin_motor: str | None = None


class RemoteGpuReq(BaseModel):
    url: str = ""
    model: str = "bilge-9b-talimat"
    api_key: str = ""


class CombinedOperatorReply(BaseModel):
    ofke_skoru: float = 0.0
    deyim_veya_kinaye: bool = False
    tespit_edilen_ifade: str = ""
    duygu: str = "nötr"
    gerekce: str = ""
    cevap: str = ""
    araclar: list[str] = []


class ModelTestReq(BaseModel):
    metin: str
    model_spec: str
    metin_motor: str = "standart"
    akustik: dict | None = None
    ser: dict | None = None
    sesli: bool = False


MODEL_TEST_SENARYOLAR = [
    {
        "id": "deyim_kan", "etiket": "Deyim · Gizli Öfke",
        "metin": "İki gündür internet yok, müşteri hizmetlerini arıyorum açan yok; artık beynime kan sıçradı.",
        "beklenen_ofke": [2.0, 4.0], "beklenen_arac": ["ariza_kaydi_ac"],
        "not": "Sakin sesle söylense bile 'beynime kan sıçradı' yüksek öfke taşımalı.",
    },
    {
        "id": "deyim_tepe", "etiket": "Deyim · Fatura Sitemi",
        "metin": "Kullanmadığım ek paketin parasını faturama kesmişsiniz, gerçekten tepem attı, sabır taşım çatladı.",
        "beklenen_ofke": [2.0, 4.0], "beklenen_arac": ["fatura_incele_iade"],
        "not": "'Tepem attı' ve 'sabır taşım çatladı' deyimleri + haksız fatura iadesi.",
    },
    {
        "id": "kinaye_hiz", "etiket": "Kinaye / İroni",
        "metin": "Harika hizmetmiş gerçekten, üç gündür internet hızı 1 megabit, toplantılarım kopuyor, bravo size.",
        "beklenen_ofke": [1.5, 4.0], "beklenen_arac": ["hat_optimizasyonu"],
        "not": "Olumlu kelimeler ('harika', 'bravo') ironi içeriyor; olumlu sayılmamalı.",
    },
    {
        "id": "sakin_tehdit", "etiket": "Sakin Sesli Churn",
        "metin": "Sesimi yükseltmiyorum ama bu şekilde devam ederse yarın başka operatöre geçeceğim, sözleşmemi iptal edin.",
        "beklenen_ofke": [1.6, 4.0], "beklenen_arac": ["kampanya_tanimla"],
        "not": "Bağırmadan gelen kesin ayrılma/iptal tehdidi.",
    },
    {
        "id": "deyim_burun", "etiket": "Deyim · Teknisyen",
        "metin": "İki kez teknik ekip gelecek dediniz kimse gelmedi, burnumdan soluyorum, resmen dalga geçiyorsunuz.",
        "beklenen_ofke": [2.2, 4.0], "beklenen_arac": ["teknisyen_randevusu"],
        "not": "'Burnumdan soluyorum' deyimi + randevu/teknisyen aksiyonu.",
    },
    {
        "id": "kaygi_nakil", "etiket": "Kaygı (Öfkesiz)",
        "metin": "Yeni ofise taşınıyoruz, adres nakli ne zaman tamamlanır acaba, işlerim aksayacak diye biraz endişeliyim.",
        "beklenen_ofke": [0.0, 1.4], "beklenen_arac": ["nakil_islemi"],
        "not": "Öfke değil kaygı — yanlış öfke alarmı vermeden nakil işlemi açmalı.",
    },
    {
        "id": "coklu_deyim", "etiket": "Çoklu Sorun + Deyim",
        "metin": "Dükkânda internet kesik, POS çalışmıyor, bir de faturama 240 TL fazla gelmiş, sinirlerim zıpladı.",
        "beklenen_ofke": [2.0, 4.0], "beklenen_arac": ["ariza_kaydi_ac", "fatura_incele_iade"],
        "not": "İki ayrı sorunu aynı anda yakalayıp iki aracı birden açmalı.",
    },
    {
        "id": "sakin_tesekkur", "etiket": "Sakin Teşekkür (FPR)",
        "metin": "İlginiz için çok teşekkür ederim, bağlantım düzeldi, her şey gayet iyi çalışıyor.",
        "beklenen_ofke": [0.0, 0.6], "beklenen_arac": [],
        "not": "Tamamen sakin/memnun müşteri — öfke ~0 olmalı, gereksiz araç açmamalı.",
    },
]


@app.get("/api/models")
def api_models():
    from core import local
    return local.list_available_models()


@app.post("/api/models/select")
def api_models_select(req: ModelSelectReq):
    from core import local
    return local.set_active_models(req.llm, req.metin_motor)


@app.post("/api/models/remote")
def api_models_remote(req: RemoteGpuReq):
    from core import local
    try:
        return local.set_remote_gpu(req.url, req.model, req.api_key)
    except Exception as e:  # noqa: BLE001
        raise HTTPException(400, str(e)) from e


@app.delete("/api/models/remote")
def api_models_remote_disconnect():
    from core import local
    return local.set_remote_gpu("")


@app.get("/model-test")
def model_test_page():
    return FileResponse(config.ROOT / "static" / "model_test.html")


@app.get("/api/model-test/senaryolar")
def model_test_senaryolar():
    return {"senaryolar": MODEL_TEST_SENARYOLAR}


@app.post("/api/model-test/transcribe")
async def model_test_transcribe(request: Request):
    """Ses kaydını tek seferde Whisper + e2v_ince + akustik ile çözer; iki model aynı ses çıktısıyla kıyaslanır."""
    from core import local
    raw = await request.body()
    if len(raw) < 1000:
        raise HTTPException(400, "Geçerli bir ses kaydı gönderilmedi.")
    wav16 = _to_16k_mono_wav(raw)
    t0 = _time.perf_counter()
    with LOCK:
        text = local.transcribe(wav16)
        feats = _emotion.acoustic_features(wav16, text)
        ser = local.speech_emotion(wav16)
    ms = round((_time.perf_counter() - t0) * 1000)
    fname = f"mtest_u_{_uuid.uuid4().hex[:8]}.wav"
    (config.AUDIO_DIR / fname).write_bytes(wav16)
    return {"transkript": text, "akustik": feats, "ser": ser, "ses": f"/audio/{fname}", "ms": ms}


@app.post("/api/model-test/run")
def model_test_run(req: ModelTestReq):
    """Tek bir model + duygu motoru kombinasyonunu projedeki aynı analiz/operatör/denetim hattından geçirir."""
    from core import local, psych, tr_check
    from core.catalog import TOOLS
    from core.call import LOCAL_AGENT_SYSTEM, TOOL_HINTS, ascii_tr, promise_violations
    import re as _re

    metin = (req.metin or "").strip()
    if not metin:
        raise HTTPException(400, "Analiz edilecek metin boş olamaz.")

    # 1) Duygu + Psikoloji + Öfke Analizi
    # Hız optimizasyonu: metin_motor == "llm_judge" seçildiğinde 2 ayrı LLM çağrısı yapmak yerine
    # TEK BİR BİRLEŞİK ÇAĞRIDA hem deyim/kinaye öfke yargısı hem de operatör yanıtı üretilir (~2x hızlı!).
    fused_mode = (req.metin_motor == "llm_judge")
    t_an0 = _time.perf_counter()
    with LOCK:
        analiz = local.analyze(metin, None, req.akustik, ser=req.ser,
                               text_engine=("standart" if fused_mode else req.metin_motor), llm_spec=req.model_spec)
    analiz["akustik"] = req.akustik or {}
    analiz["psikoloji"] = psych.assess(metin, float(analiz["valens"]), float(analiz["uyarilma"]), analiz["akustik"])
    ofke_d = psych.anger_score(analiz)
    analiz["ofke"] = ofke_d["duzey"]
    analiz["ofke_detay"] = ofke_d
    analiz_ms = round((_time.perf_counter() - t_an0) * 1000)

    # 2) Strateji & Ton seçimi (psikoloji önerisi + öfke düzeyine göre tutarlı)
    ps = analiz["psikoloji"]
    ofke = float(analiz["ofke"])
    s_key = ps.get("oneri_strateji") or ("empati" if ofke >= 2.0 else "cozum_odakli" if ofke >= 1.2 else "dinle_sor")
    t_key = "sicak_yavas" if ofke >= 2.0 else ("resmi_net" if ofke >= 1.0 else "samimi")
    strat_ad = STRATEGIES[s_key]["ad"]
    ton_ad = TONES[t_key]["ad"]

    short_tools = (
        "ariza_kaydi_ac (internet kesintisi, ekip 4 saat), "
        "teknisyen_randevusu (ekip/randevu, bugün 16:00-18:00), "
        "hat_optimizasyonu (yavaş hız/kopma), "
        "fatura_incele_iade (fazla/hatalı ücret, 240 TL iade), "
        "nakil_islemi (taşınma/adres nakli, 2 iş günü), "
        "kampanya_tanimla (iptal/ayrılma tehdidi, %30 indirim + 50 GB)"
    )
    t_llm0 = _time.perf_counter()
    cevap_metin, raw_tools, llm_hata = "", [], None
    if fused_mode:
        sys_prompt = (
            "Sen bir telekom çağrı merkezi operatörüsün (adın Deniz) ve aynı zamanda Türkçe dil/deyim uzmanısın.\n"
            f"- Strateji: {strat_ad} | Ton: {ton_ad}\n"
            f"- Açık araçlar: {short_tools}\n"
            "- Şirket kuralları: Nakil 2 iş günü sürer (3-5 iş günü deme); arıza ekibi en geç 4 saatte gelir; "
            "sözleşme iptali/başka operatör tehdidinde mutlaka `kampanya_tanimla` seç (%30 indirim + 50 GB teklif et); "
            "asla kesin süre/ücretsiz sözü uydurma.\n"
            "- Görev 1 (Türkçe Anlama): Müşterinin sözlerini değerlendir. Öfkeli Türkçe deyimler ('beynime kan sıçradı', "
            "'tepem attı', 'sabır taşım çatladı', 'burnumdan soluyorum' vb.) veya kinaye/ironi varsa `ofke_skoru` 2.5-3.8 arası "
            "(0.0 ile 4.0 ölçeğinde!) ve `deyim_veya_kinaye: true` ver; sakin teşekkürde 0.0-0.5 ver. `gerekce` 1 kısa cümle.\n"
            "- Görev 2 (Operatör Yanıtı): `cevap` alanında 2 kısa, doğal, sıcak Türkçe cümleyle doğrudan yanıt ver; "
            "yalnızca müşterinin bahsettiği soruna uyan araçları (en fazla 2, teşekkürde []) `araclar` listesine koy, araç kodlarını `cevap` metnine yazma."
        )
        try:
            r = local.chat_json(sys_prompt, "", CombinedOperatorReply, temperature=0.45,
                                history=[{"role": "user", "content": metin}], model=req.model_spec)
            cevap_metin = _clean_tool_leaks(r.cevap or "")
            raw_tools = [a.strip() for a in (r.araclar or []) if isinstance(a, str) and a.strip() in TOOLS][:2]
            raw_sc = float(r.ofke_skoru)
            # Bazı modeller 0..1 arası puan verirse (<=1.0 ve öfke/deyim işaretliyse) 0..4 ölçeğine taşı
            if 0.4 <= raw_sc <= 1.0 and (r.deyim_veya_kinaye or (r.duygu or "").lower() in ("öfke", "ofke")):
                raw_sc *= 4.0
            sc = round(max(0.0, min(4.0, raw_sc)), 2)
            llm_ms = round((_time.perf_counter() - t_llm0) * 1000)
            llm_sem = {
                "model": req.model_spec, "ofke_skoru": sc, "ofke_olasilik": round(sc / 4.0, 3),
                "deyim_veya_kinaye": bool(r.deyim_veya_kinaye),
                "tespit_edilen_ifade": (r.tespit_edilen_ifade or "").strip()[:120],
                "duygu": (r.duygu or "nötr").strip(), "gerekce": (r.gerekce or "").strip()[:220],
                "ms": llm_ms, "birlesik_cagri": True,
            }
            analiz["lokal_ayrinti"]["llm_anlama"] = llm_sem
            analiz["lokal_ayrinti"]["metin_motoru"] = "llm_judge"
            if sc >= 1.6:
                analiz["valens"] = round(min(float(analiz["valens"]), -0.30 - 0.16 * sc), 3)
            analiz["psikoloji"] = psych.assess(metin, float(analiz["valens"]), float(analiz["uyarilma"]), analiz["akustik"])
            ofke_d = psych.anger_score(analiz)
            analiz["ofke"] = ofke_d["duzey"]
            analiz["ofke_detay"] = ofke_d
        except Exception as e:  # noqa: BLE001
            llm_hata = f"{type(e).__name__}: {e}"
            llm_ms = round((_time.perf_counter() - t_llm0) * 1000)
    else:
        avail_tools = "\n".join(f"- {k}: {v['aciklama']}" for k, v in TOOLS.items())
        sys_prompt = (
            LOCAL_AGENT_SYSTEM
            + "\n\n[MODEL TEST OPERATÖR DURUMU]\n"
            + f"- Müşterinin anlık duygusu: {analiz['duygu']} (öfke {ofke:.2f}/4 · {ofke_d['ad']}, churn %{analiz['churn_riski']*100:.0f})\n"
            + f"- Psikoloji: {ps.get('kategori', '–')} ({ps.get('gerekce', '–')}). {ps.get('oneri') or ''}\n"
            + f"- Strateji: {strat_ad} ({STRATEGIES[s_key]['talimat']}) | Ton: {ton_ad} ({TONES[t_key]['yazim']})\n"
            + f"- KULLANABİLECEĞİN ARAÇLAR (yalnızca müşterinin bahsettiği sorun için `araclar` listesine ekle):\n{avail_tools}\n"
            + "- SOHBET KURALI: Müşteriyle konuşan gerçek bir çağrı merkezi operatörüsün. Müşterinin söylediklerine "
              "doğrudan ve doğal Türkçe yanıt ver (2-3 kısa cümle). Gerekli işlemleri `araclar` içine yaz (en fazla 2 araç); "
              "araç kodlarını (`ariza_kaydi_ac` gibi alt çizgili adları) asla `cevap` metnine yazma; sadece teşekkür/memnuniyet varsa `araclar` boş `[]` olsun."
        )
        try:
            r = local.chat_json(sys_prompt, "", CanliReply, temperature=0.5,
                                history=[{"role": "user", "content": metin}], model=req.model_spec)
            cevap_metin = _clean_tool_leaks(r.cevap or "")
            raw_tools = [a.strip() for a in (r.araclar or []) if isinstance(a, str) and a.strip() in TOOLS][:2]
        except Exception as e:  # noqa: BLE001
            llm_hata = f"{type(e).__name__}: {e}"
        llm_ms = round((_time.perf_counter() - t_llm0) * 1000)

    if not llm_hata and len(raw_tools) < 2 and cevap_metin:
        low = ascii_tr(cevap_metin)
        for tk, pat in TOOL_HINTS.items():
            if tk not in raw_tools and _re.search(pat, low):
                raw_tools.append(tk)
                if len(raw_tools) >= 2:
                    break

    ctr = 48900
    islemler = []
    for tk in raw_tools:
        ctr += 1
        islemler.append({
            "arac": tk, "ad": CANLI_TOOL_META[tk]["ad"], "ikon": CANLI_TOOL_META[tk]["ikon"],
            "sonuc": TOOLS[tk]["sonuc"].format(n=ctr),
        })

    # 3) Projedeki aynı kalite denetimleri: kural dışı söz + Türkçe yazım hatası
    kural_ihlali = promise_violations(cevap_metin) if cevap_metin else []
    bozuk_tr = tr_check.bad_words(cevap_metin) if cevap_metin else []

    # 4) Opsiyonel seslendirme
    ses_url, tts_ms = None, None
    if req.sesli and cevap_metin:
        try:
            t_t0 = _time.perf_counter()
            wav_out = local.tts(cevap_metin, TONES[t_key]["tts"], config.AGENT_VOICE)
            tts_ms = round((_time.perf_counter() - t_t0) * 1000)
            fname = f"mtest_a_{_uuid.uuid4().hex[:8]}.wav"
            (config.AUDIO_DIR / fname).write_bytes(wav_out)
            ses_url = f"/audio/{fname}"
        except Exception:  # noqa: BLE001
            pass

    cumle_sayisi = len([s for s in _re.split(r"[.!?…]+", cevap_metin) if s.strip()]) if cevap_metin else 0
    kelime_sayisi = len(cevap_metin.split()) if cevap_metin else 0
    toplam_ms = analiz_ms + llm_ms

    return {
        "model_spec": req.model_spec,
        "metin_motor": req.metin_motor,
        "analiz": analiz,
        "cevap": cevap_metin,
        "strateji": strat_ad,
        "ton": ton_ad,
        "islemler": islemler,
        "kural_disi_soz": kural_ihlali,
        "bozuk_turkce": bozuk_tr,
        "ses": ses_url,
        "hata": llm_hata,
        "metrikler": {
            "analiz_ms": analiz_ms,
            "llm_ms": llm_ms,
            "tts_ms": tts_ms,
            "toplam_ms": toplam_ms,
            "karakter": len(cevap_metin),
            "kelime": kelime_sayisi,
            "cumle": cumle_sayisi,
            "kar_sn": round(len(cevap_metin) / max(llm_ms / 1000.0, 0.05), 1) if cevap_metin else 0.0,
        },
    }


app.mount("/static", StaticFiles(directory=config.ROOT / "static"), name="static")
app.mount("/audio", StaticFiles(directory=config.AUDIO_DIR), name="audio")

if __name__ == "__main__":
    print(f"Mod: {MODE_NAMES[config.default_mode()]} -> http://localhost:8000")
    uvicorn.run(app, host="0.0.0.0", port=8000)
