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
        return {"metin": local.LLM_MODEL, "ses": "Piper"}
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
    pid = req.persona if req.persona in PERSONAS else random.choice(list(PERSONAS))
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
app.mount("/static", StaticFiles(directory=config.ROOT / "static"), name="static")
app.mount("/audio", StaticFiles(directory=config.AUDIO_DIR), name="audio")

if __name__ == "__main__":
    print(f"Mod: {MODE_NAMES[config.default_mode()]} -> http://localhost:8000")
    uvicorn.run(app, host="0.0.0.0", port=8000)
