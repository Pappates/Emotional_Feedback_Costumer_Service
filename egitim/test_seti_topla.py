"""Gerçek insan seslerinden yanlılıksız Türkçe test seti toplayıcı (YODAS2 CC BY 3.0 + FLEURS CC BY 4.0).

Amaç: ince ayarlı emotion2vec+ modelini yalnızca kendi seçtiği örneklerde değil, modelden bağımsız (akustik + metin)
ve anlaşmazlık (yanlış alarm / kaçırılan öfke) örnekleriyle, ayrıca sakin/nötr kontrol katmanıyla dürüstçe ölçmek.

Varsayılan 200 kesit dağılımı (tamamı gerçek insan sesi, eğitimde kullanılan TurEV / sentetik ElevenLabs yok):
  - 150 YODAS2 Türkçe (tr100, doğal YouTube konuşmaları, video başına en fazla 2 kesit):
      * 45 metin + akustik gerginlik / öfke adayı (ses modeline bakmadan)
      * 20 yanlış alarm adayı (ses modeli kızgın diyor ama metin/akustik sakin)
      * 15 kaçırılan öfke adayı (ses modeli nötr diyor ama metin+akustik gergin/olumsuz)
      * 45 duygu çeşitliliği (kızgın / üzgün / mutlu)
      * 25 doğal sakin/nötr konuşma
  -  50 FLEURS Türkçe (okunmuş temiz sakin/nötr kontrol seti, farklı konuşmacı/cümleler)

Tüm kesitler karıştırılarak data/etiket/ altına aktarılır (ön etiketler etiketleyiciye gösterilmez).
Kaynak/lisans listesi: data/etiket/KAYNAKLAR_test_seti.md.

Kullanım:
  python egitim/test_seti_topla.py --yodas 150 --fleurs 50 --parcalar 0 1 --max-video 80
"""
from __future__ import annotations

import argparse
import ast
import io
import json
import os
import random
import sys
import tarfile
import time
import urllib.request
from collections import Counter
from pathlib import Path

import numpy as np

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))
os.environ.setdefault("SAGLAYICI", "lokal")
os.environ.setdefault("HF_HUB_DISABLE_XET", "1")

YODAS_BASE = "https://huggingface.co/datasets/espnet/yodas2/resolve/main/data"
FLEURS_TSV = "https://huggingface.co/datasets/google/fleurs/resolve/main/data/tr_tr/test.tsv"
FLEURS_TAR = "https://huggingface.co/datasets/google/fleurs/resolve/main/data/tr_tr/audio/test.tar.gz"
SR = 16000
HEADERS = {"User-Agent": "DuyguAvcisi/1.0"}


def _open_url(url: str, timeout: int = 120):
    return urllib.request.urlopen(urllib.request.Request(url, headers=HEADERS), timeout=timeout)


def _segments(text_field) -> list[tuple[float, float, str]]:
    d = text_field if isinstance(text_field, dict) else ast.literal_eval(text_field)
    out = []
    for k, v in d.items():
        p = k.rsplit("-", 2)
        try:
            out.append((int(p[1]) / 100, int(p[2]) / 100, str(v).strip()))
        except (ValueError, IndexError):
            continue
    return sorted(out)


def _windows(segs, lo=3.2, hi=8.0, max_gap=0.5):
    out, cur = [], []
    for s in segs:
        if cur and (s[0] - cur[-1][1] > max_gap or s[1] - cur[0][0] > hi):
            if cur[-1][1] - cur[0][0] >= lo:
                out.append((cur[0][0], cur[-1][1], " ".join(x[2] for x in cur)))
            cur = []
        cur.append(s)
    if cur and cur[-1][1] - cur[0][0] >= lo:
        out.append((cur[0][0], cur[-1][1], " ".join(x[2] for x in cur)))
    return [w for w in out if len(w[2].split()) >= 5 and "[" not in w[2] and "(" not in w[2]]


def _load_wav(raw: bytes) -> np.ndarray:
    import soundfile as sf
    x, sr = sf.read(io.BytesIO(raw), dtype="float32", always_2d=True)
    x = x.mean(axis=1)
    if sr != SR:
        import librosa
        x = librosa.resample(x, orig_sr=sr, target_sr=SR)
    return x


def _audio_ok(clip: np.ndarray) -> bool:
    """Ses kalitesi süzgeci: çok kısa, çok sessiz ya da çoğunluğu sessizlik/müzik olan kesitleri eler."""
    if clip.size < int(SR * 3.0) or clip.size > int(SR * 8.5):
        return False
    rms = float(np.sqrt(np.mean(clip ** 2) + 1e-12))
    if rms < 0.01:
        return False
    fr = int(0.04 * SR)
    n = clip.size // fr
    if n < 10:
        return False
    frms = np.sqrt(np.mean(clip[: n * fr].reshape(n, fr) ** 2, axis=1) + 1e-12)
    voiced_ratio = float(np.mean(frms >= max(0.015, np.percentile(frms, 30) * 1.1)))
    return voiced_ratio >= 0.45


def _score_clip(wav: bytes, txt: str, local, emotion, psych) -> dict:
    feats = emotion.acoustic_features(wav, txt)
    ser = local.speech_emotion(wav)
    tx = local.text_sentiment(txt)
    cues = local.text_cues(txt)
    v_metin = float(tx["valens"])
    ac = float(feats.get("akustik_uyarilma") or 0.0)
    v = 0.7 * v_metin + 0.3 * ser["valens"]
    a = 0.7 * ser["uyarilma"] + 0.3 * ac
    ps = psych.assess(txt, v, a, feats)
    of_text = psych.anger_score({
        "transkript": txt, "valens": v_metin, "uyarilma": ac,
        "churn_riski": 0.85 if cues["churn_ifadeleri"] else 0.0,
        "psikoloji": ps,
        "lokal_ayrinti": {"valens_metin": v_metin, "kelime_ipuclari": cues},
    })["metin"]
    probs = ser["olasiliklar"]
    return {
        "ses_olasiliklari": probs,
        "ses_ust": max(probs, key=probs.get),
        "p_angry": float(probs.get("angry", 0.0)),
        "p_neutral": float(probs.get("neutral", 0.0)),
        "p_sad": float(probs.get("sad", 0.0)),
        "p_happy": float(probs.get("happy", 0.0)),
        "valens_ses": ser["valens"],
        "uyarilma_ses": ser["uyarilma"],
        "valens_metin": v_metin,
        "akustik_uyarilma": ac,
        "ofke_metin": float(of_text),
        "kategori_on": ps["kategori"],
        "sure_sn": feats.get("sure_sn"),
    }


def collect_yodas(out: Path, bolum: str, parcalar: list[int], max_videos: int, pencere: int, seed: int) -> list[dict]:
    from core import emotion, local, psych
    ses_dir = out / "yodas_ses"
    ses_dir.mkdir(parents=True, exist_ok=True)
    cand_path = out / "yodas_adaylar.jsonl"
    rows = [json.loads(l) for l in cand_path.open(encoding="utf-8")] if cand_path.exists() else []
    seen_vid = {r["video"] for r in rows if "video" in r}
    rng = random.Random(seed)
    total_vids = len(seen_vid)
    print(f"[yodas] mevcut aday: {len(rows)} kesit ({total_vids} video)", flush=True)

    for part in parcalar:
        if total_vids >= max_videos:
            break
        tag = f"{bolum}/{part:08d}"
        meta = json.loads(_open_url(f"{YODAS_BASE}/{bolum}/text/{part:08d}.json").read().decode("utf-8"))
        segs = {m["audio_id"]: _segments(m["text"]) for m in meta}
        print(f"[yodas] {tag}: {len(segs)} video meta yüklendi, akış açılıyor…", flush=True)
        try:
            resp = _open_url(f"{YODAS_BASE}/{bolum}/audio/{part:08d}.tar.gz", timeout=180)
            with tarfile.open(fileobj=resp, mode="r|gz") as tf, cand_path.open("a", encoding="utf-8") as f:
                for m in tf:
                    if total_vids >= max_videos:
                        break
                    if not m.isfile():
                        continue
                    vid = Path(m.name).stem
                    if vid in seen_vid:
                        continue
                    wins = _windows(segs.get(vid, []))
                    if not wins:
                        seen_vid.add(vid)
                        continue
                    try:
                        x = _load_wav(tf.extractfile(m).read())
                    except Exception:  # noqa: BLE001
                        seen_vid.add(vid)
                        continue
                    rng.shuffle(wins)
                    taken = 0
                    for (s, e, txt) in wins:
                        if taken >= pencere:
                            break
                        clip = x[int(s * SR): int(e * SR)]
                        if not _audio_ok(clip):
                            continue
                        wav = local.float_to_wav(clip / (np.max(np.abs(clip)) + 1e-6) * 0.9, SR)
                        cid = f"{vid}_{int(s * 100):07d}"
                        (ses_dir / f"{cid}.wav").write_bytes(wav)
                        sc = _score_clip(wav, txt, local, emotion, psych)
                        row = {"id": cid, "parca": tag, "video": vid, "baslangic": s, "bitis": e, "metin": txt,
                               "wav_path": str(ses_dir / f"{cid}.wav"), **sc}
                        f.write(json.dumps(row, ensure_ascii=False) + "\n")
                        rows.append(row)
                        taken += 1
                    f.flush()
                    seen_vid.add(vid)
                    if taken > 0:
                        total_vids += 1
                        if total_vids % 10 == 0:
                            print(f"[yodas] {total_vids}/{max_videos} video, {len(rows)} kesit", flush=True)
            resp.close()
        except Exception as e:  # noqa: BLE001
            print(f"[yodas] {tag} akış kesildi ({str(e)[:80]}), {len(rows)} kesitle devam ediliyor", flush=True)
    return [r for r in rows if Path(r["wav_path"]).exists()]


def select_yodas(rows: list[dict], target: int, per_video: int, seed: int) -> list[tuple[dict, str]]:
    """Yanlılıksız çok kanallı katmanlı seçim: (satır, kova_adı) listesi döner."""
    rng = random.Random(seed)
    used_id, per_vid, picked = set(), Counter(), []

    def take(cands: list[dict], k: int, bucket: str):
        n = 0
        for r in cands:
            if n >= k or len(picked) >= target:
                break
            if r["id"] in used_id or per_vid[r["video"]] >= per_video:
                continue
            used_id.add(r["id"])
            per_vid[r["video"]] += 1
            picked.append((r, bucket))
            n += 1
        return n

    # 1) Modelden bağımsız metin + akustik gerginlik/öfke (ses modeline HİÇ bakmadan!)
    ind_score = lambda r: r["ofke_metin"] + 2.2 * max(0.0, -r["valens_metin"]) + 1.5 * r["akustik_uyarilma"]
    take(sorted(rows, key=ind_score, reverse=True), round(target * 0.30), "bagimsiz_metin_akustik")

    # 2) Yanlış alarm stres testi: ses modeli kızgın diyor ama metin + akustik sakin/olumlu
    fp_cands = [r for r in rows if r["p_angry"] >= 0.35 and r["valens_metin"] >= -0.10 and r["ofke_metin"] < 0.8]
    fp_cands.sort(key=lambda r: -(r["p_angry"] + 0.5 * r["valens_metin"]))
    take(fp_cands, round(target * 0.13), "anlasmazlik_yanlis_alarm")

    # 3) Kaçırılan öfke stres testi: ses modeli nötr diyor ama metin olumsuz ve akustik gergin
    fn_cands = [r for r in rows if r["p_angry"] < 0.25 and (r["ofke_metin"] >= 0.8 or (r["valens_metin"] <= -0.35 and r["akustik_uyarilma"] >= 0.65))]
    fn_cands.sort(key=lambda r: -(r["ofke_metin"] + 1.5 * max(0.0, -r["valens_metin"]) + r["akustik_uyarilma"]))
    take(fn_cands, round(target * 0.10), "anlasmazlik_kacirilan")

    # 4) Ses modeli duygu çeşitliliği (kızgın, üzgün, mutlu)
    take(sorted(rows, key=lambda r: -r["p_angry"]), round(target * 0.13), "ser_kizgin")
    take(sorted(rows, key=lambda r: -r["p_sad"]), round(target * 0.09), "ser_uzgun")
    take(sorted(rows, key=lambda r: -r["p_happy"]), round(target * 0.08), "ser_mutlu")

    # 5) Doğal YouTube sakin/nötr konuşma
    calm = [r for r in rows if r["p_neutral"] >= 0.65 and r["valens_metin"] > -0.15 and r["ofke_metin"] < 0.4]
    rng.shuffle(calm)
    take(calm, target - len(picked), "yodas_dogal_sakin")

    # Eksik kalırsa kalan çeşitli videolardan tamamla
    if len(picked) < target:
        rem = [r for r in rows if r["id"] not in used_id]
        rng.shuffle(rem)
        take(rem, target - len(picked), "yodas_ek")

    return picked


def collect_fleurs(out: Path, target: int, seed: int, split: str = "test", only_gender: str = "") -> list[dict]:
    """Google FLEURS Türkçe (CC BY 4.0) setinden temiz sakin/nötr kontrol kesitleri."""
    from core import emotion, local, psych
    ses_dir = out / "fleurs_ses"
    ses_dir.mkdir(parents=True, exist_ok=True)
    tsv_url = f"https://huggingface.co/datasets/google/fleurs/resolve/main/data/tr_tr/{split}.tsv"
    tar_url = f"https://huggingface.co/datasets/google/fleurs/resolve/main/data/tr_tr/audio/{split}.tar.gz"
    meta_map = {}
    for line in _open_url(tsv_url, timeout=60).read().decode("utf-8").splitlines():
        cols = line.split("\t")
        if len(cols) >= 3:
            meta_map[cols[1].strip()] = {"utt_id": cols[0].strip(), "metin": cols[2].strip(),
                                         "cinsiyet": cols[6].strip() if len(cols) > 6 else ""}
    genders = {v["cinsiyet"] for v in meta_map.values() if v["cinsiyet"]}
    gender_cap = max(1, target // 2 + 5) if (len(genders) > 1 and not only_gender) else target
    print(f"[fleurs:{split}] TSV yüklendi ({len(meta_map)} kayıt, cinsiyetler {sorted(genders)}), ses akışı açılıyor…", flush=True)
    picked, seen_utt = [], set()
    gcount = Counter()
    resp = _open_url(tar_url, timeout=180)
    try:
        with tarfile.open(fileobj=resp, mode="r|gz") as tf:
            for m in tf:
                if len(picked) >= target:
                    break
                if not m.isfile() or not m.name.endswith(".wav"):
                    continue
                fname = Path(m.name).name
                info = meta_map.get(fname)
                if not info or info["utt_id"] in seen_utt:
                    continue
                g = info["cinsiyet"]
                if only_gender and g.upper() != only_gender.upper():
                    continue
                if g and gcount[g] >= gender_cap:
                    continue
                try:
                    x = _load_wav(tf.extractfile(m).read())
                except Exception:  # noqa: BLE001
                    continue
                if not _audio_ok(x):
                    continue
                wav = local.float_to_wav(x / (np.max(np.abs(x)) + 1e-6) * 0.9, SR)
                cid = f"fleurs_{split}_{Path(fname).stem}"
                wpath = ses_dir / f"{cid}.wav"
                wpath.write_bytes(wav)
                sc = _score_clip(wav, info["metin"], local, emotion, psych)
                picked.append({
                    "id": cid, "utt_id": info["utt_id"], "dosya": f"{split}/{fname}", "metin": info["metin"],
                    "cinsiyet": g, "wav_path": str(wpath), **sc,
                })
                seen_utt.add(info["utt_id"])
                if g:
                    gcount[g] += 1
                if len(picked) % 10 == 0:
                    print(f"[fleurs:{split}] {len(picked)}/{target} kesit ({dict(gcount)})", flush=True)
    finally:
        resp.close()
    return picked


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--yodas", type=int, default=150)
    ap.add_argument("--fleurs", type=int, default=50)
    ap.add_argument("--fleurs-split", default="test", choices=["test", "dev", "train"])
    ap.add_argument("--fleurs-cinsiyet", default="", help="isteğe bağlı: MALE veya FEMALE")
    ap.add_argument("--bolum", default="tr100", choices=["tr000", "tr100"])
    ap.add_argument("--parcalar", type=int, nargs="+", default=[0, 1])
    ap.add_argument("--max-video", type=int, default=90, help="YODAS2'den taranacak en fazla video")
    ap.add_argument("--pencere", type=int, default=8, help="video başına taranacak pencere")
    ap.add_argument("--video-basina", type=int, default=2, help="seçimde video başına en fazla kesit")
    ap.add_argument("--cikti", default=str(ROOT / "data" / "yodas"))
    ap.add_argument("--tohum", type=int, default=42)
    a = ap.parse_args()

    out = Path(a.cikti)
    out.mkdir(parents=True, exist_ok=True)
    t0 = time.time()

    y_sel = select_yodas(collect_yodas(out, a.bolum, a.parcalar, a.max_video, a.pencere, a.tohum),
                         a.yodas, a.video_basina, a.tohum) if a.yodas > 0 else []
    f_sel = collect_fleurs(out, a.fleurs, a.tohum, split=a.fleurs_split, only_gender=a.fleurs_cinsiyet) if a.fleurs > 0 else []

    # Karışık sırayla /etiket'e aktar (sıra yanlılığını önle)
    items = []
    for r, kova in y_sel:
        items.append(("yodas2", kova, r))
    for r in f_sel:
        items.append(("fleurs_tr", "fleurs_sakin_kontrol", r))
    random.Random(a.tohum).shuffle(items)

    from core import etiket
    existing = {r.get("kaynak_id") for r in etiket._read(etiket.KAYIT)}
    added = 0
    kova_say = Counter()
    vids = set()
    for kaynak, kova, r in items:
        if r["id"] in existing:
            continue
        wav = Path(r["wav_path"]).read_bytes()
        on_etiket = {
            "kategori": r["kategori_on"], "ses_ust": r["ses_ust"],
            "p_angry": round(r["p_angry"], 3), "valens_ses": r["valens_ses"],
            "valens_metin": r["valens_metin"], "uyarilma_ses": r["uyarilma_ses"],
            "akustik_uyarilma": r["akustik_uyarilma"], "ofke_metin": r["ofke_metin"],
            "kova": kova,
        }
        if kaynak == "yodas2":
            vids.add(r["video"])
            etiket.save_recording(
                wav, f"yt:{r['video']}", None, None,
                f"YODAS2 {r['parca']} · youtu.be/{r['video']}?t={int(r['baslangic'])} · CC BY 3.0",
                extra={"kaynak": "yodas2", "kaynak_id": r["id"], "lisans": "CC BY 3.0",
                       "video_url": f"https://www.youtube.com/watch?v={r['video']}&t={int(r['baslangic'])}s",
                       "metin": r["metin"], "kova": kova, "on_etiket": on_etiket},
            )
        else:
            etiket.save_recording(
                wav, f"fleurs:{r['utt_id']}", None, None,
                f"FLEURS tr_tr/test/{r['dosya']} · CC BY 4.0",
                extra={"kaynak": "fleurs_tr", "kaynak_id": r["id"], "lisans": "CC BY 4.0",
                       "metin": r["metin"], "kova": kova, "on_etiket": on_etiket},
            )
        added += 1
        kova_say[kova] += 1

    # Lisans / kaynak gösterme dosyası
    attr = [
        "# Gerçek İnsan Sesi Test Seti Kaynakları",
        "",
        f"Tarih: {time.strftime('%Y-%m-%d %H:%M')} · Toplam eklenen: {added} kesit",
        "",
        "## Dağılım (kovalar, etiketleyiciye gösterilmez)",
        *[f"- {k}: {v}" for k, v in sorted(kova_say.items())],
        "",
        "## 1. Google FLEURS Türkçe (`google/fleurs`, `tr_tr/test`) — CC BY 4.0",
        "Conneau et al., FLEURS: Few-shot Learning Evaluation of Universal Representations of Speech (2022).",
        "https://huggingface.co/datasets/google/fleurs",
        "",
        "## 2. YODAS2 Türkçe (`espnet/yodas2`, `tr100`) — CC BY 3.0",
        "Li et al., YODAS: YouTube-Oriented Dataset for Audio and Speech.",
        "https://huggingface.co/datasets/espnet/yodas2",
        "",
        "Kullanılan YouTube videoları (CC BY 3.0):",
        *[f"- https://www.youtube.com/watch?v={v}" for v in sorted(vids)],
        "",
    ]
    (etiket.ROOT / "KAYNAKLAR_test_seti.md").write_text("\n".join(attr), encoding="utf-8")
    print(f"\nTAMAMLANDI ({time.time() - t0:.0f} sn): {added} gerçek insan kesiti /etiket'e eklendi.", flush=True)
    print(f"Kova dağılımı: {dict(kova_say)}", flush=True)
    print(f"Farklı YODAS2 videosu: {len(vids)}", flush=True)


if __name__ == "__main__":
    main()
