"""Donmuş 195 kesitlik gerçek insan test setinde yeni bir emotion2vec+ ağırlığını (.pt) dürüstçe ölçer.

Ölçümler:
  * Yalnız ses: Spearman rho, CCC, MAE, UAR / Recall / FPR / F1 (0.5 eşiği ve en iyi eşik), 0..4 ortalama, FLEURS FPR.
  * Tam hat (Whisper + Türkçe BERT + akustik + core/psych.py): v1 ve yeni model yan yana (esik=0.25 ve esik=0.15).

Kullanım:
  python egitim/eval_holdout_195.py --model data/modeller/e2v_ince_v2_colab.pt
  python egitim/eval_holdout_195.py --model data/modeller/e2v_ince_v2_colab.pt --aktifle
"""
from __future__ import annotations

import argparse
import json
import os
import shutil
import sys
from pathlib import Path

import librosa
import numpy as np
import soundfile as sf
import torch
import torch.nn.functional as F
from scipy.stats import spearmanr

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))
os.environ.setdefault("SAGLAYICI", "lokal")
os.environ.setdefault("HF_HUB_DISABLE_XET", "1")

E2V_ETIKET = ["angry", "neutral", "happy", "sad"]
SR = 16000


def load16(path: Path) -> np.ndarray:
    x, sr = sf.read(str(path), dtype="float32", always_2d=True)
    x = x.mean(axis=1)
    return librosa.resample(x, orig_sr=sr, target_sr=SR) if sr != SR else x


def eval_binary(yt, vals, thr):
    yt = np.asarray(yt, bool)
    yp = np.asarray(vals) >= thr
    rec = float(np.mean(yp[yt])) if np.any(yt) else 0.0
    spec = float(np.mean(~yp[~yt])) if np.any(~yt) else 0.0
    tp = int(np.sum(yt & yp)); fp = int(np.sum((~yt) & yp)); fn = int(np.sum(yt & (~yp)))
    f1 = 2 * tp / (2 * tp + fp + fn + 1e-12)
    return {"uar": round((rec + spec) / 2, 3), "rec": round(rec, 3), "fpr": round(1 - spec, 3), "f1": round(f1, 3)}


def ccc(x, y):
    x, y = np.asarray(x, float), np.asarray(y, float)
    mx, my = x.mean(), y.mean()
    return round(float(2 * ((x - mx) * (y - my)).mean() / (x.var() + y.var() + (mx - my) ** 2 + 1e-12)), 3)


def summarize(label, yh, vals, thr, scale4=False):
    ys4 = np.asarray(vals) * (4.0 if scale4 else 1.0)
    rho = round(float(spearmanr(yh, vals).correlation), 3)
    c = ccc(yh, ys4)
    mae = round(float(np.mean(np.abs(np.asarray(yh) - ys4))), 3)
    bm = eval_binary([x >= 1.5 for x in yh], vals, thr=thr)
    best_u, best_t = -1.0, thr
    for tt in np.linspace(0.05, 0.95 if scale4 else 3.2, 37):
        m = eval_binary([x >= 1.5 for x in yh], vals, thr=float(tt))
        if m["uar"] > best_u:
            best_u, best_t = m["uar"], float(tt)
    print(f"  {label:28s} | rho={rho:.3f} CCC={c:.3f} MAE={mae:.3f} | def({thr}): UAR={bm['uar']:.3f} Rec={bm['rec']:.3f} FPR={bm['fpr']:.3f} F1={bm['f1']:.3f} | best({best_t:.2f}): UAR={best_u:.3f}", flush=True)
    return {"rho": rho, "ccc": c, "mae": mae, "def": bm, "best_uar": best_u, "best_thr": round(best_t, 2)}


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--model", required=True, help="Test edilecek .pt ağırlık dosyası")
    ap.add_argument("--cache", default=str(ROOT / "data/yodas/holdout_195_cache.json"))
    ap.add_argument("--aktifle", action="store_true", help="Yeni model tam hatta v1'i geçerse data/modeller/e2v_ince.pt olarak aktifleştirir")
    args = ap.parse_args()

    model_path = Path(args.model)
    if not model_path.exists():
        raise FileNotFoundError(f"Model bulunamadı: {model_path}")
    cache_path = Path(args.cache)
    if not cache_path.exists():
        raise FileNotFoundError(f"195 kesit önbelleği bulunamadı: {cache_path}")

    bench = json.loads(cache_path.read_text(encoding="utf-8"))
    rows = bench["rows"]
    yh = [r["user_ofke"] for r in rows]
    etiket_ses = ROOT / "data/etiket/ses"

    from funasr import AutoModel
    am = AutoModel(model="emotion2vec/emotion2vec_plus_base", hub="hf", disable_update=True, device="cpu", log_level="ERROR")
    m = am.model.eval()
    labels = [l.split("/")[-1].lower() for l in am.kwargs["tokenizer"].token_list]
    idx4 = torch.tensor([labels.index(e) for e in E2V_ETIKET])
    m.load_state_dict(torch.load(str(model_path), map_location="cpu"))
    m.eval()

    p_new = []
    for r in rows:
        x = load16(etiket_ses / f"{r['id']}.wav")
        t = torch.from_numpy(x)
        if m.cfg.normalize:
            t = F.layer_norm(t, t.shape)
        with torch.no_grad():
            h = m.extract_features(t.unsqueeze(0), padding_mask=torch.zeros(1, len(x), dtype=torch.bool))["x"].mean(dim=1)
            probs4 = torch.softmax(m.proj(h)[0][idx4].float(), -1).cpu().numpy()
        p_new.append(float(probs4[0]))

    from core import emotion, local, psych

    def run_full(ps, esik):
        psych.OFKE_SES_ESIK = esik
        out = []
        for r, p in zip(rows, ps):
            ser = {"duygu": "angry" if p >= 0.5 else "neutral", "olasiliklar": {"angry": p, "neutral": 1 - p}, "valens": -p, "uyarilma": p}
            ac = {"akustik_uyarilma": r["akustik_uyarilma"]}
            o = local.analyze(r["whisper"], None, ac, ser=ser); o["akustik"] = ac
            out.append(emotion._with_psych(o)["ofke"])
        return out

    p_v1 = [r["p_ang_ince"] for r in rows]
    p_base = [r["p_ang_base"] for r in rows]
    full_v1 = run_full(p_v1, 0.25)
    full_new_25 = run_full(p_new, 0.25)
    full_new_15 = run_full(p_new, 0.15)

    print(f"\n=== DONMUŞ 195 KESİT KARŞILAŞTIRMASI ({model_path.name}) ===", flush=True)
    summarize("Audio base (eğitimsiz)", yh, p_base, 0.5, True)
    summarize("Audio e2v_ince v1", yh, p_v1, 0.5, True)
    s_aud_new = summarize(f"Audio {model_path.stem}", yh, p_new, 0.5, True)
    s_v1 = summarize("Full v1 + psych (esik=0.25)", yh, full_v1, 1.5, False)
    s_new25 = summarize("Full NEW + psych (esik=0.25)", yh, full_new_25, 1.5, False)
    s_new15 = summarize("Full NEW + psych (esik=0.15)", yh, full_new_15, 1.5, False)

    print("\n=== KULLANICI PUANI 0..4 ORTALAMALARI (v1 -> NEW) ===")
    for lvl in range(5):
        idxs = [i for i, y in enumerate(yh) if int(round(y)) == lvl]
        print(f"  User={lvl} (n={len(idxs):2d}): audio {np.mean([p_v1[i] for i in idxs]):.3f} -> {np.mean([p_new[i] for i in idxs]):.3f} | full {np.mean([full_v1[i] for i in idxs]):.2f} -> {np.mean([full_new_25[i] for i in idxs]):.2f}")

    fl_idx = [i for i, r in enumerate(rows) if r["kaynak"] == "fleurs_tr"]
    print(f"\nFLEURS (n={len(fl_idx)}): audio_NEW FPR={np.mean([p_new[i]>=0.5 for i in fl_idx]):.3f} | full_NEW(0.25) FPR={np.mean([full_new_25[i]>=1.5 for i in fl_idx]):.3f}")

    if args.aktifle:
        if s_new25["def"]["f1"] > s_v1["def"]["f1"] and s_new25["rho"] >= s_v1["rho"]:
            bak = ROOT / "data/modeller/e2v_ince_v1_yedek.pt"
            act = ROOT / "data/modeller/e2v_ince.pt"
            if not bak.exists():
                shutil.copy2(act, bak)
            shutil.copy2(model_path, act)
            print(f"\nAKTİFLEŞTİRİLDİ: {model_path.name} -> data/modeller/e2v_ince.pt (eski v1 yedeği: {bak.name})")
        else:
            print("\nUYARI: Yeni model tam hatta v1'i geçemediği için data/modeller/e2v_ince.pt üzerine YAZILMADI.")


if __name__ == "__main__":
    main()
