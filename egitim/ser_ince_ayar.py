"""emotion2vec+ base ince ayarı (tam model), TurEV-DB üzerinde konuşmacı-dışarıda ölçümle.

Modelin kendi 9 sınıflık çıkış katmanı korunur; TurEV'in dört sınıfı modelin angry / neutral / happy / sad
etiketlerine eşlenir ve kayıp yalnızca bu dört çıktı üzerinden hesaplanır. Böylece eğitilen model, uygulamadaki
(core/local.py) ve s2s_baseline.py'deki okuma biçimiyle aynı etiketleri verir.

Adımlar:
  1. Konuşmacıya göre K katlı doğrulama: her katta test konuşmacıları eğitimde hiç yoktur. Aynı test kümesinde
     önce hazır (eğitimsiz) model, sonra ince ayarlı model ölçülür: 4 duygu UAR ve "kızgın mı?" UAR.
  2. Tüm TurEV ile son model eğitilir ve kaydedilir (<çıktı>/e2v_ince.pt, yalnızca ağırlıklar).
  3. --musteri verilirse son model ve hazır model sentetik müşteri seslerinde karşılaştırılır: kızgın olasılığının
     sonuc.jsonl'deki ses_ofke (0-4) ile Spearman ilişkisi.

Kullanım (Colab, GPU):
  python egitim/ser_ince_ayar.py --turev "<TurEV Sound Source>" --cikti <klasör> [--musteri demo/omni_demo/musteri]
      [--kat 5 --epoch 4 --lr 2e-5]
Veri: https://github.com/Xeonen/TurEV-DB (CC BY-NC-ND: araştırma/PoC). Yalnızca açık ve sentetik veri.
"""
from __future__ import annotations

import argparse
import copy
import glob
import json
import os
import random
import time
from pathlib import Path

import librosa
import numpy as np
import soundfile as sf
import torch
import torch.nn.functional as F
from sklearn.metrics import balanced_accuracy_score

CLASSES = ["Angry", "Calm", "Happy", "Sad"]
E2V_ETIKET = ["angry", "neutral", "happy", "sad"]   # TurEV sınıfının karşılığı olan emotion2vec+ etiketi
SR = 16000
DEV = "cuda" if torch.cuda.is_available() else "cpu"


def load16(path: str) -> np.ndarray:
    x, sr = sf.read(path, dtype="float32", always_2d=True)
    x = x.mean(axis=1)
    return librosa.resample(x, orig_sr=sr, target_sr=SR) if sr != SR else x


def turev(src: str) -> tuple[list[str], np.ndarray, np.ndarray]:
    files = sorted(glob.glob(os.path.join(src, "*", "*.wav")))
    files = [f for f in files if os.path.basename(os.path.dirname(f)) in CLASSES]
    y = np.array([CLASSES.index(os.path.basename(os.path.dirname(f))) for f in files])
    spk = np.array([os.path.basename(f).split("_")[0] for f in files])
    return files, y, spk


def katlar(spk: np.ndarray, k: int, seed: int = 0) -> list[np.ndarray]:
    """Konuşmacıları k gruba böler; her grup bir katın test konuşmacılarıdır."""
    s = sorted(set(spk))
    random.Random(seed).shuffle(s)
    k = min(k, len(s))
    return [np.array(s[i::k]) for i in range(k)]


class E2V:
    """funasr'ın emotion2vec+ modeli; eğitim için ileri geçiş ve dört sınıfın çıkış indisleri."""

    def __init__(self):
        from funasr import AutoModel
        am = AutoModel(model="emotion2vec/emotion2vec_plus_base", hub="hf", disable_update=True, device=DEV)
        self.m = am.model.to(DEV)
        labels = [l.split("/")[-1].lower() for l in am.kwargs["tokenizer"].token_list]
        self.idx = torch.tensor([labels.index(e) for e in E2V_ETIKET], device=DEV)
        self.ilk = copy.deepcopy(self.m.state_dict())

    dondur = 0   # --dondur: ilk N transformer bloğu ve tüm ses kodlayıcı (modality_encoders) donar

    def donuk(self, ad: str) -> bool:
        if "local_encoder" in ad:   # ham sesten öznitelik çıkaran evrişim katmanları her zaman donuk
            return True
        if self.dondur and ad.startswith("modality_encoders."):
            return True
        return any(ad.startswith(f"blocks.{i}.") for i in range(self.dondur))

    def sifirla(self):
        self.m.load_state_dict(self.ilk)

    def logits(self, waves: list[np.ndarray]) -> torch.Tensor:
        """Dört sınıfın logitleri (B, 4). Dolgu maskesiyle ortalama havuzlama; inference() ile aynı normalizasyon."""
        n = max(len(w) for w in waves)
        src = torch.zeros(len(waves), n, device=DEV)
        pad = torch.ones(len(waves), n, dtype=torch.bool, device=DEV)
        for i, w in enumerate(waves):
            t = torch.from_numpy(w).to(DEV)
            if self.m.cfg.normalize:
                t = F.layer_norm(t, t.shape)
            src[i, :len(w)] = t
            pad[i, :len(w)] = False
        out = self.m.extract_features(src, padding_mask=pad)
        x, pm = out["x"], out["padding_mask"]
        if pm is None:
            h = x.mean(dim=1)
        else:
            keep = (~pm).unsqueeze(-1).to(x.dtype)
            h = (x * keep).sum(1) / keep.sum(1).clamp(min=1)
        return self.m.proj(h)[:, self.idx]

    @torch.no_grad()
    def olasilik(self, waves: list[np.ndarray]) -> np.ndarray:
        self.m.eval()
        return np.concatenate([torch.softmax(self.logits([w]).float(), -1).cpu().numpy() for w in waves])

    def egit(self, waves: list[np.ndarray], y: np.ndarray, epoch: int, lr: float, bs: int, kirp: float,
             seed: int = 0, sakin_agirlik: float = 1.0):
        """Tüm model eğitilir; yalnızca ham sesten öznitelik çıkaran evrişim katmanları dondurulur."""
        torch.manual_seed(seed)
        rng = random.Random(seed)
        for n, p in self.m.named_parameters():
            p.requires_grad = not self.donuk(n)
        opt = torch.optim.AdamW([p for p in self.m.parameters() if p.requires_grad], lr=lr, weight_decay=0.01)
        adim = max(1, epoch * ((len(waves) + bs - 1) // bs))
        isinma = max(1, adim // 10)   # %10 doğrusal ısınma, sonra doğrusal azalma
        sched = torch.optim.lr_scheduler.LambdaLR(
            opt, lambda s: min(1.0, (s + 1) / isinma) * max(0.0, (adim - s) / adim))
        agirlik = torch.tensor(len(y) / (4 * np.bincount(y, minlength=4).clip(min=1)), dtype=torch.float32, device=DEV)
        agirlik[1] *= sakin_agirlik   # Calm/nötr yanlış alarmını azaltmak için sınıf ağırlığı çarpanı
        scaler = torch.amp.GradScaler(enabled=DEV == "cuda")
        L = int(kirp * SR)
        self.m.train()
        for e in range(epoch):
            sira = list(range(len(waves)))
            rng.shuffle(sira)
            toplam = 0.0
            for b in range(0, len(sira), bs):
                parti = sira[b:b + bs]
                ws = []
                for i in parti:              # uzun kayıtlardan rastgele kırpma: bellek ve hız
                    w = waves[i]
                    if len(w) > L:
                        s = rng.randrange(len(w) - L)
                        w = w[s:s + L]
                    ws.append(w)
                with torch.autocast(device_type="cuda", dtype=torch.float16, enabled=DEV == "cuda"):
                    loss = F.cross_entropy(self.logits(ws).float(), torch.tensor(y[parti], device=DEV), weight=agirlik)
                opt.zero_grad(set_to_none=True)
                scaler.scale(loss).backward()
                scaler.unscale_(opt)
                torch.nn.utils.clip_grad_norm_(self.m.parameters(), 1.0)
                scaler.step(opt)
                scaler.update()
                sched.step()
                toplam += loss.item() * len(parti)
            print(f"  epoch {e + 1}/{epoch}: kayıp {toplam / len(waves):.3f}", flush=True)
        self.m.eval()


def olc(p: np.ndarray, y: np.ndarray) -> dict:
    tahmin = p.argmax(1)
    return {"uar4": round(float(balanced_accuracy_score(y, tahmin)), 4),
            "kizgin_mi_uar": round(float(balanced_accuracy_score(y == 0, tahmin == 0)), 4)}


def spearman(a, b) -> float | None:
    from scipy.stats import spearmanr
    r = spearmanr(a, b).correlation
    return None if r != r else round(float(r), 3)


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--turev", required=True, help='TurEV "Sound Source" klasörü (sınıf alt klasörleri)')
    ap.add_argument("--cikti", required=True)
    ap.add_argument("--ek", nargs="*", default=[], help="TurEV düzeninde ek veri klasörleri (ör. data/celiskili_ofke)")
    ap.add_argument("--musteri", help="sentetik müşteri sesleri + sonuc.jsonl (ör. demo/omni_demo/musteri)")
    ap.add_argument("--kat", type=int, default=5)
    ap.add_argument("--epoch", type=int, default=4)
    ap.add_argument("--lr", type=float, default=2e-5)
    ap.add_argument("--bs", type=int, default=8)
    ap.add_argument("--kirp", type=float, default=6.0, help="eğitimde kayıt başına en fazla saniye")
    ap.add_argument("--dondur", type=int, default=0, help="ilk N transformer bloğunu (8'den) ve ses kodlayıcıyı dondur")
    ap.add_argument("--sakin_agirlik", type=float, default=1.0, help="Calm/nötr sınıfı kayıp çarpanı (>1 yanlış alarmı azaltır)")
    ap.add_argument("--adet", type=int, default=0, help="hızlı deneme: sınıf başına en fazla kayıt (0 = hepsi)")
    a = ap.parse_args()
    out = Path(a.cikti)
    out.mkdir(parents=True, exist_ok=True)

    files, y, spk = turev(a.turev)
    if a.adet:
        sec = [i for c in range(4) for i in np.flatnonzero(y == c)[:a.adet]]
        files, y, spk = [files[i] for i in sec], y[sec], spk[sec]
    kaynak = np.array(["turev"] * len(files), dtype=object)
    for d in a.ek:   # ek veri: konuşmacı kimliği kaynak adıyla öneklenir, katlara TurEV konuşmacıları gibi dağılır
        f2, y2, s2 = turev(d)
        ad = Path(d).name
        files, y = files + f2, np.concatenate([y, y2])
        spk = np.concatenate([spk, np.array([f"{ad}:{v}" for v in s2])])
        kaynak = np.concatenate([kaynak, np.array([ad] * len(f2), dtype=object)])
    for ad in dict.fromkeys(kaynak):
        m = kaynak == ad
        print(f"{ad}: {m.sum()} kayıt, {len(set(spk[m]))} konuşmacı, sınıflar {np.bincount(y[m], minlength=4).tolist()}",
              flush=True)
    print(f"cihaz {DEV}", flush=True)
    waves = [load16(f) for f in files]
    model = E2V()
    model.dondur = a.dondur
    egitilen = sum(p.numel() for n, p in model.m.named_parameters() if not model.donuk(n))
    print(f"eğitilen parametre: {egitilen / 1e6:.1f}M / {sum(p.numel() for p in model.m.parameters()) / 1e6:.1f}M",
          flush=True)

    sonuc = {"tarih": time.strftime("%Y-%m-%d"), "cihaz": DEV if DEV == "cpu" else torch.cuda.get_device_name(0),
             "ayar": {k: getattr(a, k) for k in ("kat", "epoch", "lr", "bs", "kirp", "adet", "ek", "dondur", "sakin_agirlik")}, "katlar": []}
    P0, P1, Y, K = [], [], [], []
    for k, test_spk in enumerate(katlar(spk, a.kat)):
        te = np.isin(spk, test_spk)
        tr = ~te
        t0 = time.time()
        model.sifirla()
        p0 = model.olasilik([waves[i] for i in np.flatnonzero(te)])
        model.egit([waves[i] for i in np.flatnonzero(tr)], y[tr], a.epoch, a.lr, a.bs, a.kirp, seed=k,
                   sakin_agirlik=a.sakin_agirlik)
        p1 = model.olasilik([waves[i] for i in np.flatnonzero(te)])
        r = {"test_konusmaci": test_spk.tolist(), "n_test": int(te.sum()), "hazir": olc(p0, y[te]),
             "ince": olc(p1, y[te]), "sure_sn": round(time.time() - t0)}
        sonuc["katlar"].append(r)
        P0.append(p0), P1.append(p1), Y.append(y[te]), K.append(kaynak[te])
        print(f"kat {k + 1}: test {r['test_konusmaci']} hazır {r['hazir']} -> ince {r['ince']} ({r['sure_sn']} sn)",
              flush=True)
    Y, K, P0, P1 = np.concatenate(Y), np.concatenate(K), np.concatenate(P0), np.concatenate(P1)
    sonuc["hazir"], sonuc["ince"] = olc(P0, Y), olc(P1, Y)
    print(f"Konuşmacı-dışarıda toplam: hazır {sonuc['hazir']} -> ince ayarlı {sonuc['ince']}", flush=True)
    if a.ek:   # kaynak bazında; ek veride yalnız Angry/Calm olabilir, asıl ölçüt "kızgın mı?"
        sonuc["kaynak"] = {}
        for ad in dict.fromkeys(K):
            m = K == ad
            sonuc["kaynak"][ad] = {"n": int(m.sum()), "hazir": olc(P0[m], Y[m]), "ince": olc(P1[m], Y[m])}
            print(f"  {ad}: hazır {sonuc['kaynak'][ad]['hazir']} -> ince {sonuc['kaynak'][ad]['ince']}", flush=True)

    print("Son model: tüm veriyle eğitiliyor", flush=True)
    musteri = []
    if a.musteri:
        musteri = [json.loads(l) for l in open(Path(a.musteri) / "sonuc.jsonl", encoding="utf-8")]
        for m in musteri:
            m["wav"] = str(Path(a.musteri) / f"{m['persona']}_g{m['gorusme']}_t{m['tur']}_{m['varyant']}.wav")
        musteri = [m for m in musteri if os.path.exists(m["wav"])]
        mw = [load16(m["wav"]) for m in musteri]
        model.sifirla()
        q0 = model.olasilik(mw)[:, 0]
    model.sifirla()
    model.egit(waves, y, a.epoch, a.lr, a.bs, a.kirp, seed=99, sakin_agirlik=a.sakin_agirlik)
    torch.save(model.m.state_dict(), out / "e2v_ince.pt")
    if musteri:
        q1 = model.olasilik(mw)[:, 0]
        hedef = [m["ses_ofke"] for m in musteri]
        sonuc["musteri"] = {"n": len(musteri), "hazir_spearman_kizgin_ofke": spearman(q0, hedef),
                            "ince_spearman_kizgin_ofke": spearman(q1, hedef),
                            "ornekler": [{"tepki": Path(m["wav"]).stem, "ses_ofke": m["ses_ofke"],
                                          "hazir_kizgin": round(float(a0), 3), "ince_kizgin": round(float(a1), 3)}
                                         for m, a0, a1 in zip(musteri, q0, q1)]}
        print(f"Sentetik müşteri (n={len(musteri)}), kızgın olasılığı ile ses_ofke Spearman: "
              f"hazır {sonuc['musteri']['hazir_spearman_kizgin_ofke']} -> "
              f"ince {sonuc['musteri']['ince_spearman_kizgin_ofke']}", flush=True)
    json.dump(sonuc, open(out / "ozet.json", "w", encoding="utf-8"), ensure_ascii=False, indent=1)
    print(f"Kaydedildi: {out / 'e2v_ince.pt'}, {out / 'ozet.json'}", flush=True)


if __name__ == "__main__":
    main()
