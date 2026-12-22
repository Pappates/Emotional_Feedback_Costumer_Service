"""emotion2vec+ base v2 GPU ince ayarı (%100 gerçek insan Türkçe veri, sıfır sentetik TTS).

Veri kaynakları (tamamı gerçek insan konuşması, donmuş 195 kesitlik test setiyle %0 konuşmacı örtüşmesi):
  1. TurEV-DB (Sound Source/{Angry,Calm,Happy,Sad}): ~1.735 gerçek insan Türkçe duygu kaydı.
  2. Doğal gerçek konuşma havuzu (--conv, manifest.jsonl): 470 kayıt (221 konuşmacı) —
     331 sakin (110'u v1'in yanlış alarm verdiği zor negatifler), 69 doğal öfkeli, 50 mutlu, 20 üzgün.

Çalışma akışı:
  1. Konuşmacı-ayrık 80/20 iç doğrulama bölmesi (hem doğal konuşma `va_conv` hem `va_turev`).
  2. Hazır `emotion2vec+ base` referans ölçümü + 4 GPU reçetesinin (--dondur 4, 2, 0; sakin ağırlığı) kıyaslanması.
  3. Yalnızca iç doğrulama skoruyla (`bal_conv + 0.15 * turev_uar4`) kazanan reçetenin seçilmesi.
  4. Kazanan reçetenin %100 veriyle son eğitimi ve `e2v_ince_v2_colab.pt` (~375 MB, core/local.py ile birebir uyumlu) kaydı.

Kullanım (Google Colab T4 GPU):
  python egitim/ser_ince_ayar_v2_colab.py --turev "/content/turev/Sound Source" --conv /content/conv_train --cikti <klasör>
"""
from __future__ import annotations

import argparse
import copy
import glob
import json
import os
import random
import time
from collections import Counter
from pathlib import Path

import librosa
import numpy as np
import soundfile as sf
import torch
import torch.nn.functional as F
from sklearn.metrics import balanced_accuracy_score

CLASSES = ["Angry", "Calm", "Happy", "Sad"]
E2V_ETIKET = ["angry", "neutral", "happy", "sad"]
SR = 16000
DEV = "cuda" if torch.cuda.is_available() else "cpu"


def load16(path: str) -> np.ndarray:
    x, sr = sf.read(path, dtype="float32", always_2d=True)
    x = x.mean(axis=1)
    return librosa.resample(x, orig_sr=sr, target_sr=SR) if sr != SR else x


def load_turev(src: str) -> tuple[list[np.ndarray], list[dict]]:
    files = sorted(glob.glob(os.path.join(src, "*", "*.wav")))
    waves, items = [], []
    for f in files:
        cls = os.path.basename(os.path.dirname(f))
        if cls not in CLASSES:
            continue
        w = load16(f)
        if len(w) < int(SR * 0.3):
            continue
        spk = os.path.basename(f).split("_")[0]
        waves.append(w)
        items.append({"path": f, "y": CLASSES.index(cls), "speaker": f"turev:{spk}", "group": "turev"})
    return waves, items


def load_conv(conv_dir: str) -> tuple[list[np.ndarray], list[dict]]:
    root = Path(conv_dir)
    mp = root / "manifest.jsonl"
    if not mp.exists():
        raise FileNotFoundError(f"manifest.jsonl bulunamadı: {mp}")
    waves, items = [], []
    for line in mp.read_text(encoding="utf-8").splitlines():
        if not line.strip():
            continue
        r = json.loads(line)
        p = root / r["rel_path"]
        if not p.exists():
            continue
        w = load16(str(p))
        if len(w) < int(SR * 0.5):
            continue
        waves.append(w)
        items.append({
            "path": str(p),
            "y": int(r["y"]),
            "speaker": str(r["speaker"]),
            "group": str(r["group"]),
        })
    return waves, items


def split_speakers_80_20(items: list[dict], seed: int = 42) -> tuple[list[int], list[int]]:
    rng = random.Random(seed)
    by_grp_spk: dict[str, dict[str, list[int]]] = {}
    for i, it in enumerate(items):
        by_grp_spk.setdefault(it["group"], {}).setdefault(it["speaker"], []).append(i)
    tr, va = [], []
    for grp, smap in by_grp_spk.items():
        spks = sorted(smap.keys())
        rng.shuffle(spks)
        n_va = max(1, int(round(0.20 * len(spks))))
        va_spks = set(spks[:n_va])
        for sp, idxs in smap.items():
            (va if sp in va_spks else tr).extend(idxs)
    return tr, va


class E2VTrainer:
    """funasr emotion2vec+ base GPU eğitim sarmalayıcısı (tam veya üst N blok ince ayarı)."""

    def __init__(self):
        from funasr import AutoModel
        am = AutoModel(model="emotion2vec/emotion2vec_plus_base", hub="hf", disable_update=True, device=DEV)
        self.m = am.model.to(DEV)
        labels = [l.split("/")[-1].lower() for l in am.kwargs["tokenizer"].token_list]
        self.idx = torch.tensor([labels.index(e) for e in E2V_ETIKET], device=DEV)
        self.init_sd = copy.deepcopy({k: v.detach().cpu() for k, v in self.m.state_dict().items()})

    def reset(self):
        self.m.load_state_dict({k: v.to(DEV) for k, v in self.init_sd.items()})

    def _frozen(self, name: str, dondur: int) -> bool:
        if "local_encoder" in name:
            return True
        if dondur > 0 and name.startswith("modality_encoders."):
            return True
        return any(name.startswith(f"blocks.{i}.") for i in range(dondur))

    def logits(self, batch_waves: list[np.ndarray]) -> torch.Tensor:
        n = max(len(w) for w in batch_waves)
        src = torch.zeros(len(batch_waves), n, device=DEV)
        pad = torch.ones(len(batch_waves), n, dtype=torch.bool, device=DEV)
        for i, w in enumerate(batch_waves):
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
    def predict_probs(self, waves: list[np.ndarray], idxs: list[int], bs: int = 8) -> np.ndarray:
        self.m.eval()
        out = []
        for b in range(0, len(idxs), bs):
            sub = [waves[i] for i in idxs[b: b + bs]]
            with torch.amp.autocast(device_type="cuda", dtype=torch.float16, enabled=DEV == "cuda"):
                lg = self.logits(sub)
            out.append(torch.softmax(lg.float(), -1).cpu().numpy())
        return np.concatenate(out, axis=0)

    def train(
        self,
        waves: list[np.ndarray],
        items: list[dict],
        train_idxs: list[int],
        *,
        dondur: int = 4,
        epochs: int = 4,
        lr: float = 2e-5,
        bs: int = 8,
        kirp: float = 6.0,
        sakin_w: float = 1.1,
        conv_w: float = 2.5,
        anchor_l2: float = 0.005,
        augment: bool = True,
        seed: int = 42,
    ):
        self.reset()
        torch.manual_seed(seed)
        np.random.seed(seed)
        rng = random.Random(seed)

        for n, p in self.m.named_parameters():
            p.requires_grad = not self._frozen(n, dondur)
        params = [p for p in self.m.parameters() if p.requires_grad]
        anchor_ref = {n: p.detach().clone() for n, p in self.m.named_parameters() if p.requires_grad}

        y_tr = np.array([items[i]["y"] for i in train_idxs], dtype=np.int64)
        cnt = np.bincount(y_tr, minlength=4).clip(min=1)
        w_cls = torch.tensor(len(y_tr) / (4.0 * cnt), dtype=torch.float32, device=DEV)
        w_cls[1] *= sakin_w

        # Doğal konuşmada öfkeli ve sakin toplam ağırlığını dengele (gerçek-sakin yanlılığını önler)
        n_ca = max(1, sum(1 for i in train_idxs if items[i]["group"] == "real_conv_angry"))
        n_cn = max(1, sum(1 for i in train_idxs if items[i]["group"] == "real_neg"))
        ang_boost = conv_w * min(2.5, n_cn / n_ca)
        sample_w = {
            i: (ang_boost if items[i]["group"] == "real_conv_angry"
                else (conv_w if items[i]["group"] == "real_neg" else 1.0))
            for i in train_idxs
        }

        opt = torch.optim.AdamW(params, lr=lr, weight_decay=0.01)
        steps = max(1, epochs * ((len(train_idxs) + bs - 1) // bs))
        warmup = max(1, steps // 10)
        sched = torch.optim.lr_scheduler.LambdaLR(
            opt, lambda s: min(1.0, (s + 1) / warmup) * max(0.05, (steps - s) / steps)
        )
        scaler = torch.amp.GradScaler(enabled=DEV == "cuda")
        L = int(kirp * SR)

        self.m.train()
        for ep in range(epochs):
            order = list(train_idxs)
            rng.shuffle(order)
            tot_loss = 0.0
            for b in range(0, len(order), bs):
                batch = order[b: b + bs]
                ws = []
                for i in batch:
                    w = waves[i]
                    if len(w) > L:
                        s = rng.randrange(len(w) - L)
                        w = w[s: s + L]
                    if augment:
                        # Hafif ses şiddeti (±3 dB) ve düşük düzeyli mikrofon gürültüsü
                        gain = float(10.0 ** (rng.uniform(-3.0, 3.0) / 20.0))
                        w = w * gain
                        if rng.random() < 0.35:
                            rms = float(np.sqrt(np.mean(w ** 2) + 1e-12))
                            snr_db = rng.uniform(25.0, 35.0)
                            noise_std = rms / (10.0 ** (snr_db / 20.0))
                            w = (w + np.random.normal(0.0, noise_std, size=w.shape).astype(np.float32))
                    ws.append(w)

                yb = torch.tensor([items[i]["y"] for i in batch], dtype=torch.long, device=DEV)
                sw = torch.tensor([sample_w[i] for i in batch], dtype=torch.float32, device=DEV)

                with torch.amp.autocast(device_type="cuda", dtype=torch.float16, enabled=DEV == "cuda"):
                    lg = self.logits(ws).float()
                    loss = (F.cross_entropy(lg, yb, weight=w_cls, reduction="none") * sw).mean()
                    if anchor_l2 > 0.0:
                        reg = sum(((p - anchor_ref[n]) ** 2).mean() for n, p in self.m.named_parameters() if p.requires_grad)
                        loss = loss + anchor_l2 * reg

                opt.zero_grad(set_to_none=True)
                scaler.scale(loss).backward()
                scaler.unscale_(opt)
                torch.nn.utils.clip_grad_norm_(params, 1.0)
                scaler.step(opt)
                scaler.update()
                sched.step()
                tot_loss += float(loss.item()) * len(batch)
            print(f"    epoch {ep + 1}/{epochs}: loss={tot_loss / len(train_idxs):.3f}", flush=True)
        self.m.eval()


def eval_internal(trainer: E2VTrainer, waves, items, va_conv, va_turev) -> dict:
    pc = trainer.predict_probs(waves, va_conv)
    pt = trainer.predict_probs(waves, va_turev)
    y_vc = np.array([items[i]["y"] for i in va_conv])
    y_vt = np.array([items[i]["y"] for i in va_turev])
    conv_rec = float((pc[y_vc == 0, 0] >= 0.5).mean())
    conv_fpr = float((pc[y_vc != 0, 0] >= 0.5).mean())
    bal_conv = 0.5 * (conv_rec + (1.0 - conv_fpr))
    turev_uar4 = float(balanced_accuracy_score(y_vt, pt.argmax(1)))
    turev_ang_uar = float(balanced_accuracy_score(y_vt == 0, pt.argmax(1) == 0))
    sel = bal_conv + 0.15 * turev_uar4
    return {
        "conv_rec": round(conv_rec, 3),
        "conv_fpr": round(conv_fpr, 3),
        "bal_conv": round(bal_conv, 3),
        "turev_uar4": round(turev_uar4, 3),
        "turev_ang_uar": round(turev_ang_uar, 3),
        "sel": round(sel, 4),
    }


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--turev", required=True, help="TurEV-DB 'Sound Source' klasörü")
    ap.add_argument("--conv", required=True, help="real_human_conv_train.zip açılmış klasörü (manifest.jsonl içerir)")
    ap.add_argument("--cikti", required=True, help="Model ve özet çıktı klasörü")
    ap.add_argument("--tek-recete", default="", help="İsteğe bağlı: yalnız tek reçete adı (örn. G1_dondur4_sw1.0)")
    ap.add_argument("--bs", type=int, default=8)
    args = ap.parse_args()

    t0 = time.time()
    out_dir = Path(args.cikti)
    out_dir.mkdir(parents=True, exist_ok=True)

    print(f"Cihaz: {DEV}" + (f" ({torch.cuda.get_device_name(0)})" if DEV == "cuda" else ""), flush=True)
    w_tur, it_tur = load_turev(args.turev)
    w_cnv, it_cnv = load_conv(args.conv)
    waves = w_tur + w_cnv
    items = it_tur + it_cnv
    print(f"Toplam %100 gerçek insan havuzu: {len(items)} kesit", flush=True)
    print("Dağılım:", Counter((it["group"], it["y"]) for it in items), flush=True)

    tr_all, va_all = split_speakers_80_20(items, seed=42)
    va_conv = [i for i in va_all if items[i]["group"] in ("real_conv_angry", "real_neg")]
    va_turev = [i for i in va_all if items[i]["group"] == "turev"]
    y_vc = np.array([items[i]["y"] for i in va_conv])
    print(f"İç doğrulama: conv={len(va_conv)} (öfkeli={int((y_vc==0).sum())}, sakin/diğer={int((y_vc!=0).sum())}) | turev={len(va_turev)}", flush=True)

    trainer = E2VTrainer()
    base_val = eval_internal(trainer, waves, items, va_conv, va_turev)
    print(f"\nHazır emotion2vec+ base iç doğrulama: {base_val}", flush=True)

    recipes = [
        {"name": "G1_dondur4_sw1.0", "dondur": 4, "epochs": 4, "lr": 2.0e-5, "sakin_w": 1.0, "conv_w": 2.0, "anchor_l2": 0.005},
        {"name": "G2_dondur4_sw1.2", "dondur": 4, "epochs": 4, "lr": 2.0e-5, "sakin_w": 1.2, "conv_w": 2.5, "anchor_l2": 0.005},
        {"name": "G3_dondur2_sw1.1", "dondur": 2, "epochs": 4, "lr": 1.5e-5, "sakin_w": 1.1, "conv_w": 2.5, "anchor_l2": 0.005},
        {"name": "G4_dondur0_sw1.1", "dondur": 0, "epochs": 4, "lr": 1.2e-5, "sakin_w": 1.1, "conv_w": 2.5, "anchor_l2": 0.005},
    ]
    if args.tek_recete:
        recipes = [r for r in recipes if r["name"] == args.tek_recete]
        if not recipes:
            raise ValueError(f"Bilinmeyen reçete: {args.tek_recete}")

    val_results = []
    print(f"\n=== KONUŞMACI-AYRIK GERÇEK İNSAN İÇ DOĞRULAMA ({len(recipes)} REÇETE) ===", flush=True)
    for rec in recipes:
        t1 = time.time()
        print(f"\n-> {rec['name']} (dondur={rec['dondur']}, lr={rec['lr']}, sakin_w={rec['sakin_w']})", flush=True)
        trainer.train(
            waves, items, tr_all,
            dondur=rec["dondur"], epochs=rec["epochs"], lr=rec["lr"], bs=args.bs,
            sakin_w=rec["sakin_w"], conv_w=rec["conv_w"], anchor_l2=rec["anchor_l2"], seed=42,
        )
        vm = eval_internal(trainer, waves, items, va_conv, va_turev)
        val_results.append({**rec, **vm, "sec": round(time.time() - t1, 1)})
        print(f"  SONUÇ {rec['name']:18s} | conv_rec={vm['conv_rec']:.3f} conv_fpr={vm['conv_fpr']:.3f} bal_conv={vm['bal_conv']:.3f} turev_uar={vm['turev_uar4']:.3f} | sel={vm['sel']:.4f} ({time.time()-t1:.0f}s)", flush=True)

    val_results.sort(key=lambda r: r["sel"], reverse=True)
    best = val_results[0]
    print(f"\n>>> KAZANAN REÇETE: {best['name']} (sel={best['sel']})", flush=True)

    print(f"\n=== KAZANAN REÇETEYLE %100 VERİDE SON EĞİTİM ({len(items)} kesit) ===", flush=True)
    t_fin = time.time()
    trainer.train(
        waves, items, list(range(len(items))),
        dondur=best["dondur"], epochs=best["epochs"], lr=best["lr"], bs=args.bs,
        sakin_w=best["sakin_w"], conv_w=best["conv_w"], anchor_l2=best["anchor_l2"], seed=99,
    )
    model_path = out_dir / "e2v_ince_v2_colab.pt"
    torch.save({k: v.detach().cpu() for k, v in trainer.m.state_dict().items()}, str(model_path))
    print(f"Kaydedildi: {model_path} ({model_path.stat().st_size / 1e6:.1f} MB, {time.time()-t_fin:.0f}s)", flush=True)

    summary = {
        "device": torch.cuda.get_device_name(0) if DEV == "cuda" else "cpu",
        "pool_counts": {f"{k[0]}_y{k[1]}": v for k, v in Counter((it["group"], it["y"]) for it in items).items()},
        "baseline_base": base_val,
        "val_results": val_results,
        "winning_recipe": best,
        "model_path": str(model_path),
        "total_sec": round(time.time() - t0, 1),
    }
    (out_dir / "ozet_v2_colab.json").write_text(json.dumps(summary, ensure_ascii=False, indent=2), encoding="utf-8")
    print(f"\nTAMAMLANDI ({time.time() - t0:.0f} sn)! Şimdi e2v_ince_v2_colab.pt dosyasını lokal data/modeller/ altına indirip egitim/eval_holdout_195.py ile donmuş 195 kesitte test edebilirsiniz.", flush=True)


if __name__ == "__main__":
    main()
