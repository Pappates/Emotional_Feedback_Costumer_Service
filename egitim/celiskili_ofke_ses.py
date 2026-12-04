"""Çelişkili öfke verisi: aynı cümleler hem kızgın hem sakin tonla, birçok ElevenLabs sesiyle seslendirilir.

Amaç, sesten öfke modelinin (emotion2vec+) sözlere değil tona bakmasını öğretmek ve TurEV'in az konuşmacı
sorununu azaltmak. Cümleler iki türdür: kibar söz ("rica etsem…") ve sert söz ("bu ne biçim hizmet…"). Her ses bir
cümleyi iki tonla okur; etiket tondur (Angry / Calm), sözler değil. Böylece dört durum oluşur: kibar+kızgın,
kibar+sakin, sert+kızgın, sert+sakin.

Çıktı TurEV klasör düzenindedir, ser_ince_ayar.py doğrudan okur:
  <klasör>/Angry/<ses>_<cümle>_<tür>.wav, <klasör>/Calm/..., <klasör>/meta.jsonl
Dosya adının ilk parçası ses kimliğidir (konuşmacı). Var olan dosyalar yeniden üretilmez; --butce karakterde durur.

Kullanım (ELEVENLABS_API_KEY .env'de; yalnızca sentetik cümleler, kişisel veri yok):
  python egitim/celiskili_ofke_ses.py --klasor data/celiskili_ofke --butce 4500 [--deneme]
"""
from __future__ import annotations

import argparse
import json
import os
import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))
os.environ.setdefault("SAGLAYICI", "lokal")

KIBAR = [
    "Rica etsem faturamı bir kez daha kontrol eder misiniz?",
    "Çok teşekkür ederim, ama sorun hâlâ çözülmedi.",
    "Anlayışınız için sağ olun, yine de bekliyorum.",
    "Lütfen bu sefer gerçekten ilgilenir misiniz?",
    "Sizi suçlamıyorum ama üçüncü kez arıyorum.",
    "Nazik davrandığınız için teşekkürler, başka isteğim yok.",
    "Kusura bakmayın, ama bu tutarı anlayamadım.",
    "Peki, sizi tekrar arayacağım o zaman.",
    "Gayet iyi, hemen yapabilirseniz sevinirim.",
    "Önemli değil, bir an önce düzelsin yeter.",
    "İyi günler, faturamla ilgili bir sorum olacaktı.",
    "Zahmet olmazsa kaydımı bir kontrol eder misiniz?",
    "Teşekkürler, açıklamanız için minnettarım.",
    "Rica ederim, ben de anlayışla karşılıyorum.",
    "Sağ olun, bekleme süresi biraz uzun oldu sadece.",
    "Elinize sağlık, ama söz verilen tarih geçti.",
    "Merhaba, modemimle ilgili yardım alabilir miyim?",
    "Size zahmet, bugün içinde dönüş yapabilir misiniz?",
    "Anladım, o zaman yarın tekrar ararım.",
    "Tamam, sizin önerdiğiniz paketi deneyelim.",
    "İlginiz için çok teşekkür ederim, iyi çalışmalar.",
    "Nezaketiniz için sağ olun, ama karar vermem lazım.",
    "Bir şey sormak istiyorum, eğer müsaitseniz.",
    "Peki, kayıt numarasını not alıyorum, teşekkürler.",
]
SERT = [
    "Bu ne biçim hizmet, üç gündür internetim yok!",
    "İndirim falan istemiyorum, sorunu çözün!",
    "Beni oyalamayın, aboneliğimi iptal edin!",
    "Her ay aynı hata, artık bıktım!",
    "Kimse doğru düzgün cevap vermiyor!",
    "Faturayı kim bu kadar yüksek kesti?",
    "Bir daha aynı şeyi anlatmayacağım!",
    "Paramı geri istiyorum, hemen!",
    "Modem yine çalışmıyor, ne yapacağım şimdi?",
    "Hep aynı bahaneleri duyuyorum!",
    "Yeter artık, kaç kere arayacağım sizi?",
    "Bu fatura kesinlikle yanlış, düzeltin!",
    "Sözleşmemi hemen feshetmek istiyorum!",
    "Teknisyen yine gelmedi, bu ne rezalet!",
    "Bana kimse bilgi vermedi, haberim yok!",
    "Bir saattir hattayım, ciddi misiniz?",
    "Bu fiyat artışını kabul etmiyorum!",
    "Müdürünüzle görüşmek istiyorum, hemen!",
    "Kendi hatanızı benim üstüme yıkmayın!",
    "Bir daha bu şirketle çalışmayacağım!",
    "Hiçbir şey çözülmedi, hâlâ bekliyorum!",
    "İnternetim her akşam kopuyor, yeter!",
    "Verdiğiniz sözlerin hiçbiri tutulmadı!",
    "Beni bir yerden bir yere aktarıp durmayın!",
]
# Ton -> (eleven_v3 ses etiketleri, stability) ve TurEV sınıf klasörü. Deneme (04.12.2026): tek "[angry]" etiketi
# kibar cümleyi kızgın okutmuyor (emotion2vec+ 0,01 kızgın, ses düzeyi sakin sürümle aynı); "[furious] [shouting]" +
# stability 0 (en serbest) kızgın okutuyor (1,00). Sert cümle "[calm] [softly]" + stability 0,5 ile sakin (0,03).
TONLAR = {"Angry": ("[furious] [shouting]", 0.0), "Calm": ("[calm] [softly]", 0.5)}
# ElevenLabs hazır sesleri (ad, kimlik), cinsiyet karışık. Ücretsiz hesap kütüphanedeki Türkçe seslere API'den
# erişemiyor (402); Sarah'da öfke duyulmadığı için yok (core/local.py notu).
TR_SESLER = [   # ElevenLabs Türkçe kütüphane sesleri (ücretli pakette API'den kullanılabiliyor), 20 kadın + 20 erkek
    ("serpil", "xGv4RuUYcpWr8bcUVHfq"), ("ladin", "fX2E2RN5ErvSbyB10f04"), ("zeynep", "NWc9YnQGIYYS3jEBQKN5"),
    ("meltem", "MDhOyM8U7ErtyXmtPY5N"), ("kardelen", "LvFxTamtOiqhqMaPwk9Z"), ("sinem", "3RAS6p8aLYWjnDrLwCBG"),
    ("defne", "qe9pmliafciAKKZKKhNq"), ("esra", "ZhrIHPNLdQmOQi3cbKBI"), ("duygu", "Rnbz9MZgX4nkmTzXgezp"),
    ("oyku", "BxCViLAxox0EqpBjvqwR"), ("gizem", "YHK57o4iMmVGSTo059Sj"), ("sevim", "fM0UmX0B08tG6kSsMe7F"),
    ("betul", "IpeGVmKa5VogRttqensM"), ("nazli", "cWMhk6QNJcc3Wl95qwmf"), ("yelda", "KQTJakrZuLnQvH2n7LwW"),
    ("dilara", "D2dHiTSPRx6l2bhKGmyJ"), ("eda", "3gNXdVLnqjUKPR9NwCZ9"), ("gamze", "4XumGDZjxmgp3U7xXaul"),
    ("selin", "9nu9B4zyoRSUNfwDafvh"), ("leyla", "ir8YO3t6kXwbDO3roXIT"),
    ("atakan", "EIuJfd0NUv7GNv06zwJi"), ("onur", "MjPlN3DX3isAc0FeVzR5"), ("kirpi", "CoeHIrlMg4PqU3j5qSg8"),
    ("bogachan", "RJsYZtf4IKkIJdJJ1QR4"), ("resul", "6lyzNsM2e0qlPBVWEbqF"), ("muhittin", "ewguNMqv2YxaWHVlNa45"),
    ("kursad", "jWkvuvogEUriCcTFYX6n"), ("tyln", "GTWM0FcClHkSadyfGWIg"), ("oguzhan", "AcIjG3n6jNE0qOHViWPR"),
    ("tugay", "0yPH5QBdN7W2kpLjfaL4"), ("mert", "c5tto6xUVjDFIgUHBmVF"), ("kerem", "SY5qCVBxHoskX3NQ9Avo"),
    ("iho", "WAZGFIhJDtaFOAy9U2D7"), ("nusret", "Oc60wXTcjVT1r86ggOpI"), ("semih", "djCrLiIhRk9t9j1Zxmy4"),
    ("ates", "ehRdXOZMh9IP3PELEBt4"), ("hasan", "0Xg6Z1iItQoKkLDA6Udl"), ("yusuf", "IkZWX4cA2ZoR9cNorfu5"),
    ("bahadir", "0ihNFH9CLA2jdpJLovFF"), ("toprak", "hPvslIs6CFiNnzMnPBhY"),
]
SESLER = [
    ("charlie", "IKne3meq5aSn9XLyUdCD"), ("george", "JBFqnCBsd6RMkjVDRZzb"),
    ("adam", "pNInz6obpgDQGcFmaJgB"), ("matilda", "XrExE9yKIg1WjnnlVkGX"),
    ("brian", "nPczCjzI2devNBz1zQrb"), ("alice", "Xb7hH8MSUJpSbSDYk0k2"),
    ("harry", "SOYHLrjzK2X1ezoPC6cr"), ("lily", "pFZP5JQG7iQjIQuC4Bku"),
    ("callum", "N2lVS1w4EtoT3dr4eOWO"), ("bella", "hpp4J3VqNfWAUOO0d1Us"),
    ("bill", "pqHfZKP75CvOlQylNhV4"), ("laura", "FGY2WhTYpPnrIDTdsKH5"),
]


def plan(n_cumle: int, sesler: list | None = None) -> list[dict]:
    """Her ses n_cumle cümle okur (kibar ve sert dönüşümlü, seslere kaydırılarak), her cümleyi iki tonla."""
    isler = []
    for si, (ad, vid) in enumerate(sesler or SESLER):
        for j in range(n_cumle):
            tur, liste = ("kibar", KIBAR) if j % 2 == 0 else ("sert", SERT)
            ci = (si * n_cumle // 2 + j // 2) % len(liste)
            for sinif, (etiket, stab) in TONLAR.items():
                isler.append({"ses": ad, "ses_id": vid, "tur": tur, "cumle_no": ci, "metin": liste[ci],
                              "sinif": sinif, "etiket": etiket, "stability": stab, "dosya": f"{sinif}/{ad}_{tur}{ci:02d}.wav"})
    return isler


def seslendir(key: str, metin: str, etiket: str, stab: float, ses_id: str) -> bytes | None:
    """eleven_v3, Türkçe, 16 kHz WAV. Hata olursa mesajı yazar ve None döner."""
    import io
    import urllib.request
    import wave
    body = json.dumps({"text": f"{etiket} {metin}", "model_id": "eleven_v3", "language_code": "tr",
                       "voice_settings": {"stability": stab}}).encode("utf-8")
    req = urllib.request.Request(f"https://api.elevenlabs.io/v1/text-to-speech/{ses_id}?output_format=pcm_16000",
                                 data=body, headers={"xi-api-key": key, "Content-Type": "application/json"})
    try:
        pcm = urllib.request.urlopen(req, timeout=60).read()
    except Exception as e:  # noqa: BLE001
        detay = e.read().decode("utf-8", "ignore")[:200] if hasattr(e, "read") else str(e)
        print(f"ElevenLabs hatası {getattr(e, 'code', '')}: {detay}", flush=True)
        return None
    buf = io.BytesIO()
    with wave.open(buf, "wb") as w:
        w.setnchannels(1)
        w.setsampwidth(2)
        w.setframerate(16000)
        w.writeframes(pcm)
    return buf.getvalue()


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--klasor", default=str(ROOT / "data" / "celiskili_ofke"))
    ap.add_argument("--cumle", type=int, default=4, help="ses başına cümle (her biri iki tonla)")
    ap.add_argument("--butce", type=int, default=4500, help="bu çalıştırmada en fazla karakter")
    ap.add_argument("--deneme", action="store_true", help="yalnızca ilk iki ses, birer cümle (ton kontrolü)")
    ap.add_argument("--genis", action="store_true", help="40 Türkçe kütüphane sesi + öfkeyi iyi veren 6 hazır ses")
    ap.add_argument("--is", dest="isci", type=int, default=1, help="aynı anda istek sayısı")
    a = ap.parse_args()
    from core import config  # noqa: F401  (.env'i ortam değişkenlerine yükler; local'den önce gelmeli)
    from core import local
    if not local.ELEVEN_KEY:
        sys.exit("ELEVENLABS_API_KEY yok (.env)")
    out = Path(a.klasor)
    for s in TONLAR:
        (out / s).mkdir(parents=True, exist_ok=True)
    hazir_iyi = {"adam", "harry", "lily", "charlie", "callum", "laura"}   # ilk denemede öfke belirgin
    isler = plan(a.cumle, TR_SESLER + [s for s in SESLER if s[0] in hazir_iyi] if a.genis else None)
    if a.deneme:
        ilk = {SESLER[0][0]: [], SESLER[2][0]: []}   # iki sesin ilk cümlesi, iki tonla
        for i in isler:
            if i["ses"] in ilk and len(ilk[i["ses"]]) < len(TONLAR):
                ilk[i["ses"]].append(i)
        isler = [i for v in ilk.values() for i in v]
    yeni = [i for i in isler if not (out / i["dosya"]).exists()]
    print(f"{len(isler)} kayıt planlı, {len(yeni)} yeni, {sum(len(i['metin']) for i in yeni)} karakter "
          f"(bütçe {a.butce})", flush=True)
    harcanan = 0
    meta_yol = out / "meta.jsonl"
    var = {json.loads(l)["dosya"] for l in open(meta_yol, encoding="utf-8")} if meta_yol.exists() else set()
    secili, toplam = [], 0
    for i in yeni:   # bütçe: etiketler de krediye sayılır
        n = len(i["etiket"]) + 1 + len(i["metin"])
        if toplam + n > a.butce:
            print(f"Bütçe sınırı: {len(secili)} kayıt", flush=True)
            break
        secili.append(i)
        toplam += n
    from concurrent.futures import ThreadPoolExecutor

    def uret(i):
        return i, seslendir(local.ELEVEN_KEY, i["metin"], i["etiket"], i["stability"], i["ses_id"])

    hata = 0
    with open(meta_yol, "a", encoding="utf-8") as meta, ThreadPoolExecutor(a.isci) as ex:
        for k, (i, wav) in enumerate(ex.map(uret, secili), 1):
            if not wav:
                hata += 1
                continue
            (out / i["dosya"]).write_bytes(wav)
            harcanan += len(i["etiket"]) + 1 + len(i["metin"])
            if i["dosya"] not in var:
                meta.write(json.dumps(i, ensure_ascii=False) + "\n")
            if k % 50 == 0:
                print(f"  {k}/{len(secili)}", flush=True)
    print(f"Hatalı: {hata}", flush=True)
    print(f"Bitti: {harcanan} karakter harcandı", flush=True)


if __name__ == "__main__":
    main()
