"""Psikolojik katman: valens/uyarılma ölçümünü değerlendirme (appraisal) kuramıyla yorumlar.

Kuramsal temel
* Boyutsal model (Russell 1980; Mehrabian PAD 1996): valens, uyarılma ve BASKINLIK. Baskınlık, kişinin durum
  üzerinde kendini ne kadar güçlü/kontrol sahibi hissettiğidir: talepkâr, sert müşteri (yüksek) ile çaresiz müşteri
  (düşük) aynı valensle bambaşka davranır.
* Değerlendirme kuramı (Scherer, Bileşen Süreç Modeli 2001; Lazarus 1991): duygu, olayın nasıl yorumlandığından
  doğar. Çağrı merkezinde belirleyici dört değerlendirme:
    - suç yükleme (kim sorumlu?): kuruma yüklenen suç öfkeyi ve ayrılma niyetini besler
    - belirsizlik (ne olacağını biliyor mu?): kaygının kaynağı; net bilgi ve süre verilince azalır
    - kontrol / başa çıkma gücü: kontrol kaybı çaresizlik ve küskünlüğe dönüşür; somut çözüm geri verir
    - haksızlık algısı (norm ihlali): "hak etmedim" duygusu; telafi ve kabul ile onarılır
* Çağrı merkezi kategorileri bu değerlendirmelerden türetilir (örn. öfke = olumsuz + yüksek uyarılma + kuruma suç;
  kaygı = olumsuz + belirsizlik + düşük baskınlık; küskünlük = olumsuz + düşük uyarılma + düşük baskınlık).
  Küskünlük sessiz churn sinyalidir: müşteri bağırmaz ama vazgeçmiştir.

Bu modül Aşama 1'de Türkçe sözcük kalıplarıyla çalışır (CPU'da milisaniyeler). Aşama 2'de ince ayarlı modelin
baskınlık çıktısı ve etiketli veriyle doğrulanacak.
"""
from __future__ import annotations

import os
import re

_LOW = str.maketrans("İIŞĞÜÖÇ", "iışğüöç")


def _low(s: str) -> str:
    return (s or "").translate(_LOW).lower()


BLAME_ORG = [r"\bsiz(in|e|i|den)?\b", r"şirketiniz", r"operatör", r"firmanız", r"\byine\b", r"\bhep (böyle|aynı)",
             r"her seferinde", r"bir türlü", r"rezalet", r"saçmalık", r"(nasıl|ne biçim) (bir )?(hizmet|şirket)"]
BLAME_SELF = [r"benim hatam", r"ben yanlış", r"yanlışlıkla ben", r"ben unuttum", r"bilmeden"]
UNCERTAIN = [r"ne zaman", r"\bneden\b", r"\bniye\b", r"nasıl olacak", r"belli değil", r"bilmiyorum", r"emin değil",
             r"anlamadım", r"\bne demek\b", r"nereden çıktı", r"neyin nesi", r"ne olacak"]
LOW_CONTROL = [r"ne yapacağımı bilmiyorum", r"elimden (bir şey|hiçbir şey) gelmiyor", r"çaresiz", r"mecbur",
               r"bekliyorum", r"bekleyip duruyorum", r"iş(ler)?im durdu", r"kaybediyorum", r"yapamıyorum", r"deliye döndüm"]
UNFAIR = [r"haksızlık", r"kullanmadım", r"hak etmiyorum", r"neden (ben )?ödeyeyim", r"hiç (almadım|istemedim)",
          r"(ücret|para|fatura|paket)\w*[^.!?]{0,30}(neden|niye|haksız|kullanmadı)", r"kandır", r"\bhile\b"]
DEMAND = [r"\bhemen\b", r"\bderhal\b", r"istiyorum", r"\b(yapın|halledin|düzeltin|gönderin|bağlayın)\b",
          r"\bşimdi\b", r"bekleyemem", r"kabul etmiyorum", r"\bmutlaka\b"]
RESIGNED = [r"(boş ?ver|neyse|ne fark eder|zaten|artık bir şey beklemiyorum|umudum kalmadı|bıktım|yoruldum)"]

# Değerlendirme -> önerilen yaklaşım (bandit kollarıyla aynı adlar: catalog.STRATEGIES)
_ADVICE = {
    "suc": ("cozum_odakli", "Suç kuruma yükleniyor: savunmaya geçmeden sorumluluğu üstlen, hemen somut adım at."),
    "belirsizlik": ("teknik_aciklama", "Belirsizlik yüksek: ne olacağını ve ne zaman olacağını net söyle."),
    "kontrol": ("cozum_odakli", "Kontrol kaybı var: müşteriye somut bir çözüm ve sonraki adımı ver."),
    "haksizlik": ("telafi_teklifi", "Haksızlık algısı var: hatayı kabul et, telafi sun."),
    "kuskunluk": ("empati", "Küskünlük (sessiz churn riski): önce dinlediğini ve önemsediğini göster."),
}


def _score(t: str, pats: list[str], per: float = 0.34) -> tuple[float, list[str]]:
    hits = [p for p in pats if re.search(p, t)]
    return min(1.0, per * len(hits)), hits


def assess(text: str, valence: float, arousal: float, acoustic: dict | None = None) -> dict:
    t = _low(text)
    blame_org, h1 = _score(t, BLAME_ORG)
    blame_self, _ = _score(t, BLAME_SELF, 0.5)
    unc, h2 = _score(t, UNCERTAIN, 0.4)
    unc = min(1.0, unc + 0.1 * t.count("?"))
    low_ctrl, h3 = _score(t, LOW_CONTROL, 0.45)
    unfair, h4 = _score(t, UNFAIR, 0.45)
    demand, h5 = _score(t, DEMAND, 0.3)
    resigned, h6 = _score(t, RESIGNED, 0.5)

    if valence > 0.1:          # olumlu konuşmada suç/haksızlık kalıpları ('sizin sayenizde') anlam taşımaz
        blame_org *= 0.3; unfair *= 0.3
    # Baskınlık (−1..+1): talep ve sertlik artırır; çaresizlik, belirsizlik ve vazgeçmişlik azaltır; ses yüksekliği katkı
    dom = 0.5 * demand + 0.25 * blame_org - 0.45 * low_ctrl - 0.25 * unc - 0.4 * resigned
    e = (acoustic or {}).get("enerji_db")
    if e is not None:
        dom += 0.15 * max(-1.0, min(1.0, (e + 19) / 6))
    dom = max(-1.0, min(1.0, dom))

    suc = "kurum" if blame_org >= 0.34 and blame_org > blame_self else ("kendisi" if blame_self > 0 else "durum")
    if valence >= 0.15:
        kat = "memnuniyet" if valence >= 0.5 else "rahatlama"
    elif resigned >= 0.5 or (valence < -0.2 and arousal < 0.45 and dom < -0.1):
        kat = "küskünlük"
    elif valence < -0.35 and arousal >= 0.55 and (suc == "kurum" or dom > 0.2):
        kat = "öfke"
    elif valence < -0.1 and unc >= 0.4 and dom <= 0.1:
        kat = "kaygı"
    elif unc >= 0.5 and valence >= -0.25:
        kat = "kafa karışıklığı"
    elif valence < -0.15:
        kat = "hayal kırıklığı"
    else:
        kat = "nötr"

    # En baskın olumsuz değerlendirme -> öneri
    cand = {"suc": blame_org if suc == "kurum" else 0.0, "belirsizlik": unc, "kontrol": low_ctrl, "haksizlik": unfair}
    if kat == "küskünlük":
        key = "kuskunluk"
    else:
        key = max(cand, key=cand.get) if max(cand.values()) >= 0.34 and valence < 0.15 else None
    oneri = _ADVICE.get(key) if key else None
    gerekce = []
    if suc == "kurum":
        gerekce.append("suçu kuruma yüklüyor")
    if unc >= 0.4:
        gerekce.append("belirsizlik yüksek")
    if low_ctrl >= 0.45:
        gerekce.append("kontrol kaybı/çaresizlik")
    if unfair >= 0.45:
        gerekce.append("haksızlık algısı")
    if demand >= 0.6:
        gerekce.append("talepkâr")
    if resigned >= 0.5:
        gerekce.append("vazgeçmişlik")
    return {
        "kategori": kat, "baskinlik": round(dom, 2), "suc_yukleme": suc,
        "belirsizlik": round(unc, 2), "kontrol_kaybi": round(low_ctrl, 2), "haksizlik": round(unfair, 2),
        "talep": round(demand, 2), "vazgecmislik": round(resigned, 2),
        "gerekce": ", ".join(gerekce) or "belirgin değerlendirme yok",
        "oneri_strateji": oneri[0] if oneri else None, "oneri": oneri[1] if oneri else None,
    }


# Ses kapısı ölü bölgesi: ince ayarlı model sakin seste ara sıra 0,15-0,25 gibi düşük olasılıklar verebiliyor.
# Bunun altındaki gürültü öfkeyi şişirmez; üstü (p - eşik) / (1 - eşik) ile yumuşakça kapıyı açar.
OFKE_SES_ESIK = float(os.getenv("OFKE_SES_ESIK", "0.25"))
OFKE_ADLARI = ["sakin", "huzursuz", "kızgın", "çok kızgın", "öfke patlaması"]
# Öfkeye özgü söz kalıpları: genel olumlu/olumsuz modeli bunları kaçırıyor ("İki gündür mü?! Ne yapıyorsunuz siz?!" -> −0,02)
ANGER_CUES = [
    r"\?!|!\?", r"ne yap(ıyor|acak)sınız siz", r"\bne biçim\b", r"rezalet", r"saçmal", r"saçma sapan", r"\bhile",
    r"soygun", r"kabul edilemez", r"\byeter\b", r"bıktım", r"usandım", r"dalga mı geç", r"insaf",
    r"utan(ın|mıyor|maz)", r"terbiyesiz", r"\bhalt\b", r"lanet", r"ne demek bu", r"bu ne demek", r"ciddi misiniz",
    r"şaka mı", r"(üçüncü|kaçıncı|bilmem kaçıncı) kez", r"her seferinde", r"her arad[ıi][ğg][ıi]mda",
    r"(saat|gün|hafta)(tir|tır|dir|dır)\s+bekl", r"h[aâ]l[aâ] aynı", r"bir türlü",
    r"\bne hakla\b", r"\bsen kimsin\b", r"\bskandal\b", r"\bsahtekar", r"\bdolandırıc", r"yalan söyl",
    r"\byuh\b", r"\bayıp ya\b", r"\bberbat\b", r"\bküstah", r"\bhaksızlık\b", r"\bsinirlen", r"\böfkel",
]
# Yüksek yoğunluklu öfke / hakaret / patlama kalıpları (günlük Türkçe konuşmada BERT duygu modelinin kaçırdığı)
STRONG_ANGER_CUES = [
    r"yazıklar olsun", r"allah kahretsin", r"allah belan", r"allah belasını", r"kafayı yi", r"delirece[ğg]",
    r"çıldır", r"\bdefol", r"kapa çene", r"çeneni kapa", r"kes sesini", r"geri\s*zekal", r"şerefsiz",
    r"\baptal\b", r"\bsalak\b", r"\bmanyak\b", r"\bahmak\b", r"vicdansız", r"namussuz", r"haysiyetsiz",
    r"\balçak\b", r"siktir", r"amına", r"orospu", r"gebert",
]


def anger_score(an: dict) -> dict:
    """Müşterinin öfke düzeyi, 0 (sakin) … 4 (öfke patlaması), sürekli değer.

    Çok kanallı birleştirme:
    * Metin: BERT olumsuzluğu + değerlendirme (talep, kuruma suç yükleme, ayrılma tehdidi) + genel Türkçe öfke ipuçları.
    * Ses (emotion2vec+): ölü bölge (OFKE_SES_ESIK) üzeri kızgınlık olasılığı + akustik uyarılma (enerji/perde/hız).
    * İki kanal birlikte yükseldiğinde 3–4 bandına açılır; yalnızca ses tetiklendiğinde (düz ders/heyecanlı konuşma gibi
      yanlış alarmlara karşı) akustik uyarılma ve temkinli ağırlık uygulanır.
    """
    t = an.get("transkript", "") or ""
    ps = an.get("psikoloji") or {}
    la = an.get("lokal_ayrinti") or {}
    v_text = la.get("valens_metin", an.get("valens", 0.0))
    neg = max(0.0, min(1.0, -float(v_text)))
    churn = bool((la.get("kelime_ipuclari") or {}).get("churn_ifadeleri")) or an.get("churn_riski", 0) >= 0.85
    tl = _low(t)
    hits = sum(1 for p in ANGER_CUES if re.search(p, tl))
    strong_hits = sum(1 for p in STRONG_ANGER_CUES if re.search(p, tl))
    cue = min(1.0, 0.35 * ps.get("talep", 0) + (0.35 if ps.get("suc_yukleme") == "kurum" else 0.0)
              + 0.12 * min(2, t.count("!")) + 0.25 * hits + 0.42 * strong_hits + (0.45 if churn else 0.0))
    # Olumsuzluğun tek başına payı sınırlı: "anlamadım" gibi kafa karışıklığı öfke sayılmasın.
    # 8 sınıflı Türkçe duygu modeli (BERTurk) mevcutsa doğrudan öfke/tiksinti olasılığını kullanır.
    tx_emo = la.get("metin_duygu_modeli") or {}
    if tx_emo and "ofke_olasilik" in tx_emo:
        p_ta_raw = max(0.0, min(1.0, float(tx_emo.get("ofke_olasilik", 0.0))))
        p_ta = 0.0 if p_ta_raw <= 0.15 else (p_ta_raw - 0.15) / 0.85
        text_model_part = 0.72 * p_ta + 0.28 * neg
        text01 = max(0.0, min(1.0, max(0.55 * text_model_part + 0.55 * cue, 0.82 * cue, 0.78 * p_ta)))
    else:
        text01 = max(0.0, min(1.0, max(0.35 * neg + 0.60 * cue, 0.82 * cue)))
    # Opsiyonel TÜBİTAK BİLGE anlamsal vektör ve/veya seçili LLM deyim/kinaye yargıcı
    bilge_sem = la.get("bilge_anlamsal") or {}
    if bilge_sem and "ofke_olasilik" in bilge_sem:
        p_b = max(0.0, min(1.0, float(bilge_sem.get("ofke_olasilik", 0.0))))
        if p_b >= 0.35:
            text01 = max(text01, 0.88 * p_b)
    llm_sem = la.get("llm_anlama") or {}
    has_idiom_anger = False
    if llm_sem and not llm_sem.get("hata") and "ofke_skoru" in llm_sem:
        p_l = max(0.0, min(1.0, float(llm_sem.get("ofke_skoru", 0.0)) / 4.0))
        has_idiom_anger = bool(llm_sem.get("deyim_veya_kinaye")) and p_l >= 0.40
        if p_l >= 0.35:
            text01 = max(text01, 0.92 * p_l)
        elif p_l <= 0.15 and text01 <= 0.35:
            text01 = min(text01, 0.5 * (text01 + p_l))
    probs = (la.get("ses_modeli") or {}).get("olasiliklar") or {}
    audio01 = None
    text_lvl = 4.0 * text01
    level = text_lvl
    if probs and "angry" in probs:
        p = max(0.0, min(1.0, probs.get("angry", 0.0) + 0.5 * probs.get("disgusted", 0.0)))
        audio01 = p
        esik = max(0.0, min(0.9, OFKE_SES_ESIK))
        p_eff = 0.0 if p <= esik else (p - esik) / (1.0 - esik)
        ac_raw = (an.get("akustik") or {}).get("akustik_uyarilma")
        ac_ar = 0.55 if ac_raw is None else max(0.0, min(1.0, float(ac_raw)))
        audio_lvl = 4.0 * p_eff * (0.62 + 0.38 * ac_ar)
        if p_eff > 0.15 and text_lvl >= 0.75:
            # İki kanal da öfke görüyor: 2–4 bandında birbirini destekle
            level = max(text_lvl, audio_lvl) + 0.35 * min(text_lvl, audio_lvl)
        elif p_eff > 0.0:
            # Yalnızca ses kanalı yüksek (metin nötr): yanlış alarmlara karşı temkinli ölçekle
            level = max(text_lvl, 0.68 * audio_lvl + 0.32 * text_lvl)
        else:
            # Ses sakin: metin öfkesini koru (deyim/kinaye tespit edildiyse %95, standartta %88)
            level = (0.95 if has_idiom_anger else 0.88) * text_lvl
    level = round(min(4.0, max(0.0, level)), 2)
    return {"duzey": level, "ad": OFKE_ADLARI[min(4, int(level + 0.5))], "kizgin": level >= 1.5,
            "ses": None if audio01 is None else round(4 * audio01, 2), "metin": round(text_lvl, 2)}


def true_anger(mood: float) -> float:
    """Simülasyonun gizli ruh halinin öfke karşılığı (rapordaki "gerçek" çizgi): ruh hali −1 → 4, 0 ve üstü → 0."""
    return round(4 * max(0.0, min(1.0, -mood)), 2)
