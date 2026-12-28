"""Bir görüşmenin yönetimi: simüle müşteri ajanı <-> öğrenen çağrı merkezi ajanı.

Tur sırası:  müşteri açılış -> [asistan -> müşteri] x N

  Asistan turu: müşterinin son konuşmasını DİNLER (ses -> duygu analizi), önceki hamlesinin
  ödülünü hesaplar ve öğrenir, sonra yeni strateji+ton seçip cevap verir ve gerekirse araç çalıştırır.
  Müşteri turu: ruh hali asistanın hamlesine göre değişir (gizli tercihler), sonra bunu
  sözleriyle ve ses tonuyla ifade eder.
"""
from __future__ import annotations

import os
import random
import re
import uuid
from typing import Literal

import numpy as np
from pydantic import BaseModel, Field

from . import config, emotion, llm, psych, tr_check
from .catalog import ISSUES, PERSONAS, STRATEGIES, TONES, TOOLS, mood_delivery, mood_label, mood_speech
from .learner import REWARD_CLIP, CallLearner, GlobalModel

PROGRESS_WEIGHT = 0.15
# Ödül türü (toplantı kararı: hedef öfkeyi azaltmak). "ofke": müşteri kızgınken ödül = (önceki öfke − yeni öfke) × 0,25
# + çözüm bonusu (bir öfke düzeyi düşüş +0,25); iki tur da sakinse (öfke < 0,5) öfke sinyal vermez, valens artışı kullanılır.
# Hızlı eğitimde (3 tohum × 120 görüşme): yalnızca öfke %87,8, öfke + sakinken valens %92,2, valens %92,8, rastgele %38,9 kaldı.
# "valens": eski ödül (valens artışı).
REWARD_MODE = os.getenv("ODUL", "ofke").strip().lower()
ANGER_REWARD_SCALE = 0.25
# Prompt enjeksiyonu: her müşteri dönüşünden sonra asistanın talimatına eklenen durum bloğu.
# yok | ofke (düzey + eğilim) | neden (+ değerlendirme) | tam (+ önerilen yaklaşım). Deneyle karşılaştırılacak.
INJECTION = os.getenv("ENJEKSIYON", "neden").strip().lower()
RESOLVE_MOOD_BONUS = 0.15
STAY_THRESHOLD = 0.3
TOOL_NAMES = tuple(TOOLS)


class AgentReply(BaseModel):
    # Sıra bilinçli: önce düşün, sonra işlem kararı ver, en son konuş (küçük modellerde tutarlılığı artırıyor)
    ic_ses: str = Field(description="Kısa iç ses: müşteri hakkında ne düşünüyorsun, neden bu şekilde cevap veriyorsun (1 cümle)")
    araclar: list[Literal[TOOL_NAMES]] = Field(default_factory=list, description="Bu turda çalıştırılacak araçlar (0-2)")
    cevap: str = Field(description="Müşteriye söyleyeceğin Türkçe cevap (en fazla 3 kısa cümle)")


class LocalAgentReply(BaseModel):
    """Lokal (küçük) model için kısaltılmış şema. CPU'da üretim saniyede ~6-7 token: 'iç ses' alanı üretilen tokenlerin
    ~%30'unu alıyordu, bu yüzden lokal modda iç ses modele yazdırılmaz (stratejiden kısa bir not oluşturulur)."""
    araclar: list[Literal[TOOL_NAMES]] = Field(default_factory=list, max_length=2, description="Çalıştırılacak araçlar (0-2)")
    cevap: str = Field(max_length=340, description="Müşteriye söyleyeceğin doğal, akıcı Türkçe cevap (2-3 kısa cümle)")


class LocalAgentStreamReply(BaseModel):
    """Cümle cümle seslendirme için: cevap ÖNCE gelir ki ilk cümle araç listesini beklemeden seslendirilebilsin."""
    cevap: str = Field(max_length=340, description="Müşteriye söyleyeceğin doğal, akıcı Türkçe cevap (2-3 kısa cümle)")
    araclar: list[Literal[TOOL_NAMES]] = Field(default_factory=list, max_length=2, description="Çalıştırılacak araçlar (0-2)")


class LocalCustomerReply(BaseModel):
    konusma: str = Field(max_length=200, description="Müşterinin söyleyeceği 1-2 kısa Türkçe cümle")


class CustomerReply(BaseModel):
    konusma: str = Field(description="Müşterinin telefonda söyleyeceği Türkçe cümleler (1-3 cümle)")


# ---------------------------------------------------------------- demo (mock) metinleri
MOCK_CUSTOMER = {
    "internet_kesintisi": [
        "İki gündür internetim yok! Dükkânda POS çalışmıyor, müşteri kaçırıyorum. Bu nasıl iş?",
        "Hâlâ internet yok, ne zaman düzelecek bunu bilmek istiyorum.",
        "Tamam, kaydı açtınız ama gerçekten bugün gelecekler mi?",
    ],
    "hiz_sorunu": [
        "Akşamları internet hızı yerlere düşüyor, toplantılarım kopuyor. Ödediğim hızın yarısını bile alamıyorum.",
        "Hız hâlâ düşük. Gerçek sorun ne, onu söyleyin bana.",
        "Peki bu ayar kalıcı mı, yarın akşam yine düşmeyecek değil mi?",
    ],
    "fatura_itirazi": [
        "Bu ayki faturam neden bu kadar yüksek geldi? Kullanmadığım bir ücret yansıtılmış.",
        "Faturadaki o ücretin ne olduğunu hâlâ anlamadım.",
        "İade yapılacaksa ne zaman yansıyacak?",
    ],
    "nakil": [
        "Bir de taşınıyorum, hattımı yeni adrese aldırmam lazım. Bu iş ne kadar sürer?",
        "Nakil işlemini başlatabilir misiniz, vaktim çok kısıtlı.",
        "Yeni adreste hat ne zaman aktif olur?",
    ],
}
MOCK_CHURN = "Yeter artık! Hattımı iptal ettirip başka operatöre geçeceğim."
MOCK_STAY = "Tamam, teşekkür ederim, ilginiz için sağ olun. İyi günler."
MOCK_AGENT = {
    "empati": "Yaşadığınız durum için gerçekten çok üzgünüm, ne kadar zor olduğunu anlıyorum. Hemen ilgileniyorum.",
    "cozum_odakli": "Hemen işlemi başlatıyorum, kaydınız şu an oluşturuldu ve size net bir süre veriyorum.",
    "teknik_aciklama": "Kontrol ettim, sorun bölgenizdeki santral portundan kaynaklanıyor. Şimdi adım adım düzeltiyoruz.",
    "telafi_teklifi": "Yaşadığınız mağduriyet için hesabınıza telafi kampanyası tanımlıyorum.",
    "dinle_sor": "Anlıyorum. Sorunu tam netleştirmek için sorayım: ne zamandan beri bu şekilde?",
}
# Demo modunda asistanın bir turda sorunu çözme olasılığı (stratejiye göre)
MOCK_RESOLVE_P = {"cozum_odakli": 0.55, "teknik_aciklama": 0.5, "dinle_sor": 0.4, "empati": 0.35, "telafi_teklifi": 0.3}


# ---------------------------------------------------------------- küçük model korumaları
AGENT_PHRASES = ["size nasıl yardımcı", "yardımcı olabilirim", "yardımcı olmak istiyorum", "yardımcı olabilecek",
                 "kaydı açacağım", "kaydınızı açıyorum", "randevu oluşturacağım", "iade ediyorum", "değerli müşterimiz",
                 "müşterilerimiz", "temsilciniz", "size en uygun çözüm"]
TOOL_HINTS = {  # lokal modda model aracı çağırmayı unutup "açıyorum" derse, cevaptan işlemi çıkar
    # Desenler Türkçe karaktersiz yazılır; metin de karaktersizleştirilip aranır ("ariza" = "arıza")
    "ariza_kaydi_ac": r"ariza (kayd|bildirim)|saha ekib|(4|dort) saat",
    "teknisyen_randevusu": r"teknisyen|randevu",
    "fatura_incele_iade": r"\biade|(fatura|ucret|paket|tutar)\w*[^.!?]{0,40}(sil|kaldir|duzelt|incele|iptal|geri|kontrol)",
    "nakil_islemi": r"nakil|nakl|tasima islem|yeni adres",
    "hat_optimizasyonu": r"hat test|optimiz|port\w* (ayar|yenile|sifirla)",
    "kampanya_tanimla": r"kampanya|indirim|hediye|ek internet|\d+ ?gb\b",   # "telafi etmek adına" tek başına kampanya değil
}
# Yapılan işlem müşteriye söylenmiş mi? (TOOL_HINTS'ten daha sıkı: "inceleme başlattık" iadeyi söylemiş sayılmaz)
TOOL_SAID = {
    "ariza_kaydi_ac": r"ariza|saha ekib|(4|dort) saat",
    "teknisyen_randevusu": r"teknisyen|randevu",
    "fatura_incele_iade": r"\biade|geri (yansit|odeme|yatir)|duzelt",
    "nakil_islemi": r"nakil|nakl|tasima|yeni adres",
    "hat_optimizasyonu": r"hat test|optimiz|port|profil",
    "kampanya_tanimla": r"kampanya|indirim|\d+ ?gb\b|ek internet",
}
# İşlem yapıldı ama cevapta geçmiyorsa müşteriye söylenecek cümle (yapılan her şey müşteriye açıkça bildirilir)
TOOL_ANNOUNCE = {
    "ariza_kaydi_ac": "Arıza kaydınızı açtım; saha ekibimiz 4 saat içinde müdahale edecek.",
    "teknisyen_randevusu": "Adresinize bugün 16:00 ile 18:00 arası için teknisyen randevusu oluşturdum.",
    "fatura_incele_iade": "Faturanızdaki hatalı 240 TL bir sonraki faturanıza iade olarak yansıtılacak.",
    "nakil_islemi": "Nakil talebinizi oluşturdum; hattınız yeni adreste 2 iş günü içinde aktif olacak.",
    "hat_optimizasyonu": "Hattınızı uzaktan test edip port profilinizi 100 Mbps'e yeniden ayarladım.",
    "kampanya_tanimla": "Yaşadığınız mağduriyet için hesabınıza bir ay %30 indirim ve 50 GB ek internet tanımladım.",
}
FAREWELL = re.compile(r"iyi g[uü]nler|iyi ak[sş]amlar|te[sş]ekk[uü]r|sa[gğ] ?ol|h[oö][sş][cç]a kal|g[oö]r[uü][sş][uü]r[uü]z|kolay gelsin|iptal", re.I)


def closing_line(name: str, outcome: str) -> str:
    """Müşteri vedalaşınca asistanın resmi kapanışı (görüşme yarıda kesilmiş gibi bitmesin)."""
    clean_name = re.sub(r"\s*\([^)]*\)", "", name or "").strip() or "efendim"
    if outcome == "ayrildi":
        return (f"Yaşadığınız aksaklıklar için tekrar kusura bakmayın {clean_name}. Talebinizi ilgili birime iletiyorum, "
                "iyi günler dilerim.")
    return (f"Rica ederim {clean_name}, işlemlerinizin tamamı hesabınıza işlendi. Başka bir konuda desteğe ihtiyacınız "
            "olursa her zaman buradayız, iyi günler dilerim.")
_ASCII = str.maketrans("ıİşŞğĞüÜöÖçÇâÂ", "iissgguuoocc" + "aa")


def ascii_tr(s: str) -> str:
    return (s or "").translate(_ASCII).lower()


# Lokal (CPU) modda prompt boyu doğrudan bekleme süresi: kullanıcının makinesinde prompt saniyede ~70-100 token
# işleniyor ve Ollama, Gemma 3'te konuşma geçmişini önbellekten güvenilir şekilde kullanamadı (her turda baştan
# işledi, 1100+ token = 16 sn). Bu yüzden lokal modda kısa sistem promptu + son N mesaj + tek satırlık durum özeti.
LOCAL_HISTORY = int(os.getenv("LOKAL_GECMIS", "4"))
LOCAL_AGENT_SYSTEM = (
    "Sen Deniz, bir telekom şirketinin deneyimli ve anlayışlı müşteri temsilcisisin. Telefonda gerçek bir insan gibi "
    "sıcak, doğal ve akıcı konuşma Türkçesi kullan; 'uygulanmıştır', 'edilecektir', 'kaydedilmiştir' gibi soğuk bürokratik "
    "kalıplar yerine 'hemen hallettim', 'ekibimiz ilgileniyor', 'bir sonraki faturanıza yansıyacak' gibi doğal ifadeler seç. "
    "Saygılı kal ('siz' diye hitap et; 'canım', 'abi', 'kardeşim', 'hocam' yok). Müşterinin son cümlesindeki her soruya ve "
    "siteme doğrudan yanıt ver; önceki turlarda söylediğin cümleleri, açtığın kayıtları ya da tanımladığın kampanyayı ASLA "
    "tekrar tekrar söyleme. Bilmediğin bir fatura sebebini uydurma ama hat kesintisinde bölgedeki santral/hat arızasına "
    "ekibin baktığını belirtebilirsin. Yalnızca müşterinin dile getirdiği sorun için araç çağır, aynı aracı iki kez çağırma, "
    "araç adlarını müşteriye söyleme. Kurallar (dışında saat/süre/tutar uydurma): ariza_kaydi_ac: saha ekibi en geç 4 saat "
    "içinde gelir. teknisyen_randevusu: bugün 16:00-18:00 arası. hat_optimizasyonu: uzaktan, hız 100 Mbps. fatura_incele_iade: "
    "hatalı 240 TL bir sonraki faturaya iade. nakil_islemi: 2 iş gününde aktif. kampanya_tanimla: 1 ay %30 indirim ve 50 GB. "
    "Para hesaba yatırılamaz, fatura iptal edilemez.")

# Asistanın uydurma söz vermemesi için işlemlerin gerçek sonuçları (TOOLS içindeki sonuç metinleriyle tutarlı)
COMPANY_FACTS = ("Arıza kaydı açılınca saha ekibi 4 saat içinde müdahale eder. Teknisyen randevusu bugün 16:00-18:00 "
                 "arasıdır. Hat iyileştirmesi uzaktan yapılır ve hız 100 Mbps profiline ayarlanır. Fatura incelemesinde "
                 "hatalı 240 TL bir sonraki faturaya iade olarak yansır. Nakil talebinde yeni adreste hat 2 iş günü "
                 "içinde aktif olur. Telafi kampanyası 1 ay %30 indirim ve 50 GB ek internettir.")
def promise_violations(text: str, context: str = "") -> list[str]:
    """Şirket kurallarında olmayan süre/saat sözlerini bulur ('yarım saat içinde', 'yarın sabah', '10:00').
    context: önceki cümle(ler); "Saha ekibi yönlendiriyorum. 4 saat içinde gelirler." gibi konunun bir önceki cümlede
    geçtiği durumlarda izinli süre doğru tanınsın (cümle cümle seslendirmede tek cümle denetleniyordu)."""
    t = ascii_tr(text)
    tc = ascii_tr(context + " " + text)
    # İzinli süreler yalnızca kendi konusunda: 4 saat = arıza/saha ekibi, 2 iş günü = nakil (fatura için "2 iş günü" uydurma)
    allowed = set()
    if re.search(r"ariza|saha|ekip|ekib|teknik|muhendis|kesinti", tc):
        allowed |= {"4 saat", "dort saat"}
    if re.search(r"nakil|nakl|tasin|adres", tc):
        allowed |= {"2 is gunu", "iki is gunu"}
    # ekli biçimler de yakalanır ("iki günde", "4 saatte"); izin denetimi kök biçimle yapılır
    found = [m.group(0) for m in re.finditer(
        r"\b(\d+|yarim|bir|iki|uc|dort|bes|on|yirmi|otuz|kirk|kirk bes)\s*(dakika|saat|is gunu|gun|hafta)\w*", t)
        if f"{m.group(1)} {m.group(2)}" not in allowed and not re.match(r"bir dakika(niz|cik|$)", m.group(0))]
    found += [m.group(0) for m in re.finditer(r"\b(\d{1,2})[:.](\d{2})(?!\d)", t)
              if not (m.group(1) in ("16", "18") and m.group(2) == "00" and re.search(r"randevu|teknisyen", tc))]
    if re.search(r"\byarin\b", t):
        found.append("yarın")
    # iade yalnızca bir sonraki faturaya yansır; "hesabınıza aktarılacak/yatırılacak" uydurma söz
    m = re.search(r"hesab\w*\s+(aktar|yatir|gec|gonder)\w*", t)
    if m:
        found.append(m.group(0))
    return found


RULE_SENTENCE = {   # kural dışı süre sözü atılınca yerine söylenecek doğru süre (cevap "Bu süre zarfında…" diye askıda kalmasın)
    "teknisyen_randevusu": "Teknisyen randevunuz bugün 16:00 ile 18:00 arasındadır.",
    "ariza_kaydi_ac": "Saha ekibimiz en geç 4 saat içinde müdahale edecek; daha kısa bir süre için söz veremiyorum.",
    "nakil_islemi": "Hattınız yeni adreste 2 iş günü içinde aktif olacak.",
}


TOOL_SPOKEN = {"ariza_kaydi_ac": "arıza kaydı", "teknisyen_randevusu": "teknisyen randevusu",
               "hat_optimizasyonu": "hat iyileştirmesi", "fatura_incele_iade": "fatura incelemesi",
               "nakil_islemi": "nakil işlemi", "kampanya_tanimla": "telafi kampanyası"}


# Küçük modeller Türkçe hecelerin yerine okunuşu aynı Kiril harflerini koyabiliyor ("Haklıсыз" = "Haklısız")
_CYRILLIC = str.maketrans({**dict(zip("абвгдежзийклмнопрстуфхцчшыэюяі", "abvgdejziyklmnoprstufhcçşıeüai")),
                           **dict(zip("АБВГДЕЖЗИЙКЛМНОПРСТУФХЦЧШЫЭЮЯІ", "ABVGDEJZİYKLMNOPRSTUFHCÇŞIEÜAI"))})


def clean_utterance(text: str, max_sentences: int = 3, max_chars: int = 420) -> str:
    """Model çıktısını telefon konuşmasına uygun hale getirir: '#1,' gibi kalıntılar, satır sonları, aşırı uzunluk,
    müşteriye okunan araç adları ('fatura_incele_iade aracını kullanacağım')."""
    t = re.sub(r"^\s*#\d+\s*[,.:-]?\s*", "", text or "")
    # JSON/kod sızıntısı: model metni erken kapatıp '”} ```json {' gibi artıklarla devam edebiliyor; ilk artıkta kes
    m = re.search(r"[”\"']\s*\}|```|\n\s*[{}]|\}\s*$", t)
    if m:
        t = t[:m.start()]
    for k, v in TOOL_SPOKEN.items():
        t = re.sub(rf"`?{k}`?(\s+aracını)?", v, t)
    t = re.sub(r"\[[^\]]{1,25}\]|\{[^}]{1,25}\}", "", t)          # "[adres]", "{mesaj}" gibi şablon kalıntıları
    t = re.sub(r"\((?:işlem sonucu|islem sonucu|not|sistem)[^)]*(\)|$)", "", t, flags=re.I)
    t = re.sub(r"[(\[{][^)\]}]{0,40}$", "", t)                       # sonda kapanmamış parantez kalıntısı  # geçmişteki notları okumasın
    t = t.translate(_CYRILLIC)                                       # "Haklıсыз" gibi karışan Kiril harfleri
    t = re.sub(r"\byox\b", "yok", t)                                # Azerice karışması
    t = re.sub(r"(^|\s)lan\b[,!]?\s*", r"\1", t, flags=re.I).strip()   # argo (cümle başında da)
    t = t[:1].upper() + t[1:] if t else t
    t = re.sub(r"[\u3000-\u9fff\uac00-\ud7af\u0600-\u06ff]+", "", t)  # araya karışan Çince/Korece/Arapça karakterler
    t = re.sub(r"[”\"'}{\]\[]{2,}", "", t)                          # '”}”}”}' gibi JSON kalıntıları
    t = re.sub(r"[”“\"]", "", t.strip())                              # telefonda tırnak okunmaz; kalıntıları at
    t = re.sub(r"\s+([,.!?])", r"\1", t)
    t = re.sub(r"\s+", " ", t).strip().strip('"').strip()
    sents = re.split(r"(?<=[.!?…])\s+", t)
    out = []
    for s_ in sents:   # aynı cümleyi tekrar etme
        if s_ and s_ not in out:
            out.append(s_)
    out = out[:max_sentences]
    if len(out) > 1 and not re.search(r"[.!?…]$", out[-1]):   # uzunluk sınırında yarıda kesilmiş son cümle
        out = out[:-1]
    t = " ".join(out)
    return t[:max_chars].rsplit(" ", 1)[0] + "…" if len(t) > max_chars else t


# Asistan her zaman resmi kalır (kullanıcı raporu: "Canım, bu durumun sizi..."). Model yine de yazarsa hitap silinir.
INFORMAL = re.compile(r"(^|[\s,.!?])(canım|canim|kardeşim|kardesim|abi|abla|abicim|hocam|dostum|hayatım|tatlım|"
                      r"güzelim|kuzum|birader|reis|kanka|yavrum|cicim)(?=[\s,.!?]|$)([,!]?)", re.I)


def formalize(text: str) -> str:
    t = INFORMAL.sub(lambda m: m.group(1) + (m.group(3) if m.group(1).strip() == "" else ""), text or "")
    t = re.sub(r"\s+([,.!?])", r"\1", re.sub(r"\s{2,}", " ", t))
    t = re.sub(r",([.!?])", r"\1", t).strip(" ,")
    return t[:1].upper() + t[1:] if t else t


def drop_bad_turkish(text: str) -> tuple[str, list[str]]:
    """Türkçede olmayan kelime biçimi içeren cümleleri çıkarır (başka cümle kalıyorsa). Döner: (metin, bozuk kelimeler)."""
    sents = re.split(r"(?<=[.!?…])\s+", text.strip())
    bad_all, keep = [], []
    for x in sents:
        b = tr_check.bad_words(x)
        bad_all += b
        if not b:
            keep.append(x)
    if bad_all and keep:
        print(f"[koruma] bozuk Türkçe, cümle çıkarıldı: {bad_all}", flush=True)
        return " ".join(keep), bad_all
    return text, bad_all


def _psych_hint(an: dict, end: str, trend: float = 0.0) -> str:
    """Prompt enjeksiyonu: her müşteri dönüşünden sonra talimata eklenen durum bloğu (ENJEKSIYON ayarı).
    Strateji seçimini bandit yapar; bu blok yalnızca seçilen strateji içinde nasıl konuşacağını şekillendirir."""
    if INJECTION == "yok":
        return ""
    ps = an.get("psikoloji") or {}
    o = an.get("ofke_detay") or {}
    lvl = float(an.get("ofke", 0.0))
    yon = "yükseliyor" if trend >= 0.5 else "düşüyor" if trend <= -0.5 else "aynı"
    out = f" Müşterinin öfkesi: {lvl:.1f}".replace(".", ",") + f"/4 ({o.get('ad', '')}), {yon}."
    if lvl >= 2.5:
        out += " Önce öfkeyi yatıştır: kısa cümle, savunmaya geçme, somut adım."
    if INJECTION in ("neden", "tam") and ps.get("gerekce") and ps["gerekce"] != "belirgin değerlendirme yok":
        out += f" Nedeni: {ps['gerekce']}."
    if INJECTION == "tam" and ps.get("oneri"):
        out += f" {ps['oneri']}"
    return out + end


def partial_json_string(buf: str, key: str) -> tuple[str, bool]:
    """Akış hâlindeki JSON'da `key` alanının o ana kadarki metnini çözer: '{"araclar":[],"cevap":"Merhaba, hemen'
    -> ('Merhaba, hemen', False). İkinci değer alanın kapanıp kapanmadığı."""
    m = re.search(r'"%s"\s*:\s*"' % re.escape(key), buf)
    if not m:
        return "", False
    out, i = [], m.end()
    esc = {"n": "\n", "t": " ", "r": "", '"': '"', "\\": "\\", "/": "/"}
    while i < len(buf):
        c = buf[i]
        if c == "\\":
            if i + 1 >= len(buf):
                break
            nxt = buf[i + 1]
            if nxt == "u":
                if i + 6 > len(buf):
                    break
                try:
                    out.append(chr(int(buf[i + 2:i + 6], 16)))
                except ValueError:
                    pass
                i += 6
                continue
            out.append(esc.get(nxt, nxt))
            i += 2
            continue
        if c == '"':
            return "".join(out), True
        out.append(c)
        i += 1
    return "".join(out), False


def _similar(a: str, b: str) -> float:
    from difflib import SequenceMatcher
    return SequenceMatcher(None, (a or "").lower(), (b or "").lower()).ratio()


class Call:
    def __init__(self, persona_id: str, global_model: GlobalModel, audio: bool = True,
                 mode: str | None = None, seed: int | None = None, policy: str = "ogrenen",
                 save_report: bool = True):
        self.policy = policy
        self.save_report = save_report
        self.events: list[dict] = []          # ayrıntılı rapor için tur tur kayıt (core/report.py)
        self.started_at = __import__("time").time()
        self.id = uuid.uuid4().hex[:10]
        self.persona_id = persona_id
        self.p = PERSONAS[persona_id]
        self.g = global_model
        self.mode = mode or config.default_mode()
        self.audio = audio and self.mode in ("gemini", "lokal")
        self.rng = np.random.default_rng(seed)
        self.pyrng = random.Random(seed)
        self.learner = CallLearner(global_model, self.rng)

        self.mood = self.p["baslangic"]
        self.issue_idx = 0                    # müşterinin şu an konuştuğu sorun
        self.resolved: set[str] = set()
        self.kampanya = False
        self.tool_counter = 48200 + self.pyrng.randint(0, 700)

        self.history: list[dict] = []         # {rol, metin}
        self.timeline: list[dict] = []        # grafik için
        self.last_agent: dict | None = None   # son asistan hamlesi (ödül için)
        self.prev_valence: float | None = None
        self.prev_anger: float | None = None
        self.anger_trend = 0.0
        self.agent_turns = 0
        self.ended = False
        self.outcome: str | None = None
        self.rewards: list[float] = []
        self.low_streak = 0
        self.last_mood_delta = 0.0
        self.mentioned: set[str] = set()
        self.done_since: int | None = None    # tüm sorunların çözüldüğü asistan turu
        self._real_turn_idx = 0               # gerçek sesli senaryo (gercek_turlar) tur sayacı

    # ------------------------------------------------------------ yardımcılar
    @property
    def current_issue(self) -> str | None:
        if self.issue_idx < len(self.p["sorunlar"]):
            return self.p["sorunlar"][self.issue_idx]
        return None

    def revealed_issues(self):
        return self.p["sorunlar"][: self.issue_idx + 1]

    def _audio_path(self, tag):
        name = f"{self.id}_{len(self.history):02d}_{tag}.wav"
        return config.AUDIO_DIR / name, f"/audio/{name}"

    def _speak(self, text, style, voice, tag):
        if not self.audio:
            return None, None
        try:
            wav = llm.tts(text, style, voice)
        except Exception as e:  # noqa: BLE001  TTS kotası bitse bile görüşme sürsün (tarayıcı sesi devreye girer)
            print(f"[tts] seslendirme yapılamadı, tarayıcı sesine düşülüyor: {str(e)[:100]}", flush=True)
            return None, None
        path, url = self._audio_path(tag)
        path.write_bytes(wav)
        return wav, url

    def _transcript(self, last=12):
        return "\n".join(f"{h['rol'].upper()}: {h['metin']}" for h in self.history[-last:])

    # ------------------------------------------------------------ müşteri turu
    def customer_turn(self) -> dict:
        # Gerçek ses kayıtlı senaryo (örn. Ahmet Bey (Gerçek Ses)): sentetik müşteri sesi yerine kaydedilen gerçek WAV'lar
        real_turns = self.p.get("gercek_turlar")
        if real_turns and self.mode != "mock":
            idx = min(self._real_turn_idx, len(real_turns) - 1)
            t = real_turns[idx]
            wav_path = config.DATA_DIR / "demo_senaryo" / t["wav"]
            if wav_path.exists():
                self._real_turn_idx += 1
                prev_m = self.mood
                self.mood = float(t["ruh_hali"])
                self.last_mood_delta = self.mood - prev_m
                info = {"ruh_hali_degisimi": round(self.last_mood_delta, 3)} if idx > 0 else {}
                while self.current_issue and self.current_issue in self.resolved:
                    self.issue_idx += 1
                wav = wav_path.read_bytes()
                url = f"/demo-ses/{t['wav']}"
                text = t["metin"]
                self._last_customer_wav = wav
                self.history.append({"rol": "müşteri", "metin": text})
                if self.current_issue:
                    self.mentioned.add(self.current_issue)
                if idx >= len(real_turns) - 1:
                    self.ended = True
                    self.outcome = "kaldi"
                self.events.append({
                    "tip": "musteri", "metin": text, "ses": url, "gercek_ruh_hali": round(self.mood, 4),
                    "gercek_etiket": mood_label(self.mood), "tts_tonu": "gerçek insan kaydı",
                    "konu": self.current_issue, "ruh_hali_bilesenleri": None, "bitti": self.ended,
                    "sonuc": self.outcome, "yedek_cumle": False,
                })
                return {
                    "rol": "musteri", "metin": text, "ses": url, "bitti": self.ended, "sonuc": self.outcome,
                    "gercek_ruh_hali": round(self.mood, 3), "gercek_etiket": mood_label(self.mood),
                    "tts_tonu": "gerçek insan kaydı", **info,
                }

        info = {}
        bilesen = None
        if self.last_agent is not None:
            a = self.last_agent
            bilesen = {
                "onceki": round(self.mood, 4),
                "strateji_etkisi": self.p["tercih_strateji"][a["strateji"]],
                "ton_etkisi": self.p["tercih_ton"][a["ton"]],
                "cozum_bonusu": RESOLVE_MOOD_BONUS * len(a["cozulen"]),
                "kampanya_etkisi": self.p["kampanya_etkisi"] if a["kampanya_ilk"] else 0.0,
                "sabir_cezasi": -0.06 if (not a["cozulen"] and self.agent_turns >= 3) else 0.0,  # sabır azalıyor
                "gurultu": float(self.rng.normal(0, 0.04)),
            }
            d = sum(v for k, v in bilesen.items() if k != "onceki")
            self.mood = float(np.clip(self.mood + d, -1, 1))
            bilesen["toplam"] = round(d, 4)
            bilesen["sonraki"] = round(self.mood, 4)
            bilesen["kirpildi"] = abs((bilesen["onceki"] + d) - self.mood) > 1e-9
            self.last_mood_delta = d
            info["ruh_hali_degisimi"] = round(d, 3)
            while self.current_issue and self.current_issue in self.resolved:
                self.issue_idx += 1

        all_done = self.current_issue is None
        if all_done and self.done_since is None:
            self.done_since = self.agent_turns
        ending = None
        if self.mood <= -0.95 and self.agent_turns >= 3:   # en az 3 şans tanı
            ending = "ayrildi"
        elif all_done and self.mood >= STAY_THRESHOLD:
            ending = "kaldi"
        elif all_done and self.agent_turns - self.done_since >= 2:
            # Sorunlar çözüldükten sonra asistana iki tur gönül alma şansı verilir, sonra görüşme biter.
            # (Önceden müşteri vedalaştığı halde görüşme uzuyor, müşteri bundan sinirleniyordu.)
            ending = "kaldi" if self.mood >= -0.2 else "ayrildi"
        elif self.agent_turns >= config.MAX_TURNS:
            ending = "kaldi" if self.mood > 0 else "ayrildi"

        text = self._customer_text(ending, all_done)
        if ending and self.mode == "lokal" and not FAREWELL.search(ascii_tr(text) + " " + text):
            # küçük model bitişte bazen soru soruyordu ("...söylerseniz sevinirim") ve görüşme cevapsız kesiliyordu
            print(f"[koruma] bitiş cümlesinde veda yok, ekleniyor: {text[:60]!r}", flush=True)
            sents = [x for x in re.split(r"(?<=[.!?…])\s+", text.strip()) if x]
            text = " ".join(x for x in sents if not x.endswith("?")) or sents[0]
            text = text.rstrip() + ("" if re.search(r"[.!?…]$", text.rstrip()) else ".")
            text += " Teşekkürler, iyi günler." if ending == "kaldi" else " Hattımı iptal ettireceğim, iyi günler."
        wav, url = self._speak(text, mood_delivery(self.mood), self.p["ses"], "musteri")
        self._last_customer_wav = wav
        self.history.append({"rol": "müşteri", "metin": text})
        if self.current_issue:
            self.mentioned.add(self.current_issue)
        if ending:
            self.ended = True
            self.outcome = ending

        self.events.append({
            "tip": "musteri", "metin": text, "ses": url, "gercek_ruh_hali": round(self.mood, 4),
            "gercek_etiket": mood_label(self.mood), "tts_tonu": mood_delivery(self.mood),
            "konu": self.current_issue, "ruh_hali_bilesenleri": bilesen, "bitti": self.ended, "sonuc": self.outcome,
            "yedek_cumle": getattr(self, "_customer_fallback", False),
        })
        return {
            "rol": "musteri", "metin": text, "ses": url, "bitti": self.ended, "sonuc": self.outcome,
            "gercek_ruh_hali": round(self.mood, 3), "gercek_etiket": mood_label(self.mood),
            "tts_tonu": mood_delivery(self.mood), **info,
        }

    def _customer_text(self, ending, all_done) -> str:
        if self.mode == "mock":
            if ending == "ayrildi":
                return MOCK_CHURN
            if ending == "kaldi":
                return MOCK_STAY if self.mood >= STAY_THRESHOLD else "Sorunlarım çözüldü, hâlâ biraz kırgınım ama şimdilik devam ediyorum. İyi günler."
            if all_done:
                return "Sorun çözüldü ama açıkçası hâlâ çok kırgınım."
            lines = MOCK_CUSTOMER[self.current_issue]
            bucket = 0 if self.mood < -0.5 else (1 if self.mood < 0 else 2)
            return lines[bucket]

        if self.last_mood_delta > 0.05:
            yon = "Asistanın son cevabı seni biraz rahatlattı, bu sözlerine yansısın."
        elif self.last_mood_delta < -0.05:
            yon = "Asistanın son cevabı seni daha da gerdi ya da sinirlendirdi, bu sözlerine yansısın."
        else:
            yon = "Asistanın son cevabı seni pek etkilemedi."
        if not self.history:
            yon = "Görüşmeyi sen başlatıyorsun: kendini kısaca tanıt ve sorununu anlat."

        if ending == "ayrildi":
            gorev = "Artık sabrın tükendi: hattını iptal ettirip rakip operatöre geçeceğini söyle ve 'iyi günler' diyerek telefonu kapat."
        elif ending == "kaldi" and self.mood >= STAY_THRESHOLD:
            gorev = "Sorunların çözüldü ve memnunsun: kısaca teşekkür et ve 'iyi günler' diyerek konuşmayı doğal biçimde kapat."
        elif ending == "kaldi":
            gorev = ("Sorunların çözüldü; hâlâ biraz kırgınsın ama operatörde kalmaya karar verdin. "
                     "Bunu kısaca söyle ve 'iyi günler' diyerek konuşmayı doğal biçimde kapat.")
        elif all_done:
            gorev = ("Sorunların çözüldü ama hâlâ kırgınsın. Bunu dile getir. "
                     "Henüz vedalaşma ve telefonu kapatacağını söyleme.")
        else:
            iss = ISSUES[self.current_issue]["ad"]
            det = ISSUES[self.current_issue]["detay"]
            yeni = self.issue_idx > 0 and self.current_issue not in self.mentioned
            gorev = (f"Şu an konuştuğun sorun: {iss} ({det})."
                     + (f" Önceki sorunun çözüldü. Artık ondan bahsetme; şimdi bu YENİ sorunu ({iss}) açıkça gündeme getir."
                        if yeni else ""))
            if self.mood < -0.6:
                gorev += " Başka operatöre geçmeyi düşündüğünü ima edebilirsin."

        system = (
            f"Sen bir telekom operatörünün çağrı merkezini arayan müşteri {self.p['ad']}'sin. {self.p['ozet']} "
            f"Karakterin: {self.p['karakter']} Telefonda konuşur gibi doğal, günlük Türkçe kullan. "
            "Sadece müşterinin söyleyeceklerini yaz; sahne yönergesi, parantez, emoji ya da sayı ile duygu belirtme."
        )
        prompt = (
            f"Şu anki ruh halin: {mood_label(self.mood)}.\n{yon}\n{gorev}\n"
            f"Çözülmüş sorunların: {', '.join(ISSUES[i]['ad'] for i in self.resolved) or 'yok'}.\n\n"
            f"Görüşme şu ana kadar:\n{self._transcript() or '(henüz başlamadı)'}\n\n1-3 cümleyle cevap ver."
        )
        if self.mode == "lokal":
            # Küçük model: konuşma, müşterinin bakış açısından gerçek sohbet rolleriyle verilir
            system = (f"Bir telekom şirketinin çağrı merkezini arayan müşteri {self.p['ad']}'sin. {self.p['ozet']} "
                      f"Konuşma tarzın şöyle: {self.p['karakter']} Telefonda konuşur gibi doğal, günlük Türkçe kullan. "
                      "ÖNEMLİ: Sen MÜŞTERİSİN, temsilci değilsin. Temsilcinin cümlelerini tekrarlama; 'size nasıl "
                      "yardımcı olabilirim' gibi temsilci cümleleri kurma. Karakter tarifini değil, söyleyeceğin sözleri yaz. "
                      "Kızgın olsan bile küfür ya da 'lan' gibi argo kullanma.")
            if not self.history:   # ilk tur: küçük model karakter tanımını tekrar etmesin, gerçekten aradığını bilsin
                yon = ("Çağrı merkezi telefonu açtı ve 'Merhaba, size nasıl yardımcı olabilirim?' dedi. "
                       "Kendi adını kullanarak (ya da hiç ad vermeden) sorununu anlat.")
            last_ag = next((h["metin"] for h in reversed(self.history) if h["rol"] == "asistan"), "")
            soru_not = " Temsilci sana bir soru sordu; önce o soruyu kısaca cevapla." if "?" in last_ag and not ending else ""
            prompt = (f"[YÖNERGE] Ruh halin: {mood_label(self.mood)}. {mood_speech(self.mood)} "
                      "Önceki cümlelerindeki öfkeyi değil, ŞU ANKİ ruh halini yansıt. "
                      f"{yon}{soru_not} {gorev} "
                      f"Çözülmüş sorunların: {', '.join(ISSUES[i]['ad'] for i in self.resolved) or 'yok'}. "
                      "Müşteri olarak 1-2 kısa, doğal Türkçe cümleyle cevap ver.")
            hist = self._chat_history("müşteri", window=LOCAL_HISTORY)
        else:
            hist = None
        last_agent = next((h["metin"] for h in reversed(self.history) if h["rol"] == "asistan"), "")
        own_prev = [h["metin"] for h in self.history if h["rol"] == "müşteri"][-3:]
        must_raise = (self.mode == "lokal" and not ending and not all_done and self.issue_idx > 0
                      and self.current_issue not in self.mentioned)
        self._customer_fallback = False
        schema = LocalCustomerReply if self.mode == "lokal" else CustomerReply
        cust_model = None
        if self.mode == "lokal":
            from . import local
            cust_model = local.CUSTOMER_LLM_MODEL
        for attempt in range(2):
            try:
                r = llm.generate_json(system, prompt, schema, temperature=0.9 if attempt == 0 else 1.0,
                                      tr_fields=("konusma",), history=hist, model=cust_model)
            except Exception as e:  # noqa: BLE001  bozuk/yarım JSON: bir daha dene, olmazsa hazır cümle
                if any(k in str(e) for k in ("bağlanılamadı", "modeli yok", "API hatası 401", "API hatası 403", "API hatası 404")):
                    raise
                print(f"[koruma] müşteri cevabı okunamadı: {str(e)[:100]}", flush=True)
                continue
            text = clean_utterance(r.konusma)
            low = text.lower()
            instr = ascii_tr(mood_speech(self.mood) + " " + mood_label(self.mood))
            leak = len(text.split()) <= 5 and all(ascii_tr(w) in instr for w in re.findall(r"\w+", text) if len(w) > 2)
            sim_lim = 0.75 if ending else 0.55
            bad = (len(text.split()) < (4 if not self.history else 1) or _similar(text, last_agent) > sim_lim or leak
                   or (self.mode == "lokal" and low.rstrip(".!") in self.p["karakter"].lower())
                   or any(p in low for p in AGENT_PHRASES) or low.startswith(self.p["ad"].lower()))
            # Lokal modda: kendi önceki sözlerini tekrarlıyorsa ya da yeni sorunu açması gerekirken açmıyorsa
            repeat = self.mode == "lokal" and any(_similar(text, p) > 0.6 for p in own_prev)
            missing = False
            if must_raise and not bad:
                from . import local
                missing = local.text_cues(text)["konu"] != self.current_issue
            typo = tr_check.bad_words(text) if self.mode == "lokal" and not (bad or repeat or missing) else []
            if typo and attempt == 0:
                print(f"[koruma] müşteri cevabında bozuk Türkçe {typo}: {text[:70]!r}", flush=True)
                prompt += (f" DİKKAT: Şu kelimeler Türkçe değil ya da yanlış yazıldı: {', '.join(typo)}. "
                           "Doğru, sade, günlük Türkçe kullan.")
                continue
            if typo:
                text, _ = drop_bad_turkish(text)
            # Söz ruh haliyle uyumlu mu? (sakinleşmiş müşteri hâlâ bağırıyorsa duygu analizi yanlış ölçülür)
            clash = False
            if self.mode == "lokal" and not (bad or repeat or missing):
                from . import local
                tv = local.text_sentiment(text)["valens"]
                clash = (self.mood >= 0.15 and (tv < -0.35 or text.count("!") >= 2)) or (self.mood < -0.5 and tv > 0.35)
                if clash and attempt == 0:
                    print(f"[koruma] müşteri cevabı ruh haliyle uyumsuz (ruh hali {self.mood:+.2f}, metin {tv:+.2f}): "
                          f"{text[:70]!r}", flush=True)
                    prompt += (f" DİKKAT: Şu an {mood_label(self.mood)} durumdasın; sözlerin ve tonun buna uymalı. "
                               f"{mood_speech(self.mood)}")
                    continue
            if not (bad or repeat or missing):
                return text
            if repeat:
                prompt += (" DİKKAT: Bunu zaten söyledin ve temsilci cevap verdi. Kendini tekrarlama; "
                           "temsilcinin son cevabına tepki ver ya da konuyu ilerlet.")
            if missing:
                prompt += (f" DİKKAT: Şimdi mutlaka yeni sorunundan bahset: {ISSUES[self.current_issue]['detay']}")
            if repeat or missing:
                print(f"[koruma] müşteri cevabı reddedildi ({'kendini tekrar' if repeat else 'yeni sorunu açmadı'}): {text[:70]!r}", flush=True)
                if attempt == 1 and not bad:
                    return text      # ikinci deneme de böyleyse yine de kullan (hazır cümleden iyidir)
                continue
            print(f"[koruma] müşteri cevabı reddedildi (tekrar/rol karışması): {text[:80]!r}", flush=True)
            prompt += (" DİKKAT: Önceki denemende temsilcinin sözlerini tekrarladın ya da temsilci gibi konuştun. "
                       "Sen müşterisin; kendi derdini kendi ağzından anlat.")
        self._customer_fallback = True       # iki deneme de bozuksa hazır müşteri cümlesine düş
        if ending == "ayrildi":
            return MOCK_CHURN
        if ending == "kaldi" or all_done:
            return MOCK_STAY if self.mood >= STAY_THRESHOLD else "Sorunlarım çözüldü ama açıkçası hâlâ kırgınım."
        bucket = 0 if self.mood < -0.5 else (1 if self.mood < 0 else 2)
        return MOCK_CUSTOMER[self.current_issue][bucket]

    def _chat_history(self, me: str, window: int | None = None, include_system: bool = True) -> list[dict]:
        """Konuşmayı `me` ajanının bakış açısından temiz sohbet rollerine çevirir (kendi sözleri: assistant, karşı taraf: user)."""
        msgs: list[dict] = []
        for h in self.history:
            if h["rol"] == "sistem":
                if include_system and me == "asistan" and msgs and msgs[-1]["role"] == "assistant":
                    msgs[-1]["content"] += f" (İşlem sonucu: {h['metin']})"
                continue
            role = "assistant" if h["rol"] == me else "user"
            msgs.append({"role": role, "content": h["metin"]})
        return msgs[-window:] if window else msgs

    # ------------------------------------------------------------ asistan turu
    def agent_turn(self) -> dict:
        ctx = self._agent_prepare()
        if ctx["son"]:
            return ctx["son"]
        reply = self._agent_reply(ctx["s"], ctx["t"], ctx["an"], ctx["director"])
        _, url = self._speak(reply["cevap"], TONES[ctx["t"]]["tts"], config.AGENT_VOICE, "asistan")
        return self._agent_apply(ctx, reply, url)

    def agent_turn_stream(self):
        """Cümle cümle seslendirme: modelin cevabı geldikçe her tamamlanan cümle denetlenip seslendirilir ve hemen
        gönderilir. Olaylar: {"tip": "analiz"} (seçim ve duygu analizi, konuşmadan önce), {"tip": "cumle"} (metin + ses),
        {"tip": "son"} (tur sonucu, agent_turn ile aynı alanlar). Sadece lokal + sesli modda kullanılır."""
        if self.mode != "lokal":                       # diğer modlar akışsız: tek seferde tur sonucu
            yield {"tip": "son", **self.agent_turn()}
            return
        ctx = self._agent_prepare()
        if ctx["son"]:
            yield {"tip": "son", **ctx["son"]}
            return
        s, t, an = ctx["s"], ctx["t"], ctx["an"]
        yield {"tip": "analiz", **self._agent_preview(ctx)}
        system, prompt, hist, _ = self._agent_prompt(s, t, an, ctx["director"])
        schema = LocalAgentStreamReply
        last_cust = next((h["metin"] for h in reversed(self.history) if h["rol"] == "müşteri"), "")
        last_ag = next((h["metin"] for h in reversed(self.history) if h["rol"] == "asistan"), "")
        from . import local
        buf, emitted_upto, spoken, wavs, dropped, dropped_typos = "", 0, [], [], [], []

        def accept(sentence: str):
            sentence = formalize(clean_utterance(sentence, max_sentences=1))
            if self.agent_turns > 0 and not spoken:
                sentence = re.sub(r"^merhaba[,!.]?\s*", "", sentence, flags=re.I)
            if len(sentence) < 2:
                return None
            sentence = sentence[0].upper() + sentence[1:]
            bad = promise_violations(sentence, " ".join(spoken[-1:]))
            if bad:                                    # kural dışı söz: bu cümle söylenmez
                dropped.extend(bad)
                print(f"[koruma] kural dışı söz, cümle atlandı: {bad}", flush=True)
                rule = self._rule_sentence()
                if rule and rule not in spoken and not any(r in spoken for r in RULE_SENTENCE.values()):
                    return rule                        # yerine kurallardaki doğru süre söylenir
                return None
            if _similar(sentence, last_cust) > 0.55 or (last_ag and _similar(sentence, last_ag) > 0.65) or sentence in spoken:
                return None
            typo = tr_check.bad_words(sentence)
            if typo:                                   # Türkçede olmayan kelime biçimi: bu cümle söylenmez
                dropped_typos.extend(typo)
                print(f"[koruma] bozuk Türkçe, cümle atlandı: {typo} {sentence[:60]!r}", flush=True)
                return None
            return sentence

        def speak(sentence: str):
            wav, url = self._speak(sentence, TONES[t]["tts"], config.AGENT_VOICE, f"asistan{len(spoken)}")
            spoken.append(sentence)
            if wav:
                wavs.append(wav)
            return {"tip": "cumle", "metin": sentence, "ses": url, "sira": len(spoken) - 1,
                    "rate": TONES[t]["rate"], "pitch": TONES[t]["pitch"]}

        try:
            for delta in local.chat_stream(system, prompt, schema, 0.6, hist):
                buf += delta
                text, _ = partial_json_string(buf, "cevap")
                pending = text[emitted_upto:]
                m = None
                for m in re.finditer(r"[.!?…]+(?=\s)", pending):
                    pass
                if m and len(spoken) < 3:
                    chunk = pending[:m.end()]
                    emitted_upto += len(chunk)
                    for sent in re.split(r"(?<=[.!?…])\s+", chunk.strip()):
                        ok = accept(sent)
                        if ok and len(spoken) < 3:
                            yield speak(ok)
        except Exception as e:  # noqa: BLE001
            if any(k in str(e) for k in ("bağlanılamadı", "modeli yok", "API hatası 401", "API hatası 403", "API hatası 404")):
                raise
            print(f"[koruma] akış hatası: {str(e)[:100]}", flush=True)
        text, _ = partial_json_string(buf, "cevap")
        tail = text[emitted_upto:].strip()
        if spoken and tail and not re.search(r"[.!?…]$", tail):   # uzunluk sınırında kesilmiş: söyleme
            tail = ""
        if tail and len(spoken) < 3:
            for sent in re.split(r"(?<=[.!?…])\s+", tail):
                ok = accept(sent)
                if ok and len(spoken) < 3:
                    yield speak(ok)
        if not spoken:                                  # hiçbir cümle geçmediyse hazır cümle
            yield speak(MOCK_AGENT[s])
        try:
            import json as _json
            parsed = _json.loads(local._strip_fences(buf), strict=False)
            araclar = [a for a in parsed.get("araclar", []) if isinstance(a, str) and a in TOOLS][:2]
        except Exception:  # noqa: BLE001
            araclar = []
        out = {"cevap": " ".join(spoken), "araclar": araclar, "ic_ses": "", "_raw": text}
        reply = self._agent_post(out, s, t, an)
        for sent in reply.get("duyuru", []):           # yapılan ama söylenmeyen işlem: müşteriye ayrıca söylenir
            yield speak(sent)
        reply["cevap"] = " ".join(spoken)
        reply["kural_disi_soz"] = sorted(set(reply.get("kural_disi_soz", [])) | set(dropped))
        reply["bozuk_turkce"] = sorted(set(reply.get("bozuk_turkce", [])) | set(dropped_typos))
        url = self._join_audio(wavs)                    # kayıt ve rapor için tek dosya
        yield {"tip": "son", **self._agent_apply(ctx, reply, url)}

    def _join_audio(self, wavs: list[bytes]):
        if not wavs:
            return None
        from .local import float_to_wav, wav_to_float
        import io as _io, wave as _wave
        with _wave.open(_io.BytesIO(wavs[0])) as w:
            sr = w.getframerate()
        gap = np.zeros(int(sr * 0.18), np.float32)
        parts = []
        for wb in wavs:
            parts += [wav_to_float(wb, sr), gap]
        path, url = self._audio_path("asistan")
        path.write_bytes(float_to_wav(np.concatenate(parts[:-1]), sr))
        return url

    def _agent_preview(self, ctx) -> dict:
        s, t = ctx["s"], ctx["t"]
        return {**ctx["base"], "bitti": False, "strateji": s, "ton": t, "strateji_ad": STRATEGIES[s]["ad"],
                "ton_ad": TONES[t]["ad"], "rate": TONES[t]["rate"], "pitch": TONES[t]["pitch"],
                "neden": {"strateji": self.learner.explain("strateji", s), "ton": self.learner.explain("ton", t)},
                "yonetmen": ctx["director"], "beyin": self.learner.snapshot(), "baglam": self.learner.ctx}

    def _agent_prepare(self) -> dict:
        last_text = self.history[-1]["metin"]
        # 1) Dinle: duygu analizi
        if self.mode == "mock":
            an = emotion.mock_analysis(self.mood, last_text, self.current_issue or "diger", self.rng)
        elif getattr(self, "_last_customer_wav", None):
            an = emotion.analyze_audio(self._last_customer_wav)
        else:
            an = emotion.analyze_text(last_text)
        v = float(an["valens"])

        # 2) Bağlam (ilk turda belirlenir; genel bilgiyi buna göre çağırır)
        anger = float(an.get("ofke", 0.0))
        if self.learner.ctx is None:
            durum = "kızgın" if anger >= 1.5 else "sakin"
            self.learner.ctx = f"{an['konu']} · {durum}"

        # 3) Öğren: önceki hamlenin ödülü
        reward_info = None
        odul_detay = None
        if self.last_agent is not None and self.prev_valence is not None:
            if REWARD_MODE == "ofke" and max(self.prev_anger, anger) >= 0.5:
                emo = ANGER_REWARD_SCALE * (self.prev_anger - anger)
            else:   # iki tur da sakin (öfke < 0,5): öfke artık sinyal vermez, memnuniyet (valens artışı) ödüllendirilir
                emo = v - self.prev_valence
            r = emo + PROGRESS_WEIGHT * len(self.last_agent["cozulen"])
            odul_detay = {
                "strateji": self.last_agent["strateji"], "ton": self.last_agent["ton"], "tip": "ofke" if REWARD_MODE == "ofke" and max(self.prev_anger, anger) >= 0.5 else "valens",
                "onceki_valens": round(self.prev_valence, 4), "yeni_valens": round(v, 4),
                "onceki_ofke": round(self.prev_anger, 2), "yeni_ofke": round(anger, 2),
                "duygu_degisimi": round(emo, 4),
                "cozulen_sorun": len(self.last_agent["cozulen"]),
                "ilerleme_bonusu": round(PROGRESS_WEIGHT * len(self.last_agent["cozulen"]), 4),
                "ham_odul": round(r, 4), "ogrenmeye_giren": round(max(-REWARD_CLIP, min(REWARD_CLIP, r)), 4),
            }
            self.rewards.append(r)
            for dim in ("strateji", "ton"):
                self.learner.update(dim, self.last_agent[dim], r)
            reward_info = {"odul": round(r, 3), "strateji": self.last_agent["strateji"], "ton": self.last_agent["ton"]}
        self.anger_trend = 0.0 if self.prev_anger is None else anger - self.prev_anger
        self.prev_valence = v
        self.prev_anger = anger

        self.timeline.append({
            "tur": len(self.timeline), "algilanan": round(v, 3), "gercek": round(self.mood, 3),
            "churn": round(float(an["churn_riski"]), 3), "uyarilma": round(float(an["uyarilma"]), 3),
            "ofke": round(anger, 2), "ofke_gercek": psych.true_anger(self.mood),
        })

        base = {"rol": "asistan", "analiz": an, "odul": reward_info, "zaman_cizelgesi": self.timeline}
        ev = {"tip": "asistan", "algi": an, "gercek_ruh_hali": round(self.mood, 4),
              "algi_hatasi": round(v - self.mood, 4), "odul": odul_detay, "baglam": self.learner.ctx}
        self.events.append(ev)
        if self.ended:
            kapanis = None
            if self.mode != "mock":
                k_text = closing_line(self.p["ad"], self.outcome)
                _, k_url = self._speak(k_text, TONES["resmi_net"]["tts"],
                                       config.AGENT_VOICE, "asistan_kapanis")
                kapanis = {"metin": k_text, "ses": k_url}
                self.history.append({"rol": "asistan", "metin": k_text})
                ev["kapanis"] = k_text
            ev["beyin_son"] = self.learner.snapshot()
            self._finish()
            return {"son": {**base, "bitti": True, "kapanis": kapanis, "sonuc": self.outcome, "ozet": self.summary(),
                            "rapor": f"/raporlar/{self.id}" if self.save_report else None,
                            "beyin": self.learner.snapshot(), "baglam": self.learner.ctx}}

        # 4) Yönetmen (Director): müşteri kaçmak üzereyse uyarı
        self.low_streak = self.low_streak + 1 if (an["churn_riski"] >= 0.75 or anger >= 3) else 0
        director = None
        if self.low_streak >= 2:
            director = "Müşteri kaçmak üzere! Kalıcı bir çözüm taahhüdü ya da somut bir telafi düşün."

        # 5) Strateji ve ton seç (Thompson Sampling)
        ev["beyin_secim_oncesi"] = self.learner.snapshot()
        ev["yonetmen"] = director
        if self.policy == "rastgele":
            s, s_samples = self.pyrng.choice(list(STRATEGIES)), {}
            t, t_samples = self.pyrng.choice(list(TONES)), {}
        else:
            s, s_samples = self.learner.select("strateji")
            t, t_samples = self.learner.select("ton")

        return {"son": None, "an": an, "base": base, "ev": ev, "s": s, "t": t, "s_samples": s_samples,
                "t_samples": t_samples, "director": director}

    def _agent_apply(self, ctx, reply, url) -> dict:
        s, t, ev, base, director = ctx["s"], ctx["t"], ctx["ev"], ctx["base"], ctx["director"]
        s_samples, t_samples = ctx["s_samples"], ctx["t_samples"]
        actions, cozulen, kampanya_ilk = [], [], False
        for tool in reply["araclar"][:2]:
            self.tool_counter += 1
            res = TOOLS[tool]["sonuc"].format(n=self.tool_counter)
            solved = None
            for iss in self.revealed_issues():
                if iss not in self.resolved and tool in ISSUES[iss]["cozen"]:
                    self.resolved.add(iss)
                    cozulen.append(iss)
                    solved = ISSUES[iss]["ad"]
                    break
            if tool == "kampanya_tanimla" and not self.kampanya:
                self.kampanya = kampanya_ilk = True
            actions.append({"arac": tool, "sonuc": res, "cozdu": solved,
                            "metinden": tool in reply.get("metinden_araclar", [])})

        self.agent_turns += 1
        self.last_agent = {"strateji": s, "ton": t, "cozulen": cozulen, "kampanya_ilk": kampanya_ilk}
        ev.update({
            "secim": {"strateji": s, "ton": t, "ornekler": {"strateji": s_samples, "ton": t_samples},
                      "neden": {"strateji": self.learner.explain("strateji", s), "ton": self.learner.explain("ton", t)}},
            "cevap": reply["cevap"], "ic_ses": reply["ic_ses"], "araclar": actions,
            "kural_disi_soz": reply.get("kural_disi_soz", []), "duyuru": reply.get("duyuru", []),
            "bozuk_turkce": reply.get("bozuk_turkce", []),
        })
        ev["ses"] = url
        self.history.append({"rol": "asistan", "metin": reply["cevap"]})
        for a in actions:
            self.history.append({"rol": "sistem", "metin": f"[{a['arac']}] {a['sonuc']}"})

        return {
            **base, "bitti": False, "metin": reply["cevap"], "ses": url, "ic_ses": reply["ic_ses"],
            "strateji": s, "ton": t, "strateji_ad": STRATEGIES[s]["ad"], "ton_ad": TONES[t]["ad"],
            "tts_tonu": TONES[t]["tts"], "rate": TONES[t]["rate"], "pitch": TONES[t]["pitch"],
            "neden": {"strateji": self.learner.explain("strateji", s), "ton": self.learner.explain("ton", t)},
            "ornekler": {"strateji": s_samples, "ton": t_samples},
            "araclar": actions, "yonetmen": director,
            "beyin": self.learner.snapshot(), "baglam": self.learner.ctx,
        }

    def _agent_prompt(self, s, t, an, director):
        tools_txt = "\n".join(f"- {k}: {v['aciklama']}" for k, v in TOOLS.items())
        done = [h["metin"] for h in self.history if h["rol"] == "sistem"]
        system = (
            "Sen 'Deniz', bir telekom operatörünün yapay zekâ destekli sesli müşteri temsilcisisin. "
            "Nihai amacın müşterinin sorununu GERÇEKTEN çözmek ve onu memnun etmek. Telefonda konuşuyorsun: "
            "kısa, doğal, akıcı Türkçe kullan (Türkçe karakterleri ç, ğ, ı, ö, ş, ü doğru yaz). Madde işareti, emoji, parantez kullanma. "
            "Yalnızca müşterinin dile getirdiği sorunlar için araç çalıştır; gereksiz araç kullanma, "
            "aynı işlemi iki kez yapma. Araç çalıştırdıysan sonucunu cevabında kısaca belirt. "
            "ŞİRKET KURALLARI (işlemlerin gerçek sonuçları; bunların dışında tarih, saat, tutar ya da söz UYDURMA): "
            + COMPANY_FACTS + " Bir işlemi yapmadan 'yaptım' deme; faturayı iptal etmek ya da para iadesini hesaba yatırmak mümkün değil."
        )
        prompt = (
            f"BU TURDAKİ SÖYLEM STRATEJİN: {STRATEGIES[s]['ad']} -> {STRATEGIES[s]['talimat']}\n"
            f"BU TURDAKİ TONUN: {TONES[t]['ad']} -> {TONES[t]['yazim']}\n\n"
            f"Müşterinin son konuşmasının duygu analizi: duygu={an['duygu']}, valens={an['valens']:+.2f}, "
            f"gerginlik={an['uyarilma']:.2f}, churn riski={an['churn_riski']:.2f}. "
            f"Ses ipuçları: {an['ses_ipuclari']}. Söz ipuçları: {an['metin_ipuclari']}\n"
            + _psych_hint(an, "\n", self.anger_trend)
            + (f"YÖNETMEN UYARISI: {director}\n" if director else "")
            + f"\nKullanabileceğin araçlar:\n{tools_txt}\n\n"
            f"Daha önce yapılan işlemler: {'; '.join(done) or 'yok'}\n\n"
            f"Görüşme:\n{self._transcript()}\n\nSıradaki cevabını ver."
        )
        tool_hint = ""
        if self.mode == "lokal" and an.get("konu") in ISSUES:
            # Küçük model işlemi "yaptım" deyip aracı çağırmıyordu: asistanın KENDİ algıladığı konuyu çözen aracı açıkça söyle
            konu = an["konu"]
            tool_hint = (f" Açık konu: {ISSUES[konu]['ad']} -> araclar: {' ya da '.join(ISSUES[konu]['cozen'])}.")
        if self.mode == "lokal":
            # Gerçek sohbet botu mimarisi: dinamik durum + strateji + yapılan işlemler SYSTEM promptuna gider;
            # mesaj geçmişi tamamen temiz user/assistant konuşması olarak gönderilir (önbellek + sıfır rol kirliliği).
            from . import local as _loc
            yapilan = sorted({TOOL_SPOKEN[re.match(r"\[(\w+)\]", h["metin"]).group(1)]
                              for h in self.history if h["rol"] == "sistem" and re.match(r"\[(\w+)\]", h["metin"])
                              and re.match(r"\[(\w+)\]", h["metin"]).group(1) in TOOL_SPOKEN})
            open_iss = [ISSUES[i]["ad"] for i in self.revealed_issues() if i not in self.resolved]
            strat_talimat = STRATEGIES[s]["talimat"]
            if s == "telafi_teklifi" and self.kampanya:
                strat_talimat = ("Telafi kampanyası zaten önceki turda tanımlandı; kampanyayı veya %30/50 GB bilgisini "
                                 "KESİNLİKLE tekrar söyleme. Müşterinin son sorusuna odaklanıp güven ver.")
            clean_cust = re.sub(r"\s*\([^)]*\)", "", self.p["ad"]).strip()
            durum_blogu = (
                f"\n\n[ANLIK GÖRÜŞME DURUMU]\n"
                f"- Müşteri adı: {clean_cust}\n"
                f"- Müşterinin anlık duygusu: {an['duygu']}, ayrılma riski %{an['churn_riski'] * 100:.0f}."
                + _psych_hint(an, "", self.anger_trend) + "\n"
                f"- Bu turdaki yaklaşımın: {STRATEGIES[s]['ad']} ({strat_talimat}) | Ses tonu: {TONES[t]['ad']} ({TONES[t]['yazim']})\n"
                + (f"- ACİL UYARI: {director}\n" if director else "")
                + f"- Önceki turlarda ZATEN yapılan işlemler (sakın tekrar teklif etme / tekrar anlatma): {', '.join(yapilan) or 'yok'}\n"
                + f"- Henüz çözülmemiş açık konular: {', '.join(open_iss) or 'tümü çözüldü'}\n"
                + (f"- {tool_hint.strip()}\n" if tool_hint else "")
                + "- SOHBET KURALI: Yukarıdaki tüm konuşma geçmişini okuyan ve hatırlayan gerçek bir insan gibi konuş. "
                  "Müşterinin EN SON mesajındaki soruya veya siteme doğrudan, sıcak ve doğal 2-3 kısa cümleyle yanıt ver; "
                  "kendi önceki mesajlarında zaten verdiğin bilgileri, süreleri ya da kampanyayı tekrarlama — konuşmayı ileri taşı."
            )
            system = LOCAL_AGENT_SYSTEM + durum_blogu
            prompt = ""   # temiz sohbet: son user mesajı zaten hist içinde, üstüne [YÖNERGE] yapıştırma!
            win = 24 if _loc.OPENAI_URL else LOCAL_HISTORY
            hist = self._chat_history("asistan", window=win, include_system=False)
        else:
            hist = None
        schema = LocalAgentReply if self.mode == "lokal" else AgentReply
        return system, prompt, hist, schema

    def _agent_reply(self, s, t, an, director) -> dict:
        if self.mode == "mock":
            tools = []
            cur = self.current_issue
            if cur and self.pyrng.random() < MOCK_RESOLVE_P[s]:
                tools.append(ISSUES[cur]["cozen"][0])
            if s == "telafi_teklifi":
                tools.append("kampanya_tanimla")
            return {"cevap": MOCK_AGENT[s], "ic_ses": f"{STRATEGIES[s]['ad']} deniyorum.", "araclar": tools}

        system, prompt, hist, schema = self._agent_prompt(s, t, an, director)
        last_cust = next((h["metin"] for h in reversed(self.history) if h["rol"] == "müşteri"), "")
        out = None
        for attempt in range(2):
            try:
                r = llm.generate_json(system, prompt, schema, temperature=0.6 if attempt == 0 else 0.8,
                                      tr_fields=("cevap", "ic_ses"), history=hist)
            except Exception as e:  # noqa: BLE001
                if any(k in str(e) for k in ("bağlanılamadı", "modeli yok", "API hatası 401", "API hatası 403", "API hatası 404")):
                    raise
                print(f"[koruma] asistan cevabı okunamadı: {str(e)[:100]}", flush=True)
                continue
            out = r.model_dump()
            out["_raw"] = out["cevap"]
            out["cevap"] = formalize(clean_utterance(out["cevap"]))
            if self.agent_turns > 0:   # her tura "Merhaba" ile başlamasın
                out["cevap"] = re.sub(r"^merhaba[,!.]?\s*", "", out["cevap"], flags=re.I) or out["cevap"]
            if out["cevap"][:1].islower():          # cümlenin ortasından başlayan cevap
                out["cevap"] = out["cevap"][0].upper() + out["cevap"][1:]
            bad_promises = promise_violations(out["cevap"])
            if bad_promises and attempt == 0:
                # Müşteri ısrar edince küçük model kurallar dışı süre veriyordu ("yarım saat içinde gönderiyorum")
                print(f"[koruma] kural dışı söz: {bad_promises} -> yeniden üretiliyor", flush=True)
                prompt += (f" DİKKAT: '{', '.join(bad_promises)}' gibi şirket kurallarında olmayan bir süre/saat söz "
                           "verdin. Müşteri ısrar etse bile yalnızca kurallardaki süreleri söyle; daha hızlısı mümkün "
                           "değilse bunu nazikçe açıkla.")
                continue
            if len(out["cevap"]) >= 3 and _similar(out["cevap"], last_cust) <= 0.55:
                break
            print(f"[koruma] asistan cevabı reddedildi (müşteriyi tekrar): {out['cevap'][:80]!r}", flush=True)
            prompt += " DİKKAT: Müşterinin sözlerini tekrarlama; kendi cevabını ver."
        else:
            out = out or {"ic_ses": "", "araclar": []}
            if not out.get("cevap") or _similar(out["cevap"], last_cust) > 0.55:
                out["cevap"] = MOCK_AGENT[s]
        return self._agent_post(out, s, t, an)

    def _rule_sentence(self, extra=()) -> str | None:
        done = {x["arac"] for e in self.events if e.get("araclar") for x in e["araclar"]} | set(extra)
        return next((RULE_SENTENCE[k] for k in RULE_SENTENCE if k in done), None)

    def _agent_post(self, out, s, t, an) -> dict:
        # ikinci denemede de kural dışı söz kaldıysa o cümleleri çıkar (başka cümle varsa)
        out["kural_disi_soz"] = promise_violations(out["cevap"])
        if out["kural_disi_soz"]:
            sents = re.split(r"(?<=[.!?…])\s+", out["cevap"])
            rule = self._rule_sentence(out.get("araclar") or [])
            keep = []
            for x in sents:                        # ilk kural dışı cümlenin yerine kurallardaki doğru süre
                if not promise_violations(x):
                    keep.append(x)
                elif rule and rule not in keep:
                    keep.append(rule)
            if keep:
                out["cevap"] = " ".join(keep)
        if self.mode == "lokal":
            out["cevap"], typos = drop_bad_turkish(out["cevap"])
            out["bozuk_turkce"] = sorted(set(out.get("bozuk_turkce", []) + typos))
        out["ic_ses"] = clean_utterance(out.get("ic_ses", ""), max_sentences=2)
        cues = f"{an.get('ses_ipuclari', '')} {an.get('metin_ipuclari', '')}".lower()
        if (len(out.get("ic_ses", "").split()) < 4 or _similar(out["ic_ses"], out["cevap"]) > 0.7
                or out["ic_ses"].strip().lower() in cues
                or "son mesajına temsilci olarak" in out["ic_ses"] or "YÖNERGE" in out["ic_ses"]):   # yönerge sızması
            out["ic_ses"] = f"{STRATEGIES[s]['ad']} stratejisini uyguluyorum."
        out["metinden_araclar"] = []
        if self.mode == "lokal" and out["araclar"]:
            # küçük model ilgisiz araç çağırabiliyor (ör. taşınmayan müşteriye nakil): açık sorunlarla ilgisizleri at
            open_issues = [i for i in self.revealed_issues() if i not in self.resolved]
            keep = [t for t in out["araclar"] if t == "kampanya_tanimla" or any(t in ISSUES[i]["cozen"] for i in open_issues)]
            if keep != out["araclar"]:
                print(f"[koruma] ilgisiz araç atlandı: {sorted(set(out['araclar']) - set(keep))}", flush=True)
            out["araclar"] = keep
        if self.mode == "lokal" and len(out["araclar"]) < 2:
            low = ascii_tr(out["cevap"])
            open_issues = [i for i in self.revealed_issues() if i not in self.resolved]
            raw = ascii_tr(out.pop("_raw", out["cevap"]))
            for tool, pat in TOOL_HINTS.items():
                if tool in out["araclar"]:
                    continue
                if (re.search(pat, low) or tool in raw) and len(out["araclar"]) < 2:
                    useful = any(tool in ISSUES[i]["cozen"] for i in open_issues) or (tool == "kampanya_tanimla" and not self.kampanya)
                    if useful:
                        out["araclar"].append(tool)
                        out["metinden_araclar"].append(tool)
        if self.mode == "lokal" and self.kampanya and "kampanya_tanimla" in out["araclar"]:
            out["araclar"].remove("kampanya_tanimla")       # kampanya zaten tanımlandı: ikinci kez yazma
            if "kampanya_tanimla" in out["metinden_araclar"]:
                out["metinden_araclar"].remove("kampanya_tanimla")
        out["duyuru"] = []
        if self.mode == "lokal":
            said = ascii_tr(out["cevap"]).lower()
            for tool in out["araclar"]:
                if tool in TOOL_ANNOUNCE and not re.search(TOOL_SAID[tool], said):
                    out["duyuru"].append(TOOL_ANNOUNCE[tool])
            if out["duyuru"]:
                print(f"[koruma] yapılan işlem söylenmemişti, duyuruluyor: {out['duyuru']}", flush=True)
                out["cevap"] = (out["cevap"].rstrip() + " " + " ".join(out["duyuru"])).strip()
        if self.mode == "lokal":
            islem = ", ".join(TOOL_SPOKEN[a] for a in out.get("araclar", []) if a in TOOL_SPOKEN)
            out["ic_ses"] = (f"{STRATEGIES[s]['ad']} ve {TONES[t]['ad'].lower()} ton deniyorum"
                             + (f"; {islem} yapıyorum." if islem else "."))
        out.pop("_raw", None)
        return out

    # ------------------------------------------------------------ bitiş
    def _finish(self):
        if getattr(self, "_finished", False):
            return
        self._finished = True
        self.g.episodes.append(self.summary())
        self.g.save()
        if self.save_report:
            try:
                from . import report
                report.save(self)
            except Exception as e:  # noqa: BLE001  rapor hatası görüşmeyi bozmasın
                print(f"[rapor] oluşturulamadı: {e}", flush=True)

    def summary(self):
        return {
            "musteri": self.p["ad"], "persona": self.persona_id, "mod": self.mode,
            "tur": self.agent_turns, "son_ruh_hali": round(self.mood, 3), "sonuc": self.outcome,
            "cozulen": len(self.resolved), "sorun": len(self.p["sorunlar"]),
            "ort_odul": round(float(np.mean(self.rewards)), 3) if self.rewards else None,
            "baglam": self.learner.ctx, "politika": self.policy, "odul_tipi": REWARD_MODE, "enjeksiyon": INJECTION,
        }


def run_fast(global_model: GlobalModel, n: int, persona: str | None = None, seed: int = 0,
             policy: str = "ogrenen") -> list[dict]:
    """LLM ve ses kullanmadan hızlı eğitim: sadece öğrenme algoritmasını çalıştırır.
    policy="rastgele" karşılaştırma için her turda rastgele strateji/ton seçen temsilcidir."""
    if policy == "rastgele":
        global_model = GlobalModel(persist=False)
    out = []
    rng = random.Random(seed)
    sim_pids = [k for k, v in PERSONAS.items() if not v.get("gercek_turlar")]
    for i in range(n):
        pid = persona or rng.choice(sim_pids or list(PERSONAS))
        c = Call(pid, global_model, audio=False, mode="mock", seed=rng.randint(0, 10**9), policy=policy,
                 save_report=False)
        c.customer_turn()
        while True:
            a = c.agent_turn()
            if a["bitti"]:
                break
            c.customer_turn()
        out.append(c.summary())
    global_model.save()
    return out
