"""Padhai Audio TTS server — student ka sawaal-jawaab text lo, MP3 do.
Voice quality: pehle edge-tts professional neural voice (Swara/Madhur Hindi,
Aria/Guy/Jenny English — free, bina API key/card), fail/timeout ho to Piper
offline fallback taaki audio kabhi ruke nahi.
Voices (kul 8): swara Hindi female | madhur Hindi male |
  pratham    Hindi male | priyamvada Hindi female | rohan  Hindi male
  amy        English female (low, tez) | joe English male | kristin English female
Fast tareeke: ONNX thread=1 (Render free chhote CPU par ~35% tez naapa),
sentence-chunk, MP3 encode quality=9 (tez), 48kbps, result cache,
streaming endpoint (pehla sentence bante hi bajna shuru), default voice
pehle load, ek samay max 2 voice RAM mein.
POST /tts {text, speed, voice} | GET /tts-stream?text=&voice=&speed=
GET /health | GET /voices
"""
import asyncio, hashlib, json, os, re, threading, time
from collections import OrderedDict
from http.server import BaseHTTPRequestHandler, ThreadingHTTPServer
from urllib.parse import urlparse, parse_qs

import lameenc
import onnxruntime as ort
from piper import PiperVoice
from piper.config import SynthesisConfig

BASE = os.path.dirname(__file__)
EDGE_VOICES = {  # professional neural voice (edge-tts), Piper fallback ke saath
    # Manish ki 5 human voice (20 Dec): 1 Madhur, 2 Madhur dheemi,
    # 3 Swara, 4 Gehra purush, 5 Naram mahila + 3 English
    "madhur": "hi-IN-MadhurNeural", "madhur_dheema": "hi-IN-MadhurNeural",
    "swara": "hi-IN-SwaraNeural", "madhur_gehra": "hi-IN-MadhurNeural",
    "swara_naram": "hi-IN-SwaraNeural",
    "pratham": "hi-IN-MadhurNeural", "priyamvada": "hi-IN-SwaraNeural",
    "rohan": "hi-IN-MadhurNeural", "amy": "en-US-AriaNeural",
    "joe": "en-US-GuyNeural", "kristin": "en-US-JennyNeural",
}
# Har voice ka apna character: pitch offset (Hz) + speed guna.
# Kokoro Hindi voice server par nahi chal sakti (20 Dec naapa: RAM
# 546-688MB, Render free sirf 512MB) — isliye Voice 4/5 edge neural
# se alag andaaz mein bani hain, naam bhi alag sach rakha hai.
VOICE_TWEAK = {
    "madhur": (0, 1.0), "madhur_dheema": (-2, 0.92),
    "swara": (0, 1.0), "madhur_gehra": (-11, 0.96),
    "swara_naram": (+7, 0.97),
}
VOICES = {
    "swara":      {"file": "hi_IN-priyamvada-medium.onnx", "name": "Voice 3 — Swara",      "gender": "female", "language": "Hindi",   "lang_code": "hi-IN"},
    "madhur":     {"file": "hi_IN-pratham-medium.onnx",    "name": "Voice 1 — Madhur Teacher",     "gender": "male",   "language": "Hindi",   "lang_code": "hi-IN"},
    "pratham":    {"file": "hi_IN-pratham-medium.onnx",    "name": "Pratham",    "gender": "male",   "language": "Hindi",   "lang_code": "hi-IN"},
    "priyamvada": {"file": "hi_IN-priyamvada-medium.onnx", "name": "Priyamvada", "gender": "female", "language": "Hindi",   "lang_code": "hi-IN"},
    "rohan":      {"file": "hi_IN-rohan-medium.onnx",      "name": "Rohan",      "gender": "male",   "language": "Hindi",   "lang_code": "hi-IN"},
    "madhur_dheema": {"file": "hi_IN-pratham-medium.onnx", "name": "Voice 2 — Madhur Dheemi", "gender": "male", "language": "Hindi", "lang_code": "hi-IN"},
    "madhur_gehra":  {"file": "hi_IN-rohan-medium.onnx",   "name": "Voice 4 — Gehra Purush",  "gender": "male", "language": "Hindi", "lang_code": "hi-IN"},
    "swara_naram":   {"file": "hi_IN-priyamvada-medium.onnx","name": "Voice 5 — Naram Mahila","gender": "female","language": "Hindi", "lang_code": "hi-IN"},
    "amy":        {"file": "en_US-amy-low.onnx",           "name": "Amy",        "gender": "female", "language": "English", "lang_code": "en-US"},
    "joe":        {"file": "en_US-joe-medium.onnx",        "name": "Joe",        "gender": "male",   "language": "English", "lang_code": "en-US"},
    "kristin":    {"file": "en_US-kristin-medium.onnx",    "name": "Kristin",    "gender": "female", "language": "English", "lang_code": "en-US"},
}
DEFAULT_VOICE = "madhur"  # Manish ka chuna male teacher voice
PORT = int(os.environ.get("PORT", "10000"))
MAX_CHARS = int(os.environ.get("MAX_CHARS", "60000"))
MAX_LOADED_VOICES = 2          # Render free RAM 512MB surakshit
CACHE_MAX_BYTES = 64 * 1024 * 1024
_loaded = OrderedDict()        # voice_id -> PiperVoice (LRU)
_cache = OrderedDict()         # key -> mp3 bytes (LRU)
_cache_bytes = 0
_lock = threading.Lock()       # ek samay ek generation — chhota CPU surakshit

def get_voice(voice_id=DEFAULT_VOICE):
    if voice_id not in VOICES:
        raise ValueError(f"voice '{voice_id}' nahi hai. Chun sakte ho: {', '.join(VOICES)}")
    if voice_id in _loaded:
        _loaded.move_to_end(voice_id)
        return _loaded[voice_id]
    path = os.path.join(BASE, "voices", VOICES[voice_id]["file"])
    voice = PiperVoice.load(path)
    # Thread=1: Render free ke chhote CPU par zyada thread ulta dheema karta hai
    so = ort.SessionOptions()
    so.intra_op_num_threads = 1
    so.inter_op_num_threads = 1
    so.graph_optimization_level = ort.GraphOptimizationLevel.ORT_ENABLE_ALL
    voice.session = ort.InferenceSession(path, sess_options=so,
                                         providers=["CPUExecutionProvider"])
    _loaded[voice_id] = voice
    while len(_loaded) > MAX_LOADED_VOICES:
        _loaded.popitem(last=False)
    return voice

def voice_list():
    return [{"id": vid, "name": v["name"], "gender": v["gender"],
             "language": v["language"], "lang_code": v["lang_code"],
             "default": vid == DEFAULT_VOICE} for vid, v in VOICES.items()]

def split_chunks(text, limit=220):
    """Sentence-wise chunk (tez + streaming ke liye), chhote sentence jodo."""
    parts = [p.strip() for p in re.split(r"(?<=[।.!?])\s+", text.strip()) if p.strip()]
    chunks, cur = [], ""
    for p in parts:
        if len(cur) + len(p) + 1 > limit and cur:
            chunks.append(cur); cur = p
        else:
            cur = (cur + " " + p).strip()
    if cur:
        chunks.append(cur)
    return chunks or [text.strip()]

def _encode(pcm, rate):
    enc = lameenc.Encoder()
    enc.set_bit_rate(48); enc.set_in_sample_rate(rate)
    enc.set_channels(1); enc.set_quality(9)  # 9 = sabse tez encode
    return enc.encode(bytes(pcm)) + enc.flush()

EDGE_TIMEOUT = float(os.environ.get("EDGE_TIMEOUT", "25"))  # pehla audio itne sec mein na aaye to Piper

def _edge_rate(speed):
    pct = int(round((max(0.5, min(2.0, speed)) - 1.0) * 100))
    return f"{pct:+d}%"

_MP3_BITRATES = {  # MPEG Layer III bitrate table (kbps), index 1-14
    1: [32,40,48,56,64,80,96,112,128,160,192,224,256,320],
    2: [8,16,24,32,40,48,56,64,80,96,112,128,144,160],
    0: [8,16,24,32,40,48,56,64,80,96,112,128,144,160],
}
_MP3_RATES = {3: [44100,48000,32000], 2: [22050,24000,16000], 0: [11025,12000,8000]}

def _mp3_trim(mp3, start_sec, end_sec):
    """MP3 ko bolne wale hisse tak kaato. Edge har hisse ke aage-peeche
    ~0.2s + ~1s khaali chuppi deta hai (18 Dec naapa: 5.09s hisse mein
    asal bolna sirf 3.54s tak) — yahi lambi dead-air voice ko boring aur
    dheema banati thi. Frame parse na ho to asal audio waisa hi do."""
    frames, i, t = [], 0, 0.0
    while i + 4 <= len(mp3):
        if mp3[i] != 0xFF or (mp3[i+1] & 0xE0) != 0xE0:
            i += 1; continue
        ver = (mp3[i+1] >> 3) & 3
        layer = (mp3[i+1] >> 1) & 3
        br_idx, sr_idx = (mp3[i+2] >> 4) & 15, (mp3[i+2] >> 2) & 3
        pad = (mp3[i+2] >> 1) & 1
        if ver == 1 or layer != 1 or br_idx in (0, 15) or sr_idx == 3:
            i += 1; continue
        br = _MP3_BITRATES[ver if ver in _MP3_BITRATES else 0][br_idx-1] * 1000
        sr = _MP3_RATES[ver][sr_idx]
        spf = 1152 if ver == 3 else 576  # samples per frame, Layer III
        size = (spf // 8) * br // sr + pad
        if size < 4 or i + size > len(mp3):
            break
        frames.append((i, size, t, spf / sr)); t += spf / sr; i += size
    if not frames or end_sec <= start_sec:
        return mp3
    keep = [mp3[o:o+s] for o, s, ft, fd in frames
            if ft + fd > start_sec and ft < end_sec]
    return b"".join(keep) if keep else mp3

async def _edge_collect(text, speed, voice_id, pitch="+0Hz", volume="+0%"):
    import edge_tts
    out, first, last_end = bytearray(), None, None
    kwargs = dict(rate=_edge_rate(speed), pitch=pitch, volume=volume,
                  connect_timeout=10, receive_timeout=60, max_retries=1)
    try:
        comm = edge_tts.Communicate(text, EDGE_VOICES[voice_id],
                                    boundary="WordBoundary", **kwargs)
    except TypeError:  # purana edge-tts: boundary param nahi hai
        comm = edge_tts.Communicate(text, EDGE_VOICES[voice_id], **kwargs)
    async for msg in comm.stream():
        if msg["type"] == "audio":
            out += msg["data"]
        elif msg["type"] in ("WordBoundary", "SentenceBoundary"):
            off = msg.get("offset", 0) / 1e7  # 100-nanosecond unit -> second
            dur = msg.get("duration", 0) / 1e7
            if first is None:
                first = off
            last_end = max(last_end or 0, off + dur)
    if len(out) < 500:
        raise RuntimeError("edge-tts se audio nahi aaya")
    if first is not None and last_end:
        # Bolne se 0.03s pehle se, khatam hone ke 0.10s baad tak rakho —
        # baaki khaali chuppi kaato, rukna hum apna socha hua jodte hain.
        return _mp3_trim(bytes(out), max(0.0, first - 0.03), last_end + 0.10)
    return bytes(out)

# Teacher prosody HUMAN v4 (20 Dec, Manish: "voice ka setting wahi rehna
# chahiye, sirf voice ko human type ka voice banao, setting wagair wahi"):
# setting bilkul wahi (default Madhur, 8 voice, pause ka dhancha wahi),
# sirf awaaz aur zyada insaan jaisi:
# - Har hisse mein halki deterministic aniyamitata (pitch ±2Hz, speed
#   ±1.5%, volume ±2%, rukna ±0.04s) — insaan har vaakya bilkul ek
#   jaisa nahi bolta, yahi robot-apan khatm karta hai.
# - Sawaal: shuru halka tez, ant dheere + pitch sabse uncha + volume
#   halka zyada — teacher dhyaan kheenchta hai.
# - Jawaab: shuru saaf aur dheere, phir lay settle, pitch/volume
#   dheere-dheere neeche — yaad baithta hai.
# - Ank/saal wala hissa extra dheere + halka zor — saaf sunai de.
# Neeche PRO v3 ke niyam bhi wahi chalte hain.
# Teacher prosody PRO v3 (18 Dec shaam, Manish: "voice pro level ka banao,
# taaki koi bhi mera plan purchase kare; boring flat bilkul nahi"):
# - Sawaal mein UTHAAN: clause-dar-clause pitch upar jaati hai, aakhiri
#   clause sabse uncha — teacher ki tarah dhyaan kheenchta hai.
# - "Sahi jawaab hai," alag halki uthaan se, phir asal jawaab SHAANT,
#   neechi pitch, dheere — taaki yaad baithe. Jawaab ke clause pitch
#   dheere-dheere neeche (natural declination), flat nahi.
# - Har sawaal mein halki deterministic variation (±2Hz) — har sawaal
#   ek hi robotic chaal mein nahi bolta, insaan jaisa lagta hai.
# - Ank/saal/taareekh wale hisse extra dheere — shabd saaf sunai dein.
# - Sawaal ke baad 0.75s sochne ka rukna, jawaab ke baad 0.55s — student
#   ko sochne aur yaad karne ka samay milta hai, ghadi-ghadi nahi bhagta.
# - Screen ke nishan (* # emoji URL) awaaz mein nahi bolte.
# Profile per voice: male (Madhur) ki pitch range female (Swara) se alag
# rakhi hai taaki dono natural lagein, nakli uncha-neecha na lage.
# (speed guna, pitch Hz, volume %, baad mein chuppi second)
_PROFILES = {
    "male": {    # Madhur / Guy
        "num":     (0.96, +5,  +6,  0.22),
        "q":       (0.98, +11, +10, 0.75),
        "a_intro": (0.95, +2,  +4,  0.12),
        "a":       (0.90, -4,  +2,  0.55),
        "other":   (0.97, 0,   0,   0.30),
    },
    "female": {  # Swara / Aria / Jenny — awaaz Madhur se halki aati hai
        # (naapa: mean -22dB banam -17.5dB), isliye volume upar rakha hai
        # taaki dono voice ek barabar zor se sunai dein, phone par dabey nahi.
        "num":     (0.96, +4,  +26, 0.22),
        "q":       (0.98, +9,  +30, 0.75),
        "a_intro": (0.95, +2,  +24, 0.12),
        "a":       (0.90, -3,  +22, 0.55),
        "other":   (0.97, 0,   +20, 0.30),
    },
}
_FEMALE_EDGE = {"swara", "swara_naram", "priyamvada", "amy", "kristin"}
_NUM_RE = re.compile(r"^(सवाल|प्रश्न|Question)\s+\S+[।.]?$", re.I)
_ANS_RE = re.compile(r"^(सही जवाब|जवाब|उत्तर|Answer)\b\s*(है|is)?\s*[,，:：]?\s*", re.I)
_DIGIT_RE = re.compile(r"[0-9०-९]")
_Q_VARIATION = (0, 2, -1, 1)  # har sawaal ki halki alag uthaan (Hz)

def _speech_clean(text):
    """Screen wale nishan hatao taaki awaaz mein faltu na bole."""
    t = re.sub(r"https?://\S+", " ", text)
    t = re.sub(r"[*#`~_>|\\]", " ", t)
    t = re.sub(r"[\U0001F000-\U0001FAFF☀-➿️]", " ", t)
    t = t.replace("—", ", ").replace("–", ", ").replace(" - ", ", ")
    t = re.sub(r"([।.!?])\1+", r"\1", t)
    return re.sub(r"\s+", " ", t).strip()

def _clauses(s, limit):
    """Lambi line ko comma par todo — saans natural, contour milega."""
    if len(s) <= limit:
        return [s]
    out, cur = [], ""
    for piece in re.split(r"(?<=[,;])\s+", s):
        if cur and len(cur) + len(piece) + 1 > limit:
            out.append(cur); cur = piece
        else:
            cur = (cur + " " + piece).strip()
    if cur:
        out.append(cur)
    return out

def _prosody_segments(text):
    """Text ko (hissa, kism, clause_index, clause_kul, sawaal_index) mein
    baanto. Kism: num / q / a_intro / a / other."""
    text = _speech_clean(text)
    sents = [s.strip() for s in re.split(r"(?<=[।.!?])\s+", text) if s.strip()]
    segs, in_answer, q_idx = [], False, -1
    for s in sents:
        if _NUM_RE.match(s):
            segs.append((s, "num", 0, 1, q_idx)); in_answer = False
        elif s.endswith("?"):
            q_idx += 1; in_answer = False
            cls = _clauses(s, 60)
            for i, c in enumerate(cls):
                segs.append((c, "q", i, len(cls), q_idx))
        elif _ANS_RE.match(s):
            in_answer = True
            m = _ANS_RE.match(s)
            intro, rest = s[:m.end()].strip(" ,"), s[m.end():].strip()
            if rest:
                segs.append((intro + ",", "a_intro", 0, 1, q_idx))
                cls = _clauses(rest, 80)
                for i, c in enumerate(cls):
                    segs.append((c, "a", i, len(cls), q_idx))
            else:
                segs.append((s, "a", 0, 1, q_idx))
        elif in_answer:
            cls = _clauses(s, 80)
            for i, c in enumerate(cls):
                segs.append((c, "a", i, len(cls), q_idx))
        else:
            cls = _clauses(s, 120)
            for i, c in enumerate(cls):
                segs.append((c, "other", i, len(cls), q_idx))
    return segs or [(text, "other", 0, 1, 0)]

def _jitter(seg, q_idx, ci):
    """Insaan jaisi halki aniyamitata — wahi text par wahi lay (deterministic),
    lekin har hissa ek jaisa robot nahi. (pitch Hz, speed guna, volume %, rukna s)"""
    h = int(hashlib.md5(f"{q_idx}|{ci}|{seg}".encode()).hexdigest()[:8], 16)
    return ((h % 5) - 2,                 # pitch -2..+2 Hz
            ((h >> 3) % 31 - 15) / 1000,  # speed -1.5%..+1.5%
            ((h >> 8) % 5) - 2,           # volume -2..+2 %
            ((h >> 13) % 9 - 4) / 100)    # rukna -0.04..+0.04 s

def _seg_prosody(seg, kind, ci, ctot, q_idx, voice_id):
    """Ek hisse ki (speed guna, pitch, volume, chuppi) — contour ke saath."""
    prof = _PROFILES["female" if voice_id in _FEMALE_EDGE else "male"]
    mul, pitch, vol, pause = prof[kind]
    frac = ci / max(1, ctot - 1) if ctot > 1 else 1.0  # 0=shuru, 1=ant
    if ctot > 1 and ci < ctot - 1:
        pause = 0.14  # clause ke beech chhoti saans, poora rukna nahi
    if kind == "q":
        # Uthaan: pehla clause halka, aakhiri sabse uncha; ant dheere,
        # halka zor — teacher sawaal ke ant par dhyaan kheenchta hai
        pitch += round(-5 + 6 * frac) if ctot > 1 else 2
        pitch += _Q_VARIATION[max(0, q_idx) % len(_Q_VARIATION)]
        mul += 0.02 * (1 - frac) - 0.03 * frac
        vol += round(3 * frac)
    elif kind == "a":
        # Declination: jawaab shuru saaf/dheere, phir shaant hota jata hai
        if ctot > 1:
            pitch += round(2 - 5 * frac)
            vol += round(2 - 3 * frac)
        mul += -0.02 * (1 - frac) + 0.01 * frac
    elif kind == "num":
        pitch += 1  # "सवाल तीन" halki uthaan se, dhyaan jaye
    if _DIGIT_RE.search(seg):
        mul *= 0.93  # saal/ank saaf sunai dein
        vol += 2     # ank par halka zor
    jp, jm, jv, jpause = _jitter(seg, q_idx, ci)
    if kind != "num":  # number ki lay pakki rakho, baaki insaan jaisi
        pitch += jp; mul += jm; vol += jv
    pause = max(0.08, pause + jpause)
    tp, tm = VOICE_TWEAK.get(voice_id, (0, 1.0))
    return mul * tm, f"{pitch + tp:+d}Hz", f"{vol:+d}%", round(pause, 2)

_silence_cache = {}
def _silence_mp3(sec):
    if sec not in _silence_cache:
        enc = lameenc.Encoder()
        enc.set_bit_rate(48); enc.set_in_sample_rate(24000)
        enc.set_channels(1); enc.set_quality(5)
        _silence_cache[sec] = enc.encode(b"\x00\x00" * int(24000 * sec)) + enc.flush()
    return _silence_cache[sec]

async def _edge_teacher(text, speed, voice_id):
    segs = _prosody_segments(text)
    sem = asyncio.Semaphore(6)  # ek saath 6 hisse — tez, server par bojh nahi
    async def one(seg, kind, ci, ctot, q_idx):
        mul, pitch, vol, _pause = _seg_prosody(seg, kind, ci, ctot, q_idx, voice_id)
        async with sem:
            return await _edge_collect(seg, speed * mul, voice_id, pitch, vol)
    parts = await asyncio.gather(*(one(*s) for s in segs))
    out = bytearray()
    for (seg, kind, ci, ctot, q_idx), part in zip(segs, parts):
        out += part
        out += _silence_mp3(_seg_prosody(seg, kind, ci, ctot, q_idx, voice_id)[3])
    return bytes(out)

def edge_mp3(text, speed, voice_id):
    """Professional teacher voice try karo; fail ho to None (Piper fallback)."""
    if voice_id not in EDGE_VOICES or os.environ.get("EDGE_OFF"):
        return None
    try:
        return asyncio.run(asyncio.wait_for(_edge_teacher(text, speed, voice_id),
                                            timeout=EDGE_TIMEOUT + len(text) / 40))
    except Exception as e:
        print(f"edge-tts fail ({voice_id}): {type(e).__name__} — Piper fallback", flush=True)
        return None

def synth_chunks_mp3(text, speed=1.0, voice_id=DEFAULT_VOICE):
    """Har chunk ka MP3 tukda yield karo — streaming mein pehla tukda turant."""
    voice = get_voice(voice_id)
    cfg = SynthesisConfig(length_scale=1.0 / max(0.5, min(2.0, speed)))
    rate = voice.config.sample_rate
    with _lock:
        for chunk in split_chunks(text):
            pcm = bytearray()
            for audio in voice.synthesize(chunk, syn_config=cfg):
                pcm += audio.audio_int16_bytes
            pcm += b"\x00\x00" * int(rate * 0.3)  # sawaal-jawaab beech chuppi
            yield _encode(pcm, rate)

def synth_teacher_piper(text, speed, voice_id):
    """Piper fallback par bhi teacher chaal: hisse-wise speed + rukna,
    taaki edge fail ho to bhi voice flat boring na lage."""
    voice = get_voice(voice_id)
    rate = voice.config.sample_rate
    out = bytearray()
    with _lock:
        for seg, kind, ci, ctot, q_idx in _prosody_segments(text):
            mul, _pitch, _vol, pause = _seg_prosody(seg, kind, ci, ctot, q_idx, voice_id)
            cfg = SynthesisConfig(length_scale=1.0 / max(0.5, min(2.0, speed * mul)))
            pcm = bytearray()
            for audio in voice.synthesize(seg, syn_config=cfg):
                pcm += audio.audio_int16_bytes
            pcm += b"\x00\x00" * int(rate * pause)
            out += _encode(pcm, rate)
    return bytes(out)

def text_to_mp3(text, speed=1.0, voice_id=DEFAULT_VOICE):
    global _cache_bytes
    key = hashlib.sha256(f"teacher5human|{voice_id}|{speed}|{text}".encode()).hexdigest()
    if key in _cache:
        _cache.move_to_end(key)
        return _cache[key], True, "cache"
    mp3 = edge_mp3(text, speed, voice_id)
    engine = "edge"
    if mp3 is None:
        mp3 = synth_teacher_piper(text, speed, voice_id); engine = "piper"
    if len(mp3) <= CACHE_MAX_BYTES:
        _cache[key] = mp3; _cache_bytes += len(mp3)
        while _cache_bytes > CACHE_MAX_BYTES and len(_cache) > 1:
            _, old = _cache.popitem(last=False)
            _cache_bytes -= len(old)
    return mp3, False, engine

def stream_mp3(text, speed, voice_id):
    """Streaming: har chunk pehle edge professional voice, fail to Piper wahi chunk."""
    for chunk in split_chunks(text):
        mp3 = edge_mp3(chunk, speed, voice_id)
        if mp3 is None:
            mp3 = synth_teacher_piper(chunk, speed, voice_id)
        yield mp3

# ---------- YouTube link -> transcript -> sawaal-jawaab ----------
# Do raaste, ek fail ho to dusra:
# 1) Invidious public instance (caption wahan ke server se aata hai,
#    isliye Render jaise cloud IP par YouTube ka 403/bot-block nahi
#    lagta — 18 Dec ko live test mein yt-dlp Render par 403 kha gaya,
#    Invidious se wahi video ka Hindi caption mila, 32 sawaal bane).
# 2) yt-dlp seedha YouTube se (local/ghar ke IP par chalta hai).
# Caption Hindi pehle, phir English. Master ki extra baat
# (comment/share/like/namaste) hata kar sawaal-jawaab hisse.
# Card/API key/cookies nahi. Sach seema: kuch video par caption hota
# hi nahi, aur public instance kabhi band bhi ho sakta hai — tab sach
# error jayega, jhootha sawaal nahi banega.
import subprocess, tempfile, glob as _glob
import urllib.request, urllib.error
from urllib.parse import urljoin

_YT_ID = re.compile(r"(?:youtube\.com/(?:watch\?v=|live/|shorts/|embed/)|youtu\.be/)([A-Za-z0-9_-]{6,20})")
_JUNK = re.compile(
    r"कमेंट|शेयर कर|लाइक कर|सब्सक्राइब|WhatsApp|Telegram|स्टेटस|नमस्ते|स्वागत है|"
    r"देख पा रहे|सुन पा रहे|यस लिख|चैलेंज एक्सेप्ट|जोश|पोल में|नोट्स मिल|"
    r"comment|share kar|like kar|subscribe", re.I)
_QSTART = re.compile(r"(?:प्रश्न है|अगला क्वेश्चन|अगला प्रश्न|सवाल है|क्वेश्चन है)\s*(?:बच्चों|कि)?\s*")

def _yt_video_id(url):
    m = _YT_ID.search(url or "")
    if not m:
        raise ValueError("ye YouTube link nahi lagta — sahi link chipkao")
    return m.group(1)

_UA = ("Mozilla/5.0 (Windows NT 10.0; Win64; x64) AppleWebKit/537.36 "
       "(KHTML, like Gecko) Chrome/131.0.0.0 Safari/537.36")
# 18 Dec ko test mein chala hua instance pehle; baaki backup.
_INVIDIOUS_SEED = [
    "https://yt.chocolatemoo53.com",
    "https://inv.nadeko.net",
    "https://invidious.nerdvpn.de",
    "https://invidious.tiekoetter.com",
]

def _http_get(url, timeout=20):
    req = urllib.request.Request(url, headers={"User-Agent": _UA})
    with urllib.request.urlopen(req, timeout=timeout) as resp:
        return resp.read()

def _invidious_instances():
    """Seed + api.invidious.io ki taaza list (https wale), dohra hata kar."""
    out = list(_INVIDIOUS_SEED)
    env = os.environ.get("INVIDIOUS_INSTANCES", "")
    for u in env.split(","):
        u = u.strip().rstrip("/")
        if u and u not in out:
            out.insert(0, u)
    try:
        data = json.loads(_http_get("https://api.invidious.io/instances.json",
                                    timeout=10))
        for _name, info in data:
            uri = (info.get("uri") or "").rstrip("/")
            if info.get("type") == "https" and uri and uri not in out:
                out.append(uri)
    except Exception:
        pass  # list na mile to seed hi kaafi hai
    return out[:8]

def _parse_vtt(raw):
    """WebVTT (auto-caption rolling wala) -> saaf ek-line transcript."""
    text = raw.decode("utf-8", "replace") if isinstance(raw, bytes) else raw
    lines = []
    for line in text.splitlines():
        line = line.strip()
        if (not line or "-->" in line
                or line.startswith(("WEBVTT", "Kind:", "Language:", "NOTE"))):
            continue
        line = re.sub(r"<[^>]+>", "", line).strip()
        if line and not re.fullmatch(r"\d+", line):
            lines.append(line)
    out = []
    for line in lines:  # rolling caption: agla pichhle ka extension hota hai
        if out and (line.startswith(out[-1]) or out[-1].startswith(line)):
            if len(line) > len(out[-1]):
                out[-1] = line
            continue
        if out and line == out[-1]:
            continue
        out.append(line)
    return " ".join(" ".join(out).split())

def _fetch_transcript_invidious(video_id):
    """Invidious instance se caption. (text, lang, title, dur, source)"""
    errors = []
    for base in _invidious_instances():
        try:
            data = json.loads(_http_get(f"{base}/api/v1/captions/{video_id}",
                                        timeout=15))
            caps = data.get("captions") or []
            if not caps:
                errors.append(f"{base}: caption list khaali")
                continue
            caps.sort(key=lambda c: (0 if (c.get("languageCode") or "")
                                     .startswith("hi") else 1))
            cap = caps[0]
            lang = "hi" if (cap.get("languageCode") or "").startswith("hi") else "en"
            raw = _http_get(urljoin(base + "/", cap["url"]), timeout=40)
            full = _parse_vtt(raw)
            if len(full) < 200:
                errors.append(f"{base}: transcript bahut chhota")
                continue
            title, dur = "", 0
            try:
                meta = json.loads(_http_get(
                    f"{base}/api/v1/videos/{video_id}"
                    "?fields=title,lengthSeconds", timeout=15))
                title = (meta.get("title") or "").strip()
                dur = float(meta.get("lengthSeconds") or 0)
            except Exception:
                pass
            host = urlparse(base).netloc
            return full, lang, title, dur, f"invidious:{host}"
        except Exception as e:
            errors.append(f"{base}: {type(e).__name__}")
    raise RuntimeError("Invidious se caption nahi mila (" +
                       "; ".join(errors[:4]) + ")")

def _fetch_transcript_ytdlp(video_id):
    """yt-dlp se caption json3 lao. (text, language, title, duration_sec)"""
    with tempfile.TemporaryDirectory() as td:
        import sys
        cmd = [sys.executable, "-m", "yt_dlp", "--skip-download",
               "--write-subs", "--write-auto-subs",
               "--sub-langs", "hi,hi-IN,en,en-IN", "--sub-format", "json3",
               "--no-playlist", "--socket-timeout", "30", "--no-simulate",
               "--print", "%(title)s\t%(duration)s",
               "-o", os.path.join(td, "sub.%(ext)s"),
               f"https://www.youtube.com/watch?v={video_id}"]
        if os.environ.get("YT_NO_CHECK_CERT"):
            cmd.insert(3, "--no-check-certificates")
        p = subprocess.run(cmd, capture_output=True, text=True, timeout=240)
        files = sorted(_glob.glob(os.path.join(td, "sub.*.json3")))
        if not files:
            err = (p.stderr or p.stdout or "")[-400:]
            raise RuntimeError("is video ka caption/transcript nahi mila. "
                               "Video mein caption band ho sakta hai, ya YouTube ne server roka hai. " + err)
        # Hindi pehle
        files.sort(key=lambda f: (0 if ".hi" in f else 1, f))
        path = files[0]
        lang = "hi" if ".hi" in path else "en"
        data = json.load(open(path, encoding="utf-8"))
        texts, dur = [], 0
        for e in data.get("events", []):
            dur = max(dur, (e.get("tStartMs", 0) + e.get("dDurationMs", 0)) / 1000)
            for s in e.get("segs", []) or []:
                if s.get("utf8"):
                    texts.append(s["utf8"])
        full = " ".join("".join(texts).split())
        title, vdur = "", dur
        for line in (p.stdout or "").splitlines():
            if "\t" in line:
                title, _, d = line.partition("\t")
                try:
                    vdur = float(d) or dur
                except ValueError:
                    pass
        if len(full) < 200:
            raise RuntimeError("transcript bahut chhota mila — is video se sawaal nahi ban sakta")
        return full, lang, title.strip(), vdur

def _fetch_transcript(video_id):
    """Pehle Invidious (cloud IP par chalta hai), fail ho to yt-dlp.
    (text, language, title, duration_sec, source)"""
    inv_msg = ""
    try:
        return _fetch_transcript_invidious(video_id)
    except Exception as e:
        inv_msg = str(e)
        print(f"invidious fail: {inv_msg} — yt-dlp try", flush=True)
    try:
        full, lang, title, dur = _fetch_transcript_ytdlp(video_id)
        return full, lang, title, dur, "yt-dlp"
    except Exception as yt_err:
        raise RuntimeError(
            "is video ka caption/transcript nahi mila. Video mein caption "
            "band ho sakta hai, ya YouTube ne server roka hai. "
            f"[invidious: {inv_msg[:250]}] [yt-dlp: {str(yt_err)[:250]}]")

def _clean_answer(a):
    a = re.sub(r"\[.*?\]", "", a)
    a = re.sub(r"^(तो बच्चों|बच्चों|तो|यानी कि|बिल्कुल सही बात है[।,]?\s*)+", "", a.strip())
    a = re.sub(r"ऑप्शन नंबर [एबीसीडीABCD][।,]?\s*$", "", a).strip()
    return a

def transcript_to_qa(full):
    """Transcript se sawaal-jawaab hisse. Pehle 'प्रश्न है' wale pakke hisse,
    na milein to '?' wale sawaal + agla jawaab. Extra baat hatao."""
    qa, seen = [], set()
    parts = _QSTART.split(full)
    for part in parts[1:]:
        part = part.strip()
        m = re.search(r"[?।]", part)
        if not m or m.start() < 8 or m.start() > 260:
            continue
        q = part[:m.start() + 1].strip()
        rest = part[m.start() + 1:].strip()
        # jawaab: agle 1-2 sentence, junk/agle sawaal se pehle tak
        sents = [s.strip() for s in re.split(r"(?<=[।?])\s+", rest) if s.strip()]
        ans_parts = []
        for s in sents[:3]:
            if _JUNK.search(s) or _QSTART.search(s):
                break
            if "?" in s or "बताइए" in s or "बताओ" in s:
                continue  # sawaal dohrana jawaab nahi hai
            ans_parts.append(s)
            if len(" ".join(ans_parts)) > 160:
                break
        a = _clean_answer(" ".join(ans_parts))
        key = q[:60]
        if a and len(a) > 3 and key not in seen and not _JUNK.search(q):
            seen.add(key)
            qa.append({"q": q, "a": a[:400]})
    if len(qa) < 5:  # pakke hisse kam — '?' wala rasta
        sents = [s.strip() for s in re.split(r"(?<=[।?])\s+", full) if len(s.strip()) > 8]
        for i, s in enumerate(sents):
            if "?" not in s or len(s) > 220 or _JUNK.search(s):
                continue
            ans = ""
            for nxt in sents[i + 1:i + 3]:
                if _JUNK.search(nxt) or "?" in nxt:
                    break
                ans = (ans + " " + nxt).strip()
                if len(ans) > 160:
                    break
            a = _clean_answer(ans)
            key = s[:60]
            if a and len(a) > 3 and key not in seen:
                seen.add(key)
                qa.append({"q": s, "a": a[:400]})
    return qa

def youtube_qa(url):
    vid = _yt_video_id(url)
    full, lang, title, dur, source = _fetch_transcript(vid)
    qa = transcript_to_qa(full)
    text = "\n".join(f"सवाल। {x['q']} जवाब। {x['a']}" for x in qa)
    return {"ok": True, "video_id": vid, "title": title, "source": source,
            "duration_seconds": int(dur), "language": lang,
            "transcript_chars": len(full), "sawaal_count": len(qa),
            "qa": qa, "text": text,
            "note": "Caption se bana hai — kuch shabd galat ho sakte hain, "
                    "sawaal-jawaab sunne se pehle ek baar dekh lo."}

def _check(text, voice_id):
    if not text:
        raise ValueError("text khaali hai")
    if len(text) > MAX_CHARS:
        raise ValueError(f"text bahut bada hai (max {MAX_CHARS} akshar), Part mein bhejo")
    if voice_id not in VOICES:
        raise ValueError(f"voice '{voice_id}' nahi hai. Chun sakte ho: {', '.join(VOICES)}")

class Handler(BaseHTTPRequestHandler):
    protocol_version = "HTTP/1.1"
    def _cors(self):
        self.send_header("Access-Control-Allow-Origin", "*")
        self.send_header("Access-Control-Allow-Methods", "GET, POST, OPTIONS")
        self.send_header("Access-Control-Allow-Headers", "Content-Type")
    def _json(self, code, obj):
        body = json.dumps(obj).encode()
        self.send_response(code); self._cors()
        self.send_header("Content-Type", "application/json")
        self.send_header("Content-Length", str(len(body)))
        self.end_headers(); self.wfile.write(body)
    def do_OPTIONS(self):
        self.send_response(204); self._cors()
        self.send_header("Content-Length", "0"); self.end_headers()
    def do_GET(self):
        u = urlparse(self.path)
        if u.path in ("/", "/health"):
            self._json(200, {"ok": True, "service": "padhai-audio-tts",
                             "default_voice": DEFAULT_VOICE, "voices": voice_list(),
                             "max_chars": MAX_CHARS})
        elif u.path == "/voices":
            self._json(200, {"ok": True, "default_voice": DEFAULT_VOICE,
                             "voices": voice_list()})
        elif u.path == "/tts-stream":
            q = parse_qs(u.query)
            text = (q.get("text", [""])[0]).strip()
            voice_id = (q.get("voice", [DEFAULT_VOICE])[0]).strip().lower()
            try:
                speed = float(q.get("speed", ["1.0"])[0])
                _check(text, voice_id)
            except Exception as e:
                self._json(400, {"ok": False, "error": str(e)}); return
            self.send_response(200); self._cors()
            self.send_header("Content-Type", "audio/mpeg")
            self.send_header("Transfer-Encoding", "chunked")
            self.send_header("X-Voice", voice_id)
            self.end_headers()
            try:
                for part in stream_mp3(text, speed, voice_id):
                    self.wfile.write(b"%X\r\n" % len(part) + part + b"\r\n")
                    self.wfile.flush()
                self.wfile.write(b"0\r\n\r\n")
            except (BrokenPipeError, ConnectionResetError):
                pass
        else:
            self._json(404, {"ok": False, "error": "ye raasta nahi hai"})
    def do_POST(self):
        if urlparse(self.path).path == "/youtube-qa":
            try:
                data = json.loads(self.rfile.read(int(self.headers.get("Content-Length", 0))))
                self._json(200, youtube_qa((data.get("url") or "").strip()))
            except Exception as e:
                self._json(400, {"ok": False, "error": str(e)[:600]})
            return
        if urlparse(self.path).path != "/tts":
            self._json(404, {"ok": False, "error": "ye raasta nahi hai"}); return
        try:
            data = json.loads(self.rfile.read(int(self.headers.get("Content-Length", 0))))
            text = (data.get("text") or "").strip()
            speed = float(data.get("speed") or 1.0)
            voice_id = (data.get("voice") or DEFAULT_VOICE).strip().lower()
            _check(text, voice_id)
            t0 = time.time()
            mp3, cached, engine = text_to_mp3(text, speed, voice_id)
            self.send_response(200); self._cors()
            self.send_header("Content-Type", "audio/mpeg")
            self.send_header("Content-Length", str(len(mp3)))
            self.send_header("X-Voice", voice_id)
            self.send_header("X-Engine", engine)
            self.send_header("X-Cached", "1" if cached else "0")
            self.send_header("X-Generation-Seconds", f"{time.time()-t0:.1f}")
            self.end_headers(); self.wfile.write(mp3)
        except Exception as e:
            self._json(400, {"ok": False, "error": str(e)})
    def log_message(self, *a):
        pass

if __name__ == "__main__":
    get_voice(DEFAULT_VOICE)  # default pehle load, pehli request tez
    print(f"Padhai Audio TTS server port {PORT} par chalu, voices: {', '.join(VOICES)}", flush=True)
    ThreadingHTTPServer(("0.0.0.0", PORT), Handler).serve_forever()
