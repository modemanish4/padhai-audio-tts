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
    "swara": "hi-IN-SwaraNeural", "madhur": "hi-IN-MadhurNeural",
    "pratham": "hi-IN-MadhurNeural", "priyamvada": "hi-IN-SwaraNeural",
    "rohan": "hi-IN-MadhurNeural", "amy": "en-US-AriaNeural",
    "joe": "en-US-GuyNeural", "kristin": "en-US-JennyNeural",
}
VOICES = {
    "swara":      {"file": "hi_IN-priyamvada-medium.onnx", "name": "Swara",      "gender": "female", "language": "Hindi",   "lang_code": "hi-IN"},
    "madhur":     {"file": "hi_IN-pratham-medium.onnx",    "name": "Madhur",     "gender": "male",   "language": "Hindi",   "lang_code": "hi-IN"},
    "pratham":    {"file": "hi_IN-pratham-medium.onnx",    "name": "Pratham",    "gender": "male",   "language": "Hindi",   "lang_code": "hi-IN"},
    "priyamvada": {"file": "hi_IN-priyamvada-medium.onnx", "name": "Priyamvada", "gender": "female", "language": "Hindi",   "lang_code": "hi-IN"},
    "rohan":      {"file": "hi_IN-rohan-medium.onnx",      "name": "Rohan",      "gender": "male",   "language": "Hindi",   "lang_code": "hi-IN"},
    "amy":        {"file": "en_US-amy-low.onnx",           "name": "Amy",        "gender": "female", "language": "English", "lang_code": "en-US"},
    "joe":        {"file": "en_US-joe-medium.onnx",        "name": "Joe",        "gender": "male",   "language": "English", "lang_code": "en-US"},
    "kristin":    {"file": "en_US-kristin-medium.onnx",    "name": "Kristin",    "gender": "female", "language": "English", "lang_code": "en-US"},
}
DEFAULT_VOICE = "swara"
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

async def _edge_collect(text, speed, voice_id):
    import edge_tts
    out = bytearray()
    comm = edge_tts.Communicate(text, EDGE_VOICES[voice_id], rate=_edge_rate(speed),
                                connect_timeout=10, receive_timeout=60, max_retries=1)
    async for msg in comm.stream():
        if msg["type"] == "audio":
            out += msg["data"]
    if len(out) < 1000:
        raise RuntimeError("edge-tts se audio nahi aaya")
    return bytes(out)

def edge_mp3(text, speed, voice_id):
    """Professional voice try karo; fail ho to None (Piper fallback chalega)."""
    if voice_id not in EDGE_VOICES or os.environ.get("EDGE_OFF"):
        return None
    try:
        return asyncio.run(asyncio.wait_for(_edge_collect(text, speed, voice_id),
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

def text_to_mp3(text, speed=1.0, voice_id=DEFAULT_VOICE):
    global _cache_bytes
    key = hashlib.sha256(f"{voice_id}|{speed}|{text}".encode()).hexdigest()
    if key in _cache:
        _cache.move_to_end(key)
        return _cache[key], True, "cache"
    mp3 = edge_mp3(text, speed, voice_id)
    engine = "edge"
    if mp3 is None:
        mp3 = b"".join(synth_chunks_mp3(text, speed, voice_id)); engine = "piper"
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
            mp3 = b"".join(synth_chunks_mp3(chunk, speed, voice_id))
        yield mp3

# ---------- YouTube link -> transcript -> sawaal-jawaab ----------
# yt-dlp se auto/manual caption (Hindi pehle, phir English), master ki
# extra baat (comment/share/like/namaste) hata kar sawaal-jawaab hisse.
# Card/API key nahi. Sach seema: kuch video par caption hota hi nahi,
# aur cloud server ka IP YouTube kabhi rok bhi sakta hai — tab sach
# error jayega, jhootha sawaal nahi banega.
import subprocess, tempfile, glob as _glob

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

def _fetch_transcript(video_id):
    """yt-dlp se caption json3 lao. (text, language, title, duration_sec)"""
    with tempfile.TemporaryDirectory() as td:
        cmd = ["yt-dlp", "--skip-download", "--write-subs", "--write-auto-subs",
               "--sub-langs", "hi,hi-IN,en,en-IN", "--sub-format", "json3",
               "--no-playlist", "--socket-timeout", "30", "--no-simulate",
               "--print", "%(title)s\t%(duration)s",
               "-o", os.path.join(td, "sub.%(ext)s"),
               f"https://www.youtube.com/watch?v={video_id}"]
        if os.environ.get("YT_NO_CHECK_CERT"):
            cmd.insert(1, "--no-check-certificates")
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
    full, lang, title, dur = _fetch_transcript(vid)
    qa = transcript_to_qa(full)
    text = "\n".join(f"सवाल। {x['q']} जवाब। {x['a']}" for x in qa)
    return {"ok": True, "video_id": vid, "title": title,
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
