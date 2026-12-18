"""Padhai Audio TTS server — student ka sawaal-jawaab text lo, MP3 do.
Voices (Piper, offline neural, free, bina API key/card):
  pratham    — Hindi, male
  priyamvada — Hindi, female
  amy        — English, female
Phone ki voice par nirbhar nahi — audio server par banta hai.
POST /tts {text, speed, voice}  |  GET /health  |  GET /voices
"""
import io, json, os, re, struct, threading, time, wave
from http.server import BaseHTTPRequestHandler, ThreadingHTTPServer

import lameenc
from piper import PiperVoice

BASE = os.path.dirname(__file__)
VOICES = {
    "pratham":    {"file": "hi_IN-pratham-medium.onnx",    "name": "Pratham",    "gender": "male",   "language": "Hindi",   "lang_code": "hi-IN"},
    "priyamvada": {"file": "hi_IN-priyamvada-medium.onnx", "name": "Priyamvada", "gender": "female", "language": "Hindi",   "lang_code": "hi-IN"},
    "amy":        {"file": "en_US-amy-medium.onnx",        "name": "Amy",        "gender": "female", "language": "English", "lang_code": "en-US"},
}
DEFAULT_VOICE = "pratham"
PORT = int(os.environ.get("PORT", "10000"))
MAX_CHARS = int(os.environ.get("MAX_CHARS", "60000"))  # ~2 ghante audio tak ek baar mein
_loaded = {}
_lock = threading.Lock()

def get_voice(voice_id=DEFAULT_VOICE):
    if voice_id not in VOICES:
        raise ValueError(f"voice '{voice_id}' nahi hai. Chun sakte ho: {', '.join(VOICES)}")
    if voice_id not in _loaded:
        path = os.path.join(BASE, "voices", VOICES[voice_id]["file"])
        _loaded[voice_id] = PiperVoice.load(path)
    return _loaded[voice_id]

def voice_list():
    return [{"id": vid, "name": v["name"], "gender": v["gender"],
             "language": v["language"], "lang_code": v["lang_code"],
             "default": vid == DEFAULT_VOICE} for vid, v in VOICES.items()]

def split_chunks(text, limit=400):
    parts = re.split(r"(?<=[।.!?])\s+", text.strip())
    chunks, cur = [], ""
    for p in parts:
        if len(cur) + len(p) + 1 > limit and cur:
            chunks.append(cur); cur = p
        else:
            cur = (cur + " " + p).strip()
    if cur:
        chunks.append(cur)
    return chunks

def text_to_mp3(text, speed=1.0, voice_id=DEFAULT_VOICE):
    voice = get_voice(voice_id)
    from piper.config import SynthesisConfig
    cfg = SynthesisConfig(length_scale=1.0 / max(0.5, min(2.0, speed)))
    pcm = bytearray()
    rate = voice.config.sample_rate
    with _lock:  # ek samay ek generation — free server RAM/CPU surakshit
        for chunk in split_chunks(text):
            for audio in voice.synthesize(chunk, syn_config=cfg):
                pcm += audio.audio_int16_bytes
            pcm += b"\x00\x00" * int(rate * 0.35)  # sawaal-jawaab beech chhoti chuppi
    enc = lameenc.Encoder()
    enc.set_bit_rate(64); enc.set_in_sample_rate(rate); enc.set_channels(1); enc.set_quality(5)
    return enc.encode(bytes(pcm)) + enc.flush()

class Handler(BaseHTTPRequestHandler):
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
        self.send_response(204); self._cors(); self.end_headers()
    def do_GET(self):
        if self.path in ("/", "/health"):
            self._json(200, {"ok": True, "service": "padhai-audio-tts",
                             "default_voice": DEFAULT_VOICE, "voices": voice_list(),
                             "max_chars": MAX_CHARS})
        elif self.path == "/voices":
            self._json(200, {"ok": True, "default_voice": DEFAULT_VOICE, "voices": voice_list()})
        else:
            self._json(404, {"ok": False, "error": "ye raasta nahi hai"})
    def do_POST(self):
        if self.path != "/tts":
            self._json(404, {"ok": False, "error": "ye raasta nahi hai"}); return
        try:
            data = json.loads(self.rfile.read(int(self.headers.get("Content-Length", 0))))
            text = (data.get("text") or "").strip()
            speed = float(data.get("speed") or 1.0)
            voice_id = (data.get("voice") or DEFAULT_VOICE).strip().lower()
            if not text:
                raise ValueError("text khaali hai")
            if len(text) > MAX_CHARS:
                raise ValueError(f"text bahut bada hai (max {MAX_CHARS} akshar), Part mein bhejo")
            t0 = time.time()
            mp3 = text_to_mp3(text, speed, voice_id)
            self.send_response(200); self._cors()
            self.send_header("Content-Type", "audio/mpeg")
            self.send_header("Content-Length", str(len(mp3)))
            self.send_header("X-Voice", voice_id)
            self.send_header("X-Generation-Seconds", f"{time.time()-t0:.1f}")
            self.end_headers(); self.wfile.write(mp3)
        except Exception as e:
            self._json(400, {"ok": False, "error": str(e)})
    def log_message(self, *a):
        pass

if __name__ == "__main__":
    get_voice(DEFAULT_VOICE)  # default pehle hi load, pehli request tez; baaki maang par load
    print(f"Padhai Audio TTS server port {PORT} par chalu, voices: {', '.join(VOICES)}", flush=True)
    ThreadingHTTPServer(("0.0.0.0", PORT), Handler).serve_forever()
