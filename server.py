"""Padhai Audio TTS server — student ka sawaal-jawaab text lo, Hindi MP3 do.
Voice: Piper hi_IN-pratham-medium (offline neural, free, bina API key/card).
Phone ki voice par nirbhar nahi — audio server par banta hai.
"""
import io, json, os, re, struct, threading, time, wave
from http.server import BaseHTTPRequestHandler, ThreadingHTTPServer

import lameenc
from piper import PiperVoice

VOICE_PATH = os.environ.get("VOICE_PATH", os.path.join(os.path.dirname(__file__), "voices", "hi_IN-pratham-medium.onnx"))
PORT = int(os.environ.get("PORT", "10000"))
MAX_CHARS = int(os.environ.get("MAX_CHARS", "60000"))  # ~2 ghante audio tak ek baar mein
_voice = None
_lock = threading.Lock()

def get_voice():
    global _voice
    if _voice is None:
        _voice = PiperVoice.load(VOICE_PATH)
    return _voice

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

def text_to_mp3(text, speed=1.0):
    voice = get_voice()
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
    def do_OPTIONS(self):
        self.send_response(204); self._cors(); self.end_headers()
    def do_GET(self):
        if self.path in ("/", "/health"):
            body = json.dumps({"ok": True, "service": "padhai-audio-tts", "voice": "hi_IN-pratham-medium", "max_chars": MAX_CHARS}).encode()
            self.send_response(200); self._cors()
            self.send_header("Content-Type", "application/json"); self.end_headers(); self.wfile.write(body)
        else:
            self.send_response(404); self._cors(); self.end_headers()
    def do_POST(self):
        if self.path != "/tts":
            self.send_response(404); self._cors(); self.end_headers(); return
        try:
            data = json.loads(self.rfile.read(int(self.headers.get("Content-Length", 0))))
            text = (data.get("text") or "").strip()
            speed = float(data.get("speed") or 1.0)
            if not text:
                raise ValueError("text khaali hai")
            if len(text) > MAX_CHARS:
                raise ValueError(f"text bahut bada hai (max {MAX_CHARS} akshar), Part mein bhejo")
            t0 = time.time()
            mp3 = text_to_mp3(text, speed)
            self.send_response(200); self._cors()
            self.send_header("Content-Type", "audio/mpeg")
            self.send_header("Content-Length", str(len(mp3)))
            self.send_header("X-Generation-Seconds", f"{time.time()-t0:.1f}")
            self.end_headers(); self.wfile.write(mp3)
        except Exception as e:
            body = json.dumps({"ok": False, "error": str(e)}).encode()
            self.send_response(400); self._cors()
            self.send_header("Content-Type", "application/json"); self.end_headers(); self.wfile.write(body)
    def log_message(self, *a):
        pass

if __name__ == "__main__":
    get_voice()  # pehle hi load, pehli request tez
    print(f"Padhai Audio TTS server port {PORT} par chalu", flush=True)
    ThreadingHTTPServer(("0.0.0.0", PORT), Handler).serve_forever()
