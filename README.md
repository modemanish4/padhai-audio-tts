# Padhai Audio TTS Server (18 Dec 2026)

Student tool mein PDF deta hai → app sawaal-jawaab text nikaalti hai → text is server ko jaata hai → Hindi MP3 wapas milta hai. Phone ki voice par nirbhar nahi. Card/API key nahi.

## Voice raasta — test ka sach (18 Dec 2026, is VM par)
1. **edge-tts (Microsoft Hindi neural)** — is VM ke proxy se websocket handshake fail (`Invalid connection header`). Render jaise seedhe internet par aam taur par chalta hai, lekin yahan test PASS nahi hua, isliye bharosa nahi kiya.
2. **gTTS (Google Translate voice)** — `429 Too Many Requests` (datacenter IP par rate limit). Bharosa layak nahi.
3. **Piper hi_IN-pratham-medium (CHUNA)** — offline Hindi neural voice, server par hi chalti hai, kisi bahar ki service/key/card ki zaroorat nahi, rate limit nahi. Voice file 63.5 MB, Docker build mein apne aap download hoti hai.

## Asal test (PASS)
- Bharat is My Home ke 5 sawaal-jawaab (jawaab do baar), 715 akshar → **58.7 second MP3, 469,577 bytes, generation 7.4 second** (is VM par, ~8x realtime).
- Pehla chhota test: 12.9 second MP3, 104,115 bytes, ~3 second generation.
- Sample file: `test-bharat-server.mp3`
- Andaaz: 72 sawaal (~23 minute audio) ≈ 3 minute generation is VM par; Render free CPU dheema hoga, Part-wise (10-15 sawaal ek baar) bhejna behtar.

## API
- `GET /health` → `{"ok":true,...}`
- `POST /tts` body `{"text":"सवाल... जवाब...", "speed":1.0}` → `audio/mpeg` MP3. Max 60,000 akshar ek baar. CORS khula hai (tool Netlify preview se seedha call karega).

## Deploy (Render free)
Taiyaar hai: `Dockerfile`, `render.yaml` (plan: free, healthCheck `/health`).
Baki kadam (Manish ke account par, browser se): GitHub repo mein ye folder push → Render par New Web Service (Docker, free) → live URL milega `https://padhai-audio-tts.onrender.com` jaisa.
Sach seema: Render free server 15 minute khaali rehne par so jaata hai, pehli request par ~1 minute jaagne mein lagega — tool mein "Audio ban raha hai, thoda intezaar karo" dikhana hoga. Paisa nahi lagega, card nahi lagega (free plan).

## Tool (class-q-a-audio-tool) mein jodna
1. Player/Audio section mein naya button: **"Server se Audio banao (saaf awaaz)"** — maujooda phone-voice play ke saath.
2. Server URL ek jagah constant: `TTS_SERVER_URL` (deploy ke baad asal URL lagega; Admin settings mein badalne ka option bhi).
3. Flow: sawaal-jawaab text Part-wise (10-15 sawaal) POST `/tts` → MP3 blob → player mein play + Library save + download. Progress: "Part 1/5 ban raha hai...".
4. Fail ho (server soya/network) to saaf Hindi wajah + **phone voice fallback** apne aap pesh — padhai ruke nahi.
5. English chapter ke liye baad mein English Piper voice jod sakte hain (alag file, wahi server).

## Update 18 Dec — 6 voice + fast
Voices: pratham (Hindi male), priyamvada (Hindi female), rohan (Hindi male),
amy (English female, low=tez), joe (English male), kristin (English female).
Fast: ONNX thread=1, sentence chunk, encode quality 9, 48kbps, result cache,
GET /tts-stream (chunked, pehla tukda turant), max 2 voice RAM mein.
Sach: Render free CPU bahut chhota hai — warm request par bhi generation
audio se dheema ho sakta hai; streaming + Part-wise + cache hi asal ilaaj hai.
Int8 quantize test kiya, ulta 3-4x dheema nikla, nahi lagaya.
Hindi low/x-low voice Piper mein hai hi nahi, sirf medium.

## Voice quality update (18 Dec 2026)
Pehle edge-tts professional neural voice try hoti hai (Swara/Madhur Hindi,
Aria/Guy/Jenny English — free, bina key/card), fail/timeout par Piper
offline fallback. X-Engine header batata hai kaunsi voice lagi (edge/piper).
Local VM proxy websocket rokta hai isliye edge ka asal test Render deploy
ke baad hoga; fallback local test PASS hai.

## Teacher prosody update (18 Dec 2026)
Voice ab ek chaal mein nahi bolti — teacher ki tarah: sawaal number zor
se (pitch +3Hz), sawaal unchi pitch (+6Hz) aur halki tez awaaz mein,
phir 0.5 second sochne ka rukna, jawaab shaant neechi pitch (-3Hz) aur
dheere (0.92x) taaki yaad baithe, jawaab ke baad 0.4 second chuppi.
Default voice Madhur (male, Manish ka chuna). Sample compare:
`~/workspace/your_files/class-audio/voice-teacher-samples/` — A flat
24.4s, B teacher 30.4s (chuna), C mild 28.4s, wahi 3 sawaal-jawaab.
Sach seema: sample live server ke hisso + pitch badal kar banaya gaya
hai (VM se edge seedha band hai); asal edge pitch Render deploy ke baad
hi sunai dega, isliye deploy ke baad ek sample phir sunna zaroori hai.

## YouTube link -> Sawaal-Jawaab (18 Dec 2026)
- `POST /youtube-qa` body `{"url":"https://www.youtube.com/live/..."}` →
  `{"ok":true,"title":...,"duration_seconds":...,"language":"hi",
    "transcript_chars":...,"sawaal_count":...,"qa":[{"q":...,"a":...}],
    "text":"सवाल। ... जवाब। ..."}` — tool is text se Q&A card/audio banaye.
- Rasta: yt-dlp se auto/manual caption (Hindi pehle, phir English) json3,
  master ki extra baat (comment/share/like/namaste) hata kar
  "प्रश्न है/अगला क्वेश्चन" wale hisso se sawaal-jawaab; na milein to
  "?" wale sawaal + agla jawaab. Card/API key nahi.
- Asal test (18 Dec, is VM par): Manish ka link
  youtube.com/live/wf1reiFuido (Sipahi ki Maa, Hindi Class 12 Ch 8) —
  transcript MILA, 48.8 minute video, 42,146 akshar Hindi caption,
  32 sawaal-jawaab bane, ~6 second mein. youtube-transcript-api is VM
  ke IP par YouTube ne block kiya (RequestBlocked), yt-dlp chala.
- Sach seema: auto-caption mein shabd galat hote hain (बर्मा→बड़मा,
  पड़ोसिन→परोसिन), kuch jawaab adhoore/extra line ke saath hain —
  sunne se pehle dekhna zaroori. Jis video mein caption band hai wahan
  nahi chalega.

## YouTube Q&A fallback (18 Dec 2026, live fail ke baad)
- Live test FAIL hua: Render cloud IP par yt-dlp ko YouTube ne
  `403 Forbidden` diya, caption nahi mila.
- Doosre raaste test kiye (wahi video wf1reiFuido):
  - yt-dlp player_client android/ios/tv/web_embedded/mweb — sab
    "Sign in to confirm you're not a bot", default client hi chala
    (local par). Client badalna ilaaj nahi.
  - Innertube API seedha — LOGIN_REQUIRED / 400, caption track nahi.
  - timedtext direct — khaali jawab (ab token chahiye).
  - Piped public instances (9 test) — band/502/bot-block, ek bhi nahi chala.
  - **Invidious public instance CHALA**: yt.chocolatemoo53.com se
    Hindi auto-caption VTT mila (553,716 bytes), rolling-duplicate
    saaf karke 42,051 akshar transcript, **32 sawaal-jawaab** —
    yt-dlp wale result ke barabar.
- Ab server ka kram: **pehle Invidious** (seed instance +
  api.invidious.io ki taaza list se kul 8 tak, Hindi caption pehle),
  fail ho to **yt-dlp fallback**. Jawab mein `source` field batata
  hai caption kahan se aaya (`invidious:<host>` ya `yt-dlp`).
  `INVIDIOUS_INSTANCES` env se apna instance sabse pehle rakh sakte ho.
- Local HTTP test PASS: POST /youtube-qa wahi link → ok, 32 sawaal,
  3.5 second, source invidious:yt.chocolatemoo53.com. Galat video par
  sach Hindi error (dono raaston ki wajah ke saath).
- Sach seema: public Invidious instance kabhi band/block ho sakta hai
  (list se doosra apne aap try hota hai). Render par deploy ke baad
  live test phir zaroori hai — caption instance ke server se aata hai
  isliye cloud IP wala 403 yahan nahi lagna chahiye, lekin live PASS
  deploy ke baad hi kahenge.

## Pro voice v3 update (18 Dec 2026 shaam)
Manish: "voice pro level ka banao, taaki koi bhi mera plan purchase kare".
- Sawaal mein clause-dar-clause pitch uthaan (Madhur +11Hz, Swara +9Hz),
  har sawaal mein halki ±2Hz variation — robotic ek-chaal khatam.
- "Sahi jawaab hai," alag halki uthaan, asal jawaab shaant neechi pitch
  (Madhur -4Hz) aur dheere (0.90x), clause pitch dheere-dheere neeche.
- Sawaal ke baad 0.75s sochne ka rukna, jawaab ke baad 0.55s.
- Ank/saal wale hisse extra dheere (shabd saaf). Screen nishan
  (* # emoji URL) awaaz mein nahi bolte.
- **Dead-air trim:** edge har hisse ke aage-peeche ~1.26s khaali chuppi
  deta tha (naapa: 5.09s hisse mein bolna 3.54s tak) — yahi voice ko
  boring/dheema banata tha. Ab WordBoundary se asal bolna naapkar MP3
  frame trim hota hai, rukna sirf socha hua rehta hai. Wahi 3 sawaal:
  current 37.1s -> pro 29.1s (Madhur), bina baat kaate.
- Swara ki awaaz Madhur se halki aati thi (mean -22dB banam -17.5dB
  naapa) — female profile volume upar, dono ek barabar zor se.
- Piper fallback par bhi hisse-wise speed + rukna (flat nahi).
- Sample compare: `~/workspace/your_files/class-audio/voice-pro-samples/`
  (madhur/swara current-teacher banam pro-v3). Sach seema: VM se edge
  seedha band hai, pro sample live server ke hisso par pitch/tempo/pauses
  badalkar banaya gaya simulation hai — asal pitch Render deploy ke baad
  live sample se pakka hoga. Default voice Madhur hi hai.
