# Titulky_mobil — README pro AI vývoj

Ahoj AI, tento soubor je tvůj kontextový_manuál k projektu. Čti ho PŘED jakoukoli úpravou.

## Co projekt dělá
Plně offline Android aplikace pro live titulky: audio (mikrofon nebo reproduktor)
→ Vosk ASR (jazyk dle vybraného páru) → překlad do CZ (Marian opus-mt, int8 ONNX
Runtime) → overlay titulků přes ostatní aplikace + dual SRT (originál + CZ překlad).

**Železné pravidlo vlastníka: ŽÁDNÁ závislost na internetu/cloudu.** Vše běží
na zařízení. Nové jazykové páry (DE/FR/IT/ES/PL/UK/RUS→CZ) jsou stejný opus-mt
pipeline, načítaný z disku na přání (viz níže „Výběr jazykového páru").

## Stack
- Kotlin 2.0.21, AGP 8.7.3, Gradle 8.13, JDK 17 (Microsoft OpenJDK)
- minSdk 26, targetSdk/compileSdk 35, Java 17
- ABI: arm64-v8a, armeabi-v7a, x86_64
- Dependencies: `com.alphacephei:vosk-android:0.3.75`,
  `com.microsoft.onnxruntime:onnxruntime-android:1.32.0`, androidx core-ktx/appcompat
- Testovací zařízení: Samsung Galaxy A25 5G (SM-A256E), Android 16 / SDK 36,
  6 GB RAM (~1,2 GB při běhu appky), WiFi ADB 10.0.1.10:5555

## Klíčové soubory
- `app/src/main/java/cz/chramosil/titulky_mobil/MainActivity.kt` — UI, oprávnění,
  MediaProjection consent (createScreenCaptureIntent), ovladač délky konverzace
- `.../SubtitleService.kt` — Foreground Service: Vosk Recognizer, audio loop,
  MediaProjection/AudioPlaybackCapture, SRT writer, overlay WindowManager
- `.../Translator.kt` — ONNX Runtime sessiony (encoder/decoder int8), greedy decoding
- `.../UnigramTokenizer.kt` — UNIGRAM tokenizér, vocab.json (62 509 tokenů)
- `.../Languages.kt` — registr jazykových párů (jediné místo pravdy: kód, label,
  BUNDLED/DISK, passthrough, vosk assety, diskDir, missingFiles, tokeny)
- `app/src/main/assets/models/` — encoder_model_int8.onnx, decoder_model_int8.onnx,
  vocab.json, source_scores.json; `assets/vosk-model-en.zip` — Vosk EN model
- `models/` — zdrojové modely pro export (opus-mt-en-cs-onnx*, vosk-model-*.zip)
- `tools/` — Python skripty pro export/kvantizaci/verifikaci ONNX
  (export_onnx.py, quantize_onnx.py, verify_int8*.py, verify_manual_loop.py…,
  **export_all_pairs.py** — všech 7 DISK párů najednou, filtr párů v argv;
  **verify_device_pairs.py** — E2E překlad všech párů přes onnxruntime na PC)
- `docs/Navod.txt` — user-facing dokumentace (ČEŠTINA, držet v syncu s chováním!)
- `docs/Instalace.txt` — instalace build toolchainu + aplikace
- `.venv-export/` — Python venv pro exportní skripty

## Build (Windows, git-bash)
```
export JAVA_HOME="C:/Program Files/Microsoft/jdk-17.0.21.103-hotspot"
C:/tools/gradle-8.13/bin/gradle.bat :app:assembleDebug
```
Projekt nemá gradlew — volat gradle.bat přímo. APK: `app/build/outputs/apk/debug/`.
Instalace na zařízení: `adb install -r <apk>` (WiFi ADB: `adb connect 10.0.1.10:5555`).
Po každé změně kódu potřebuje appka RESTART — řekni to uživateli.

## Architektonní pravidla (ověřeno v zařízení — nerušit bez důvodu)
- **NATIVE MODEL LIFETIME = race condition kill.** When user can STOP a running
  service while a language switch is in flight, `onDestroy` (main thread) races
  `releaseModels()` (background thread) → both close the same ORT/Vosk native
  objects → double-free → `SIGABRT FORTIFY: pthread_mutex_lock called on a
  destroyed mutex`. Fix (verified 2026-12-14): (1) `Translator.close()`
  idempotentní přes `AtomicBoolean` + `translate()` throw when closed;
  (2) model fields `@Volatile` + close under `synchronized(modelLock)`;
  (3) `onDestroy` joins `audioThread` (1 s) BEFORE closing models.
  **Vosk `Model.close()` = `vosk_model_free(ptr)` NENÍ idempotentní** (ověřeno
  javapem z jaru) — double-close = native heap corruption. ORT session close
  similarly. Nikdy neuzavírat tytéž nativní objekty ze dvou threads bez locku.
- `WindowManager.addView` BÍŽ na main thread (z background threadu hází
  `RuntimeException: Can't create handler inside thread…` — ViewRootImpl potřebuje Looper).
  Overlay tvoř v onStartCommand/main; na background thread jen modely + audio loop.
- `Service` nemá `runOnUiThread` — update overlaye přes `View.post { }`.
- Vosk ZÁVISLOST NIKDY jako `@aar` notace — přeruší přenosné `net.java.dev.jna:jna`
  (Vosk Model/Recognizer potřebují PointerType) → compile error.
- Audio-source režim je runtime parametr, ne dvě služby: `EXTRA_MODE` int extra
  (MIC=0 / SPEAKER=1), `@Volatile activeMode`, čítač `audioEpoch` ukončí starý
  audio thread při přepnutí. Tlačítko stejného režimu = stop, druhého = live switch.
- Reproduktor mód: `AudioPlaybackCaptureConfiguration` SMÍ obsahovat JEN
  USAGE_MEDIA + USAGE_GAME. Přidání USAGE_VOICE_COMMUNICATION causeuje
  `UnsupportedOperationException: could not register audio policy` (vyžaduje
  signature|privileged permission, third-party app ji nikdy nemá).
  Hovory jsou neuchopitelné ZÁMĚRNĚ — неoptimalizuj to.
- Android 14+ MediaProjection FGS ordering: `foregroundServiceType="mediaProjection|microphone"`,
  3-arg `startForeground(id, notif, ServiceInfo.FOREGROUND_SERVICE_TYPE_MEDIA_PROJECTION)`
  SPUŠTÍT BEFORE consent dialogu; `getMediaProjection` volat service-side, ne v aktivitě.
  2-arg startForeground u third-party apps selhává.
- „Sdílet jednu aplikaci" flow: v app-selector gridu JE TAP NA APLIKACI samotná
  confirmace (žádné další tlačítko neexistuje). Uživatel pak vidí cílovou aplikaci;
  host se vrátí až reopened → onActivityResult → service start.
- „Délka konverzace" (1–40 s): `SubtitleService.segmentSeconds` (@Volatile companion)
  + audioLoop watchdog — když N s bez výstupu, vstříknout 100ms tichých chunků →
  Vosk endpoint → sekce se uzamkne. Uloženo do SharedPreferences, live laditelné.
  Optimum na A25: 4–6 s (default 5). 1–3 horší překlad, 7+ ztráta kontaktu.
- UI: mode tlačítka SLEPČ svisle (match_parent), never two wrap_content side by side
  (na A25 se labels rozpadnou na 2 znaky/řádek). Aktivní režim: backgroundTintList
  lightBlue na běžícím tlačítku, null na druhém; refresh v updateStatus.
- Po async startu služby status text přenastavit odloženě (postDelayed ~0.5/1.5/3 s) —
  okamžité čtení `running` flagu race condition.

## Překladový pipeline (Translator.kt)
- Encoder IN: input_ids + attention_mask [B,S] → OUT last_hidden_state [B,S,512]
- Decoder bez-past: IN encoder_attention_mask, input_ids [B,S_dec],
  encoder_hidden_states → OUT logits [B,S_dec,62509]
- UNIGRAM tokenizér; start token 62508, EOS 0, greedy, max 64 tokenů, truncate 512
- int8 kvantizace dyn (ONNX Runtime) — kvalita ověřena identická s fp32; na 6GB
  zařízení DRŽET int8, ne fp32.
- Marian token-ID pasti: exports/marian-onnx-export.md v skillu (viz níže)

## SRT výstup
- MediaStore Downloads/Titulky/; original.srt (EN), titulky.srt (CZ)
- Mažou se při každém startu služby (čistý stav); cache URI + LIKE mazání
  řeší MediaStore duplicity.

## Pravidla práce (od vlastníka)
1. **Česky, stručně.** Odpovídej česky, bez ověřovacích otázek když výstup
   odpovědinajde v souborech.
2. **Diagnostikuj ze stop, ne od začátku:** original.srt (ASR stage), titulky.srt
   (translation stage), logy (WARNING = filter/co se ztratilo).
3. **Měň JEDNU proměnnou najednou**, nech uživatele retestovat.
4. **Po změně chování/menu SINKNOUT `docs/Navod.txt`** (user-facing, čeština)
   ve stejné změně. User pak chce publish.
5. Ověřit Kotlin před deklarováním hotovo: `gradle.bat :app:assembleDebug` (musí projít).
6. Na zařízení testovat přes adb (keyevents DPAD, ne syntetický input tap —
   na některých zařízeních neaktivuje tlačítka).

## Znamé problémy (NEJSOU bugy — nefixovat)
- Fragmentární/jednoslovní SRT entries + překrývající se timestamps: inherentní
  u více mluvčích (VAD + parallel speakers).
- Per-sentence překlad bez kontextu mezi větami: design (rychlost > kvalita).
- Tečky na konci („věta…"): inherentní — chunk boundary/můvce pauza/přerušení.
  Jediná páka: delší chunk (větší latence).
- Telefonní hovory neuchopitelné: Android blokuje USAGE_VOICE_COMMUNICATION
  pro third-party apps — design.

## Výběr jazykového páru (implementováno 2026-12-14)
Tlačítko „Jazyk: … ▼" → dialog se 9 páry (CZ, EN, DE, FR, IT, ES, PL, UK, RUS → CZ;
v zadání „E"=ES, „UK"=ukrajinština). Výběr perzistentní (prefs KEY_LANG); pokud
služba běží, pošle se ACTION_SET_LANG → `switchLanguage()`: audioEpoch++ → join
starého audio threadu (5 s) → `releaseModels()` (close translator/recognizer/vosk
+ System.gc) → `initModels()` → nový loop. **`startTitulky` musí ukládat thread do
`audioThread`** — první přepnutí jazyka jinak nemá co joinout a releaseModels by
mohl zavřít recognizer za běhu acceptWaveForm (native crash).
Zdroje modelů:
- BUNDLED (assets, funguje ihned): EN→CZ (překlad+ASR), CZ→CZ (jen ASR, passthrough
  → translator = null, titulek = rozpoznaný text). CS Vosk model = assets/vosk-model-cs.zip.
- DISK (adb push na zařízení): `/sdcard/Android/data/cz.chramosil.titulky_mobil/files/models/<KÓD>/`
  s asr.zip (Vosk zdrojáku), encoder.onnx, decoder.onnx, vocab.json, source_scores.json
  + meta.json `{"start_id":…,"eos_id":0,"max_new":64}`. Nedojde-li soubory, dialog je
  označí „— model chybí" a Toast řekne co+kde (missingFiles).
- **Stav 2026-12-14: všech 7 DISK párů vyexportováno, napsáno na zařízení, E2E
  ověřeno na PC (7/7).** Generuje `tools/export_all_pairs.py`.
- **ML Kit GenAI Speech Recognition (Basic, on-device) — výchozí ASR od 2026-12-20**
  (`MlKitAsr.kt`, pipe PCM → `AudioSource.fromPfd`, fallback na Vosk při
  nedostupnosti). Podporované locale dle Google docs: en-US + beta de-DE,
  fr-FR, it-IT, es-ES, pl-PL, ru-RU, ja-JP, cmn-Hans-CN. **cs-CZ ani uk-UA
  nejsou** — CZ→CZ (povinný pár) i UK zůstávají Vosk; Vosk small-cs má
  WER ~21 % a větší CS model neexistuje. Advanced mód (Pixel 10/11) na A25
  není dostupný. První spuštění jazyka stáhne balíček (jednou, internet).
- **CHN-CZ / JP-CZ přidány 2026-12-20** (DISK, cascade opus-mt-zh-en /
  opus-mt-ja-en → EN→CZ; Vosk fallback small-cn-0.22 / small-ja-0.22).
- **Cascade FR/IT/PL/RUS→CZ:** přímé opus-mt modely těchto směrů na HF neexistují
  (jen opačné směry). Řešení: 2 skoky XX→EN (model z disku) + EN→CZ (bundled).
  Appka: `TextTranslator` interface + `CascadeTranslator`; `LangPair.cascadeVia`.
  start_id se liší per pár (DE 58233, ES 58622, UK 62777, FR 59513, RUS 62517) —
  meta.json, ČÍST z generation_config.json, nikde netvrdit 62508.
- **source_scores.json v HF repozitářích NEEXISTUJE** — generuje se ze source.spm
  (`sentencepiece GetScore(id)` per piece = unigram log-probability; 0 mismatchů
  oproti bundled EN→CZ souboru = stejná generace).
- **WinError 1314** při HF cache (Windows bez developer mode → symlinky) →
  `HF_HUB_DISABLE_SYMLINKS=1` (export_all_pairs.py to má nastavené).
- **Vosk zipy mají top-level adresář** (nested) — `flattenSingleTopDir()` v
  ensureVoskModel přesune obsah o úroveň výš (volá se VŽDY, idempotentní —
  i when marker sedí; starší rozpackování mohlo nechat nested strukturu).
- `AssetManager.openLength()` NEEXISTUJE — velikost assetu řeší `assetLen()`
  (openFd().length, fallback streamovací měření).

---
*Poslední aktualizace: 2026-12-14 (stav dle docs/Navod.txt + zdrojové kódy appky).*
