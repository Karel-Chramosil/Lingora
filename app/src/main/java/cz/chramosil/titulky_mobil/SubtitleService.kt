package cz.chramosil.titulky_mobil

import android.app.Notification
import android.app.NotificationChannel
import android.app.NotificationManager
import android.app.Service
import android.content.ContentUris
import android.content.ContentValues
import android.content.Intent
import android.media.AudioAttributes
import android.media.AudioFormat
import android.media.AudioPlaybackCaptureConfiguration
import android.media.AudioRecord
import android.media.MediaRecorder
import android.content.pm.ServiceInfo
import android.media.projection.MediaProjection
import android.media.projection.MediaProjectionManager
import android.os.Build
import android.os.Handler
import android.os.IBinder
import android.os.Looper
import android.os.SystemClock
import android.text.SpannableStringBuilder
import android.text.style.ForegroundColorSpan
import android.provider.MediaStore
import android.util.Log
import android.util.TypedValue
import android.view.Gravity
import android.view.WindowManager
import android.widget.TextView
import androidx.core.app.NotificationCompat
import ai.onnxruntime.OrtEnvironment
import org.json.JSONObject
import org.vosk.Model
import org.vosk.Recognizer
import java.io.File
import java.io.FileOutputStream
import java.util.Calendar
import java.util.zip.ZipInputStream

/**
 * Foreground service: mikrofon (16 kHz mono PCM) -> Vosk EN ASR ->
 * Marian EN->CZ preklad -> overlay titulky + SRT zapis.
 *
 * Modely se nactou z assets:
 *  - models/encoder_model_int8.onnx, models/decoder_model_int8.onnx  (-> filesDir, ORT needs path)
 *  - models/vocab.json, models/source_scores.json  (UnigramTokenizer cte primo z assets)
 *  - vosk-model-en.zip  (-> filesDir/vosk-model-en/, Vosk Model needs filesystem dir)
 */
class SubtitleService : Service() {

    companion object {
        const val ACTION_START = "cz.chramosil.titulky_mobil.action.START"
        const val ACTION_STOP = "cz.chramosil.titulky_mobil.action.STOP"
        const val ACTION_PREPARE_PROJECTION = "cz.chramosil.titulky_mobil.action.PREPARE_PROJECTION"
        const val ACTION_SET_LANG = "cz.chramosil.titulky_mobil.action.SET_LANG"
        const val ACTION_CONV_CZ = "cz.chramosil.titulky_mobil.action.CONV_CZ"
        const val ACTION_CONV_SPEAK = "cz.chramosil.titulky_mobil.action.CONV_SPEAK"
        const val EXTRA_MODE = "mode"
        const val EXTRA_LANG = "lang"
        const val EXTRA_RESULT_CODE = "result_code"
        const val EXTRA_RESULT_DATA = "result_data"
        const val MODE_MIC = 0
        const val MODE_SPEAKER = 1
        const val CHANNEL_ID = "titulky_channel"
        const val NOTIF_ID = 1
        const val TAG = "TitulkyService"
        @Volatile var running = false
        @Volatile var activeMode = MODE_MIC
        /**Aktivní jazykový pár (kód dle registry Languages, např. "EN-CZ", "CZ-CZ"). */
        @Volatile var activeLangCode = Languages.DEFAULT_CODE
        /** "Délka konverzace" (1–40 s): max. délka úseku řeči. Audio loop po uplynutí
         *  vynutí koncovku (vstříkne ticho -> endpoint -> výstup). MainActivity sem píše živě. */
        @Volatile var segmentSeconds = 5
        /** ASR motor: "MLKIT" (GenAI Basic, jen jazyky s locale) nebo "VOSK". */
        @Volatile var asrEngine = "MLKIT"
        /** MediaProjection z consent dialogu — spotrebuje ho audio loop ve speaker rezimu. */
        @Volatile var pendingProjection: MediaProjection? = null
        /** Úvodní reklama se ukáže jen jednou za spuštění aplikace (proces).
         *  V companion objectu přežije i znovuvytvoření služby po stopSelf(),
         *  ale po ukončení a novém startu programu se resetuje. */
        @Volatile var introShownThisLaunch = false
        // Konverzační režim (tlačítka CZ / cizí jazyk): fáze "", "CZ", "SPEAKING", "FOREIGN".
        @Volatile var convActive = false
        @Volatile var convPhase = ""
        /** Poslední přeložená věta do cizího jazyka — přečte ji tlačítko 2. */
        @Volatile var lastForeignText: String? = null
    }

    @Volatile private var translator: TextTranslator? = null
    @Volatile private var recognizer: Recognizer? = null
    @Volatile private var voskModel: Model? = null
    /** ML Kit ASR (Basic) — aktivní jen když asrEngine=MLKIT a jazyk má locale. */
    @Volatile private var mlKit: MlKitAsr? = null
    @Volatile private var useMlKit = false
    /** Zamykání uvolňování modelů — releaseModels (background) a onDestroy (main) nesmí
     *  volat vosk_model_free na stejném ptr souběžně (Vosk close NENÍ idempotentní!). */
    private val modelLock = Any()
    /** Serializace přepínání fází konverzace (join starého threadu + release + init). */
    private val transitionLock = Any()
    private var audioThread: Thread? = null
    @Volatile private var audioEpoch = 0
    /** Konverzační poslech běží dál; po Délce konverzace bez nové věty titulek zmizí. */
    @Volatile private var convMode = false
    @Volatile private var convLastUtteranceAt = 0L
    @Volatile private var convCleared = false
    @Volatile private var convListenCz = false
    private var speechSynth: SpeechSynth? = null
    private var overlayText: TextView? = null
    private var wm: WindowManager? = null
    /** Úvodní reklama po startu (jako Titulky_5): 3 s „Program Titulky - zdarma / softrobot.cz",
     *  během ní se titulky jen schovávají a ukážou po uplynutí. */
    @Volatile private var introActive = false
    private var introPendingText: String? = null
    private val introHandler = Handler(Looper.getMainLooper())
    private val srtBlocks = mutableListOf<Triple<Long, Long, String>>()   // CZ preklad
    private val origBlocks = mutableListOf<Triple<Long, Long, String>>()  // originalni text
    private var titulkyUri: android.net.Uri? = null
    private var originalUri: android.net.Uri? = null
    private val serviceStart = Calendar.getInstance()

    override fun onCreate() {
        super.onCreate()
        createNotifChannel()
    }

    override fun onBind(intent: Intent?): IBinder? = null

    override fun onStartCommand(intent: Intent?, flags: Int, startId: Int): Int {
        when (intent?.action) {
            ACTION_STOP -> stopTitulky()
            ACTION_CONV_CZ -> convCz()
            ACTION_CONV_SPEAK -> convSpeak()
            ACTION_PREPARE_PROJECTION -> prepareProjectionFgs()
            ACTION_SET_LANG -> {
                // Výběr jazyka z UI: zapamatuj pár, případně přepni modely za běhu
                val lang = intent.getStringExtra(EXTRA_LANG) ?: activeLangCode
                if (lang != activeLangCode) activeLangCode = lang
                if (running) switchLanguage()
            }
            ACTION_START -> {
                val mode = intent.getIntExtra(EXTRA_MODE, MODE_MIC)
                val lang = intent.getStringExtra(EXTRA_LANG) ?: activeLangCode
                val langChanged = lang != activeLangCode
                if (langChanged) activeLangCode = lang
                if (mode == MODE_SPEAKER) acquireProjectionFromResult(intent)
                when {
                    !running -> startTitulky(mode)
                    langChanged -> switchLanguage()        // nový pár za běhu: uvolnit staré modely, načíst nové
                    activeMode == mode -> stopTitulky()   // toggle off
                    else -> switchAudioMode(mode)          // mic <-> speaker
                }
            }
        }
        return START_NOT_STICKY
    }

    /**
     * Android 14+ (targetSdk 34+): volani getMediaProjection SECURITY vyžaduje, aby uz BEZICI
     * foreground service typu MEDIA_PROJECTION. Tuto akci posila MainActivity pred consent dialogem,
     * aby FGS bezelo uz v okamziku, kdy se vola getMediaProjection (onActivityResult).
     */
    private fun prepareProjectionFgs() {
        val notif = buildNotification("Připravuji přenos zvuku z reproduktoru…")
        try {
            if (Build.VERSION.SDK_INT >= 34) {
                startForeground(NOTIF_ID, notif, ServiceInfo.FOREGROUND_SERVICE_TYPE_MEDIA_PROJECTION)
            } else {
                startForeground(NOTIF_ID, notif)
            }
            Log.i(TAG, "prepare: FGS mediaProjection běží")
        } catch (e: Exception) {
            Log.e(TAG, "prepare FGS (typ mediaProjection) selhalo, zkusím 2-arg", e)
            try {
                startForeground(NOTIF_ID, notif)  // fallback ať aspoň nespadne "did not call startForeground"
            } catch (e2: Exception) {
                Log.e(TAG, "fallback 2-arg startForeground take selhalo", e2)
            }
        }
    }

    private fun modeName(mode: Int) = if (mode == MODE_SPEAKER) "reproduktor" else "mikrofon"

    /**
     * Ziska MediaProjection z vysledku consent dialogu (ktery mi posyla MainActivity).
     * Android 14+: getMediaProjection SECURITA odmitne bez BEZICI FGS typu mediaProjection —
     * tou se stara prepareProjectionFgs() (Akce PREPARE), ktera bezi uz pred consent dialogem.
     */
    private fun acquireProjectionFromResult(intent: Intent?) {
        try {
            val data: Intent? = if (Build.VERSION.SDK_INT >= 33) {
                intent?.getParcelableExtra(EXTRA_RESULT_DATA, Intent::class.java)
            } else {
                @Suppress("DEPRECATION")
                intent?.getParcelableExtra(EXTRA_RESULT_DATA)
            }
            val resultCode = intent?.getIntExtra(EXTRA_RESULT_CODE, 0) ?: 0
            if (data != null) {
                val mgr = getSystemService(MediaProjectionManager::class.java)
                pendingProjection = mgr.getMediaProjection(resultCode, data)
                Log.i(TAG, "MediaProjection uspesne ziskana (resultCode=$resultCode)")
            } else {
                Log.w(TAG, "acquireProjection: result data == null")
            }
        } catch (e: Exception) {
            Log.e(TAG, "getMediaProjection selhalo", e)
        }
    }

    private fun startTitulky(mode: Int) {
        if (running) return
        running = true
        activeMode = mode
        val notif = buildNotification("Titulky běží — ${modeName(mode)}")
        if (mode == MODE_SPEAKER && Build.VERSION.SDK_INT >= 34) {
            // Android 14+: FGS musi byt typu mediaProjection, jinak getMediaProjection security exception
            startForeground(NOTIF_ID, notif, ServiceInfo.FOREGROUND_SERVICE_TYPE_MEDIA_PROJECTION)
        } else {
            startForeground(NOTIF_ID, notif)
        }
        // nove SRT pri kazdem startu — smazat stare v Download/Titulky
        srtBlocks.clear(); origBlocks.clear()
        titulkyUri = null; originalUri = null
        deleteMediaStoreSrt("titulky.srt"); deleteMediaStoreSrt("original.srt")
        serviceStart.timeInMillis = System.currentTimeMillis()

        setupOverlay()  // MUST run on main thread — WindowManager.addView needs a Looper
        showIntro()
        audioEpoch++
        val t = Thread({
            try {
                initModels()
                updateNotif("Modely načteny — poslouchám (${modeName(mode)})")
                audioLoop(mode)
            } catch (e: InterruptedException) {
                // STOP během načítání modelů — není chyba, jen tiché ukončení.
                Log.i(TAG, "start přerušeno (STOP během načítání)")
                running = false
                stopSelf()
            } catch (e: Exception) {
                Log.e(TAG, "start selhal", e)
                running = false
                updateNotif("Chyba: ${e.message ?: e.javaClass.simpleName}")
                stopSelf()
            }
        }, "titulky-init")
        audioThread = t  // první přepínání jazyka musí umět joinout tento thread před uvolněním modelů
        t.start()
    }

    private fun stopTitulky() {
        if (!running) { stopSelf(); return }
        running = false
        convActive = false; convPhase = ""; convMode = false; convCleared = false
        try { speechSynth?.stop() } catch (_: Exception) {}
        speechSynth = null
        cancelIntro()
        try { audioThread?.interrupt() } catch (_: Exception) {}
        try { wm?.removeView(overlayText) } catch (_: Exception) {}
        overlayText = null
        stopForegroundCompat()
        stopSelf()
    }

    // ---- model loading ----

    /**
     * Načte modely podle aktuálního jazykového páru (SubtitleService.activeLangCode).
     *  - ASR (Vosk): BUNDLED z assets, DISK z asr.zip na disku -> filesDir/vosk-model-<jazyk>
     *  - Překlad (Marian ONNX): BUNDLED z assets (EN→CZ), DISK z encoder/decoder.onnx na disku,
     *    CZ→CZ = passthrough (translator = null, titulek = rozpoznaný text bez překladu)
     */
    private fun initModels() {
        val pair = Languages.byCode(activeLangCode)!!
        val env = OrtEnvironment.getEnvironment()

        // 1) překladový model
        translator = when (pair.modelSource) {
            Languages.Source.BUNDLED -> {
                if (pair.passthrough) {
                    null  // CZ→CZ: jen přepis do titulků, žádný překlad
                } else {
                    val encPath = extractAsset("models/encoder_model_int8.onnx", "encoder.onnx")
                    val decPath = extractAsset("models/decoder_model_int8.onnx", "decoder.onnx")
                    val (startId, eosId, maxNew) = Languages.tokensBundled()
                    Translator(env, encPath, decPath, UnigramTokenizer.fromAssets(assets), startId, eosId, maxNew)
                }
            }
            Languages.Source.DISK -> {
                val dir = Languages.diskDir(this, pair.code)
                val missing = Languages.missingFiles(this, pair)
                if (missing.isNotEmpty()) {
                    throw IllegalStateException("Modely pro ${pair.label} nejsou na disku — chybí: ${missing.joinToString()} (očekáváno v $dir)")
                }
                val (startId, eosId, maxNew) = Languages.tokensDisk(this, pair)
                Translator(
                    env,
                    java.io.File(dir, "encoder.onnx").absolutePath,
                    java.io.File(dir, "decoder.onnx").absolutePath,
                    UnigramTokenizer.fromFiles(dir),
                    startId, eosId, maxNew,
                )
            }
        }

        // 1b) Cascade pár: přeložit přes mezigový jazyk (FR→EN→CZ). První skok už je v
        //     `translator` (z disku), druhý skok je pár uvedený v cascadeVia (typicky EN→CZ
        //     bundled — ten je v assets a je zdarma k dispozici u všech cascade párů).
        val viaCode = pair.cascadeVia
        if (translator != null && viaCode != null) {
            val via = Languages.byCode(viaCode)!!
            val second: TextTranslator = when (via.modelSource) {
                Languages.Source.BUNDLED -> {
                    val (sId, eId, mNew) = Languages.tokensBundled()
                    Translator(
                        env,
                        extractAsset("models/encoder_model_int8.onnx", "encoder.onnx"),
                        extractAsset("models/decoder_model_int8.onnx", "decoder.onnx"),
                        UnigramTokenizer.fromAssets(assets), sId, eId, mNew,
                    )
                }
                Languages.Source.DISK -> {
                    val vdir = Languages.diskDir(this, via.code)
                    val vmissing = Languages.missingFiles(this, via)
                    if (vmissing.isNotEmpty()) {
                        throw IllegalStateException("Cascade druhý skok ${via.label} není na disku — chybí: ${vmissing.joinToString()}")
                    }
                    val (sId, eId, mNew) = Languages.tokensDisk(this, via)
                    Translator(
                        env,
                        java.io.File(vdir, "encoder.onnx").absolutePath,
                        java.io.File(vdir, "decoder.onnx").absolutePath,
                        UnigramTokenizer.fromFiles(vdir), sId, eId, mNew,
                    )
                }
            }
            translator = CascadeTranslator(translator!!, second)
            Log.i(TAG, "cascade překlad: ${pair.label} -> ${via.label} -> ${pair.target}")
        }

        // 2) ASR model pro zdrojový jazyk páru
        //    MLKIT (výchozí): GenAI Basic přes pipe — jen jazyky s locale; při
        //    nedostupnosti automatický fallback na Vosk. CZ/UK: vždy Vosk.
        val mlLocale = if (asrEngine == "MLKIT") Languages.mlKitLocale(pair.source) else null
        useMlKit = false
        if (mlLocale != null) {
            val mk = MlKitAsr(mlLocale) { text -> handleUtteranceText(text) }
            if (mk.prepare()) {
                mlKit = mk
                useMlKit = true
                Log.i(TAG, "ASR: ML Kit Basic ($mlLocale) pro ${pair.label}")
                Log.i(TAG, "modely načteny: ${pair.label} (${pair.modelSource}, translator=${translator != null}, ASR=MLKIT)")
                return
            }
            mk.stop()
        }
        val voskDir = ensureVoskModel(pair)
        voskModel = Model(voskDir.absolutePath)
        recognizer = Recognizer(voskModel, 16000f)
        Log.i(TAG, "modely načteny: ${pair.label} (${pair.modelSource}, translator=${translator != null}, ASR=VOSK)")
    }

    /**
     * Zajistí rozpackovaný Vosk model zdrojového jazyka v filesDir.
     * Přepackuje znovu, když se změní zdroj (BUNDLED asset / DISK asr.zip má jinou
     * délku než marker .source_size) — typicky i upgrade modelu na zařízení bez clear data.
     */
    private fun ensureVoskModel(pair: Languages.LangPair): File {
        val dirName = pair.voskAssetDir ?: "vosk-model-${pair.source.lowercase()}"
        val dir = File(filesDir, dirName)
        val marker = File(dir, ".source_size")
        val srcLen = when (pair.modelSource) {
            Languages.Source.BUNDLED -> assetLen(pair.voskAssetZip!!)
            Languages.Source.DISK -> java.io.File(Languages.diskDir(this, pair.code), "asr.zip").length()
        }
        val cached = if (marker.exists()) marker.readText().trim().toLongOrNull() else null
        if (!dir.exists() || dir.list()?.isEmpty() != false || cached != srcLen) {
            Log.i(TAG, "Rozpackovávám Vosk ${pair.source} (zdroj ${srcLen} B, cache $cached)")
            when (pair.modelSource) {
                Languages.Source.BUNDLED -> extractZip(pair.voskAssetZip!!, dir)
                Languages.Source.DISK -> extractZipFromFile(java.io.File(Languages.diskDir(this, pair.code), "asr.zip"), dir)
            }
            marker.writeText(srcLen.toString())
        }
        // Vždy (idempotentní): starší rozpackování mohlo nechat nested strukturu
        // (Vosk zipy z alphacephei mají top-level adresář); Model() chce am/ přímo v dir.
        flattenSingleTopDir(dir)
        return dir
    }

    /**
     * Vosk zipy z alphacephei mají typicky jeden top-level adresář (např.
     * vosk-model-small-cs-0.4-rhasspy/am/final.mdl…). Vosk Model() ale čeká model
     * přímo v predaném adresáři, takže přesuneme obsah top-level adresáře o úroveň výš.
     */
    private fun flattenSingleTopDir(dir: File) {
        val children = dir.listFiles() ?: return
        val dirs = children.filter { it.isDirectory }
        val files = children.filter { it.isFile && !it.name.startsWith(".") }
        if (dirs.size == 1 && files.isEmpty()) {
            val inner = dirs[0]
            inner.listFiles()?.forEach { f ->
                val target = File(dir, f.name)
                target.delete()
                if (!f.renameTo(target)) {
                    // fallback: kopie + smazání (rename přes různé filesysy by tu nenastal)
                    try { f.copyTo(target, overwrite = true); f.delete() } catch (_: Exception) {}
                }
            }
            inner.delete()
            Log.i(TAG, "Vosk zip: flatten top-level adresáře ${inner.name}")
        }
    }

    /** Uvolní načtené modely z RAM (požadavek: při přepínání páru se předchozí model uvolní). */
    private fun releaseModels() {
        try { mlKit?.stop() } catch (_: Exception) {}
        mlKit = null
        useMlKit = false
        synchronized(modelLock) {
            try { translator?.close() } catch (_: Exception) {}
            try { recognizer?.close() } catch (_: Exception) {}
            try { voskModel?.close() } catch (_: Exception) {}
            translator = null
            recognizer = null
            voskModel = null
        }
        System.gc()  // nápověda pro uvolnění nativní paměti (Vosk/ORT drží native buffery)
        Log.i(TAG, "Modely uvolněny z paměti (přepínám jazykový pár)")
    }

    /**
     * Změní jazykový pár za běhu: epoch zastaví starý audio loop, počká na něj,
     * uvolní staré modely, načte nové a spustí nový loop.
     */
    private fun switchLanguage() {
        val pair = Languages.byCode(activeLangCode)
        Log.i(TAG, "přepínám jazykový pár -> ${pair?.label}")
        audioEpoch++
        updateNotif("Načítám modely pro ${pair?.label ?: activeLangCode}…")
        val t = Thread({
            try {
                // počkej, než starý loop dobehne (drží recognizer v nativní paměti)
                val old = audioThread
                if (old != null) { try { old.join(5000) } catch (_: InterruptedException) {} }
                releaseModels()
                initModels()
                updateNotif("Modely načteny — poslouchám (${modeName(activeMode)}, ${pair?.label})")
                audioLoop(activeMode)
            } catch (e: InterruptedException) {
                Log.i(TAG, "přepínání jazykového páru přerušeno")
                running = false
                stopSelf()
            } catch (e: Exception) {
                Log.e(TAG, "přepínání jazykového páru selhalo", e)
                updateNotif("Chyba: ${e.message ?: e.javaClass.simpleName}")
                running = false
                stopSelf()
            }
        }, "titulky-langswitch")
        audioThread = t
        t.start()
    }

    // ---- Konverzační režim (tlačítka CZ / cizí jazyk) ----
    /** Společný start pro konverzaci: FGS + overlay (jako startTitulky, bez SRT resetu). */
    private fun convStartBase() {
        running = true
        activeMode = MODE_MIC
        startForeground(NOTIF_ID, buildNotification("Konverzace — poslouchám CZ…"))
        setupOverlay()
        showIntro()
    }

    /**
     * Bezpečný přepínání modelů při změně fáze: počká na starý audio thread
     * (zachycený PŘED vytvořením nového), uvolní modely a načte nové.
     * Když starý thread po 5 s ještě běží, přepnutí se ODLOŽÍ (modely se
     * nesmí zavírat za běhu acceptWaveForm — nativní SIGABRT v libvosk).
     */
    private fun switchModels(prev: Thread?, init: () -> Unit): Boolean {
        synchronized(transitionLock) {
            if (prev != null && prev !== Thread.currentThread() && prev.isAlive) {
                try { prev.join(5000) } catch (_: InterruptedException) {}
                if (prev.isAlive) {
                    Log.w(TAG, "přepnutí modelů odložené — starý audio thread ještě běží")
                    return false
                }
            }
            releaseModels()
            init()
            return true
        }
    }

    /** Tlačítko 1 (mikrofon + CZ): poslech češtiny -> překlad do cizího jazyka. */
    private fun convCz() {
        if (convActive && convPhase == "CZ") { stopTitulky(); return }  // toggle off
        val pair = Languages.byCode(activeLangCode) ?: return
        if (pair.passthrough || !Languages.reverseReady(this, pair.source)) {
            updateNotif("Chyba: reverzní model CZ→${pair.source} chybí na disku")
            Log.w(TAG, "convCz: reverzní model pro ${pair.source} není připraven")
            return
        }
        if (!running) convStartBase()
        convActive = true
        audioEpoch++
        updateNotif("Poslouchám česky — řekni větu…")
        val prev = audioThread
        val t = Thread({
            try {
                if (!switchModels(prev) { initConvCzModels() }) return@Thread
                convListenCz = true; convMode = true; convLastUtteranceAt = 0L; convCleared = false; convPhase = "CZ"
                updateNotif("Poslouchám česky — řekni větu…")
                audioLoop(MODE_MIC)
            } catch (e: InterruptedException) {
                Log.i(TAG, "konverzační poslech CZ přerušeno"); running = false; stopSelf()
            } catch (e: Exception) {
                Log.e(TAG, "konverzační poslech CZ selhal", e)
                updateNotif("Chyba: ${e.message ?: e.javaClass.simpleName}"); running = false; stopSelf()
            }
        }, "titulky-conv-cz")
        audioThread = t
        t.start()
    }

    /** Tlačítko 2 (reproduktor + cizí jazyk): přečte poslední přeloženou větu,
     *  po přečtení automaticky poslouchá v cizím jazyku a překládá do CZ. */
    private fun convSpeak() {
        val text = lastForeignText?.takeIf { it.isNotBlank() }
        if (text == null) { updateNotif("Nejdřív řekni větu tlačítkem CZ"); return }
        if (!running) return
        val pair = Languages.byCode(activeLangCode) ?: return
        audioEpoch++
        convPhase = "SPEAKING"
        updateNotif("Říkám: $text")
        overlayText?.post { overlayText?.text = text }
        val prev = audioThread
        val t = Thread({
            try {
                if (!switchModels(prev) { }) return@Thread  // jen uvolnit modely, než se mluví
                speechSynth?.stop()
                speechSynth = SpeechSynth(this,
                    onDone = { startConvForeign() },
                    onUnavailable = { msg -> updateNotif("Chyba: $msg"); convPhase = "" })
                if (!speechSynth!!.speak(text, Languages.ttsLocale(pair.source))) {
                    // speak() při chybě už volá onUnavailable; jen vyčistíme fázi
                    convPhase = ""
                }
            } catch (e: Exception) {
                Log.e(TAG, "přečtení věty selhalo", e)
                updateNotif("Chyba: ${e.message ?: e.javaClass.simpleName}"); convPhase = ""
            }
        }, "titulky-conv-speak")
        audioThread = t
        t.start()
    }

    /** Po přečtení: poslech v cizím jazyku (pár XX→CZ) -> překlad do CZ. */
    private fun startConvForeign() {
        // onDone může dorazit po tom, co uživatel už přepnul na jinou fázi — pak se ignoruje.
        if (convPhase != "SPEAKING") return
        val pair = Languages.byCode(activeLangCode)
        updateNotif("Poslouchám ${pair?.source ?: ""} — řekni větu…")
        val prev = audioThread
        val t = Thread({
            try {
                if (!switchModels(prev) { initModels() }) return@Thread
                convListenCz = false; convMode = true; convLastUtteranceAt = 0L; convCleared = false; convPhase = "FOREIGN"
                audioLoop(MODE_MIC)
            } catch (e: InterruptedException) {
                Log.i(TAG, "konverzační poslech cizího jazyka přerušeno"); running = false; stopSelf()
            } catch (e: Exception) {
                Log.e(TAG, "konverzační poslech cizího jazyka selhal", e)
                updateNotif("Chyba: ${e.message ?: e.javaClass.simpleName}"); running = false; stopSelf()
            }
        }, "titulky-conv-foreign")
        audioThread = t
        t.start()
    }

    /** Modely pro fázi CZ: Vosk čeština (bundled) + reverzní překlad CZ→cizí z disku.
     *  ES nemá přímý model — cascade CZ→EN (CZ-EN) + EN→ES (EN-ES). */
    private fun initConvCzModels() {
        val pair = Languages.byCode(activeLangCode)!!
        if (!Languages.reverseReady(this, pair.source)) {
            throw IllegalStateException("Reverzní model CZ→${pair.source} chybí na disku")
        }
        val env = OrtEnvironment.getEnvironment()
        fun loadTranslator(from: String, to: String): Translator {
            val dir = Languages.pairDir(this, from, to)
            return if (Languages.dirReadyPublic(dir)) {
                val (startId, eosId, maxNew) = Languages.tokensDiskByDir(dir, "$from-$to")
                Translator(
                    env,
                    java.io.File(dir, "encoder.onnx").absolutePath,
                    java.io.File(dir, "decoder.onnx").absolutePath,
                    UnigramTokenizer.fromFiles(dir), startId, eosId, maxNew,
                )
            } else {
                // Fallback: model zabalený v assets APK (bez PC/adb).
                val prefix = "models/reverse/$from-$to"
                val (startId, eosId, maxNew) = Languages.tokensFromAssets(this, from, to)
                Translator(
                    env,
                    extractAsset("$prefix/encoder.onnx", "rev_${from}_${to}_encoder.onnx"),
                    extractAsset("$prefix/decoder.onnx", "rev_${from}_${to}_decoder.onnx"),
                    UnigramTokenizer.fromAssets(assets, prefix), startId, eosId, maxNew,
                )
            }
        }
        val via = Languages.REVERSE_CASCADE_VIA[pair.source]
        translator = if (via != null) {
            CascadeTranslator(loadTranslator("CZ", via), loadTranslator(via, pair.source))
        } else {
            loadTranslator("CZ", pair.source)
        }
        useMlKit = false
        val voskDir = ensureVoskModel(Languages.byCode("CZ-CZ")!!)
        voskModel = Model(voskDir.absolutePath)
        recognizer = Recognizer(voskModel, 16000f)
        Log.i(TAG, "konverzační modely: CZ→${pair.source} (reverzní, Vosk cs)")
    }

    private fun extractAsset(assetPath: String, outName: String): String {
        val out = File(filesDir, outName)
        if (!out.exists() || out.length() == 0L) {
            assets.open(assetPath).use { i ->
                FileOutputStream(out).use { o -> i.copyTo(o) }
            }
        }
        return out.absolutePath
    }

    /** Velikost assetu v bytech (openFd funguje na nekomprimovaných assetech — noCompress; fallback: streamovací měření). */
    private fun assetLen(name: String): Long = try {
        assets.openFd(name).use { it.length }
    } catch (e: Exception) {
        assets.open(name).use { ins ->
            var n = 0L
            val buf = ByteArray(65536)
            while (true) { val r = ins.read(buf); if (r <= 0) break; n += r }
            n
        }
    }

    private fun extractZip(zipAsset: String, destDir: File) {
        destDir.mkdirs()
        assets.open(zipAsset).use { za ->
            ZipInputStream(za.buffered()).use { zis ->
                var entry = zis.nextEntry
                while (entry != null) {
                    val outFile = File(destDir, entry.name)
                    if (entry.isDirectory) {
                        outFile.mkdirs()
                    } else {
                        outFile.parentFile?.mkdirs()
                        FileOutputStream(outFile).use { o -> zis.copyTo(o) }
                    }
                    zis.closeEntry()
                    entry = zis.nextEntry
                }
            }
        }
    }

    /** Stejné jako extractZip, ale zdroj je soubor na disku (DISK páry: asr.zip). */
    private fun extractZipFromFile(zipFile: File, destDir: File) {
        destDir.mkdirs()
        zipFile.inputStream().buffered().use { zi ->
            ZipInputStream(zi).use { zis ->
                var entry = zis.nextEntry
                while (entry != null) {
                    val outFile = File(destDir, entry.name)
                    if (entry.isDirectory) {
                        outFile.mkdirs()
                    } else {
                        outFile.parentFile?.mkdirs()
                        FileOutputStream(outFile).use { o -> zis.copyTo(o) }
                    }
                    zis.closeEntry()
                    entry = zis.nextEntry
                }
            }
        }
    }

    // ---- audio loop ----

    private fun audioLoop(mode: Int) {
        val myEpoch = audioEpoch
        val sr = 16000
        val minBuf = AudioRecord.getMinBufferSize(sr, AudioFormat.CHANNEL_IN_MONO, AudioFormat.ENCODING_PCM_16BIT)
        if (minBuf <= 0) { Log.e(TAG, "AudioRecord nedostupny"); return }
        val rec = createRecorder(mode, sr, minBuf)
        if (rec == null) {
            Log.e(TAG, "recorder init selhal — ${modeName(mode)}")
            updateNotif("Chyba: nelz otevrit zvuk (${modeName(mode)})")
            running = false
            stopSelf()
            return
        }
        val buf = ByteArray(minBuf * 2)
        val zeros = ByteArray(3200)  // 1600 vzorků = 100 ms @ 16 kHz mono 16-bit — "ticho" pro vynucení koncovky
        var lastOut = SystemClock.elapsedRealtime()
        // ML Kit: zápisný konec pipe (PCM v reálném čase, jak ho čte AudioRecord).
        val mlWriter = if (useMlKit) mlKit?.startStreaming() else null
        if (useMlKit && mlWriter == null) {
            Log.e(TAG, "ML Kit streaming se nepodařilo spustit")
            running = false
            stopSelf()
            return
        }
        try {
            rec.startRecording()
            Log.i(TAG, "audio loop běží — ${modeName(mode)}, délka konverzace=$segmentSeconds s, ASR=${if (useMlKit) "MLKIT" else "VOSK"}")
            while (running && myEpoch == audioEpoch) {
                val n = rec.read(buf, 0, buf.size)
                if (n > 0) {
                    if (useMlKit) {
                        mlWriter?.write(buf, 0, n)
                    } else {
                        // acceptWaveForm + getFinalResult atomicky pod modelLock — releaseModels
                        // (jiné vlákno) tak nemůže zavřít recognizer uprostřed nativního volání.
                        val asr = recognizer  // @Volatile snapshot — jedno čtení pole na chunk
                        val finalJson = synchronized(modelLock) {
                            if (asr == null || asr !== recognizer) null
                            else if (asr.acceptWaveForm(buf, n)) asr.getFinalResult() else null
                        }
                        if (finalJson != null) {
                            lastOut = SystemClock.elapsedRealtime()
                            handleUtterance(finalJson)
                        }
                    }
                }
                // Watchdog "Délka konverzace": pokud X s nevyšel žádný výstup (spojitá řeč bez ticha),
                // vynutíme koncovku vstříknutím ticha — uživatel si délku přispůsobí na obrazovce (1–40 s).
                if (useMlKit) {
                    // ML Kit segmentuje sám; ticho do pipe jen pomáhá ukončit úsek.
                    if (segmentSeconds in 1..40 && SystemClock.elapsedRealtime() - lastOut >= segmentSeconds * 1000L) {
                        try { mlWriter?.write(zeros) } catch (_: Exception) {}
                        lastOut = SystemClock.elapsedRealtime()
                    }
                } else {
                    val asr = recognizer
                    if (segmentSeconds in 1..40 && asr != null &&
                        SystemClock.elapsedRealtime() - lastOut >= segmentSeconds * 1000L
                    ) {
                        // Vstříknutí ticha + getFinalResult atomicky pod modelLock (viz výše).
                        var finalJson: String? = null
                        synchronized(modelLock) {
                            if (asr === recognizer) {
                                var i = 0
                                while (running && i < 40) {  // max 4 s vnuceného ticha, obvykle stačí ~1 s
                                    if (asr.acceptWaveForm(zeros, zeros.size)) { finalJson = asr.getFinalResult(); break }
                                    i++
                                }
                            }
                        }
                        lastOut = SystemClock.elapsedRealtime()
                        if (finalJson != null) {
                            Log.i(TAG, "watchdog: vynucena koncovka po $segmentSeconds s")
                            handleUtterance(finalJson)
                        }
                    }
                }
                // Konverzační režim: po Délce konverzace bez nové věty titulek zmizí,
                // aby šlo říct opravenou větu. Poslech dál běží.
                if (convMode && !convCleared && convLastUtteranceAt != 0L &&
                    segmentSeconds in 1..40 &&
                    SystemClock.elapsedRealtime() - convLastUtteranceAt >= segmentSeconds * 1000L
                ) {
                    convCleared = true
                    if (convListenCz) lastForeignText = null  // stará věta už se nemá číst
                    overlayText?.post { overlayText?.text = "" }
                    updateNotif("Titulek zmizel — řekni větu znovu")
                    Log.i(TAG, "konverzační titulek vymazán po $segmentSeconds s bez nové věty")
                }
            }
        } catch (e: Exception) {
            Log.e(TAG, "audio loop chyba", e)
        } finally {
            try { mlWriter?.close() } catch (_: Exception) {}  // EOF pro ML Kit session
            try { rec.stop() } catch (_: Exception) {}
            try { rec.release() } catch (_: Exception) {}
            Log.i(TAG, "audio loop skončil")
        }
    }

    /** Vytvori AudioRecord podle rezimu: MIK = mikrofon, SPEAKER = playback capture (Android 10+). */
    private fun createRecorder(mode: Int, sr: Int, minBuf: Int): AudioRecord? {
        return try {
            if (mode == MODE_SPEAKER && Build.VERSION.SDK_INT >= 29) {
                val proj = pendingProjection ?: return null
                pendingProjection = null  // single-use
                // USAGE_VOICE_COMMUNICATION ZMIZMENO: AOSP AudioService.isPolicyRegisterAllowed (Android 16)
                // vyzaduje systemovou permission CAPTURE_VOICE_COMMUNICATION_OUTPUT (signature|privileged —
                // third-party app ji ziskat nemuze) -> AudioService odmitne -> "could not register audio policy".
                //zachovava se jen USAGE_MEDIA + USAGE_GAME (video/radio/hra — to treti appa muze snimat).
                val config = AudioPlaybackCaptureConfiguration.Builder(proj)
                    .addMatchingUsage(AudioAttributes.USAGE_MEDIA)
                    .addMatchingUsage(AudioAttributes.USAGE_GAME)
                    .build()
                val format = AudioFormat.Builder()
                    .setEncoding(AudioFormat.ENCODING_PCM_16BIT)
                    .setSampleRate(sr)
                    .setChannelMask(AudioFormat.CHANNEL_IN_MONO)
                    .build()
                AudioRecord.Builder()
                    .setAudioPlaybackCaptureConfig(config)
                    .setAudioFormat(format)
                    .setBufferSizeInBytes(minBuf * 4)
                    .build()
            } else {
                AudioRecord(
                    MediaRecorder.AudioSource.MIC, sr,
                    AudioFormat.CHANNEL_IN_MONO, AudioFormat.ENCODING_PCM_16BIT,
                    minBuf * 4
                )
            }.takeIf { it.state == AudioRecord.STATE_INITIALIZED }
                ?: run {
                    Log.e(TAG, "AudioRecord STATE nie je initialized (mode=$mode)")
                    null
                }
        } catch (e: Exception) {
            Log.e(TAG, "createRecorder selhal (mode=$mode)", e)
            null
        }
    }

    /** Prepne zdroj zvuku bez stopu sluzby (epoch zastavi stary loop, novy startuje). */
    private fun switchAudioMode(mode: Int) {
        Log.i(TAG, "prepinam rezim -> ${modeName(mode)}")
        audioEpoch++
        activeMode = mode
        updateNotif("Rezim: ${modeName(mode)} — poslouchám")
        val t = Thread({
            try { audioLoop(mode) } catch (e: Exception) { Log.e(TAG, "audio loop chyba", e) }
        }, "titulky-audio")
        audioThread = t
        t.start()
    }

    private fun handleUtterance(json: String?) {
        handleUtteranceText(parseVoskText(json))
    }

    /** Společná cesta pro Vosk i ML Kit: rozpoznaný text -> překlad -> overlay + SRT. */
    private fun handleUtteranceText(text: String) {
        if (text.isBlank()) return
        val src = Languages.byCode(activeLangCode)?.source ?: "?"
        Log.d(TAG, "ASR $src: $text")
        val tr = translator  // @Volatile snapshot — single read, translate may throw if closed
        val cz = try {
            tr?.translate(text) ?: text  // passthrough (CZ→CZ): translator == null
        } catch (e: Exception) {
            Log.e(TAG, "preklad selhalo", e); text
        }
        Log.d(TAG, "CZ: $cz")
        if (convListenCz) lastForeignText = cz  // fáze CZ: uložit překlad pro tlačítko 2
        if (introActive) {
            introPendingText = cz  // během úvodu jen schovat, ukáže se po 3 s
        } else {
            overlayText?.post { overlayText?.text = cz }
        }
        appendSrt(text, cz)
        updateNotif("$src: $text")
        if (convMode) {  // konverzační poslech: restart časovače vymazání titulku
            convLastUtteranceAt = SystemClock.elapsedRealtime()
            convCleared = false
        }
    }

    private fun parseVoskText(json: String?): String {
        if (json.isNullOrEmpty()) return ""
        return try { JSONObject(json).optString("text", "") } catch (e: Exception) { "" }
    }

    // ---- SRT ----

    private fun appendSrt(original: String, cz: String) {
        try {
            val startMs = System.currentTimeMillis() - serviceStart.timeInMillis
            val endMs = startMs + 2000
            srtBlocks.add(Triple(startMs, endMs, cz))
            origBlocks.add(Triple(startMs, endMs, original))
            flushSrt()
        } catch (e: Exception) {
            Log.e(TAG, "SRT zapis selhal", e)
        }
    }

    private fun flushSrt() {
        writeSrtToPhone("titulky.srt", srtBlocks, titulkyUri) { u -> titulkyUri = u }
        writeSrtToPhone("original.srt", origBlocks, originalUri) { u -> originalUri = u }
    }

    /** zapise cely SRT do Download/Titulky (MediaStore) —vzdy prepise jeden soubor */
    private fun writeSrtToPhone(name: String, blocks: List<Triple<Long, Long, String>>, cached: android.net.Uri?, store: (android.net.Uri?) -> Unit) {
        val content = blocks.mapIndexed { i, (s, e, t) ->
            "${i + 1}\n${srtTimestamp(s)} --> ${srtTimestamp(e)}\n$t\n"
        }.joinToString("\n")
        try {
            if (Build.VERSION.SDK_INT >= 29) {
                var uri = cached
                if (uri == null) {
                    val values = ContentValues().apply {
                        put(MediaStore.Downloads.DISPLAY_NAME, name)
                        put(MediaStore.Downloads.RELATIVE_PATH, "Download/Titulky")
                    }
                    uri = contentResolver.insert(MediaStore.Downloads.EXTERNAL_CONTENT_URI, values)
                }
                uri?.let {
                    store(it)
                    contentResolver.openOutputStream(it, "rwt")?.use { os -> os.write(content.toByteArray()) }
                }
            } else {
                val dir = getExternalFilesDir(null) ?: filesDir
                File(dir, name).writeText(content)
            }
        } catch (e: Exception) {
            Log.e(TAG, "SRT export $name selhal", e)
        }
    }

    private fun deleteMediaStoreSrt(name: String) {
        if (Build.VERSION.SDK_INT < 29) return
        try {
            // LIKE kvuli variantam "name.txt", "name (1).txt" atp. (MediaStore doplni příponu)
            contentResolver.delete(
                MediaStore.Downloads.EXTERNAL_CONTENT_URI,
                "${MediaStore.Downloads.DISPLAY_NAME} LIKE ?",
                arrayOf("$name%")
            )
        } catch (e: Exception) {
            Log.e(TAG, "Mazani SRT $name selhalo", e)
        }
    }

    private fun srtTimestamp(ms: Long): String {
        val h = ms / 3600000
        val m = (ms % 3600000) / 60000
        val s = (ms % 60000) / 1000
        val mil = ms % 1000
        return String.format("%02d:%02d:%02d,%03d", h, m, s, mil)
    }

    // ---- overlay ----

    private fun setupOverlay() {
        wm = getSystemService(WINDOW_SERVICE) as WindowManager
        val tv = TextView(this).apply {
            setTextColor(0xFFFFFFFF.toInt())
            setTextSize(TypedValue.COMPLEX_UNIT_SP, 20f)
            setBackgroundColor(0xCC000000.toInt())
            setPadding(32, 24, 32, 24)
            gravity = Gravity.CENTER
            text = ""
        }
        val params = WindowManager.LayoutParams(
            WindowManager.LayoutParams.MATCH_PARENT,
            WindowManager.LayoutParams.WRAP_CONTENT,
            WindowManager.LayoutParams.TYPE_APPLICATION_OVERLAY,
            WindowManager.LayoutParams.FLAG_NOT_FOCUSABLE or
                WindowManager.LayoutParams.FLAG_NOT_TOUCHABLE or
                WindowManager.LayoutParams.FLAG_LAYOUT_NO_LIMITS,
            android.graphics.PixelFormat.TRANSLUCENT
        ).apply {
            gravity = Gravity.BOTTOM or Gravity.CENTER_HORIZONTAL
            y = 200
        }
        wm?.addView(tv, params)
        overlayText = tv
    }

    /** Úvodní reklama (stejná jako Titulky_5): 3 s dvě řádky v overlayi,
     *  pak se ukáže případný schovaný titulek, jinak „Poslouchám…".
     *  Zobrazí se jen jednou za spuštění aplikace — další starty přes
     *  MIKROFON/REPRODUKTOR už reklamu neopakují. */
    private fun showIntro() {
        if (introShownThisLaunch) {
            overlayText?.text = "Poslouchám…"
            return
        }
        introShownThisLaunch = true
        introActive = true
        introPendingText = null
        val sb = SpannableStringBuilder("Program Titulky - zdarma\nsoftrobot.cz")
        sb.setSpan(
            ForegroundColorSpan(android.graphics.Color.parseColor("#ff2a2a")),
            "Program Titulky - zdarma".length + 1, sb.length,
            android.text.Spanned.SPAN_EXCLUSIVE_EXCLUSIVE,
        )
        overlayText?.text = sb
        introHandler.postDelayed({ endIntro() }, 3_000)
    }

    private fun endIntro() {
        if (!introActive) return
        introActive = false
        val pending = introPendingText
        introPendingText = null
        overlayText?.post { overlayText?.text = pending ?: "Poslouchám…" }
    }

    /** Zruší úvodní časovač (stop/onDestroy) — jinak by endIntro přepisoval overlay. */
    private fun cancelIntro() {
        introHandler.removeCallbacksAndMessages(null)
        introActive = false
        introPendingText = null
    }

    // ---- notification ----

    private fun createNotifChannel() {
        if (Build.VERSION.SDK_INT >= Build.VERSION_CODES.O) {
            val ch = NotificationChannel(CHANNEL_ID, "Titulky", NotificationManager.IMPORTANCE_LOW)
            ch.setDescription("Live titulky EN->CZ")
            getSystemService(NotificationManager::class.java)?.createNotificationChannel(ch)
        }
    }

    private fun buildNotification(text: String): Notification {
        val pairLabel = Languages.byCode(activeLangCode)?.label ?: "EN→CZ"
        return NotificationCompat.Builder(this, CHANNEL_ID)
            .setContentTitle("Titulky $pairLabel")
            .setContentText(text)
            .setSmallIcon(android.R.drawable.ic_btn_speak_now)
            .setOngoing(true)
            .setPriority(NotificationCompat.PRIORITY_LOW)
            .build()
    }

    private fun updateNotif(text: String) {
        try {
            val nm = getSystemService(NotificationManager::class.java)
            nm?.notify(NOTIF_ID, buildNotification(text))
        } catch (_: Exception) {}
    }

    private fun stopForegroundCompat() {
        if (Build.VERSION.SDK_INT >= Build.VERSION_CODES.N) {
            stopForeground(STOP_FOREGROUND_REMOVE)
        } else {
            @Suppress("DEPRECATION")
            stopForeground(true)
        }
    }

    override fun onDestroy() {
        super.onDestroy()
        running = false
        convActive = false; convPhase = ""
        try { speechSynth?.stop() } catch (_: Exception) {}
        speechSynth = null
        cancelIntro()
        try { audioThread?.interrupt() } catch (_: Exception) {}
        // Než zavřeme modely, počkej, než audio thread dobehne — jinak by acceptWaveForm
        // volal na právě uvolněném Recognizeru (native use-after-free → SIGSEGV/SIGABRT).
        val t = audioThread
        if (t != null && t !== Thread.currentThread()) {
            try { t.join(1000) } catch (_: InterruptedException) {}
        }
        try { wm?.removeView(overlayText) } catch (_: Exception) {}
        overlayText = null
        try { mlKit?.stop() } catch (_: Exception) {}
        mlKit = null
        useMlKit = false
        synchronized(modelLock) {
            try { translator?.close() } catch (_: Exception) {}
            try { recognizer?.close() } catch (_: Exception) {}
            try { voskModel?.close() } catch (_: Exception) {}
            translator = null
            recognizer = null
            voskModel = null
        }
        Log.i(TAG, "onDestroy")
    }
}