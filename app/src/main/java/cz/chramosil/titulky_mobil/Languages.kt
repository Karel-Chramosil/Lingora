package cz.chramosil.titulky_mobil

import android.content.Context
import java.io.File

/**
 * Registr jazykových párů pro výběr v UI (tlačítko „Jazyk ▼").
 *
 * Zdroje modelů pro každý pár:
 *  - BUNDLED: modely jsou v assets APK (EN→CZ překlad + ASR, CZ→CZ ASR) — funguje ihned offline
 *  - DISK:    modely leží na disku zařízení (SSD) v getExternalFilesDir/models/<kód>/
 *              a uživatel je přes adb nahraje; při výběru se nactou do RAM a předchozí
 *              model se uvolní (viz SubtitleService.releaseModels)
 *
 * CZ→CZ je SPECIÁL: žádný překlad — český hovor (mikrofon i reproduktor) se
 * pouze přepíše do titulků (passthrough, translator = null).
 */
object Languages {

    const val DEFAULT_CODE = "EN-CZ"

    enum class Source { BUNDLED, DISK }

    data class LangPair(
        val code: String,          // "EN-CZ", "CZ-CZ", "DE-CZ", ...
        val label: String,         // zobrazení v dialogu: "EN → CZ"
        val source: String,        // jazyk vstupu do ASR: "EN", "CZ", "DE", ...
        val target: String,        // jazyk výstupu: vždy "CZ"
        val passthrough: Boolean,  // true = přepis bez překladu (CZ→CZ)
        val modelSource: Source,   // BUNDLED = v assets, DISK = na disku zařízení
        val voskAssetZip: String? = null,  // assets: Vosk ASR model pro zdrojový jazyk
        val voskAssetDir: String? = null,  // název adresáře v filesDir pro ASR model
        // Cascade: kód páru, přes který se překládá (FR-CZ -> "EN-CZ" = FR→EN→CZ).
        // null = jeden překladový skok (přímý model nebo passthrough).
        val cascadeVia: String? = null,
    )

    /** Pořadí podle zadání uživatele (E→CZ bereme jako ES = španělština, UK = ukrajinština). */
    val ALL: List<LangPair> = listOf(
        LangPair("CZ-CZ", "CZ → CZ", "CZ", "CZ", passthrough = true,  modelSource = Source.BUNDLED,
                 voskAssetZip = "vosk-model-cs.zip", voskAssetDir = "vosk-model-cs"),
        LangPair("EN-CZ", "EN → CZ", "EN", "CZ", passthrough = false, modelSource = Source.BUNDLED,
                 voskAssetZip = "vosk-model-en.zip", voskAssetDir = "vosk-model-en"),
        LangPair("DE-CZ", "DE → CZ", "DE", "CZ", passthrough = false, modelSource = Source.DISK),
        LangPair("FR-CZ", "FR → CZ", "FR", "CZ", passthrough = false, modelSource = Source.DISK,
                 cascadeVia = "EN-CZ"),  // cascade FR→EN→CZ (přímý FR→CZ opus-mt neexistuje)
        LangPair("IT-CZ", "IT → CZ", "IT", "CZ", passthrough = false, modelSource = Source.DISK,
                 cascadeVia = "EN-CZ"),  // cascade IT→EN→CZ
        LangPair("ES-CZ", "ES → CZ", "ES", "CZ", passthrough = false, modelSource = Source.DISK),
        LangPair("PL-CZ", "PL → CZ", "PL", "CZ", passthrough = false, modelSource = Source.DISK,
                 cascadeVia = "EN-CZ"),  // cascade PL→EN→CZ
        LangPair("UK-CZ", "UK → CZ", "UK", "CZ", passthrough = false, modelSource = Source.DISK),
        LangPair("RUS-CZ", "RUS → CZ", "RUS", "CZ", passthrough = false, modelSource = Source.DISK,
                 cascadeVia = "EN-CZ"),  // cascade RUS→EN→CZ
        LangPair("CHN-CZ", "CHN → CZ", "CHN", "CZ", passthrough = false, modelSource = Source.DISK,
                 cascadeVia = "EN-CZ"),  // cascade CHN→EN→CZ (opus-mt-zh-en); ASR ML Kit cmn-Hans-CN (beta)
        LangPair("JP-CZ", "JP → CZ", "JP", "CZ", passthrough = false, modelSource = Source.DISK,
                 cascadeVia = "EN-CZ"),  // cascade JP→EN→CZ (opus-mt-ja-en); ASR ML Kit ja-JP (beta)
    )

    fun byCode(code: String?): LangPair? = ALL.firstOrNull { it.code == code } ?: byCode(DEFAULT_CODE)

    /**
     * Adresář s modely páru na disku zařízení:
     *   /sdcard/Android/data/cz.chramosil.titulky_mobil/files/models/<kód>/
     * Očekávané soubory (DISK páry): asr.zip, encoder.onnx, decoder.onnx,
     * vocab.json, source_scores.json
     */
    fun diskDir(context: Context, code: String): File =
        File(context.getExternalFilesDir(null), "models/$code")

    /** Soubory které musí být v diskDir pro DISK pár (prázdné = BUNDLED nemá pevnou konvenci). */
    val DISK_REQUIRED_FILES = listOf("asr.zip", "encoder.onnx", "decoder.onnx", "vocab.json", "source_scores.json")

    /**
     * Je pár připraven k běhu?
     *  - BUNDLED: ano (modely v assets)
     *  - DISK:    ano, pokud v diskDir leží všechny DISK_REQUIRED_FILES
     */
    fun isReady(context: Context, pair: LangPair): Boolean = when (pair.modelSource) {
        Source.BUNDLED -> true
        Source.DISK -> {
            val dir = diskDir(context, pair.code)
            DISK_REQUIRED_FILES.all { File(dir, it).exists() && File(dir, it).length() > 0 }
        }
    }

    /** Chybějící soubory DISK páru (pro Toast hlášku); prázdný seznam = vše OK. */
    fun missingFiles(context: Context, pair: LangPair): List<String> {
        if (pair.modelSource != Source.DISK) return emptyList()
        val dir = diskDir(context, pair.code)
        return DISK_REQUIRED_FILES.filter { !File(dir, it).exists() || File(dir, it).length() == 0L }
    }

    /**
     * Tokeny pro BUNDLED překlad (EN→CZ): decoder_start=62508, EOS=0, max 64 nových tokenů.
     * Stejné konstanty jako dříve v Translator/UnigramTokenizer — chování bez změny.
     */
    fun tokensBundled(): Triple<Int, Int, Int> = Triple(62508, 0, 64)

    /**
     * Tokeny pro DISK překlad. Marian modely různých jazykových párů mají různou
     * slovní zásobu, proto se tokeny čtou zvolního `meta.json` v diskDir:
     *   {"start_id": 62508, "eos_id": 0, "max_new": 64}
     * Bez meta.json se použijí výchozí hodnoty (62508/0/64) + warning do logu.
     */
    /**
     * Locale pro ML Kit GenAI Speech Recognition (Basic, on-device).
     * Podporované dle Google docs (2026-12): en-US + beta de-DE, fr-FR, it-IT,
     * es-ES, pl-PL, ru-RU, ja-JP, cmn-Hans-CN. **cs-CZ ani uk-UA v seznamu
     * nejsou** — pro CZ/UK vrací null a ASR zůstává Vosk (CZ→CZ je povinný
     * pár, ale ML Kit ho neumí; Vosk small-cs má WER ~21 % a větší CS model
     * neexistuje). Advanced mód (Pixel 10/11, Gemini Nano) na A25 není dostupný.
     */
    fun mlKitLocale(source: String): java.util.Locale? = when (source) {
        "EN" -> java.util.Locale.US
        "DE" -> java.util.Locale.GERMANY
        "FR" -> java.util.Locale.FRANCE
        "IT" -> java.util.Locale.ITALY
        "ES" -> java.util.Locale("es", "ES")
        "PL" -> java.util.Locale("pl", "PL")
        "RUS" -> java.util.Locale("ru", "RU")
        "CHN" -> java.util.Locale.Builder().setLanguage("cmn").setScript("Hans").setRegion("CN").build()
        "JP" -> java.util.Locale.JAPAN
        else -> null
    }

    fun tokensDisk(context: Context, pair: LangPair): Triple<Int, Int, Int> =
        tokensDiskByDir(diskDir(context, pair.code), pair.code)

    /** Tokeny z meta.json v daném adresáři modelu (DISK páry i reverzní CZ→XX). */
    fun tokensDiskByDir(dir: File, codeLabel: String): Triple<Int, Int, Int> {
        val f = File(dir, "meta.json")
        return try {
            if (f.exists() && f.length() > 0) {
                val o = org.json.JSONObject(f.readText(Charsets.UTF_8))
                Triple(o.optInt("start_id", 62508), o.optInt("eos_id", 0), o.optInt("max_new", 64))
            } else {
                android.util.Log.w("Languages", "meta.json chybí pro $codeLabel — použity výchozí tokeny 62508/0/64")
                Triple(62508, 0, 64)
            }
        } catch (e: Exception) {
            android.util.Log.w("Languages", "meta.json pro $codeLabel chybí/nečetné — výchozí tokeny", e)
            Triple(62508, 0, 64)
        }
    }

    // ---- Reverzní překlad CZ -> cizí jazyk (konverzační režim, tlačítko 1) ----
    /** Adresář reverzního modelu: getExternalFilesDir/models/CZ-<ZDROJ> (např. CZ-EN). */
    fun reverseDir(context: Context, foreignSource: String): File =
        File(context.getExternalFilesDir(null), "models/CZ-$foreignSource")

    /** Soubory reverzního modelu (bez asr.zip — ASR češtiny je v assets APK). */
    val REVERSE_REQUIRED_FILES = listOf("encoder.onnx", "decoder.onnx", "vocab.json", "source_scores.json")

    /** Reverzní cascade: cizí jazyk -> mezipar, přes který se překládá (ES: CZ->EN->ES).
     *  Přímý opus-mt-cs-es neexistuje. Ostatní jazyky mají přímý model CZ-<XX>. */
    val REVERSE_CASCADE_VIA: Map<String, String> = mapOf("ES" to "EN")

    /** Adresář modelu páru <FROM>-<TO> na disku (reverzní i druhý skok cascade). */
    fun pairDir(context: Context, fromSource: String, toSource: String): File =
        File(context.getExternalFilesDir(null), "models/$fromSource-$toSource")

    private fun dirReady(dir: File): Boolean =
        REVERSE_REQUIRED_FILES.all { File(dir, it).exists() && File(dir, it).length() > 0 }

    /** Veřejná verze pro SubtitleService (výběr disk vs. assets při načítání). */
    fun dirReadyPublic(dir: File): Boolean = dirReady(dir)

    private fun dirMissing(dir: File): List<String> =
        REVERSE_REQUIRED_FILES.filter { !File(dir, it).exists() || File(dir, it).length() == 0L }

    /** Reverzní model v assets APK (od v1.1.0 zabalený — funguje bez PC/adb). */
    fun assetReverseReady(context: Context, fromSource: String, toSource: String): Boolean {
        val prefix = "models/reverse/$fromSource-$toSource"
        return REVERSE_REQUIRED_FILES.all { name ->
            try { context.assets.open("$prefix/$name").use { true } } catch (_: Exception) { false }
        }
    }

    /** Tokeny reverzního modelu z meta.json v assets (fallback, když není na disku). */
    fun tokensFromAssets(context: Context, fromSource: String, toSource: String): Triple<Int, Int, Int> {
        return try {
            context.assets.open("models/reverse/$fromSource-$toSource/meta.json").use { ins ->
                val o = org.json.JSONObject(String(ins.readBytes(), Charsets.UTF_8))
                Triple(o.optInt("start_id", 62508), o.optInt("eos_id", 0), o.optInt("max_new", 64))
            }
        } catch (e: Exception) {
            android.util.Log.w("Languages", "meta.json v assets pro $fromSource-$toSource chybí — výchozí tokeny", e)
            Triple(62508, 0, 64)
        }
    }

    fun reverseReady(context: Context, foreignSource: String): Boolean {
        val via = REVERSE_CASCADE_VIA[foreignSource]
        return if (via != null) {
            (dirReady(pairDir(context, "CZ", via)) || assetReverseReady(context, "CZ", via)) &&
                (dirReady(pairDir(context, via, foreignSource)) || assetReverseReady(context, via, foreignSource))
        } else {
            dirReady(reverseDir(context, foreignSource)) || assetReverseReady(context, "CZ", foreignSource)
        }
    }

    fun reverseMissing(context: Context, foreignSource: String): List<String> {
        val via = REVERSE_CASCADE_VIA[foreignSource]
        return if (via != null) {
            dirMissing(pairDir(context, "CZ", via)) + dirMissing(pairDir(context, via, foreignSource))
        } else {
            dirMissing(reverseDir(context, foreignSource))
        }
    }

    /** Locale pro systémové TTS (přečtení přeložené věty, tlačítko 2). */
    fun ttsLocale(source: String): java.util.Locale = when (source) {
        "CZ" -> java.util.Locale("cs", "CZ")
        "EN" -> java.util.Locale.US
        "DE" -> java.util.Locale.GERMANY
        "FR" -> java.util.Locale.FRANCE
        "IT" -> java.util.Locale.ITALY
        "ES" -> java.util.Locale("es", "ES")
        "PL" -> java.util.Locale("pl", "PL")
        "UK" -> java.util.Locale("uk", "UA")
        "RUS" -> java.util.Locale("ru", "RU")
        "CHN" -> java.util.Locale.Builder().setLanguage("cmn").setScript("Hans").setRegion("CN").build()
        "JP" -> java.util.Locale.JAPAN
        else -> java.util.Locale.US
    }
}