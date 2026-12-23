package cz.chramosil.titulky_mobil

import android.content.res.ColorStateList
import android.graphics.Color
import android.Manifest
import android.content.Intent
import android.content.pm.PackageManager
import android.media.projection.MediaProjectionManager
import android.os.Build
import android.os.Bundle
import android.widget.Button
import android.widget.TextView
import android.widget.Toast
import androidx.appcompat.app.AlertDialog
import androidx.appcompat.app.AppCompatActivity
import androidx.core.app.ActivityCompat
import androidx.core.content.ContextCompat
import androidx.core.content.FileProvider
import java.io.File

/**
 * Jednoduché UI: tlačítko START/STOP + status.
 * Permission flow: RECORD_AUDIO (mic) + SYSTEM_ALERT_WINDOW (overlay titulků).
 */
class MainActivity : AppCompatActivity() {

    private lateinit var statusText: TextView
    private lateinit var micButton: Button
    private lateinit var spkButton: Button
    private lateinit var langButton: Button
    private lateinit var asrButton: Button
    private lateinit var convCzButton: Button
    private lateinit var convSpkButton: Button
    /** Požadavek konverzačního tlačítka čekající na oprávnění (0 = CZ, 1 = cizí jazyk). */
    private var pendingConv: Int? = null
    private var selectedLangCode = Languages.DEFAULT_CODE
    private var asrEngine = "MLKIT"
    private lateinit var segValue: TextView
    private var segSeconds = 5
    private var pendingMode = SubtitleService.MODE_MIC

    companion object {
        private const val REQ_AUDIO = 101
        private const val REQ_OVERLAY = 102
        private const val REQ_PROJECTION = 103
        private const val PREFS = "titulky_prefs"
        private const val KEY_SEG = "seg_seconds"
        private const val KEY_LANG = "lang_code"
        private const val KEY_ASR = "asr_engine"
        /** Světle modré podbarvení aktivního tlačítka. */
        private val ACTIVE_TINT = Color.rgb(0xBB, 0xDE, 0xFB)
    }

    override fun onCreate(savedInstanceState: Bundle?) {
        super.onCreate(savedInstanceState)
        setContentView(R.layout.activity_main)

        statusText = findViewById(R.id.statusText)
        micButton = findViewById(R.id.micButton)
        spkButton = findViewById(R.id.spkButton)
        langButton = findViewById(R.id.langButton)
        asrButton = findViewById(R.id.asrButton)
        convCzButton = findViewById(R.id.convCzButton)
        convSpkButton = findViewById(R.id.convSpkButton)

        // ASR motor: MLKIT (výchozí) / VOSK — perzistentní, při běhu přepne modely
        asrEngine = getSharedPreferences(PREFS, MODE_PRIVATE)
            .getString(KEY_ASR, "MLKIT") ?: "MLKIT"
        if (asrEngine != "MLKIT" && asrEngine != "VOSK") asrEngine = "MLKIT"
        SubtitleService.asrEngine = asrEngine
        updateAsrButton()
        asrButton.setOnClickListener { toggleAsrEngine() }

        // Jazykový pár: perzistentní v prefs, při vstupu sladěno se službou
        selectedLangCode = getSharedPreferences(PREFS, MODE_PRIVATE)
            .getString(KEY_LANG, Languages.DEFAULT_CODE) ?: Languages.DEFAULT_CODE
        if (Languages.byCode(selectedLangCode) == null) selectedLangCode = Languages.DEFAULT_CODE
        SubtitleService.activeLangCode = selectedLangCode
        updateLangButton()
        langButton.setOnClickListener { pickLanguage() }

        micButton.setOnClickListener { toggleMode(SubtitleService.MODE_MIC) }
        spkButton.setOnClickListener { toggleMode(SubtitleService.MODE_SPEAKER) }
        convCzButton.setOnClickListener { convPress(0) }
        convSpkButton.setOnClickListener { convPress(1) }
        findViewById<Button>(R.id.giftButton).setOnClickListener { openGift() }

        // Délka konverzace (1–40 s): ▼/▲ jako na PC verzi Titulky_5
        segValue = findViewById(R.id.segValue)
        segSeconds = getSharedPreferences(PREFS, MODE_PRIVATE).getInt(KEY_SEG, 5).coerceIn(1, 40)
        SubtitleService.segmentSeconds = segSeconds
        segValue.text = "$segSeconds s"
        findViewById<Button>(R.id.segDown).setOnClickListener { stepSeg(-1) }
        findViewById<Button>(R.id.segUp).setOnClickListener { stepSeg(1) }

        // stav při vstupu
        updateStatus()
    }

    /** Posune "Délku konverzace" o delta (1–40 s), uloží a applies live do běžící služby. */
    private fun stepSeg(delta: Int) {
        val newVal = (segSeconds + delta).coerceIn(1, 40)
        if (newVal == segSeconds) return
        segSeconds = newVal
        getSharedPreferences(PREFS, MODE_PRIVATE).edit().putInt(KEY_SEG, segSeconds).apply()
        SubtitleService.segmentSeconds = segSeconds  // @Volatile — audio loop čte živě
        segValue.text = "$segSeconds s"
    }

    /** Prepne rezim: mikrofon <-> reproduktor (loopback). Stejny rezim = toggle stop. */
    private fun toggleMode(mode: Int) {
        pendingMode = mode
        if (SubtitleService.running && SubtitleService.activeMode == mode) {
            sendStop()
            return
        }
        // 1) mic + notification permission (FGS typ mikrofon se pouziva v obeh rezimech)
        val micOk = ContextCompat.checkSelfPermission(this, Manifest.permission.RECORD_AUDIO) == PackageManager.PERMISSION_GRANTED
        val notifOk = Build.VERSION.SDK_INT < Build.VERSION_CODES.TIRAMISU ||
            ContextCompat.checkSelfPermission(this, Manifest.permission.POST_NOTIFICATIONS) == PackageManager.PERMISSION_GRANTED
        if (!micOk || !notifOk) {
            val perms = mutableListOf(Manifest.permission.RECORD_AUDIO)
            if (!notifOk) perms.add(Manifest.permission.POST_NOTIFICATIONS)
            ActivityCompat.requestPermissions(this, perms.toTypedArray(), REQ_AUDIO)
            return
        }
        // 2) overlay permission (pro titulky pres dalsi aplikace)
        if (!android.provider.Settings.canDrawOverlays(this)) {
            Toast.makeText(this, "Overlay permission vyžadována", Toast.LENGTH_LONG).show()
            val intent = Intent(android.provider.Settings.ACTION_MANAGE_OVERLAY_PERMISSION,
                android.net.Uri.parse("package:$packageName"))
            startActivity(intent)
            return
        }
        // 3) reproduktor rezim: MediaProjection consent (Android 10+; na 14+ dialog vzdy)
        if (mode == SubtitleService.MODE_SPEAKER) {
            if (Build.VERSION.SDK_INT >= 29) {
                // Android 14+ (targetSdk 34+): getMediaProjection SECURITY odmitne bez BEZICI FGS
                // typu mediaProjection — sluzbe posleme PREPARE (spusti FGS s timto typem), teprve
                // pak se zobrazi consent dialog. getMediaProjection uz vola az SLUZBA.
                sendPrepare()
                val mgr = getSystemService(MediaProjectionManager::class.java)
                startActivityForResult(mgr.createScreenCaptureIntent(), REQ_PROJECTION)
            } else {
                Toast.makeText(this, "Zvuk z reproduktoru vyžaduje Android 10+", Toast.LENGTH_LONG).show()
            }
            return
        }
        sendStart(mode)
    }

    /** Konverzační tlačítka: 0 = mikrofon CZ (poslech češtiny -> překlad),
     *  1 = reproduktor cizí jazyk (přečte větu, pak poslech v cizím jazyku). */
    private fun convPress(which: Int) {
        val pair = Languages.byCode(selectedLangCode)
        if (pair == null || pair.passthrough) {
            Toast.makeText(this, "Vyber nejdřív cizí jazyk tlačítkem JAZYK", Toast.LENGTH_LONG).show()
            return
        }
        if (which == 0 && !Languages.reverseReady(this, pair.source)) {
            Toast.makeText(
                this,
                "Reverzní model CZ→${pair.source} chybí (${Languages.reverseMissing(this, pair.source).joinToString()}).\nUmístění: ${Languages.reverseDir(this, pair.source).absolutePath}",
                Toast.LENGTH_LONG,
            ).show()
            return
        }
        if (which == 1 && !SubtitleService.running) {
            Toast.makeText(this, "Nejdřív řekni větu tlačítkem CZ", Toast.LENGTH_LONG).show()
            return
        }
        // Oprávnění: mikrofon + notifikace + overlay (stejně jako toggleMode, bez MediaProjection)
        val micOk = ContextCompat.checkSelfPermission(this, Manifest.permission.RECORD_AUDIO) == PackageManager.PERMISSION_GRANTED
        val notifOk = Build.VERSION.SDK_INT < Build.VERSION_CODES.TIRAMISU ||
            ContextCompat.checkSelfPermission(this, Manifest.permission.POST_NOTIFICATIONS) == PackageManager.PERMISSION_GRANTED
        if (!micOk || !notifOk) {
            pendingConv = which
            val perms = mutableListOf(Manifest.permission.RECORD_AUDIO)
            if (!notifOk) perms.add(Manifest.permission.POST_NOTIFICATIONS)
            ActivityCompat.requestPermissions(this, perms.toTypedArray(), REQ_AUDIO)
            return
        }
        if (!android.provider.Settings.canDrawOverlays(this)) {
            Toast.makeText(this, "Overlay permission vyžadována", Toast.LENGTH_LONG).show()
            startActivity(Intent(android.provider.Settings.ACTION_MANAGE_OVERLAY_PERMISSION,
                android.net.Uri.parse("package:$packageName")))
            return
        }
        sendConv(which)
    }

    private fun sendConv(which: Int) {
        val intent = Intent(this, SubtitleService::class.java).apply {
            action = if (which == 0) SubtitleService.ACTION_CONV_CZ else SubtitleService.ACTION_CONV_SPEAK
            putExtra(SubtitleService.EXTRA_LANG, selectedLangCode)
        }
        if (Build.VERSION.SDK_INT >= Build.VERSION_CODES.O) startForegroundService(intent) else startService(intent)
        updateStatusDelayed()
    }

    /** Popisky konverzačních tlačítek: CZ a zdrojový jazyk vybraného páru. */
    private fun updateConvButtons() {
        val pair = Languages.byCode(selectedLangCode)
        convCzButton.text = "CZ"
        convSpkButton.text = pair?.source ?: "EN"
        val czActive = SubtitleService.convActive && SubtitleService.convPhase == "CZ"
        val spkActive = SubtitleService.convActive &&
            (SubtitleService.convPhase == "SPEAKING" || SubtitleService.convPhase == "FOREIGN")
        convCzButton.backgroundTintList = if (czActive) ColorStateList.valueOf(ACTIVE_TINT) else null
        convSpkButton.backgroundTintList = if (spkActive) ColorStateList.valueOf(ACTIVE_TINT) else null
    }

    /** „Váš dar” — stejná funkce jako v Titulky_5 (open_gift): otevře dar.pdf.
     *  PDF je v assets; Android 7+ neumí file:// URI, proto se nakopíruje do
     *  cacheDir a otevře přes FileProvider. */
    private fun openGift() {
        try {
            val out = File(cacheDir, "dar.pdf")
            assets.open("dar.pdf").use { input ->
                out.outputStream().use { output -> input.copyTo(output) }
            }
            val uri = FileProvider.getUriForFile(this, "${packageName}.fileprovider", out)
            startActivity(Intent(Intent.ACTION_VIEW).apply {
                setDataAndType(uri, "application/pdf")
                addFlags(Intent.FLAG_GRANT_READ_URI_PERMISSION)
            })
        } catch (e: Exception) {
            Toast.makeText(this, R.string.gift_open_failed, Toast.LENGTH_LONG).show()
        }
    }

    override fun onActivityResult(requestCode: Int, resultCode: Int, data: Intent?) {
        super.onActivityResult(requestCode, resultCode, data)
        if (requestCode == REQ_PROJECTION) {
            if (resultCode == RESULT_OK && data != null) {
                // getMediaProjection vola az SLUZBA (ma bezici FGS typu mediaProjection — viz prepareProjectionFgs)
                sendStart(SubtitleService.MODE_SPEAKER, resultCode, data)
            } else {
                sendStop()  // consent zrušen — FGS mediaProjection ze sendPrepare() musime vypnout
                Toast.makeText(this, "Bez souhlasu nelze přenášet zvuk z reproduktoru", Toast.LENGTH_LONG).show()
            }
        }
    }

    private fun sendStart(mode: Int, resultCode: Int? = null, resultData: Intent? = null) {
        val intent = Intent(this, SubtitleService::class.java).apply {
            action = SubtitleService.ACTION_START
            putExtra(SubtitleService.EXTRA_MODE, mode)
            putExtra(SubtitleService.EXTRA_LANG, selectedLangCode)
            if (resultCode != null) putExtra(SubtitleService.EXTRA_RESULT_CODE, resultCode)
            if (resultData != null) putExtra(SubtitleService.EXTRA_RESULT_DATA, resultData)
        }
        if (Build.VERSION.SDK_INT >= Build.VERSION_CODES.O) {
            startForegroundService(intent)
        } else {
            startService(intent)
        }
        updateStatusDelayed()
    }

    /** Android 14+: FGS typu mediaProjection MUZI bezet jiz pred consent dialogem (getMediaProjection bez nej security exception). */
    private fun sendPrepare() {
        val intent = Intent(this, SubtitleService::class.java).apply {
            action = SubtitleService.ACTION_PREPARE_PROJECTION
        }
        if (Build.VERSION.SDK_INT >= Build.VERSION_CODES.O) {
            startForegroundService(intent)
        } else {
            startService(intent)
        }
    }

    private fun sendStop() {
        val intent = Intent(this, SubtitleService::class.java).apply {
            action = SubtitleService.ACTION_STOP
        }
        startService(intent)
        updateStatusDelayed()
    }

    /** Služba startuje/stopuje async — refresh stavu několikrát po chvíli. */
    private fun updateStatusDelayed() {
        updateStatus()
        for (d in longArrayOf(500, 1500, 3000)) {
            statusText.postDelayed({ updateStatus() }, d)
        }
    }

    /** Popisek tlačítka jazyka: „Jazyk: EN → CZ ▼". */
    private fun updateLangButton() {
        val pair = Languages.byCode(selectedLangCode)
        langButton.text = getString(R.string.btn_lang_fmt, pair?.label ?: "EN → CZ")
        updateConvButtons()
    }

    /** Popisek tlačítka ASR motoru. */
    private fun updateAsrButton() {
        asrButton.text = if (asrEngine == "MLKIT") "ASR: ML Kit ▼" else "ASR: Vosk ▼"
    }

    /** Přepne ASR motor; pokud služba běží, ACTION_SET_LANG znovu načte modely s novým motorem. */
    private fun toggleAsrEngine() {
        asrEngine = if (asrEngine == "MLKIT") "VOSK" else "MLKIT"
        getSharedPreferences(PREFS, MODE_PRIVATE).edit().putString(KEY_ASR, asrEngine).apply()
        SubtitleService.asrEngine = asrEngine
        updateAsrButton()
        Toast.makeText(this, if (asrEngine == "MLKIT") "ASR: ML Kit (CZ/UK zůstává Vosk)" else "ASR: Vosk", Toast.LENGTH_SHORT).show()
        if (SubtitleService.running) {
            val intent = Intent(this, SubtitleService::class.java).apply {
                action = SubtitleService.ACTION_SET_LANG
                putExtra(SubtitleService.EXTRA_LANG, selectedLangCode)
            }
            startService(intent)
        }
    }

    /** Dialog výběru jazykového páru: ✓ = připraveno, „model chybí" = musí se nejdřív nahrát na disk. */
    private fun pickLanguage() {
        val pairs = Languages.ALL
        val labels = pairs.map { p ->
            if (Languages.isReady(this, p)) "${p.label}  ✓" else "${p.label}  — model chybí"
        }.toTypedArray()
        val checked = pairs.indexOfFirst { it.code == selectedLangCode }.coerceAtLeast(0)
        AlertDialog.Builder(this)
            .setTitle(R.string.dlg_lang_title)
            .setSingleChoiceItems(labels, checked) { dialog, which ->
                val pair = pairs[which]
                val missing = Languages.missingFiles(this, pair)
                if (missing.isNotEmpty()) {
                    Toast.makeText(
                        this,
                        getString(R.string.lang_not_ready, pair.label, missing.joinToString(),
                            Languages.diskDir(this, pair.code).absolutePath),
                        Toast.LENGTH_LONG,
                    ).show()
                    return@setSingleChoiceItems  // dialog necháme otevřený, ať si uživatel vybere jiný
                }
                selectLanguage(pair.code)
                dialog.dismiss()
            }
            .setNegativeButton(android.R.string.cancel, null)
            .show()
    }

    /** Uloží výběr a pokud služba běží, live přepne modely (uvolní předchozí). */
    private fun selectLanguage(code: String) {
        if (code == selectedLangCode) return
        selectedLangCode = code
        getSharedPreferences(PREFS, MODE_PRIVATE).edit().putString(KEY_LANG, code).apply()
        SubtitleService.activeLangCode = code
        updateLangButton()
        updateStatus()
        if (SubtitleService.running) {
            val intent = Intent(this, SubtitleService::class.java).apply {
                action = SubtitleService.ACTION_SET_LANG
                putExtra(SubtitleService.EXTRA_LANG, code)
            }
            startService(intent)
        }
    }

    private fun updateStatus() {
        val pair = Languages.byCode(SubtitleService.activeLangCode)
        statusText.text = when {
            SubtitleService.convActive && SubtitleService.convPhase == "CZ" ->
                "Konverzace — poslouchám CZ…"
            SubtitleService.convActive && SubtitleService.convPhase == "SPEAKING" ->
                "Konverzace — říkám ${pair?.source ?: ""}…"
            SubtitleService.convActive && SubtitleService.convPhase == "FOREIGN" ->
                "Konverzace — poslouchám ${pair?.source ?: ""}…"
            SubtitleService.convActive -> "Konverzace připravena — stiskni CZ nebo ${pair?.source ?: ""}"
            !SubtitleService.running -> "Stopped"
            SubtitleService.activeMode == SubtitleService.MODE_SPEAKER -> "Běží — reproduktor (loopback) · ${pair?.label ?: ""}"
            else -> "Běží — mikrofon · ${pair?.label ?: ""}"
        }
        // Aktivní režim = světle modře podbarvené tlačítko
        val micActive = SubtitleService.running && SubtitleService.activeMode == SubtitleService.MODE_MIC
        val spkActive = SubtitleService.running && SubtitleService.activeMode == SubtitleService.MODE_SPEAKER
        micButton.backgroundTintList = if (micActive) ColorStateList.valueOf(ACTIVE_TINT) else null
        spkButton.backgroundTintList = if (spkActive) ColorStateList.valueOf(ACTIVE_TINT) else null
        updateConvButtons()
    }

    override fun onRequestPermissionsResult(
        requestCode: Int,
        permissions: Array<out String>,
        grantResults: IntArray
    ) {
        super.onRequestPermissionsResult(requestCode, permissions, grantResults)
        if (requestCode == REQ_AUDIO) {
            if (grantResults.isNotEmpty() && grantResults[0] == PackageManager.PERMISSION_GRANTED) {
                val conv = pendingConv
                pendingConv = null
                if (conv != null) convPress(conv) else toggleMode(pendingMode)
            } else {
                Toast.makeText(this, "Microphone permission required", Toast.LENGTH_LONG).show()
            }
        }
    }

    override fun onResume() {
        super.onResume()
        updateStatus()
    }
}