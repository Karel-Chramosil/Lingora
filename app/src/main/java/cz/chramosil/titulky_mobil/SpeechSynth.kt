package cz.chramosil.titulky_mobil

import android.content.Context
import android.speech.tts.TextToSpeech
import android.speech.tts.UtteranceProgressListener
import android.util.Log
import java.util.Locale
import java.util.UUID
import java.util.concurrent.CountDownLatch
import java.util.concurrent.TimeUnit
import java.util.concurrent.atomic.AtomicBoolean

/**
 * Přečtení přeložené věty systémovým TTS (offline hlasy zařízení).
 *
 * NeuTTS Nano se zatím nepoužívá: stažený je jen backbone GGUF, chybí codec
 * soubor, model čte jen IPA fonémy (potřebuje espeak) a běží přes llama.cpp —
 * nativní build pro Android není v projektu. Systémové TTS funguje hned
 * s nainstalovanými hlasy; výměna za NeuTTS se udělá na tomto rozhraní.
 */
class SpeechSynth(
    context: Context,
    private val onDone: () -> Unit,
    private val onUnavailable: (String) -> Unit,
) : TextToSpeech.OnInitListener {

    companion object { const val TAG = "SpeechSynth" }

    private var tts: TextToSpeech? = null
    private var ready = false
    private val initLatch = CountDownLatch(1)
    private val doneFired = AtomicBoolean(false)

    init {
        tts = TextToSpeech(context.applicationContext, this)
    }

    override fun onInit(status: Int) {
        try {
            if (status == TextToSpeech.SUCCESS) {
            ready = true
            tts?.setOnUtteranceProgressListener(object : UtteranceProgressListener() {
                override fun onDone(utteranceId: String?) { fireDone() }
                override fun onError(utteranceId: String?) { fireDone() }
                override fun onStart(utteranceId: String?) {}
            })
        } else {
            Log.w(TAG, "TTS init selhalo (status=$status)")
            onUnavailable("Text-to-speech se nepodařilo inicializovat")
        }
        } finally { initLatch.countDown() }
    }

    private fun fireDone() {
        if (doneFired.compareAndSet(false, true)) onDone()
    }

    /** @return true, když byla věta odeslána k přečtení. */
    fun speak(text: String, locale: Locale): Boolean {
        val engine = tts ?: return false
        if (!initLatch.await(5, TimeUnit.SECONDS) || !ready) {
            onUnavailable("Text-to-speech se nepodařilo inicializovat")
            return false
        }
        doneFired.set(false)
        val r = engine.setLanguage(locale)
        if (r == TextToSpeech.LANG_MISSING_DATA || r == TextToSpeech.LANG_NOT_SUPPORTED) {
            onUnavailable("Hlas pro jazyk $locale není v zařízení nainstalován")
            return false
        }
        return engine.speak(text, TextToSpeech.QUEUE_FLUSH, null, UUID.randomUUID().toString()) ==
            TextToSpeech.SUCCESS
    }

    fun stop() {
        try { tts?.stop() } catch (_: Exception) {}
        try { tts?.shutdown() } catch (_: Exception) {}
        tts = null
        ready = false
    }
}
