package cz.chramosil.titulky_mobil

import android.os.ParcelFileDescriptor
import android.util.Log
import com.google.mlkit.genai.common.FeatureStatus
import com.google.mlkit.genai.common.audio.AudioSource
import com.google.mlkit.genai.common.DownloadStatus
import com.google.mlkit.genai.speechrecognition.SpeechRecognition
import com.google.mlkit.genai.speechrecognition.SpeechRecognizer
import com.google.mlkit.genai.speechrecognition.SpeechRecognizerOptions
import com.google.mlkit.genai.speechrecognition.SpeechRecognizerRequest
import com.google.mlkit.genai.speechrecognition.SpeechRecognizerResponse
import com.google.mlkit.genai.speechrecognition.speechRecognizerOptions
import com.google.mlkit.genai.speechrecognition.speechRecognizerRequest
import kotlinx.coroutines.CancellationException
import kotlinx.coroutines.CoroutineScope
import kotlinx.coroutines.Dispatchers
import kotlinx.coroutines.Job
import kotlinx.coroutines.SupervisorJob
import kotlinx.coroutines.cancel
import kotlinx.coroutines.flow.firstOrNull
import kotlinx.coroutines.launch
import kotlinx.coroutines.runBlocking
import kotlinx.coroutines.withTimeoutOrNull
import java.util.Locale
import java.util.concurrent.atomic.AtomicBoolean

/**
 * Alternativní ASR motor: ML Kit GenAI Speech Recognition, Basic mód (on-device).
 *
 * Na rozdíl od platformního SpeechRecognizer přijímá surový PCM přes
 * [AudioSource.fromPfd] — proto jde nakrmit i zvuk z AudioPlaybackCapture
 * (reproduktor mód), ne jen mikrofon. Vstup musí být 16 kHz, mono, 16-bit PCM,
 * psaný do pipe v reálném čase (~32 000 B/s).
 *
 * Pouze pro locale z [Languages.mlKitLocale] (EN/DE/FR/IT/ES/PL/RUS; CZ a UK
 * ML Kit nepodporuje). První spuštění stáhne jazykový balíček (potřebuje
 * internet jednou); poté běží offline. Při nedostupnosti se volající vrátí
 * k Vosk.
 */
class MlKitAsr(
    private val locale: Locale,
    private val onFinal: (String) -> Unit,
) {
    companion object {
        const val TAG = "MlKitAsr"
        /** Max. čekání na stažení jazykového balíčku při prvním spuštění. */
        private const val DOWNLOAD_TIMEOUT_MS = 180_000L
    }

    private var recognizer: SpeechRecognizer? = null
    private var collectJob: Job? = null
    private val scope = CoroutineScope(Dispatchers.IO + SupervisorJob())
    private val stopped = AtomicBoolean(false)

    /**
     * Zkontroluje dostupnost modelu a případně stáhne jazykový balíček.
     * Blokující — volat z background threadu (initModels), ne z main threadu.
     * @return true, když je rozpoznávání připravené k běhu.
     */
    fun prepare(): Boolean {
        // runBlocking vyhodí InterruptedException z joinBlocking i když catch uvnitř
        // zachytí JobCancellationException — interrupt (STOP během načítání modelů)
        // nesmí shodit start, spadneme na Vosk. Flag vyčistíme, ať ho nezdědí
        // další suspend volání.
        return try {
            runBlocking { prepareSuspend() }
        } catch (e: InterruptedException) {
            Thread.interrupted()
            Log.w(TAG, "prepare přerušeno — fallback na Vosk")
            false
        } catch (e: CancellationException) {
            Log.w(TAG, "prepare zrušeno — fallback na Vosk")
            false
        }
    }

    private suspend fun prepareSuspend(): Boolean {
        return try {
            val options = speechRecognizerOptions {
                this.locale = locale
                preferredMode = SpeechRecognizerOptions.Mode.MODE_BASIC
            }
            val rec = SpeechRecognition.getClient(options)
            recognizer = rec
            when (rec.checkStatus()) {
                FeatureStatus.AVAILABLE -> {
                    Log.i(TAG, "model pro $locale už připraven")
                    true
                }
                FeatureStatus.DOWNLOADABLE -> {
                    Log.i(TAG, "stahuji jazykový balíček pro $locale…")
                    val done = withTimeoutOrNull(DOWNLOAD_TIMEOUT_MS) {
                        rec.download().firstOrNull { it is DownloadStatus.DownloadCompleted }
                    }
                    if (done != null) {
                        Log.i(TAG, "balíček pro $locale stažen")
                        true
                    } else {
                        Log.w(TAG, "stažení balíčku pro $locale selhalo/čas vypršel — fallback na Vosk")
                        false
                    }
                }
                else -> {
                    Log.w(TAG, "ML Kit nedostupný pro $locale (status=${rec.checkStatus()}) — fallback na Vosk")
                    false
                }
            }
        } catch (e: Exception) {
            Log.e(TAG, "prepare selhalo pro $locale", e)
            false
        }
    }

    /**
     * Spustí streaming rozpoznávání a vrátí zápisný konec pipe. Volající píše
     * PCM 16 kHz mono 16-bit jakmile ho čte z AudioRecord (reálný čas) a po
     * skončení loopu stream zavře (signál EOF). FinalTextResponse se předá
     * do [onFinal]. Vrací null, když není připraven recognizer.
     */
    fun startStreaming(): ParcelFileDescriptor.AutoCloseOutputStream? {
        val rec = recognizer ?: return null
        if (stopped.get()) return null
        val (readFd, writeFd) = ParcelFileDescriptor.createPipe()
        val source = AudioSource.fromPfd(readFd, AudioSource.Mode.STREAMING)
        val request: SpeechRecognizerRequest = speechRecognizerRequest {
            audioSource = source
        }
        collectJob?.cancel()
        collectJob = scope.launch {
            try {
                rec.startRecognition(request).collect { response ->
                    when (response) {
                        is SpeechRecognizerResponse.FinalTextResponse -> {
                            if (response.text.isNotBlank()) onFinal(response.text)
                        }
                        is SpeechRecognizerResponse.ErrorResponse -> {
                            Log.w(TAG, "rozpoznávání: chyba $response")
                        }
                        else -> Unit // Partial / AudioLevel / Completed — ignorovat
                    }
                }
            } catch (e: Exception) {
                if (!stopped.get()) Log.e(TAG, "startRecognition selhalo", e)
            } finally {
                try { source.close() } catch (_: Exception) {}
            }
        }
        return ParcelFileDescriptor.AutoCloseOutputStream(writeFd)
    }

    /** Idempotentní zastavení — bezpečné volat z více threadů. */
    fun stop() {
        if (!stopped.compareAndSet(false, true)) return
        try { collectJob?.cancel() } catch (_: Exception) {}
        val rec = recognizer
        recognizer = null
        // stopRecognition() je suspend — zavolat přes runBlocking (volající běží mimo main thread)
        try { runBlocking { rec?.stopRecognition() } } catch (_: Exception) {}
        try { rec?.close() } catch (_: Exception) {}
        scope.cancel()
    }
}
