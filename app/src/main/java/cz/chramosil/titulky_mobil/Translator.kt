package cz.chramosil.titulky_mobil

import ai.onnxruntime.OnnxTensor
import ai.onnxruntime.OrtEnvironment
import ai.onnxruntime.OrtSession
import java.nio.FloatBuffer
import java.nio.LongBuffer
import java.util.concurrent.atomic.AtomicBoolean

/**
 * Offline preklad EN->CZ pres Marian opus-mt (int8 ONNX) + UnigramTokenizer.
 *
 * Dekodovací smyčka přesně dle ověřeného tools/verify_manual_loop.py:
 *  - encoder: input_ids [1,S] + attention_mask [1,S] -> last_hidden_state [1,S,512]
 *  - decoder (without-past): input_ids [1,curLen] (rostoucí, start 62508),
 *    encoder_hidden_states [1,S,512], encoder_attention_mask [1,S] -> logits [1,curLen,62509]
 *  - greedy: argmax logits[0,-1,:], stop pri EOS(0), max ~64 tokenu
 *
 * This uses the WITHOUT-PAST decoder (decoder_model_int8.onnx) because its interface
 * is clean and verified. The with-past variant has an unresolved encoder-cache issue.
 */
class Translator(
    private val env: OrtEnvironment,
    encoderPath: String,
    decoderPath: String,
    private val tokenizer: UnigramTokenizer,
    // Pro jiné jazykové páry (DE/FR/…→CZ) se tokeny mohou lišit — předá se přes constructor.
    // EN→CZ (výchozí): start 62508, eos 0 — zachováno defaults, chování bez změny.
    private val startId: Int = START_ID,
    private val eosId: Int = EOS_ID,
    private val maxNew: Int = MAX_NEW,
) : TextTranslator {
    companion object {
        const val START_ID = 62508 // decoder_start_token_id / pad
        const val EOS_ID = 0
        const val MAX_NEW = 64
        const val MAX_ENCODER_LEN = 512
    }

    private val encSession: OrtSession
    private val decSession: OrtSession
    /** Idempotentní close — jinak double-free nativního mutexu (SIGABRT FORTIFY) při
     *  souběhu releaseModels (background) a onDestroy (main thread). */
    private val closed = AtomicBoolean(false)

    init {
        val opts = OrtSession.SessionOptions()
        encSession = env.createSession(encoderPath, opts)
        decSession = env.createSession(decoderPath, opts)
    }

    /**
     * Preloz EN text -> CZ String. Vraci prazdny String pri prazdnem vstupu.
     */
    override fun translate(enText: String): String {
        if (closed.get()) throw IllegalStateException("Translator byl uvolněn (přepínání jazyka)")
        val trimmed = enText.trim()
        if (trimmed.isEmpty()) return ""

        // 1) tokenizace EN -> ids (s EOS)
        val inputIds = tokenizer.encode(trimmed, addEos = true)
        // orezy na MAX_ENCODER_LEN
        val encIds = if (inputIds.size > MAX_ENCODER_LEN) inputIds.copyOfRange(0, MAX_ENCODER_LEN) else inputIds
        val sEnc = encIds.size

        // 2) encoder
        val hidden: Array<Array<FloatArray>> = encSession.run(
            mapOf(
                "input_ids" to OnnxTensor.createTensor(env, LongBuffer.wrap(encIds), longArrayOf(1, sEnc.toLong())),
                "attention_mask" to OnnxTensor.createTensor(env, LongBuffer.wrap(LongArray(sEnc) { 1L }), longArrayOf(1, sEnc.toLong())),
            )
        ).use { res ->
            (res.get(0) as OnnxTensor).use { it.value as Array<Array<FloatArray>> }
        }

        // 3) decoder greedy smyčka (rostoucí sekvence)
        var decIds = LongArray(1) { startId.toLong() }
        val maskOnes = LongArray(sEnc) { 1L }
        var generated = 0
        while (generated < maxNew) {
            val curLen = decIds.size
            val logits = decSession.run(
                mapOf(
                    "input_ids" to OnnxTensor.createTensor(env, LongBuffer.wrap(decIds), longArrayOf(1, curLen.toLong())),
                    "encoder_hidden_states" to OnnxTensor.createTensor(env, FloatBuffer.wrap(flatten(hidden)), longArrayOf(1, sEnc.toLong(), 512)),
                    "encoder_attention_mask" to OnnxTensor.createTensor(env, LongBuffer.wrap(maskOnes), longArrayOf(1, sEnc.toLong())),
                )
            ).use { res ->
                (res.get(0) as OnnxTensor).use { it.value as Array<Array<FloatArray>> }
            }
            // argmax posledni pozice
            val lastRow = logits[0][curLen - 1]
            var bestIdx = 0
            var bestVal = lastRow[0]
            for (v in lastRow.indices) {
                if (lastRow[v] > bestVal) { bestVal = lastRow[v]; bestIdx = v }
            }
            if (bestIdx == eosId) break
            val tmp = LongArray(curLen + 1)
            System.arraycopy(decIds, 0, tmp, 0, curLen)
            tmp[curLen] = bestIdx.toLong()
            decIds = tmp
            generated++
        }

        // 4) ids -> CZ text
        return tokenizer.decode(decIds)
    }

    private fun flatten(hidden: Array<Array<FloatArray>>): FloatArray {
        // hidden: [1][S][512] -> FloatArray
        val out = FloatArray(hidden[0].size * 512)
        var idx = 0
        for (seq in hidden[0]) {
            for (v in seq) { out[idx++] = v }
        }
        return out
    }

    override fun close() {
        if (!closed.compareAndSet(false, true)) return  // idempotentní: double-close = native crash
        try { encSession.close() } catch (_: Exception) {}
        try { decSession.close() } catch (_: Exception) {}
    }
}

/** Společné rozhraní pro překlad — implementuje [Translator] (1 skok) i [CascadeTranslator] (2 skoky). */
interface TextTranslator {
    fun translate(text: String): String
    fun close()
}

/**
 * Cascade: dva překladové skoky po sobě (např. FR→EN, pak EN→CZ).
 * Použito pro jazykové páry, které mají na HF přímý opus-mt model (FR/IT/PL/RUS→CZ
 * neexistují) — první skok běží z modelu na disku zařízení, druhý je Vestavěný EN→CZ.
 */
class CascadeTranslator(
    private val first: TextTranslator,
    private val second: TextTranslator,
) : TextTranslator {
    override fun translate(text: String): String {
        val mid = first.translate(text)
        if (mid.trim().isEmpty()) return ""
        return second.translate(mid)
    }

    override fun close() {
        try { first.close() } catch (_: Exception) {}
        try { second.close() } catch (_: Exception) {}
    }
}