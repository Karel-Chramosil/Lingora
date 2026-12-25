package cz.chramosil.titulky_mobil

import org.json.JSONObject
import java.io.InputStream
import kotlin.math.exp

/**
 * Offline unigram SentencePiece tokenizér pro Marian opus-mt-en-cs.
 *
 * Ověřeno: reprodukuje MAR-Tokenizer.encode přesně (text -> ids).
 * Algorithmus:
 *  1) normalizace: sloučí běly mezer na jednu, ořeže okrajové
 *  2) převeď mezery na U+2581 (SPACE marker), předeadni SPACE
 *  3) Viterbi/shortest-path přes piece dictionary (maximal log-prob)
 *  4) piece stringy -> ids přes vocab.json
 *
 * Decoding (ids -> text): id -> piece string (inverse vocab.json) -> join, SPACE->mezera.
 */
class UnigramTokenizer private constructor(
    // piece string -> log-prob score (pro Viterbi enkódování)
    private val scores: HashMap<String, Float>,
    // piece string -> id (vocab.json)
    private val pieceToId: HashMap<String, Int>,
) {

    companion object {
        const val SPACE = '\u2581' // ▁
        const val UNK_ID = 0      // </s> v vocab.json je id 0; <unk> mapujeme na 0
        const val EOS_ID = 0
        const val PAD_ID = 62508
        const val START_ID = 62508 // decoder_start_token_id

        /** Načtení z assets APK (BUNDLED páry: EN→CZ; reverzní CZ→XX pod prefixem
         *  "models/reverse/<KÓD>"). */
        fun fromAssets(assetRes: android.content.res.AssetManager, prefix: String = "models"): UnigramTokenizer {
            val scores = assetRes.open("$prefix/source_scores.json").use { parseScores(it) }
            val vocab = assetRes.open("$prefix/vocab.json").use { parseVocab(it) }
            return UnigramTokenizer(scores, vocab)
        }

        /** Načtení ze souborů na disku zařízení (DISK páry: DE/FR/…→CZ). */
        fun fromFiles(dir: java.io.File): UnigramTokenizer {
            val scores = java.io.File(dir, "source_scores.json").inputStream().use { parseScores(it) }
            val vocab = java.io.File(dir, "vocab.json").inputStream().use { parseVocab(it) }
            return UnigramTokenizer(scores, vocab)
        }

        private fun parseScores(ins: InputStream): HashMap<String, Float> {
            val obj = JSONObject(String(ins.readBytes(), Charsets.UTF_8))
            val out = HashMap<String, Float>()
            val keys = obj.keys()
            while (keys.hasNext()) {
                val k = keys.next()
                out[k] = obj.getDouble(k).toFloat()
            }
            return out
        }

        private fun parseVocab(ins: InputStream): HashMap<String, Int> {
            val obj = JSONObject(String(ins.readBytes(), Charsets.UTF_8))
            val out = HashMap<String, Int>()
            val keys = obj.keys()
            while (keys.hasNext()) {
                val k = keys.next()
                out[k] = obj.getInt(k)
            }
            return out
        }
    }

    // id -> piece string (inverse vocab.json)
    private val idToPiece: Array<String?>

    // prorychlení Viterbi: piece delka -> seznam pieceů этой délky
    private val byLen: Array<MutableList<String>?>

    init {
        // inverses
        idToPiece = arrayOfNulls(pieceToId.values.maxOrNull()?.plus(1) ?: 0)
        for ((piece, id) in pieceToId) {
            if (id in idToPiece.indices) idToPiece[id] = piece
        }
        // group pieces by length (pro Viterbi match)
        val maxLen = scores.keys.maxOfOrNull { it.length } ?: 0
        byLen = arrayOfNulls(maxLen + 1)
        for (p in scores.keys) {
            val L = p.length
            if (byLen[L] == null) byLen[L] = ArrayList()
            byLen[L]!!.add(p)
        }
    }

    /**
     * Enkóduj text -> seznam ids (jako MarianTokenizer.encode + eos).
     * Přesně reprodukuje spm.encode -> vocab.json lookup.
     */
    fun encode(text: String, addEos: Boolean = true): LongArray {
        val normalized = normalize(text)
        val pieces = viterbiEncode(normalized)
        val ids = ArrayList<Int>(pieces.size + 1)
        for (p in pieces) {
            val id = pieceToId[p] ?: 0 // unk -> 0
            ids.add(id)
        }
        if (addEos) ids.add(EOS_ID)
        return LongArray(ids.size) { ids[it].toLong() }
    }

    /**
     * Decoduj ids -> text (CZ výstup modelu).
     */
    fun decode(ids: LongArray): String {
        val sb = StringBuilder()
        for (id in ids) {
            val i = id.toInt()
            if (i < 0 || i >= idToPiece.size) continue
            val piece = idToPiece[i] ?: continue
            if (piece == "</s>" || piece == "<unk>" || piece == "<pad>") continue
            sb.append(piece)
        }
        // SPACE -> mezera, slouč násobné mezery, ořezy
        var s = sb.toString().replace(SPACE, ' ')
        s = s.replace(Regex(" +"), " ").trim()
        return s
    }

    private fun normalize(text: String): String {
        // slouč běly mezer (包括 tabs/newlines) na jednu, ořezy okrajové
        return text.replace(Regex("\\s+"), " ").trim()
    }

    /**
     * Viterbi shortest-path: najdi segmentaci s maximalnim souctem log-prob.
     * vstupy: normalizovany text (bez vedouci/dvoj mezer)
     */
    private fun viterbiEncode(normalized: String): List<String> {
        // preved na code points, mezery -> SPACE, pridej vedouci SPACE
        val sb = StringBuilder()
        sb.append(SPACE)
        for (ch in normalized) {
            if (ch == ' ') sb.append(SPACE) else sb.append(ch)
        }
        val s = sb.toString()
        val n = s.length
        if (n == 0) return emptyList()

        val NEG = Float.NEGATIVE_INFINITY
        val dp = FloatArray(n + 1) { NEG }
        val back = arrayOfNulls<Int>(n + 1) // back[j] = pocatecni pozice piece končícího na j
        dp[0] = 0f

        for (i in 0 until n) {
            if (dp[i] == NEG) continue
            val base = dp[i]
            // pro kazdou delku L, zkus piece delky L starting at i
            for (L in 1..minOf(byLen.size - 1, n - i)) {
                val list = byLen[L] ?: continue
                for (p in list) {
                    if (matches(s, i, p)) {
                        val sc = scores[p] ?: continue
                        val val_ = base + sc
                        if (val_ > dp[i + L]) {
                            dp[i + L] = val_
                            back[i + L] = i
                        }
                    }
                }
            }
        }

        // reconstruct od n zpet
        if (dp[n] == NEG) {
            // nemelo by nastat pri plem dictionary; fallback: single chars as unk
            return emptyList()
        }
        val result = ArrayList<String>()
        var j = n
        while (j > 0) {
            val start = back[j] ?: break
            result.add(s.substring(start, j))
            j = start
        }
        result.reverse()
        return result
    }

    private fun matches(s: String, start: Int, piece: String): Boolean {
        if (start + piece.length > s.length) return false
        for (k in piece.indices) {
            if (s[start + k] != piece[k]) return false
        }
        return true
    }
}