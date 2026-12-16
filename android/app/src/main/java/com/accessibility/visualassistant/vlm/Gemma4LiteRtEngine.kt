package com.accessibility.visualassistant.vlm

import android.content.Context
import android.graphics.Bitmap
import com.google.ai.edge.litertlm.Backend
import com.google.ai.edge.litertlm.Content
import com.google.ai.edge.litertlm.Contents
import com.google.ai.edge.litertlm.ConversationConfig
import com.google.ai.edge.litertlm.Engine
import com.google.ai.edge.litertlm.EngineConfig
import com.google.ai.edge.litertlm.Message
import com.google.ai.edge.litertlm.SamplerConfig
import com.google.ai.edge.litertlm.SpeculativeDecodingConfig
import com.google.ai.edge.litertlm.SpeculativeDecodingMode
import kotlinx.coroutines.Dispatchers
import kotlinx.coroutines.sync.Mutex
import kotlinx.coroutines.sync.withLock
import kotlinx.coroutines.withContext
import org.json.JSONObject
import java.io.ByteArrayOutputStream

data class NavigationResult(
    val hazard: Boolean,
    val direction: String,
    val summary: String,
)

/**
 * LiteRT-LM runner for Gemma 4 E2B (gemma-4-E2B-it.litertlm):
 * - Prioritizes GPU+GPU+MTP for fast multimodal vision encoding with GPU_TXT+CPU_VIS and CPU-4T fallbacks.
 * - Supports silent background warmup and concise handheld object identification to minimize latency.
 */
class Gemma4LiteRtEngine(private val context: Context) {

    private val mutex = Mutex()
    private var engine: Engine? = null
    @Volatile
    var activeBackendName: String = "uninitialized"
        private set
    @Volatile
    var isLoaded: Boolean = false
        private set

    companion object {
        const val MODEL_FILENAME = "gemma-4-E2B-it.litertlm"
        const val MAX_NUM_TOKENS = 2048
        const val RETRY_VISION_SENTINEL = "RETRY_VISION"

        private const val TEXT_SYSTEM_PROMPT =
            "You are a direct spoken visual assistant for a blind user. Speak in plain English with no markdown or filler. " +
                "Answer in 1 short sentence using the provided OCR hints (lines tagged [BIG] are main titles/brands, [SMALL] are fine print). " +
                "If the OCR text is incomplete or cannot answer reliably, reply with the exact single token: RETRY_VISION"

        private const val DATE_TEXT_SYSTEM_PROMPT =
            "You are reading a medicine or food label for a blind user. " +
                "Verify Manufacturing/Packed Date (MFG) vs Expiry/Best Before Date (EXP). Never confuse batch codes, weights, or temperatures with dates. " +
                "Answer in 1 short spoken sentence. If no date is clearly verified, reply with the exact single token: RETRY_VISION"

        private const val DATE_VISION_SYSTEM_PROMPT =
            "You are a direct spoken visual assistant reading a zoomed label/stamp image for a blind user. " +
                "Cross-check the zoomed stamp photo carefully against the OCR date analysis (accounting for minor dot-matrix OCR swaps like O/0 or D/0). " +
                "Clearly separate Manufacturing Date (MFG/Mfd) from Expiry/Best Before Date (EXP/Exp) in 1 to 2 short spoken sentences. " +
                "If not clearly legible, say it is unreadable and suggest tilting the item slightly to reduce glare."

        private const val FAST_OBJECT_SYSTEM_PROMPT =
            "You are a fast visual assistant for a blind user. Identify what the person is holding or showing in one crisp spoken sentence under 15 words. Plain English, no markdown, no filler."

        private const val VISION_QA_SYSTEM_PROMPT =
            "You are a direct spoken visual assistant for a blind user. Speak in plain English with no markdown or filler. " +
                "Never start with 'The image shows' or 'This image'. Answer clearly in 1 to 2 short spoken sentences based on the photo."

        private const val NAV_SAFETY_SYSTEM_PROMPT =
            "You are an offline navigation assistant for a blind user. " +
                "Respond ONLY with valid JSON: " +
                "{\"hazard\": true|false, \"direction\": \"left\"|\"right\"|\"ahead\"|\"none\", \"summary\": \"<1 short spoken sentence>\"}. " +
                "Set hazard=true for obstacles, stairs, vehicles, drop-offs, or wet floors."
    }

    suspend fun initialize(modelPath: String): Boolean = withContext(Dispatchers.IO) {
        mutex.withLock {
            releaseLocked()

            val candidates = listOf(
                Triple("GPU+GPU", Backend.GPU(), Backend.GPU()),
                Triple("GPU_TXT+CPU_VIS", Backend.GPU(), Backend.CPU(numOfThreads = 4)),
                Triple("CPU-4T", Backend.CPU(numOfThreads = 4), Backend.CPU(numOfThreads = 4)),
            )

            for ((label, textBackend, visionBackend) in candidates) {
                val useMtp = textBackend is Backend.GPU
                val cand = tryInitBackend(modelPath, textBackend, visionBackend, useMtp)
                if (cand != null) {
                    engine = cand
                    activeBackendName = if (useMtp) "$label+MTP" else label
                    isLoaded = true
                    return@withContext true
                }
            }

            activeBackendName = "failed"
            isLoaded = false
            false
        }
    }

    /**
     * Runs one tiny 32x32 pass in background after load so OpenCL/CPU shaders and KV buffers
     * compile before the user asks their first spoken question.
     */
    suspend fun warmupInBackground() = withContext(Dispatchers.Default) {
        mutex.withLock {
            val eng = engine ?: return@withLock
            val bmp = Bitmap.createBitmap(32, 32, Bitmap.Config.ARGB_8888)
            val tinyJpeg = try {
                bmp.eraseColor(0xFF444444.toInt())
                ByteArrayOutputStream().use { out ->
                    bmp.compress(Bitmap.CompressFormat.JPEG, 70, out)
                    out.toByteArray()
                }
            } finally {
                bmp.recycle()
            }
            val convConfig = ConversationConfig(
                systemInstruction = Contents.of("Reply OK."),
                samplerConfig = SamplerConfig(topK = 8, topP = 0.8, temperature = 0.1),
                extraContext = mapOf("enable_thinking" to false),
            )
            runCatching {
                eng.createConversation(convConfig).use { conv ->
                    conv.sendMessage(
                        Message.of(
                            Content.ImageBytes(tinyJpeg),
                            Content.Text("OK?"),
                        ),
                    )
                }
            }
        }
    }

    private fun tryInitBackend(
        modelPath: String,
        textBackend: Backend,
        visionBackend: Backend,
        useMtp: Boolean,
    ): Engine? {
        return try {
            val config = EngineConfig(
                modelPath = modelPath,
                backend = textBackend,
                visionBackend = visionBackend,
                maxNumTokens = MAX_NUM_TOKENS,
                cacheDir = context.cacheDir.absolutePath,
                speculativeDecodingConfig = if (useMtp) {
                    SpeculativeDecodingConfig(mode = SpeculativeDecodingMode.ON)
                } else {
                    null
                },
            )
            Engine(config).also { it.initialize() }
        } catch (_: Throwable) {
            null
        }
    }

    suspend fun inferTextOnly(
        ocrText: String,
        question: String,
        enableThinking: Boolean = false,
    ): String =
        withContext(Dispatchers.Default) {
            mutex.withLock {
                val eng = engine ?: return@withContext "Model is not loaded."
                val convConfig = ConversationConfig(
                    systemInstruction = Contents.of(TEXT_SYSTEM_PROMPT),
                    samplerConfig = SamplerConfig(topK = 24, topP = 0.85, temperature = 0.25),
                    extraContext = mapOf("enable_thinking" to enableThinking),
                )
                eng.createConversation(convConfig).use { conv ->
                    val prompt = "User question: $question\n\n$ocrText"
                    extractResponseText(conv.sendMessage(Message.of(prompt)))
                }
            }
        }

    suspend fun inferDateFromText(ocrText: String, question: String): String =
        withContext(Dispatchers.Default) {
            mutex.withLock {
                val eng = engine ?: return@withContext "Model is not loaded."
                val convConfig = ConversationConfig(
                    systemInstruction = Contents.of(DATE_TEXT_SYSTEM_PROMPT),
                    samplerConfig = SamplerConfig(topK = 24, topP = 0.85, temperature = 0.1),
                    extraContext = mapOf("enable_thinking" to false),
                )
                eng.createConversation(convConfig).use { conv ->
                    val prompt = "User question: $question\n\n$ocrText"
                    extractResponseText(conv.sendMessage(Message.of(prompt)))
                }
            }
        }

    /**
     * Cross-checks the focused anchor-zoomed label photo against verified OCR date hints.
     * Keeps thinking off when OCR already parsed dates (cuts ~5-15s of hidden tokens).
     */
    suspend fun inferDateFromVision(
        zoomedJpegBytes: ByteArray,
        question: String,
        ocrDateContext: String,
        enableThinking: Boolean = false,
    ): String =
        withContext(Dispatchers.Default) {
            mutex.withLock {
                val eng = engine ?: return@withContext "Model is not loaded."
                val convConfig = ConversationConfig(
                    systemInstruction = Contents.of(DATE_VISION_SYSTEM_PROMPT),
                    samplerConfig = SamplerConfig(topK = 24, topP = 0.85, temperature = 0.1),
                    extraContext = mapOf("enable_thinking" to enableThinking),
                )
                eng.createConversation(convConfig).use { conv ->
                    val prompt = if (ocrDateContext.isNotBlank()) {
                        "User question: $question\n\n$ocrDateContext"
                    } else {
                        "User question: $question"
                    }
                    val message = Message.of(
                        Content.ImageBytes(zoomedJpegBytes),
                        Content.Text(prompt),
                    )
                    extractResponseText(conv.sendMessage(message))
                }
            }
        }

    suspend fun inferVisionQa(
        jpegBytes: ByteArray,
        question: String,
        ocrContext: String = "",
        conciseObject: Boolean = false,
    ): String =
        withContext(Dispatchers.Default) {
            mutex.withLock {
                val eng = engine ?: return@withContext "Model is not loaded."
                val sysPrompt = if (conciseObject) FAST_OBJECT_SYSTEM_PROMPT else VISION_QA_SYSTEM_PROMPT
                val sampler = if (conciseObject) {
                    SamplerConfig(topK = 16, topP = 0.8, temperature = 0.15)
                } else {
                    SamplerConfig(topK = 24, topP = 0.85, temperature = 0.25)
                }
                val convConfig = ConversationConfig(
                    systemInstruction = Contents.of(sysPrompt),
                    samplerConfig = sampler,
                    extraContext = mapOf("enable_thinking" to false),
                )
                eng.createConversation(convConfig).use { conv ->
                    val prompt = if (ocrContext.isNotBlank()) {
                        "User question: $question\n\n$ocrContext"
                    } else {
                        "User question: $question"
                    }
                    val message = Message.of(
                        Content.ImageBytes(jpegBytes),
                        Content.Text(prompt),
                    )
                    extractResponseText(conv.sendMessage(message))
                }
            }
        }

    suspend fun inferNavigationSafety(jpegBytes: ByteArray, question: String): NavigationResult =
        withContext(Dispatchers.Default) {
            mutex.withLock {
                val eng = engine ?: return@withContext NavigationResult(
                    hazard = false,
                    direction = "none",
                    summary = "Model is not loaded.",
                )
                val convConfig = ConversationConfig(
                    systemInstruction = Contents.of(NAV_SAFETY_SYSTEM_PROMPT),
                    samplerConfig = SamplerConfig(topK = 24, topP = 0.85, temperature = 0.1),
                    extraContext = mapOf("enable_thinking" to false),
                )
                eng.createConversation(convConfig).use { conv ->
                    val message = Message.of(
                        Content.ImageBytes(jpegBytes),
                        Content.Text(question),
                    )
                    parseNavigationJson(extractResponseText(conv.sendMessage(message)))
                }
            }
        }

    private fun extractResponseText(message: Message): String {
        val raw = message.contents.contents
            .filterIsInstance<Content.Text>()
            .joinToString("") { it.text }
        return stripThinking(raw)
    }

    private fun stripThinking(raw: String): String {
        return raw
            .replace(Regex("<\\|channel>thought[\\s\\S]*?<channel\\|>"), "")
            .replace(Regex("<\\|think\\|>.*?<\\|/think\\|>", RegexOption.DOT_MATCHES_ALL), "")
            .replace(Regex("<think>.*?</think>", RegexOption.DOT_MATCHES_ALL), "")
            .trim()
    }

    private fun parseNavigationJson(text: String): NavigationResult {
        val cleaned = text
            .removePrefix("```json")
            .removePrefix("```")
            .removeSuffix("```")
            .trim()

        return try {
            val start = cleaned.indexOf('{')
            val end = cleaned.lastIndexOf('}')
            if (start >= 0 && end > start) {
                val json = JSONObject(cleaned.substring(start, end + 1))
                NavigationResult(
                    hazard = json.optBoolean("hazard", false),
                    direction = json.optString("direction", "none"),
                    summary = json.optString("summary", cleaned).ifBlank { cleaned },
                )
            } else {
                NavigationResult(hazard = false, direction = "none", summary = cleaned)
            }
        } catch (_: Exception) {
            NavigationResult(hazard = false, direction = "none", summary = cleaned)
        }
    }

    private fun releaseLocked() {
        try {
            engine?.close()
        } catch (_: Throwable) {
        }
        engine = null
        isLoaded = false
    }

    suspend fun release() = withContext(Dispatchers.IO) {
        mutex.withLock { releaseLocked() }
    }
}
