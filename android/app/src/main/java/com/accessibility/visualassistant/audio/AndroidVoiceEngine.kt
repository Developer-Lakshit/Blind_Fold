package com.accessibility.visualassistant.audio

import android.content.Context
import android.content.Intent
import android.media.AudioAttributes
import android.os.Build
import android.os.Bundle
import android.speech.RecognitionListener
import android.speech.RecognizerIntent
import android.speech.SpeechRecognizer
import android.speech.tts.TextToSpeech
import android.speech.tts.UtteranceProgressListener
import kotlinx.coroutines.Dispatchers
import kotlinx.coroutines.suspendCancellableCoroutine
import kotlinx.coroutines.withContext
import kotlinx.coroutines.withTimeoutOrNull
import java.util.Locale
import java.util.UUID
import kotlin.coroutines.resume

data class SttResult(
    val text: String,
    val errorMessage: String? = null,
)

/**
 * Zero-footprint offline voice I/O using Android's built-in offline SpeechRecognizer
 * and native TextToSpeech (replaces Whisper + Piper ONNX to save ~300-450 MB RAM on 6 GB phones).
 */
class AndroidVoiceEngine(private val context: Context) {

    private var tts: TextToSpeech? = null
    @Volatile
    private var ttsReady = false

    suspend fun initTts(): Boolean = suspendCancellableCoroutine { cont ->
        tts = TextToSpeech(context.applicationContext) { status ->
            if (status == TextToSpeech.SUCCESS) {
                tts?.language = Locale.US
                tts?.setSpeechRate(1.08f)
                tts?.setAudioAttributes(
                    AudioAttributes.Builder()
                        .setUsage(AudioAttributes.USAGE_ASSISTANCE_ACCESSIBILITY)
                        .setContentType(AudioAttributes.CONTENT_TYPE_SPEECH)
                        .build(),
                )
                ttsReady = true
                if (cont.isActive) cont.resume(true)
            } else {
                ttsReady = false
                if (cont.isActive) cont.resume(false)
            }
        }
    }

    /**
     * Captures a spoken question using Android's offline SpeechRecognizer.
     * Tries true on-device recognizer first (API 31+); if the language pack isn't downloaded
     * (error 12/13), triggers model download (API 33+) and falls back to the system recognizer.
     */
    suspend fun listenOffline(): SttResult = withContext(Dispatchers.Main) {
        val canOnDevice = Build.VERSION.SDK_INT >= Build.VERSION_CODES.S &&
            SpeechRecognizer.isOnDeviceRecognitionAvailable(context)
        val canSystem = SpeechRecognizer.isRecognitionAvailable(context)

        if (!canOnDevice && !canSystem) {
            return@withContext SttResult(
                text = "",
                errorMessage = "No speech recognition service available on this device.",
            )
        }

        if (canOnDevice) {
            val onDeviceResult = runRecognizer(useOnDevice = true)
            if (onDeviceResult.text.isNotBlank() ||
                (onDeviceResult.errorCode != SpeechRecognizer.ERROR_LANGUAGE_UNAVAILABLE &&
                    onDeviceResult.errorCode != SpeechRecognizer.ERROR_LANGUAGE_NOT_SUPPORTED)
            ) {
                return@withContext SttResult(onDeviceResult.text, onDeviceResult.errorMessage)
            }
            if (Build.VERSION.SDK_INT >= Build.VERSION_CODES.TIRAMISU) {
                runCatching {
                    val rec = SpeechRecognizer.createOnDeviceSpeechRecognizer(context)
                    rec.triggerModelDownload(buildSpeechIntent())
                    rec.destroy()
                }
            }
        }

        if (canSystem) {
            val sysResult = runRecognizer(useOnDevice = false)
            return@withContext SttResult(sysResult.text, sysResult.errorMessage)
        }

        SttResult(
            text = "",
            errorMessage = "Offline English speech pack not downloaded. Download in Google/Speech settings.",
        )
    }

    private data class InternalSttResult(
        val text: String,
        val errorMessage: String? = null,
        val errorCode: Int? = null,
    )

    private fun buildSpeechIntent(): Intent = Intent(RecognizerIntent.ACTION_RECOGNIZE_SPEECH).apply {
        putExtra(
            RecognizerIntent.EXTRA_LANGUAGE_MODEL,
            RecognizerIntent.LANGUAGE_MODEL_FREE_FORM,
        )
        putExtra(RecognizerIntent.EXTRA_LANGUAGE, Locale.US.toLanguageTag())
        putExtra(RecognizerIntent.EXTRA_PREFER_OFFLINE, true)
        putExtra(RecognizerIntent.EXTRA_MAX_RESULTS, 1)
        putExtra(RecognizerIntent.EXTRA_PARTIAL_RESULTS, false)
    }

    private suspend fun runRecognizer(useOnDevice: Boolean): InternalSttResult =
        suspendCancellableCoroutine { cont ->
            val recognizer = if (useOnDevice && Build.VERSION.SDK_INT >= Build.VERSION_CODES.S) {
                SpeechRecognizer.createOnDeviceSpeechRecognizer(context)
            } else {
                SpeechRecognizer.createSpeechRecognizer(context)
            }
            val intent = buildSpeechIntent()

            fun finish(result: InternalSttResult) {
                recognizer.destroy()
                if (cont.isActive) cont.resume(result)
            }

            recognizer.setRecognitionListener(object : RecognitionListener {
                override fun onReadyForSpeech(params: Bundle?) {}
                override fun onBeginningOfSpeech() {}
                override fun onRmsChanged(rmsdB: Float) {}
                override fun onBufferReceived(buffer: ByteArray?) {}
                override fun onEndOfSpeech() {}

                override fun onError(error: Int) {
                    val msg = when (error) {
                        SpeechRecognizer.ERROR_NO_MATCH -> "No speech recognized. Speak clearly and try again."
                        SpeechRecognizer.ERROR_SPEECH_TIMEOUT -> "No speech heard before timeout."
                        SpeechRecognizer.ERROR_LANGUAGE_UNAVAILABLE,
                        SpeechRecognizer.ERROR_LANGUAGE_NOT_SUPPORTED,
                        -> "Offline English speech pack not downloaded (error $error). Download in Google/Speech settings."
                        SpeechRecognizer.ERROR_INSUFFICIENT_PERMISSIONS -> "Microphone permission denied."
                        else -> "SpeechRecognizer error $error."
                    }
                    finish(InternalSttResult(text = "", errorMessage = msg, errorCode = error))
                }

                override fun onResults(results: Bundle?) {
                    val matches = results?.getStringArrayList(SpeechRecognizer.RESULTS_RECOGNITION)
                    finish(InternalSttResult(text = matches?.firstOrNull()?.trim().orEmpty()))
                }

                override fun onPartialResults(partialResults: Bundle?) {}
                override fun onEvent(eventType: Int, params: Bundle?) {}
            })

            cont.invokeOnCancellation {
                recognizer.cancel()
                recognizer.destroy()
            }

            recognizer.startListening(intent)
        }

    suspend fun speakAndAwait(text: String, maxWaitMs: Long = 25_000L) {
        val engine = tts
        val clean = text.trim()
        if (!ttsReady || engine == null || clean.isEmpty()) return

        withTimeoutOrNull(maxWaitMs) {
            suspendCancellableCoroutine { cont ->
                val utteranceId = UUID.randomUUID().toString()
                engine.setOnUtteranceProgressListener(object : UtteranceProgressListener() {
                    override fun onStart(id: String?) {}

                    override fun onDone(id: String?) {
                        if (id == utteranceId && cont.isActive) cont.resume(Unit)
                    }

                    override fun onStop(id: String?, interrupted: Boolean) {
                        if (id == utteranceId && cont.isActive) cont.resume(Unit)
                    }

                    @Deprecated("Deprecated in Java")
                    override fun onError(id: String?) {
                        if (id == utteranceId && cont.isActive) cont.resume(Unit)
                    }

                    override fun onError(id: String?, errorCode: Int) {
                        if (id == utteranceId && cont.isActive) cont.resume(Unit)
                    }
                })

                cont.invokeOnCancellation { engine.stop() }
                val queued = engine.speak(clean, TextToSpeech.QUEUE_FLUSH, null, utteranceId)
                if (queued == TextToSpeech.ERROR && cont.isActive) {
                    cont.resume(Unit)
                }
            }
        }
    }

    fun speakAsync(text: String, interrupt: Boolean = false) {
        val engine = tts
        val clean = text.trim()
        if (!ttsReady || engine == null || clean.isEmpty()) return
        val mode = if (interrupt) TextToSpeech.QUEUE_FLUSH else TextToSpeech.QUEUE_ADD
        engine.speak(clean, mode, null, UUID.randomUUID().toString())
    }

    fun isSpeaking(): Boolean = tts?.isSpeaking == true

    fun stopSpeaking() {
        tts?.stop()
    }

    fun release() {
        tts?.stop()
        tts?.shutdown()
        tts = null
        ttsReady = false
    }
}
