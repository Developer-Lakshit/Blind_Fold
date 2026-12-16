package com.accessibility.visualassistant

import android.Manifest
import android.app.ActivityManager
import android.content.ComponentCallbacks2
import android.content.Context
import android.content.Intent
import android.content.pm.PackageManager
import android.content.res.ColorStateList
import android.graphics.Bitmap
import android.graphics.Color
import android.media.AudioManager
import android.media.ToneGenerator
import android.os.Build
import android.os.Bundle
import android.os.PowerManager
import android.os.Process
import android.os.SystemClock
import android.os.VibrationEffect
import android.os.Vibrator
import android.os.VibratorManager
import android.util.Size
import android.view.HapticFeedbackConstants
import android.view.KeyEvent
import android.view.View
import androidx.activity.result.ActivityResultCallback
import androidx.activity.result.contract.ActivityResultContracts
import androidx.appcompat.app.AppCompatActivity
import androidx.camera.core.ImageAnalysis
import androidx.camera.core.ImageCapture
import androidx.camera.core.ImageCaptureException
import androidx.camera.core.ImageProxy
import androidx.camera.core.Preview
import androidx.camera.core.resolutionselector.AspectRatioStrategy
import androidx.camera.core.resolutionselector.ResolutionSelector
import androidx.camera.core.resolutionselector.ResolutionStrategy
import androidx.camera.extensions.ExtensionsManager
import androidx.camera.lifecycle.ProcessCameraProvider
import androidx.camera.view.PreviewView
import androidx.core.content.ContextCompat
import androidx.lifecycle.Observer
import androidx.lifecycle.lifecycleScope
import com.accessibility.visualassistant.audio.AndroidVoiceEngine
import com.accessibility.visualassistant.databinding.ActivityMainBinding
import com.accessibility.visualassistant.routing.DirectVoiceCommand
import com.accessibility.visualassistant.routing.IntentRouter
import com.accessibility.visualassistant.routing.TextSubIntent
import com.accessibility.visualassistant.routing.UserIntent
import com.accessibility.visualassistant.service.AssistantForegroundService
import com.accessibility.visualassistant.vision.AssistantMode
import com.accessibility.visualassistant.vision.DepthHazardDetector
import com.accessibility.visualassistant.vision.DepthHazardKind
import com.accessibility.visualassistant.vision.DepthHazardResult
import com.accessibility.visualassistant.vision.FrameMode
import com.accessibility.visualassistant.vision.FrameProcessor
import com.accessibility.visualassistant.vision.ObstacleDirection
import com.accessibility.visualassistant.vision.ObstacleProximity
import com.accessibility.visualassistant.vision.OcrProcessor
import com.accessibility.visualassistant.vision.PathGuidanceDirection
import com.accessibility.visualassistant.vision.WalkGuardDetector
import com.accessibility.visualassistant.vision.WalkGuardFramePool
import com.accessibility.visualassistant.vision.WideCameraSelector
import com.accessibility.visualassistant.vlm.Gemma4LiteRtEngine
import kotlinx.coroutines.Job
import kotlinx.coroutines.asCoroutineDispatcher
import kotlinx.coroutines.async
import kotlinx.coroutines.delay
import kotlinx.coroutines.isActive
import kotlinx.coroutines.launch
import kotlinx.coroutines.suspendCancellableCoroutine
import kotlinx.coroutines.withContext
import kotlinx.coroutines.withTimeoutOrNull
import java.io.File
import java.util.Locale
import java.util.concurrent.CompletableFuture
import java.util.concurrent.Executors
import java.util.concurrent.TimeUnit
import java.util.concurrent.atomic.AtomicBoolean
import kotlin.coroutines.resume
import kotlin.coroutines.resumeWithException

class MainActivity : AppCompatActivity(), ComponentCallbacks2 {

    private lateinit var binding: ActivityMainBinding
    private var cameraProvider: ProcessCameraProvider? = null
    private var extensionsManager: ExtensionsManager? = null
    private var previewUseCase: Preview? = null
    private var imageCapture: ImageCapture? = null
    private var imageAnalysis: ImageAnalysis? = null
    private var hasCaptureBound: Boolean = true

    private var currentMode: AssistantMode = AssistantMode.READ
    private var lensLabel: String = "Main 1x"
    private var walkGuardJob: Job? = null
    @Volatile
    private var walkGuardEnabled: Boolean = false
    @Volatile
    private var walkGuardLastCompletedMs: Long = 0L
    private var walkGuardLastMetricsMs: Long = 0L
    @Volatile
    private var holdGemmaAnswerUntilMs: Long = 0L

    private val walkGuardFrameInFlight = AtomicBoolean(false)
    private val walkGuardFramePool = WalkGuardFramePool()
    private val walkGuardPrepExecutor = Executors.newSingleThreadExecutor { runnable ->
        Thread(runnable, "WalkGuardPrep").apply { isDaemon = true }
    }
    private val gemmaBgExecutor = Executors.newSingleThreadExecutor { runnable ->
        Thread(runnable, "GemmaBgLoader").apply {
            isDaemon = true
            priority = Thread.MIN_PRIORITY
        }
    }
    private val gemmaBgDispatcher = gemmaBgExecutor.asCoroutineDispatcher()
    private var gemmaLoadJob: Job? = null

    private lateinit var voice: AndroidVoiceEngine
    private lateinit var gemma: Gemma4LiteRtEngine
    private lateinit var walkGuardDetector: WalkGuardDetector
    private lateinit var depthHazardDetector: DepthHazardDetector
    private lateinit var powerManager: PowerManager
    private var toneGenerator: ToneGenerator? = null
    private val ocr = OcrProcessor()

    @Volatile
    private var isBusy = false
    @Volatile
    private var isInitializingFast = false
    @Volatile
    private var isInitializingGemma = false
    @Volatile
    private var wasGemmaTrimmed = false
    @Volatile
    private var fastReady = false
    @Volatile
    private var permissionsGranted = false

    private val permissionLauncher = registerForActivityResult(
        ActivityResultContracts.RequestMultiplePermissions(),
        ActivityResultCallback<Map<String, Boolean>> { granted ->
            if (granted.values.all { it }) {
                permissionsGranted = true
                initCameraAndPipeline()
            } else {
                permissionsGranted = false
                binding.statusText.text = "Camera and microphone permissions are required."
            }
        },
    )

    override fun onCreate(savedInstanceState: Bundle?) {
        super.onCreate(savedInstanceState)
        binding = ActivityMainBinding.inflate(layoutInflater)
        setContentView(binding.root)

        voice = AndroidVoiceEngine(this)
        gemma = Gemma4LiteRtEngine(this)
        walkGuardDetector = WalkGuardDetector(this)
        depthHazardDetector = DepthHazardDetector(this)
        powerManager = getSystemService(Context.POWER_SERVICE) as PowerManager

        binding.askButton.isEnabled = false
        binding.readModeButton.setOnClickListener { switchMode(AssistantMode.READ, announce = true) }
        binding.navigateModeButton.setOnClickListener { switchMode(AssistantMode.NAVIGATE, announce = true) }
        binding.walkGuardButton.setOnClickListener { toggleWalkGuard() }
        binding.askButton.setOnClickListener {
            if (!isBusy) {
                it.performHapticFeedback(HapticFeedbackConstants.CONFIRM)
                runAssistantTurn()
            } else {
                voice.stopSpeaking()
            }
        }

        updateModeUi()
        requestPermissionsAndStart()
    }

    override fun onKeyDown(keyCode: Int, event: KeyEvent?): Boolean {
        if (keyCode == KeyEvent.KEYCODE_VOLUME_DOWN) {
            if (binding.askButton.isEnabled && !isBusy) {
                runAssistantTurn()
            } else if (isBusy) {
                voice.stopSpeaking()
            }
            return true
        }
        if (keyCode == KeyEvent.KEYCODE_VOLUME_UP) {
            val next = if (currentMode == AssistantMode.READ) AssistantMode.NAVIGATE else AssistantMode.READ
            switchMode(next, announce = true)
            return true
        }
        return super.onKeyDown(keyCode, event)
    }

    override fun onStart() {
        super.onStart()
        if (permissionsGranted) {
            if (!fastReady && !isInitializingFast) {
                initPipeline()
            } else if (wasGemmaTrimmed && !gemma.isLoaded && !isInitializingGemma) {
                wasGemmaTrimmed = false
                startBackgroundGemmaLoad()
            }
        }
        if (walkGuardEnabled) {
            walkGuardDetector.resetTracking()
            depthHazardDetector.resetTracking()
            binding.root.keepScreenOn = true
        }
    }

    private fun requestPermissionsAndStart() {
        val needed = arrayOf(Manifest.permission.CAMERA, Manifest.permission.RECORD_AUDIO)
        val missing = needed.filter {
            ContextCompat.checkSelfPermission(this, it) != PackageManager.PERMISSION_GRANTED
        }
        if (missing.isEmpty()) {
            permissionsGranted = true
            initCameraAndPipeline()
        } else {
            permissionsGranted = false
            permissionLauncher.launch(needed)
        }
    }

    private fun initCameraAndPipeline() {
        startCamera()
        initPipeline()
    }

    private fun startCamera() {
        val providerFuture = ProcessCameraProvider.getInstance(this)
        providerFuture.addListener({
            if (isFinishing || isDestroyed) return@addListener
            val provider = runCatching { providerFuture.get() }.getOrNull() ?: run {
                binding.statusText.text = "Camera provider unavailable."
                return@addListener
            }
            cameraProvider = provider
            val extensionsFuture = runCatching { ExtensionsManager.getInstanceAsync(this, provider) }.getOrNull()
            if (extensionsFuture == null) {
                extensionsManager = null
                bindCameraForCurrentMode()
                return@addListener
            }
            extensionsFuture.addListener({
                if (isFinishing || isDestroyed) return@addListener
                extensionsManager = runCatching { extensionsFuture.get() }.getOrNull()
                bindCameraForCurrentMode()
            }, ContextCompat.getMainExecutor(this))
        }, ContextCompat.getMainExecutor(this))
    }

    private fun bindCameraForCurrentMode() {
        if (isFinishing || isDestroyed) return
        val provider = cameraProvider ?: return
        // Use 4:3 full-sensor aspect ratio to span maximum camera area without 16:9 cropping
        val fullAreaSelector = ResolutionSelector.Builder()
            .setAspectRatioStrategy(AspectRatioStrategy.RATIO_4_3_FALLBACK_AUTO_STRATEGY)
            .build()

        binding.previewView.scaleType = if (currentMode == AssistantMode.NAVIGATE) {
            PreviewView.ScaleType.FIT_CENTER
        } else {
            PreviewView.ScaleType.FILL_CENTER
        }

        val preview = Preview.Builder()
            .setResolutionSelector(fullAreaSelector)
            .build()
            .also { it.surfaceProvider = binding.previewView.surfaceProvider }
        val capture = ImageCapture.Builder()
            .setResolutionSelector(fullAreaSelector)
            .setCaptureMode(ImageCapture.CAPTURE_MODE_MINIMIZE_LATENCY)
            .build()

        imageAnalysis?.clearAnalyzer()
        val analysisUseCase = if (walkGuardEnabled &&
            currentMode == AssistantMode.NAVIGATE &&
            (walkGuardDetector.isAvailable || depthHazardDetector.isAvailable)
        ) {
            val analysisSelector = ResolutionSelector.Builder()
                .setAspectRatioStrategy(AspectRatioStrategy.RATIO_4_3_FALLBACK_AUTO_STRATEGY)
                .setResolutionStrategy(
                    ResolutionStrategy(
                        Size(640, 480),
                        ResolutionStrategy.FALLBACK_RULE_CLOSEST_HIGHER_THEN_LOWER,
                    ),
                )
                .build()
            ImageAnalysis.Builder()
                .setResolutionSelector(analysisSelector)
                .setBackpressureStrategy(ImageAnalysis.STRATEGY_KEEP_ONLY_LATEST)
                .setOutputImageFormat(ImageAnalysis.OUTPUT_IMAGE_FORMAT_RGBA_8888)
                .build()
                .also { analysis ->
                    analysis.setAnalyzer(walkGuardPrepExecutor) { imageProxy ->
                        analyzeWalkGuardFrame(imageProxy)
                    }
                }
        } else {
            null
        }

        previewUseCase = preview
        imageCapture = capture
        imageAnalysis = analysisUseCase

        val bound = runCatching {
            WideCameraSelector.bindForMode(
                context = this,
                lifecycleOwner = this,
                provider = provider,
                extensionsManager = extensionsManager,
                preview = preview,
                capture = capture,
                mode = currentMode,
                imageAnalysis = analysisUseCase,
            )
        }.getOrElse { err ->
            binding.statusText.text = "Camera bind error: ${err.message}"
            return
        }
        lensLabel = bound.lensLabel
        hasCaptureBound = bound.hasImageCapture
        if (!walkGuardEnabled && fastReady) {
            binding.statusText.text = if (gemma.isLoaded) {
                "Ready (${gemma.activeBackendName} | $lensLabel)"
            } else {
                "Walk Guard & OCR Ready ($lensLabel)"
            }
        }
    }

    private fun switchMode(targetMode: AssistantMode, announce: Boolean) {
        if (currentMode == targetMode) return
        currentMode = targetMode
        if (targetMode == AssistantMode.READ && walkGuardEnabled) {
            stopWalkGuard(rebindCamera = false)
        }
        updateModeUi()
        bindCameraForCurrentMode()

        if (announce) {
            val pattern = if (targetMode == AssistantMode.READ) longArrayOf(0, 45) else longArrayOf(0, 45, 70, 45)
            vibratePattern(pattern)
            val speech = if (targetMode == AssistantMode.READ) {
                "Reading mode, main camera."
            } else {
                "Navigation mode, $lensLabel."
            }
            lifecycleScope.launch {
                if (!isBusy) voice.speakAndAwait(speech)
            }
        }
    }

    private fun updateModeUi() {
        val isRead = currentMode == AssistantMode.READ
        val activeReadColor = ColorStateList.valueOf(Color.parseColor("#FFB300"))
        val activeNavColor = ColorStateList.valueOf(Color.parseColor("#26C6DA"))
        val inactiveColor = ColorStateList.valueOf(Color.parseColor("#37474F"))

        binding.readModeButton.backgroundTintList = if (isRead) activeReadColor else inactiveColor
        binding.readModeButton.setTextColor(if (isRead) Color.BLACK else Color.WHITE)

        binding.navigateModeButton.backgroundTintList = if (!isRead) activeNavColor else inactiveColor
        binding.navigateModeButton.setTextColor(if (!isRead) Color.BLACK else Color.WHITE)

        binding.centerReticle.visibility = if (isRead) View.VISIBLE else View.GONE
        binding.walkGuardButton.visibility = if (!isRead) View.VISIBLE else View.GONE
    }

    private fun toggleWalkGuard() {
        if (walkGuardEnabled) {
            stopWalkGuard(rebindCamera = true)
            lifecycleScope.launch { voice.speakAsync("Walk guard off.", interrupt = true) }
            return
        }

        lifecycleScope.launch {
            binding.walkGuardButton.isEnabled = false
            try {
                if (!walkGuardDetector.isAvailable) {
                    binding.walkGuardButton.text = "Walk Guard: Loading radar..."
                    walkGuardDetector.init()
                }
                if (!depthHazardDetector.isAvailable) {
                    depthHazardDetector.init()
                }
            } finally {
                binding.walkGuardButton.isEnabled = true
            }
            if (!walkGuardDetector.isAvailable && !depthHazardDetector.isAvailable && !gemma.isLoaded) {
                binding.walkGuardButton.text = "Walk Guard: OFF"
                binding.statusText.text = "Walk Guard waiting for detector init..."
                return@launch
            }

            walkGuardEnabled = true
            walkGuardLastCompletedMs = 0L
            walkGuardLastMetricsMs = 0L
            walkGuardDetector.resetTracking()
            depthHazardDetector.resetTracking()
            binding.root.keepScreenOn = true
            binding.walkGuardButton.backgroundTintList = ColorStateList.valueOf(Color.parseColor("#EF5350"))

            if (walkGuardDetector.isAvailable || depthHazardDetector.isAvailable) {
                binding.walkGuardButton.text = "Walk Guard: ON (Object + Depth)"
                bindCameraForCurrentMode()
                binding.statusText.text =
                    "Walk Guard (${walkGuardDetector.backendLabel} + ${depthHazardDetector.backendLabel} | $lensLabel)"
                // Non-blocking startup cue so immediate hazards are never delayed behind TTS
                voice.speakAsync("Walk guard on.", interrupt = true)
            } else {
                // Fallback if a custom ROM rejects MediaPipe/LiteRT native libraries
                binding.walkGuardButton.text = "Walk Guard: ON (Vision Fallback)"
                voice.speakAsync("Walk guard active.", interrupt = true)
                walkGuardJob = lifecycleScope.launch {
                    while (isActive && walkGuardEnabled && currentMode == AssistantMode.NAVIGATE) {
                        if (!isBusy) {
                            runWalkGuardTick()
                        }
                        delay(2600L)
                    }
                }
            }
        }
    }

    private fun stopWalkGuard(rebindCamera: Boolean = false) {
        val wasStreaming = walkGuardEnabled && imageAnalysis != null
        walkGuardEnabled = false
        walkGuardJob?.cancel()
        walkGuardJob = null
        imageAnalysis?.clearAnalyzer()
        imageAnalysis = null
        walkGuardDetector.resetTracking()
        depthHazardDetector.resetTracking()
        binding.root.keepScreenOn = false
        resetAnswerBannerStyle()
        binding.walkGuardButton.text = "Walk Guard: OFF"
        binding.walkGuardButton.backgroundTintList = ColorStateList.valueOf(Color.parseColor("#37474F"))
        if (rebindCamera && wasStreaming) {
            bindCameraForCurrentMode()
        }
    }

    private fun resetAnswerBannerStyle() {
        binding.answerText.setBackgroundColor(Color.parseColor("#CC000000"))
        binding.answerText.setTextColor(Color.parseColor("#E0FFE0"))
    }

    private fun currentWalkGuardPaceMs(): Long {
        if (powerManager.isPowerSaveMode) return THERM_PACE_MODERATE_MS
        if (Build.VERSION.SDK_INT >= Build.VERSION_CODES.Q) {
            return when {
                powerManager.currentThermalStatus >= PowerManager.THERMAL_STATUS_SEVERE -> THERM_PACE_SEVERE_MS
                powerManager.currentThermalStatus >= PowerManager.THERMAL_STATUS_MODERATE -> THERM_PACE_MODERATE_MS
                else -> NORMAL_PACE_MS
            }
        }
        return NORMAL_PACE_MS
    }

    /**
     * Real-time fused Walk Guard analyzer running on [walkGuardPrepExecutor].
     * Reuses a zero-allocation bitmap pool, releases the CameraX [ImageProxy] in <2 ms,
     * and runs EfficientDet-Lite2 + quantized MiDaS-V2 depth concurrently across GPU and CPU-4T.
     */
    private fun analyzeWalkGuardFrame(imageProxy: ImageProxy) {
        var closed = false
        try {
            if (!walkGuardEnabled || currentMode != AssistantMode.NAVIGATE || isBusy) {
                return
            }
            val now = SystemClock.elapsedRealtime()
            val paceMs = currentWalkGuardPaceMs()
            if (now - walkGuardLastCompletedMs < paceMs || !walkGuardFrameInFlight.compareAndSet(false, true)) {
                return
            }

            val prepared = try {
                walkGuardFramePool.prepare(imageProxy)
            } catch (t: Throwable) {
                walkGuardFrameInFlight.set(false)
                throw t
            } finally {
                imageProxy.close()
                closed = true
            }

            val tFrameStart = SystemClock.elapsedRealtime()
            try {
                val depthFuture = if (depthHazardDetector.isAvailable) {
                    CompletableFuture.supplyAsync(
                        { runCatching { depthHazardDetector.analyze256OnExecutor(prepared.depthBitmap256) }.getOrNull() },
                        depthHazardDetector.executor,
                    )
                } else {
                    CompletableFuture.completedFuture<DepthHazardResult?>(null)
                }

                val objFuture = if (walkGuardDetector.isAvailable) {
                    CompletableFuture.supplyAsync(
                        { runCatching { walkGuardDetector.inferRawOnExecutor(prepared.objectBitmap) }.getOrNull() },
                        walkGuardDetector.executor,
                    )
                } else {
                    CompletableFuture.completedFuture<WalkGuardDetector.RawInferenceOutput?>(null)
                }

                CompletableFuture.allOf(depthFuture, objFuture).get(2000L, TimeUnit.MILLISECONDS)
                val depthResult = depthFuture.getNow(null)
                val rawObj = objFuture.getNow(null)
                    ?: WalkGuardDetector.RawInferenceOutput(null, 0L, 448f, 448f)

                val wallNow = SystemClock.elapsedRealtime()
                val wallMs = wallNow - tFrameStart
                walkGuardLastCompletedMs = wallNow

                val result = walkGuardDetector.fuseDetectionsOnExecutor(rawObj, depth = depthResult, nowMs = wallNow)
                val obstacle = result.primaryObstacle
                val announcement = result.announcement
                val isMovingHighlight = result.isMovingHighlight
                val engineTag = when {
                    depthResult != null && depthHazardDetector.isAvailable && walkGuardDetector.isAvailable ->
                        "${wallMs}ms (Obj ${result.latencyMs}ms || Depth ${depthResult.latencyMs}ms)"
                    depthResult != null -> "${depthResult.latencyMs}ms (${depthResult.backendLabel})"
                    else -> "${result.latencyMs}ms (${result.backendLabel})"
                }
                val objLine = when {
                    isMovingHighlight && obstacle != null -> obstacle.shortSummary
                    obstacle != null && !obstacle.isMovingObject -> "Steady obstacle"
                    else -> "Path scanning"
                }
                val guideLine = "Path: ${result.pathGuideLabel}"
                val combinedDisplay = if (isMovingHighlight) objLine else "$objLine\n$guideLine"

                if (announcement != null) {
                    val isClearRecovery = depthResult?.kind == DepthHazardKind.PATH_CLEAR_RECOVERED && !isMovingHighlight
                    val urgent = !isClearRecovery && (result.shouldBuzzDouble || isMovingHighlight)
                    val interruptSpeech = isMovingHighlight || urgent ||
                        result.guidedDirection == PathGuidanceDirection.GO_LEFT ||
                        result.guidedDirection == PathGuidanceDirection.GO_RIGHT
                    val obstacleDir = obstacle?.direction ?: ObstacleDirection.AHEAD
                    runOnUiThread {
                        if (!walkGuardEnabled || isBusy) return@runOnUiThread
                        if (isMovingHighlight) {
                            binding.answerText.setBackgroundColor(Color.parseColor("#B71C1C"))
                            binding.answerText.setTextColor(Color.WHITE)
                            binding.statusText.text = "⚠ MOVING OBJECT ($lensLabel) | $engineTag"
                            playUrgentRadarChirp()
                            vibrateGuidedCue(result.guidedDirection, obstacleDir, urgent = true)
                        } else if (isClearRecovery) {
                            resetAnswerBannerStyle()
                            vibratePattern(longArrayOf(0, 35))
                            binding.statusText.text = "CLEAR ($lensLabel) | $engineTag"
                        } else {
                            resetAnswerBannerStyle()
                            if (urgent) playUrgentRadarChirp()
                            vibrateGuidedCue(result.guidedDirection, obstacleDir, urgent)
                            binding.statusText.text = "PATH GUIDE ($lensLabel) | $engineTag"
                        }
                        binding.answerText.text = combinedDisplay
                        binding.metricsText.text = formatMemoryLine()
                        if (interruptSpeech || !voice.isSpeaking()) {
                            voice.speakAsync(announcement, interrupt = interruptSpeech)
                        }
                    }
                } else {
                    runOnUiThread {
                        if (!walkGuardEnabled || isBusy) return@runOnUiThread
                        binding.statusText.text = if (isMovingHighlight) {
                            "⚠ MOVING OBJECT ($lensLabel) | $engineTag"
                        } else {
                            "Walk Guard ($lensLabel) | $engineTag"
                        }
                        if (wallNow > holdGemmaAnswerUntilMs) {
                            if (isMovingHighlight) {
                                binding.answerText.setBackgroundColor(Color.parseColor("#B71C1C"))
                                binding.answerText.setTextColor(Color.WHITE)
                            } else {
                                resetAnswerBannerStyle()
                            }
                            binding.answerText.text = combinedDisplay
                        }
                        if (wallNow - walkGuardLastMetricsMs >= 2000L) {
                            walkGuardLastMetricsMs = wallNow
                            binding.metricsText.text = formatMemoryLine()
                        }
                    }
                }
            } finally {
                walkGuardFrameInFlight.set(false)
            }
        } catch (_: Throwable) {
            // Keep ImageAnalysis stream alive across single-frame decode hiccups or timeouts
        } finally {
            if (!closed) imageProxy.close()
        }
    }

    private suspend fun runWalkGuardTick() {
        isBusy = true
        var bitmap: Bitmap? = null
        try {
            val start = SystemClock.elapsedRealtime()
            bitmap = captureCurrentBitmap()
            val quality = FrameProcessor.checkFrameQuality(bitmap)
            if (!quality.isUsable) {
                bitmap.recycle()
                bitmap = null
                return
            }
            val jpegBytes = FrameProcessor.preprocessToJpeg(bitmap, FrameMode.SCENE)
            bitmap.recycle()
            bitmap = null

            val nav = gemma.inferNavigationSafety(jpegBytes, "Are there any obstacles, stairs, curbs, or hazards ahead?")
            val elapsed = SystemClock.elapsedRealtime() - start
            if (nav.hazard) {
                triggerHazardHaptic()
                val alert = formatNavAnswer(true, nav.direction, nav.summary)
                binding.answerText.text = alert
                binding.statusText.text = "HAZARD ($lensLabel) | ${elapsed}ms"
                voice.speakAndAwait(alert)
            } else {
                binding.statusText.text = "Walk Guard Clear ($lensLabel) | ${elapsed}ms"
            }
            binding.metricsText.text = formatMemoryLine()
        } catch (_: Exception) {
            bitmap?.recycle()
        } finally {
            isBusy = false
        }
    }

    private fun resolveGemmaModelFile(): File {
        val internalModels = File(filesDir, "models")
        val externalModels = File(getExternalFilesDir(null), "models").apply { mkdirs() }
        val modelsDir = if (File(internalModels, Gemma4LiteRtEngine.MODEL_FILENAME).exists()) {
            internalModels
        } else {
            externalModels
        }
        return File(modelsDir, Gemma4LiteRtEngine.MODEL_FILENAME)
    }

    private fun initPipeline() {
        if (isInitializingFast) return
        lifecycleScope.launch {
            isInitializingFast = true
            try {
                binding.statusText.text = "Starting Voice + Walk Guard..."
                // Phase 1: Lightweight TTS + Depth + Moving-Object detectors load off UI thread (< 0.4s)
                val ttsDeferred = async { runCatching { voice.initTts() }.getOrDefault(false) }
                val depthOk = runCatching { depthHazardDetector.init() }.getOrDefault(false)
                val walkGuardOk = runCatching { walkGuardDetector.init() }.getOrDefault(false)
                val ttsOk = ttsDeferred.await()
                fastReady = ttsOk || walkGuardOk || depthOk

                binding.askButton.isEnabled = true
                binding.walkGuardButton.isEnabled = true
                binding.metricsText.text = formatMemoryLine()

                if (!isFinishing && !isDestroyed) {
                    runCatching {
                        ContextCompat.startForegroundService(
                            this@MainActivity,
                            Intent(this@MainActivity, AssistantForegroundService::class.java),
                        )
                    }
                }

                val modelFile = resolveGemmaModelFile()
                if (!modelFile.exists()) {
                    binding.statusText.text =
                        "Walk Guard & OCR Ready ($lensLabel) | Missing ${Gemma4LiteRtEngine.MODEL_FILENAME}"
                } else {
                    binding.statusText.text =
                        "Walk Guard & OCR Ready ($lensLabel) | Loading Gemma 4 in background..."
                    // Phase 2: Heavy Gemma 4 E2B initializes cleanly in background without blocking the UI
                    startBackgroundGemmaLoad()
                }
            } finally {
                isInitializingFast = false
            }
        }
    }

    private fun startBackgroundGemmaLoad() {
        val modelFile = resolveGemmaModelFile()
        if (!modelFile.exists() || gemma.isLoaded || isInitializingGemma) return
        gemmaLoadJob?.cancel()
        gemmaLoadJob = lifecycleScope.launch {
            isInitializingGemma = true
            try {
                // Allow CameraX preview & initial UI allocation to settle first
                delay(550L)
                val vlmOk = withContext(gemmaBgDispatcher) {
                    runCatching { gemma.initialize(modelFile.absolutePath) }.getOrDefault(false)
                }
                if (isFinishing || isDestroyed) return@launch
                if (vlmOk && !walkGuardEnabled && !isBusy) {
                    val wgTag = when {
                        walkGuardDetector.isAvailable && depthHazardDetector.isAvailable -> "Obj+Depth"
                        walkGuardDetector.isAvailable -> walkGuardDetector.backendLabel
                        depthHazardDetector.isAvailable -> depthHazardDetector.backendLabel
                        else -> "Vision"
                    }
                    binding.statusText.text = "Ready (${gemma.activeBackendName} | $lensLabel | WG: $wgTag)"
                    binding.metricsText.text = formatMemoryLine()
                }
                if (vlmOk && !isBusy && !isFinishing && !isDestroyed) {
                    withContext(gemmaBgDispatcher) {
                        if (!isBusy && !isFinishing && !isDestroyed) {
                            gemma.warmupInBackground()
                        }
                    }
                }
            } finally {
                isInitializingGemma = false
            }
        }
    }

    private fun runAssistantTurn() {
        isBusy = true
        binding.askButton.text = "Listening..."

        lifecycleScope.launch {
            var bitmap: Bitmap? = null
            try {
                if (walkGuardEnabled && !hasCaptureBound) {
                    stopWalkGuard(rebindCamera = true)
                    awaitCameraStreaming(1200L)
                }
                binding.statusText.text = "Listening ($lensLabel)..."
                val sttStart = SystemClock.elapsedRealtime()
                val shotDeferred = async { runCatching { captureCurrentBitmap() }.getOrNull() }
                val sttResult = voice.listenOffline()
                val sttMs = SystemClock.elapsedRealtime() - sttStart

                val question = sttResult.text
                if (question.isBlank()) {
                    shotDeferred.await()?.recycle()
                    val msg = sttResult.errorMessage ?: "No speech heard. Tap to ask again."
                    binding.statusText.text = msg
                    voice.speakAsync(msg, interrupt = true)
                    return@launch
                }

                // Handle explicit voice mode switches directly instead of forcing a photo/repeat
                when (IntentRouter.detectDirectCommand(question)) {
                    DirectVoiceCommand.SWITCH_READ -> {
                        shotDeferred.await()?.recycle()
                        switchMode(AssistantMode.READ, announce = true)
                        return@launch
                    }
                    DirectVoiceCommand.SWITCH_NAVIGATE -> {
                        shotDeferred.await()?.recycle()
                        switchMode(AssistantMode.NAVIGATE, announce = true)
                        return@launch
                    }
                    DirectVoiceCommand.START_WALK_GUARD -> {
                        shotDeferred.await()?.recycle()
                        if (currentMode != AssistantMode.NAVIGATE) {
                            switchMode(AssistantMode.NAVIGATE, announce = false)
                            awaitCameraStreaming(1200L)
                        }
                        if (!walkGuardEnabled) toggleWalkGuard()
                        return@launch
                    }
                    DirectVoiceCommand.STOP_WALK_GUARD -> {
                        shotDeferred.await()?.recycle()
                        if (walkGuardEnabled) {
                            stopWalkGuard(rebindCamera = true)
                            voice.speakAsync("Walk guard off.", interrupt = true)
                        }
                        return@launch
                    }
                    DirectVoiceCommand.NONE -> Unit
                }

                // Auto-sync camera lens and wait cleanly for the new lens stream so user never has to repeat
                val intent = IntentRouter.classifyIntent(question)
                val targetMode = when (intent) {
                    UserIntent.TEXT_LABEL -> AssistantMode.READ
                    UserIntent.HANDHELD_OBJECT -> currentMode
                    UserIntent.NAVIGATION_SCENE -> AssistantMode.NAVIGATE
                }
                val capStart = SystemClock.elapsedRealtime()
                if (targetMode != currentMode) {
                    val preShot = shotDeferred.await()
                    binding.statusText.text = "Switching to ${targetMode.name} lens..."
                    switchMode(targetMode, announce = false)
                    bitmap = awaitCameraStreamingAndCapture(fallbackBitmap = preShot)
                } else {
                    bitmap = shotDeferred.await() ?: captureCurrentBitmapWithRetry()
                }
                val capMs = SystemClock.elapsedRealtime() - capStart

                playShotCapturedCue()

                val responseStart = SystemClock.elapsedRealtime()
                val quality = FrameProcessor.checkFrameQuality(bitmap)

                var routeLabel = "Route C (Vision)"
                var ocrMs = 0L
                var llmMs = 0L
                var answerText: String

                if (!quality.isUsable) {
                    routeLabel = "Quality Gate"
                    bitmap.recycle()
                    bitmap = null
                    answerText = quality.reason
                } else if (intent == UserIntent.TEXT_LABEL) {
                    val subIntent = IntentRouter.classifyTextSubIntent(question)
                    binding.statusText.text = "Scanning text (ML Kit)..."
                    val ocrStart = SystemClock.elapsedRealtime()
                    val ocrResult = ocr.recognize(bitmap, subIntent)
                    ocrMs = SystemClock.elapsedRealtime() - ocrStart

                    if (ocrResult.hasUsableText) {
                        val simpleAnswer = ocr.trySimplePattern(ocrResult, subIntent, question)
                        if (simpleAnswer != null) {
                            routeLabel = "Route A (OCR+Stamp)"
                            answerText = simpleAnswer
                            bitmap.recycle()
                            bitmap = null
                        } else if (!gemma.isLoaded) {
                            routeLabel = "OCR Fallback (Gemma loading)"
                            bitmap.recycle()
                            bitmap = null
                            answerText = if (isInitializingGemma) {
                                "Vision model is still loading in background. Detected text: ${ocrResult.fullText.take(120)}"
                            } else {
                                "Detected text: ${ocrResult.fullText.take(120)}"
                            }
                        } else if (subIntent == TextSubIntent.EXPIRY_DATE) {
                            val zoomJpeg = ocrResult.labelZoomJpeg
                            val needThink = ocrResult.dateSummary.allDates.isEmpty()
                            if (zoomJpeg != null) {
                                routeLabel = if (needThink) "Route C (LabelZoom+Think)" else "Route C (LabelZoom)"
                                bitmap.recycle()
                                bitmap = null
                                binding.statusText.text = "Verifying zoomed label..."
                                val llmStart = SystemClock.elapsedRealtime()
                                answerText = gemma.inferDateFromVision(
                                    zoomJpeg,
                                    question,
                                    ocrResult.fullText,
                                    enableThinking = needThink,
                                )
                                llmMs = SystemClock.elapsedRealtime() - llmStart
                            } else {
                                binding.statusText.text = "Checking dates (Gemma 4 Text)..."
                                val llmStart = SystemClock.elapsedRealtime()
                                val textDate = gemma.inferDateFromText(ocrResult.fullText, question)
                                if (textDate.contains(Gemma4LiteRtEngine.RETRY_VISION_SENTINEL, ignoreCase = true)) {
                                    routeLabel = "Route C (Date Vision)"
                                    val jpegBytes = FrameProcessor.preprocessToJpeg(bitmap, FrameMode.READ_TEXT)
                                    bitmap.recycle()
                                    bitmap = null
                                    binding.statusText.text = "Reading close-up label..."
                                    answerText = gemma.inferDateFromVision(
                                        jpegBytes,
                                        question,
                                        ocrResult.fullText,
                                        enableThinking = needThink,
                                    )
                                } else {
                                    routeLabel = "Route B (OCR+Date)"
                                    bitmap.recycle()
                                    bitmap = null
                                    answerText = textDate
                                }
                                llmMs = SystemClock.elapsedRealtime() - llmStart
                            }
                        } else {
                            binding.statusText.text = "Reading answer (Gemma 4 Text)..."
                            val llmStart = SystemClock.elapsedRealtime()
                            val enableThink = subIntent == TextSubIntent.COMPLEX_TEXT_QA
                            val textAnswer = gemma.inferTextOnly(ocrResult.fullText, question, enableThink)
                            if (textAnswer.contains(Gemma4LiteRtEngine.RETRY_VISION_SENTINEL, ignoreCase = true)) {
                                routeLabel = "Route C (OCR->Vision)"
                                val jpegBytes = ocrResult.labelZoomJpeg
                                    ?: FrameProcessor.preprocessToJpeg(bitmap, FrameMode.READ_TEXT)
                                bitmap.recycle()
                                bitmap = null
                                binding.statusText.text = "Analyzing image (Gemma 4 Vision)..."
                                answerText = gemma.inferVisionQa(jpegBytes, question, ocrResult.sizeTaggedHints)
                            } else {
                                routeLabel = if (enableThink) "Route B (OCR+Think)" else "Route B (OCR+Text)"
                                bitmap.recycle()
                                bitmap = null
                                answerText = textAnswer
                            }
                            llmMs = SystemClock.elapsedRealtime() - llmStart
                        }
                    } else if (subIntent == TextSubIntent.EXPIRY_DATE || subIntent == TextSubIntent.PRICE) {
                        routeLabel = "Safety Gate (No OCR)"
                        bitmap.recycle()
                        bitmap = null
                        answerText = "I cannot read any date or price text clearly from this angle. Please hold the item slightly closer or tilt it to reduce glare."
                    } else if (!gemma.isLoaded) {
                        routeLabel = "Loading Background Model"
                        bitmap.recycle()
                        bitmap = null
                        answerText = if (isInitializingGemma) {
                            "Vision model is still loading in the background. Please try again in a few seconds."
                        } else {
                            "Vision model is not loaded. Walk Guard and date OCR are still ready."
                        }
                    } else {
                        val jpegBytes = FrameProcessor.preprocessToJpeg(bitmap, FrameMode.READ_TEXT)
                        bitmap.recycle()
                        bitmap = null
                        binding.statusText.text = "Analyzing image (Gemma 4 Vision)..."
                        val llmStart = SystemClock.elapsedRealtime()
                        answerText = gemma.inferVisionQa(jpegBytes, question)
                        llmMs = SystemClock.elapsedRealtime() - llmStart
                    }
                } else if (!gemma.isLoaded) {
                    routeLabel = "Loading Background Model"
                    bitmap.recycle()
                    bitmap = null
                    answerText = if (isInitializingGemma) {
                        "Vision model is still loading in the background. You can turn on Walk Guard for live path guidance."
                    } else {
                        "Vision model is not loaded. Turn on Walk Guard for live path and moving object alerts."
                    }
                } else if (intent == UserIntent.HANDHELD_OBJECT) {
                    routeLabel = "Fast Object ($lensLabel)"
                    val jpegBytes = FrameProcessor.preprocessToJpeg(bitmap, FrameMode.FAST_OBJECT)
                    bitmap.recycle()
                    bitmap = null
                    binding.statusText.text = "Identifying object..."
                    val llmStart = SystemClock.elapsedRealtime()
                    answerText = gemma.inferVisionQa(
                        jpegBytes = jpegBytes,
                        question = question,
                        conciseObject = true,
                    )
                    llmMs = SystemClock.elapsedRealtime() - llmStart
                } else {
                    // NAVIGATE mode: skip OCR, send wide-angle frame directly
                    routeLabel = "Route C ($lensLabel)"
                    val jpegBytes = FrameProcessor.preprocessToJpeg(bitmap, FrameMode.SCENE)
                    bitmap.recycle()
                    bitmap = null
                    binding.statusText.text = "Analyzing wide scene..."
                    val llmStart = SystemClock.elapsedRealtime()
                    if (IntentRouter.isNavigationHazardQuery(question)) {
                        val nav = gemma.inferNavigationSafety(jpegBytes, question)
                        if (nav.hazard) triggerHazardHaptic()
                        answerText = formatNavAnswer(nav.hazard, nav.direction, nav.summary)
                    } else {
                        answerText = gemma.inferVisionQa(jpegBytes, question)
                    }
                    llmMs = SystemClock.elapsedRealtime() - llmStart
                }

                val timeToRespondMs = SystemClock.elapsedRealtime() - responseStart
                holdGemmaAnswerUntilMs = SystemClock.elapsedRealtime() + 5000L
                resetAnswerBannerStyle()
                binding.answerText.text = "Q: $question\nA: $answerText"
                binding.statusText.text = "Speaking..."
                val ttsStart = SystemClock.elapsedRealtime()
                voice.speakAndAwait(answerText)
                val ttsMs = SystemClock.elapsedRealtime() - ttsStart

                val totalMs = sttMs + timeToRespondMs + ttsMs
                binding.statusText.text = "$routeLabel (${gemma.activeBackendName}) — Ready"
                binding.metricsText.text =
                    "${formatMemoryLine()} | $lensLabel\n" +
                        "Respond: ${timeToRespondMs}ms | Total: ${totalMs}ms\n" +
                        "STT=${sttMs}ms Cap=${capMs}ms OCR=${ocrMs}ms LLM=${llmMs}ms TTS=${ttsMs}ms"
            } catch (e: Exception) {
                bitmap?.recycle()
                binding.statusText.text = "Error: ${e.message}"
                binding.metricsText.text = formatMemoryLine()
                voice.speakAsync("Sorry, please ask again.", interrupt = true)
            } finally {
                isBusy = false
                binding.askButton.text = "Tap to Ask"
            }
        }
    }

    private suspend fun awaitCameraStreaming(timeoutMs: Long) {
        delay(220L)
        if (binding.previewView.previewStreamState.value == PreviewView.StreamState.STREAMING) {
            delay(80L)
            return
        }
        withTimeoutOrNull(timeoutMs) {
            suspendCancellableCoroutine<Unit> { cont ->
                val liveData = binding.previewView.previewStreamState
                val observer = object : Observer<PreviewView.StreamState> {
                    override fun onChanged(value: PreviewView.StreamState) {
                        if (value == PreviewView.StreamState.STREAMING) {
                            liveData.removeObserver(this)
                            if (cont.isActive) cont.resume(Unit)
                        }
                    }
                }
                liveData.observeForever(observer)
                cont.invokeOnCancellation { liveData.removeObserver(observer) }
            }
        }
        delay(80L)
    }

    private suspend fun awaitCameraStreamingAndCapture(fallbackBitmap: Bitmap?): Bitmap {
        awaitCameraStreaming(timeoutMs = 1400L)
        var lastError: Throwable? = null
        repeat(3) {
            try {
                val fresh = captureCurrentBitmap()
                fallbackBitmap?.recycle()
                return fresh
            } catch (t: Throwable) {
                lastError = t
                delay(220L)
            }
        }
        if (fallbackBitmap != null && !fallbackBitmap.isRecycled) {
            return fallbackBitmap
        }
        throw lastError ?: IllegalStateException("Unable to capture after camera switch.")
    }

    private suspend fun captureCurrentBitmapWithRetry(): Bitmap {
        var lastError: Throwable? = null
        repeat(2) {
            try {
                return captureCurrentBitmap()
            } catch (t: Throwable) {
                lastError = t
                delay(180L)
            }
        }
        throw lastError ?: IllegalStateException("Unable to capture image.")
    }

    private suspend fun captureCurrentBitmap() = suspendCancellableCoroutine { cont ->
        val capture = imageCapture
        if (capture == null) {
            cont.resumeWithException(IllegalStateException("Camera not initialized."))
            return@suspendCancellableCoroutine
        }
        capture.takePicture(
            ContextCompat.getMainExecutor(this),
            object : ImageCapture.OnImageCapturedCallback() {
                override fun onCaptureSuccess(image: ImageProxy) {
                    try {
                        val bmp = FrameProcessor.imageProxyToRotatedBitmap(image)
                        cont.resume(bmp)
                    } finally {
                        image.close()
                    }
                }

                override fun onError(exception: ImageCaptureException) {
                    cont.resumeWithException(exception)
                }
            },
        )
    }

    private fun playShotCapturedCue() {
        playToneCue(ToneGenerator.TONE_PROP_ACK, 85)
        vibratePattern(longArrayOf(0, 40))
    }

    private fun playUrgentRadarChirp() {
        playToneCue(ToneGenerator.TONE_PROP_BEEP2, 70)
    }

    @Synchronized
    private fun playToneCue(toneType: Int, durationMs: Int) {
        runCatching {
            val tg = toneGenerator ?: ToneGenerator(AudioManager.STREAM_ACCESSIBILITY, 72)
                .also { toneGenerator = it }
            tg.startTone(toneType, durationMs)
        }
    }

    private fun formatMemoryLine(): String {
        val am = getSystemService(Context.ACTIVITY_SERVICE) as ActivityManager
        val sysInfo = ActivityManager.MemoryInfo()
        am.getMemoryInfo(sysInfo)
        val appPssMb = am.getProcessMemoryInfo(intArrayOf(Process.myPid()))
            .firstOrNull()?.totalPss?.div(1024) ?: 0
        val freeGb = sysInfo.availMem / (1024.0 * 1024.0 * 1024.0)
        val totalGb = sysInfo.totalMem / (1024.0 * 1024.0 * 1024.0)
        return String.format(
            Locale.US,
            "App RAM: %d MB | Sys Free: %.2f / %.2f GB",
            appPssMb,
            freeGb,
            totalGb,
        )
    }

    private fun formatNavAnswer(hazard: Boolean, direction: String, summary: String): String {
        if (!hazard) return summary
        val dirPrefix = if (direction.isNotBlank() && direction != "none") {
            "Caution, hazard $direction. "
        } else {
            "Caution. "
        }
        return "$dirPrefix$summary"
    }

    private fun vibrateGuidedCue(
        guideDir: PathGuidanceDirection,
        obstacleDir: ObstacleDirection,
        urgent: Boolean,
    ) {
        val pattern = when {
            urgent || guideDir == PathGuidanceDirection.STOP_TURN_AROUND -> longArrayOf(0, 140, 65, 190)
            guideDir == PathGuidanceDirection.GO_LEFT || guideDir == PathGuidanceDirection.BEAR_LEFT ||
                obstacleDir == ObstacleDirection.RIGHT -> longArrayOf(0, 45, 45, 45)
            guideDir == PathGuidanceDirection.GO_RIGHT || guideDir == PathGuidanceDirection.BEAR_RIGHT ||
                obstacleDir == ObstacleDirection.LEFT -> longArrayOf(0, 85)
            else -> longArrayOf(0, 65, 50, 65)
        }
        vibratePattern(pattern)
    }

    private fun triggerHazardHaptic() {
        vibratePattern(longArrayOf(0, 140, 65, 190))
    }

    private fun vibratePattern(pattern: LongArray) {
        val effect = VibrationEffect.createWaveform(pattern, -1)
        if (Build.VERSION.SDK_INT >= Build.VERSION_CODES.S) {
            val vm = getSystemService(Context.VIBRATOR_MANAGER_SERVICE) as VibratorManager
            vm.defaultVibrator.vibrate(effect)
        } else {
            @Suppress("DEPRECATION")
            val v = getSystemService(Context.VIBRATOR_SERVICE) as Vibrator
            v.vibrate(effect)
        }
    }

    override fun onTrimMemory(level: Int) {
        super.onTrimMemory(level)
        if (level >= TRIM_MEMORY_COMPLETE || (level >= TRIM_MEMORY_BACKGROUND && !walkGuardEnabled)) {
            stopWalkGuard(rebindCamera = false)
            wasGemmaTrimmed = true
            lifecycleScope.launch { gemma.release() }
        }
    }

    override fun onDestroy() {
        super.onDestroy()
        gemmaLoadJob?.cancel()
        stopWalkGuard(rebindCamera = false)
        if (!walkGuardPrepExecutor.isShutdown) {
            runCatching { walkGuardPrepExecutor.execute { walkGuardFramePool.release() } }
            walkGuardPrepExecutor.shutdown()
        }
        gemmaBgExecutor.shutdown()
        depthHazardDetector.shutdownExecutor()
        walkGuardDetector.shutdownExecutor()
        runCatching { toneGenerator?.release() }
        toneGenerator = null
        ocr.close()
        voice.release()
        lifecycleScope.launch { gemma.release() }
    }

    companion object {
        private const val NORMAL_PACE_MS = 25L
        private const val THERM_PACE_MODERATE_MS = 120L
        private const val THERM_PACE_SEVERE_MS = 220L
    }
}
