package com.accessibility.visualassistant.vision

import android.content.Context
import android.graphics.Bitmap
import android.util.Log
import com.google.ai.edge.litert.Accelerator
import com.google.ai.edge.litert.CompiledModel
import kotlinx.coroutines.asCoroutineDispatcher
import kotlinx.coroutines.withContext
import java.util.concurrent.ExecutorService
import java.util.concurrent.Executors
import kotlin.math.min
import kotlin.math.roundToInt

enum class DepthHazardKind {
    NONE,
    CAMERA_BLOCKED,
    DEAD_END_URGENT,
    DEAD_END,
    BLOCKED_TURN_LEFT,
    BLOCKED_TURN_RIGHT,
    OBSTACLE_VERY_CLOSE,
    OBSTACLE_CLOSE,
    BEAR_LEFT,
    BEAR_RIGHT,
    PATH_CLEAR_RECOVERED,
}

enum class PathGuidanceDirection {
    CLEAR_STRAIGHT,
    BEAR_LEFT,
    BEAR_RIGHT,
    GO_LEFT,
    GO_RIGHT,
    STOP_TURN_AROUND,
    UNKNOWN,
}

data class DepthHazardResult(
    val backendLabel: String,
    val latencyMs: Long,
    val kind: DepthHazardKind,
    val pathDirection: PathGuidanceDirection,
    val centerNearScore: Int,
    val leftClearScore: Int,
    val centerClearScore: Int,
    val rightClearScore: Int,
    val approachingFast: Boolean,
    val spokenAlert: String?,
    val pathGuideLabel: String,
    val isUrgent: Boolean,
    private val depthSnapshot: ByteArray?,
) {
    /**
     * Samples the median calibrated MiDaS inverse depth inside a normalized [0..1] bounding box.
     * Higher = closer physical object; < 45 indicates a distant flat background/wall poster.
     */
    fun sampleBoxDepth(leftNorm: Float, topNorm: Float, rightNorm: Float, bottomNorm: Float): Int {
        val grid = depthSnapshot ?: return -1
        if (grid.size < INPUT_SIZE * INPUT_SIZE) return -1
        val x0 = (leftNorm.coerceIn(0f, 1f) * (INPUT_SIZE - 1)).roundToInt()
        val x1 = (rightNorm.coerceIn(0f, 1f) * (INPUT_SIZE - 1)).roundToInt().coerceAtLeast(x0)
        val y0 = (topNorm.coerceIn(0f, 1f) * (INPUT_SIZE - 1)).roundToInt()
        val y1 = (bottomNorm.coerceIn(0f, 1f) * (INPUT_SIZE - 1)).roundToInt().coerceAtLeast(y0)

        // Focus on inner 60% of box to avoid background edges bleeding into depth score
        val padX = ((x1 - x0) * 0.2f).roundToInt()
        val padY = ((y1 - y0) * 0.2f).roundToInt()
        val sx0 = (x0 + padX).coerceAtMost(x1)
        val sx1 = (x1 - padX).coerceAtLeast(sx0)
        val sy0 = (y0 + padY).coerceAtMost(y1)
        val sy1 = (y1 - padY).coerceAtLeast(sy0)

        val stepX = ((sx1 - sx0) / 4).coerceAtLeast(1)
        val stepY = ((sy1 - sy0) / 4).coerceAtLeast(1)
        var sum = 0
        var count = 0
        var y = sy0
        while (y <= sy1) {
            val rowOff = y * INPUT_SIZE
            var x = sx0
            while (x <= sx1) {
                sum += grid[rowOff + x].toInt() and 0xFF
                count++
                x += stepX
            }
            y += stepY
        }
        return if (count > 0) sum / count else -1
    }

    companion object {
        private const val INPUT_SIZE = 256
    }
}

/**
 * Calibrated monocular depth path-guidance & dead-end detector using quantized MiDaS-V2 (w8a8, 256x256).
 *
 * Calibrated empirically on MiDaS-V2 w8a8 output distribution (~10..150 indoor/outdoor):
 * - Open corridor/room horizon p30: 15..55, U < 62
 * - Blocked wall / closed door / dead end: U >= 64, min(L30, C30, R30) >= 55, F50 - U <= 32
 * - Steers around obstacles toward clearer side (GO_LEFT / GO_RIGHT / BEAR_LEFT / BEAR_RIGHT).
 */
class DepthHazardDetector(private val context: Context) {

    val executor: ExecutorService = Executors.newSingleThreadExecutor { runnable ->
        Thread(runnable, "DepthHazardWorker").apply { isDaemon = true }
    }
    private val dispatcher = executor.asCoroutineDispatcher()

    private var compiledModel: CompiledModel? = null

    @Volatile
    var isAvailable: Boolean = false
        private set

    @Volatile
    var backendLabel: String = "Depth Off"
        private set

    // Pre-allocated buffers reused across every frame on [executor]
    private val pixels256 = IntArray(INPUT_SIZE * INPUT_SIZE)
    private val inputNhwc = ByteArray(INPUT_SIZE * INPUT_SIZE * 3)
    private val rgbToQuantLut = ByteArray(256) { c ->
        val float01 = c / 255.0
        val q = (float01 / INPUT_SCALE + INPUT_ZERO_POINT).roundToInt().coerceIn(0, 255)
        q.toByte()
    }

    // Reusable 256-bin histograms for zero-allocation percentile calculation
    private val histUpper = IntArray(256)
    private val histLeft = IntArray(256)
    private val histCenter = IntArray(256)
    private val histRight = IntArray(256)
    private val histLowCenter = IntArray(256)
    private val histFloor = IntArray(256)

    // Light EMA smoothing over consecutive frames
    private var emaInitialized = false
    private var emaLeftP30 = 0f
    private var emaLeftP50 = 0f
    private var emaCenterP30 = 0f
    private var emaCenterP50 = 0f
    private var emaRightP30 = 0f
    private var emaRightP50 = 0f
    private var emaUpperP50 = 0f
    private var emaFloorP50 = 0f
    private var emaCenterP85 = 0f
    private var prevCenterP85 = 0f

    private var consecutiveDeadEndFrames = 0
    private var consecutiveClearFrames = 0
    private var wasBlockedRecently = false

    suspend fun init(): Boolean = withContext(dispatcher) {
        initOnExecutor()
    }

    fun initOnExecutor(): Boolean {
        closeOnExecutor()
        return try {
            val opts = CompiledModel.Options(Accelerator.CPU).apply {
                cpuOptions = CompiledModel.CpuOptions(numThreads = 4)
            }
            compiledModel = CompiledModel.create(
                context.assets,
                MODEL_ASSET_NAME,
                opts,
            )
            backendLabel = "MiDaS CPU-4T"
            isAvailable = true
            true
        } catch (t: Throwable) {
            if (t is OutOfMemoryError) throw t
            Log.w(TAG, "Depth init failed: ${t.message}")
            isAvailable = false
            backendLabel = "Depth Unavailable"
            false
        }
    }

    fun resetTracking() {
        if (!executor.isShutdown) {
            runCatching { executor.execute { resetStateOnExecutor() } }
        } else {
            resetStateOnExecutor()
        }
    }

    private fun resetStateOnExecutor() {
        emaInitialized = false
        prevCenterP85 = 0f
        consecutiveDeadEndFrames = 0
        consecutiveClearFrames = 0
        wasBlockedRecently = false
    }

    fun shutdownExecutor() {
        if (executor.isShutdown) return
        runCatching { executor.execute { closeOnExecutor() } }
        executor.shutdown()
    }

    fun closeOnExecutor() {
        try {
            compiledModel?.close()
        } catch (_: Throwable) {
        } finally {
            compiledModel = null
            isAvailable = false
            resetStateOnExecutor()
        }
    }

    /**
     * Evaluates depth path guidance & dead-end hazards synchronously on [executor].
     */
    fun analyze256OnExecutor(bitmap256: Bitmap): DepthHazardResult {
        val model = compiledModel ?: return unavailableResult()
        val t0 = System.nanoTime()

        val source = if (bitmap256.width == INPUT_SIZE && bitmap256.height == INPUT_SIZE) {
            bitmap256
        } else {
            Bitmap.createScaledBitmap(bitmap256, INPUT_SIZE, INPUT_SIZE, false)
        }
        source.getPixels(pixels256, 0, INPUT_SIZE, 0, 0, INPUT_SIZE, INPUT_SIZE)
        if (source !== bitmap256) source.recycle()

        var outIdx = 0
        var lumaSum = 0L
        var lumaMin = 255
        var lumaMax = 0
        val lut = rgbToQuantLut
        for (i in 0 until INPUT_SIZE * INPUT_SIZE) {
            val px = pixels256[i]
            val r = (px ushr 16) and 0xFF
            val g = (px ushr 8) and 0xFF
            val b = px and 0xFF
            inputNhwc[outIdx++] = lut[r]
            inputNhwc[outIdx++] = lut[g]
            inputNhwc[outIdx++] = lut[b]

            if ((i and 7) == 0) {
                val luma = (r + g + g + b) ushr 2
                lumaSum += luma
                if (luma < lumaMin) lumaMin = luma
                if (luma > lumaMax) lumaMax = luma
            }
        }

        val meanLuma = lumaSum / ((INPUT_SIZE * INPUT_SIZE) / 8)
        val lumaContrast = lumaMax - lumaMin
        if (meanLuma < DARK_LUMA_THRESHOLD || (meanLuma < 26 && lumaContrast < 16)) {
            resetStateOnExecutor()
            val blockedMs = (System.nanoTime() - t0) / 1_000_000L
            return DepthHazardResult(
                backendLabel = backendLabel,
                latencyMs = blockedMs,
                kind = DepthHazardKind.CAMERA_BLOCKED,
                pathDirection = PathGuidanceDirection.UNKNOWN,
                centerNearScore = 0,
                leftClearScore = 0,
                centerClearScore = 0,
                rightClearScore = 0,
                approachingFast = false,
                spokenAlert = null,
                pathGuideLabel = "Camera dark / covered",
                isUrgent = false,
                depthSnapshot = null,
            )
        }

        val depthBytes: ByteArray = try {
            val inputs = model.createInputBuffers()
            val outputs = model.createOutputBuffers()
            try {
                inputs[0].writeInt8(inputNhwc)
                model.run(inputs, outputs)
                outputs[0].readInt8()
            } finally {
                outputs.forEach { runCatching { it.close() } }
                inputs.forEach { runCatching { it.close() } }
            }
        } catch (t: Throwable) {
            if (t is OutOfMemoryError) throw t
            Log.w(TAG, "Depth inference failed: ${t.message}")
            return unavailableResult()
        }

        val latencyMs = (System.nanoTime() - t0) / 1_000_000L
        if (depthBytes.size < INPUT_SIZE * INPUT_SIZE) {
            return unavailableResult()
        }

        return interpretDepthGrid(depthBytes, latencyMs)
    }

    private fun interpretDepthGrid(depthBytes: ByteArray, latencyMs: Long): DepthHazardResult {
        histUpper.fill(0)
        histLeft.fill(0)
        histCenter.fill(0)
        histRight.fill(0)
        histLowCenter.fill(0)
        histFloor.fill(0)

        var cUpper = 0
        var cLeft = 0
        var cCenter = 0
        var cRight = 0
        var cLowCenter = 0
        var cFloor = 0

        var y = 36
        while (y < 236) {
            val rowOffset = y * INPUT_SIZE
            var x = 12
            while (x < 244) {
                val invDepth = depthBytes[rowOffset + x].toInt() and 0xFF
                if (y in 36..80 && x in 76..180) {
                    histUpper[invDepth]++
                    cUpper++
                }
                if (y in 56..158) {
                    if (x in 12..88) {
                        histLeft[invDepth]++
                        cLeft++
                    }
                    if (x in 84..172) {
                        histCenter[invDepth]++
                        cCenter++
                    }
                    if (x in 168..244) {
                        histRight[invDepth]++
                        cRight++
                    }
                }
                if (y in 135..205 && x in 78..178) {
                    histLowCenter[invDepth]++
                    cLowCenter++
                }
                if (y in 192..235 && x in 64..192) {
                    histFloor[invDepth]++
                    cFloor++
                }
                x += 2
            }
            y += 2
        }

        val rawUpperP50 = percentile(histUpper, cUpper, 0.50f)
        val rawLeftP30 = percentile(histLeft, cLeft, 0.30f)
        val rawLeftP50 = percentile(histLeft, cLeft, 0.50f)
        val rawCenterP30 = percentile(histCenter, cCenter, 0.30f)
        val rawCenterP50 = percentile(histCenter, cCenter, 0.50f)
        val rawCenterP85 = maxOf(
            percentile(histCenter, cCenter, 0.85f),
            percentile(histLowCenter, cLowCenter, 0.85f),
        )
        val rawRightP30 = percentile(histRight, cRight, 0.30f)
        val rawRightP50 = percentile(histRight, cRight, 0.50f)
        val rawFloorP50 = percentile(histFloor, cFloor, 0.50f)

        val deltaCenter85 = if (emaInitialized) rawCenterP85 - prevCenterP85 else 0f
        prevCenterP85 = if (!emaInitialized) rawCenterP85.toFloat() else emaCenterP85

        if (!emaInitialized) {
            emaInitialized = true
            emaLeftP30 = rawLeftP30.toFloat()
            emaLeftP50 = rawLeftP50.toFloat()
            emaCenterP30 = rawCenterP30.toFloat()
            emaCenterP50 = rawCenterP50.toFloat()
            emaRightP30 = rawRightP30.toFloat()
            emaRightP50 = rawRightP50.toFloat()
            emaUpperP50 = rawUpperP50.toFloat()
            emaFloorP50 = rawFloorP50.toFloat()
            emaCenterP85 = rawCenterP85.toFloat()
        } else {
            val a = EMA_ALPHA
            val b = 1f - a
            emaLeftP30 = a * rawLeftP30 + b * emaLeftP30
            emaLeftP50 = a * rawLeftP50 + b * emaLeftP50
            emaCenterP30 = a * rawCenterP30 + b * emaCenterP30
            emaCenterP50 = a * rawCenterP50 + b * emaCenterP50
            emaRightP30 = a * rawRightP30 + b * emaRightP30
            emaRightP50 = a * rawRightP50 + b * emaRightP50
            emaUpperP50 = a * rawUpperP50 + b * emaUpperP50
            emaFloorP50 = a * rawFloorP50 + b * emaFloorP50
            emaCenterP85 = a * rawCenterP85 + b * emaCenterP85
        }

        val l30 = emaLeftP30.roundToInt()
        val l50 = emaLeftP50.roundToInt()
        val c30 = emaCenterP30.roundToInt()
        val c50 = emaCenterP50.roundToInt()
        val r30 = emaRightP30.roundToInt()
        val r50 = emaRightP50.roundToInt()
        val u50 = emaUpperP50.roundToInt()
        val f50 = emaFloorP50.roundToInt()
        val c85 = emaCenterP85.roundToInt()
        val approachingFast = deltaCenter85 >= 12f && c85 >= 82

        val minHorizon = min(l30, min(c30, r30))
        val bestSide = min(l30, r30)
        val lookingAtFloor = (f50 - u50 >= 38) && (u50 < 62)

        // Calibrated dead-end invariant on MiDaS w8a8: flat elevated upper+left+center+right horizon
        val deadEndNow = !lookingAtFloor &&
            u50 >= 64 &&
            minHorizon >= 55 &&
            (f50 - u50 <= 32) &&
            maxOf(c50, c85) >= 68

        if (deadEndNow) {
            consecutiveDeadEndFrames++
        } else {
            consecutiveDeadEndFrames = 0
        }

        val centerBlocked = !lookingAtFloor && (c30 >= 66 || c50 >= 78 || c85 >= 96)

        val kind: DepthHazardKind
        val pathDirection: PathGuidanceDirection
        val spokenAlert: String?
        val pathGuideLabel: String
        val urgent: Boolean

        when {
            deadEndNow && (c50 >= 95 || c85 >= 115) && consecutiveDeadEndFrames >= 1 -> {
                kind = DepthHazardKind.DEAD_END_URGENT
                pathDirection = PathGuidanceDirection.STOP_TURN_AROUND
                spokenAlert = "Stop, dead end"
                pathGuideLabel = "STOP: Dead end (L$l30 C$c50 R$r30)"
                urgent = true
                wasBlockedRecently = true
                consecutiveClearFrames = 0
            }
            deadEndNow && consecutiveDeadEndFrames >= 2 -> {
                kind = DepthHazardKind.DEAD_END
                pathDirection = PathGuidanceDirection.STOP_TURN_AROUND
                spokenAlert = "Dead end ahead, turn around"
                pathGuideLabel = "Dead end: turn around (L$l30 C$c50 R$r30)"
                urgent = true
                wasBlockedRecently = true
                consecutiveClearFrames = 0
            }
            centerBlocked && bestSide <= c30 - 15 && bestSide <= 74 -> {
                if (l30 <= r30) {
                    kind = DepthHazardKind.BLOCKED_TURN_LEFT
                    pathDirection = PathGuidanceDirection.GO_LEFT
                    spokenAlert = "Blocked ahead, go left"
                    pathGuideLabel = "Go left (L$l30 vs C$c30 R$r30)"
                } else {
                    kind = DepthHazardKind.BLOCKED_TURN_RIGHT
                    pathDirection = PathGuidanceDirection.GO_RIGHT
                    spokenAlert = "Blocked ahead, go right"
                    pathGuideLabel = "Go right (L$l30 C$c30 vs R$r30)"
                }
                urgent = c85 >= 110 || approachingFast
                wasBlockedRecently = true
                consecutiveClearFrames = 0
            }
            c85 >= 105 && (c85 - min(bestSide, c30)) >= 36 -> {
                kind = DepthHazardKind.OBSTACLE_VERY_CLOSE
                pathDirection = if (l30 + 6 < r30 && l30 <= 74) {
                    PathGuidanceDirection.GO_LEFT
                } else if (r30 + 6 < l30 && r30 <= 74) {
                    PathGuidanceDirection.GO_RIGHT
                } else {
                    PathGuidanceDirection.STOP_TURN_AROUND
                }
                spokenAlert = when (pathDirection) {
                    PathGuidanceDirection.GO_LEFT -> "Obstacle ahead, go left"
                    PathGuidanceDirection.GO_RIGHT -> "Obstacle ahead, go right"
                    else -> "Obstacle ahead, very close"
                }
                pathGuideLabel = "Close obstacle ($c85) • ${directionText(pathDirection)}"
                urgent = true
                wasBlockedRecently = true
                consecutiveClearFrames = 0
            }
            centerBlocked -> {
                kind = DepthHazardKind.OBSTACLE_CLOSE
                pathDirection = if (l30 + 8 < r30 && l30 <= 76) {
                    PathGuidanceDirection.GO_LEFT
                } else if (r30 + 8 < l30 && r30 <= 76) {
                    PathGuidanceDirection.GO_RIGHT
                } else {
                    PathGuidanceDirection.STOP_TURN_AROUND
                }
                spokenAlert = when (pathDirection) {
                    PathGuidanceDirection.GO_LEFT -> "Path blocked, go left"
                    PathGuidanceDirection.GO_RIGHT -> "Path blocked, go right"
                    else -> "Obstacle ahead, close"
                }
                pathGuideLabel = "Path blocked (C$c50/$c85) • ${directionText(pathDirection)}"
                urgent = approachingFast
                wasBlockedRecently = true
                consecutiveClearFrames = 0
            }
            c30 <= 62 && c50 <= 80 && c85 < 100 -> {
                if (r30 <= l30 - 20 && l50 >= 62 && r30 <= 45) {
                    kind = DepthHazardKind.BEAR_RIGHT
                    pathDirection = PathGuidanceDirection.BEAR_RIGHT
                    spokenAlert = "Bear right"
                    pathGuideLabel = "Bear right (L$l30 C$c30 R$r30)"
                    consecutiveClearFrames = 0
                } else if (l30 <= r30 - 20 && r50 >= 62 && l30 <= 45) {
                    kind = DepthHazardKind.BEAR_LEFT
                    pathDirection = PathGuidanceDirection.BEAR_LEFT
                    spokenAlert = "Bear left"
                    pathGuideLabel = "Bear left (L$l30 C$c30 R$r30)"
                    consecutiveClearFrames = 0
                } else {
                    consecutiveClearFrames++
                    if (wasBlockedRecently && consecutiveClearFrames >= 3) {
                        kind = DepthHazardKind.PATH_CLEAR_RECOVERED
                        spokenAlert = "Path clear ahead"
                        wasBlockedRecently = false
                    } else {
                        kind = DepthHazardKind.NONE
                        spokenAlert = null
                    }
                    pathDirection = PathGuidanceDirection.CLEAR_STRAIGHT
                    pathGuideLabel = "Path clear straight (L$l30 C$c30 R$r30)"
                }
                urgent = false
            }
            else -> {
                kind = DepthHazardKind.NONE
                pathDirection = PathGuidanceDirection.CLEAR_STRAIGHT
                spokenAlert = null
                pathGuideLabel = "Path open (L$l30 C$c30 R$r30)"
                urgent = false
            }
        }

        return DepthHazardResult(
            backendLabel = backendLabel,
            latencyMs = latencyMs,
            kind = kind,
            pathDirection = pathDirection,
            centerNearScore = c85,
            leftClearScore = l30,
            centerClearScore = c30,
            rightClearScore = r30,
            approachingFast = approachingFast,
            spokenAlert = spokenAlert,
            pathGuideLabel = pathGuideLabel,
            isUrgent = urgent,
            depthSnapshot = depthBytes,
        )
    }

    private fun directionText(dir: PathGuidanceDirection): String = when (dir) {
        PathGuidanceDirection.CLEAR_STRAIGHT -> "Clear ahead"
        PathGuidanceDirection.BEAR_LEFT -> "Bear left"
        PathGuidanceDirection.BEAR_RIGHT -> "Bear right"
        PathGuidanceDirection.GO_LEFT -> "Go left"
        PathGuidanceDirection.GO_RIGHT -> "Go right"
        PathGuidanceDirection.STOP_TURN_AROUND -> "Stop / Turn around"
        PathGuidanceDirection.UNKNOWN -> "Scanning"
    }

    private fun percentile(hist: IntArray, total: Int, fraction: Float): Int {
        if (total <= 0) return 0
        val target = (total * fraction).roundToInt().coerceIn(1, total)
        var acc = 0
        for (value in 0..255) {
            acc += hist[value]
            if (acc >= target) return value
        }
        return 255
    }

    private fun unavailableResult() = DepthHazardResult(
        backendLabel = backendLabel,
        latencyMs = 0L,
        kind = DepthHazardKind.NONE,
        pathDirection = PathGuidanceDirection.UNKNOWN,
        centerNearScore = 0,
        leftClearScore = 0,
        centerClearScore = 0,
        rightClearScore = 0,
        approachingFast = false,
        spokenAlert = null,
        pathGuideLabel = "Path depth unavailable",
        isUrgent = false,
        depthSnapshot = null,
    )

    companion object {
        private const val TAG = "DepthHazardDetector"
        private const val MODEL_ASSET_NAME = "midas_w8a8.tflite"
        private const val INPUT_SIZE = 256
        private const val INPUT_SCALE = 0.00487531116232276
        private const val INPUT_ZERO_POINT = 24.0
        private const val EMA_ALPHA = 0.55f
        private const val DARK_LUMA_THRESHOLD = 14L
    }
}
