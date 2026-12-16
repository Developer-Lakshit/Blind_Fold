package com.accessibility.visualassistant.vision

import android.content.Context
import android.graphics.Bitmap
import android.util.Log
import com.google.mediapipe.framework.image.BitmapImageBuilder
import com.google.mediapipe.framework.image.MPImage
import com.google.mediapipe.tasks.core.BaseOptions
import com.google.mediapipe.tasks.core.Delegate
import com.google.mediapipe.tasks.vision.core.RunningMode
import com.google.mediapipe.tasks.vision.objectdetector.ObjectDetector
import com.google.mediapipe.tasks.vision.objectdetector.ObjectDetectorResult
import kotlinx.coroutines.asCoroutineDispatcher
import kotlinx.coroutines.withContext
import java.util.Locale
import java.util.concurrent.ExecutorService
import java.util.concurrent.Executors

enum class ObstacleDirection(val spokenPhrase: String) {
    LEFT("left"),
    AHEAD("ahead"),
    RIGHT("right"),
}

enum class ObstacleProximity(val level: Int, val spokenSuffix: String) {
    FAR(1, ""),
    CLOSE(2, "close"),
    VERY_CLOSE(3, "very close"),
}

data class DetectedObstacle(
    val label: String,
    val rawLabel: String,
    val isMovingObject: Boolean,
    val score: Float,
    val direction: ObstacleDirection,
    val proximity: ObstacleProximity,
    val areaRatio: Float,
    val priorityScore: Float,
    val spokenAlert: String,
    val shortSummary: String,
)

data class WalkGuardDetectionResult(
    val backendLabel: String,
    val latencyMs: Long,
    val primaryObstacle: DetectedObstacle?,
    val isMovingHighlight: Boolean,
    val guidedDirection: PathGuidanceDirection,
    val pathGuideLabel: String,
    val announcement: String?,
    val shouldBuzzDouble: Boolean,
    val obstaclesCount: Int,
)

/**
 * Real-time on-device obstacle detector for Walk Guard using MediaPipe ObjectDetector
 * with bundled EfficientDet-Lite2 (float16, 448x448, 80 COCO classes).
 *
 * Uses a single dedicated thread executor so OpenGL GPU delegate context affinity stays valid,
 * with automatic fallback to XNNPACK CPU if GPU init or execution fails on a device driver.
 */
class WalkGuardDetector(private val context: Context) {

    val executor: ExecutorService = Executors.newSingleThreadExecutor { runnable ->
        Thread(runnable, "WalkGuardDetector").apply { isDaemon = true }
    }
    private val dispatcher = executor.asCoroutineDispatcher()

    @Volatile
    private var objectDetector: ObjectDetector? = null

    @Volatile
    private var activeDelegate: Delegate = Delegate.GPU

    @Volatile
    var isAvailable: Boolean = false
        private set

    @Volatile
    var backendLabel: String = "Unavailable"
        private set

    @Volatile
    var initError: String? = null
        private set

    private data class TrackedHit(var consecutiveHits: Int, var lastSeenMs: Long)
    private data class SpokenRecord(val spokenAtMs: Long, val proximityLevel: Int)

    private val pendingHits = HashMap<String, TrackedHit>()
    private val lastSpoken = HashMap<String, SpokenRecord>()
    private var lastAnyAnnouncementMs = -60_000L

    suspend fun init(): Boolean = withContext(dispatcher) {
        ensureDetectorOnExecutor(preferGpu = true)
    }

    fun resetTracking() {
        executor.execute {
            pendingHits.clear()
            lastSpoken.clear()
            lastAnyAnnouncementMs = -60_000L
        }
    }

    data class RawInferenceOutput(
        val result: ObjectDetectorResult?,
        val latencyMs: Long,
        val imgW: Float,
        val imgH: Float,
    )

    /**
     * Runs only neural object detection synchronously on [executor] so it can execute in parallel
     * with [DepthHazardDetector] before fusing via [fuseDetectionsOnExecutor].
     */
    fun inferRawOnExecutor(bitmap: Bitmap): RawInferenceOutput {
        val imgW = bitmap.width.coerceAtLeast(1).toFloat()
        val imgH = bitmap.height.coerceAtLeast(1).toFloat()
        if (!isAvailable && objectDetector == null) {
            ensureDetectorOnExecutor(preferGpu = false)
        }
        val detector = objectDetector ?: return RawInferenceOutput(null, 0L, imgW, imgH)

        val t0 = System.nanoTime()
        var result: ObjectDetectorResult? = runDetectSafely(detector, bitmap)
        if (result == null && activeDelegate == Delegate.GPU) {
            // Adreno/Mali GPU contexts can drop after pause or driver contention; switch cleanly to CPU.
            Log.w(TAG, "GPU object detection failed at runtime; falling back to CPU delegate.")
            closeDetectorOnly()
            if (ensureDetectorOnExecutor(preferGpu = false)) {
                objectDetector?.let { cpuDetector ->
                    result = runDetectSafely(cpuDetector, bitmap)
                }
            }
        }
        val latencyMs = (System.nanoTime() - t0) / 1_000_000L
        return RawInferenceOutput(
            result = result,
            latencyMs = latencyMs,
            imgW = imgW,
            imgH = imgH,
        )
    }

    /**
     * Runs detection synchronously on the caller thread, which MUST be [executor]
     * (e.g. passed directly as the CameraX ImageAnalysis executor).
     * Optionally fuses monocular [depth] so blank walls, closed doors, and dead ends alert cleanly.
     */
    fun detectOnExecutor(
        bitmap: Bitmap,
        depth: DepthHazardResult? = null,
        nowMs: Long = System.currentTimeMillis(),
    ): WalkGuardDetectionResult {
        if (depth?.kind == DepthHazardKind.CAMERA_BLOCKED) {
            pendingHits.clear()
            return cameraBlockedResult(depth)
        }
        val raw = inferRawOnExecutor(bitmap)
        return fuseDetectionsOnExecutor(raw, depth, nowMs)
    }

    /**
     * Fuses precomputed [raw] object detections with monocular [depth] hazard cues.
     */
    @Synchronized
    fun fuseDetectionsOnExecutor(
        raw: RawInferenceOutput,
        depth: DepthHazardResult? = null,
        nowMs: Long = System.currentTimeMillis(),
    ): WalkGuardDetectionResult {
        if (depth?.kind == DepthHazardKind.CAMERA_BLOCKED) {
            pendingHits.clear()
            return cameraBlockedResult(depth)
        }
        val latencyMs = raw.latencyMs
        val detections = raw.result?.detections().orEmpty()
        val imgW = raw.imgW
        val imgH = raw.imgH

        val candidates = ArrayList<DetectedObstacle>(detections.size)
        for (detection in detections) {
            val category = detection.categories().firstOrNull() ?: continue
            val rawLabel = category.categoryName().orEmpty().trim().lowercase(Locale.US)
            val score = category.score()
            if (rawLabel.isEmpty() || score < MIN_SCORE) continue

            // Moving targets: Person, Animal, Motorcycle/Bicycle, Car/Bus/Truck/Train;
            // Steady clutter: classified strictly as generic "Obstacle" and guided by clear path only.
            val tier = hazardTierFor(rawLabel) ?: continue
            val isMoving = tier == HazardTier.MOVING_OBJECT
            val minClassScore = if (isMoving) 0.48f else 0.54f
            if (score < minClassScore) continue

            val box = detection.boundingBox()
            val left = box.left.coerceIn(0f, imgW)
            val top = box.top.coerceIn(0f, imgH)
            val right = box.right.coerceIn(left, imgW)
            val bottom = box.bottom.coerceIn(top, imgH)

            val widthRatio = (right - left) / imgW
            val heightRatio = (bottom - top) / imgH
            val areaRatio = widthRatio * heightRatio
            if (areaRatio < MIN_AREA_ANY) continue

            // Cross-check detected box against MiDaS 3D depth map to reject distant flat posters/shadows
            val boxDepth = depth?.sampleBoxDepth(left / imgW, top / imgH, right / imgW, bottom / imgH) ?: -1
            if (boxDepth in 0..44 && score < 0.72f) continue

            val cxNorm = ((left + right) * 0.5f) / imgW
            val direction = when {
                cxNorm < 0.34f -> ObstacleDirection.LEFT
                cxNorm > 0.66f -> ObstacleDirection.RIGHT
                else -> ObstacleDirection.AHEAD
            }

            // Use calibrated MiDaS depth (40 far, 66..95 close, >=96 very close) + box geometry
            val depthVeryClose = (boxDepth >= 96) ||
                (direction == ObstacleDirection.AHEAD && depth != null && depth.approachingFast && depth.centerNearScore >= 90)
            val depthClose = boxDepth >= 66 ||
                (direction == ObstacleDirection.AHEAD && depth != null && depth.centerNearScore >= 82)

            val proximity = when {
                areaRatio >= 0.20f || heightRatio >= 0.58f || widthRatio >= 0.58f || depthVeryClose ->
                    ObstacleProximity.VERY_CLOSE
                areaRatio >= 0.06f || heightRatio >= 0.34f || depthClose ->
                    ObstacleProximity.CLOSE
                else -> ObstacleProximity.FAR
            }

            if (!shouldConsiderCandidate(tier, direction, proximity, areaRatio, score)) continue

            val cleanLabel = if (isMoving) normalizeMovingLabel(rawLabel) else "Obstacle"
            val (guidedAlert, pathSuggestion) = buildObjectPlusPathAlert(
                label = cleanLabel,
                isMoving = isMoving,
                direction = direction,
                proximity = proximity,
                depth = depth,
            )
            val shortSummary = if (isMoving) {
                val pct = (score * 100f).toInt().coerceIn(0, 100)
                val prox = if (proximity.spokenSuffix.isNotEmpty()) " (${proximity.spokenSuffix})" else ""
                "⚠ MOVING: $cleanLabel ${direction.spokenPhrase}$prox • $pct% -> $pathSuggestion"
            } else {
                "Steady obstacle (${direction.spokenPhrase}) -> $pathSuggestion"
            }

            val centerWeight = if (direction == ObstacleDirection.AHEAD) 1.7f else 1.0f
            val tierWeight = if (isMoving) 1.85f else 1.0f
            val proximityWeight = when (proximity) {
                ObstacleProximity.VERY_CLOSE -> 4.0f
                ObstacleProximity.CLOSE -> 2.1f
                ObstacleProximity.FAR -> 1.0f
            }
            val priorityScore = (areaRatio * 10f + score) * centerWeight * tierWeight * proximityWeight

            candidates.add(
                DetectedObstacle(
                    label = cleanLabel,
                    rawLabel = if (isMoving) rawLabel else "steady_obstacle",
                    isMovingObject = isMoving,
                    score = score,
                    direction = direction,
                    proximity = proximity,
                    areaRatio = areaRatio,
                    priorityScore = priorityScore,
                    spokenAlert = guidedAlert,
                    shortSummary = shortSummary,
                ),
            )
        }

        pruneTracking(nowMs)
        val primary = candidates.maxByOrNull { it.priorityScore }
        val defaultGuideDir = depth?.pathDirection ?: PathGuidanceDirection.UNKNOWN
        val defaultGuideLabel = depth?.pathGuideLabel ?: "Scanning path"

        // Prioritize confirmed moving object warnings in path over generic depth
        val movingAheadUrgent = primary?.isMovingObject == true &&
            primary.direction == ObstacleDirection.AHEAD &&
            (primary.proximity != ObstacleProximity.FAR || primary.score >= 0.56f)

        // 1. Dead End / Steady Path Guidance (when no highlighted moving object takes precedence)
        if (!movingAheadUrgent && depth != null && depth.kind != DepthHazardKind.NONE) {
            val depthTakesPriority =
                depth.kind == DepthHazardKind.DEAD_END_URGENT ||
                    (depth.kind == DepthHazardKind.DEAD_END && primary?.proximity != ObstacleProximity.VERY_CLOSE) ||
                    primary == null ||
                    !primary.isMovingObject

            if (depthTakesPriority && depth.spokenAlert != null) {
                val depthProx = when {
                    depth.isUrgent -> ObstacleProximity.VERY_CLOSE
                    depth.kind == DepthHazardKind.PATH_CLEAR_RECOVERED ||
                        depth.kind == DepthHazardKind.BEAR_LEFT ||
                        depth.kind == DepthHazardKind.BEAR_RIGHT -> ObstacleProximity.FAR
                    else -> ObstacleProximity.CLOSE
                }
                val syntheticObstacle = if (depth.kind == DepthHazardKind.PATH_CLEAR_RECOVERED) {
                    null
                } else {
                    DetectedObstacle(
                        label = "Obstacle",
                        rawLabel = "depth_${depth.kind.name.lowercase(Locale.US)}",
                        isMovingObject = false,
                        score = 1.0f,
                        direction = ObstacleDirection.AHEAD,
                        proximity = depthProx,
                        areaRatio = 1.0f,
                        priorityScore = 50f,
                        spokenAlert = depth.spokenAlert,
                        shortSummary = depth.pathGuideLabel,
                    )
                }
                val depthKey = "DEPTH|${depth.kind.name}"
                val depthAnnouncement = if (shouldSpeak(depthKey, depthProx, nowMs)) {
                    lastSpoken[depthKey] = SpokenRecord(nowMs, depthProx.level)
                    lastAnyAnnouncementMs = nowMs
                    depth.spokenAlert
                } else {
                    null
                }
                return WalkGuardDetectionResult(
                    backendLabel = backendLabel,
                    latencyMs = latencyMs,
                    primaryObstacle = syntheticObstacle,
                    isMovingHighlight = false,
                    guidedDirection = depth.pathDirection,
                    pathGuideLabel = depth.pathGuideLabel,
                    announcement = depthAnnouncement,
                    shouldBuzzDouble = depthAnnouncement != null && depth.isUrgent,
                    obstaclesCount = candidates.size,
                )
            }
        }

        if (primary == null) {
            return WalkGuardDetectionResult(
                backendLabel = backendLabel,
                latencyMs = latencyMs,
                primaryObstacle = null,
                isMovingHighlight = false,
                guidedDirection = defaultGuideDir,
                pathGuideLabel = defaultGuideLabel,
                announcement = null,
                shouldBuzzDouble = false,
                obstaclesCount = candidates.size,
            )
        }

        // Key hit tracking by rawLabel alone so slight walking sway across left/ahead doesn't reset confirmation
        val hitKey = primary.rawLabel
        val hit = pendingHits[hitKey]
        val hitsNow = if (hit != null && nowMs - hit.lastSeenMs <= HIT_WINDOW_MS) {
            hit.consecutiveHits + 1
        } else {
            1
        }
        pendingHits[hitKey] = TrackedHit(hitsNow, nowMs)

        // Require 2-frame consistency (or strong confidence >= 0.66) before speaking
        val confirmed = primary.score >= IMMEDIATE_SCORE || hitsNow >= 2

        val speakKey = "${primary.rawLabel}|${primary.direction.name}"
        val announcement = if (confirmed && shouldSpeak(speakKey, primary.proximity, nowMs)) {
            lastSpoken[speakKey] = SpokenRecord(nowMs, primary.proximity.level)
            lastAnyAnnouncementMs = nowMs
            primary.spokenAlert
        } else {
            null
        }

        val guideDir = inferGuidedDirectionForObject(primary.direction, depth)
        return WalkGuardDetectionResult(
            backendLabel = backendLabel,
            latencyMs = latencyMs,
            primaryObstacle = primary,
            isMovingHighlight = primary.isMovingObject && confirmed,
            guidedDirection = guideDir,
            pathGuideLabel = defaultGuideLabel,
            announcement = announcement,
            shouldBuzzDouble = announcement != null &&
                (primary.isMovingObject || primary.proximity == ObstacleProximity.VERY_CLOSE),
            obstaclesCount = candidates.size,
        )
    }

    suspend fun release() = withContext(dispatcher) {
        closeDetectorOnly()
        isAvailable = false
    }

    fun shutdownExecutor() {
        if (executor.isShutdown) return
        runCatching {
            executor.execute {
                closeDetectorOnly()
                isAvailable = false
            }
        }
        executor.shutdown()
    }

    private fun ensureDetectorOnExecutor(preferGpu: Boolean): Boolean {
        closeDetectorOnly()
        if (preferGpu && tryCreate(Delegate.GPU)) {
            activeDelegate = Delegate.GPU
            backendLabel = "EfficientDet-Lite2 GPU"
            isAvailable = true
            initError = null
            return true
        }
        if (tryCreate(Delegate.CPU)) {
            activeDelegate = Delegate.CPU
            backendLabel = "EfficientDet-Lite2 CPU"
            isAvailable = true
            initError = null
            return true
        }
        isAvailable = false
        backendLabel = "Unavailable"
        return false
    }

    private fun tryCreate(delegate: Delegate): Boolean = try {
        val baseOptions = BaseOptions.builder()
            .setModelAssetPath(MODEL_ASSET_NAME)
            .setDelegate(delegate)
            .build()
        val options = ObjectDetector.ObjectDetectorOptions.builder()
            .setBaseOptions(baseOptions)
            .setRunningMode(RunningMode.IMAGE)
            .setMaxResults(MAX_RESULTS)
            .setScoreThreshold(MIN_SCORE)
            .build()
        objectDetector = ObjectDetector.createFromOptions(context, options)
        true
    } catch (t: Throwable) {
        if (t is OutOfMemoryError) throw t
        Log.w(TAG, "Failed to init EfficientDet-Lite2 with $delegate: ${t.message}")
        initError = t.message
        objectDetector = null
        false
    }

    private fun runDetectSafely(
        detector: ObjectDetector,
        bitmap: Bitmap,
    ) = try {
        val mpImage: MPImage = BitmapImageBuilder(bitmap).build()
        try {
            detector.detect(mpImage)
        } finally {
            mpImage.close()
        }
    } catch (t: Throwable) {
        if (t is OutOfMemoryError) throw t
        Log.w(TAG, "Detection error ($activeDelegate): ${t.message}")
        null
    }

    private fun cameraBlockedResult(depth: DepthHazardResult) = WalkGuardDetectionResult(
        backendLabel = backendLabel,
        latencyMs = 0L,
        primaryObstacle = DetectedObstacle(
            label = "Blocked",
            rawLabel = "camera_blocked",
            isMovingObject = false,
            score = 1.0f,
            direction = ObstacleDirection.AHEAD,
            proximity = ObstacleProximity.FAR,
            areaRatio = 1.0f,
            priorityScore = 0f,
            spokenAlert = "",
            shortSummary = depth.pathGuideLabel,
        ),
        isMovingHighlight = false,
        guidedDirection = PathGuidanceDirection.UNKNOWN,
        pathGuideLabel = depth.pathGuideLabel,
        announcement = null,
        shouldBuzzDouble = false,
        obstaclesCount = 0,
    )

    private fun closeDetectorOnly() {
        try {
            objectDetector?.close()
        } catch (_: Exception) {
        } finally {
            objectDetector = null
        }
    }

    private fun shouldConsiderCandidate(
        tier: HazardTier,
        direction: ObstacleDirection,
        proximity: ObstacleProximity,
        areaRatio: Float,
        score: Float,
    ): Boolean {
        return when (tier) {
            HazardTier.MOVING_OBJECT -> areaRatio >= 0.015f && (proximity != ObstacleProximity.FAR || score >= 0.52f)
            HazardTier.STEADY_OBSTACLE -> {
                if (direction == ObstacleDirection.AHEAD) {
                    proximity != ObstacleProximity.FAR || (areaRatio >= 0.025f && score >= 0.58f)
                } else {
                    proximity != ObstacleProximity.FAR && areaRatio >= 0.065f && score >= 0.56f
                }
            }
        }
    }

    private fun shouldSpeak(key: String, proximity: ObstacleProximity, nowMs: Long): Boolean {
        val prev = lastSpoken[key]
        val isUrgent = proximity == ObstacleProximity.VERY_CLOSE
        val minGlobalGap = if (isUrgent) URGENT_GLOBAL_COOLDOWN_MS else NORMAL_GLOBAL_COOLDOWN_MS
        val escalated = prev != null && proximity.level > prev.proximityLevel

        if (nowMs - lastAnyAnnouncementMs < minGlobalGap && !escalated) {
            return false
        }
        if (prev == null || escalated) return true

        val repeatCooldown = when {
            key == "DEPTH|PATH_CLEAR_RECOVERED" -> PATH_CLEAR_REPEAT_MS
            key == "DEPTH|BEAR_LEFT" || key == "DEPTH|BEAR_RIGHT" -> BEAR_REPEAT_MS
            proximity == ObstacleProximity.VERY_CLOSE -> VERY_CLOSE_REPEAT_MS
            proximity == ObstacleProximity.CLOSE -> CLOSE_REPEAT_MS
            else -> FAR_REPEAT_MS
        }
        return nowMs - prev.spokenAtMs >= repeatCooldown
    }

    private fun pruneTracking(nowMs: Long) {
        pendingHits.entries.removeIf { nowMs - it.value.lastSeenMs > HIT_WINDOW_MS }
        lastSpoken.entries.removeIf { nowMs - it.value.spokenAtMs > PATH_CLEAR_REPEAT_MS * 2 }
    }

    private enum class HazardTier {
        MOVING_OBJECT,
        STEADY_OBSTACLE,
    }

    /**
     * Strict separation per navigation policy:
     * - Moving targets (person, animal, motorcycle, bicycle, car/bus/truck) are named & highlighted.
     * - Steady obstacles (furniture, poles, luggage, signs) are grouped as "Obstacle" -> path only.
     */
    private fun hazardTierFor(rawLabel: String): HazardTier? = when (rawLabel) {
        "person", "dog", "cat", "horse", "cow", "sheep",
        "motorcycle", "bicycle", "car", "bus", "truck", "train", -> HazardTier.MOVING_OBJECT

        "chair", "couch", "dining table", "bench", "potted plant",
        "suitcase", "backpack", "fire hydrant", "stop sign", -> HazardTier.STEADY_OBSTACLE

        else -> null
    }

    private fun normalizeMovingLabel(rawLabel: String): String = when (rawLabel) {
        "dog", "cat", "horse", "cow", "sheep" -> "Animal"
        else -> rawLabel.replaceFirstChar { it.titlecase(Locale.US) }
    }

    private fun inferGuidedDirectionForObject(
        obstacleDir: ObstacleDirection,
        depth: DepthHazardResult?,
    ): PathGuidanceDirection {
        val leftScore = depth?.leftClearScore ?: 99
        val rightScore = depth?.rightClearScore ?: 99
        val centerScore = depth?.centerClearScore ?: 50
        return when (obstacleDir) {
            ObstacleDirection.LEFT -> if (centerScore <= 64) PathGuidanceDirection.BEAR_RIGHT else PathGuidanceDirection.GO_RIGHT
            ObstacleDirection.RIGHT -> if (centerScore <= 64) PathGuidanceDirection.BEAR_LEFT else PathGuidanceDirection.GO_LEFT
            ObstacleDirection.AHEAD -> when {
                depth == null -> PathGuidanceDirection.UNKNOWN
                leftScore + 8 < rightScore && leftScore <= 75 -> PathGuidanceDirection.GO_LEFT
                rightScore + 8 < leftScore && rightScore <= 75 -> PathGuidanceDirection.GO_RIGHT
                else -> PathGuidanceDirection.STOP_TURN_AROUND
            }
        }
    }

    private fun buildObjectPlusPathAlert(
        label: String,
        isMoving: Boolean,
        direction: ObstacleDirection,
        proximity: ObstacleProximity,
        depth: DepthHazardResult?,
    ): Pair<String, String> {
        val leftScore = depth?.leftClearScore ?: 99
        val rightScore = depth?.rightClearScore ?: 99
        val centerScore = depth?.centerClearScore ?: 50
        val veryClose = proximity == ObstacleProximity.VERY_CLOSE

        if (!isMoving) {
            // Steady obstacle policy: speak ONLY the clear path to move
            return when (direction) {
                ObstacleDirection.AHEAD -> when {
                    depth != null && leftScore + 8 < rightScore && leftScore <= 75 -> "Move left" to "Move left"
                    depth != null && rightScore + 8 < leftScore && rightScore <= 75 -> "Move right" to "Move right"
                    veryClose -> "Obstacle, stop" to "Stop"
                    else -> "Path narrow, slow" to "Narrow / Slow"
                }
                ObstacleDirection.LEFT -> "Keep right" to "Keep right"
                ObstacleDirection.RIGHT -> "Keep left" to "Keep left"
            }
        }

        // Moving object policy: HIGHLIGHT warning naming person/animal/motorcycle/car + change path or stop
        return when (direction) {
            ObstacleDirection.AHEAD -> when {
                veryClose -> "Warning! Stop, $label ahead" to "STOP ($label)"
                depth != null && leftScore + 8 < rightScore && leftScore <= 75 ->
                    "Warning, $label ahead, move left" to "Move left"
                depth != null && rightScore + 8 < leftScore && rightScore <= 75 ->
                    "Warning, $label ahead, move right" to "Move right"
                else -> "Warning, $label ahead, stop" to "Change path or stop"
            }
            ObstacleDirection.LEFT -> {
                if (centerScore <= 64) {
                    "Warning, $label on left, keep right" to "Keep right"
                } else {
                    "Warning, $label on left, move right" to "Move right"
                }
            }
            ObstacleDirection.RIGHT -> {
                if (centerScore <= 64) {
                    "Warning, $label on right, keep left" to "Keep left"
                } else {
                    "Warning, $label on right, move left" to "Move left"
                }
            }
        }
    }

    companion object {
        private const val TAG = "WalkGuardDetector"
        private const val MODEL_ASSET_NAME = "efficientdet_lite2.tflite"
        private const val MAX_RESULTS = 5
        private const val MIN_SCORE = 0.48f
        private const val IMMEDIATE_SCORE = 0.68f
        private const val MIN_AREA_ANY = 0.015f
        private const val HIT_WINDOW_MS = 900L
        private const val URGENT_GLOBAL_COOLDOWN_MS = 700L
        private const val NORMAL_GLOBAL_COOLDOWN_MS = 1400L
        private const val VERY_CLOSE_REPEAT_MS = 3000L
        private const val CLOSE_REPEAT_MS = 4500L
        private const val FAR_REPEAT_MS = 6000L
        private const val BEAR_REPEAT_MS = 5000L
        private const val PATH_CLEAR_REPEAT_MS = 8000L
    }
}
