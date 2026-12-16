package com.accessibility.visualassistant.vision

import android.graphics.Bitmap
import android.graphics.Canvas
import android.graphics.Color
import android.graphics.ColorMatrix
import android.graphics.ColorMatrixColorFilter
import android.graphics.Matrix
import android.graphics.Paint
import androidx.camera.core.ImageProxy
import java.io.ByteArrayOutputStream
import kotlin.math.abs
import kotlin.math.max
import kotlin.math.roundToInt
import kotlin.math.sqrt

enum class FrameMode {
    SCENE,
    FAST_OBJECT,
    READ_TEXT,
}

data class FrameQuality(
    val isUsable: Boolean,
    val sharpness: Double,
    val reason: String,
)

/**
 * Handles CameraX frame conversion, burst sharpness scoring, contrast/scale enhancement
 * for small OCR text, and aspect-preserving VLM JPEG encoding.
 */
object FrameProcessor {

    const val FAST_OBJECT_SIZE = 336
    const val SCENE_MAX_SIZE = 448
    const val READ_TEXT_CROP_SIZE = 640
    private const val FAST_JPEG_QUALITY = 82
    private const val JPEG_QUALITY = 90

    fun imageProxyToRotatedBitmap(image: ImageProxy): Bitmap {
        val raw = image.toBitmap()
        val rotation = image.imageInfo.rotationDegrees
        if (rotation == 0) return raw
        val matrix = Matrix().apply { postRotate(rotation.toFloat()) }
        val rotated = Bitmap.createBitmap(raw, 0, 0, raw.width, raw.height, matrix, true)
        if (rotated !== raw) raw.recycle()
        return rotated
    }

    /**
     * Fast (<2 ms) edge-energy sharpness metric on a 128x128 center crop.
     * Used during burst capture to pick the single sharpest frame while the user speaks.
     */
    fun computeSharpnessScore(source: Bitmap): Double {
        val cropW = source.width.coerceAtMost(source.width * 3 / 4)
        val cropH = source.height.coerceAtMost(source.height * 3 / 4)
        val x0 = (source.width - cropW) / 2
        val y0 = (source.height - cropH) / 2
        val center = Bitmap.createBitmap(source, x0, y0, cropW, cropH)
        val thumb = Bitmap.createScaledBitmap(center, 128, 128, false)
        if (center !== source) center.recycle()

        val w = 128
        val pixels = IntArray(w * w)
        thumb.getPixels(pixels, 0, w, 0, 0, w, w)
        thumb.recycle()

        val luma = DoubleArray(w * w) { i ->
            val px = pixels[i]
            0.299 * Color.red(px) + 0.587 * Color.green(px) + 0.114 * Color.blue(px)
        }

        // Mean squared Laplacian response in center ROI
        var sumSq = 0.0
        var count = 0
        for (y in 1 until w - 1) {
            val row = y * w
            for (x in 1 until w - 1) {
                val idx = row + x
                val lap = 4.0 * luma[idx] - luma[idx - 1] - luma[idx + 1] - luma[idx - w] - luma[idx + w]
                sumSq += lap * lap
                count++
            }
        }
        return if (count > 0) sumSq / count else 0.0
    }

    /**
     * Fast (<5 ms) check for dark, overexposed, or covered frames before calling VLM.
     */
    fun checkFrameQuality(source: Bitmap): FrameQuality {
        val thumb = Bitmap.createScaledBitmap(source, 64, 64, false)
        val pixels = IntArray(64 * 64)
        thumb.getPixels(pixels, 0, 64, 0, 0, 64, 64)
        if (thumb !== source) thumb.recycle()

        var sum = 0.0
        var sumSq = 0.0
        for (px in pixels) {
            val luma = 0.299 * Color.red(px) + 0.587 * Color.green(px) + 0.114 * Color.blue(px)
            sum += luma
            sumSq += luma * luma
        }
        val n = pixels.size.toDouble()
        val mean = sum / n
        val std = sqrt((sumSq / n - mean * mean).coerceAtLeast(0.0))
        val sharpness = computeSharpnessScore(source)

        return when {
            mean < 18.0 -> FrameQuality(false, sharpness, "The image is too dark. Please move to better light.")
            mean > 246.0 -> FrameQuality(false, sharpness, "The image is overexposed or blank.")
            std < 10.0 -> FrameQuality(false, sharpness, "The camera appears covered or pointed at a blank surface.")
            else -> FrameQuality(true, sharpness, "ok")
        }
    }

    /**
     * Produces a 2x upscaled high-contrast center crop for reading tiny/faint bottle dates.
     */
    fun createEnhancedOcrCrop(source: Bitmap, cropFraction: Float = 0.65f): Bitmap {
        val cropW = (source.width * cropFraction).roundToInt().coerceIn(240, source.width)
        val cropH = (source.height * cropFraction).roundToInt().coerceIn(240, source.height)
        val x0 = (source.width - cropW) / 2
        val y0 = (source.height - cropH) / 2
        val cropped = Bitmap.createBitmap(source, x0, y0, cropW, cropH)

        // Upscale 2x (capped at 1440 px) so tiny dot-matrix digits have clean strokes for ML Kit
        val scale = if (max(cropW, cropH) < 720) 2.0f else (1440f / max(cropW, cropH)).coerceAtLeast(1.0f)
        val outW = (cropW * scale).roundToInt().coerceAtLeast(1)
        val outH = (cropH * scale).roundToInt().coerceAtLeast(1)
        val upscaled = Bitmap.createScaledBitmap(cropped, outW, outH, true)
        if (cropped !== source) cropped.recycle()

        // Apply high-contrast grayscale stretch
        val enhanced = Bitmap.createBitmap(outW, outH, Bitmap.Config.ARGB_8888)
        val canvas = Canvas(enhanced)
        val contrast = 1.45f
        val translate = (-0.5f * contrast + 0.5f) * 255f
        val cm = ColorMatrix().apply {
            setSaturation(0f)
            postConcat(
                ColorMatrix(
                    floatArrayOf(
                        contrast, 0f, 0f, 0f, translate,
                        0f, contrast, 0f, 0f, translate,
                        0f, 0f, contrast, 0f, translate,
                        0f, 0f, 0f, 1f, 0f,
                    ),
                ),
            )
        }
        val paint = Paint().apply { colorFilter = ColorMatrixColorFilter(cm) }
        canvas.drawBitmap(upscaled, 0f, 0f, paint)
        upscaled.recycle()
        return enhanced
    }

    fun rotateBitmap(source: Bitmap, degrees: Float): Bitmap {
        if (abs(degrees) < 0.1f) return source
        val matrix = Matrix().apply { postRotate(degrees) }
        return Bitmap.createBitmap(source, 0, 0, source.width, source.height, matrix, true)
    }

    fun preprocessToJpeg(
        source: Bitmap,
        mode: FrameMode,
    ): ByteArray {
        val processed = when (mode) {
            FrameMode.READ_TEXT -> centerCropRoi(source, READ_TEXT_CROP_SIZE)
            FrameMode.FAST_OBJECT -> resizePreservingAspect(source, FAST_OBJECT_SIZE)
            FrameMode.SCENE -> resizePreservingAspect(source, SCENE_MAX_SIZE)
        }
        val quality = if (mode == FrameMode.FAST_OBJECT) FAST_JPEG_QUALITY else JPEG_QUALITY

        return ByteArrayOutputStream().use { out ->
            processed.compress(Bitmap.CompressFormat.JPEG, quality, out)
            if (processed !== source) processed.recycle()
            out.toByteArray()
        }
    }

    private fun resizePreservingAspect(source: Bitmap, maxDimension: Int): Bitmap {
        val longest = max(source.width, source.height)
        if (longest <= maxDimension) return source
        val scale = maxDimension.toFloat() / longest.toFloat()
        val newW = (source.width * scale).roundToInt().coerceAtLeast(1)
        val newH = (source.height * scale).roundToInt().coerceAtLeast(1)
        return Bitmap.createScaledBitmap(source, newW, newH, true)
    }

    private fun centerCropRoi(source: Bitmap, cropSize: Int): Bitmap {
        if (source.width <= cropSize && source.height <= cropSize) {
            return source
        }
        val cropW = source.width.coerceAtMost(cropSize)
        val cropH = source.height.coerceAtMost(cropSize)
        val xStart = (source.width - cropW) / 2
        val yStart = (source.height - cropH) / 2
        return Bitmap.createBitmap(source, xStart, yStart, cropW, cropH)
    }
}
