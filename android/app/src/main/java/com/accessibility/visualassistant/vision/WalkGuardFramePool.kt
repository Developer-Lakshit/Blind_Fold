package com.accessibility.visualassistant.vision

import android.graphics.Bitmap
import android.graphics.Canvas
import android.graphics.Matrix
import android.graphics.Paint
import androidx.camera.core.ImageProxy
import kotlin.math.max
import kotlin.math.roundToInt

data class PreparedWalkGuardFrames(
    val objectBitmap: Bitmap,
    val depthBitmap256: Bitmap,
)

/**
 * Reusable zero-steady-state-allocation frame converter for Walk Guard.
 *
 * Converts a CameraX RGBA_8888 [ImageProxy] directly into two disjoint pre-allocated bitmaps
 * (upright <=448 px for EfficientDet-Lite2 and 256x256 for MiDaS depth), avoiding per-frame
 * heap allocations and GC stalls during continuous real-time inference.
 */
class WalkGuardFramePool {

    private var rawBitmap: Bitmap? = null
    private var objectBitmap: Bitmap? = null
    private var depthBitmap256: Bitmap? = null

    private val matrixObj = Matrix()
    private val matrixDepth = Matrix()
    private val paint = Paint(Paint.FILTER_BITMAP_FLAG)

    /**
     * Populates and returns the reused [objectBitmap] and [depthBitmap256].
     * Caller MUST ensure no previous frame task is still reading either bitmap before calling.
     */
    @Synchronized
    fun prepare(image: ImageProxy): PreparedWalkGuardFrames {
        val w = image.width
        val h = image.height
        val rotation = image.imageInfo.rotationDegrees

        val src = extractRawBitmap(image, w, h)

        val rotW = if (rotation % 180 != 0) h else w
        val rotH = if (rotation % 180 != 0) w else h
        val longest = max(rotW, rotH).coerceAtLeast(1)
        val scale = if (longest > OBJ_MAX_DIM) OBJ_MAX_DIM.toFloat() / longest.toFloat() else 1f
        val objW = (rotW * scale).roundToInt().coerceAtLeast(1)
        val objH = (rotH * scale).roundToInt().coerceAtLeast(1)

        val objDst = ensureBitmap(objectBitmap, objW, objH).also { objectBitmap = it }
        val depthDst = ensureBitmap(depthBitmap256, DEPTH_SIZE, DEPTH_SIZE).also { depthBitmap256 = it }

        drawTransformed(src, objDst, rotation, matrixObj)
        drawTransformed(src, depthDst, rotation, matrixDepth)

        if (src !== rawBitmap) {
            src.recycle()
        }

        return PreparedWalkGuardFrames(
            objectBitmap = objDst,
            depthBitmap256 = depthDst,
        )
    }

    @Synchronized
    fun release() {
        rawBitmap?.recycle()
        objectBitmap?.recycle()
        depthBitmap256?.recycle()
        rawBitmap = null
        objectBitmap = null
        depthBitmap256 = null
    }

    private fun extractRawBitmap(image: ImageProxy, width: Int, height: Int): Bitmap {
        val planes = image.planes
        if (planes.isNotEmpty()) {
            val plane = planes[0]
            if (plane.pixelStride == 4 && plane.rowStride == width * 4) {
                val dst = ensureBitmap(rawBitmap, width, height).also { rawBitmap = it }
                val buf = plane.buffer
                buf.rewind()
                dst.copyPixelsFromBuffer(buf)
                return dst
            }
        }
        // Fallback for padded OEM strides
        return image.toBitmap()
    }

    private fun ensureBitmap(existing: Bitmap?, width: Int, height: Int): Bitmap {
        if (existing != null && !existing.isRecycled && existing.width == width && existing.height == height) {
            return existing
        }
        existing?.recycle()
        return Bitmap.createBitmap(width, height, Bitmap.Config.ARGB_8888)
    }

    private fun drawTransformed(
        src: Bitmap,
        dst: Bitmap,
        rotationDegrees: Int,
        matrix: Matrix,
    ) {
        matrix.reset()
        matrix.postTranslate(-src.width * 0.5f, -src.height * 0.5f)
        if (rotationDegrees != 0) {
            matrix.postRotate(rotationDegrees.toFloat())
        }
        val rotW = if (rotationDegrees % 180 != 0) src.height.toFloat() else src.width.toFloat()
        val rotH = if (rotationDegrees % 180 != 0) src.width.toFloat() else src.height.toFloat()
        matrix.postScale(dst.width / rotW, dst.height / rotH)
        matrix.postTranslate(dst.width * 0.5f, dst.height * 0.5f)

        val canvas = Canvas(dst)
        canvas.drawBitmap(src, matrix, paint)
    }

    companion object {
        private const val OBJ_MAX_DIM = 448
        private const val DEPTH_SIZE = 256
    }
}
