package com.accessibility.visualassistant.vision

import android.content.Context
import android.hardware.camera2.CameraCharacteristics
import android.hardware.camera2.CameraManager
import android.os.Build
import androidx.annotation.OptIn
import androidx.camera.camera2.interop.Camera2CameraInfo
import androidx.camera.camera2.interop.ExperimentalCamera2Interop
import androidx.camera.core.Camera
import androidx.camera.core.CameraSelector
import androidx.camera.core.ImageAnalysis
import androidx.camera.core.ImageCapture
import androidx.camera.core.Preview
import androidx.camera.extensions.ExtensionMode
import androidx.camera.extensions.ExtensionsManager
import androidx.camera.lifecycle.ProcessCameraProvider
import androidx.lifecycle.LifecycleOwner
import java.util.Locale
import kotlin.math.atan

enum class AssistantMode {
    READ,
    NAVIGATE,
}

data class BoundCameraResult(
    val camera: Camera,
    val lensLabel: String,
    val isWideActive: Boolean,
    val hasImageAnalysis: Boolean = false,
    val hasImageCapture: Boolean = true,
)

/**
 * Selects the optimal back lens and 4:3 full-sensor area per mode:
 * - READ: Main 1x autofocus camera (with optional CameraX ExtensionMode.AUTO AI clarity).
 * - NAVIGATE: Targets 0.6x ultrawide via Camera2 CONTROL_ZOOM_RATIO_RANGE first, then
 *   scans CameraManager.cameraIdList + physicalCameraIds for the widest horizontal FOV lens.
 */
object WideCameraSelector {

    private const val TARGET_WIDE_ZOOM = 0.6f

    @Volatile
    private var cachedWideCameraId: String? = null
    @Volatile
    private var cachedPhysicalLookupDone: Boolean = false

    @OptIn(ExperimentalCamera2Interop::class)
    fun bindForMode(
        context: Context,
        lifecycleOwner: LifecycleOwner,
        provider: ProcessCameraProvider,
        extensionsManager: ExtensionsManager?,
        preview: Preview,
        capture: ImageCapture,
        mode: AssistantMode,
        imageAnalysis: ImageAnalysis? = null,
    ): BoundCameraResult {
        val baseBack = CameraSelector.DEFAULT_BACK_CAMERA

        if (mode == AssistantMode.READ) {
            var extLabel = "Main 1x"
            val readSelector = try {
                if (extensionsManager != null &&
                    extensionsManager.isExtensionAvailable(baseBack, ExtensionMode.AUTO)
                ) {
                    extLabel = "Main 1x (AI-ISP)"
                    extensionsManager.getExtensionEnabledCameraSelector(baseBack, ExtensionMode.AUTO)
                } else {
                    baseBack
                }
            } catch (_: Throwable) {
                baseBack
            }

            val (cam, hasAnalysis, hasCapture) = bindUseCases(
                provider = provider,
                lifecycleOwner = lifecycleOwner,
                selector = readSelector,
                preview = preview,
                capture = capture,
                imageAnalysis = imageAnalysis,
            )
            runCatching { cam.cameraControl.setZoomRatio(1.0f) }
            return BoundCameraResult(
                camera = cam,
                lensLabel = extLabel,
                isWideActive = false,
                hasImageAnalysis = hasAnalysis,
                hasImageCapture = hasCapture,
            )
        }

        // NAVIGATE mode: use cached physical ultrawide directly if already resolved on earlier bind
        if (cachedPhysicalLookupDone && cachedWideCameraId != null) {
            val wideSelector = CameraSelector.Builder()
                .addCameraFilter { infos ->
                    infos.filter { info ->
                        runCatching { Camera2CameraInfo.from(info).cameraId == cachedWideCameraId }
                            .getOrDefault(false)
                    }
                }
                .build()
            runCatching {
                val (wideCam, wideHasAnalysis, wideHasCapture) = bindUseCases(
                    provider = provider,
                    lifecycleOwner = lifecycleOwner,
                    selector = wideSelector,
                    preview = preview,
                    capture = capture,
                    imageAnalysis = imageAnalysis,
                )
                return BoundCameraResult(
                    camera = wideCam,
                    lensLabel = "Wide 0.6x (Phys)",
                    isWideActive = true,
                    hasImageAnalysis = wideHasAnalysis,
                    hasImageCapture = wideHasCapture,
                )
            }
        }

        // 1) Check Camera2 CONTROL_ZOOM_RATIO_RANGE synchronously (and zoomState) for <= 0.6x
        val (logicalCam, logicalHasAnalysis, logicalHasCapture) = bindUseCases(
            provider = provider,
            lifecycleOwner = lifecycleOwner,
            selector = baseBack,
            preview = preview,
            capture = capture,
            imageAnalysis = imageAnalysis,
        )
        val c2Info = runCatching { Camera2CameraInfo.from(logicalCam.cameraInfo) }.getOrNull()
        val hwMinZoom = if (Build.VERSION.SDK_INT >= Build.VERSION_CODES.R) {
            c2Info?.getCameraCharacteristic(CameraCharacteristics.CONTROL_ZOOM_RATIO_RANGE)?.lower
        } else {
            null
        }
        val stateMinZoom = logicalCam.cameraInfo.zoomState.value?.minZoomRatio
        val effectiveMinZoom = listOfNotNull(hwMinZoom, stateMinZoom).minOrNull() ?: 1.0f

        if (effectiveMinZoom < 0.95f) {
            val targetZoom = maxOf(TARGET_WIDE_ZOOM, effectiveMinZoom)
            logicalCam.cameraControl.setZoomRatio(targetZoom)
            val label = String.format(Locale.US, "Wide %.1fx", targetZoom)
            return BoundCameraResult(
                camera = logicalCam,
                lensLabel = label,
                isWideActive = true,
                hasImageAnalysis = logicalHasAnalysis,
                hasImageCapture = logicalHasCapture,
            )
        }

        // 2) Scan cameraIdList AND physicalCameraIds for the widest-FOV back camera
        val wideId = findWidestBackCameraId(context)
        cachedWideCameraId = if (wideId != null && wideId != c2Info?.cameraId) wideId else null
        cachedPhysicalLookupDone = true
        val logicalId = c2Info?.cameraId
        if (wideId != null && wideId != logicalId) {
            val wideSelector = CameraSelector.Builder()
                .addCameraFilter { infos ->
                    infos.filter { info ->
                        runCatching { Camera2CameraInfo.from(info).cameraId == wideId }.getOrDefault(false)
                    }
                }
                .build()
            try {
                val (wideCam, wideHasAnalysis, wideHasCapture) = bindUseCases(
                    provider = provider,
                    lifecycleOwner = lifecycleOwner,
                    selector = wideSelector,
                    preview = preview,
                    capture = capture,
                    imageAnalysis = imageAnalysis,
                )
                return BoundCameraResult(
                    camera = wideCam,
                    lensLabel = "Wide 0.6x (Phys)",
                    isWideActive = true,
                    hasImageAnalysis = wideHasAnalysis,
                    hasImageCapture = wideHasCapture,
                )
            } catch (_: Throwable) {
                val (fallbackCam, fallbackHasAnalysis, fallbackHasCapture) = bindUseCases(
                    provider = provider,
                    lifecycleOwner = lifecycleOwner,
                    selector = baseBack,
                    preview = preview,
                    capture = capture,
                    imageAnalysis = imageAnalysis,
                )
                return BoundCameraResult(
                    camera = fallbackCam,
                    lensLabel = "Main 1x (Wide locked)",
                    isWideActive = false,
                    hasImageAnalysis = fallbackHasAnalysis,
                    hasImageCapture = fallbackHasCapture,
                )
            }
        }

        return BoundCameraResult(
            camera = logicalCam,
            lensLabel = "Main 1x",
            isWideActive = false,
            hasImageAnalysis = logicalHasAnalysis,
            hasImageCapture = logicalHasCapture,
        )
    }

    /**
     * Binds Preview + ImageCapture (+ optional ImageAnalysis). On Camera2 LIMITED HAL devices that
     * disallow 3 simultaneous output streams, falls back to Preview + ImageAnalysis so Walk Guard
     * streaming still works, then Preview + ImageCapture as a last resort.
     */
    private fun bindUseCases(
        provider: ProcessCameraProvider,
        lifecycleOwner: LifecycleOwner,
        selector: CameraSelector,
        preview: Preview,
        capture: ImageCapture,
        imageAnalysis: ImageAnalysis?,
    ): Triple<Camera, Boolean, Boolean> {
        if (imageAnalysis == null) {
            provider.unbindAll()
            val cam = provider.bindToLifecycle(lifecycleOwner, selector, preview, capture)
            return Triple(cam, false, true)
        }

        try {
            provider.unbindAll()
            val cam = provider.bindToLifecycle(lifecycleOwner, selector, preview, capture, imageAnalysis)
            return Triple(cam, true, true)
        } catch (_: IllegalArgumentException) {
            return try {
                provider.unbindAll()
                val cam = provider.bindToLifecycle(lifecycleOwner, selector, preview, imageAnalysis)
                Triple(cam, true, false)
            } catch (_: Throwable) {
                provider.unbindAll()
                val cam = provider.bindToLifecycle(lifecycleOwner, selector, preview, capture)
                Triple(cam, false, true)
            }
        }
    }

    private fun findWidestBackCameraId(context: Context): String? {
        return runCatching {
            val cm = context.getSystemService(Context.CAMERA_SERVICE) as CameraManager
            val candidateIds = linkedSetOf<String>()
            for (id in cm.cameraIdList) {
                candidateIds.add(id)
                if (Build.VERSION.SDK_INT >= Build.VERSION_CODES.P) {
                    runCatching {
                        cm.getCameraCharacteristics(id).physicalCameraIds.forEach { candidateIds.add(it) }
                    }
                }
            }

            var widestId: String? = null
            var maxFov = 0.0
            for (id in candidateIds) {
                val chars = runCatching { cm.getCameraCharacteristics(id) }.getOrNull() ?: continue
                val facing = chars.get(CameraCharacteristics.LENS_FACING)
                if (facing != CameraCharacteristics.LENS_FACING_BACK) continue

                val focals = chars.get(CameraCharacteristics.LENS_INFO_AVAILABLE_FOCAL_LENGTHS)
                val sensor = chars.get(CameraCharacteristics.SENSOR_INFO_PHYSICAL_SIZE)
                if (focals == null || focals.isEmpty() || sensor == null || sensor.width <= 0f) continue

                val minFocal = focals.minOrNull() ?: continue
                val fovRad = 2.0 * atan((sensor.width / (2.0 * minFocal)))
                if (fovRad > maxFov) {
                    maxFov = fovRad
                    widestId = id
                }
            }
            widestId
        }.getOrNull()
    }
}
