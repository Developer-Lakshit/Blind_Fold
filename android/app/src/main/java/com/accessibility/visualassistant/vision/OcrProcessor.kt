package com.accessibility.visualassistant.vision

import android.graphics.Bitmap
import android.graphics.Rect
import com.accessibility.visualassistant.routing.TextSubIntent
import com.google.mlkit.vision.common.InputImage
import com.google.mlkit.vision.text.Text
import com.google.mlkit.vision.text.TextRecognition
import com.google.mlkit.vision.text.latin.TextRecognizerOptions
import kotlinx.coroutines.tasks.await
import java.io.ByteArrayOutputStream
import java.util.Locale
import kotlin.math.abs
import kotlin.math.max
import kotlin.math.min
import kotlin.math.roundToInt

data class SpatialDateSummary(
    val expDate: String?,
    val mfgDate: String?,
    val allDates: List<String>,
    val summaryForLlm: String = "",
)

data class OcrResult(
    val fullText: String,
    val sizeTaggedHints: String,
    val labelZoomJpeg: ByteArray?,
    val hasUsableText: Boolean,
    val dateSummary: SpatialDateSummary = SpatialDateSummary(null, null, emptyList()),
)

private data class OcrLineBox(
    val text: String,
    val cx: Float,
    val cy: Float,
    val height: Float,
    val rect: Rect,
)

private data class ParsedDateCandidate(
    val normalizedText: String,
    val sortKey: Int,
    val explicitRole: String?,
    val rawLine: String,
)

/**
 * Multi-pass ML Kit OCR combining VisionAssist's anchor-based LabelZoom ROI & fuzzy stamp parser:
 * 1. Scans full frame and locates anchor boxes (EXP/MFG/BATCH/MRP + edit-distance-1 fuzzy match).
 * 2. Crops & upscales the stamp ROI (with 1.4x right-side padding for two-column dates) + runs focused OCR.
 * 3. Parses ISO, DMY, MMM YYYY, MM/YYYY, dot-matrix JAN.2025 / OEC.2025, and pairs MFG vs EXP.
 */
class OcrProcessor {

    private val recognizer = TextRecognition.getClient(TextRecognizerOptions.DEFAULT_OPTIONS)

    private val priceRegex = Regex("""(?i)(?:mrp|rs\.?|inr|₹|\$|€|£)\s*[0-9]+(?:[.,][0-9]{1,2})?""")
    private val choiceRegex = Regex("""(?i)\bis\s+(?:this|it)\s+(?:a\s+|an\s+)?([a-z]{3,20})\s+or\s+(?:a\s+|an\s+)?([a-z]{3,20})\b""")

    private val dateAnchorRegex = Regex(
        """(\b(EXP|EXPIRY|EXPIRE|MFG|MFD|PKD|PACKED|BATCH|LOT|DOM)\b|BEST\s*BEF|USE\s*BY|B\.?\s*NO|\b(JAN|FEB|MAR|APR|MAY|JUN|JUL|AUG|SEP|SEPT|OCT|NOV|DEC|0EC|OEC)[.\s/-]*(20[1-4]\d|[1-4]\d)\b|(?<!\d)(0?[1-9]|1[0-2])\s*[/.-]\s*(20[1-4]\d|[1-4]\d)(?!\d))""",
        RegexOption.IGNORE_CASE,
    )
    private val priceAnchorRegex = Regex(
        """(\b(M\.?R\.?P|PRICE|RS\.?|INR|USD|EUR|TAX|TAXES|INCL)\b|[₹$€£]\s*\d)""",
        RegexOption.IGNORE_CASE,
    )
    private val fuzzyKeywords = listOf("EXPIRY", "BATCH", "PACKED", "BEFORE", "PRICE", "TAXES")

    suspend fun recognize(bitmap: Bitmap, subIntent: TextSubIntent = TextSubIntent.READ_VERBATIM): OcrResult {
        val pass1 = runMlKit(bitmap)
        val pass1Lines = extractLines(pass1)

        // Locate date/batch/MRP stamp anchors & crop tightly around them (with right padding for date column)
        val anchors = findLabelAnchorBoxes(pass1Lines)
        var labelZoomJpeg: ByteArray? = null
        var zoomLines: List<OcrLineBox> = emptyList()

        if (anchors.isNotEmpty()) {
            val roi = buildLabelAnchorRoi(bitmap.width, bitmap.height, anchors)
            if (roi != null) {
                val rawPatch = Bitmap.createBitmap(bitmap, roi.left, roi.top, roi.width(), roi.height())
                try {
                    // Encode crisp 640px zoomed stamp crop (~2x faster Gemma vision prefill than 896px)
                    labelZoomJpeg = encodeBitmapJpeg(rawPatch, maxEdgePx = 640)
                    // Run contrast-enhanced OCR on zoomed patch
                    val enhancedPatch = FrameProcessor.createEnhancedOcrCrop(rawPatch, cropFraction = 1.0f)
                    try {
                        val zoomRes = runMlKit(enhancedPatch)
                        zoomLines = extractLines(zoomRes)
                    } finally {
                        enhancedPatch.recycle()
                    }
                } finally {
                    rawPatch.recycle()
                }
            }
        } else if (subIntent == TextSubIntent.EXPIRY_DATE || pass1Lines.size < 2) {
            // Fallback center-enhanced OCR if Pass 1 missed anchors on faint/tiny text
            val enhanced = FrameProcessor.createEnhancedOcrCrop(bitmap)
            try {
                zoomLines = extractLines(runMlKit(enhanced))
                if (zoomLines.isEmpty() && subIntent == TextSubIntent.EXPIRY_DATE) {
                    for (angle in floatArrayOf(90f, 270f)) {
                        val rotated = FrameProcessor.rotateBitmap(enhanced, angle)
                        try {
                            val rotLines = extractLines(runMlKit(rotated))
                            if (rotLines.isNotEmpty()) {
                                zoomLines = rotLines
                                break
                            }
                        } finally {
                            if (rotated !== enhanced) rotated.recycle()
                        }
                    }
                }
            } finally {
                enhanced.recycle()
            }
        }

        val allLines = (zoomLines + pass1Lines)
        val dateSummary = analyzeStampDatesAndNumbers(allLines)
        val sizeTagged = buildSizeTaggedOcrHints(pass1Lines)
        val zoomPlain = buildPlainOcrHints(zoomLines, maxChars = 700)

        val combined = buildString {
            if (dateSummary.summaryForLlm.isNotBlank()) append(dateSummary.summaryForLlm)
            if (zoomPlain.isNotBlank()) {
                if (isNotEmpty()) append("\n\n")
                append("Zoomed label/stamp OCR:\n").append(zoomPlain)
            }
            if (sizeTagged.isNotBlank()) {
                if (isNotEmpty()) append("\n\n")
                append("Overall item OCR (tagged by size):\n").append(sizeTagged.take(500))
            }
        }.trim()

        val hasWord = Regex("""[A-Za-z]{2,}""").containsMatchIn(combined)
        val digitCount = combined.count { it.isDigit() }
        return OcrResult(
            fullText = combined,
            sizeTaggedHints = sizeTagged,
            labelZoomJpeg = labelZoomJpeg,
            hasUsableText = hasWord || digitCount >= 3 || dateSummary.allDates.isNotEmpty(),
            dateSummary = dateSummary,
        )
    }

    private suspend fun runMlKit(bitmap: Bitmap): Text {
        val image = InputImage.fromBitmap(bitmap, 0)
        return recognizer.process(image).await()
    }

    private fun extractLines(visionText: Text): List<OcrLineBox> {
        val out = mutableListOf<OcrLineBox>()
        for (block in visionText.textBlocks) {
            for (line in block.lines) {
                val box = line.boundingBox ?: continue
                val txt = line.text.trim()
                if (txt.isEmpty()) continue
                out.add(
                    OcrLineBox(
                        text = txt,
                        cx = box.exactCenterX(),
                        cy = box.exactCenterY(),
                        height = box.height().toFloat().coerceAtLeast(12f),
                        rect = box,
                    ),
                )
            }
        }
        return out.sortedBy { it.cy }
    }

    private fun encodeBitmapJpeg(source: Bitmap, maxEdgePx: Int): ByteArray {
        val longest = max(source.width, source.height)
        val scaled = if (longest > maxEdgePx) {
            val ratio = maxEdgePx.toFloat() / longest.toFloat()
            Bitmap.createScaledBitmap(
                source,
                (source.width * ratio).roundToInt().coerceAtLeast(1),
                (source.height * ratio).roundToInt().coerceAtLeast(1),
                true,
            )
        } else {
            source
        }
        return ByteArrayOutputStream().use { out ->
            scaled.compress(Bitmap.CompressFormat.JPEG, 92, out)
            if (scaled !== source) scaled.recycle()
            out.toByteArray()
        }
    }

    private fun findLabelAnchorBoxes(lines: List<OcrLineBox>): List<Rect> {
        val tier1 = mutableListOf<Rect>()
        val tier2 = mutableListOf<Rect>()
        for (line in lines) {
            val t = line.text
            val fuzzyHit = t.uppercase(Locale.US).split(Regex("[^A-Z]+")).any { tok ->
                tok.length >= 5 && fuzzyKeywords.any { kw -> isWithinEditDistance1(tok, kw) }
            }
            when {
                dateAnchorRegex.containsMatchIn(t) || fuzzyHit -> tier1.add(line.rect)
                priceAnchorRegex.containsMatchIn(t) -> tier2.add(line.rect)
            }
        }
        return if (tier1.isNotEmpty()) (tier1 + tier2).distinct() else tier2.distinct()
    }

    private fun isWithinEditDistance1(a: String, b: String): Boolean {
        val lenDiff = abs(a.length - b.length)
        if (lenDiff > 1) return false
        if (lenDiff == 0) {
            var diff = 0
            for (i in a.indices) if (a[i] != b[i] && ++diff > 1) return false
            return true
        }
        val shorter = if (a.length < b.length) a else b
        val longer = if (a.length < b.length) b else a
        var i = 0
        var j = 0
        var edits = 0
        while (i < shorter.length && j < longer.length) {
            if (shorter[i] == longer[j]) {
                i++; j++
            } else {
                if (++edits > 1) return false
                j++
            }
        }
        return true
    }

    private fun buildLabelAnchorRoi(imgW: Int, imgH: Int, anchors: List<Rect>): Rect? {
        if (anchors.isEmpty()) return null
        var l = imgW; var t = imgH; var r = 0; var b = 0
        for (box in anchors) {
            l = min(l, box.left); t = min(t, box.top)
            r = max(r, box.right); b = max(b, box.bottom)
        }
        val uw = r - l
        val uh = b - t
        val padLeft = max((uw * 0.65f).roundToInt(), (imgW * 0.10f).roundToInt())
        val padRight = max((uw * 1.40f).roundToInt(), (imgW * 0.20f).roundToInt())
        val padTop = max((uh * 1.10f).roundToInt(), (imgH * 0.12f).roundToInt())
        val padBottom = max((uh * 1.35f).roundToInt(), (imgH * 0.16f).roundToInt())

        var cropL = (l - padLeft).coerceIn(0, imgW - 1)
        var cropT = (t - padTop).coerceIn(0, imgH - 1)
        var cropR = (r + padRight).coerceIn(cropL + 1, imgW)
        var cropB = (b + padBottom).coerceIn(cropT + 1, imgH)

        val minW = (imgW * 0.38f).roundToInt()
        val minH = (imgH * 0.32f).roundToInt()
        if (cropR - cropL < minW) {
            val cx = (cropL + cropR) / 2
            cropL = (cx - minW / 2).coerceIn(0, max(0, imgW - minW))
            cropR = min(imgW, cropL + minW)
        }
        if (cropB - cropT < minH) {
            val cy = (cropT + cropB) / 2
            cropT = (cy - minH / 2).coerceIn(0, max(0, imgH - minH))
            cropB = min(imgH, cropT + minH)
        }
        return Rect(cropL, cropT, cropR, cropB)
    }

    /**
     * General date parser supporting international & Indian packaging formats:
     * YYYY-MM-DD, DD/MM/YYYY, MM/YYYY, MM/YY, (DD) MMM YYYY, JAN.2025, OEC.2025, etc.
     * Separates MFG vs EXP via row-aligned labels and chronological order.
     */
    private fun analyzeStampDatesAndNumbers(lines: List<OcrLineBox>): SpatialDateSummary {
        val monthMap = mapOf(
            "JAN" to 1, "JANUARY" to 1, "FEB" to 2, "FEBRUARY" to 2, "MAR" to 3, "MARCH" to 3,
            "APR" to 4, "APRIL" to 4, "MAY" to 5, "JUN" to 6, "JUNE" to 6,
            "JUL" to 7, "JULY" to 7, "AUG" to 8, "AUGUST" to 8,
            "SEP" to 9, "SEPT" to 9, "SEPTEMBER" to 9, "OCT" to 10, "OCTOBER" to 10,
            "NOV" to 11, "NOVEMBER" to 11, "DEC" to 12, "DECEMBER" to 12,
        )
        val monthNames = listOf("", "JAN", "FEB", "MAR", "APR", "MAY", "JUN", "JUL", "AUG", "SEP", "OCT", "NOV", "DEC")
        val monthPattern =
            "JANUARY|FEBRUARY|MARCH|APRIL|JUNE|JULY|AUGUST|SEPTEMBER|OCTOBER|NOVEMBER|DECEMBER|SEPT|JAN|FEB|MAR|APR|MAY|JUN|JUL|AUG|SEP|OCT|NOV|DEC"

        val isoRegex = Regex("""(?<!\d)(20[1-4]\d)[/.-](0?[1-9]|1[0-2])[/.-](0?[1-9]|[12]\d|3[01])(?!\d)""")
        val dmyRegex = Regex("""(?<!\d)(0?[1-9]|[12]\d|3[01])[/.-](0?[1-9]|1[0-2])[/.-](20[1-4]\d|[1-4]\d)(?!\d)""")
        val fullYearMonthRegex = Regex(
            """(?:(?<!\d)(0?[1-9]|[12]\d|3[01])[\s./-]+)?($monthPattern)[.\s/,-]*(20[1-4]\d)(?!\d)""",
            RegexOption.IGNORE_CASE,
        )
        val shortYearMonthRegex = Regex(
            """(?:(?<!\d)(0?[1-9]|[12]\d|3[01])[\s./-]+)?($monthPattern)[.\s/,-]+([1-4]\d)(?!\d)""",
            RegexOption.IGNORE_CASE,
        )
        val numericMyRegex = Regex("""(?<!\d)(0[1-9]|1[0-2])\s*[/.-]\s*(20[1-4]\d|[1-4]\d)(?!\d)""")

        val expRoleRegex = Regex("""(EXP|EXPIRE|EXPIRY|USE\s*BY|BEST\s*BEF|BB\b)""", RegexOption.IGNORE_CASE)
        val mfgRoleRegex = Regex("""(MFG|MFD|DOM\b|PKD|PACKED|MANUF)""", RegexOption.IGNORE_CASE)

        val candidates = mutableListOf<ParsedDateCandidate>()

        fun detectRole(line: OcrLineBox, matchStart: Int, upperLine: String, prevUpper: String): String? {
            val localBefore = upperLine.substring(max(0, matchStart - 18), matchStart)
            if (expRoleRegex.containsMatchIn(localBefore)) return "EXP"
            if (mfgRoleRegex.containsMatchIn(localBefore)) return "MFG"
            // Check spatially same-row left label
            val sameRowLeft = lines.filter {
                abs(it.cy - line.cy) <= line.height * 1.4f && it.cx < line.cx
            }.joinToString(" ") { it.text.uppercase(Locale.US) }
            if (expRoleRegex.containsMatchIn(sameRowLeft) && !mfgRoleRegex.containsMatchIn(sameRowLeft)) return "EXP"
            if (mfgRoleRegex.containsMatchIn(sameRowLeft) && !expRoleRegex.containsMatchIn(sameRowLeft)) return "MFG"
            if (expRoleRegex.containsMatchIn(prevUpper) && !mfgRoleRegex.containsMatchIn(prevUpper)) return "EXP"
            if (mfgRoleRegex.containsMatchIn(prevUpper) && !expRoleRegex.containsMatchIn(prevUpper)) return "MFG"
            return null
        }

        fun record(y: Int, mo: Int, d: Int, role: String?, rawLine: String) {
            if (mo !in 1..12 || y !in 2015..2040) return
            val safeD = if (d in 1..31) d else 0
            val key = y * 10000 + mo * 100 + safeD
            val norm = if (safeD > 0) "$safeD ${monthNames[mo]} $y" else "${monthNames[mo]} $y"
            val idx = candidates.indexOfFirst { it.sortKey / 100 == key / 100 }
            if (idx == -1) {
                candidates.add(ParsedDateCandidate(norm, key, role, rawLine))
            } else {
                val ex = candidates[idx]
                candidates[idx] = ex.copy(
                    explicitRole = ex.explicitRole ?: role,
                    normalizedText = if (safeD > 0 && ex.sortKey % 100 == 0) norm else ex.normalizedText,
                    sortKey = if (safeD > 0 && ex.sortKey % 100 == 0) key else ex.sortKey,
                )
            }
        }

        fun maskRange(chars: CharArray, range: IntRange) {
            for (k in range) chars[k] = ' '
        }

        for (i in lines.indices) {
            val raw = lines[i].text.trim()
            val upper = raw.uppercase(Locale.US)
                .replace(Regex("(?<=[A-Z])0(?=[A-Z])"), "O")
                .replace(Regex("\\b0(?=CT)"), "O")
                .replace(Regex("\\b[0O]EC\\b"), "DEC")
            val prevUpper = if (i > 0) lines[i - 1].text.uppercase(Locale.US) else ""
            val masked = upper.toCharArray()

            for (m in isoRegex.findAll(upper)) {
                record(m.groupValues[1].toInt(), m.groupValues[2].toInt(), m.groupValues[3].toInt(), detectRole(lines[i], m.range.first, upper, prevUpper), raw)
                maskRange(masked, m.range)
            }
            val afterIso = String(masked)
            for (m in dmyRegex.findAll(afterIso)) {
                val yTok = m.groupValues[3]
                val y = if (yTok.length == 2) 2000 + yTok.toInt() else yTok.toInt()
                record(y, m.groupValues[2].toInt(), m.groupValues[1].toInt(), detectRole(lines[i], m.range.first, upper, prevUpper), raw)
                maskRange(masked, m.range)
            }
            val afterDmy = String(masked)
            for (m in fullYearMonthRegex.findAll(afterDmy)) {
                val d = m.groupValues[1].toIntOrNull() ?: 0
                val mo = monthMap[m.groupValues[2].uppercase(Locale.US)] ?: continue
                val y = m.groupValues[3].toIntOrNull() ?: continue
                record(y, mo, d, detectRole(lines[i], m.range.first, upper, prevUpper), raw)
                maskRange(masked, m.range)
            }
            val afterFullMonth = String(masked)
            for (m in shortYearMonthRegex.findAll(afterFullMonth)) {
                val d = m.groupValues[1].toIntOrNull() ?: 0
                val mo = monthMap[m.groupValues[2].uppercase(Locale.US)] ?: continue
                val yy = m.groupValues[3].toIntOrNull() ?: continue
                if (yy in 15..40) {
                    record(2000 + yy, mo, d, detectRole(lines[i], m.range.first, upper, prevUpper), raw)
                    maskRange(masked, m.range)
                }
            }
            val afterShortMonth = String(masked)
            for (m in numericMyRegex.findAll(afterShortMonth)) {
                val mo = m.groupValues[1].toIntOrNull() ?: continue
                val yTok = m.groupValues[2]
                val y = if (yTok.length == 2) 2000 + yTok.toInt() else yTok.toInt()
                record(y, mo, 0, detectRole(lines[i], m.range.first, upper, prevUpper), raw)
            }
        }

        if (candidates.isEmpty()) return SpatialDateSummary(null, null, emptyList(), "")

        val sorted = candidates.sortedBy { it.sortKey }
        val allDates = sorted.map { it.normalizedText }.distinct()
        val sb = StringBuilder("Verified date extraction from OCR (cross-check with the photo):\n")

        var mfgText: String? = null
        var expText: String? = null
        if (sorted.size >= 2) {
            val explicitMfg = sorted.firstOrNull { it.explicitRole == "MFG" }
            val explicitExp = sorted.lastOrNull { it.explicitRole == "EXP" }
            val mfg = explicitMfg ?: sorted.first()
            val exp = if (explicitExp != null && explicitExp.sortKey >= mfg.sortKey) explicitExp else sorted.last()
            mfgText = mfg.normalizedText
            expText = exp.normalizedText
            sb.append("- Manufacturing / Packed Date (MFG): $mfgText (from \"${mfg.rawLine}\")\n")
            sb.append("- Expiry / Best Before Date (EXP): $expText (from \"${exp.rawLine}\")")
        } else {
            val only = sorted.first()
            when (only.explicitRole) {
                "EXP" -> {
                    expText = only.normalizedText
                    sb.append("- Expiry / Best Before Date (EXP): $expText (from \"${only.rawLine}\")")
                }
                "MFG" -> {
                    mfgText = only.normalizedText
                    sb.append("- Manufacturing / Packed Date (MFG) only: $mfgText (from \"${only.rawLine}\"). Expiry date was NOT parsed separately.")
                }
                else -> sb.append("- Single unlabeled date found: ${only.normalizedText} (from \"${only.rawLine}\"). Verify against the photo whether it is MFG or EXP.")
            }
        }
        return SpatialDateSummary(expDate = expText, mfgDate = mfgText, allDates = allDates, summaryForLlm = sb.toString())
    }

    private fun buildSizeTaggedOcrHints(lines: List<OcrLineBox>): String {
        val filtered = lines.filter { it.text.length >= 3 || it.text.any(Char::isDigit) }
        if (filtered.isEmpty()) return ""
        val maxH = filtered.maxOf { it.height }
        val seen = LinkedHashSet<String>()
        val sb = StringBuilder()
        for (line in filtered) {
            if (!seen.add(line.text.lowercase(Locale.US))) continue
            val rel = line.height / maxH
            val tag = when {
                rel >= 0.60f -> "[BIG]"
                rel >= 0.30f -> "[MED]"
                else -> "[SMALL]"
            }
            val row = "$tag ${line.text}"
            if (sb.length + row.length + 1 > 900) break
            if (sb.isNotEmpty()) sb.append('\n')
            sb.append(row)
        }
        return sb.toString()
    }

    private fun buildPlainOcrHints(lines: List<OcrLineBox>, maxChars: Int): String {
        val seen = LinkedHashSet<String>()
        val sb = StringBuilder()
        for (line in lines) {
            if (!seen.add(line.text.lowercase(Locale.US))) continue
            if (sb.length + line.text.length + 1 > maxChars) break
            if (sb.isNotEmpty()) sb.append('\n')
            sb.append(line.text)
        }
        return sb.toString()
    }

    fun trySimplePattern(ocr: OcrResult, subIntent: TextSubIntent, question: String): String? {
        val ocrText = ocr.fullText
        return when (subIntent) {
            TextSubIntent.EXPIRY_DATE -> {
                val exp = ocr.dateSummary.expDate
                val mfg = ocr.dateSummary.mfgDate
                val qLower = question.lowercase()
                val wantsMfg = listOf("mfg", "mfd", "manufactur", "packed", "pkd", "made").any { it in qLower }
                val wantsExp = listOf("expir", "use by", "best before", "valid").any { it in qLower }

                when {
                    wantsMfg && !wantsExp && !mfg.isNullOrBlank() -> "The manufacturing date is $mfg."
                    !exp.isNullOrBlank() && !mfg.isNullOrBlank() -> "Manufacturing date is $mfg, and expiration date is $exp."
                    wantsExp && !exp.isNullOrBlank() -> "The expiration date is $exp."
                    else -> null
                }
            }

            TextSubIntent.PRICE -> {
                val price = priceRegex.find(ocrText)?.value?.trim()
                if (!price.isNullOrBlank()) "The price is $price." else null
            }

            TextSubIntent.CHOICE_OR_TITLE -> {
                val m = choiceRegex.find(question)
                if (m != null) {
                    val optA = m.groupValues[1].lowercase()
                    val optB = m.groupValues[2].lowercase()
                    val lower = ocrText.lowercase()
                    if (optA in lower && optB !in lower) return "This is $optA."
                    if (optB in lower && optA !in lower) return "This is $optB."
                }
                null
            }

            TextSubIntent.TAG_OR_SERIAL,
            TextSubIntent.READ_VERBATIM,
            TextSubIntent.COMPLEX_TEXT_QA,
            -> null
        }
    }

    fun close() {
        recognizer.close()
    }
}
