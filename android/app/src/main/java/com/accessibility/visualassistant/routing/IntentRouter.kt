package com.accessibility.visualassistant.routing

enum class UserIntent {
    TEXT_LABEL,
    HANDHELD_OBJECT,
    NAVIGATION_SCENE,
}

enum class TextSubIntent {
    EXPIRY_DATE,
    PRICE,
    TAG_OR_SERIAL,
    CHOICE_OR_TITLE,
    READ_VERBATIM,
    COMPLEX_TEXT_QA,
}

enum class DirectVoiceCommand {
    NONE,
    SWITCH_READ,
    SWITCH_NAVIGATE,
    START_WALK_GUARD,
    STOP_WALK_GUARD,
}

/**
 * Fast, zero-latency keyword + pattern router for accessibility queries.
 */
object IntentRouter {

    private val SCENE_TERMS = listOf(
        "guide", "path", "way", "navigate", "navigation", "walk", "walking",
        "clear", "ahead", "crosswalk", "obstacle", "obstacles", "describe",
        "room", "hall", "hallway", "corridor", "door", "doorway", "dead end",
        "front", "stairs", "steps", "curb", "wall", "chair", "table", "couch",
        "person", "people", "car", "traffic", "around", "safe", "go left",
        "go right", "turn left", "turn right", "move", "blocking", "blocked",
        "left", "right", "straight", "object", "objects", "wearing", "color",
        "going on", "scene", "surroundings",
    )

    private val TEXT_TERMS = listOf(
        "read", "expiry", "expiration", "expire", "expires", "best before",
        "use by", "valid till", "date", "dates", "manufacturing", "manufactured",
        "mfg", "mfd", "packed", "pkd", "batch", "ingredient", "ingredients",
        "allergen", "allergy", "price", "cost", "mrp", "label", "medicine",
        "meds", "tablet", "dosage", "dose", "written", "text", "say", "says",
        "sign", "number", "title", "book", "menu", "receipt", "screen",
        "serial", "model", "tag", "mail", "letter", "error", "message",
        "shampoo", "conditioner", "product", "brand", "bottle", "tin", "packet",
        "soda can", "expiry date", "mfg date", "word", "words", "lettering",
    )

    private val COMPLEX_TEXT_TERMS = listOf(
        "allergen", "allergy", "ingredient", "ingredients", "vegan", "gluten",
        "sugar", "calorie", "calories", "how much", "how many", "dosage", "dose",
        "instruction", "instructions", "warning", "side effect", "summarize",
        "summary", "explain", "meaning", "contain", "contains", "who is",
        "where is it from", "safe to eat", "safe to drink", "safe to take",
    )

    private val HANDHELD_OBJECT_TERMS = listOf(
        "holding", "in my hand", "in hand", "my hand", "on my hand",
        "what is this", "what's this", "whats this", "what is that", "what's that",
        "this object", "this item", "this thing", "which object", "which item",
        "identify this", "what object", "what item", "what color", "what colour",
    )

    private val NAVIGATION_HAZARD_TERMS = listOf(
        "guide", "path", "way", "clear", "ahead", "crosswalk", "obstacle",
        "obstacles", "walk", "walking", "safe", "stairs", "step", "steps",
        "curb", "traffic", "car", "hazard", "block", "blocked", "blocking",
        "trip", "wall", "dead end", "corridor", "hallway", "door", "in front",
        "turn", "go left", "go right",
    )

    private fun countWordMatches(lower: String, terms: List<String>): Int {
        var count = 0
        for (term in terms) {
            val pattern = Regex("""\b${Regex.escape(term)}\b""")
            if (pattern.containsMatchIn(lower)) count++
        }
        return count
    }

    private fun hasWordMatch(lower: String, terms: List<String>): Boolean =
        terms.any { Regex("""\b${Regex.escape(it)}\b""").containsMatchIn(lower) }

    fun detectDirectCommand(question: String): DirectVoiceCommand {
        val lower = question.lowercase().trim()
        if (lower.isEmpty()) return DirectVoiceCommand.NONE

        val hasQuestionWords = listOf(
            "what", "which", "is there", "are there", "can i", "how",
            "read", "tell me", "describe", "check", "find",
        ).any { it in lower }

        if (!hasQuestionWords) {
            if (listOf("stop walk guard", "walk guard off", "disable walk guard", "turn off walk guard").any { it in lower }) {
                return DirectVoiceCommand.STOP_WALK_GUARD
            }
            if (listOf("start walk guard", "walk guard on", "enable walk guard", "turn on walk guard").any { it in lower }) {
                return DirectVoiceCommand.START_WALK_GUARD
            }
            if (listOf("read mode", "reading mode", "switch to read", "open read").any { it in lower }) {
                return DirectVoiceCommand.SWITCH_READ
            }
            if (listOf("navigation mode", "navigate mode", "switch to nav", "open nav").any { it in lower }) {
                return DirectVoiceCommand.SWITCH_NAVIGATE
            }
        }
        return DirectVoiceCommand.NONE
    }

    fun isNavigationHazardQuery(question: String): Boolean {
        val lower = question.lowercase()
        return hasWordMatch(lower, NAVIGATION_HAZARD_TERMS)
    }

    fun classifyIntent(question: String): UserIntent {
        val lower = question.lowercase()
        val textScore = countWordMatches(lower, TEXT_TERMS)
        val sceneScore = countWordMatches(lower, SCENE_TERMS)

        // Stronger weight when explicitly reading/checking expiry/label
        val strongRead = hasWordMatch(
            lower,
            listOf(
                "read", "expiry", "expiration", "mfg", "mfd", "best before", "use by",
                "date", "price", "mrp", "written", "ingredient", "ingredients", "label",
                "allergen", "allergy", "dosage", "batch",
            ),
        )
        val strongNav = hasWordMatch(
            lower,
            listOf(
                "guide", "path", "walk", "walking", "dead end", "obstacle", "obstacles",
                "navigate", "which way", "ahead", "in front", "corridor", "hallway",
                "stairs", "steps", "crosswalk", "surroundings", "room",
            ),
        )
        val strongHandheld = hasWordMatch(lower, HANDHELD_OBJECT_TERMS)

        return when {
            strongNav && !strongRead -> UserIntent.NAVIGATION_SCENE
            strongRead && !strongNav -> UserIntent.TEXT_LABEL
            strongHandheld -> UserIntent.HANDHELD_OBJECT
            textScore > sceneScore -> UserIntent.TEXT_LABEL
            sceneScore > 0 -> UserIntent.NAVIGATION_SCENE
            textScore > 0 -> UserIntent.TEXT_LABEL
            else -> UserIntent.NAVIGATION_SCENE
        }
    }

    fun classifyTextSubIntent(question: String): TextSubIntent {
        val lower = question.lowercase()
        return when {
            listOf(
                "expir", "best before", "use by", "valid till", "date",
                "mfg", "mfd", "manufactur", "packed", "pkd",
            ).any { it in lower } ->
                TextSubIntent.EXPIRY_DATE

            hasWordMatch(lower, listOf("price", "cost", "mrp", "how much")) ->
                TextSubIntent.PRICE

            hasWordMatch(lower, listOf("tag", "serial", "model", "number")) ->
                TextSubIntent.TAG_OR_SERIAL

            hasWordMatch(lower, COMPLEX_TEXT_TERMS) ->
                TextSubIntent.COMPLEX_TEXT_QA

            Regex("""\bis\s+(?:this|it)\s+\w+\s+or\s+\w+""").containsMatchIn(lower) ||
                hasWordMatch(lower, listOf("title", "book", "medicine", "brand", "product", "screen")) ->
                TextSubIntent.CHOICE_OR_TITLE

            else -> TextSubIntent.READ_VERBATIM
        }
    }
}
