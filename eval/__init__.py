"""Evaluation harness for the Offline Visual Assistant hybrid pipeline.

Mirrors the Android IntentRouter + OCR + Regex + VLM pipeline on:
1. VizWiz-VQA (accuracy, latency, route distribution, blurry/unanswerable refusal rate)
2. SANPO / navigation frames (hazard recall, hallucination rate, direction accuracy)
"""
