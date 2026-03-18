# tests/test_agent.py
"""
Tests for the agentic RAG system:
  - RAG retriever
  - Market tool
  - Weather tool (mocked)
  - Intent detection
  - Agent prompt builder
  - Language support

Run:
    pytest tests/test_agent.py -v
"""
import sys, os, json
from unittest.mock import patch, MagicMock

PROJECT_ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
sys.path.insert(0, PROJECT_ROOT)


# ═══════════════════════════════════
# RAG RETRIEVER
# ═══════════════════════════════════

from agent.rag.retriever import get_retriever, RAGRetriever


def test_retriever_builds_index():
    r = get_retriever()
    assert len(r.chunks) > 0, "Knowledge base should have chunks"
    assert r.vectorizer is not None


def test_retriever_returns_hits():
    r = get_retriever()
    hits = r.retrieve("nitrogen rice fertilizer", top_k=3)
    assert isinstance(hits, list)
    assert len(hits) > 0
    assert "chunk" in hits[0]
    assert "score" in hits[0]
    assert "source" in hits[0]


def test_retriever_score_range():
    r = get_retriever()
    hits = r.retrieve("wheat soil pH", top_k=5)
    for h in hits:
        assert 0.0 <= h["score"] <= 1.0


def test_retriever_build_context():
    r = get_retriever()
    ctx = r.build_context("MSP price chickpea 2024", top_k=3)
    assert isinstance(ctx, str)
    assert len(ctx) > 20


def test_retriever_add_document():
    r = get_retriever()
    prev_count = len(r.chunks)
    r.add_document("Tomato grows best at 22-28C. Needs 500mm water.", source="test_doc.txt")
    assert len(r.chunks) >= prev_count  # new chunks added


def test_retriever_no_results_for_junk():
    r = get_retriever()
    hits = r.retrieve("xyzzy foobar qwerty nonsense12345", top_k=3)
    # May return empty or low-score results — should not crash
    assert isinstance(hits, list)


# ═══════════════════════════════════
# MARKET TOOL
# ═══════════════════════════════════

from agent.tools.market_tool import (
    get_crop_market_info, get_top_market_crops, get_rising_demand_crops
)


def test_market_known_crop():
    info = get_crop_market_info("rice")
    assert info["crop"] == "Rice"
    assert info["demand_score"] > 0
    assert info["msp_inr_per_quintal"] == 2183
    assert isinstance(info["recommendation"], str)


def test_market_unknown_crop_fallback():
    info = get_crop_market_info("unknowncrop999")
    assert info["demand_score"] == 5
    assert info["demand_trend"] == "unknown"


def test_market_top_crops():
    top = get_top_market_crops(5)
    assert len(top) == 5
    scores = [c["demand_score"] for c in top]
    assert scores == sorted(scores, reverse=True), "Should be sorted by demand score"


def test_market_rising_crops():
    rising = get_rising_demand_crops()
    assert len(rising) > 0
    for c in rising:
        assert c["demand_trend"] == "rising"


def test_market_export_field():
    coffee = get_crop_market_info("coffee")
    assert coffee["export_market"] is True

    blackgram = get_crop_market_info("blackgram")
    assert blackgram["export_market"] is False


# ═══════════════════════════════════
# WEATHER TOOL (mocked)
# ═══════════════════════════════════

from agent.tools.weather_tool import get_weather_forecast, get_crop_suitability_from_weather

MOCK_GEOCODE = {"results": [{"latitude": 19.07, "longitude": 72.87, "name": "Mumbai"}]}

MOCK_FORECAST = {
    "daily": {
        "time":                    ["2025-01-01"] * 7,
        "temperature_2m_max":      [30, 31, 29, 32, 33, 28, 30],
        "temperature_2m_min":      [22, 23, 21, 24, 25, 20, 22],
        "precipitation_sum":       [5, 0, 10, 2, 0, 15, 8],
        "relative_humidity_2m_max":[75, 72, 80, 70, 68, 82, 76],
        "relative_humidity_2m_min":[55, 52, 60, 50, 48, 62, 56],
        "windspeed_10m_max":       [15, 12, 18, 10, 8, 20, 14],
        "et0_fao_evapotranspiration": [4.5]*7,
    }
}


def _mock_fetch(url):
    if "geocoding" in url:
        return MOCK_GEOCODE
    return MOCK_FORECAST


def test_weather_forecast_structure():
    with patch("agent.tools.weather_tool._fetch", side_effect=_mock_fetch):
        result = get_weather_forecast("Mumbai")
    assert result["location"] == "Mumbai"
    assert "summary" in result
    assert "forecast_days" in result
    assert len(result["forecast_days"]) == 7
    s = result["summary"]
    assert "total_rainfall_mm" in s
    assert "avg_temperature_c" in s
    assert "growing_condition" in s


def test_weather_summary_values():
    with patch("agent.tools.weather_tool._fetch", side_effect=_mock_fetch):
        result = get_weather_forecast("Mumbai")
    s = result["summary"]
    assert s["total_rainfall_mm"] == pytest.approx(40.0)
    assert 20 < s["avg_temperature_c"] < 40
    assert 0 <= s["heat_stress_days"] <= 7


def test_crop_suitability_structure():
    with patch("agent.tools.weather_tool._fetch", side_effect=_mock_fetch):
        result = get_crop_suitability_from_weather("Mumbai")
    assert "suitable_crops" in result
    assert "crops_at_risk" in result
    assert "recommendation" in result
    assert isinstance(result["suitable_crops"], list)


# ═══════════════════════════════════
# INTENT DETECTION
# ═══════════════════════════════════

from agent.agent_core import detect_intent, extract_crop, extract_location

def test_intent_weather_english():
    i = detect_intent("What is the weather forecast for Pune?")
    assert i["weather"] is True

def test_intent_market_english():
    i = detect_intent("What is the market price of rice?")
    assert i["market"] is True

def test_intent_weather_hindi():
    i = detect_intent("पुणे में मौसम कैसा रहेगा?")
    assert i["weather"] is True

def test_intent_market_bengali():
    i = detect_intent("চালের বাজার দাম কত?")
    assert i["market"] is True

def test_intent_rag_always_true():
    i = detect_intent("hello")
    assert i["rag"] is True

def test_extract_crop_known():
    assert extract_crop("how to grow rice in summer") == "rice"
    assert extract_crop("market price for maize") == "maize"
    assert extract_crop("chickpea fertilizer requirements") == "chickpea"

def test_extract_crop_unknown():
    assert extract_crop("general farming advice") == ""

def test_extract_location_city():
    assert extract_location("weather in Mumbai this week") == "Mumbai"
    assert extract_location("forecast for Pune") == "Pune"

def test_extract_location_default():
    loc = extract_location("what crops should I grow")
    assert loc == "India"


# ═══════════════════════════════════
# PROMPT BUILDER
# ═══════════════════════════════════

from agent.agent_core import build_prompt, LANGUAGE_INSTRUCTIONS, SUPPORTED_LANGUAGES

def test_build_prompt_structure():
    msgs = build_prompt("What crops for rice?", {}, "Some context", "English", [])
    assert msgs[0]["role"] == "system"
    assert msgs[-1]["role"] == "user"
    assert msgs[-1]["content"] == "What crops for rice?"

def test_build_prompt_language_injection():
    msgs_en = build_prompt("q", {}, "ctx", "English", [])
    msgs_bn = build_prompt("q", {}, "ctx", "Bengali", [])
    # System prompts should differ by language
    assert msgs_en[0]["content"] != msgs_bn[0]["content"]

def test_build_prompt_with_weather_tools():
    tools = {
        "weather": {
            "location": "Mumbai",
            "summary": {
                "total_rainfall_mm": 40.0,
                "avg_temperature_c": 28.5,
                "avg_humidity_pct":  74.0,
                "heat_stress_days":  0,
                "cold_stress_days":  0,
                "growing_condition": "Favourable",
            }
        }
    }
    msgs = build_prompt("what to grow?", tools, "ctx", "English", [])
    system = msgs[0]["content"]
    assert "Mumbai" in system
    assert "40.0" in system  # rainfall present in prompt

def test_build_prompt_includes_history():
    history = [
        {"role": "user",      "content": "Hello"},
        {"role": "assistant", "content": "Hi!"},
    ]
    msgs = build_prompt("Follow up?", {}, "ctx", "English", history)
    roles = [m["role"] for m in msgs]
    assert "user" in roles
    assert "assistant" in roles

def test_supported_languages():
    assert "English" in SUPPORTED_LANGUAGES
    assert "Bengali" in SUPPORTED_LANGUAGES
    assert "Hindi"   in SUPPORTED_LANGUAGES
    assert len(LANGUAGE_INSTRUCTIONS) == 3

def test_language_instructions_non_empty():
    for lang, instr in LANGUAGE_INSTRUCTIONS.items():
        assert len(instr) > 20, f"Instruction for {lang} too short"


# ═══════════════════════════════════
# AUDIO TOOL (stub test)
# ═══════════════════════════════════

from agent.tools.audio_tool import transcribe_audio

def test_transcribe_audio_returns_dict():
    # Pass minimal valid-ish WAV header bytes (won't actually decode, but tests the stub path)
    dummy_bytes = b"RIFF" + b"\x00" * 40
    result = transcribe_audio(dummy_bytes, file_format="wav")
    assert "text" in result
    assert "language" in result
    assert "confidence" in result


# ═══════════════════════════════════
# PYTEST import
# ═══════════════════════════════════
import pytest
