# agent/agent_core.py
"""
Agentic RAG core for the Crop AI system.

Pipeline:
  1. Detect intent (weather / market / general knowledge)
  2. Call live tools (weather forecast, market intel)
  3. Retrieve RAG context from knowledge base
  4. Build structured multilingual prompt
  5. Stream response from local Ollama LLM
"""
import json
import re
import sys
import os
import urllib.request
from typing import Generator

PROJECT_ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
if PROJECT_ROOT not in sys.path:
    sys.path.insert(0, PROJECT_ROOT)

from agent.rag.retriever      import get_retriever
from agent.tools.weather_tool import get_weather_forecast, get_crop_suitability_from_weather
from agent.tools.market_tool  import get_crop_market_info, get_top_market_crops, get_rising_demand_crops

OLLAMA_URL = "http://localhost:11434/api/chat"

# ── Supported languages (English, Bengali, Hindi) ─────────────────────────────
LANGUAGE_INSTRUCTIONS = {
    "English": (
        "Respond in clear, simple English suitable for farmers with basic education. "
        "Use bullet points for lists and give specific quantities wherever possible."
    ),
    "Bengali": (
        "বাংলায় উত্তর দিন। কৃষকদের জন্য সহজ ও স্পষ্ট ভাষা ব্যবহার করুন। "
        "নির্দিষ্ট পরিমাণ ও ব্যবহারিক পরামর্শ দিন।"
    ),
    "Hindi": (
        "हिंदी में उत्तर दें। किसानों के लिए सरल और स्पष्ट भाषा का उपयोग करें। "
        "विशिष्ट मात्राएं और व्यावहारिक सलाह दें।"
    ),
}

SUPPORTED_LANGUAGES = list(LANGUAGE_INSTRUCTIONS.keys())

# ── Intent keywords ────────────────────────────────────────────────────────────
WEATHER_KW = [
    "weather", "rain", "rainfall", "temperature", "forecast", "climate",
    "monsoon", "drought", "flood", "humidity", "season", "hot", "cold",
    # Bengali
    "আবহাওয়া", "বৃষ্টি", "মৌসুম",
    # Hindi
    "मौसम", "वर्षा", "बारिश", "तापमान",
]
MARKET_KW = [
    "price", "market", "demand", "profit", "sell", "msp", "export",
    "income", "buy", "trend", "cost", "rate",
    # Bengali
    "বাজার", "দাম", "মূল্য",
    # Hindi
    "बाजार", "मूल्य", "कीमत", "मांग", "लाभ",
]
CROP_KW = [
    "crop", "grow", "plant", "soil", "fertilizer", "yield", "sow",
    "harvest", "seed", "irrigation", "nitrogen", "phosphorus", "potassium",
    # Bengali
    "ফসল", "মাটি", "সার",
    # Hindi
    "फसल", "मिट्टी", "खाद", "सिंचाई",
]

KNOWN_CROPS = [
    "rice", "wheat", "maize", "cotton", "chickpea", "lentil", "soybean",
    "mango", "banana", "coffee", "grapes", "watermelon", "muskmelon",
    "apple", "orange", "papaya", "coconut", "pomegranate", "blackgram",
    "mungbean", "pigeonpeas", "kidneybeans", "jute", "mustard", "groundnut",
]

INDIAN_CITIES = [
    "Mumbai", "Delhi", "Pune", "Chennai", "Kolkata", "Bangalore", "Hyderabad",
    "Ahmedabad", "Jaipur", "Lucknow", "Patna", "Bhopal", "Nagpur", "Surat",
    "Indore", "Chandigarh", "Varanasi", "Coimbatore", "Visakhapatnam",
]


def detect_intent(query: str) -> dict:
    q = query.lower()
    return {
        "weather": any(k in q for k in WEATHER_KW),
        "market":  any(k in q for k in MARKET_KW),
        "rag":     True,  # always retrieve from KB
    }


def extract_location(query: str) -> str:
    """Extract location name from query text."""
    for city in INDIAN_CITIES:
        if city.lower() in query.lower():
            return city
    # Pattern: "in <City>" or "for <City>"
    m = re.search(r"(?:in|at|for|near)\s+([A-Z][a-z]+(?:\s+[A-Z][a-z]+)?)", query)
    if m:
        return m.group(1)
    return "India"


def extract_crop(query: str) -> str:
    q = query.lower()
    # Sort longest first to avoid substring collisions (e.g. 'rice' inside 'price')
    for c in sorted(KNOWN_CROPS, key=len, reverse=True):
        if re.search(r"\b" + re.escape(c) + r"\b", q):
            return c
    return ""


# ── Tool runner ────────────────────────────────────────────────────────────────

def run_tools(query: str, intent: dict) -> dict:
    results = {}

    if intent["weather"]:
        location = extract_location(query)
        try:
            results["weather"]          = get_weather_forecast(location)
            results["crop_suitability"] = get_crop_suitability_from_weather(location)
        except Exception as e:
            results["weather_error"] = str(e)

    if intent["market"]:
        crop = extract_crop(query)
        if crop:
            results["crop_market"] = get_crop_market_info(crop)
        else:
            results["top_crops"]    = get_top_market_crops(5)
            results["rising_crops"] = get_rising_demand_crops()

    return results


# ── Prompt assembly ────────────────────────────────────────────────────────────

def build_prompt(query: str, tools: dict, rag_ctx: str,
                 language: str, history: list) -> list:

    lang_instr = LANGUAGE_INSTRUCTIONS.get(language, LANGUAGE_INSTRUCTIONS["English"])

    tool_section = ""

    if tools.get("weather"):
        w = tools["weather"]
        s = w["summary"]
        tool_section += f"""
=== LIVE WEATHER FORECAST: {w['location']} ===
Total rainfall (7 days): {s['total_rainfall_mm']} mm
Average temperature: {s['avg_temperature_c']} C
Average humidity: {s['avg_humidity_pct']} %
Heat stress days (>35C): {s['heat_stress_days']}
Cold stress days (<10C): {s['cold_stress_days']}
Overall condition: {s['growing_condition']}
"""

    if tools.get("crop_suitability"):
        cs = tools["crop_suitability"]
        tool_section += f"""
=== WEATHER-BASED CROP SUITABILITY ===
Suitable crops: {', '.join(cs['suitable_crops']) or 'None identified'}
Crops at risk: {', '.join(cs['crops_at_risk']) or 'None identified'}
Recommendation: {cs['recommendation']}
"""

    if tools.get("crop_market"):
        m = tools["crop_market"]
        tool_section += f"""
=== MARKET DATA: {m['crop']} ===
Demand score: {m['demand_score']}/10
Demand trend: {m['demand_trend']}
Export opportunity: {'Yes' if m['export_market'] else 'No'}
Government MSP: Rs {m['msp_inr_per_quintal']}/quintal
Seasonal price peaks: {', '.join(m['seasonal_peaks']) or 'N/A'}
Market advice: {m['recommendation']}
"""

    if tools.get("top_crops"):
        names = ", ".join(c["crop"] for c in tools["top_crops"])
        tool_section += f"\n=== TOP MARKET CROPS RIGHT NOW ===\n{names}\n"

    if tools.get("rising_crops"):
        names = ", ".join(c["crop"] for c in tools["rising_crops"])
        tool_section += f"\n=== CROPS WITH RISING DEMAND ===\n{names}\n"

    if tools.get("weather_error"):
        tool_section += f"\n[Weather tool error: {tools['weather_error']}]\n"

    system = f"""You are an expert agricultural advisor helping Indian farmers make smart, profitable decisions.

LANGUAGE INSTRUCTION: {lang_instr}

You have access to:
1. Live 7-day weather forecast data and crop suitability analysis
2. Current market demand, MSP prices, and trend intelligence
3. Verified knowledge base: crop guides, soil management, government advisories

RESPONSE RULES:
- Give practical, actionable advice with specific quantities (kg/ha, temperatures, etc.)
- Connect weather data to crop decisions when available
- Always mention MSP price if relevant to market questions
- Keep answer focused and under 350 words
- Do NOT make up facts not found in the provided data
- Structure your response clearly with headers if needed

{("=== LIVE TOOL DATA ===" + tool_section) if tool_section else "No live tool data for this query."}

=== KNOWLEDGE BASE CONTEXT ===
{rag_ctx}
"""

    messages = [{"role": "system", "content": system}]
    for turn in history[-6:]:
        messages.append({"role": turn["role"], "content": turn["content"]})
    messages.append({"role": "user", "content": query})
    return messages


# ── Ollama streaming caller ────────────────────────────────────────────────────

def call_ollama(messages: list, model: str = "llama3.2") -> Generator:
    payload = json.dumps({
        "model": model, "messages": messages, "stream": True,
        "options": {"temperature": 0.25, "top_p": 0.9, "num_ctx": 4096},
    }).encode()

    try:
        req = urllib.request.Request(
            OLLAMA_URL, data=payload,
            headers={"Content-Type": "application/json"}, method="POST",
        )
        with urllib.request.urlopen(req, timeout=120) as resp:
            for line in resp:
                line = line.decode("utf-8").strip()
                if not line:
                    continue
                try:
                    obj   = json.loads(line)
                    token = obj.get("message", {}).get("content", "")
                    if token:
                        yield token
                    if obj.get("done"):
                        break
                except json.JSONDecodeError:
                    continue

    except OSError as e:
        if "Connection refused" in str(e) or "61" in str(e) or "111" in str(e):
            yield (
                "**Ollama is not running.**\n\n"
                "Start it in a terminal:\n```\nollama serve\n```\n\n"
                "Then pull the model:\n```\nollama pull llama3.2\n```\n\n"
                "Refresh and ask again."
            )
        else:
            yield f"Connection error: {e}"
    except Exception as e:
        yield f"LLM error: {e}"


# ── Public entry point ─────────────────────────────────────────────────────────

def run_agent(query: str, language: str = "English",
              chat_history: list = None, model: str = "llama3.2") -> Generator:
    """
    Full agent pipeline: intent -> tools -> RAG -> LLM streaming.
    Yields text tokens from Ollama.
    """
    if chat_history is None:
        chat_history = []

    intent      = detect_intent(query)
    tools       = run_tools(query, intent)
    rag_ctx     = get_retriever().build_context(query, top_k=4)
    messages    = build_prompt(query, tools, rag_ctx, language, chat_history)
    yield from  call_ollama(messages, model=model)
