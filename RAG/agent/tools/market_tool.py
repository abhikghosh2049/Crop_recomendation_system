# agent/tools/market_tool.py
"""Market intelligence tool — MSP data, demand scores, trend analysis."""

from datetime import datetime

MSP_2024 = {
    "rice": 2183, "wheat": 2275, "maize": 2090, "chickpea": 5440,
    "lentil": 6425, "blackgram": 7400, "mungbean": 8682, "pigeonpeas": 7550,
    "soybean": 4600, "cotton": 7020, "jute": 5335, "groundnut": 6783,
    "sunflower": 7280, "sugarcane": 340, "mustard": 5650,
}

MARKET_INTEL = {
    "rice":       {"score": 8, "trend": "stable",   "export": True,  "sector": "food staple"},
    "wheat":      {"score": 8, "trend": "stable",   "export": True,  "sector": "food staple"},
    "maize":      {"score": 9, "trend": "rising",   "export": True,  "sector": "feed/ethanol"},
    "chickpea":   {"score": 8, "trend": "rising",   "export": True,  "sector": "protein/pulse"},
    "lentil":     {"score": 8, "trend": "rising",   "export": True,  "sector": "protein/pulse"},
    "blackgram":  {"score": 7, "trend": "stable",   "export": False, "sector": "pulse"},
    "mungbean":   {"score": 7, "trend": "stable",   "export": True,  "sector": "pulse"},
    "pigeonpeas": {"score": 7, "trend": "stable",   "export": False, "sector": "pulse"},
    "soybean":    {"score": 9, "trend": "rising",   "export": True,  "sector": "oilseed/feed"},
    "cotton":     {"score": 7, "trend": "stable",   "export": True,  "sector": "textile"},
    "mango":      {"score": 8, "trend": "rising",   "export": True,  "sector": "fruit/export"},
    "banana":     {"score": 8, "trend": "stable",   "export": True,  "sector": "fruit"},
    "coffee":     {"score": 9, "trend": "rising",   "export": True,  "sector": "beverage/export"},
    "grapes":     {"score": 8, "trend": "rising",   "export": True,  "sector": "fruit/wine"},
    "watermelon": {"score": 6, "trend": "seasonal", "export": False, "sector": "fruit"},
    "coconut":    {"score": 7, "trend": "stable",   "export": True,  "sector": "oilseed/food"},
    "pomegranate":{"score": 8, "trend": "rising",   "export": True,  "sector": "fruit/health"},
    "papaya":     {"score": 7, "trend": "stable",   "export": False, "sector": "fruit"},
    "orange":     {"score": 7, "trend": "stable",   "export": True,  "sector": "fruit/juice"},
    "mustard":    {"score": 8, "trend": "rising",   "export": False, "sector": "oilseed"},
}

SEASONAL_PEAKS = {
    "rice":      ["October", "November", "December"],
    "wheat":     ["March", "April", "May"],
    "maize":     ["September", "October"],
    "mango":     ["April", "May", "June"],
    "watermelon":["April", "May", "June"],
    "cotton":    ["October", "November", "December"],
    "mustard":   ["February", "March"],
}


def get_crop_market_info(crop: str) -> dict:
    c = crop.lower()
    intel = MARKET_INTEL.get(c, {"score": 5, "trend": "unknown", "export": False, "sector": "general"})
    msp = MSP_2024.get(c)
    peaks = SEASONAL_PEAKS.get(c, [])
    near_peak = datetime.now().strftime("%B") in peaks

    rec = []
    if intel["score"] >= 8 and intel["trend"] == "rising":
        rec.append(f"Strong opportunity - {c.title()} has high and growing demand.")
    elif intel["score"] >= 7:
        rec.append(f"Good market outlook for {c.title()}.")
    else:
        rec.append(f"Moderate market conditions for {c.title()}.")
    if intel["export"]:
        rec.append("Export opportunities available.")
    if near_peak:
        rec.append("Currently near seasonal price peak - good time to sell.")
    if msp:
        rec.append(f"MSP: Rs {msp}/quintal provides price protection.")

    return {
        "crop":               c.title(),
        "demand_score":       intel["score"],
        "demand_trend":       intel["trend"],
        "export_market":      intel["export"],
        "sector":             intel["sector"],
        "msp_inr_per_quintal":msp,
        "seasonal_peaks":     peaks,
        "near_peak":          near_peak,
        "recommendation":     " ".join(rec),
    }


def get_top_market_crops(n: int = 5) -> list:
    items = [get_crop_market_info(c) for c in MARKET_INTEL]
    return sorted(items, key=lambda x: x["demand_score"], reverse=True)[:n]


def get_rising_demand_crops() -> list:
    return [get_crop_market_info(c) for c, v in MARKET_INTEL.items() if v["trend"] == "rising"]
