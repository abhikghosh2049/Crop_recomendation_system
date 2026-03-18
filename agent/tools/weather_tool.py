# agent/tools/weather_tool.py
"""
Live weather forecast tool using Open-Meteo API (free, no API key needed).
Returns 7-day agricultural weather forecast and crop suitability analysis.
"""
import json
import urllib.request
import urllib.parse

GEOCODE_URL  = "https://geocoding-api.open-meteo.com/v1/search"
FORECAST_URL = "https://api.open-meteo.com/v1/forecast"


def _fetch(url: str) -> dict:
    with urllib.request.urlopen(url, timeout=10) as r:
        return json.loads(r.read())


def geocode_location(location: str) -> tuple:
    params = urllib.parse.urlencode({
        "name": location, "count": 1, "language": "en", "format": "json"
    })
    data = _fetch(f"{GEOCODE_URL}?{params}")
    if not data.get("results"):
        raise ValueError(f"Location '{location}' not found.")
    r = data["results"][0]
    return r["latitude"], r["longitude"], r.get("name", location)


def get_weather_forecast(location: str) -> dict:
    """Fetch 7-day agricultural weather forecast for any location."""
    lat, lon, name = geocode_location(location)

    params = urllib.parse.urlencode({
        "latitude": lat, "longitude": lon,
        "daily": ",".join([
            "temperature_2m_max", "temperature_2m_min",
            "precipitation_sum", "relative_humidity_2m_max",
            "relative_humidity_2m_min", "windspeed_10m_max",
            "et0_fao_evapotranspiration",
        ]),
        "timezone": "auto", "forecast_days": 7,
    })
    data = _fetch(f"{FORECAST_URL}?{params}")
    daily = data["daily"]

    days = []
    for i, date in enumerate(daily["time"]):
        tmax = daily["temperature_2m_max"][i]
        tmin = daily["temperature_2m_min"][i]
        days.append({
            "date":        date,
            "temp_max":    tmax,
            "temp_min":    tmin,
            "temp_avg":    round((tmax + tmin) / 2, 1),
            "rainfall_mm": round(daily["precipitation_sum"][i], 1),
            "humidity_max":daily["relative_humidity_2m_max"][i],
            "humidity_min":daily["relative_humidity_2m_min"][i],
            "wind_kmh":    daily["windspeed_10m_max"][i],
            "et0":         daily["et0_fao_evapotranspiration"][i],
        })

    total_rain       = round(sum(d["rainfall_mm"] for d in days), 1)
    heat_stress_days = sum(1 for d in days if d["temp_max"] > 35)
    cold_days        = sum(1 for d in days if d["temp_min"] < 10)
    avg_temp         = round(sum(d["temp_avg"] for d in days) / len(days), 1)
    avg_humidity     = round(sum(d["humidity_max"] for d in days) / len(days), 1)

    if heat_stress_days >= 4:
        condition = "Heat stress likely — avoid sensitive crops at flowering stage"
    elif cold_days >= 3:
        condition = "Cold stress risk — protect tropical crops, delay transplanting"
    elif total_rain > 100:
        condition = "High rainfall week — good for rice/maize, risk of waterlogging"
    elif total_rain < 20:
        condition = "Dry week ahead — irrigation recommended for most crops"
    else:
        condition = "Favourable growing conditions expected"

    return {
        "location":      name,
        "latitude":      lat,
        "longitude":     lon,
        "forecast_days": days,
        "summary": {
            "total_rainfall_mm":  total_rain,
            "avg_temperature_c":  avg_temp,
            "avg_humidity_pct":   avg_humidity,
            "heat_stress_days":   heat_stress_days,
            "cold_stress_days":   cold_days,
            "growing_condition":  condition,
        },
    }


def get_crop_suitability_from_weather(location: str) -> dict:
    """Suggest suitable crops and flag risks based on live 7-day forecast."""
    forecast = get_weather_forecast(location)
    s        = forecast["summary"]
    avg_t    = s["avg_temperature_c"]
    rain     = s["total_rainfall_mm"]
    humid    = s["avg_humidity_pct"]

    suitable, risky = [], []

    if 20 <= avg_t <= 35 and rain >= 20:  suitable.append("Rice")
    if 18 <= avg_t <= 27:                 suitable.append("Maize")
    if 15 <= avg_t <= 25:                 suitable.extend(["Wheat", "Chickpea", "Lentil"])
    if 21 <= avg_t <= 37 and rain >= 10:  suitable.append("Cotton")
    if 20 <= avg_t <= 35:                 suitable.extend(["Banana", "Papaya"])
    if rain > 80:                          suitable.append("Jute")
    if rain < 50:                          suitable.extend(["Sorghum", "Pearl Millet", "Groundnut"])

    if s["heat_stress_days"] >= 3:        risky.extend(["Wheat (flowering)", "Rice (pollination)"])
    if s["cold_stress_days"] >= 2:        risky.extend(["Banana", "Papaya", "Cotton"])
    if rain > 120:                         risky.extend(["Chickpea", "Lentil", "Cotton"])

    return {
        "location":        forecast["location"],
        "weather_summary": s,
        "suitable_crops":  list(set(suitable)),
        "crops_at_risk":   list(set(risky)),
        "recommendation":  (
            f"Based on {avg_t}C avg temp, {rain}mm rain, {humid}% humidity: "
            + s["growing_condition"]
        ),
    }
