# utils/pricing.py

# Market price per unit of yield (USD per kg or ton, adjust as needed)
CROP_PRICES: dict[str, float] = {
    "rice":        0.35,
    "maize":       0.18,
    "chickpea":    0.90,
    "kidneybeans": 1.10,
    "pigeonpeas":  0.75,
    "mothbeans":   0.80,
    "mungbean":    1.00,
    "blackgram":   0.85,
    "lentil":      0.95,
    "pomegranate": 1.50,
    "banana":      0.40,
    "mango":       0.60,
    "grapes":      1.20,
    "watermelon":  0.25,
    "muskmelon":   0.30,
    "apple":       1.00,
    "orange":      0.55,
    "papaya":      0.35,
    "coconut":     0.50,
    "cotton":      0.70,
    "jute":        0.45,
    "coffee":      2.00,
}

# Base fertilizer cost per hectare (USD)
FERTILIZER_COST_PER_HA: float = 120.0

DEFAULT_PRICE: float = 0.50  # fallback price for unknown crops


def get_crop_price(crop_name: str) -> float:
    """Return market price for a crop (case-insensitive lookup)."""
    return CROP_PRICES.get(crop_name.lower(), DEFAULT_PRICE)


def estimate_profit(yield_value: float, crop_name: str,
                    fertilizer_cost: float = FERTILIZER_COST_PER_HA) -> float:
    """
    Estimate profit given yield and crop type.

    Parameters
    ----------
    yield_value    : predicted yield (same unit as crop price denominator)
    crop_name      : name of the crop
    fertilizer_cost: total fertilizer cost in USD

    Returns
    -------
    profit in USD
    """
    price = get_crop_price(crop_name)
    return (yield_value * price) - fertilizer_cost
