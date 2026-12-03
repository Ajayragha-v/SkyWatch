"""Indian Central Pollution Control Board (CPCB) NAAQS AQI calculator.

Adapted from Milestone_2/SkyWatch/app/utils/aqi_calculator.py.
"""

from __future__ import annotations

from typing import Any, Dict, Optional

BREAKPOINTS = {
    "pm25": [
        (0.0, 30.0, 0, 50),
        (30.1, 60.0, 51, 100),
        (60.1, 90.0, 101, 200),
        (90.1, 120.0, 201, 300),
        (120.1, 250.0, 301, 400),
        (250.1, 500.0, 401, 500),
    ],
    "pm10": [
        (0.0, 50.0, 0, 50),
        (50.1, 100.0, 51, 100),
        (100.1, 250.0, 101, 200),
        (250.1, 350.0, 201, 300),
        (350.1, 430.0, 301, 400),
        (430.1, 600.0, 401, 500),
    ],
    "no2": [
        (0.0, 40.0, 0, 50),
        (40.1, 80.0, 51, 100),
        (80.1, 180.0, 101, 200),
        (180.1, 280.0, 201, 300),
        (280.1, 400.0, 301, 400),
        (400.1, 800.0, 401, 500),
    ],
    "o3": [
        (0.0, 50.0, 0, 50),
        (50.1, 100.0, 51, 100),
        (100.1, 168.0, 101, 200),
        (168.1, 208.0, 201, 300),
        (208.1, 748.0, 301, 400),
        (748.1, 1000.0, 401, 500),
    ],
    "co": [
        (0.0, 1.0, 0, 50),
        (1.01, 2.0, 51, 100),
        (2.01, 10.0, 101, 200),
        (10.01, 17.0, 201, 300),
        (17.01, 34.0, 301, 400),
        (34.01, 50.0, 401, 500),
    ],
}


def compute_sub_index(concentration: Optional[float], pollutant_key: str) -> Optional[int]:
    if concentration is None or concentration < 0:
        return None
    brackets = BREAKPOINTS.get(pollutant_key.lower())
    if not brackets:
        return None

    _, last_b_hi, _, last_i_hi = brackets[-1]
    if concentration > last_b_hi:
        return int(last_i_hi)

    for idx, (b_lo, b_hi, i_lo, i_hi) in enumerate(brackets):
        lower = 0.0 if idx == 0 else brackets[idx - 1][1]
        if lower <= concentration <= b_hi:
            sub = ((i_hi - i_lo) / (b_hi - b_lo)) * (concentration - b_lo) + i_lo
            return int(round(max(0.0, sub)))
    return None


def get_aqi_category(aqi_val: int) -> Dict[str, str]:
    if aqi_val <= 50:
        return {"category": "Good", "color": "#10b981", "health_implication": "Minimal impact. Clean air condition."}
    if aqi_val <= 100:
        return {"category": "Satisfactory", "color": "#84cc16", "health_implication": "Minor breathing discomfort to sensitive people."}
    if aqi_val <= 200:
        return {"category": "Moderate", "color": "#eab308", "health_implication": "Breathing discomfort to people with lung, asthma, or heart disease."}
    if aqi_val <= 300:
        return {"category": "Poor", "color": "#f97316", "health_implication": "Breathing discomfort to most people on prolonged exposure."}
    if aqi_val <= 400:
        return {"category": "Very Poor", "color": "#ef4444", "health_implication": "Respiratory illness on prolonged exposure; avoid strenuous outdoor activity."}
    return {"category": "Severe", "color": "#be123c", "health_implication": "Affects healthy people and severely impacts sensitive groups. Emergency mitigation advised."}


def calculate_cpcb_aqi(
    pm25: Optional[float],
    pm10: Optional[float],
    no2: Optional[float],
    o3: Optional[float],
    co: Optional[float] = None,
) -> Dict[str, Any]:
    co_mg = (co / 1000.0 if co is not None and co > 50.0 else co)
    sub_indices = {
        "PM2.5": compute_sub_index(pm25, "pm25"),
        "PM10": compute_sub_index(pm10, "pm10"),
        "NO2": compute_sub_index(no2, "no2"),
        "O3": compute_sub_index(o3, "o3"),
        "CO": compute_sub_index(co_mg, "co"),
    }
    valid = {k: v for k, v in sub_indices.items() if v is not None}
    if not valid:
        return {
            "aqi": None,
            "prominent_pollutant": None,
            "category": "Unavailable",
            "color": "#64748b",
            "health_implication": "Insufficient pollutant data to compute CPCB AQI.",
            "sub_indices": sub_indices,
        }
    prominent = max(valid, key=lambda k: valid[k])
    overall = valid[prominent]
    cat = get_aqi_category(overall)
    return {
        "aqi": overall,
        "prominent_pollutant": prominent,
        "category": cat["category"],
        "color": cat["color"],
        "health_implication": cat["health_implication"],
        "sub_indices": sub_indices,
    }
