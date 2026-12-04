"""Weather forecasts and general irrigation guidance for Pakistani cities."""

import json
from typing import Any, Dict, List
from urllib.error import HTTPError, URLError
from urllib.parse import urlencode
from urllib.request import Request, urlopen


PAKISTAN_CITIES: Dict[str, Dict[str, float]] = {
    "Karachi": {"latitude": 24.8607, "longitude": 67.0011},
    "Lahore": {"latitude": 31.5204, "longitude": 74.3587},
    "Islamabad": {"latitude": 33.6844, "longitude": 73.0479},
    "Peshawar": {"latitude": 34.0151, "longitude": 71.5249},
    "Quetta": {"latitude": 30.1798, "longitude": 66.9750},
    "Gilgit": {"latitude": 35.9208, "longitude": 74.3087},
}

_WMO_DESCRIPTIONS = {
    0: "Clear sky",
    1: "Mainly clear",
    2: "Partly cloudy",
    3: "Overcast",
    45: "Fog",
    48: "Depositing rime fog",
    51: "Light drizzle",
    53: "Moderate drizzle",
    55: "Dense drizzle",
    56: "Light freezing drizzle",
    57: "Dense freezing drizzle",
    61: "Slight rain",
    63: "Moderate rain",
    65: "Heavy rain",
    66: "Light freezing rain",
    67: "Heavy freezing rain",
    71: "Slight snow",
    73: "Moderate snow",
    75: "Heavy snow",
    77: "Snow grains",
    80: "Slight rain showers",
    81: "Moderate rain showers",
    82: "Violent rain showers",
    85: "Slight snow showers",
    86: "Heavy snow showers",
    95: "Thunderstorm",
    96: "Thunderstorm with slight hail",
    99: "Thunderstorm with heavy hail",
}


def describe_weather_code(code: int) -> str:
    """Return a short text description for a WMO weather code."""
    return _WMO_DESCRIPTIONS.get(code, "Unknown conditions")


def fetch_city_forecast(city: str) -> Dict[str, Any]:
    """Fetch current conditions and eight local daily entries for a city."""
    if city not in PAKISTAN_CITIES:
        raise ValueError(f"Unsupported city: {city}")

    location = PAKISTAN_CITIES[city]
    query = urlencode(
        {
            "latitude": location["latitude"],
            "longitude": location["longitude"],
            "current": (
                "temperature_2m,relative_humidity_2m,apparent_temperature,"
                "precipitation,weather_code,wind_speed_10m"
            ),
            "daily": (
                "weather_code,temperature_2m_max,temperature_2m_min,"
                "precipitation_sum,precipitation_probability_max,"
                "et0_fao_evapotranspiration"
            ),
            "timezone": "Asia/Karachi",
            "forecast_days": 8,
        }
    )
    request = Request(
        f"https://api.open-meteo.com/v1/forecast?{query}",
        headers={"User-Agent": "PlantLeafDiseaseSegmentation/1.0"},
    )

    try:
        with urlopen(request, timeout=20) as response:
            data = json.loads(response.read().decode("utf-8"))
    except HTTPError as exc:
        raise RuntimeError(
            f"Weather service returned HTTP {exc.code} for {city}."
        ) from exc
    except URLError as exc:
        raise RuntimeError(
            f"Could not reach the weather service for {city}: {exc.reason}"
        ) from exc
    except (OSError, json.JSONDecodeError) as exc:
        raise RuntimeError(f"Could not read the weather response for {city}.") from exc

    if not isinstance(data, dict):
        raise RuntimeError(f"Weather service returned an invalid response for {city}.")
    if data.get("error"):
        raise RuntimeError(
            f"Weather service error for {city}: {data.get('reason', 'unknown error')}"
        )

    current = data.get("current")
    daily = data.get("daily")
    required_current_fields = (
        "time",
        "temperature_2m",
        "relative_humidity_2m",
        "apparent_temperature",
        "precipitation",
        "weather_code",
        "wind_speed_10m",
    )
    required_daily_fields = (
        "time",
        "weather_code",
        "temperature_2m_max",
        "temperature_2m_min",
        "precipitation_sum",
        "precipitation_probability_max",
        "et0_fao_evapotranspiration",
    )
    if not isinstance(current, dict) or not isinstance(daily, dict):
        raise RuntimeError(f"Weather response for {city} is missing forecast data.")
    if any(field not in current for field in required_current_fields):
        raise RuntimeError(f"Weather response for {city} is missing current conditions.")
    if any(
        field not in daily or not isinstance(daily[field], list)
        for field in required_daily_fields
    ):
        raise RuntimeError(f"Weather response for {city} is missing daily fields.")
    if any(len(daily[field]) < 8 for field in required_daily_fields):
        raise RuntimeError(f"Weather response for {city} has fewer than 8 forecast days.")

    return data


def irrigation_suggestion(
    precipitation_mm: float,
    precipitation_probability: float,
    et0_mm: float,
    max_temperature_c: float,
) -> str:
    """Give conservative weather-based guidance; soil and crop needs still apply."""
    if precipitation_mm >= 8:
        return "Rain forecast is substantial; postpone scheduled irrigation and check root-zone moisture afterward."
    if precipitation_mm >= 3:
        return "Some rain is forecast; reduce or delay irrigation, then check soil moisture."
    if precipitation_probability >= 60:
        return "Rain is possible; check the short-term forecast and soil before irrigating."
    if et0_mm >= 5.5 or max_temperature_c >= 35:
        return "High evaporative demand; check root-zone soil and irrigate early if it is dry."
    if et0_mm >= 3.5 or max_temperature_c >= 30:
        return "Moderate demand; follow crop and soil-moisture needs, preferably irrigating in the morning."
    return "Lower weather-driven demand; avoid overwatering and irrigate only if the root zone is dry."


def seven_day_forecast(data: Dict[str, Any]) -> List[Dict[str, Any]]:
    """Convert the API's eight entries into tomorrow plus the next seven days."""
    daily = data["daily"]
    forecast: List[Dict[str, Any]] = []
    for index in range(1, 8):
        rain = float(daily["precipitation_sum"][index] or 0)
        rain_probability = int(daily["precipitation_probability_max"][index] or 0)
        et0 = float(daily["et0_fao_evapotranspiration"][index] or 0)
        max_temp = float(daily["temperature_2m_max"][index])
        forecast.append(
            {
                "date": daily["time"][index],
                "weather_code": int(daily["weather_code"][index]),
                "temperature_max_c": max_temp,
                "temperature_min_c": float(daily["temperature_2m_min"][index]),
                "precipitation_mm": rain,
                "precipitation_probability": rain_probability,
                "et0_mm": et0,
                "irrigation": irrigation_suggestion(
                    rain, rain_probability, et0, max_temp
                ),
            }
        )
    return forecast
