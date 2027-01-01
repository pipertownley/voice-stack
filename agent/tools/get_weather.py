"""Current weather and forecasts from Open-Meteo."""

import logging

from pydantic_ai import RunContext, Tool

from clients import HttpClient
from tool_results import tool_error

from .dependencies import RunDeps

logger = logging.getLogger(__name__)

WEATHER_DESCRIPTIONS = {
    0: "clear sky",
    1: "mainly clear",
    2: "partly cloudy",
    3: "overcast",
    45: "fog",
    48: "depositing rime fog",
    51: "light drizzle",
    53: "moderate drizzle",
    55: "dense drizzle",
    56: "light freezing drizzle",
    57: "dense freezing drizzle",
    61: "slight rain",
    63: "moderate rain",
    65: "heavy rain",
    66: "light freezing rain",
    67: "heavy freezing rain",
    71: "slight snowfall",
    73: "moderate snowfall",
    75: "heavy snowfall",
    77: "snow grains",
    80: "slight rain showers",
    81: "moderate rain showers",
    82: "violent rain showers",
    85: "slight snow showers",
    86: "heavy snow showers",
    95: "thunderstorm",
    96: "thunderstorm with slight hail",
    99: "thunderstorm with heavy hail",
}


class WeatherService:
    def __init__(
        self,
        http_client: HttpClient,
        forecast_url: str = "https://api.open-meteo.com/v1/forecast",
        geocoding_url: str = "https://geocoding-api.open-meteo.com/v1/search",
    ) -> None:
        self.http_client = http_client
        self.forecast_url = forecast_url
        self.geocoding_url = geocoding_url

    async def get_weather(self, location: str, forecast_days: int = 3) -> str:
        try:
            return await self._get_weather(location.strip(), forecast_days)
        except Exception as exc:
            logger.warning("weather lookup failed for %r: %s", location, exc)
            return tool_error("getting the weather")

    async def _get_weather(self, location: str, forecast_days: int) -> str:
        forecast_days = min(max(forecast_days, 1), 16)
        geocoding_response = await self.http_client.get(
            self.geocoding_url,
            params={"name": location, "count": 1, "language": "en", "format": "json"},
        )
        geocoding_response.raise_for_status()
        results = geocoding_response.json().get("results") or []
        if not results:
            return f'no location found for "{location}"'
        place = results[0]

        forecast_response = await self.http_client.get(
            self.forecast_url,
            params={
                "latitude": place["latitude"],
                "longitude": place["longitude"],
                "current": (
                    "temperature_2m,apparent_temperature,relative_humidity_2m,"
                    "weather_code,wind_speed_10m"
                ),
                "daily": (
                    "weather_code,temperature_2m_max,temperature_2m_min,"
                    "precipitation_probability_max"
                ),
                "forecast_days": forecast_days,
                "timezone": "auto",
                "temperature_unit": "fahrenheit",
                "wind_speed_unit": "mph",
                "precipitation_unit": "inch",
            },
        )
        forecast_response.raise_for_status()
        forecast = forecast_response.json()

        label = ", ".join(
            dict.fromkeys(
                part
                for part in (place.get("name"), place.get("admin1"), place.get("country"))
                if part
            )
        )
        current = forecast["current"]
        lines = [
            f"Weather for {label}",
            (
                f"Current: {current['temperature_2m']}°F, "
                f"{self._description(current['weather_code'])}; "
                f"feels like {current['apparent_temperature']}°F; "
                f"humidity {current['relative_humidity_2m']}%; "
                f"wind {current['wind_speed_10m']} mph."
            ),
        ]
        daily = forecast["daily"]
        for date, code, high, low, precipitation in zip(
            daily["time"],
            daily["weather_code"],
            daily["temperature_2m_max"],
            daily["temperature_2m_min"],
            daily["precipitation_probability_max"],
        ):
            lines.append(
                f"{date}: high {high}°F, low {low}°F, {self._description(code)}; "
                f"precipitation chance {precipitation}%."
            )
        lines.append("Source: Open-Meteo")
        return "\n".join(lines)

    @staticmethod
    def _description(code: int) -> str:
        return WEATHER_DESCRIPTIONS.get(code, f"unknown conditions (WMO code {code})")


async def get_weather(
    ctx: RunContext[RunDeps], location: str | None = None, forecast_days: int = 3
) -> str:
    """Get current weather and a daily forecast for a location. Use for questions
    about temperature, precipitation, or weather conditions now or in the future.

    Args:
        location: city, postal code, or place name; include a state or country
            to narrow ambiguous names; defaults to Fort Collins, CO
        forecast_days: number of daily forecasts, 1 to 16; defaults to 3
    """
    location = (location or "").strip() or "Fort Collins, CO"
    return await ctx.deps.tools.weather.get_weather(location, forecast_days)


tool = Tool(get_weather, require_parameter_descriptions=True)
