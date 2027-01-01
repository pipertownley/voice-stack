from unittest.mock import MagicMock, call

from tool_results import is_tool_error
from tools.get_weather import WeatherService


def response(data):
    return MagicMock(json=MagicMock(return_value=data))


async def test_weather_returns_current_conditions_and_daily_forecast(mock_http_client):
    mock_http_client.get.side_effect = [
        response(
            {
                "results": [
                    {
                        "name": "Fort Collins",
                        "admin1": "Colorado",
                        "country": "United States",
                        "latitude": 40.58526,
                        "longitude": -105.08442,
                    }
                ]
            }
        ),
        response(
            {
                "current": {
                    "temperature_2m": 52.2,
                    "apparent_temperature": 46.2,
                    "relative_humidity_2m": 25,
                    "weather_code": 3,
                    "wind_speed_10m": 1.0,
                },
                "daily": {
                    "time": ["2026-12-31", "2027-01-01", "2027-01-02"],
                    "weather_code": [3, 3, 51],
                    "temperature_2m_max": [53.8, 53.7, 46.7],
                    "temperature_2m_min": [27.7, 26.7, 25.1],
                    "precipitation_probability_max": [3, 0, 13],
                },
            }
        ),
    ]

    result = await WeatherService(mock_http_client).get_weather("Fort Collins, Colorado")

    assert result == (
        "Weather for Fort Collins, Colorado, United States\n"
        "Current: 52.2°F, overcast; feels like 46.2°F; humidity 25%; wind 1.0 mph.\n"
        "2026-12-31: high 53.8°F, low 27.7°F, overcast; precipitation chance 3%.\n"
        "2027-01-01: high 53.7°F, low 26.7°F, overcast; precipitation chance 0%.\n"
        "2027-01-02: high 46.7°F, low 25.1°F, light drizzle; precipitation chance 13%.\n"
        "Source: Open-Meteo"
    )
    mock_http_client.get.assert_has_awaits(
        [
            call(
                "https://geocoding-api.open-meteo.com/v1/search",
                params={
                    "name": "Fort Collins, Colorado",
                    "count": 1,
                    "language": "en",
                    "format": "json",
                },
            ),
            call(
                "https://api.open-meteo.com/v1/forecast",
                params={
                    "latitude": 40.58526,
                    "longitude": -105.08442,
                    "current": (
                        "temperature_2m,apparent_temperature,relative_humidity_2m,"
                        "weather_code,wind_speed_10m"
                    ),
                    "daily": (
                        "weather_code,temperature_2m_max,temperature_2m_min,"
                        "precipitation_probability_max"
                    ),
                    "forecast_days": 3,
                    "timezone": "auto",
                    "temperature_unit": "fahrenheit",
                    "wind_speed_unit": "mph",
                    "precipitation_unit": "inch",
                },
            ),
        ]
    )


async def test_weather_reports_an_unknown_location(mock_http_client):
    """Open-Meteo omits `results` when geocoding finds no match."""
    mock_http_client.get.return_value = response({"generationtime_ms": 0.08})

    result = await WeatherService(mock_http_client).get_weather("Qzzrxv Notaplace")

    assert result == 'no location found for "Qzzrxv Notaplace"'
    mock_http_client.get.assert_awaited_once()


async def test_weather_failure_is_marked_as_an_error(mock_http_client):
    mock_http_client.get.side_effect = RuntimeError("upstream connection failed")

    result = await WeatherService(mock_http_client).get_weather("Fort Collins")

    assert is_tool_error(result)
    assert "upstream connection failed" not in result


async def test_weather_limits_forecasts_to_sixteen_days(mock_http_client):
    mock_http_client.get.side_effect = [
        response(
            {
                "results": [
                    {
                        "name": "Boston",
                        "admin1": "Massachusetts",
                        "country": "United States",
                        "latitude": 42.36,
                        "longitude": -71.06,
                    }
                ]
            }
        ),
        response(
            {
                "current": {
                    "temperature_2m": 40.0,
                    "apparent_temperature": 35.0,
                    "relative_humidity_2m": 60,
                    "weather_code": 2,
                    "wind_speed_10m": 8.0,
                },
                "daily": {
                    "time": ["2026-12-31"],
                    "weather_code": [2],
                    "temperature_2m_max": [42.0],
                    "temperature_2m_min": [30.0],
                    "precipitation_probability_max": [10],
                },
            }
        ),
    ]

    await WeatherService(mock_http_client).get_weather("Boston", forecast_days=17)

    assert mock_http_client.get.await_args_list[1].kwargs["params"]["forecast_days"] == 16
