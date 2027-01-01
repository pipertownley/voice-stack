"""Live Open-Meteo contract; run with OPEN_METEO_CONTRACT=1."""

import os

import pytest

from clients import HttpClient
from tool_results import is_tool_error
from tools.get_weather import WeatherService

pytestmark = pytest.mark.skipif(
    os.environ.get("OPEN_METEO_CONTRACT") != "1",
    reason="live Open-Meteo contract disabled",
)


async def test_open_meteo_resolves_boston_and_returns_current_and_daily_weather():
    client = HttpClient(timeout=30.0)
    await client.start()
    try:
        result = await WeatherService(client).get_weather("Boston", forecast_days=2)
    finally:
        await client.close()

    assert not is_tool_error(result)
    lines = result.splitlines()
    assert lines[0].startswith("Weather for Boston")
    assert lines[1].startswith("Current: ")
    assert len(lines) == 5
    assert lines[-1] == "Source: Open-Meteo"
