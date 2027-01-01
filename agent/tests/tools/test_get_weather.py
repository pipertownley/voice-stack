from types import SimpleNamespace
from unittest.mock import AsyncMock

from tools import TOOL_NAMES
from tools.get_weather import get_weather


async def test_get_weather_passes_location_and_forecast_days(deps, ctx):
    deps.tools.weather = SimpleNamespace(get_weather=AsyncMock(return_value="Boston weather"))

    result = await get_weather(ctx, location="Boston", forecast_days=7)

    assert result == "Boston weather"
    deps.tools.weather.get_weather.assert_awaited_once_with("Boston", 7)


async def test_get_weather_defaults_to_fort_collins(deps, ctx):
    deps.tools.weather = SimpleNamespace(get_weather=AsyncMock(return_value="Fort Collins weather"))

    result = await get_weather(ctx)

    assert result == "Fort Collins weather"
    deps.tools.weather.get_weather.assert_awaited_once_with("Fort Collins, CO", 3)


def test_get_weather_is_registered():
    assert "get_weather" in TOOL_NAMES
