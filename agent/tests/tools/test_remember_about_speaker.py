from unittest.mock import AsyncMock

from tools.remember_about_speaker import remember_about_speaker


async def test_remember_passes_relation_and_object(deps, ctx, memory_service):
    memory_service.remember = AsyncMock(return_value="remembered: works_as plumber")

    await remember_about_speaker(ctx, relation="works_as", object="plumber")

    memory_service.remember.assert_awaited_once_with("spk-1", "works_as", "plumber")
