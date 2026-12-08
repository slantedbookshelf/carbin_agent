"""Assemble the cabin workflow for CLI, Web, and MCP entry points."""

from .adapters.sqlite_store import SqliteStore
from .adapters.memory_store import MemoryStore
from .agents.roles import FakeModel, ModelPort
from .agents.tools import MapProvider, SimulatedNavigation, ToolGateway, navigation_readers
from .cabin.media import MediaCommands
from .cabin.vehicle import VehicleControls
from .cabin.workflow import CabinCommands, TripWorkflow
from .skills.evolution import SkillStore


def build(
    store: SqliteStore, model: ModelPort | None = None, *,
    model_timeout: float = 5, run_timeout: float = 30,
    map_provider: MapProvider | None = None, default_origin: str = "公司", skills: SkillStore | None = None,
    media: MediaCommands | None = None,
) -> tuple[CabinCommands, TripWorkflow]:
    if model is None:
        model = FakeModel()
    tools = ToolGateway(navigation_readers(map_provider), SimulatedNavigation(store), vehicle=VehicleControls(store))
    map_timeout = 3 * map_provider.timeout + 1 if map_provider is not None else None
    return (
        CabinCommands(
            store, model, tools, model_timeout=model_timeout, run_timeout=run_timeout + 2 * (map_timeout or 0),
            default_origin=default_origin,
            media=media,
        ),
        TripWorkflow(store, model, tools, model_timeout=model_timeout, map_timeout=map_timeout, skills=skills),
    )


def build_memory(store: MemoryStore):
    from .cabin.memory import MemoryManager

    commands, workflow = build(store)
    return MemoryManager(store, commands, workflow)
