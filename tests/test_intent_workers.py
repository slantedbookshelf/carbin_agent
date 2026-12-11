import asyncio
from contextlib import closing
from threading import Barrier, get_ident
import unittest
from unittest.mock import patch

from carbin_agent.adapters.sqlite_store import SqliteStore
from carbin_agent.bootstrap import build
from carbin_agent.agents.roles import FakeModel, LeadAgent
from carbin_agent.cabin import intent_workers
from carbin_agent.cabin.media import MediaReply


class IntentWorkerTests(unittest.IsolatedAsyncioTestCase):
    def setUp(self):
        self.store = self.enterContext(closing(SqliteStore(":memory:")))
        self.commands, _ = build(self.store, media=object())

    async def test_independent_actions_use_two_threads_and_overlap(self):
        barrier = Barrier(2, timeout=3)
        worker_ids = set()
        decode = intent_workers.to_command
        playback_started = asyncio.Event()
        vehicle_started = asyncio.Event()
        owner_thread = get_ident()

        def decode_in_worker(batch):
            worker_ids.add(get_ident())
            barrier.wait()
            return decode(batch)

        write = self.commands.tools.write_vehicle

        async def vehicle(*args, **kwargs):
            self.assertEqual(get_ident(), owner_thread)
            vehicle_started.set()
            await playback_started.wait()
            return await write(*args, **kwargs)

        async def play(song, *_args, **_kwargs):
            self.assertEqual(song.title, "遇见")
            playback_started.set()
            await vehicle_started.wait()
            return MediaReply("正在播放《遇见》。", outcome="playing")

        self.commands.tools.write_vehicle = vehicle
        self.commands.media = type("Media", (), {"play": staticmethod(play)})()
        with patch.object(intent_workers, "to_command", decode_in_worker):
            result = await asyncio.wait_for(self.commands.submit("空调调到24度，并且播放孙燕姿的《遇见》"), 5)
        self.assertEqual(len(worker_ids), 2)
        self.assertEqual([item["status"] for item in result.worker_results], ["completed", "completed"])
        self.assertEqual(self.store.get_vehicle_state()["climate"]["temperature_c"], 24)

    async def test_explicit_dependency_blocks_playback_when_climate_fails(self):
        async def write(*_args, **_kwargs):
            raise TimeoutError

        self.commands.tools.write_vehicle = write
        result = await self.commands.submit("先把空调调到24度，再播放孙燕姿的《遇见》")
        self.assertEqual([item["status"] for item in result.worker_results], ["unconfirmed", "blocked"])

    async def test_unordered_conflicting_writes_are_clarified(self):
        result = await self.commands.submit("空调调到24度，同时空调调到22度")
        self.assertEqual([item["status"] for item in result.worker_results], ["waiting_user", "waiting_user"])
        self.assertFalse(self.store.recent_vehicle_actions())

    async def test_ordered_writes_can_update_same_setting(self):
        result = await self.commands.submit("先把空调调到24度，再把空调调到22度")
        self.assertEqual([item["status"] for item in result.worker_results], ["completed", "completed"])
        self.assertEqual([item["arguments"]["temperature_c"] for item in result.vehicle_result["receipts"]], [24, 22])

    async def test_failed_worker_keeps_independent_vehicle_receipt(self):
        async def play(*_args, **_kwargs):
            raise ConnectionError

        self.commands.media = type("Media", (), {"play": staticmethod(play)})()
        result = await self.commands.submit("播放孙燕姿的《遇见》，同时把空调调到24度")
        self.assertEqual([item["status"] for item in result.worker_results], ["unconfirmed", "completed"])
        self.assertEqual(result.vehicle_result["state"]["climate"]["temperature_c"], 24)

    async def test_cancelled_batch_cancels_workers_before_returning(self):
        batch, _ = await LeadAgent(FakeModel()).understand("空调调到24度，同时查天气", None)
        entered = {item.id: asyncio.Event() for item in batch.intents}
        stopped = set()

        async def execute(item, _command):
            entered[item.id].set()
            try:
                await asyncio.Future()
            finally:
                stopped.add(item.id)

        task = asyncio.create_task(intent_workers.run_intent_workers(batch.intents, execute, None))
        try:
            await asyncio.wait_for(asyncio.gather(*(event.wait() for event in entered.values())), 3)
        finally:
            task.cancel()
            with self.assertRaises(asyncio.CancelledError):
                await task
        self.assertEqual(stopped, set(entered))
