from argparse import Namespace
from contextlib import chdir, redirect_stdout
from io import StringIO
import os
from pathlib import Path
from tempfile import TemporaryDirectory
import unittest
from unittest.mock import patch

from carbin_agent.__main__ import run_cli
from carbin_agent.adapters.model_api import OpenAICompatibleModel
from carbin_agent.config import load_api_model, load_local_config


API_CONFIG = """backend = "api"
db = "configured.sqlite3"

[model]
base_url = "https://mock.example/v1"
name = "fixture-model"
api_key = "fixture-key"
timeout_seconds = 12
json_mode = "prompt"
"""


class ConfigTests(unittest.IsolatedAsyncioTestCase):
    def setUp(self):
        directory = self.enterContext(TemporaryDirectory())
        self.enterContext(chdir(directory))
        self.enterContext(patch.dict(os.environ, clear=True))
        self.config_path = Path("carbin.local.toml")

    def args(self, **overrides):
        options = dict(
            backend=None, db=None, command="/status", demo=False, resume=False, check_model=False
        )
        options.update(overrides)
        return Namespace(**options)

    async def test_missing_file_keeps_fake_backend_and_default_database(self):
        config = load_local_config()
        self.assertEqual(config.backend, "fake")
        self.assertEqual(config.db, Path(".carbin.sqlite3"))
        with patch("carbin_agent.config.OpenAICompatibleModel") as make_model:
            with redirect_stdout(StringIO()):
                self.assertEqual(await run_cli(self.args()), 0)
        make_model.assert_not_called()
        self.assertTrue(config.db.is_file())

    async def test_cli_loads_configured_api_and_database_without_flags(self):
        self.config_path.write_text(API_CONFIG, encoding="utf-8-sig")
        with patch(
            "carbin_agent.config.OpenAICompatibleModel", wraps=OpenAICompatibleModel
        ) as make_model:
            with redirect_stdout(StringIO()):
                self.assertEqual(await run_cli(self.args()), 0)
        make_model.assert_called_once_with(
            base_url="https://mock.example/v1",
            api_key="fixture-key",
            model="fixture-model",
            timeout=12.0,
            json_mode=False,
            intent_context_token_budget=1200,
        )
        self.assertTrue(Path("configured.sqlite3").is_file())
        self.assertFalse(Path(".carbin.sqlite3").exists())

    def test_environment_overrides_file_fields_individually(self):
        self.config_path.write_text(API_CONFIG, encoding="utf-8")
        overrides = {
            "CARBIN_API_KEY": "env-key",
            "CARBIN_MODEL_TIMEOUT_SECONDS": "4.5",
            "CARBIN_MODEL_JSON_MODE": "json_object",
        }
        with patch.dict(os.environ, overrides):
            with patch("carbin_agent.config.OpenAICompatibleModel") as make_model:
                _, timeout = load_api_model(load_local_config())
        self.assertEqual(timeout, 4.5)
        make_model.assert_called_once_with(
            base_url="https://mock.example/v1",
            api_key="env-key",
            model="fixture-model",
            timeout=4.5,
            json_mode=True,
            intent_context_token_budget=1200,
        )

    def test_intent_context_budget_is_configurable(self):
        self.config_path.write_text(API_CONFIG + "intent_context_token_budget = 400\n", encoding="utf-8")
        with patch("carbin_agent.config.OpenAICompatibleModel", wraps=OpenAICompatibleModel) as make_model:
            load_api_model(load_local_config())
        self.assertEqual(make_model.call_args.kwargs["intent_context_token_budget"], 400)
        self.config_path.write_text(API_CONFIG + "intent_context_token_budget = true\n", encoding="utf-8")
        with self.assertRaisesRegex(ValueError, "intent_context_token_budget"):
            load_api_model(load_local_config())

    async def test_command_line_overrides_config_backend_and_database(self):
        self.config_path.write_text(API_CONFIG, encoding="utf-8")
        explicit_db = Path("explicit.sqlite3")
        with patch("carbin_agent.config.OpenAICompatibleModel") as make_model:
            with redirect_stdout(StringIO()):
                result = await run_cli(self.args(backend="fake", db=explicit_db))
        self.assertEqual(result, 0)
        make_model.assert_not_called()
        self.assertTrue(explicit_db.is_file())
        self.assertFalse(Path("configured.sqlite3").exists())

    async def test_web_defaults_to_memory_with_the_same_model_and_map_configuration(self):
        self.config_path.write_text(API_CONFIG + """
[navigation]
amap_key = "fixture-map-key"
city = "北京"
origin = "北京南站"

[knowledge]
bocha_api_key = "fixture-bocha-key"
timeout_seconds = 7
""", encoding="utf-8")
        for memory in (False, True):
            with self.subTest(memory=memory), patch("carbin_agent.web.server.run_web") as run_web:
                await run_cli(self.args(memory=memory, web=True, command=None, port=8765, memory_driver=None))
                run_web.assert_awaited_once()
                args, options = run_web.await_args
                self.assertEqual(args[0], Path(".carbin.memory.sqlite3"))
                self.assertIsInstance(args[1], OpenAICompatibleModel)
                self.assertEqual(options["backend"], "api")
                self.assertTrue(options["memory_mode"])
                self.assertIsNotNone(options["map_provider"])
                self.assertEqual(options["default_origin"], "北京南站")
                self.assertEqual(options["experiment"].skill_mode, "fixed")
                self.assertEqual(options["knowledge"].timeout, 7)

    def test_loads_and_validates_an_experiment_group(self):
        self.config_path.write_text('[experiment]\nname = "without-worker"\nworker = false\n', encoding="utf-8")
        experiment = load_local_config().experiment
        self.assertEqual(experiment.name, "without-worker")
        self.assertFalse(experiment.worker)
        self.assertTrue(experiment.security and experiment.critic)
        self.config_path.write_text('[experiment]\ncritic = false\nskill_mode = "evolving"\n', encoding="utf-8")
        with self.assertRaisesRegex(ValueError, "Critic"):
            load_local_config()

    async def test_offline_demo_does_not_load_local_config(self):
        self.config_path.write_text("malformed config [", encoding="utf-8")
        demo_db = Path("offline.sqlite3")
        with patch("carbin_agent.__main__.run_demo") as run_demo:
            self.assertEqual(await run_cli(self.args(demo=True, command=None, db=demo_db)), 0)
        run_demo.assert_awaited_once_with(demo_db)
