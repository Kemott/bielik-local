"""Focused tests for the public agent API and GPU fallback."""

import sys
import unittest
import warnings
from pathlib import Path
from tempfile import TemporaryDirectory
from types import ModuleType
from unittest.mock import patch

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "src"))

from bielik import Agent
from bielik.downloader import ensure_model
from bielik.message import Message
from bielik.model import BielikModel


class AgentTests(unittest.TestCase):
    def test_ask_returns_text_and_remembers_conversation(self) -> None:
        with patch("bielik.agent.BielikLocalProvider") as model_class:
            model_class.return_value.generate.return_value = "Poznań leży nad Wartą."
            agent = Agent(system_prompt="Odpowiadaj krótko.")

            response = agent.ask("Opisz Poznań")

            self.assertEqual(response, "Poznań leży nad Wartą.")
            model_class.return_value.generate.assert_called_once_with(
                [
                    Message(role="system", content="Odpowiadaj krótko."),
                    Message(role="user", content="Opisz Poznań"),
                ]
            )
            self.assertEqual(
                agent._history[-1],
                Message(role="assistant", content="Poznań leży nad Wartą."),
            )

    def test_clear_preserves_system_prompt(self) -> None:
        with patch("bielik.agent.BielikLocalProvider"):
            agent = Agent(system_prompt="Odpowiadaj krótko.")
            agent._history.append(Message(role="user", content="Pytanie"))

            agent.clear()

            self.assertEqual(
                agent._history,
                [Message(role="system", content="Odpowiadaj krótko.")],
            )


class ModelTests(unittest.TestCase):
    def test_auto_mode_falls_back_to_cpu_after_gpu_load_failure(self) -> None:
        calls: list[dict[str, object]] = []

        class FakeLlama:
            def __init__(self, **options) -> None:
                calls.append(options)
                if "n_gpu_layers" in options:
                    raise RuntimeError("CUDA initialization failed")

        fake_module = ModuleType("llama_cpp")
        fake_module.Llama = FakeLlama
        with (
            patch.dict(sys.modules, {"llama_cpp": fake_module}),
            patch("bielik.model.ensure_model", return_value=Path("model.gguf")),
            patch("bielik.model.supports_cuda", return_value=True),
            warnings.catch_warnings(record=True) as caught_warnings,
        ):
            warnings.simplefilter("always")
            model = BielikModel(gpu="auto")

        self.assertIsInstance(model._model, FakeLlama)
        self.assertIn("n_gpu_layers", calls[0])
        self.assertNotIn("n_gpu_layers", calls[1])
        self.assertTrue(
            any(
                "falling back to CPU" in str(w.message)
                for w in caught_warnings
            )
        )


class DownloaderTests(unittest.TestCase):
    def test_default_model_download_is_saved_in_models_directory(self) -> None:
        with TemporaryDirectory() as directory:
            models_directory = Path(directory)

            def fake_download(repo_id: str, filename: str, local_dir: str) -> str:
                model_file = Path(local_dir) / filename
                model_file.write_bytes(b"gguf")
                return str(model_file)

            fake_module = ModuleType("huggingface_hub")
            fake_module.hf_hub_download = fake_download
            with (
                patch.dict(sys.modules, {"huggingface_hub": fake_module}),
                patch("bielik.downloader.MODELS_DIRECTORY", models_directory),
            ):
                model_path = ensure_model()

            self.assertTrue(model_path.is_file())
            self.assertEqual(model_path.parent, models_directory)


if __name__ == "__main__":
    unittest.main()
