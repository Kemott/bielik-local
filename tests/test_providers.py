"""Tests for local and OpenAI-compatible provider implementations."""
import json
import sys
import unittest
from io import BytesIO
from pathlib import Path
from unittest.mock import Mock, patch
from urllib.error import HTTPError, URLError

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "src"))
from bielik import Agent, APIModelProvider, BielikLocalProvider, ProviderError, ProviderTimeoutError, RemoteGPUProvider
from bielik.message import Message
from bielik.response import ToolCall


class APIModelProviderTests(unittest.TestCase):
    def test_posts_chat_messages_and_tool_definitions(self):
        provider = APIModelProvider(
            model="example-model",
            base_url="https://models.example.test/v1",
            api_key="secret",
            timeout=12,
        )
        response_body = {
            "choices": [{"message": {
                "role": "assistant",
                "content": None,
                "tool_calls": [{
                    "id": "call_1",
                    "type": "function",
                    "function": {"name": "lookup", "arguments": '{"key":"abc"}'},
                }],
            }}]
        }
        fake_response = Mock()
        fake_response.__enter__ = Mock(return_value=fake_response)
        fake_response.__exit__ = Mock(return_value=False)
        fake_response.read.return_value = json.dumps(response_body).encode()

        with patch("bielik.providers.remote.urlopen", return_value=fake_response) as open_url:
            result = provider.generate_response(
                [Message(role="user", content="Find abc")],
                [{"name": "lookup", "description": "Look up", "parameters": {"type": "object"}}],
            )

        self.assertEqual(result.tool_calls, (ToolCall("call_1", "lookup", {"key": "abc"}),))
        request = open_url.call_args.args[0]
        self.assertEqual(request.full_url, "https://models.example.test/v1/chat/completions")
        self.assertEqual(request.get_header("Authorization"), "Bearer secret")
        payload = json.loads(request.data)
        self.assertEqual(payload["model"], "example-model")
        self.assertEqual(payload["tool_choice"], "auto")
        self.assertEqual(open_url.call_args.kwargs["timeout"], 12)

    def test_accepts_already_complete_endpoint_and_custom_headers(self):
        provider = APIModelProvider(
            model="local-model",
            base_url="http://127.0.0.1:8080/v1/chat/completions",
            headers={"X-Client": "bielik-local"},
        )
        fake_response = Mock()
        fake_response.__enter__ = Mock(return_value=fake_response)
        fake_response.__exit__ = Mock(return_value=False)
        fake_response.read.return_value = b'{"choices":[{"message":{"content":"OK"}}]}'
        with patch("bielik.providers.remote.urlopen", return_value=fake_response) as open_url:
            self.assertEqual(provider.generate([Message(role="user", content="Hi")]), "OK")
        self.assertEqual(open_url.call_args.args[0].full_url, provider.endpoint)
        self.assertEqual(open_url.call_args.args[0].get_header("X-client"), "bielik-local")

    def test_limits_remote_response_size(self):
        provider = APIModelProvider(
            model="m",
            base_url="https://models.example.test/v1",
            max_response_bytes=10,
        )
        fake_response = Mock()
        fake_response.__enter__ = Mock(return_value=fake_response)
        fake_response.__exit__ = Mock(return_value=False)
        fake_response.read.return_value = b"x" * 11
        with patch("bielik.providers.remote.urlopen", return_value=fake_response):
            with self.assertRaises(ProviderError):
                provider.generate([Message(role="user", content="Hi")])

    def test_rejects_invalid_configuration(self):
        with self.assertRaises(ValueError):
            APIModelProvider(model="", base_url="https://example.test")
        with self.assertRaises(ValueError):
            APIModelProvider(model="m", base_url="file:///tmp/model")
        with self.assertRaises(ValueError):
            APIModelProvider(model="m", base_url="https://example.test", timeout=0)

    def test_translates_network_timeout(self):
        provider = APIModelProvider(model="m", base_url="https://models.example.test/v1")
        with patch(
            "bielik.providers.remote.urlopen",
            side_effect=URLError(TimeoutError("timed out")),
        ):
            with self.assertRaises(ProviderTimeoutError):
                provider.generate([Message(role="user", content="Hi")])

    def test_reports_http_error_without_exposing_credentials(self):
        provider = APIModelProvider(
            model="m",
            base_url="https://models.example.test/v1",
            api_key="do-not-print",
        )
        error = HTTPError(
            "https://models.example.test/v1/chat/completions",
            429,
            "rate limited",
            {},
            BytesIO(b"rate limit"),
        )
        with patch("bielik.providers.remote.urlopen", side_effect=error):
            with self.assertRaises(ProviderError) as raised:
                provider.generate([Message(role="user", content="Hi")])
        self.assertIn("HTTP 429", str(raised.exception))
        self.assertNotIn("do-not-print", str(raised.exception))

    def test_remote_gpu_provider_uses_same_compatible_contract(self):
        provider = RemoteGPUProvider(model="served-model", base_url="http://gpu-box:8000/v1")
        self.assertEqual(provider.model, "served-model")
        self.assertEqual(provider.endpoint, "http://gpu-box:8000/v1/chat/completions")


class AgentProviderTests(unittest.TestCase):
    def test_agent_accepts_custom_provider_without_loading_local_model(self):
        provider = Mock()
        provider.generate.return_value = "remote response"
        agent = Agent(system_prompt="Be useful.", provider=provider)
        self.assertEqual(agent.ask("Hello"), "remote response")
        provider.generate.assert_called_once()

    def test_agent_closes_provider_when_requested(self):
        provider = Mock()
        agent = Agent(provider=provider)
        agent.close()
        provider.close.assert_called_once()

    def test_agent_context_manager_closes_provider(self):
        provider = Mock()
        with Agent(provider=provider) as agent:
            self.assertIsNotNone(agent)
        provider.close.assert_called_once()

    def test_local_configuration_and_provider_cannot_be_mixed(self):
        with self.assertRaises(ValueError):
            Agent(model_path="model.gguf", provider=Mock())

    def test_local_provider_wraps_bielik_model(self):
        with patch("bielik.providers.local.BielikModel") as model_class:
            provider = BielikLocalProvider(model_path="model.gguf", gpu=False)
        model_class.assert_called_once_with(model_path="model.gguf", gpu=False, context_size=8192)
        self.assertIs(provider.model, model_class.return_value)


if __name__ == "__main__":
    unittest.main()
