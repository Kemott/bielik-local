"""Tests for structured model responses and function calls."""
import sys
import unittest
from pathlib import Path
from unittest.mock import Mock

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "src"))
from bielik.message import Message
from bielik.model import BielikModel
from bielik.response import ModelResponse, ToolCall


class ModelResponseTests(unittest.TestCase):
    def test_parses_text_response(self):
        response = ModelResponse.from_chat_completion({
            "choices": [{"message": {"role": "assistant", "content": "Hello"}}]
        })
        self.assertEqual(response.content, "Hello")
        self.assertEqual(response.tool_calls, ())

    def test_parses_tool_call_with_json_string_arguments(self):
        response = ModelResponse.from_chat_completion({
            "choices": [{"message": {
                "role": "assistant",
                "content": None,
                "tool_calls": [{
                    "id": "call_1",
                    "type": "function",
                    "function": {"name": "add", "arguments": '{"left": 2, "right": 3}'},
                }],
            }}]
        })
        self.assertEqual(response.tool_calls, (ToolCall("call_1", "add", {"left": 2, "right": 3}),))
        self.assertEqual(response.tool_calls[0].as_dict()["function"]["name"], "add")

    def test_rejects_malformed_tool_call_arguments(self):
        with self.assertRaises(ValueError):
            ModelResponse.from_chat_completion({
                "choices": [{"message": {
                    "content": None,
                    "tool_calls": [{
                        "id": "call_1",
                        "function": {"name": "add", "arguments": "not-json"},
                    }],
                }}]
            })

    def test_rejects_non_object_message_and_duplicate_tool_ids(self):
        with self.assertRaises(ValueError):
            ModelResponse.from_chat_completion({"choices": [{"message": []}]})
        call = {
            "id": "same",
            "function": {"name": "lookup", "arguments": "{}"},
        }
        with self.assertRaises(ValueError):
            ModelResponse.from_chat_completion({
                "choices": [{"message": {"content": None, "tool_calls": [call, call]}}]
            })

    def test_rejects_non_standard_json_numbers(self):
        with self.assertRaises(ValueError):
            ModelResponse.from_chat_completion({
                "choices": [{"message": {
                    "content": None,
                    "tool_calls": [{
                        "id": "call_1",
                        "function": {"name": "number", "arguments": '{"value": NaN}'},
                    }],
                }}]
            })

    def test_rejects_response_without_content_or_calls(self):
        with self.assertRaises(ValueError):
            ModelResponse.from_chat_completion({
                "choices": [{"message": {"content": None}}]
            })

    def test_message_serializes_tool_metadata(self):
        message = Message(
            role="assistant",
            content=None,
            tool_calls=[{"id": "call_1", "type": "function"}],
        )
        self.assertEqual(message.as_dict()["tool_calls"][0]["id"], "call_1")
        tool_result = Message(role="tool", content='{"result": 5}', name="add", tool_call_id="call_1")
        self.assertEqual(tool_result.as_dict()["tool_call_id"], "call_1")

    def test_model_passes_tool_definitions_to_backend(self):
        model = BielikModel.__new__(BielikModel)
        model._model = Mock()
        model._model.create_chat_completion.return_value = {
            "choices": [{"message": {
                "content": None,
                "tool_calls": [{
                    "id": "call_1",
                    "function": {"name": "add", "arguments": '{"left":1,"right":2}'},
                }],
            }}]
        }
        definition = {"name": "add", "description": "Add", "parameters": {"type": "object"}}
        response = model.generate_response(
            [Message(role="user", content="Add 1 and 2")],
            [definition],
        )
        self.assertEqual(response.tool_calls[0].arguments, {"left": 1, "right": 2})
        kwargs = model._model.create_chat_completion.call_args.kwargs
        self.assertEqual(kwargs["tools"][0]["function"], definition)
        self.assertEqual(kwargs["tool_choice"], "auto")


if __name__ == "__main__":
    unittest.main()
