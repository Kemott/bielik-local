"""Tests for JSON conversation checkpointing."""
import sys
import tempfile
import unittest
from pathlib import Path
from unittest.mock import Mock

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "src"))
from bielik.agent import Agent, AgentStateError
from bielik.message import Message


class AgentStateTests(unittest.TestCase):
    def make_agent(self, system_prompt=None):
        agent = Agent.__new__(Agent)
        agent._system_prompt = system_prompt
        agent._history = []
        if system_prompt:
            agent._history.append(Message(role="system", content=system_prompt))
        agent._model = Mock()
        return agent

    def test_export_and_restore_preserves_tool_call_messages(self):
        original = self.make_agent("Be concise.")
        original._history.extend([
            Message(role="user", content="Add values"),
            Message(role="assistant", content=None, tool_calls=[{
                "id": "call_1",
                "type": "function",
                "function": {"name": "add", "arguments": '{"left":1,"right":2}'},
            }]),
            Message(role="tool", content='{"ok":true}', name="add", tool_call_id="call_1"),
        ])
        restored = self.make_agent()
        restored.restore_state(original.export_state())
        self.assertEqual(restored._system_prompt, "Be concise.")
        self.assertEqual(restored._history, original._history)

    def test_save_and_load_state_round_trip(self):
        original = self.make_agent("Answer in Polish.")
        original._history.append(Message(role="user", content="Cześć"))
        with tempfile.TemporaryDirectory() as directory:
            path = Path(directory) / "nested" / "agent.json"
            original.save_state(path)
            restored = self.make_agent()
            restored.load_state(path)
        self.assertEqual(restored.export_state(), original.export_state())

    def test_rejects_unsupported_state_version(self):
        agent = self.make_agent()
        with self.assertRaises(AgentStateError):
            agent.restore_state({"version": 99, "history": []})

    def test_rejects_history_that_does_not_match_system_prompt(self):
        agent = self.make_agent()
        with self.assertRaises(AgentStateError):
            agent.restore_state({
                "version": 1,
                "system_prompt": "Required prompt",
                "history": [],
            })

    def test_rejects_tool_calls_on_user_messages(self):
        agent = self.make_agent()
        with self.assertRaises(AgentStateError):
            agent.restore_state({
                "version": 1,
                "system_prompt": None,
                "history": [{
                    "role": "user",
                    "content": "Hi",
                    "tool_calls": [{
                        "id": "call_1",
                        "type": "function",
                        "function": {"name": "lookup", "arguments": "{}"},
                    }],
                }],
            })

    def test_rejects_invalid_message_role(self):
        agent = self.make_agent()
        with self.assertRaises(AgentStateError):
            agent.restore_state({
                "version": 1,
                "system_prompt": None,
                "history": [{"role": "developer", "content": "not supported"}],
            })


if __name__ == "__main__":
    unittest.main()
