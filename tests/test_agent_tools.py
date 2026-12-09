"""Tests for the bounded agent tool-use loop."""
import sys
import unittest
from pathlib import Path
from unittest.mock import Mock

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "src"))
from bielik.agent import Agent, ToolLoopLimitError
from bielik.message import Message
from bielik.response import ModelResponse, ToolCall
from bielik.tools import ToolExecutor, ToolRegistry, tool


class AgentToolLoopTests(unittest.TestCase):
    def make_agent(self, responses):
        agent = Agent.__new__(Agent)
        agent._history = []
        agent._system_prompt = None
        agent._provider = Mock()
        agent._provider.generate_response.side_effect = responses
        return agent

    def test_executes_tool_then_returns_final_answer(self):
        @tool
        def add(left: int, right: int) -> int:
            return left + right
        executor = ToolExecutor(ToolRegistry([add]))
        agent = self.make_agent([
            ModelResponse(None, (ToolCall("call_1", "add", {"left": 2, "right": 3}),)),
            ModelResponse("The result is 5."),
        ])

        answer = agent.ask_with_tools("Add 2 and 3", executor)

        self.assertEqual(answer, "The result is 5.")
        self.assertEqual(agent._history[-1], Message(role="assistant", content="The result is 5."))
        second_messages = agent._provider.generate_response.call_args_list[1].args[0]
        self.assertEqual(second_messages[-2].role, "tool")
        self.assertEqual(second_messages[-2].tool_call_id, "call_1")

    def test_requires_explicit_approval_for_marked_tool(self):
        @tool(requires_approval=True)
        def erase(target: str) -> str:
            return f"erased {target}"
        executor = ToolExecutor(ToolRegistry([erase]))
        agent = self.make_agent([
            ModelResponse(None, (ToolCall("call_1", "erase", {"target": "data"}),)),
            ModelResponse("I did not perform the operation."),
        ])

        answer = agent.ask_with_tools("Erase data", executor)

        self.assertEqual(answer, "I did not perform the operation.")
        self.assertIn("approval_required", agent._history[-2].content)

    def test_approval_callback_can_authorize_tool(self):
        @tool(requires_approval=True)
        def change(value: str) -> str:
            return value.upper()
        executor = ToolExecutor(ToolRegistry([change]))
        agent = self.make_agent([
            ModelResponse(None, (ToolCall("call_1", "change", {"value": "ok"}),)),
            ModelResponse("Done."),
        ])

        answer = agent.ask_with_tools("Change it", executor, approval_callback=lambda name, args: True)

        self.assertEqual(answer, "Done.")
        self.assertIn('"result": "OK"', agent._history[-2].content)

    def test_approval_callback_receives_validated_arguments(self):
        @tool(requires_approval=True)
        def change(value: int) -> str:
            return str(value)
        executor = ToolExecutor(ToolRegistry([change]))
        agent = self.make_agent([
            ModelResponse(None, (ToolCall("call_1", "change", {"value": 7}),)),
            ModelResponse("Done."),
        ])
        seen = []
        agent.ask_with_tools(
            "Change it",
            executor,
            approval_callback=lambda name, arguments: seen.append((name, arguments)) or True,
        )
        self.assertEqual(seen, [("change", {"value": 7})])

    def test_approval_requires_boolean_true(self):
        @tool(requires_approval=True)
        def change(value: str) -> str:
            return value
        executor = ToolExecutor(ToolRegistry([change]))
        agent = self.make_agent([
            ModelResponse(None, (ToolCall("call_1", "change", {"value": "ok"}),)),
            ModelResponse("Not approved."),
        ])
        agent.ask_with_tools("Change", executor, approval_callback=lambda name, args: 1)
        self.assertIn("approval_required", agent._history[-2].content)

    def test_invalid_arguments_are_not_sent_to_approval_callback(self):
        @tool(requires_approval=True)
        def change(value: int) -> str:
            return str(value)
        executor = ToolExecutor(ToolRegistry([change]))
        agent = self.make_agent([
            ModelResponse(None, (ToolCall("call_1", "change", {"value": "wrong"}),)),
            ModelResponse("I could not do that."),
        ])
        seen = []
        agent.ask_with_tools(
            "Change it",
            executor,
            approval_callback=lambda name, arguments: seen.append(arguments) or True,
        )
        self.assertEqual(seen, [])

    def test_checkpoint_callback_receives_incremental_history(self):
        @tool
        def ping() -> str:
            return "pong"
        executor = ToolExecutor(ToolRegistry([ping]))
        agent = self.make_agent([
            ModelResponse(None, (ToolCall("call_1", "ping", {}),)),
            ModelResponse("Finished."),
        ])
        checkpoints = []
        agent.ask_with_tools("Ping", executor, checkpoint_callback=checkpoints.append)
        self.assertGreaterEqual(len(checkpoints), 3)
        self.assertEqual(checkpoints[-1]["history"][-1]["content"], "Finished.")
        self.assertEqual(agent._history[-1].content, "Finished.")

    def test_total_tool_result_bytes_never_exceed_budget(self):
        @tool
        def large(value: str) -> str:
            return value
        executor = ToolExecutor(ToolRegistry([large]))
        agent = self.make_agent([
            ModelResponse(None, (
                ToolCall("call_1", "large", {"value": "a" * 50}),
                ToolCall("call_2", "large", {"value": "b" * 100}),
            )),
            ModelResponse("Finished."),
        ])
        agent.ask_with_tools("Run", executor, max_tool_result_bytes=64)
        tool_messages = [message for message in agent._history if message.role == "tool"]
        total = sum(len(message.content.encode("utf-8")) for message in tool_messages)
        self.assertLessEqual(total, 64)

    def test_enforces_execution_time_budget(self):
        @tool
        def ping() -> str:
            return "pong"
        executor = ToolExecutor(ToolRegistry([ping]))
        agent = self.make_agent([])
        with self.assertRaises(ToolLoopLimitError):
            agent.ask_with_tools("Ping", executor, max_duration_seconds=0.0000001)
        agent._provider.generate_response.assert_not_called()

    def test_enforces_total_tool_result_budget(self):
        @tool
        def large() -> str:
            return "x" * 1000
        executor = ToolExecutor(ToolRegistry([large]))
        agent = self.make_agent([
            ModelResponse(None, (ToolCall("call_1", "large", {}),)),
            ModelResponse("The result was too large."),
        ])
        agent.ask_with_tools("Run", executor, max_tool_result_bytes=128)
        self.assertIn("tool_result_budget_exceeded", agent._history[-2].content)

    def test_enforces_model_iteration_limit(self):
        @tool
        def ping() -> str:
            return "pong"
        executor = ToolExecutor(ToolRegistry([ping]))
        response = ModelResponse(None, (ToolCall("call_1", "ping", {}),))
        agent = self.make_agent([response, response])

        with self.assertRaises(ToolLoopLimitError):
            agent.ask_with_tools("Keep working", executor, max_iterations=2)


if __name__ == "__main__":
    unittest.main()
