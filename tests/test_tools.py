"""Tests for tool definitions, schemas and registry."""
import sys, unittest
from pathlib import Path
from typing import Literal
sys.path.insert(0,str(Path(__file__).resolve().parents[1]/"src"))
from bielik.tools import Tool,ToolRegistry,tool

class ToolDefinitionTests(unittest.TestCase):
    def test_schema_defaults_and_invocation(self):
        def add(left:int,right:int=1)->int:
            """Add two numbers."""
            return left+right
        item=Tool(add)
        self.assertEqual(item.parameters["required"],["left"])
        self.assertEqual(item.invoke({"left":4}),5)
    def test_decorator_forms_and_direct_call(self):
        @tool
        def greet(name:str)->str: return f"Hello {name}"
        @tool(name="sum_values",description="Sum values")
        def add(left:int,right:int)->int: return left+right
        self.assertEqual(greet("Ada"),"Hello Ada")
        self.assertEqual(add.name,"sum_values")
        self.assertEqual(add.invoke({"left":2,"right":3}),5)
    def test_optional_list_and_literal(self):
        def configure(label:str|None,values:list[int],mode:Literal["fast","safe"])->None: pass
        item=Tool(configure)
        item.validate({"label":None,"values":[1,2],"mode":"safe"})
        with self.assertRaises(ValueError): item.validate({"label":None,"values":[1],"mode":"unknown"})
    def test_invalid_arguments_rejected(self):
        def greet(name:str)->str: return name
        item=Tool(greet)
        with self.assertRaises(ValueError): item.invoke({})
        with self.assertRaises(ValueError): item.invoke({"name":"Ada","extra":True})
        with self.assertRaises(TypeError): item.invoke({"name":42})
    def test_callable_object_can_be_registered(self):
        class Greeter:
            def __call__(self, name: str) -> str:
                return f"Hello {name}"
        item = Tool(Greeter())
        self.assertEqual(item.name, "Greeter")
        self.assertEqual(item.invoke({"name": "Ada"}), "Hello Ada")

    def test_untyped_and_variadic_parameters_rejected(self):
        def untyped(value): return value
        with self.assertRaises(TypeError): Tool(untyped)
        def variadic(*args:str)->None: pass
        with self.assertRaises(TypeError): Tool(variadic)

    def test_nested_objects_are_validated(self):
        def configure(settings: dict[str, int], rows: list[dict[str, str]]) -> None:
            pass
        item = Tool(configure)
        item.validate({"settings": {"limit": 5}, "rows": [{"name": "alpha"}]})
        with self.assertRaises(TypeError):
            item.validate({"settings": {"limit": "five"}, "rows": []})
        with self.assertRaises(TypeError):
            item.validate({"settings": {}, "rows": [{"name": 3}]})

    def test_non_finite_numbers_are_rejected(self):
        def configure(value: float) -> None:
            pass
        item = Tool(configure)
        with self.assertRaises(TypeError):
            item.validate({"value": float("nan")})
        with self.assertRaises(TypeError):
            item.validate({"value": float("inf")})

class ToolRegistryTests(unittest.TestCase):
    def test_register_lookup_invoke_and_definitions(self):
        registry=ToolRegistry()
        @tool
        def multiply(left:int,right:int)->int: return left*right
        registered=registry.register(multiply)
        self.assertIs(registry.get("multiply"),registered)
        self.assertEqual(registry.invoke("multiply",{"left":3,"right":4}),12)
        self.assertEqual(registry.names(),("multiply",))
        self.assertEqual(registry.definitions()[0]["name"],"multiply")
    def test_plain_callable_and_duplicate(self):
        registry=ToolRegistry()
        def ping()->str: return "pong"
        registry.register(ping)
        with self.assertRaises(ValueError): registry.register(ping)
    def test_unregister_and_unknown_name(self):
        registry=ToolRegistry()
        def ping()->str: return "pong"
        registry.register(ping)
        self.assertEqual(registry.unregister("ping").invoke(),"pong")
        with self.assertRaises(KeyError): registry.get("ping")

if __name__=="__main__": unittest.main()
