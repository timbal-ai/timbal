import asyncio

import pytest
from timbal import Agent, Tool
from timbal.core.agent import AgentParams
from timbal.core.test_model import TestModel
from timbal.types.content import CustomContent, TextContent, ToolResultContent, ToolUseContent
from timbal.types.events import OutputEvent
from timbal.types.message import Message

from ..conftest import Timer, assert_has_output_event, assert_no_errors


class TestAgentCreation:
    """Test Agent instantiation and configuration."""
    
    def test_minimal_agent(self):
        """Test creating agent with minimal configuration."""
        agent = Agent(
            name="test_agent",
            model="openai/gpt-4o-mini"
        )
        
        assert agent.name == "test_agent"
        assert agent.model == "openai/gpt-4o-mini"
        assert agent.system_prompt is None
        assert len(agent.tools) == 0
        assert agent.max_iter == 10
    
    def test_agent_with_system_prompt(self):
        """Test agent with system system_prompt."""
        system_prompt = "You are a helpful assistant specialized in math."
        agent = Agent(
            name="math_agent",
            model="openai/gpt-4o-mini",
            system_prompt=system_prompt
        )
        
        assert agent.system_prompt == system_prompt
    
    def test_agent_with_callable_tools(self):
        """Test agent with function tools."""
        def add(a: int, b: int) -> int:
            return a + b
        
        def multiply(a: int, b: int) -> int:
            return a * b
        
        agent = Agent(
            name="math_agent",
            model="openai/gpt-4o-mini",
            tools=[add, multiply]
        )
        
        assert len(agent.tools) == 2
        assert all(isinstance(tool, Tool) for tool in agent.tools)
    
    def test_agent_with_dict_tools(self):
        """Test agent with dictionary tool configurations."""
        tool_config = {
            "name": "identity",
            "handler": lambda x: x,
            "description": "Returns input unchanged"
        }
        
        agent = Agent(
            name="test_agent",
            model="openai/gpt-4o-mini",
            tools=[tool_config]
        )
        
        assert len(agent.tools) == 1
        assert agent.tools[0].name == "identity"
        assert agent.tools[0].description == "Returns input unchanged"
    
    def test_agent_with_nested_agents(self):
        """Test agent with other agents as tools."""
        # Create a specialist agent
        def get_weather(city: str) -> str:
            return f"Weather in {city}: sunny, 22°C"
        
        weather_agent = Agent(
            name="weather_agent",
            model="openai/gpt-4o-mini",
            tools=[get_weather],
            description="Provides weather information"
        )
        
        # Create main agent with weather agent as tool
        main_agent = Agent(
            name="main_agent",
            model="openai/gpt-4o-mini",
            tools=[weather_agent]
        )
        
        assert len(main_agent.tools) == 1
        assert isinstance(main_agent.tools[0], Agent)
    
    def test_duplicate_tool_names(self):
        """Test that duplicate tool names are rejected."""
        def tool1(x: int) -> int:
            return x
        
        def tool2(x: int) -> int:
            return x * 2
        
        # Rename tool2 to have same name as tool1
        tool2.__name__ = "tool1"
        
        with pytest.raises(ValueError, match="Tool tool1 already exists"):
            Agent(
                name="test_agent",
                model="openai/gpt-4o-mini",
                tools=[tool1, tool2]
            )
    
    def test_agent_introspection(self):
        """Test that agents correctly set their execution characteristics."""
        agent = Agent(
            name="test_agent",
            model="openai/gpt-4o-mini"
        )
        
        # Agents are always orchestrators with async generators
        assert agent._is_orchestrator is True
        assert agent._is_coroutine is False
        assert agent._is_gen is False
        assert agent._is_async_gen is True
    
    def test_params_and_return_models(self):
        """Test agent parameter and return model definitions."""
        agent = Agent(
            name="test_agent",
            model="openai/gpt-4o-mini"
        )
        
        # Should use AgentParams and return Message
        assert agent.params_model == AgentParams
        assert agent.return_model == Message


class TestAgentExecution:
    """Test Agent execution patterns."""
    
    @pytest.mark.asyncio
    async def test_simple_conversation(self):
        """Test basic agent conversation without tools."""
        agent = Agent(
            name="simple_agent",
            model=TestModel(),
        )

        prompt = Message.validate({"role": "user", "content": "Hello, how are you?"})
        result = agent(prompt=prompt)

        output = await result.collect()
        assert isinstance(output, OutputEvent)
        assert_no_errors(output)
        assert isinstance(output.output, Message)
        assert output.output.role == "assistant"

    @pytest.mark.asyncio
    async def test_internal_llm_tool_does_not_emit_default_request_usage(self, math_agent):
        """Internal ``llm`` is a :class:`~timbal.core.tool.Tool` but must not bill ``llm:requests``."""
        prompt = Message.validate({"role": "user", "content": "What is 15 + 27?"})
        output = await math_agent(prompt=prompt).collect()
        assert_no_errors(output)
        assert output.usage.get("llm:requests", 0) == 0
        assert output.usage.get("calculate:requests") == 1
    
    @pytest.mark.asyncio
    async def test_agent_with_single_tool(self, math_agent):
        """Test agent using a single tool."""
        prompt = Message.validate({"role": "user", "content": "What is 15 + 27?"})
        result = math_agent(prompt=prompt)
        
        output = await result.collect()
        assert_has_output_event(output)
        assert_no_errors(output)
        assert isinstance(output.output, Message)
    
    @pytest.mark.asyncio
    async def test_agent_with_multiple_tools(self, multi_tool_agent):
        """Test agent with access to multiple tools."""
        prompt = Message.validate({"role": "user", "content": "Add 5 and 3, then multiply the result by 2"})
        result = multi_tool_agent(prompt=prompt)
        
        output = await result.collect()
        assert isinstance(output, OutputEvent)
        assert_no_errors(output)
        assert isinstance(output.output, Message)
        # The fixture's TestModel computes 5+3=8 and 8*2=16 via actual tool calls
        response_content = str(output.output.content).lower()
        assert any(num in response_content for num in ["8", "16"])
    
    @pytest.mark.asyncio
    async def test_max_iterations(self):
        """Test that max_iter limits agent iterations."""
        def infinite_tool(x: str) -> str:
            # This tool always suggests calling itself again
            return f"Please call infinite_tool with: {x}_again"

        agent = Agent(
            name="test_agent",
            model=TestModel(responses=[
                Message(
                    role="assistant",
                    content=[ToolUseContent(id="c1", name="infinite_tool", input={"x": "start"})],
                    stop_reason="tool_use",
                ),
                Message(
                    role="assistant",
                    content=[ToolUseContent(id="c2", name="infinite_tool", input={"x": "start_again"})],
                    stop_reason="tool_use",
                ),
                "Done.",
            ]),
            tools=[infinite_tool],
            max_iter=2,
        )
        
        prompt = Message.validate({"role": "user", "content": "Start the infinite loop"})
        
        with Timer() as timer:
            result = agent(prompt=prompt)
            output = await result.collect()
        
        # Should complete quickly due to max_iter limit
        assert timer.elapsed < 30  # Should not take too long
        assert isinstance(output, OutputEvent)
        assert isinstance(output.output, Message)
    
    @pytest.mark.asyncio
    async def test_concurrent_tool_execution(self):
        """Test that multiple tools can be called concurrently."""
        def slow_tool_1(_delay: float) -> str:
            import time
            time.sleep(0.2)
            return "tool1_result"

        def slow_tool_2() -> str:
            import time
            time.sleep(0.2)
            return "tool2_result"

        agent = Agent(
            name="concurrent_agent",
            model=TestModel(responses=[
                Message(
                    role="assistant",
                    content=[
                        ToolUseContent(id="c1", name="slow_tool_1", input={"delay": 0.2}),
                        ToolUseContent(id="c2", name="slow_tool_2", input={}),
                    ],
                    stop_reason="tool_use",
                ),
                "Both tools finished.",
            ]),
            tools=[slow_tool_1, slow_tool_2],
        )

        slow_tool_1_started = False
        slow_tool_2_started = False
        async for event in agent(prompt=Message.validate({"role": "user", "content": "go"})):
            if event.type == "START" and event.path == "concurrent_agent.slow_tool_1":
                slow_tool_1_started = True
            if event.type == "START" and event.path == "concurrent_agent.slow_tool_2":
                slow_tool_2_started = True
            if event.type == "OUTPUT" and event.path == "concurrent_agent.slow_tool_1":
                if not slow_tool_2_started:
                    pytest.fail("slow_tool_1 finished before slow_tool_2 started")
            if event.type == "OUTPUT" and event.path == "concurrent_agent.slow_tool_2":
                if not slow_tool_1_started:
                    pytest.fail("slow_tool_2 finished before slow_tool_1 started")

    
    @pytest.mark.asyncio
    async def test_agent_event_streaming(self):
        """Test that agent events are streamed properly."""
        agent = Agent(
            name="streaming_agent",
            model=TestModel(),
        )
        
        prompt = Message.validate({"role": "user", "content": "Hello!"})
        result = agent(prompt=prompt)
        
        # Test that we can iterate through events
        events = []
        async for event in result:
            events.append(event)
            if len(events) >= 3:  # Don't wait for all events
                break
        
        # Should have some events with correct paths
        assert len(events) > 0
        for event in events:
            assert event.path.startswith("streaming_agent")
    
    @pytest.mark.asyncio
    async def test_system_prompt_override(self):
        """Test that system_prompt parameter overrides agent's default system_prompt."""
        agent = Agent(
            name="override_agent",
            model=TestModel(),
            system_prompt="You are a helpful assistant.",
        )

        prompt = Message.validate({"role": "user", "content": "Hello, how are you?"})
        result = agent(prompt=prompt, system_prompt="Overridden prompt.")

        output = await result.collect()
        assert isinstance(output, OutputEvent)
        assert_no_errors(output)
        assert isinstance(output.output, Message)


class TestAgentNesting:
    """Test Agent nesting and path management."""
    
    def test_agent_nesting(self):
        """Test that agent nesting updates paths correctly."""
        def helper_tool(x: str) -> str:
            return f"helper:{x}"
        
        agent = Agent(
            name="child_agent",
            model="openai/gpt-4o-mini", 
            tools=[helper_tool]
        )
        
        # Initial paths
        assert agent._path == "child_agent"
        assert agent._llm._path == "child_agent.llm"
        assert agent.tools[0]._path == "child_agent.helper_tool"
        
        # Nest under parent
        agent.nest("parent")
        
        # All paths should be updated
        assert agent._path == "parent.child_agent"
        assert agent._llm._path == "parent.child_agent.llm"
        assert agent.tools[0]._path == "parent.child_agent.helper_tool"
    
    @pytest.mark.asyncio
    async def test_nested_agent_execution(self):
        """Test execution of nested agents."""
        def specialist_tool(task: str) -> str:
            return f"Completed: {task}"
        
        specialist_agent = Agent(
            name="specialist",
            model=TestModel(),
            tools=[specialist_tool],
            description="A specialist agent that completes tasks",
        )

        main_agent = Agent(
            name="main_agent",
            model=TestModel(responses=[
                Message(
                    role="assistant",
                    content=[ToolUseContent(id="c1", name="specialist", input={"prompt": "do a task"})],
                    stop_reason="tool_use",
                ),
                "Done.",
            ]),
            tools=[specialist_agent],
        )
        
        prompt = Message.validate({"role": "user", "content": "Please have the specialist complete a simple task"})
        result = main_agent(prompt=prompt)
        
        output = await result.collect()
        assert isinstance(output, OutputEvent)
        assert output.error is None


class TestAgentErrorHandling:
    """Test Agent error handling and resilience."""
    
    @pytest.mark.asyncio
    async def test_tool_error_handling(self):
        """Test that tool errors don't crash the agent."""
        def error_tool(message: str) -> str:
            raise ValueError(f"Tool error: {message}")
        
        def working_tool(x: str) -> str:
            return f"Working: {x}"
        
        agent = Agent(
            name="error_agent",
            model=TestModel(responses=[
                Message(
                    role="assistant",
                    content=[ToolUseContent(id="c1", name="error_tool", input={"message": "oops"})],
                    stop_reason="tool_use",
                ),
                "The tool failed but I recovered.",
            ]),
            tools=[error_tool, working_tool],
        )

        prompt = Message.validate({"role": "user", "content": "Try to use both tools"})
        result = agent(prompt=prompt)

        # Should complete without crashing
        output = await result.collect()
        assert isinstance(output, OutputEvent)
        # Agent should still respond even if a tool fails
        assert isinstance(output.output, Message)
    
    @pytest.mark.asyncio
    async def test_invalid_tool_call(self):
        """Test agent handling of invalid tool calls."""
        def valid_tool(x: int) -> int:
            return x * 2
        
        agent = Agent(
            name="test_agent",
            model=TestModel(),
            tools=[valid_tool],
        )

        prompt = Message.validate({"role": "user", "content": "Call nonexistent_tool please"})
        result = agent(prompt=prompt)

        # Should handle gracefully — TestModel responds without calling any tool
        output = await result.collect()
        assert isinstance(output, OutputEvent)

    @pytest.mark.asyncio
    async def test_top_level_agent_inside_tool_handler_does_not_leak_context(self):
        """Regression: a TOP-LEVEL agent awaited inside a plain tool handler swaps
        in a fresh RunContext (concurrent-sibling logic). With tools iterated
        directly on the caller's task, that swap must be restored on exit —
        otherwise the caller's next LLM call runs against the wrong trace and
        the whole run errors (caught by the delegation benchmarks, not unit
        tests: subagents-as-tools have nested paths and inherit the context).
        """
        worker = Agent(
            name="ctx_worker",
            model=TestModel(responses=["worker-done"]),
            tools=[],
        )

        async def worker_tool(input: str) -> str:
            """Delegate work to the worker agent."""
            result = await worker(prompt=input).collect()
            return result.output.collect_text()

        supervisor = Agent(
            name="ctx_supervisor",
            model=TestModel(responses=[
                Message(
                    role="assistant",
                    content=[ToolUseContent(id="c1", name="worker_tool", input={"input": "go"})],
                    stop_reason="tool_use",
                ),
                "supervisor-done",
            ]),
            tools=[worker_tool],
        )

        result = await supervisor(prompt="go").collect()
        assert result.error is None, result.error
        assert result.status.code == "success"
        assert result.output.collect_text() == "supervisor-done"

    @pytest.mark.asyncio
    async def test_hallucinated_tool_does_not_hang(self):
        """LLM emits a tool_use for a tool that doesn't exist (e.g. a skill name
        called as if it were a tool). Agent must not hang on queue.get(); it must
        feed an error tool_result back to the LLM so it can self-correct."""
        def real_tool(x: int) -> int:
            return x * 2

        agent = Agent(
            name="hallucinate_agent",
            model=TestModel(responses=[
                Message(
                    role="assistant",
                    content=[ToolUseContent(id="c1", name="not_a_tool", input={"x": 5})],
                    stop_reason="tool_use",
                ),
                "Sorry, I retried with the right tool.",
            ]),
            tools=[real_tool],
            max_iter=3,
        )

        with Timer() as timer:
            output = await asyncio.wait_for(
                agent(prompt="hi").collect(),
                timeout=10.0,
            )

        assert timer.elapsed < 5
        assert isinstance(output, OutputEvent)
        assert output.status.code == "success"
        assert output.error is None
        assert "retried" in output.output.collect_text().lower()

    @pytest.mark.asyncio
    async def test_hallucinated_tool_logs_warning_with_suggestion(self, caplog):
        """The error fed back to the LLM should include close matches as a hint."""
        import logging
        caplog.set_level(logging.WARNING)

        def make_pptx(slides: int) -> str:
            return f"made {slides} slides"

        # LLM hallucinates `make_ppt` (close to `make_pptx`)
        agent = Agent(
            name="suggest_agent",
            model=TestModel(responses=[
                Message(
                    role="assistant",
                    content=[ToolUseContent(id="c1", name="make_ppt", input={"slides": 3})],
                    stop_reason="tool_use",
                ),
                "Got it, used the real tool.",
            ]),
            tools=[make_pptx],
            max_iter=3,
        )

        captured_results: list[str] = []
        async for event in agent(prompt="make a deck"):
            if isinstance(event, OutputEvent) and event.path.endswith(".make_ppt"):
                # synthetic event for the hallucinated tool
                captured_results.append(event.error)

        assert captured_results, "expected synthetic error event for hallucinated tool"
        msg = captured_results[0]
        assert "make_pptx" in msg
        assert "Did you mean" in msg


class TestAgentMemory:
    """Test Agent memory and conversation continuity."""

    @pytest.mark.asyncio
    async def test_memory_dump_matches_memory_across_turns(self):
        """_memory_dump must be the serialized form of memory at every turn.

        This exercises the _prev_memory_dump optimization: on turn 2+, we reuse
        the already-serialized previous span memory and only dump new messages.
        The resulting _memory_dump must be identical to what a full re-dump would
        produce — i.e. the optimization must be transparent to the trace.
        """
        from timbal.state.tracing.providers import InMemoryTracingProvider
        from timbal.utils import dump

        turn_count = 0

        def counting_handler(_messages):
            nonlocal turn_count
            turn_count += 1
            return f"response {turn_count}"

        provider = InMemoryTracingProvider.configured()
        agent = Agent(
            name="dump_agent",
            model=TestModel(handler=counting_handler),
            tracing_provider=provider,
        )

        # Run 4 turns — enough to exercise the incremental path multiple times
        run_ids = []
        for i in range(4):
            out = await agent(prompt=f"message {i}").collect()
            run_ids.append(out.run_id)

        # For each stored trace, verify _memory_dump == dump(memory) for agent spans
        for run_id in run_ids:
            trace = provider._storage.get(run_id)
            assert trace is not None, f"No trace stored for run {run_id}"
            for call_id, span in trace.items():
                if not hasattr(span, "_memory_dump") or span._memory_dump is None:
                    continue
                if not hasattr(span, "memory") or not isinstance(span.memory, list):
                    continue
                # Re-dump from scratch and compare — must equal the incremental result
                expected = await dump([Message.validate(m) for m in span.memory])
                assert span._memory_dump == expected, (
                    f"_memory_dump mismatch for span {call_id} in run {run_id}: "
                    f"got {len(span._memory_dump)} items, expected {len(expected)}"
                )

    @pytest.mark.asyncio
    async def test_conversation_memory(self):
        """Test that agents pass conversation history to the LLM on subsequent calls."""

        def memory_handler(messages):
            # Verify the framework passes prior turns in messages
            user_texts = [m.collect_text() for m in messages if m.role == "user"]
            if any("alice" in t.lower() for t in user_texts):
                return "Your name is Alice."
            return "Nice to meet you!"

        agent = Agent(name="memory_agent", model=TestModel(handler=memory_handler))

        first_output = await agent(prompt=Message.validate({"role": "user", "content": "My name is Alice"})).collect()
        assert isinstance(first_output.output, Message)

        second_output = await agent(prompt=Message.validate({"role": "user", "content": "What is my name?"})).collect()
        assert isinstance(second_output.output, Message)
        assert "alice" in str(second_output.output.content).lower()


    @pytest.mark.asyncio
    async def test_assistant_message_as_prompt_normalized_to_user(self):
        """When an assistant Message is passed as prompt (e.g. mapped from another
        agent's output in a workflow), it should be normalized to role='user' so
        the LLM doesn't receive an invalid conversation structure."""
        agent = Agent(
            name="receiving_agent",
            model=TestModel(),
        )

        # Simulate what happens when agent output is mapped as another agent's prompt.
        assistant_msg = Message.validate({"role": "assistant", "content": "The answer is 42."})
        result = agent(prompt=assistant_msg)
        output = await result.collect()

        assert_no_errors(output)
        assert isinstance(output.output, Message)


class TestAgentPerformance:
    """Test Agent performance characteristics."""
    
    @pytest.mark.asyncio
    async def test_collect_method_performance(self):
        """Test that collect() method works efficiently."""
        agent = Agent(
            name="perf_agent",
            model=TestModel(),
        )

        prompt = Message.validate({"role": "user", "content": "Hello!"})
        result = agent(prompt=prompt)

        with Timer() as timer:
            output = await result.collect()

        assert isinstance(output, OutputEvent)
        assert timer.elapsed < 5  # Fast with TestModel
    
    @pytest.mark.asyncio
    async def test_multiple_collect_calls(self):
        """Test that collect() can be called multiple times."""
        agent = Agent(
            name="multi_collect_agent",
            model=TestModel(),
        )
        
        prompt = Message.validate({"role": "user", "content": "Hello!"})
        result = agent(prompt=prompt)
        
        # First collect
        output1 = await result.collect()
        
        # Second collect should return same result
        output2 = await result.collect()
        
        assert output1 == output2
        assert isinstance(output1, OutputEvent)


class TestAgentIntegration:
    """Test Agent integration with different components."""
    
    @pytest.mark.asyncio
    async def test_different_models(self):
        """Test agent runs successfully regardless of model configuration."""
        for model in [TestModel(responses=["response A"]), TestModel(responses=["response B"])]:
            agent = Agent(name="model_test_agent", model=model)
            prompt = Message.validate({"role": "user", "content": "Hello!"})
            output = await agent(prompt=prompt).collect()
            assert isinstance(output, OutputEvent)
            assert output.error is None
    
    @pytest.mark.asyncio
    async def test_agent_schemas(self):
        """Test that agents generate correct schemas for tool calling."""
        def calculator(expression: str) -> float:
            """Calculate a mathematical expression."""
            return eval(expression)  # Safe for testing
        
        agent = Agent(
            name="calc_agent",
            model=TestModel(),
            tools=[calculator],
            description="A calculator agent",
        )
        
        # Check OpenAI chat completions schema
        openai_chat_completions_schema = agent.openai_chat_completions_schema
        assert openai_chat_completions_schema["function"]["name"] == "calc_agent"
        assert openai_chat_completions_schema["function"]["description"] == "A calculator agent"
        
        # Check Anthropic schema
        anthropic_schema = agent.anthropic_schema
        assert anthropic_schema["name"] == "calc_agent"
        assert anthropic_schema["description"] == "A calculator agent"


def _make_agent(model: str = "anthropic/claude-sonnet-4-6") -> Agent:
    kwargs = {"name": "test", "model": model, "tools": []}
    if model.startswith("anthropic/"):
        kwargs["max_tokens"] = 1024
    return Agent(**kwargs)


def _tool_use(id: str, *, server: bool = False) -> ToolUseContent:
    return ToolUseContent(id=id, name="fn", input={}, is_server_tool_use=server)


class TestSynthesizeMissingToolResults:
    """Unit tests for Agent._synthesize_missing_tool_results."""

    def test_no_tool_use_is_noop(self):
        """Last message has only text — nothing to synthesize."""
        agent = _make_agent()
        memory = [Message(role="assistant", content=[TextContent(text="hello")])]
        agent._synthesize_missing_tool_results(memory)
        assert len(memory) == 1
        assert len(memory[0].content) == 1

    def test_regular_tool_use_appends_error_result(self):
        """Interrupted regular tool_use gets a new tool-role message."""
        agent = _make_agent()
        memory = [Message(role="assistant", content=[_tool_use("tu_001")])]
        agent._synthesize_missing_tool_results(memory)
        assert len(memory) == 2
        result_msg = memory[1]
        assert result_msg.role == "tool"
        assert len(result_msg.content) == 1
        result = result_msg.content[0]
        assert isinstance(result, ToolResultContent)
        assert result.id == "tu_001"
        assert "ERROR" in result.content[0].text

    def test_multiple_regular_tool_uses_each_get_result(self):
        """Two interrupted tool_use blocks → two appended result messages."""
        agent = _make_agent()
        memory = [Message(role="assistant", content=[_tool_use("tu_001"), _tool_use("tu_002")])]
        agent._synthesize_missing_tool_results(memory)
        # One result message per tool_use
        assert len(memory) == 3
        result_ids = {memory[i].content[0].id for i in (1, 2)}
        assert result_ids == {"tu_001", "tu_002"}

    def test_server_tool_use_anthropic_appends_inline_error(self):
        """Interrupted server_tool_use on Anthropic → inline CustomContent added to same message."""
        agent = _make_agent("anthropic/claude-sonnet-4-6")
        memory = [Message(role="assistant", content=[_tool_use("svu_001", server=True)])]
        agent._synthesize_missing_tool_results(memory)
        # No new message — inline content appended to last message
        assert len(memory) == 1
        assert len(memory[0].content) == 2
        inline = memory[0].content[1]
        assert isinstance(inline, CustomContent)
        assert inline.value["tool_use_id"] == "svu_001"
        assert inline.value["type"] == "web_search_tool_result"

    def test_server_tool_repair_preserves_parent_and_moves_measured_boundary(self):
        agent = _make_agent("anthropic/claude-sonnet-4-6")
        assistant = Message(
            role="assistant",
            content=[_tool_use("server", server=True), _tool_use("local")],
            stop_reason="tool_use",
            metadata={"turn": 1},
        )
        memory = [Message.validate("question"), assistant]
        measurement = {"messages": 2, "usage": {"anthropic/model:input_tokens": 10}}
        agent._synthesize_missing_tool_results(memory, measurement)

        assert measurement["messages"] == 1
        assert len(assistant.content) == 2
        repaired = memory[1]
        assert repaired.content[-1].value["tool_use_id"] == "server"
        assert repaired.metadata == assistant.metadata and repaired.stop_reason == assistant.stop_reason
        assert [c.id for c in memory[2].content] == ["local"]

    def test_interrupted_tool_search_gets_tool_search_error(self):
        agent = _make_agent("anthropic/claude-sonnet-4-6")
        memory = [
            Message(
                role="assistant",
                content=[ToolUseContent(id="srvtoolu_1", name="tool_search_tool_bm25", input={}, is_server_tool_use=True)],
            )
        ]
        agent._synthesize_missing_tool_results(memory)
        assert memory[0].content[1].value == {
            "type": "tool_search_tool_result",
            "tool_use_id": "srvtoolu_1",
            "content": {"type": "tool_search_tool_result_error", "error_code": "unavailable"},
        }

    def test_server_tool_use_non_anthropic_skipped(self):
        """Interrupted server_tool_use on a non-Anthropic provider is skipped (no mutation)."""
        agent = _make_agent("openai/gpt-4o")
        memory = [Message(role="assistant", content=[_tool_use("svu_001", server=True)])]
        agent._synthesize_missing_tool_results(memory)
        assert len(memory) == 1
        assert len(memory[0].content) == 1

    def test_server_tool_use_with_followup_is_skipped(self):
        """server_tool_use followed by text content means the LLM already continued — no synthesis."""
        agent = _make_agent("anthropic/claude-sonnet-4-6")
        memory = [
            Message(
                role="assistant",
                content=[_tool_use("svu_001", server=True), TextContent(text="Here is the answer")],
            )
        ]
        agent._synthesize_missing_tool_results(memory)
        assert len(memory) == 1
        assert len(memory[0].content) == 2  # unchanged


class TestMaxIterNotice:
    """When max_iter is exhausted the final LLM call runs without tools; the model must be told."""

    @staticmethod
    def _looping_agent(**kwargs):
        seen: list[list[Message]] = []

        def handler(messages):
            seen.append(list(messages))
            if len(seen) > 2:
                # A real model with an empty tool list answers in text; mirror that.
                return "done"
            return Message(
                role="assistant",
                content=[ToolUseContent(id=f"c{len(seen)}", name="step", input={"n": len(seen)})],
                stop_reason="tool_use",
            )

        def step(n: int) -> str:
            return f"step {n} done, call again"

        agent = Agent(name="loop_agent", model=TestModel(handler=handler), tools=[step], max_iter=2, **kwargs)
        return agent, seen

    @pytest.mark.asyncio
    async def test_notice_precedes_final_call_and_persists(self):
        from timbal.core.agent import DEFAULT_MAX_ITER_NOTICE
        from timbal.state import set_run_context
        from timbal.state.context import RunContext
        from timbal.state.tracing.providers import InMemoryTracingProvider

        agent, seen = self._looping_agent()
        ctx = RunContext(tracing_provider=InMemoryTracingProvider)
        set_run_context(ctx)
        out = await agent(prompt="go").collect()
        assert out.status.code == "success", out.error

        # 2 tool iterations + 1 final tool-less call.
        assert len(seen) == 3
        last_call = seen[-1]
        assert last_call[-1].role == "user"
        notice = last_call[-1].collect_text()
        assert notice == DEFAULT_MAX_ITER_NOTICE.format(max_iter=2)
        assert "2 tool-call steps" in notice
        # Earlier calls never saw it.
        assert all(m.collect_text() != notice for call in seen[:-1] for m in call)

        span = ctx._trace.get_path(agent._path)[0]
        assert span.metadata.get("max_iter_reached") == {"max_iter": 2, "behavior": "final_answer"}
        # Persisted: the notice sits right before the final assistant message in memory.
        assert span.memory[-2].role == "user" and span.memory[-2].collect_text() == notice
        assert span.memory[-1].role == "assistant"
        # Runtime control message, not a human utterance — hidden from transcripts and from
        # input guardrails / _trailing_user_messages if it ends up trailing.
        assert span.memory[-2].is_runtime()
        assert span.memory[-2].metadata == {"source": "runtime", "kind": "max_iter_notice"}
        assert agent._trailing_user_messages(span.memory[:-1]) == []
        dumped_texts = [
            c.get("text") for m in span._memory_dump for c in m.get("content", []) if c.get("type") == "text"
        ]
        assert notice in dumped_texts
        # The tag survives the dump so a chained turn reloads it as runtime.
        dumped_notice = next(m for m in span._memory_dump if m.get("role") == "user" and m.get("metadata"))
        assert dumped_notice["metadata"] == {"source": "runtime", "kind": "max_iter_notice"}
        InMemoryTracingProvider._storage.clear()

    @pytest.mark.asyncio
    async def test_hook_user_message_is_the_notice(self):
        from timbal.core.agent import MaxIterContext

        seen_ctx: list[MaxIterContext] = []

        def hook(ctx: MaxIterContext) -> Message:
            seen_ctx.append(ctx)
            return Message.validate({"role": "user", "content": f"Budget of {ctx.max_iter} spent. Wrap up."})

        agent, seen = self._looping_agent(on_max_iter=hook)
        out = await agent(prompt="go").collect()
        assert out.status.code == "success", out.error
        assert len(seen) == 3  # the user message still buys a final tool-less call
        notice = seen[-1][-1]
        assert notice.collect_text() == "Budget of 2 spent. Wrap up."
        assert notice.metadata == {"source": "runtime", "kind": "max_iter_notice"}  # tagged for the caller
        assert len(seen_ctx) == 1 and seen_ctx[0].agent_path == agent._path
        assert seen_ctx[0].memory[-1].role == "tool"  # hook sees the turn so far

    @pytest.mark.asyncio
    async def test_hook_none_skips_notice(self):
        from timbal.state import set_run_context
        from timbal.state.context import RunContext
        from timbal.state.tracing.providers import InMemoryTracingProvider

        async def hook(_ctx):  # async hooks are awaited
            return None

        agent, seen = self._looping_agent(on_max_iter=hook)
        ctx = RunContext(tracing_provider=InMemoryTracingProvider)
        set_run_context(ctx)
        out = await agent(prompt="go").collect()
        assert out.status.code == "success", out.error
        assert len(seen) == 3
        # Final call still happens tool-less, but the last message is the tool result, not a notice.
        assert seen[-1][-1].role == "tool"
        span = ctx._trace.get_path(agent._path)[0]
        assert span.metadata.get("max_iter_reached") == {"max_iter": 2, "behavior": "custom"}
        InMemoryTracingProvider._storage.clear()

    @pytest.mark.asyncio
    async def test_no_notice_when_budget_not_exhausted(self):
        from timbal.core.agent import DEFAULT_MAX_ITER_NOTICE

        seen: list[list[Message]] = []

        def handler(messages):
            seen.append(list(messages))
            return "done"

        agent = Agent(name="quick_agent", model=TestModel(handler=handler), max_iter=2)
        out = await agent(prompt="go").collect()
        assert out.status.code == "success", out.error
        assert len(seen) == 1
        assert DEFAULT_MAX_ITER_NOTICE[:20] not in " ".join(m.collect_text() for m in seen[0])


class TestOnMaxIter:
    """``on_max_iter`` selects what happens once the budget is spent."""

    @staticmethod
    def _looping_agent(**kwargs):
        seen: list[list[Message]] = []

        def handler(messages):
            seen.append(list(messages))
            return Message(
                role="assistant",
                content=[ToolUseContent(id=f"c{len(seen)}", name="step", input={"n": len(seen)})],
                stop_reason="tool_use",
            )

        def step(n: int) -> str:
            return f"step {n} done, call again"

        return Agent(name="loop_agent", model=TestModel(handler=handler), tools=[step], max_iter=2, **kwargs), seen

    @pytest.mark.asyncio
    async def test_stop_returns_message_without_extra_llm_call(self):
        from timbal.core.agent import DEFAULT_MAX_ITER_STOP_MESSAGE
        from timbal.state import set_run_context
        from timbal.state.context import RunContext
        from timbal.state.tracing.providers import InMemoryTracingProvider

        agent, seen = self._looping_agent(on_max_iter="stop")
        ctx = RunContext(tracing_provider=InMemoryTracingProvider)
        set_run_context(ctx)
        out = await agent(prompt="go").collect()
        assert out.status.code == "success", out.error
        assert out.status.reason == "max_iter"
        # Exactly max_iter LLM calls — the budget does not buy a third one.
        assert len(seen) == 2
        assert isinstance(out.output, Message)
        assert out.output.role == "assistant"
        assert out.output.stop_reason == "max_iter"
        assert out.output.is_runtime()
        assert out.output.metadata == {"source": "runtime", "kind": "max_iter_stop"}
        assert out.output.collect_text() == DEFAULT_MAX_ITER_STOP_MESSAGE.format(max_iter=2)

        span = ctx._trace.get_path(agent._path)[0]
        assert span.metadata.get("max_iter_reached") == {"max_iter": 2, "behavior": "stop"}
        # The stop reply is persisted as the turn's assistant message, exactly once.
        assert span.memory[-1].role == "assistant"
        assert span.memory[-1].collect_text() == out.output.collect_text()
        assert sum(1 for m in span.memory if m.collect_text() == out.output.collect_text()) == 1
        InMemoryTracingProvider._storage.clear()

    @pytest.mark.asyncio
    async def test_hook_assistant_message_ends_turn(self):
        def hook(ctx):
            return {"role": "assistant", "content": f"Out of steps ({ctx.max_iter})."}  # dicts are validated

        agent, seen = self._looping_agent(on_max_iter=hook)
        out = await agent(prompt="go").collect()
        assert out.status.code == "success", out.error
        assert out.status.reason == "max_iter"
        assert len(seen) == 2  # no extra LLM call
        assert out.output.collect_text() == "Out of steps (2)."
        assert out.output.stop_reason == "max_iter"
        assert out.output.metadata == {"source": "runtime", "kind": "max_iter_stop"}

    @pytest.mark.asyncio
    async def test_hook_raising_fails_the_run(self):
        def hook(_ctx):
            raise RuntimeError("budget policy says no")

        agent, seen = self._looping_agent(on_max_iter=hook)
        out = await agent(prompt="go").collect()
        assert out.status.code == "error"
        assert out.error["type"] == "RuntimeError"
        assert len(seen) == 2

    @pytest.mark.asyncio
    async def test_hook_bad_role_rejected(self):
        agent, _ = self._looping_agent(on_max_iter=lambda _ctx: Message.validate({"role": "tool", "content": "nope"}))
        out = await agent(prompt="go").collect()
        assert out.status.code == "error"
        assert out.error["type"] == "ValueError"

    @pytest.mark.asyncio
    async def test_error_raises_max_iter_exceeded(self):
        from timbal.errors import MaxIterExceeded
        from timbal.state import set_run_context
        from timbal.state.context import RunContext
        from timbal.state.tracing.providers import InMemoryTracingProvider

        agent, seen = self._looping_agent(on_max_iter="error")
        ctx = RunContext(tracing_provider=InMemoryTracingProvider)
        set_run_context(ctx)
        out = await agent(prompt="go").collect()
        assert out.status.code == "error"
        assert out.error["type"] == MaxIterExceeded.__name__
        assert "max_iter=2" in out.error["message"]
        assert len(seen) == 2

        span = ctx._trace.get_path(agent._path)[0]
        assert span.metadata.get("max_iter_reached") == {"max_iter": 2, "behavior": "error"}
        # Memory holds the model's last (tool_use) reply once — the finally-block salvage
        # must not re-append it.
        tool_use_msgs = [m for m in span.memory if any(isinstance(c, ToolUseContent) for c in m.content)]
        assert len(tool_use_msgs) == 2
        InMemoryTracingProvider._storage.clear()

    def test_invalid_mode_rejected(self):
        from pydantic import ValidationError

        with pytest.raises(ValidationError):
            Agent(name="bad", model=TestModel(), on_max_iter="shrug")
