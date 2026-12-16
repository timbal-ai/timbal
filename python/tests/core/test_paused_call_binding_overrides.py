"""A resumed call keeps its tool whatever an override of ``Agent.resolve_memory`` does (#386).

The record a paused turn leaves for the run that resumes it (``paused_calls``, ``Agent._note_pause``) used to reach
the agent's handler only as ``resolve_memory()``'s return value. An application that adjusts memory overrides that
method, and an override that called ``super()`` without handing its result on turned the resume's checks off with
nothing said: a waiting call replayed by name, on another provider's tool of the same name with the approval given
for the first one's, or on one of the agent's own tools, and a stop for the turn's cards no longer ended the run.

Every test of ``test_paused_call_binding.py`` runs again here with its agent replaced by a subclass whose override
does one of the things an application's might. Memory the agent did not resolve itself, or that was put in place
of what it resolved, is checked as a caller's history (``messages=``) is.
"""

import gc

import pytest
from timbal import Agent, Tool
from timbal.core.test_model import TestModel
from timbal.state import get_run_context, set_call_id, set_parent_call_id, set_run_context
from timbal.state.context import RunContext
from timbal.state.tracing.providers import InMemoryTracingProvider
from timbal.state.tracing.span import Span
from timbal.types.content import TextContent
from timbal.types.events import ApprovalEvent, InteractionEvent
from timbal.types.message import Message

from . import test_paused_call_binding as binding
from .test_paused_call_binding import *  # noqa: F403  (its tests, collected again under each override below)


class ForgetsTheReturn(Agent):
    """Adjusts memory after the agent resolved it, and returns nothing (the case #386 reports)."""

    async def resolve_memory(self):
        await super().resolve_memory()


class ReturnsSomethingElse(Agent):
    async def resolve_memory(self):
        await super().resolve_memory()
        return {}


class ResolvesTwice(Agent):
    async def resolve_memory(self):
        await super().resolve_memory()
        await super().resolve_memory()  # finds the memory there: changes nothing


class CopiesTheMemory(Agent):
    """Puts a list of its own in place of the memory the agent resolved (here an equal one)."""

    async def resolve_memory(self):
        await super().resolve_memory()
        span = get_run_context().current_span()
        span.memory = list(span.memory)


class ResolvesWithoutIt(Agent):
    """Builds the memory without calling ``Agent.resolve_memory`` (an application with a store of its own). Here
    the same memory the agent builds, so that every test's resume goes on as it would."""

    async def resolve_memory(self):
        context = get_run_context()
        await self._resolve_memory(context, context.current_span())


class SetsMemoryFirst(Agent):
    """Sets the memory, then calls ``Agent.resolve_memory``, which finds it there and resolves nothing."""

    async def resolve_memory(self):
        context = get_run_context()
        await self._resolve_memory(context, context.current_span())
        await super().resolve_memory()


OVERRIDES = [ForgetsTheReturn, ReturnsSomethingElse, ResolvesTwice, CopiesTheMemory, ResolvesWithoutIt, SetsMemoryFirst]
# Those that do not have Agent.resolve_memory resolve the memory: checked as a caller's history, read again.
READ_AGAIN = [ResolvesWithoutIt, SetsMemoryFirst]


def pytest_generate_tests(metafunc):
    """The tests of ``test_paused_call_binding.py`` run here once under each override; this module's own once."""
    if metafunc.cls is not None and metafunc.cls.__module__ == binding.__name__:
        metafunc.parametrize("overriding_agent", OVERRIDES, ids=[cls.__name__ for cls in OVERRIDES], indirect=True)


@pytest.fixture(autouse=True)
def overriding_agent(request, monkeypatch):
    """The agent class the tests of ``test_paused_call_binding.py`` build, when they run here."""
    agent_cls = getattr(request, "param", None)
    if agent_cls is not None:
        monkeypatch.setattr(binding, "Agent", agent_cls)
    return agent_cls


class CountingProvider(InMemoryTracingProvider):
    """Counts the runs the agent reads (``get``): a parent read on platform storage is a round trip."""

    reads = 0
    claim_reads = 0

    @classmethod
    async def get(cls, run_context):
        CountingProvider.reads += 1
        return await super().get(run_context)

    @classmethod
    async def get_strict(cls, run_context):
        # The gate checks claims separately from the session and history reads.
        CountingProvider.claim_reads += 1
        return await super().get_strict(run_context)


def fresh(parent_id=None, provider=CountingProvider):
    set_run_context(RunContext(parent_id=parent_id, tracing_provider=provider))
    set_call_id(None)
    set_parent_call_id(None)


class AppendsANote(Agent):
    async def resolve_memory(self):
        await super().resolve_memory()
        span = get_run_context().current_span()
        span.memory = [*span.memory, Message(role="user", content=[TextContent(text="(a note)")])]


async def reads(agent_cls, *, resume: bool, legacy: bool = False) -> tuple[int, list[str]]:
    """The runs read by the second turn of a conversation, and what the gated tool ran with. ``resume``: the first
    turn paused at an approval and the second answers it; else the first turn ended and the second is a new one.
    ``legacy``: the first turn paused before the record existed (an earlier version's run)."""
    ran = []
    tool = Tool(name="lookup", handler=lambda key: ran.append(key) or "found", requires_approval=resume)
    model = TestModel(responses=[binding.call("lookup", key="K"), "done", "next", "must not be requested"])
    agent = agent_cls(name="bot", model=model, tools=[tool], tracing_provider=CountingProvider)
    fresh()
    events, first = await binding.run(agent)
    if legacy:
        assert binding.memory_of(first)[1].metadata.pop("paused_calls")
    fresh(first.run_id)
    CountingProvider.reads = 0
    if resume:
        approval = next(e for e in events if isinstance(e, ApprovalEvent))
        _, out = await binding.run(agent, resume={approval.approval_id: True})
    else:
        _, out = await binding.run(agent, prompt="again")
    assert out.status.code == "success"
    return CountingProvider.reads, ran


class TestTheRecordIsReadOnce:
    """The record costs no read of its own where the agent resolved the memory: kept from the read that built it.
    Memory it did not resolve is checked again only when it ends in calls that still wait."""

    @pytest.mark.parametrize("override", OVERRIDES, ids=[cls.__name__ for cls in OVERRIDES])
    async def test_a_resume(self, override):
        expected, ran = await reads(Agent, resume=True)
        assert ran == ["K"]
        extra = 1 if override in READ_AGAIN else 0
        assert await reads(override, resume=True) == (expected + extra, ["K"])

    @pytest.mark.parametrize("override", OVERRIDES, ids=[cls.__name__ for cls in OVERRIDES])
    async def test_a_resume_of_a_run_paused_before_the_record(self, override):
        """What resolving the memory read of the paused run is used again: a memory put in its place (with no
        record to keep) is checked without reading the run a second time, which, failing, would refuse a call
        an earlier version's run replays by name."""
        expected, ran = await reads(Agent, resume=True, legacy=True)
        assert ran == ["K"]
        extra = 1 if override in READ_AGAIN else 0
        assert await reads(override, resume=True, legacy=True) == (expected + extra, ["K"])

    async def test_a_pause_in_an_override_reads_nothing_more_outside_a_directory(self):
        """An override that asks the user something after ``super()``, on memory a pre-hook set (nothing read of
        the paused run): outside an agent directory there are no send ids to carry on the way out, so the paused run
        is not read before the question goes out, whether calls wait in that memory or not (review of #388: it
        was, and with a slow store the turn's timeout ran out before the question was shown)."""
        from timbal.state import suspend

        async def reads(waiting: bool) -> int:
            store, asking = [], []

            def from_the_app():
                if store:
                    get_run_context().current_span().memory = list(store)

            class AsksAfterIt(Agent):
                async def resolve_memory(self):
                    await super().resolve_memory()
                    if asking:
                        suspend({"question": "Go on?"})

            tool = Tool(name="lookup", handler=lambda key: f"found {key}", requires_approval=True)
            model = TestModel(responses=[binding.call("lookup", key="K"), "done", "must not be requested"])
            agent = AsksAfterIt(
                name="bot", model=model, tools=[tool], pre_hook=from_the_app, tracing_provider=CountingProvider
            )
            fresh()
            events, first = await binding.run(agent)
            approval = next(e for e in events if isinstance(e, ApprovalEvent))
            history = binding.memory_of(first)[0]
            store[:] = (
                history if waiting else [*history[:-1], Message(role="assistant", content=[TextContent(text="ok")])]
            )
            asking.append(True)
            fresh(first.run_id)
            CountingProvider.reads = 0
            _, out = await binding.run(agent, resume={approval.approval_id: True})
            assert out.status.reason == "input_required"
            return CountingProvider.reads

        assert await reads(waiting=True) == await reads(waiting=False)

    @pytest.mark.parametrize("override", [*OVERRIDES, AppendsANote], ids=lambda cls: cls.__name__)
    async def test_a_new_turn(self, override):
        expected, _ = await reads(Agent, resume=False)
        assert (await reads(override, resume=False))[0] == expected


# The application's own copy of the conversation (what an override or a pre-hook puts in place).
APP_STORE: list = []


class ReplacesTheMemory(Agent):
    """Has the agent resolve the memory, then puts the application's own copy of the conversation in its place."""

    async def resolve_memory(self):
        await super().resolve_memory()
        get_run_context().current_span().memory = list(APP_STORE)


def from_the_store():
    """A pre-hook that loads the application's copy of the conversation (none on the first turn)."""
    if APP_STORE:
        get_run_context().current_span().memory = list(APP_STORE)


async def resume_with_the_apps_copy(make_agent, *, readable: bool, other_provider: bool) -> tuple[list, list, list]:
    """A turn pauses at an approval of the first catalog's ``lookup``; the application keeps its memory. The
    resume answers it with that copy in the agent's memory, the paused run ``readable`` or not (a run nobody
    stored), and ``other_provider``: the second catalog's ``lookup`` in place of the first one's. Returns what
    the first one ran, what the second one ran, and the tool results of the resumed run; the runs the resume
    read are in ``CountingProvider.reads``."""
    catalog, other = binding.Catalog(), binding.OtherCatalog()
    ran_first, ran_second = [], []
    first = Tool(name="lookup", handler=lambda key: ran_first.append(key) or "first", requires_approval=True)
    second = Tool(name="lookup", handler=lambda key: ran_second.append(key) or "second", requires_approval=True)
    catalog.offered[:] = [first]
    model = TestModel(responses=[binding.call("lookup", key="K"), "done", "must not be requested"])
    agent = make_agent(model, [catalog, other])
    APP_STORE.clear()
    fresh()
    events, parked = await binding.run(agent)
    approval = next(e for e in events if isinstance(e, ApprovalEvent))
    APP_STORE[:] = binding.memory_of(parked)[0]
    if other_provider:
        catalog.offered.clear()
        other.offered[:] = [second]
    fresh(parked.run_id if readable else "a-run-nobody-stored")
    CountingProvider.reads = CountingProvider.claim_reads = 0
    try:
        _, out = await binding.run(agent, resume={approval.approval_id: True})
    finally:
        APP_STORE.clear()
    return ran_first, ran_second, binding.results(binding.memory_of(out)[0])


OWN_COPY = {
    "override": lambda model, tools: ReplacesTheMemory(
        name="bot", model=model, tools=tools, tracing_provider=CountingProvider
    ),
    "pre_hook": lambda model, tools: Agent(
        name="bot", model=model, tools=tools, pre_hook=from_the_store, tracing_provider=CountingProvider
    ),
}


def plain(model, tools):
    return Agent(name="bot", model=model, tools=tools, tracing_provider=CountingProvider)


@pytest.mark.parametrize("make_agent", OWN_COPY.values(), ids=OWN_COPY.keys())
class TestTheApplicationsCopyOfThePausedTurn:
    """Memory an application puts in place of the agent's (after ``super().resolve_memory()``, or in a pre-hook)
    is checked as a caller's ``messages=`` history is, also where the agent resolved the memory with no record (a
    paused run it could not read): its waiting calls run on the answers given only on the tools they were made
    for."""

    async def test_another_providers_tool_does_not_run_it(self, make_agent):
        ran_first, ran_second, results = await resume_with_the_apps_copy(make_agent, readable=True, other_provider=True)
        assert ran_first == ran_second == []
        assert any("this call was made for" in r for r in results)

    async def test_a_paused_run_that_cannot_be_read_vouches_for_nothing(self, make_agent):
        ran_first, ran_second, results = await resume_with_the_apps_copy(
            make_agent, readable=False, other_provider=True
        )
        assert ran_first == ran_second == []
        assert any("could not be checked" in r for r in results)

    async def test_the_tool_it_was_made_for_runs_it(self, make_agent):
        ran_first, ran_second, _ = await resume_with_the_apps_copy(make_agent, readable=True, other_provider=False)
        assert (ran_first, ran_second) == (["K"], [])

    async def test_nor_for_the_tool_it_was_made_for(self, make_agent):
        """As for a caller's ``messages=`` on a paused run nobody stored (``test_paused_call_binding.py``,
        ``test_a_history_whose_turn_cannot_be_read_is_not_replayed``): nothing says the answers were for these
        calls. On main the application's copy ran by name, here and above."""
        ran_first, _, results = await resume_with_the_apps_copy(make_agent, readable=False, other_provider=False)
        assert ran_first == []
        assert any("could not be checked" in r for r in results)

    @pytest.mark.parametrize("readable", [True, False], ids=["readable", "unreadable"])
    async def test_reads_the_paused_run_as_often_as_a_plain_agent(self, make_agent, readable):
        """Checking the copy reuses what resolving the memory read of the paused run (the override), or is that
        read (the pre-hook, whose memory the agent does not resolve)."""
        await resume_with_the_apps_copy(plain, readable=readable, other_provider=False)
        assert CountingProvider.claim_reads == 1
        expected = CountingProvider.reads - CountingProvider.claim_reads
        await resume_with_the_apps_copy(make_agent, readable=readable, other_provider=False)
        # With a missing parent the plain agent generates a new call. The copy is refused before its gate.
        assert CountingProvider.claim_reads == int(readable)
        assert CountingProvider.reads - CountingProvider.claim_reads == expected


# The paused turn's assistant message, as the application keeps it (for an override that puts it back in place).
HELD: list = []


class PutsTheCallBackInPlace(Agent):
    """Edits the memory the agent resolved in place, keeping the list, its length and its last message: that last
    message becomes the paused turn's call again."""

    async def resolve_memory(self):
        await super().resolve_memory()
        if HELD:
            last = get_run_context().current_span().memory[-1]
            last.role, last.content, last.stop_reason = "assistant", list(HELD[0].content), "tool_use"


async def resume_after_an_edit_in_place(*, history: bool, readable: bool, other_provider: bool) -> tuple:
    """As :func:`resume_with_the_apps_copy`, with the agent's memory edited in place (``PutsTheCallBackInPlace``):
    ``history``, the caller passes the paused turn's history with its call taken out of the last message (no call
    waits in it); else the agent resolves the memory itself."""
    catalog, other = binding.Catalog(), binding.OtherCatalog()
    ran_first, ran_second = [], []
    first = Tool(name="lookup", handler=lambda key: ran_first.append(key) or "first", requires_approval=True)
    second = Tool(name="lookup", handler=lambda key: ran_second.append(key) or "second", requires_approval=True)
    catalog.offered[:] = [first]
    model = TestModel(responses=[binding.call("lookup", key="K"), "done", "must not be requested"])
    agent = PutsTheCallBackInPlace(name="bot", model=model, tools=[catalog, other], tracing_provider=CountingProvider)
    HELD.clear()
    fresh()
    events, parked = await binding.run(agent)
    approval = next(e for e in events if isinstance(e, ApprovalEvent))
    memory, _ = binding.memory_of(parked)
    HELD.append(memory[-1])
    if other_provider:
        catalog.offered.clear()
        other.offered[:] = [second]
    fresh(parked.run_id if readable else "a-run-nobody-stored")
    kwargs = {"resume": {approval.approval_id: True}}
    if history:
        kwargs["messages"] = [*memory[:-1], Message(role="assistant", content=[TextContent(text="one moment")])]
    try:
        _, out = await binding.run(agent, **kwargs)
    finally:
        HELD.clear()
    return ran_first, ran_second, binding.results(binding.memory_of(out)[0])


class TestAnEditInPlace:
    """Memory an override edits in place (the same list, as long, ending in the same message) is checked as the
    memory it holds now: whether a call waits in it is not read from the memory as it was resolved (review of
    #388). Calls that wait only after the edit are checked against the paused run, read once."""

    async def test_a_call_put_back_in_a_callers_history_does_not_run_on_another_providers_tool(self):
        ran_first, ran_second, results = await resume_after_an_edit_in_place(
            history=True, readable=True, other_provider=True
        )
        assert ran_first == ran_second == []
        assert any("this call was made for" in r for r in results)

    async def test_a_call_put_back_in_a_callers_history_runs_on_the_tool_it_was_made_for(self):
        ran_first, ran_second, _ = await resume_after_an_edit_in_place(
            history=True, readable=True, other_provider=False
        )
        assert (ran_first, ran_second) == (["K"], [])

    @pytest.mark.parametrize("history", [True, False], ids=["callers_history", "resolved"])
    async def test_a_paused_run_that_cannot_be_read_vouches_for_nothing(self, history):
        ran_first, ran_second, results = await resume_after_an_edit_in_place(
            history=history, readable=False, other_provider=True
        )
        assert ran_first == ran_second == []
        assert any("could not be checked" in r for r in results)


def spans_held(span) -> list:
    """The other spans ``span`` keeps alive through what it holds: its attributes, and the tuples, lists, dicts and
    sets in them."""
    seen, held, todo = {id(span)}, [], [span]
    while todo:
        for ref in gc.get_referents(todo.pop()):
            if id(ref) in seen:
                continue
            seen.add(id(ref))
            if isinstance(ref, Span):
                held.append(ref)
            if isinstance(ref, tuple | list | dict | set | Span):
                todo.append(ref)
    return held


class TestTheSpanLetsGoOfTheRunItContinues:
    """What resolving the memory read of the run a turn continues (its agent span there) is let go once the handler
    has read it: a span kept after its run does not keep every earlier turn's span with it (review of #388)."""

    @pytest.mark.parametrize("agent_cls", [Agent, *OVERRIDES], ids=lambda cls: cls.__name__)
    @pytest.mark.parametrize("resume", [True, False], ids=["resume", "new_turn"])
    async def test_after_the_turn(self, agent_cls, resume):
        tool = Tool(name="lookup", handler=lambda key: f"found {key}", requires_approval=resume)
        model = TestModel(responses=[binding.call("lookup", key="K"), "done", "next", "more", "must not be requested"])
        agent = agent_cls(name="bot", model=model, tools=[tool], tracing_provider=CountingProvider)
        fresh()
        events, out = await binding.run(agent)
        spans = []
        for turn in range(3):
            fresh(out.run_id)
            if resume and turn == 0:
                approval = next(e for e in events if isinstance(e, ApprovalEvent))
                events, out = await binding.run(agent, resume={approval.approval_id: True})
            else:
                events, out = await binding.run(agent, prompt=f"turn {turn}")
            assert out.status.code == "success"
            spans.append(binding.memory_of(out)[1])
        assert [spans_held(span) for span in spans] == [[], [], []]

    @pytest.mark.parametrize("leaves", ["fails", "pauses"])
    async def test_when_an_override_leaves_after_it(self, leaves):
        """An override that fails, or asks the user something, after ``super().resolve_memory()``: the turn ends
        before the handler reads what was kept. The span holds what the handler needs of the run it continues, never
        that run's span (review of #388: such turns, one after the other, kept the whole chain)."""
        from timbal.state import suspend

        leaving: list = []

        class LeavesAfterIt(Agent):
            async def resolve_memory(self):
                await super().resolve_memory()
                if leaving:
                    if leaves == "fails":
                        raise RuntimeError("the application's store is down")
                    suspend({"question": "Go on?"})

        agent = LeavesAfterIt(name="bot", model=TestModel(responses=["one"]), tracing_provider=CountingProvider)
        fresh()
        _, out = await binding.run(agent)
        leaving.append(True)
        spans = []
        for turn in range(3):
            fresh(out.run_id)
            _, out = await binding.run(agent, prompt=f"turn {turn}")
            assert out.status.code == ("error" if leaves == "fails" else "cancelled")
            spans.append(binding.memory_of(out)[1])
        assert [spans_held(span) for span in spans] == [[], [], []]


def tracing(store: str, tmp_path):
    if store == "sqlite":
        from timbal.state.tracing.providers import SqliteTracingProvider

        return SqliteTracingProvider.configured(_path=tmp_path / "traces.db")
    if store == "jsonl":
        from timbal.state.tracing.providers import JsonlTracingProvider

        return JsonlTracingProvider.configured(_path=tmp_path / "traces.jsonl")
    return InMemoryTracingProvider


class TestTheMemoryAPauseStores:
    """What a turn that pauses while it resolves its memory (a question an override asks after ``super()``, or a
    compactor) stores of the memory it pauses with, and what the run that answers it does with it (review of #388)."""

    @pytest.mark.parametrize("store", ["memory", "sqlite"])
    @pytest.mark.parametrize("brief", [["Replacement trip brief"], []], ids=["brief", "empty"])
    @pytest.mark.parametrize("how", ["assigned", "in_place"])
    async def test_override_replaces_history_before_reraising_a_compactor_pause(self, store, brief, how, tmp_path):
        """An override catches the compactor's question, puts other history in its place (a new list, or the same
        list refilled), and re-raises: the run that answers goes on with that history, as on main. Only a history
        the override left as it was given back is taken away for the pause."""
        from timbal.errors import Suspend
        from timbal.state import suspend

        provider = tracing(store, tmp_path)
        asking = False
        seen = []

        def compact(memory):
            if asking:
                suspend({"question": "Use the replacement history?"})
            return memory

        class ReplacesOnPause(Agent):
            async def resolve_memory(self):
                try:
                    await super().resolve_memory()
                except Suspend:
                    span = get_run_context().current_span()
                    replacement = [Message(role="user", content=[TextContent(text=text)]) for text in brief]
                    if how == "in_place":
                        span.memory[:] = replacement
                    else:
                        span.memory = replacement
                    raise

        def model(messages):
            seen.append([message.collect_text() for message in messages])
            return "done"

        agent = ReplacesOnPause(
            name="bot",
            model=TestModel(handler=model),
            memory_compaction=compact,
            memory_compaction_ratio=0,
            tracing_provider=provider,
        )
        fresh(provider=provider)
        _, first = await binding.run(agent, prompt="Original trip brief")
        asking = True
        fresh(first.run_id, provider=provider)
        events, paused = await binding.run(agent, prompt="Change the brief")
        question = next(e for e in events if isinstance(e, InteractionEvent))
        asking = False
        fresh(paused.run_id, provider=provider)
        _, resumed = await binding.run(agent, resume={question.interaction_id: "yes"})
        assert resumed.status.code == "success"
        assert seen == [["Original trip brief"], brief]

    @pytest.mark.parametrize("store", ["memory", "sqlite", "jsonl"])
    async def test_a_message_changed_in_place(self, store, tmp_path):
        """The override corrects a message in place: the run that answers its question resumes the message as
        corrected, on every provider (the message's cached dump stored it as it was)."""
        from timbal.state import suspend

        provider = tracing(store, tmp_path)
        correcting, asking, seen = [], [], []

        class Corrects(Agent):
            async def resolve_memory(self):
                await super().resolve_memory()
                if correcting:
                    for message in get_run_context().current_span().memory:
                        for content in message.content:
                            if isinstance(content, TextContent) and content.text == "Paris":
                                content.text = "Lyon"
                if asking:
                    suspend({"question": "Go on?"})

        answers = iter(["Paris", binding.call("lookup", key="K"), "done"])

        def model(messages):
            seen.append(" ".join(message.collect_text() for message in messages))
            return next(answers)

        tool = Tool(name="lookup", handler=lambda key: f"found {key}", requires_approval=True)
        agent = Corrects(name="bot", model=TestModel(handler=model), tools=[tool], tracing_provider=provider)
        fresh(provider=provider)
        _, first = await binding.run(agent, prompt="Where?")
        fresh(first.run_id, provider=provider)
        events, second = await binding.run(agent)
        approval = next(e for e in events if isinstance(e, ApprovalEvent))
        correcting.append(True)
        asking.append(True)
        fresh(second.run_id, provider=provider)
        events, third = await binding.run(agent, resume={approval.approval_id: True})
        correcting.clear()
        question = next(e for e in events if isinstance(e, InteractionEvent))
        fresh(third.run_id, provider=provider)
        _, out = await binding.run(agent, resume={approval.approval_id: True, question.interaction_id: "yes"})
        assert out.status.code == "success"
        assert "Lyon" in seen[-1]
        assert "Paris" not in seen[-1]

    @pytest.mark.parametrize("store", ["memory", "sqlite", "jsonl"])
    async def test_an_emptied_history_on_an_agent_with_a_command(self, store, tmp_path):
        """The override empties the memory: the run that answers its question resumes the empty history (not the
        turn before's, rebuilt), and an agent with a slash command goes on (its command check read the history's
        last message)."""
        from timbal.state import suspend

        provider = tracing(store, tmp_path)
        emptying, asking, seen = [], [], []

        class Empties(Agent):
            async def resolve_memory(self):
                await super().resolve_memory()
                if emptying:
                    get_run_context().current_span().memory = []
                if asking:
                    suspend({"question": "Start over?"})

        note = Tool(name="note", handler=lambda text: f"noted {text}", command="/note")

        def model(messages):
            seen.append([message.collect_text() for message in messages])
            return "done"

        agent = Empties(name="bot", model=TestModel(handler=model), tools=[note], tracing_provider=provider)
        fresh(provider=provider)
        _, first = await binding.run(agent, prompt="hello")
        emptying.append(True)
        asking.append(True)
        fresh(first.run_id, provider=provider)
        events, second = await binding.run(agent)
        emptying.clear()
        question = next(e for e in events if isinstance(e, InteractionEvent))
        fresh(second.run_id, provider=provider)
        _, out = await binding.run(agent, resume={question.interaction_id: "yes"})
        assert out.status.code == "success"
        assert seen == [["hello"], []]

    async def test_a_question_with_tracing_off_stores_no_file(self, monkeypatch, tmp_path):
        """With tracing off nothing reads the memory a pause would store: the override's question goes out without
        the files it attached being stored first (a storage failure ended the turn in error, the question never
        shown)."""
        from timbal.state import suspend
        from timbal.types.content import FileContent
        from timbal.types.file import File

        stored = []

        async def storage_is_down(self):
            stored.append(self)
            raise ConnectionError("storage is down")

        monkeypatch.setattr(File, "persist", storage_is_down)

        path = tmp_path / "notes.txt"
        path.write_text("the notes")

        class AttachesAndAsks(Agent):
            """Attaches the application's notes to the turn, then asks whether to use them."""

            async def resolve_memory(self):
                await super().resolve_memory()
                notes = Message(role="user", content=[FileContent(file=File.validate(str(path)))])
                get_run_context().current_span().memory.append(notes)
                suspend({"question": "Use the notes?"})

        agent = AttachesAndAsks(name="bot", model=TestModel(responses=["done"]), tracing_provider=None)
        fresh(provider=None)
        events, out = await binding.run(agent)
        assert out.status.reason == "input_required"
        assert any(isinstance(e, InteractionEvent) for e in events)
        assert stored == []

    @pytest.mark.parametrize("store", ["memory", "sqlite", "jsonl"])
    async def test_a_compactor_that_asks_on_a_resume(self, store, tmp_path):
        """A compactor asks the user something while a resume compacts the history ahead of its waiting call: the
        pause stores the history with that call, and the run that answers runs it (the call was taken out of the
        memory while the compactor ran, and the pause stored what was left)."""
        from timbal.state import suspend

        provider = tracing(store, tmp_path)
        asking, ran = [], []

        def asks_first(memory):
            if asking:
                suspend({"question": "Compact the history?"})
            return memory

        answers = iter([binding.call("lookup", key="K"), "done"])
        tool = Tool(name="lookup", handler=lambda key: ran.append(key) or f"found {key}", requires_approval=True)
        agent = Agent(
            name="bot",
            model=TestModel(handler=lambda _messages: next(answers)),
            tools=[tool],
            memory_compaction=asks_first,
            memory_compaction_ratio=0,
            tracing_provider=provider,
        )
        fresh(provider=provider)
        events, first = await binding.run(agent)
        approval = next(e for e in events if isinstance(e, ApprovalEvent))
        asking.append(True)
        fresh(first.run_id, provider=provider)
        events, second = await binding.run(agent, resume={approval.approval_id: True})
        question = next(e for e in events if isinstance(e, InteractionEvent))
        fresh(second.run_id, provider=provider)
        _, out = await binding.run(agent, resume={approval.approval_id: True, question.interaction_id: "yes"})
        assert out.status.code == "success"
        assert ran == ["K"]

    @pytest.mark.parametrize("store", ["sqlite", "jsonl"])
    async def test_a_compactor_that_trims_in_place_and_asks(self, store, tmp_path):
        """A compactor trims a message in place, then asks the user something, while a resume compacts: the pause
        stores no memory, and the run that answers compacts the memory of the run it continues again, not what the
        compactor had made of it (trimmed twice, the model lost two lines). Not on in-memory tracing, which keeps
        the message objects themselves: an edit in place reaches the run this one continues there too."""
        from timbal.state import suspend

        provider = tracing(store, tmp_path)
        asking, seen = [], []

        def trims_and_asks(memory):
            if asking:
                for content in memory[0].content:
                    if isinstance(content, TextContent):
                        content.text = content.text.split("\n", 1)[1]
                suspend({"question": "Trimmed the first line. Go on?"})
                asking.clear()
            return memory

        answers = iter([binding.call("lookup", key="K"), "done"])

        def model(messages):
            seen.append(" ".join(message.collect_text() for message in messages))
            return next(answers)

        tool = Tool(name="lookup", handler=lambda key: f"found {key}", requires_approval=True)
        agent = Agent(
            name="bot",
            model=TestModel(handler=model),
            tools=[tool],
            memory_compaction=trims_and_asks,
            memory_compaction_ratio=0,
            tracing_provider=provider,
        )
        fresh(provider=provider)
        events, first = await binding.run(agent, prompt="first line\nsecond line\nthird line")
        approval = next(e for e in events if isinstance(e, ApprovalEvent))
        asking.append(True)
        fresh(first.run_id, provider=provider)
        events, second = await binding.run(agent, resume={approval.approval_id: True})
        question = next(e for e in events if isinstance(e, InteractionEvent))
        fresh(second.run_id, provider=provider)
        _, out = await binding.run(agent, resume={approval.approval_id: True, question.interaction_id: "yes"})
        assert out.status.code == "success"
        assert "second line" in seen[-1]
        assert "first line" not in seen[-1]

    @pytest.mark.parametrize("store", ["memory", "sqlite", "jsonl"])
    async def test_a_compactor_that_fails_between_steps(self, store, tmp_path):
        """A compactor fails between two steps of a turn, while the step's call and its result are out of the memory
        (protected from it): the turn keeps them, and the next turn's model sees them (in-memory tracing lost them)."""
        from timbal.types.content import ToolUseContent

        provider = tracing(store, tmp_path)
        failing, seen = [True], []

        def fails_once(memory):
            # Not on the turn's first compaction (no tool result yet), nor after the first step (its batch is the
            # protected tail): after the second, with the first step's result in what it is given.
            if failing and any(message.role == "tool" for message in memory):
                failing.clear()
                raise RuntimeError("the summarizer is down")
            return memory

        def lookup(key):
            return Message(role="assistant", content=[ToolUseContent(id=f"c-{key}", name="lookup", input={"key": key})])

        answers = iter([lookup("A"), lookup("B"), "after"])

        def model(messages):
            seen.append(list(messages))
            return next(answers)

        agent = Agent(
            name="bot",
            model=TestModel(handler=model),
            tools=[Tool(name="lookup", handler=lambda key: f"found {key}")],
            memory_compaction=fails_once,
            memory_compaction_ratio=0,
            tracing_provider=provider,
        )
        fresh(provider=provider)
        _, first = await binding.run(agent)
        assert first.status.code == "error"
        fresh(first.run_id, provider=provider)
        _, out = await binding.run(agent, prompt="next")
        assert out.status.code == "success"
        assert binding.results(seen[-1]) == ["found A", "found B"]

    @pytest.mark.parametrize("store", ["memory", "sqlite", "jsonl"])
    @pytest.mark.parametrize("answer", ["cut_at_the_limit", "on_a_turn_that_may_stay_silent"])
    async def test_an_empty_answer_after_an_emptied_history(self, store, answer, tmp_path):
        """The override empties the memory and asks; in the run that answers it the model answers with no text,
        which is not stored. Cut at the output limit, it is asked again with a larger budget; on a turn that may stay
        silent, the turn ends. Neither reads the message before the answer, which an emptied history does not
        have."""
        from timbal.core.chat_session import SILENT_REPLY
        from timbal.state import suspend

        provider = tracing(store, tmp_path)
        emptying, asking = [], []

        class Empties(Agent):
            async def resolve_memory(self):
                await super().resolve_memory()
                if emptying:
                    get_run_context().current_span().memory = []
                if asking:
                    suspend({"question": "Start over?"})

        cut = answer == "cut_at_the_limit"
        empty = Message(
            role="assistant", content=[TextContent(text="")], stop_reason="max_tokens" if cut else "end_turn"
        )
        answers = iter(["hi", empty, "done"])
        agent = Empties(
            name="bot",
            model=TestModel(handler=lambda _messages: next(answers)),
            max_tokens=50,
            tracing_provider=provider,
        )
        fresh(provider=provider)
        _, first = await binding.run(agent, prompt="hello")
        emptying.append(True)
        asking.append(True)
        fresh(first.run_id, provider=provider)
        events, second = await binding.run(agent)
        emptying.clear()
        question = next(e for e in events if isinstance(e, InteractionEvent))
        fresh(second.run_id, provider=provider)
        if not cut:
            get_run_context()._silence_token = SILENT_REPLY
        _, out = await binding.run(agent, resume={question.interaction_id: "yes"})
        assert out.status.code == "success"
        metadata = binding.memory_of(out)[1].metadata
        if cut:
            assert metadata["max_tokens_retry"] == {"from": 50, "to": 200}
            assert out.output.collect_text() == "done"
        else:
            assert "silent" not in metadata  # an empty answer is not the silence token

    @pytest.mark.parametrize("how", ["callers_history", "stored_by_a_pause"])
    async def test_an_assistant_message_runs_no_command(self, how, tmp_path):
        """The history's last message is the assistant's, its text a command's: no command runs, only a user's
        message runs one. A caller's history (``messages=``), or the memory an override stored as it asked
        something."""
        from timbal.state import suspend

        provider = tracing("sqlite", tmp_path)
        noting, noted = [], []
        note_text = Message(role="assistant", content=[TextContent(text="/note pay the invoice")])

        class Notes(Agent):
            async def resolve_memory(self):
                await super().resolve_memory()
                if noting:
                    get_run_context().current_span().memory.append(note_text)
                    suspend({"question": "Go on?"})

        note = Tool(name="note", handler=lambda text: noted.append(text) or f"noted {text}", command="/note")
        agent = Notes(name="bot", model=TestModel(responses=["done"]), tools=[note], tracing_provider=provider)
        fresh(provider=provider)
        if how == "callers_history":
            hello = Message(role="user", content=[TextContent(text="hello")])
            _, out = await binding.run(agent, prompt=None, messages=[hello, note_text])
        else:
            _, first = await binding.run(agent, prompt="hello")
            noting.append(True)
            fresh(first.run_id, provider=provider)
            events, second = await binding.run(agent)
            noting.clear()
            question = next(e for e in events if isinstance(e, InteractionEvent))
            fresh(second.run_id, provider=provider)
            _, out = await binding.run(agent, resume={question.interaction_id: "yes"})
        assert out.status.code == "success"
        assert noted == []


class TestACompactorThatFails:
    """A compactor that fails while the turn resolves its memory leaves the history as it was assembled before it
    ran, and so does one whose question an override catches: only a question that leaves the turn takes the memory
    away with it (review of #388)."""

    @pytest.mark.parametrize("store", ["memory", "sqlite"])
    async def test_an_override_that_swallows_its_question_goes_on_with_the_history(self, store, tmp_path):
        """The override catches every exception out of ``super()``, the compactor's question included, and goes
        on: the model is sent the whole conversation (the memory was cleared for the pause that never left)."""
        from timbal.state import suspend

        provider = tracing(store, tmp_path)
        asking, seen = [], []

        def asks(memory):
            if asking:
                suspend({"question": "Summarize the history first?"})
            return memory

        class CatchesEverything(Agent):
            async def resolve_memory(self):
                try:
                    await super().resolve_memory()
                except Exception:
                    pass  # not compacted this turn

        answers = iter(["Paris", "noted"])

        def model(messages):
            seen.append(" | ".join(message.collect_text() for message in messages))
            return next(answers)

        agent = CatchesEverything(
            name="bot",
            model=TestModel(handler=model),
            memory_compaction=asks,
            memory_compaction_ratio=0,
            tracing_provider=provider,
        )
        fresh(provider=provider)
        _, first = await binding.run(agent, prompt="Where?")
        asking.append(True)
        fresh(first.run_id, provider=provider)
        _, out = await binding.run(agent, prompt="next")
        assert out.status.code == "success"
        assert seen[-1] == "Where? | Paris | next"

    @pytest.mark.parametrize("store", ["memory", "sqlite"])
    async def test_one_that_took_messages_out_in_place(self, store, tmp_path):
        """The compactor takes the first message out of the list it is given, then fails, and the override goes on:
        the model is sent the history as it was assembled (the list was put back with the message missing)."""
        provider = tracing(store, tmp_path)
        failing, seen = [], []

        def drops_then_fails(memory):
            if failing:
                del memory[0]
                raise ConnectionError("the summarizer is down")
            return memory

        class GoesOnWithout(Agent):
            async def resolve_memory(self):
                try:
                    await super().resolve_memory()
                except ConnectionError:
                    pass  # not compacted this turn

        answers = iter(["Paris", "noted"])

        def model(messages):
            seen.append(" | ".join(message.collect_text() for message in messages))
            return next(answers)

        agent = GoesOnWithout(
            name="bot",
            model=TestModel(handler=model),
            memory_compaction=drops_then_fails,
            memory_compaction_ratio=0,
            tracing_provider=provider,
        )
        fresh(provider=provider)
        _, first = await binding.run(agent, prompt="Where?")
        failing.append(True)
        fresh(first.run_id, provider=provider)
        _, out = await binding.run(agent, prompt="next")
        assert out.status.code == "success"
        assert seen[-1] == "Where? | Paris | next"

    @pytest.mark.parametrize("where", ["compaction", "dump"])
    async def test_handled_on_a_resume_reads_the_paused_run_no_more(self, where, monkeypatch):
        """The compactor, or the dump of the history ahead of it, fails as a resume assembles its memory, after the
        paused run was read, and the override goes on: the approved call is checked against that read. The store is
        away by then, and a second read, coming back with nothing, refused the call as unverified (Cursor Bugbot on
        #388)."""
        import timbal.core.agent as agent_module

        away, failing, ran = [], [], []
        dump = agent_module.dump

        async def dump_that_fails(value, *args, **kwargs):
            if failing and where == "dump" and not away:
                away.append(True)
                raise ConnectionError("the file store is down")
            return await dump(value, *args, **kwargs)

        monkeypatch.setattr(agent_module, "dump", dump_that_fails)

        class GoesAway(InMemoryTracingProvider):
            @classmethod
            async def get(cls, run_context):
                return None if away else await super().get(run_context)

        def summarizes(memory):
            if failing and where == "compaction":
                away.append(True)
                raise ConnectionError("the summarizer is down")
            return memory

        class GoesOnWithout(Agent):
            async def resolve_memory(self):
                try:
                    await super().resolve_memory()
                except ConnectionError:
                    pass  # not compacted this turn

        tool = Tool(name="lookup", handler=lambda key: ran.append(key) or f"found {key}", requires_approval=True)
        agent = GoesOnWithout(
            name="bot",
            model=TestModel(responses=[binding.call("lookup", key="K"), "done"]),
            tools=[tool],
            memory_compaction=summarizes,
            memory_compaction_ratio=0,
            tracing_provider=GoesAway,
        )
        fresh(provider=GoesAway)
        events, first = await binding.run(agent)
        approval = next(e for e in events if isinstance(e, ApprovalEvent))
        failing.append(True)
        fresh(first.run_id, provider=GoesAway)
        _, out = await binding.run(agent, resume={approval.approval_id: True})
        assert away  # it failed where it should
        assert out.status.code == "success"
        assert ran == ["K"]

    @pytest.mark.parametrize("store", ["memory", "sqlite"])
    @pytest.mark.parametrize("handled", [True, False], ids=["handled", "not_handled"])
    async def test_on_a_resume(self, store, handled, tmp_path):
        """The compactor fails as a resume compacts ahead of the approved call. Handled by the override, the turn
        goes on and runs the call once. Not handled, the turn fails without running it, and the next turn is sent
        the call answered as interrupted (in-memory tracing dropped the call from the history)."""
        provider = tracing(store, tmp_path)
        failing, ran, seen = [], [], []

        def summarizes(memory):
            if failing:
                raise ConnectionError("the summarizer is down")
            return memory

        class Handles(Agent):
            async def resolve_memory(self):
                try:
                    await super().resolve_memory()
                except ConnectionError:
                    if not handled:
                        raise

        answers = iter([binding.call("lookup", key="K"), "done"])

        def model(messages):
            seen.append(list(messages))
            return next(answers)

        tool = Tool(name="lookup", handler=lambda key: ran.append(key) or f"found {key}", requires_approval=True)
        agent = Handles(
            name="bot",
            model=TestModel(handler=model),
            tools=[tool],
            memory_compaction=summarizes,
            memory_compaction_ratio=0,
            tracing_provider=provider,
        )
        fresh(provider=provider)
        events, first = await binding.run(agent)
        approval = next(e for e in events if isinstance(e, ApprovalEvent))
        failing.append(True)
        fresh(first.run_id, provider=provider)
        _, out = await binding.run(agent, resume={approval.approval_id: True})
        if handled:
            assert out.status.code == "success"
            assert ran == ["K"]
            return
        assert out.status.code == "error"
        failing.clear()
        fresh(out.run_id, provider=provider)
        _, out = await binding.run(agent, prompt="next")
        assert out.status.code == "success"
        assert ran == []
        assert len(binding.results(seen[-1])) == 1  # the call is answered, not dropped

    @pytest.mark.parametrize("store", ["memory", "sqlite", "jsonl"])
    async def test_an_override_that_handles_it_goes_on_with_the_history(self, store, tmp_path):
        """The override catches the compactor's error and goes on: the model is sent the whole conversation (the
        memory was cleared, and the handler failed before calling it)."""
        provider = tracing(store, tmp_path)
        failing, seen = [], []

        def summarizes(memory):
            if failing:
                raise ConnectionError("the summarizer is down")
            return memory

        class GoesOnWithout(Agent):
            async def resolve_memory(self):
                try:
                    await super().resolve_memory()
                except ConnectionError:
                    pass  # not compacted this turn

        answers = iter(["Paris", "noted"])

        def model(messages):
            seen.append(" | ".join(message.collect_text() for message in messages))
            return next(answers)

        agent = GoesOnWithout(
            name="bot",
            model=TestModel(handler=model),
            memory_compaction=summarizes,
            memory_compaction_ratio=0,
            tracing_provider=provider,
        )
        fresh(provider=provider)
        _, first = await binding.run(agent, prompt="Where?")
        failing.append(True)
        fresh(first.run_id, provider=provider)
        _, out = await binding.run(agent, prompt="next")
        assert out.status.code == "success"
        assert seen[-1] == "Where? | Paris | next"

    async def test_the_history_outlives_the_turns_it_fails(self):
        """Nine turns fail one after the other while the summarizer is down, more than a history is rebuilt across
        (``_previous_memory``): on in-memory tracing each keeps the history it assembled, and the turn after the
        outage is sent the conversation from its start."""
        failing, seen = [], []

        def summarizes(memory):
            if failing:
                raise ConnectionError("the summarizer is down")
            return memory

        answers = iter(["Paris", "back"])

        def model(messages):
            seen.append(" | ".join(message.collect_text() for message in messages))
            return next(answers)

        agent = Agent(
            name="bot",
            model=TestModel(handler=model),
            memory_compaction=summarizes,
            memory_compaction_ratio=0,
            tracing_provider=InMemoryTracingProvider,
        )
        fresh(provider=InMemoryTracingProvider)
        _, out = await binding.run(agent, prompt="Where?")
        failing.append(True)
        for attempt in range(9):
            fresh(out.run_id, provider=InMemoryTracingProvider)
            _, out = await binding.run(agent, prompt=f"try {attempt}")
            assert out.status.code == "error"
        failing.clear()
        fresh(out.run_id, provider=InMemoryTracingProvider)
        _, out = await binding.run(agent, prompt="again")
        assert out.status.code == "success"
        assert seen[-1].startswith("Where? | Paris | try 0")
        assert seen[-1].endswith("try 8 | again")
