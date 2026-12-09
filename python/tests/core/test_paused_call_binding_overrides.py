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

import pytest
from timbal import Agent, Tool
from timbal.core.test_model import TestModel
from timbal.state import get_run_context, set_call_id, set_parent_call_id, set_run_context
from timbal.state.context import RunContext
from timbal.state.tracing.providers import InMemoryTracingProvider
from timbal.types.content import TextContent
from timbal.types.events import ApprovalEvent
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

    @classmethod
    async def get(cls, run_context):
        CountingProvider.reads += 1
        return await super().get(run_context)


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
    CountingProvider.reads = 0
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
        expected = CountingProvider.reads
        await resume_with_the_apps_copy(make_agent, readable=readable, other_provider=False)
        assert CountingProvider.reads == expected
