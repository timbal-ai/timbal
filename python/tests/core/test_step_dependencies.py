"""The step dependencies of a callable (`runnable._step_dependencies`): read from
its source once per definition and source file, so tools built for every request
do not parse their module again."""

import ast
import gc
import importlib.util
import os
import sys
import time
import types

import pytest
from timbal import Tool
from timbal.core import runnable

STEPS = """
from timbal.state import get_run_context
import timbal.state as state


def reads_one():
    ctx = get_run_context()
    return ctx.step_span("fetch").output


def reads_two():
    return get_run_context().step_span("a").output + get_run_context().step_span("b").output


def reads_module():
    return state.get_run_context().step_span("m").output


def same_name():
    return get_run_context().step_span("first").output


def factory():
    def same_name():
        return get_run_context().step_span("second").output

    def reads_nothing():
        return 1

    reads_lam = lambda: get_run_context().step_span("lam").output  # noqa: E731
    reads_none = lambda: 2  # noqa: E731
    return same_name, reads_nothing, reads_lam, reads_none
"""


def load_path(path, name: str):
    spec = importlib.util.spec_from_file_location(name, path)
    module = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(module)
    return module


def load(tmp_path, name: str, source: str):
    path = tmp_path / f"{name}.py"
    path.write_text(source, encoding="utf-8")
    return load_path(path, name)


def test_it_reads_what_each_function_reads(tmp_path):
    steps = load(tmp_path, "steps_read", STEPS)
    same_name, reads_nothing, reads_lam, reads_none = steps.factory()
    assert runnable._step_dependencies(steps.reads_one) == ["fetch"]
    assert runnable._step_dependencies(steps.reads_two) == ["a", "b"]
    assert runnable._step_dependencies(steps.reads_module) == ["m"]
    # Two definitions of one name: each its own.
    assert runnable._step_dependencies(steps.same_name) == ["first"]
    assert runnable._step_dependencies(same_name) == ["second"]
    assert runnable._step_dependencies(reads_nothing) == []
    assert runnable._step_dependencies(reads_lam) == ["lam"]
    assert runnable._step_dependencies(reads_none) == []


def test_the_closures_of_one_definition_read_its_source_once(tmp_path):
    steps = load(tmp_path, "steps_once", STEPS)
    first = steps.factory()[0]
    assert runnable._step_dependencies(first) == ["second"]
    # Gone from disk, and from the per-file cache: the next closure of the
    # same definition is answered from its code, without the source.
    (tmp_path / "steps_once.py").unlink()
    runnable._FILE_DEPENDENCIES.clear()
    again = steps.factory()[0]
    assert again is not first and again.__code__ is first.__code__
    assert runnable._step_dependencies(again) == ["second"]
    # A copy each time: the caller's list is its own.
    runnable._step_dependencies(again).append("mutated")
    assert runnable._step_dependencies(again) == ["second"]


def test_a_file_that_never_names_step_span_is_not_parsed(tmp_path, monkeypatch):
    plain = load(
        tmp_path, "plain_tools", 'async def lookup(query: str) -> str:\n    """Café — not ASCII."""\n    return query\n'
    )
    parsed = []
    real_parse = ast.parse
    monkeypatch.setattr(runnable.ast, "parse", lambda source, *a, **k: parsed.append(1) or real_parse(source, *a, **k))
    tool = Tool(name="lookup", handler=plain.lookup)
    assert tool._dependencies == [] and parsed == []


def test_a_look_alike_name_is_read_as_python_reads_it(tmp_path):
    # Python folds identifiers with NFKC: full-width letters name `step_span`.
    source = 'from timbal.state import get_run_context\n\n\ndef wide():\n    return get_run_context().ｓｔｅｐ_ｓｐａｎ("w")\n'
    wide = load(tmp_path, "wide_steps", source)
    assert runnable._step_dependencies(wide.wide) == ["w"]


def test_a_changed_file_is_read_again(tmp_path):
    before = load(tmp_path, "changing", STEPS)
    assert runnable._step_dependencies(before.reads_one) == ["fetch"]
    after = load(tmp_path, "changing", STEPS.replace('step_span("fetch")', 'step_span("fetched_again")'))
    assert runnable._step_dependencies(after.reads_one) == ["fetched_again"]


def test_wrappers_that_share_their_code_are_read_for_what_they_wrap(tmp_path):
    source = (
        STEPS
        + """

import functools


def wrapped(fn):
    @functools.wraps(fn)
    def wrapper(*args, **kwargs):
        return fn(*args, **kwargs)

    return wrapper


wrapped_one = wrapped(reads_one)
wrapped_module = wrapped(reads_module)
"""
    )
    steps = load(tmp_path, "steps_wrapped", source)
    assert steps.wrapped_one.__code__ is steps.wrapped_module.__code__
    assert runnable._step_dependencies(steps.wrapped_one) == ["fetch"]
    assert runnable._step_dependencies(steps.wrapped_module) == ["m"]


def test_tools_built_for_each_request_parse_their_module_once(tmp_path, monkeypatch):
    steps = load(tmp_path, "steps_tools", STEPS)
    parsed = []
    real_parse = ast.parse
    monkeypatch.setattr(runnable.ast, "parse", lambda source, *a, **k: parsed.append(1) or real_parse(source, *a, **k))
    tools = [Tool(name=f"lam_{turn}", handler=steps.factory()[2]) for turn in range(3)]
    tools.append(Tool(name="one", handler=steps.reads_one))
    assert [tool._dependencies for tool in tools] == [["lam"], ["lam"], ["lam"], ["fetch"]]
    assert parsed == [1]


WHEN = """
from timbal.state import get_run_context


def ready(read=lambda: get_run_context().step_span("{step}").output):
    return read()
"""


def test_equal_code_in_two_files_is_read_for_each(tmp_path):
    # The same body at the same line in two files: equal code objects (a code
    # object's equality leaves out its file), whose defaults read other steps.
    first = load(tmp_path, "when_a", WHEN.format(step="fetch_a"))
    second = load(tmp_path, "when_b", WHEN.format(step="fetch_b"))
    assert first.ready.__code__ == second.ready.__code__ and first.ready.__code__ is not second.ready.__code__
    assert runnable._step_dependencies(first.ready) == ["fetch_a"]
    assert runnable._step_dependencies(second.ready) == ["fetch_b"]
    assert runnable._step_dependencies(first.ready) == ["fetch_a"]


def test_an_entry_goes_with_its_code(tmp_path):
    module = load(tmp_path, "when_gone", WHEN.format(step="gone"))
    assert runnable._step_dependencies(module.ready) == ["gone"]
    key = id(module.ready.__code__)
    assert key in runnable._STEP_DEPENDENCIES
    del module
    gc.collect()
    assert key not in runnable._STEP_DEPENDENCIES


HANDLER = """
from timbal.state import get_run_context


def handler():
    return get_run_context().step_span("{step}").output
"""


@pytest.mark.skipif(os.name == "nt", reason="a directory symlink needs a privilege on Windows")
def test_a_file_a_release_switch_points_to_is_read_again(tmp_path):
    # Same size and modification time: only the file is another.
    one, two = tmp_path / "release_1", tmp_path / "release_2"
    one.mkdir()
    two.mkdir()
    (one / "handlers.py").write_text(HANDLER.format(step="step1"))
    (two / "handlers.py").write_text(HANDLER.format(step="step2"))
    before = os.stat(one / "handlers.py")
    os.utime(two / "handlers.py", ns=(before.st_atime_ns, before.st_mtime_ns))
    current = tmp_path / "current"
    current.symlink_to(one)
    first = load_path(current / "handlers.py", "release_one")
    assert runnable._step_dependencies(first.handler) == ["step1"]
    current.unlink()
    current.symlink_to(two)
    second = load_path(current / "handlers.py", "release_two")
    assert runnable._step_dependencies(second.handler) == ["step2"]


def test_a_file_replaced_at_its_path_is_read_again(tmp_path, monkeypatch):
    # Another file moved over the path, with the same size and modification time.
    monkeypatch.setattr(sys, "dont_write_bytecode", True)
    path, fresh = tmp_path / "replaced.py", tmp_path / "replaced.new"
    path.write_text(HANDLER.format(step="step1"))
    before = os.stat(path)
    first = load_path(path, "replaced_one")
    assert runnable._step_dependencies(first.handler) == ["step1"]
    fresh.write_text(HANDLER.format(step="step2"))
    os.utime(fresh, ns=(before.st_atime_ns, before.st_mtime_ns))
    os.replace(fresh, path)
    second = load_path(path, "replaced_two")
    assert runnable._step_dependencies(second.handler) == ["step2"]


@pytest.mark.parametrize("ctime_is_change_time", [True, False], ids=["change-time", "text-digest"])
def test_a_rewrite_that_keeps_the_modification_time_is_read_again(tmp_path, monkeypatch, ctime_is_change_time):
    # POSIX tells such a rewrite by the change time; Windows, which keeps none
    # (its `st_ctime` is the creation time), by the text.
    if ctime_is_change_time and os.name == "nt":
        pytest.skip("st_ctime is the creation time on Windows")
    monkeypatch.setattr(runnable, "_CTIME_IS_CHANGE_TIME", ctime_is_change_time)
    monkeypatch.setattr(sys, "dont_write_bytecode", True)
    path = tmp_path / "rewritten.py"
    path.write_text(HANDLER.format(step="step1"))
    before = os.stat(path)
    first = load_path(path, "rewritten_one")
    assert runnable._step_dependencies(first.handler) == ["step1"]
    time.sleep(0.05)  # past the file system's clock tick, so a change time moves
    path.write_text(HANDLER.format(step="step2"))
    os.utime(path, ns=(before.st_atime_ns, before.st_mtime_ns))
    after = os.stat(path)
    assert (after.st_ino, after.st_size, after.st_mtime_ns) == (before.st_ino, before.st_size, before.st_mtime_ns)
    if ctime_is_change_time:
        assert after.st_ctime_ns != before.st_ctime_ns
    second = load_path(path, "rewritten_two")
    assert runnable._step_dependencies(second.handler) == ["step2"]


@pytest.mark.skipif(os.name == "nt", reason="a directory symlink needs a privilege on Windows")
def test_a_release_switch_between_the_look_and_the_read_keeps_nothing_under_the_old_release(tmp_path, monkeypatch):
    # The path is looked at (release one), then switched, then read (release
    # two): what was read is kept under release two's version only, so after a
    # rollback release one's handlers read their own step again.
    monkeypatch.setattr(sys, "dont_write_bytecode", True)
    one, two = tmp_path / "release_1", tmp_path / "release_2"
    one.mkdir()
    two.mkdir()
    (one / "handlers.py").write_text(HANDLER.format(step="from_1"))
    (two / "handlers.py").write_text(HANDLER.format(step="from_2"))
    current = tmp_path / "current"
    current.symlink_to(one)
    first = load_path(current / "handlers.py", "switching_one")

    def switching_open(path, *args, **kwargs):
        if os.readlink(current) == str(one):
            current.unlink()
            current.symlink_to(two)
        return open(path, *args, **kwargs)

    monkeypatch.setattr(runnable, "open", switching_open, raising=False)
    assert runnable._step_dependencies(first.handler) == ["from_2"]  # what the path held when read, as before
    monkeypatch.delattr(runnable, "open")
    current.unlink()
    current.symlink_to(one)
    # Nor kept for the handler whose build raced the switch: it reads again.
    assert runnable._step_dependencies(first.handler) == ["from_1"]
    again = load_path(current / "handlers.py", "switching_again")
    assert runnable._step_dependencies(again.handler) == ["from_1"]


def test_a_file_that_changes_while_it_is_read_is_not_kept(tmp_path, monkeypatch):
    path = tmp_path / "moving.py"
    path.write_text(HANDLER.format(step="step1"))
    module = load_path(path, "moving")
    real_fstat, looks = os.fstat, []

    def fstat(fd):
        stat = real_fstat(fd)
        looks.append(stat)
        if len(looks) % 2:
            return stat
        # The look after the read: the file was rewritten meanwhile.
        return types.SimpleNamespace(
            st_dev=stat.st_dev,
            st_ino=stat.st_ino,
            st_size=stat.st_size,
            st_mtime_ns=stat.st_mtime_ns + 1,
            st_ctime_ns=stat.st_ctime_ns + 1,
        )

    monkeypatch.setattr(runnable.os, "fstat", fstat)
    runnable._FILE_DEPENDENCIES.clear()
    assert runnable._step_dependencies(module.handler) == ["step1"]
    assert len(looks) == 2
    assert not any(path_kept == str(path) for path_kept, _ in runnable._FILE_DEPENDENCIES)
