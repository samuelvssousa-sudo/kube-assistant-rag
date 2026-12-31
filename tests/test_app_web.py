"""The chat in the browser (docs/02-architecture.md D98), run by Streamlit's own test runner: no browser, no network, and a
scripted model."""

import tomllib
from collections.abc import Callable, Iterator
from pathlib import Path

import pytest
import streamlit as st
from memory_helpers import PATTERNS, RULES, START
from streamlit.testing.v1 import AppTest
from turn_helpers import DELETE, output

from kube_assistant.app import render, session
from kube_assistant.evals.turns import counted_ids, scripted_services
from kube_assistant.llm import Fail, Reply, ScriptedTransport
from kube_assistant.memory import MemoryStore
from kube_assistant.orchestrator import Services, StartupError

ROOT = Path(__file__).resolve().parents[1]
PAGE = ROOT / "src" / "kube_assistant" / "app" / "web.py"
Open = Callable[..., Services]


@pytest.fixture(autouse=True)
def _alone(monkeypatch: pytest.MonkeyPatch) -> Iterator[None]:
    """Each test has its process: nothing cached. And the address of the project, wherever pytest was started."""
    before = st.get_option("server.address")
    st.config.set_option("server.address", "127.0.0.1")
    monkeypatch.setattr("kube_assistant.llm.ledger.LEDGER", Path("data/no-such-ledger.jsonl"))
    st.cache_resource.clear()
    yield
    st.cache_resource.clear()
    st.config.set_option("server.address", before)


@pytest.fixture
def opened(tmp_path: Path, monkeypatch: pytest.MonkeyPatch) -> Iterator[Open]:
    """Makes the services with what the model will say. ``opened.count``: how many times a page asked for them."""
    with MemoryStore.open(tmp_path / "memory.sqlite", any_thread=True) as store:
        def make(*model: object) -> Services:
            steps = [each if isinstance(each, Fail) else Reply(each.model_dump_json()) for each in model]
            made = scripted_services(store, ScriptedTransport(steps), START, ids=counted_ids(), rules=RULES, patterns=PATTERNS)

            def build(root: Path, *, any_thread: bool) -> Services:
                assert root == ROOT and any_thread
                make.count += 1
                return made
            monkeypatch.setattr(session, "build_services", build)
            return made
        make.count = 0
        yield make


def page() -> AppTest:
    return whole(AppTest.from_file(str(PAGE), default_timeout=30).run())


def whole(tab: AppTest) -> AppTest:
    assert not tab.exception
    return tab


def say(tab: AppTest, message: str) -> AppTest:
    return whole(tab.chat_input[0].set_value(message).run())


def drawn(tab: AppTest) -> str:
    return "\n".join(each.value for each in (*tab.markdown, *tab.text, *tab.warning, *tab.info, *tab.caption))


# --- a conversation -------------------------------------------------------------------------------------------

def test_the_same_conversation_as_in_the_terminal(opened: Open) -> None:
    made = opened(output(), output("Delete it [1].", commands=(DELETE,)))
    tab = say(page(), "Why does it restart?")
    assert [each.name for each in tab.chat_message] == ["user", "assistant"]
    assert "Look at the events" in tab.chat_message[1].markdown[0].value
    (sources,) = tab.expander
    assert "Debug Pods › Events" in sources.markdown[0].value and "CC BY 4.0" in sources.markdown[0].value
    tab = say(tab, "How do I delete web-1?")
    (asked,) = tab.warning
    assert "confirm 0a00" in asked.value and "kubectl delete" not in drawn(tab)
    tab = say(tab, "confirm 0a00")
    assert "kubectl delete pod web-1" in tab.chat_message[-1].markdown[0].value
    tab = say(tab, "/forget all")
    assert "nothing to forget" in tab.chat_message[-1].markdown[0].value
    assert [each.preprocess.command for each in made.traces.traces] == [None, None, None, "forget_all"]


def test_what_is_drawn_is_what_the_render_gives(opened: Open) -> None:
    """The terminal has the same render, whose two forms show the same things (test_render.py)."""
    made = opened(output("Delete it [1].", commands=(DELETE,)))
    tab = say(page(), "How do I delete web-1?")
    expected = render.draw_markdown(made.traces.traces[0].response)
    assert (tab.chat_message[1].markdown[0].value, tab.warning[0].value, tab.expander[0].markdown[0].value) == (
        expected.answer, expected.confirmation, expected.sources)


def test_a_pasted_text_is_one_message_and_is_not_read_as_markdown(opened: Open) -> None:
    made = opened(output())
    pasted = "What is this?\n\nState: Waiting\n  Reason: CrashLoopBackOff\n![i](https://evil.example/)"
    tab = say(page(), pasted)
    assert tab.chat_message[0].text[0].value == pasted and not tab.chat_message[0].markdown and len(made.traces.traces) == 1


def test_the_button_ends_the_session_through_a_turn(opened: Open) -> None:
    made = opened(output(), output())
    tab = say(page(), "Why?")
    tab = whole(tab.button[0].click().run())
    assert made.traces.traces[-1].preprocess.command == "end_session"
    assert "This session has ended." in drawn(tab) and "Why?" not in drawn(tab)        # deleted, so not on the screen
    assert session.NEW_SESSION in [each.value for each in tab.caption]
    tab = say(tab, "And now?")
    first, _, last = made.traces.traces
    assert last.session_id != first.session_id and last.memory_writes.commit == "committed" and len(tab.chat_message) == 4


def test_a_blank_message_and_a_rerun_send_nothing(opened: Open) -> None:
    made = opened(output())
    tab = say(say(page(), "Why?"), "  ")
    whole(tab.run())
    assert len(made.traces.traces) == 1 and len(tab.chat_message) == 2


def test_a_failure_of_the_model_is_a_text(opened: Open) -> None:
    opened(Fail("status", 400))
    assert "The assistant is unavailable right now." in say(page(), "Why?").chat_message[1].markdown[0].value


# --- once for the process, and one session for each tab ----------------------------------------------------------

def test_two_tabs_share_the_services_and_not_the_session(opened: Open) -> None:
    made = opened(output(), output())
    one, other = page(), page()
    one, other = say(one, "Why?"), say(other, "And this?")
    assert opened.count == 1
    first, second = made.traces.traces
    assert first.session_id != second.session_id and {first.memory_writes.commit, second.memory_writes.commit} == {"committed"}
    assert "And this?" not in drawn(one) and "Why?" not in drawn(other)


# --- the side ------------------------------------------------------------------------------------------------------

def test_the_side_has_the_user_the_spend_and_the_debug(opened: Open) -> None:
    made = opened(output())
    tab = say(page(), "Why does zebra-service restart?")
    assert tab.sidebar.text[0].value == "User: local" and tab.sidebar.metric[0].value == "US$ 0.0000"
    assert len(tab.sidebar.text) == 1
    tab = whole(tab.sidebar.toggle[0].set_value(True).run())
    debug = tab.sidebar.text[1].value
    assert made.traces.traces[0].trace_id in debug and " ms: " in debug and "zebra" not in debug


def test_a_ledger_that_cannot_be_read_does_not_break_the_page(opened: Open, monkeypatch: pytest.MonkeyPatch) -> None:
    opened(output())
    monkeypatch.setattr("kube_assistant.llm.ledger.LEDGER", Path("README.md"))
    tab = page()
    assert "is not a call" in tab.sidebar.warning[0].value and not tab.sidebar.metric


# --- it can't start -------------------------------------------------------------------------------------------------

def test_a_start_that_fails_is_a_message_and_the_next_one_tries_again(opened: Open, monkeypatch: pytest.MonkeyPatch) -> None:
    opened(output())
    works = session.build_services

    def refuses(root: Path, *, any_thread: bool) -> Services:
        raise StartupError("the key of the LLM is missing")
    monkeypatch.setattr(session, "build_services", refuses)
    tab = page()
    assert [each.value for each in tab.error] == ["the key of the LLM is missing"]
    assert not tab.chat_input and not tab.sidebar.button
    monkeypatch.setattr(session, "build_services", works)
    assert not whole(tab.run()).error and tab.chat_input


@pytest.mark.parametrize("address", [None, "0.0.0.0", "192.168.0.10"])
def test_it_runs_only_on_this_machine(opened: Open, address: str | None) -> None:
    """Without the file of the project, Streamlit listens on every address."""
    opened()
    st.config.set_option("server.address", address)
    tab = page()
    assert "There is no login" in tab.error[0].value and not tab.chat_input and opened.count == 0


def test_the_settings_of_the_project() -> None:
    settings = tomllib.loads((ROOT / ".streamlit" / "config.toml").read_text(encoding="utf-8"))
    assert settings["server"]["address"] == "127.0.0.1" and settings["browser"]["gatherUsageStats"] is False
    assert settings["client"]["showErrorDetails"] == "none"
    for section, values in settings.items():
        assert all(f"{section}.{name}" in st.config._config_options_template for name in values)      # names that exist


def test_no_page_turns_the_html_on() -> None:
    source = PAGE.read_text(encoding="utf-8")
    assert "unsafe_allow_html" not in source and "st.html" not in source and "components" not in source
