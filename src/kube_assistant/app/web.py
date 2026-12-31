"""The chat in the browser (docs/02-architecture.md D98).

    streamlit run src/kube_assistant/app/web.py         from the folder of the project, for its .streamlit/config.toml

Streamlit runs all of this file again at each click and each message, in a thread of that tab. So what is expensive is made
once for the process (``cache_resource``), and what is of the tab is in ``session_state``. What is on the screen is only for
the eyes: the model reads the memory, which ``run_turn`` loads.
"""

from __future__ import annotations

from dataclasses import dataclass
from pathlib import Path

import streamlit as st

from kube_assistant.app import markup
from kube_assistant.app.render import Drawing, draw_markdown, render_debug
from kube_assistant.app.session import (
    END_SESSION,
    HELP,
    NEW_SESSION,
    AppSession,
    Shared,
    going_on,
    load,
    open_session,
    send,
)
from kube_assistant.llm import project_spend
from kube_assistant.schemas.attribution import ATTRIBUTION, LICENSE_URL
from kube_assistant.startup_error import StartupError

ROOT = Path(__file__).resolve().parents[3]
USER = "local"                              # there is no login (K51)
ADDRESS = "127.0.0.1"


@dataclass(frozen=True)
class Shown:
    """A turn, as it is on the screen."""

    message: str
    reply: Drawing
    debug: str
    note: str                               # after the reply; empty: nothing


@st.cache_resource(show_spinner="Opening the index and the model of the search...")
def shared() -> Shared:
    """Once for the process, for all the tabs. An error isn't kept: the next reload tries again."""
    return load(ROOT)


def main() -> None:
    st.set_page_config(page_title="kube-assistant", page_icon="☸️")
    st.title("kube-assistant")
    st.caption(HELP)
    app = _session()
    message = _sidebar()
    typed = st.chat_input("Ask, or paste a log or the output of a command")
    for each in st.session_state.shown:
        _draw(each)
    st.caption(f"{ATTRIBUTION} ({markup.link('license', LICENSE_URL)})")
    if message := message or (typed or "").strip():
        _turn(app, message)
        st.rerun()                          # everything is drawn in one place, above


def _session() -> AppSession:
    """The one of this tab. What can't start says why, and nothing else is drawn."""
    if st.get_option("server.address") != ADDRESS:
        _stop(f"There is no login, so this page only runs on {ADDRESS}. Start it from the folder of the project, which has "
              ".streamlit/config.toml, and with no other address.")
    if "app" not in st.session_state:
        try:
            st.session_state.app = open_session(shared(), USER)
        except StartupError as error:
            _stop(str(error))
        st.session_state.shown = []
    return st.session_state.app


def _stop(problem: str) -> None:
    st.error(markup.markdown(problem))
    st.stop()


def _sidebar() -> str:
    """What its button sends, or nothing."""
    with st.sidebar:
        st.text(f"User: {USER}")
        ended = st.button("New session", help="Ends this one, and deletes its conversation. Your profile and incidents stay.")
        try:
            st.metric("Spent by the project", f"US$ {project_spend(ROOT).cost_usd:.4f}")
        except StartupError as error:
            st.warning(markup.markdown(str(error)))
        if st.toggle("Debug") and st.session_state.shown:
            st.text(st.session_state.shown[-1].debug)
    return END_SESSION if ended else ""


def _turn(app: AppSession, message: str) -> None:
    with st.chat_message("user"):
        st.text(message)
    with st.spinner("Reading the documentation..."):
        result = send(app, message)
        after = going_on(app)
    over = after is not app
    turn = Shown(message, draw_markdown(result.reply), render_debug(result.trace), NEW_SESSION if over else "")
    # The conversation of a session that is over was deleted, so it leaves the screen too.
    st.session_state.shown = [turn] if over else [*st.session_state.shown, turn]
    st.session_state.app = after


def _draw(turn: Shown) -> None:
    with st.chat_message("user"):
        st.text(turn.message)               # as it was typed: what is pasted has no form to draw
    with st.chat_message("assistant"):
        st.markdown(turn.reply.answer)
        if turn.reply.confirmation:
            st.warning(turn.reply.confirmation)
        if turn.reply.notices:
            st.info(turn.reply.notices)
        if turn.reply.sources:
            with st.expander("Documentation"):
                st.markdown(turn.reply.sources)
    if turn.note:
        st.caption(turn.note)


main()
