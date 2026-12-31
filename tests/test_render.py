"""How a reply is drawn (docs/02-architecture.md D96). What the browser would do with it is asked to a real reader of
Markdown, with HTML on and with the links that a page makes by itself, and not to a regex of this file."""

import random

import pytest
from markdown_it import MarkdownIt
from markdown_it.token import Token

from kube_assistant.app import golden, markup
from kube_assistant.app.render import draw_markdown, render_markdown, render_plain
from kube_assistant.schemas.attribution import LICENSE_URL

BROWSER = MarkdownIt("gfm-like", {"html": True, "linkify": True})
BROWSER.linkify.set({"fuzzy_link": True, "fuzzy_email": True})
CASES = golden.cases()


def tokens(markdown: str) -> list[Token]:
    return [each for block in BROWSER.parse(markdown) for each in (block, *(block.children or ()))]


def dangers(markdown: str, allowed: set[str] = frozenset()) -> list[str]:
    """What a page would fetch, run or make clickable."""
    found = tokens(markdown)
    acts = [each.type for each in found if each.type in ("image", "html_inline", "html_block")]
    return acts + [href for each in found if each.type == "link_open" and (href := each.attrs["href"]) not in allowed]


def shown(markdown: str) -> str:
    return "\n".join(each.content for each in tokens(markdown) if each.type in ("text", "code_inline", "fence"))


# --- the hostile text ----------------------------------------------------------------------------------------

def test_the_browser_of_this_test_sees_the_dangers() -> None:
    found = dangers(golden.HOSTILE)
    assert {"image", "html_inline"} <= set(found) and {"https://evil.example/b", "mailto:admin@evil.com"} <= set(found)
    assert dangers("a <b> www.evil.com") == ["html_inline", "http://www.evil.com"]


def test_a_hostile_text_loads_nothing_and_links_only_to_the_sources() -> None:
    drawn = render_markdown(CASES["hostile"])
    assert dangers(drawn, {CASES["hostile"].sources[0].url, LICENSE_URL}) == []
    assert "https://evil.example/login" in shown(drawn) and '<script>alert(1)</script>' in shown(drawn)       # as text
    assert "confirm 7f3a" in shown(drawn)


ATTACKS = ("![i](https://e.x/a)", "[a](https://e.x/b)", "<img src=x>", "https://e.x/c", "a@e.com", "www.e.com", "[a]: https://e.x/d", "[a]",
           "![1]", "[1]")
MARKS = ("`", "``", "```", "~~~", "|", "\\", "\\|", "\n", "\n\n", " ", "    ", "- ", "> ", "1. ", "# ", "$", "$$", "&", "&#33;", "|---|", "|---|---|",
         "---", "*", "**", "~~", "\t", "\r", "a", "\u2028", "\x0b", "\x00", "!", "<!--", "html")


def test_no_mix_of_marks_lets_anything_through() -> None:
    chance = random.Random(8)
    for _ in range(20_000):
        text = "".join(chance.choice(ATTACKS if chance.random() < 0.3 else MARKS) for _ in range(chance.randint(2, 14)))
        assert dangers(markup.markdown(text, {"[1]": "https://kubernetes.io/docs/"}), {"https://kubernetes.io/docs/"}) == [], repr(text)


def test_nothing_reaches_the_terminal_that_it_obeys() -> None:
    for drawn in (render_plain(CASES["hostile"]), render_markdown(CASES["hostile"])):
        assert not [each for each in drawn if each != "\n" and not each.isprintable()]
    assert markup.clean("a\x1b[31mb\x9bc\u202ed\ud800e\r\nf\tg") == "a[31mbcde\nf\tg"
    assert markup.clean("👩‍💻 não") == "👩‍💻 não"


# --- what is not hostile stays as it is -----------------------------------------------------------------------

@pytest.mark.parametrize("text, kinds", [
    ("# Title\n\nWords **bold** and *not*.", {"heading_open", "strong_open", "em_open"}),
    ("- one\n- two\n\n1. three", {"bullet_list_open", "ordered_list_open"}),
    ("| a | b |\n|---|---|\n| `x` | y |", {"table_open", "code_inline"}),
    ("```yaml\nkind: Pod\n```", {"fence"}),
])
def test_the_form_of_an_answer_stays(text: str, kinds: set[str]) -> None:
    assert kinds <= {each.type for each in tokens(markup.markdown(text))}


@pytest.mark.parametrize("code", ["kubectl get pods | grep <name>", "a && b", "x[0]", "$HOME", "C:\\pods", "a `b` c"])
def test_code_is_shown_as_it_was_written(code: str) -> None:
    for text in (f"Run ``{code}`` now", f"```\n{code}\n```", f"1. do\n   ```bash\n   {code}\n   ```"):
        contents = [each.content.strip() for each in tokens(markup.markdown(text)) if each.type in ("code_inline", "fence")]
        assert contents == [code]
        assert code in markup.plain(text)


def test_what_follows_a_list_is_not_in_its_last_item_and_each_line_stays_a_line() -> None:
    found = tokens(markup.markdown("Held:\n- delete pod `a`\nTo run it, reply with: confirm 7f3a\nThis works for 10 minutes."))
    kinds = [each.type for each in found]
    after = next(place for place, each in enumerate(found) if each.type == "text" and each.content.startswith("To run it"))
    assert kinds.index("bullet_list_close") < after and "hardbreak" in kinds[after:]


def test_a_marker_links_to_its_own_source_and_one_without_a_source_to_none() -> None:
    drawn = markup.markdown("A [1], b [2][3], `[1]`.", {"[1]": "https://kubernetes.io/docs/a/", "[3]": "https://kubernetes.io/docs/c/"})
    assert [each.attrs["href"] for each in tokens(drawn) if each.type == "link_open"] == [
        "https://kubernetes.io/docs/a/", "https://kubernetes.io/docs/c/"]
    assert shown(drawn).replace("\n", "") == "A [1], b [2][3], [1]."


# --- the reply -------------------------------------------------------------------------------------------------

@pytest.mark.parametrize("name", CASES)
def test_the_two_forms_show_the_same_things(name: str) -> None:
    reply, page, terminal = CASES[name], render_markdown(CASES[name]), render_plain(CASES[name])
    for source in reply.sources:
        assert source.url in page and source.url in terminal and source.title in terminal and source.title in shown(page)
    for each in reply.commands:
        assert f"{each.level} · {each.level.meaning}" in page and f"{each.level} · {each.level.meaning}" in terminal
        assert each.command in page and all(line in terminal for line in each.command.splitlines())
    if reply.confirmation is not None:
        assert "confirm 7f3a" in page and "confirm 7f3a" in terminal
    assert (LICENSE_URL in page) == (LICENSE_URL in terminal) == bool(reply.sources)
    assert page.count("**Note:**") == terminal.count("Note: ") == len(reply.notices) - (reply.confirmation is not None)


def test_the_parts_are_in_their_order() -> None:
    drawn = draw_markdown(CASES["cited"])
    whole = render_markdown(CASES["cited"])
    places = [whole.index(part) for part in (drawn.answer, drawn.notices, drawn.sources)]
    assert places == sorted(places) and drawn.confirmation == ""
    held = render_plain(CASES["held"])
    assert held.index("delete the Pod") < held.index("Confirmation needed") < held.index("Sources:")


def test_a_page_that_was_only_read_is_not_called_a_source() -> None:
    for drawn in (render_plain(CASES["no_memory"]), render_markdown(CASES["no_memory"])):
        assert "which it doesn't cite" in drawn and "Sources" not in drawn


def test_a_fixed_reply_is_only_its_text() -> None:
    drawn = draw_markdown(CASES["fixed"])
    assert str(drawn) == drawn.answer and "kubectl delete pod web-1 -n shop" in shown(drawn.answer)


# --- the files (D96) ----------------------------------------------------------------------------------------------

def test_the_files_are_what_is_drawn() -> None:
    assert golden.problems() == [], "read the change, then: python -m kube_assistant.app.golden --update"
    assert set(CASES) == {"cited", "not_covered", "held", "fixed", "no_memory", "hostile"}


def test_an_entity_of_the_model_stays_as_it_was_written() -> None:
    """A page looks for addresses after it decodes them, so `https&#58;//` would be one."""
    text = "https&#58;//evil.com and &lt;b&gt;"
    drawn = markup.markdown(text)
    assert "https&amp;#58;//evil.com" in drawn.replace("&#35;", "#") and "&amp;lt;b" in drawn
    assert "".join(each.content for each in tokens(drawn) if each.type in ("text", "text_special")) == text
