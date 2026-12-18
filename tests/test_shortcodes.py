"""Hugo shortcode scanner (ingestion). Forms taken from the 13 pages (docs/05-ingestion-notes.md §1)."""

import pytest

from kube_assistant.ingestion.shortcodes import Shortcode, ShortcodeSyntaxError, find_shortcodes


def _only(text: str) -> Shortcode:
    found = find_shortcodes(text)
    assert len(found) == 1, found
    return found[0]


def test_named_arguments_in_angle_form() -> None:
    shortcode = _only('If a {{< glossary_tooltip text="Pods" term_id="pod" >}} dies')
    assert shortcode.name == "glossary_tooltip"
    assert shortcode.delimiter == "<"
    assert shortcode.named == {"text": "Pods", "term_id": "pod"}
    assert shortcode.positional == ()
    assert not shortcode.closing


def test_percent_form() -> None:
    shortcode = _only('{{% code_sample file="pods/probe/exec-liveness.yaml" %}}')
    assert shortcode.delimiter == "%"
    assert shortcode.named == {"file": "pods/probe/exec-liveness.yaml"}


def test_positional_arguments_quoted_and_bare() -> None:
    assert _only('{{< include "task-tutorial-prereqs.md" >}}').positional == ("task-tutorial-prereqs.md",)
    assert _only("In Kubernetes {{< skew currentVersion >}}, the").positional == ("currentVersion",)
    assert _only('## {{% heading "whatsnext" %}}').positional == ("whatsnext",)


def test_raw_string_argument() -> None:
    assert _only("{{< param `version` >}}").positional == ("version",)


def test_value_with_spaces_and_markdown_links() -> None:
    shortcode = _only(
        '{{< figure src="/images/docs/pod.svg" title="Figure 1." '
        'caption="A Pod with a [sidecar](/docs/x/) and a web server." >}}'
    )
    assert shortcode.named["caption"] == "A Pod with a [sidecar](/docs/x/) and a web server."


def test_opening_and_closing_tags() -> None:
    found = find_shortcodes("{{< note >}}\nText.\n{{< /note >}}")
    assert [(s.name, s.closing) for s in found] == [("note", False), ("note", True)]


def test_written_across_lines() -> None:
    shortcode = _only('{{< feature-state\nfeature_gate_name="ReduceDefaultCrashLoopBackOffDecay" >}}')
    assert shortcode.named == {"feature_gate_name": "ReduceDefaultCrashLoopBackOffDecay"}
    assert shortcode.line == 1


def test_line_numbers_are_one_based() -> None:
    found = find_shortcodes('a\nb {{< note >}}\n\n{{% tab name="AWS" %}}')
    assert [s.line for s in found] == [2, 4]


def test_several_on_one_line() -> None:
    found = find_shortcodes('{{< include "task-tutorial-prereqs.md" >}} {{< version-check >}}')
    assert [s.name for s in found] == ["include", "version-check"]


def test_escaped_shortcodes_are_literal_text() -> None:
    # `{{</* x */>}}` is how Hugo docs show a shortcode without running it.
    assert find_shortcodes('Write {{</* note */>}} to add a note. {{%/* tab */%}}') == []


def test_shortcodes_inside_code_fences_still_count() -> None:
    # Hugo expands shortcodes everywhere, fenced code included.
    assert _only('```yaml\nimage: {{< param "version" >}}\n```').name == "param"


def test_go_template_braces_are_not_shortcodes() -> None:
    assert find_shortcodes("kubectl get pods -o go-template='{{.metadata.name}}'") == []


@pytest.mark.parametrize(
    "text",
    [
        "{{< note ",                          # never closed
        '{{< note text="unclosed >}}',        # unbalanced quote
        "{{< >}}",                            # no name
        "{{< note %}}",                       # mismatched delimiters
    ],
)
def test_malformed_shortcodes_fail_loudly(text: str) -> None:
    with pytest.raises(ShortcodeSyntaxError):
        find_shortcodes(text)
