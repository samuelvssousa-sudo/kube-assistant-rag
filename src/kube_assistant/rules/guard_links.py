"""What the output guard counts as a link (D29), and whether a command's address has a source.

* **An address with a scheme** (`https://…`) is a link wherever it is written, code included.
* **Without a scheme**, only the documentation's own hosts count (`kubernetes.io/docs/…`), and only
  in prose: `app.kubernetes.io/name` is a label key and `registry.k8s.io/pause:3.9` an image.
* **Local and in-cluster addresses are not sources** and stay: loopback and private IPs, `localhost`,
  a host without a dot (a Service name) and the cluster's own suffixes (`.svc`, `.cluster.local`).
"""

from __future__ import annotations

import ipaddress
import re
from collections.abc import Iterable, Iterator
from dataclasses import dataclass
from urllib.parse import urlsplit

_URL_CHARS = r"[^\s<>\"'`()\[\]{}|\\^]"
_WITH_SCHEME = re.compile(rf"(?i)\b(?:https?|ftp)://{_URL_CHARS}+")
DOCUMENTATION_HOSTS = ("kubernetes.io", "k8s.io")
_WITHOUT_SCHEME = re.compile(
    rf"(?i)(?<![\w.@/:-])(?:www\.)?(?:{'|'.join(map(re.escape, DOCUMENTATION_HOSTS))})/{_URL_CHARS}*"
)
_TRAILING = ".,;:!?*_~"
_LOCAL_SUFFIXES = (".localhost", ".local", ".svc", ".cluster.local", ".internal")


@dataclass(frozen=True)
class Link:
    start: int
    end: int
    url: str


def find_links(text: str, start: int = 0, end: int | None = None, *, bare: bool = True) -> Iterator[Link]:
    """Public addresses in ``text[start:end]``, in order. ``bare``: also the scheme-less form."""
    end = len(text) if end is None else end
    found = [match.span() for match in _WITH_SCHEME.finditer(text, start, end)] if "://" in text else []
    if bare and any(host in text.lower() for host in DOCUMENTATION_HOSTS):
        found += [match.span() for match in _WITHOUT_SCHEME.finditer(text, start, end)]
    for link_start, link_end in sorted(found):
        while link_end > link_start and text[link_end - 1] in _TRAILING:
            link_end -= 1                                   # the sentence's punctuation, not the address
        url = text[link_start:link_end]
        if is_public(url):
            yield Link(link_start, link_end, url)


def is_public(url: str) -> bool:
    host = urlsplit(url if "://" in url else f"//{url}").hostname
    if not host or "." not in host or host == "localhost" or host.endswith(_LOCAL_SUFFIXES):
        return False
    try:
        address = ipaddress.ip_address(host)
    except ValueError:
        return True
    return not (address.is_private or address.is_loopback or address.is_link_local or address.is_unspecified)


def markdown_link(text: str, link: Link) -> tuple[int, int, str] | None:
    """`[words](url)` around a link: its span and its words, which stay in the text."""
    if text[link.start - 2:link.start] != "](" or text[link.end:link.end + 1] != ")":
        return None
    opening = text.rfind("[", text.rfind("\n", 0, link.start) + 1, link.start - 2)
    if opening < 0:
        return None
    return opening, link.end + 1, text[opening + 1:link.start - 2]


def unsourced(command: str, sources: Iterable[str]) -> list[str]:
    """The public addresses of a command that no retrieved chunk has, word for word."""
    texts = tuple(sources)
    return [link.url for link in find_links(command) if not any(link.url in text for text in texts)]
