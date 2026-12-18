# Ingestion fixtures

Small Markdown files written for the parser tests (`tests/test_parser.py`), **not** copies of the
real pages. Each page exercises one thing. `site/` mirrors the paths of `kubernetes/website` and
holds only what the shortcodes of these pages read: site parameters, i18n strings, an include,
glossary terms, feature gates and one API reference page.
