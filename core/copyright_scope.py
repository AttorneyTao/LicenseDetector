"""Software copyright attribution. No license, routing, or network decisions here."""

import json
import os
from dataclasses import dataclass


def enabled() -> bool:
    return os.getenv("COPYRIGHT_SCOPE_ANALYSIS_ENABLED", "false").lower() == "true"


def default_notice(name: str) -> str:
    return f"Copyright {name} Original author and authors"


@dataclass(frozen=True)
class Notices:
    project: tuple[str, ...] = ()
    additional: tuple[str, ...] = ()

    def restrict_bundled_file(self, license_text: str) -> "Notices":
        # A separate project README can still supply project evidence.
        limited = tuple(s for s in self.project if s in license_text)
        return Notices(tuple(s for s in self.project if s not in license_text), limited + self.additional)

    def render(self, fallback: str) -> str:
        # A third-party notice never satisfies the project fallback.
        first = self.project or (fallback,)
        return "; ".join(dict.fromkeys((*first, *self.additional)))


def parse(response: str, content: str) -> Notices | None:
    """Only accept verbatim evidence. Never guess ownership from a string prefix."""
    if not isinstance(response, str) or not isinstance(content, str):
        return None
    text = response.strip()
    if text.startswith(("```json\n", "```\n")) and text.endswith("```"):
        text = text.partition("\n")[2][:-3]
    try:
        data = json.loads(text)
    except (ValueError, RecursionError):
        return None
    if not isinstance(data, dict) or data.keys() != {"project", "additional"}:
        return None
    groups = []
    for key in ("project", "additional"):
        items = data[key]
        if not isinstance(items, list):
            return None
        if any(not isinstance(s, str) or not s.strip() or s.strip() not in content for s in items):
            return None
        groups.append(tuple(dict.fromkeys(s.strip() for s in items)))
    return Notices(*groups)


def cache_value(response: str, context) -> str | None:
    notices = parse(response, context.get("content", ""))
    if notices is None or not (notices.project or notices.additional):
        return None
    return json.dumps([sorted(notices.project), sorted(notices.additional)], ensure_ascii=False)


def bundled_path(path: str) -> bool:
    """Use the existing third-party directory vocabulary relative to the target."""
    from .config import THIRD_PARTY_KEYWORDS

    directories = path.casefold().split("/")[:-1]
    return bool(set(directories).intersection((*THIRD_PARTY_KEYWORDS, "bundled", "vendored")))


def usable_github_notice(notice: str | None) -> bool:
    if not notice:
        return False
    # A scoped default followed by real disclosures must survive registry handoff.
    # Retrying the README here would discard those disclosures and add a model call.
    if enabled():
        return not notice.casefold().endswith(" original author and authors")
    return "original author and authors" not in notice


def readme_context(readme: str | None, license_text: str) -> str | None:
    """Bound only extra README evidence already fetched for the same component."""
    if not readme or readme.strip() in license_text:
        return None
    # Keep complete paragraphs with their preceding context. These markers limit
    # supplemental input only. The model still extracts and attributes notices.
    remaining = 640
    sections = []
    previous = ""
    for paragraph in readme.replace("\r\n", "\n").split("\n\n"):
        if remaining <= 0:
            break
        if any(hint in paragraph.casefold() for hint in ("copyright", "©", "(c)", "版权所有")):
            if paragraph not in sections and paragraph.strip() not in license_text and len(paragraph) <= remaining:
                if (previous and previous not in sections and previous not in license_text
                        and len(previous) + len(paragraph) + 2 <= remaining):
                    sections.append(previous)
                    remaining -= len(previous) + 2
                sections.append(paragraph)
                remaining -= len(paragraph) + 2
        previous = paragraph
    return "\n\n".join(sections) or None
