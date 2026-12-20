"""Source-bound evidence for the font path. License selection stays with the caller."""

import asyncio
import logging
from io import BytesIO
from pathlib import PurePosixPath
from urllib.parse import quote, urljoin, urlsplit

import httpx

from . import utils

logger = logging.getLogger("font")
_MAX_BYTES = 32 * 1024 * 1024
_MAX_FILES = 3
_EXTENSIONS = (".ttf", ".otf", ".ttc")


def _key(s):
    return "".join(c for c in str(s).casefold() if c.isalnum())


def _usable(value):
    # Some fonts store a generator message or a missing-value sentinel in name ID 0.
    text = value.strip().casefold()
    return text not in {"", "none", "null", "unknown", "copyright missing"} and not text.startswith(
        "generated from metafont bitmap by mftrace"
    )


def _original_quote(quote_text, sources):
    """Map a model-selected span back to the source, including damaged characters."""
    if not _usable(quote_text):
        return None
    for text in sources:
        if quote_text in text:
            return quote_text
        # Models may reflow whitespace and omit Unicode replacement characters.
        # Keep original offsets so that the output never guesses a missing letter.
        positions = []
        normalized = []
        for idx, char in enumerate(text):
            if char == "\ufffd" and "\ufffd" not in quote_text:
                continue
            if char.isspace():
                if normalized and normalized[-1] == " ":
                    continue
                char = " "
            positions.append(idx)
            normalized.append(char)
        query = " ".join(quote_text.split())
        start = "".join(normalized).find(query)
        if start >= 0:
            return text[positions[start]:positions[start + len(query) - 1] + 1]
    return None


def source_text(response, sources):
    """Accept only complete sets of quotes traceable to the supplied evidence."""
    if not isinstance(response, str) or not _usable(response):
        return None
    whole = _original_quote(response.strip(), sources)
    if whole or ";" not in response:
        return whole
    parts = [_original_quote(p.strip(), sources) for p in response.split(";") if p.strip()]
    return "; ".join(dict.fromkeys(parts)) if parts and all(parts) else None


async def font_notice(name, *, license_text="", metadata=(), readme="", webpage=""):
    """Use the shared copyright model, including all distinct metadata notices."""
    if not utils.USE_LLM:
        return None
    body = (license_text or "").lstrip("\ufeff").strip()
    # Send the attribution section of a standard OFL file, without its boilerplate.
    # Never choose copyright lines on the basis of their prefix.
    head, marker, _ = body.partition("This Font Software is licensed under the SIL Open Font License")
    if marker and head.strip():
        body = head.strip()
    sources = []
    if body:
        sources.append(("License file", body))
    if readme:
        sources.append(("README", readme))
    if webpage:
        sources.append((f"Font page for {name}. Only explicit notices applying to this font qualify. "
                        "Exclude authorship credits, platform ownership, web publishers and site footers", webpage))
    sources.extend(("Font copyright field", v) for v in dict.fromkeys(metadata) if _usable(v))
    if not sources:
        return None
    content = "\n\n".join(f"[{label}]\n{text}" for label, text in sources)
    notice = await utils.construct_copyright_notice_async(
        "", "", "", "", name, license_content=content, defer_default=True, font_mode=True
    )
    return source_text(notice, [s for _, s in sources])


async def referenced_notice(api, owner, repo, ref, name, directory, readme, candidates):
    """Follow a single explicit README citation within the same directory and ref."""
    cited = []
    for item in candidates:
        filename = item["filename"]
        references = (f"`{filename}`", f"({filename})", f"(./{filename})")
        if item["directory"] == directory and any(r in readme for r in references):
            cited.append(item["path"])
    if len(cited) != 1:
        return None, None
    path = cited[0]
    try:
        text = await api.get_file_content(owner, repo, path, ref)
        notice = await font_notice(name, license_text=text)
    except Exception as exc:
        logger.info("Font attribution file unavailable: %s", type(exc).__name__)
        return None, None
    source = f"https://github.com/{owner}/{repo}/blob/{ref}/{quote(path)}"
    return notice, source if notice else None


def github_fonts(owner, repo, ref, directory, entries):
    """Only files in the exact requested directory and ref are eligible."""
    if not ref:
        return []
    prefix = f"https://raw.githubusercontent.com/{quote(owner, safe='')}/{quote(repo, safe='')}/{quote(ref, safe='')}/"
    files = []
    for entry in entries:
        if entry.get("type", "file") not in {"file", "blob"}:
            continue
        path = entry.get("path") or f"{directory}/{entry.get('name', '')}".lstrip("/")
        if (path.rpartition("/")[0] == directory and path.lower().endswith(_EXTENSIONS)
                and ".." not in path.split("/") and (entry.get("size") or 0) <= _MAX_BYTES):
            files.append(prefix + quote(path))
    return files


def page_fonts(url, soup):
    """Only direct font links on the same HTTPS origin, never an unrelated mirror."""
    origin = urlsplit(url)
    files = []
    for a in soup.find_all("a", href=True):
        try:
            link = urljoin(url, a["href"])
            parsed = urlsplit(link)
        except ValueError:
            continue
        if (parsed.scheme == origin.scheme == "https" and parsed.netloc == origin.netloc
                and parsed.path.lower().endswith(_EXTENSIONS)):
            files.append(link)
    return files


async def _download(url):
    async with httpx.AsyncClient(timeout=15, follow_redirects=False) as client:
        async with client.stream("GET", url, headers={"Accept-Encoding": "identity"}) as response:
            response.raise_for_status()
            if int(response.headers.get("content-length", "0")) > _MAX_BYTES:
                raise ValueError("oversized font")
            buf = bytearray()
            async for chunk in response.aiter_raw():
                if len(buf) + len(chunk) > _MAX_BYTES:
                    raise ValueError("oversized font")
                buf.extend(chunk)
            return bytes(buf)


def _font_fields(data, name):
    """Read just the name table. A collection must match the requested face."""
    from fontTools.ttLib import TTCollection, TTFont

    if data[:4] not in (b"\0\1\0\0", b"OTTO", b"ttcf", b"true"):
        return []
    if data[:4] == b"ttcf":
        if int.from_bytes(data[8:12], "big") > 64:
            return []
        font = TTCollection(BytesIO(data), lazy=True)
        faces = font.fonts
    else:
        font = TTFont(BytesIO(data), lazy=True)
        faces = [font]
    values = []
    try:
        for face in faces:
            table = face["name"]
            families = {_key(n.toUnicode()) for n in table.names if n.nameID in {1, 4, 6, 16}}
            if not _key(name) or _key(name) not in families:
                continue
            records = [n for n in table.names if n.nameID == 0]
            # A legacy Mac encoding can contain a lossy copy of a Unicode notice.
            for record in [n for n in records if n.isUnicode()] or records:
                text = record.toUnicode().strip()
                if _usable(text) and len(text) <= 4096 and "\ufffd" not in text and text not in values:
                    values.append(text)
    finally:
        font.close()
    return values


async def embedded_notice(name, links):
    """Return the literal embedded notice and its source, never a new license."""
    if not links or not isinstance(name, str) or not _key(name):
        return None, None

    def priority(link):
        stem = _key(PurePosixPath(urlsplit(link).path).stem)
        return (_key(name) not in stem, stem != _key(name), "regular" not in stem)

    for url in sorted(dict.fromkeys(links), key=priority)[:_MAX_FILES]:
        try:
            data = await asyncio.wait_for(_download(url), timeout=25)
            fields = await asyncio.to_thread(_font_fields, data, name)
            if fields:
                return "\n".join(fields), url
        except Exception as exc:
            logger.info("Skipping unreadable font evidence: %s", type(exc).__name__)
    return None, None
