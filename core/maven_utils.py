"""
Utilities for parsing and analysing Maven artefact URLs.

This module exposes helpers to extract the so-called GAV triplet
(groupId, artifactId and version) from Maven Central, mvnrepository.com,
Nexus/Artifactory and configured private-repository URLs.  License metadata
is read from the POM in the originating repository first, with Maven Central
used as a secondary source where appropriate.

The primary entry point is the :func:`analyze_maven_repository_url`
function which takes a single URL and returns a mapping containing
the extracted GAV together with license metadata.

Examples
========

>>> analyze_maven_repository_url(
...     "https://mvnrepository.com/artifact/org.slf4j/slf4j-reload4j/1.7.36"
... )
{'group_id': 'org.slf4j', 'artifact_id': 'slf4j-reload4j', 'version': '1.7.36',
 'license': 'Apache License 2.0', 'license_url': 'https://www.apache.org/licenses/LICENSE-2.0.txt',
 'copyright': 'Copyright 1999‑2024 The Apache Software Foundation'}

The above example illustrates the shape of the returned dictionary.  The
exact values depend on the artefact in question and the availability of
metadata on Maven Central.  When no licence can be found the
``license`` field will be set to ``None``.

Note
====

Network access is required to resolve metadata from Maven Central or
mvnrepository.com.  If network calls fail this module will still
attempt to extract as much information as possible from the URL
itself.
"""

from __future__ import annotations

import os
import asyncio
import re
import xml.etree.ElementTree as ET
from dataclasses import dataclass
from typing import Optional, Dict, Tuple, List, Any
from urllib.parse import urlparse, unquote
import logging

from . import copyright_scope

# requests is a commonly available third party HTTP client.  It
# provides better ergonomics than urllib.request and is used
# throughout this module for simplicity.  If requests is not
# available the code will fall back to urllib as a last resort.
try:
    import requests  # type: ignore
    _HAS_REQUESTS = True
except ImportError:
    requests = None  # type: ignore
    _HAS_REQUESTS = False

# Import urllib for fallback
try:
    import urllib.request
    import urllib.error
except ImportError:
    urllib = None  # type: ignore


class MavenURLParseError(ValueError):
    """Raised when a URL cannot be interpreted as a Maven artifact URL."""


@dataclass
class GAV:
    """Simple container for Maven groupId/artifactId/version triplets."""

    group_id: str
    artifact_id: str
    version: Optional[str] = None

    def as_path(self) -> str:
        """Return a Maven Central path representation of the group and artifact.

        Example
        -------
        >>> GAV('org.slf4j', 'slf4j-api', '1.7.36').as_path()
        'org/slf4j/slf4j-api/1.7.36'
        """
        if self.version:
            return f"{self.group_id.replace('.', '/')}/{self.artifact_id}/{self.version}"
        return f"{self.group_id.replace('.', '/')}/{self.artifact_id}"


@dataclass
class MavenRepositoryLocation:
    """Parsed Maven coordinates together with the repository that hosts them."""

    gav: GAV
    repository_base_url: str
    pom_url: str


_DEFAULT_MAVEN_CENTRAL_BASE = "https://repo1.maven.org/maven2"
_GOOGLE_MAVEN_BASE = "https://dl.google.com/dl/android/maven2"
_MAVEN_FILE_SUFFIXES = {
    ".pom", ".jar", ".war", ".ear", ".zip", ".aar", ".module",
    ".xml", ".sha1", ".sha256", ".sha512", ".md5", ".asc",
}


def _configured_maven_repository_bases() -> List[str]:
    """Return optional private repository roots configured by the operator.

    ``MAVEN_REPOSITORY_BASE_URLS`` accepts comma/newline separated URLs, for
    example ``https://repo.example.com/repository/releases``.  The URL itself
    stays in the result so POM requests use the same private repository rather
    than being silently redirected to Maven Central.
    """

    raw = os.getenv("MAVEN_REPOSITORY_BASE_URLS", "")
    return [item.strip().rstrip("/") for item in re.split(r"[,\n]", raw) if item.strip()]


def _looks_like_maven_artifact_file(segment: str) -> bool:
    lower = segment.lower()
    return any(lower.endswith(suffix) for suffix in _MAVEN_FILE_SUFFIXES)


def _join_repository_url(base_url: str, relative_path: str) -> str:
    return f"{base_url.rstrip('/')}/{relative_path.lstrip('/')}"


def is_maven_artifact_page_host(netloc: str) -> bool:
    """Return whether *netloc* hosts a Maven artifact page site.

    mvnrepository.com 与 central.sonatype.com（Maven Central 官方前端）
    共用 ``/artifact/<group>/<artifact>[/<version>]`` 路径语法；两者都是
    展示页而非仓库源站，实际 POM 来源按组件坐标选择。
    """
    host = (netloc or "").lower()
    return "mvnrepository.com" in host or "central.sonatype.com" in host


def parse_maven_repository_location(
    url: str,
    version: Optional[str] = None,
) -> MavenRepositoryLocation:
    """Parse Maven Central, Nexus/Artifactory and configured private URLs.

    Supported direct repository forms end in ``group/path/artifact/version``
    (optionally followed by a POM/JAR filename).  Repository roots are detected
    from Maven Central's ``/maven2/`` marker, common Nexus/Artifactory
    ``/repository/<repo>/`` layouts, Tencent's
    ``/repository/maven/<repo>/`` layout, or an explicitly configured root.
    Artifact page sites (mvnrepository.com, central.sonatype.com) are parsed
    from their ``/artifact/<group>/<artifact>[/<version>]`` pages and resolved
    against Google Maven for AndroidX, or Maven Central for other groups.
    """

    if not isinstance(url, str) or not url.strip():
        raise MavenURLParseError("Maven URL is empty")

    # Empty Excel cells arrive as NaN; they must not override the URL version.
    from core.utils import is_blank_value
    from pandas import NA
    version = None if version is NA or is_blank_value(version) else str(version).strip()
    url = url.strip()
    parsed = urlparse(url)
    if parsed.scheme not in {"http", "https"} or not parsed.netloc:
        raise MavenURLParseError(f"Unsupported Maven URL: {url}")

    if is_maven_artifact_page_host(parsed.netloc):
        gav = parse_mvnrepository_url(url)
        resolved_version = version or gav.version
        gav = GAV(gav.group_id, gav.artifact_id, resolved_version)
        base = _GOOGLE_MAVEN_BASE if gav.group_id.startswith("androidx.") else _DEFAULT_MAVEN_CENTRAL_BASE
        if not resolved_version:
            pom_url = ""
        else:
            pom_url = _join_repository_url(
                base,
                f"{gav.as_path()}/{gav.artifact_id}-{resolved_version}.pom",
            )
        return MavenRepositoryLocation(gav, base, pom_url)

    path = unquote(parsed.path).strip("/")
    parts = [part for part in path.split("/") if part]
    if not parts:
        raise MavenURLParseError(f"Missing Maven path: {url}")

    configured_base: Optional[str] = None
    group_start: Optional[int] = None
    normalized_url = f"{parsed.scheme}://{parsed.netloc}/{path}".rstrip("/")
    for base in sorted(_configured_maven_repository_bases(), key=len, reverse=True):
        if normalized_url == base or normalized_url.startswith(base + "/"):
            base_path_parts = [p for p in unquote(urlparse(base).path).strip("/").split("/") if p]
            configured_base = base
            group_start = len(base_path_parts)
            break

    if group_start is None:
        if parsed.hostname == "maven.google.com":
            group_start = 0
        elif "maven2" in parts:
            marker = parts.index("maven2")
            group_start = marker + 1
        else:
            # Tencent layout: /repository/maven/<repository-name>/<GAV path>
            marker = next(
                (i for i in range(len(parts) - 2)
                 if parts[i] == "repository" and parts[i + 1] == "maven"),
                None,
            )
            if marker is not None:
                group_start = marker + 3
            elif "repository" in parts:
                # Common Nexus/Artifactory layout: /repository/<repo>/<GAV path>
                marker = parts.index("repository")
                if marker + 2 < len(parts):
                    group_start = marker + 2

    if group_start is None:
        raise MavenURLParseError(f"Cannot determine Maven repository root: {url}")

    is_file_url = _looks_like_maven_artifact_file(parts[-1])
    version_index = len(parts) - (2 if is_file_url else 1)
    if version:
        matching_indexes = [i for i, part in enumerate(parts) if part == version]
        if matching_indexes:
            version_index = matching_indexes[-1]

    artifact_index = version_index - 1
    if artifact_index <= group_start:
        raise MavenURLParseError(f"Incomplete Maven GAV path: {url}")

    resolved_version = version or parts[version_index]
    artifact_id = parts[artifact_index]
    group_parts = parts[group_start:artifact_index]
    if not group_parts or not artifact_id or not resolved_version:
        raise MavenURLParseError(f"Incomplete Maven coordinates: {url}")

    if configured_base:
        repository_base_url = configured_base
    else:
        base_path = "/".join(parts[:group_start])
        repository_base_url = f"{parsed.scheme}://{parsed.netloc}"
        if base_path:
            repository_base_url += f"/{base_path}"

    gav = GAV(".".join(group_parts), artifact_id, resolved_version)
    if (is_file_url and parts[-1].lower().endswith(".pom")
            and resolved_version == parts[version_index]):
        pom_url = url.split("?", 1)[0].split("#", 1)[0]
    else:
        pom_url = _join_repository_url(
            repository_base_url,
            f"{gav.as_path()}/{artifact_id}-{resolved_version}.pom",
        )
    return MavenRepositoryLocation(gav, repository_base_url, pom_url)


def _maven_repository_bases(location: MavenRepositoryLocation) -> List[str]:
    """Keep the input repository first, then the applicable public sources."""
    bases = [location.repository_base_url]
    if location.gav.group_id.startswith("androidx."):
        bases.append(_GOOGLE_MAVEN_BASE)
    bases.append(_DEFAULT_MAVEN_CENTRAL_BASE)
    return list(dict.fromkeys(bases))


def is_maven_repository_url(url: str, version: Optional[str] = None) -> bool:
    """Return whether *url* is a supported Maven repository artifact URL."""

    try:
        parse_maven_repository_location(url, version)
        return True
    except (MavenURLParseError, TypeError, ValueError):
        return False


def _convert_maven_central_url_to_mvnrepository_format(url: str) -> Optional[str]:
    """将Maven Central URL转换为mvnrepository.com URL格式。
    
    支持的输入格式:
    - https://repo1.maven.org/maven2/group/path/artifact/version/artifact-version.jar
    - repo1.maven.org/maven2/group/path/artifact/version/artifact-version.jar
    
    转换为:
    - https://mvnrepository.com/artifact/group.path/artifact/version
    
    Parameters
    ----------
    url: str
        Maven Central URL
        
    Returns
    -------
    str or None
        转换后的mvnrepository.com URL，如果无法转换则返回None
    """
    logger = logging.getLogger("maven_utils.convert_url")
    logger.debug(f"Converting Maven Central URL: {url}")
    
    # 确保URL以https://开头，如果不是则添加
    if not url.startswith("http"):
        url = "https://" + url
    
    # 解析URL
    parsed = urlparse(url)
    
    # 检查是否是Maven Central URL
    if not parsed.netloc or "repo1.maven.org" not in parsed.netloc:
        logger.debug(f"URL is not a Maven Central URL: {url}")
        return None
    
    # 解析路径
    path = parsed.path.strip("/")
    if not path.startswith("maven2/"):
        logger.debug(f"URL path does not start with maven2/: {url}")
        return None
    
    # 移除maven2/前缀
    path = path[len("maven2/"):]
    parts = path.split("/")
    
    # 至少需要group路径、artifact、version
    if len(parts) < 3:
        logger.debug(f"URL path does not have enough components: {url}")
        return None
    
    # 提取version（最后一个部分）
    version = parts[-2]  # 倒数第二个是版本号
    artifact = parts[-3]  # 倒数第三个是artifactId
    
    # 提取groupId（前面的所有部分用点连接）
    group_parts = parts[:-3]  # 除了最后三个部分（artifact, version, filename）
    if not group_parts:
        logger.debug(f"Could not extract group from URL: {url}")
        return None
    
    group_id = ".".join(group_parts)
    
    # 构造mvnrepository.com URL
    mvn_url = f"https://mvnrepository.com/artifact/{group_id}/{artifact}/{version}"
    logger.debug(f"Converted to mvnrepository URL: {mvn_url}")
    
    return mvn_url


async def build_versioned_maven_license_url(
    url: str,
    version: Optional[str] = None,
    analysis: Optional[Dict[str, Any]] = None,
) -> Optional[str]:
    """校验 Maven 版本并构造统一的 mvnrepository.com 组件链接。

    复用本轮已核实的 POM；否则从支持的源站获取并校验具体 POM 的坐标。
    mvnrepository.com 本身有 Cloudflare 反爬，不直接对其发请求。

    Parameters
    ----------
    url: str
        输入的 Maven URL（Maven Central、mvnrepository、central.sonatype.com、
        Nexus/Artifactory 或已配置私服）。
    version: str, optional
        期望的版本号；缺省时使用 URL 中携带的版本号。

    Returns
    -------
    str or None
        校验通过的带版本链接；解析失败、无版本号或该版本在所用仓库
        不存在时返回 None。
    """
    logger = logging.getLogger("maven_utils.versioned_url")
    try:
        location = parse_maven_repository_location(url, version)
        gav = location.gav
    except Exception as exc:
        logger.debug(f"Cannot parse Maven URL {url}: {exc}")
        return None

    resolved_version = gav.version
    if not resolved_version and analysis and analysis.get("version_verified"):
        resolved_version = analysis.get("version")
    if not resolved_version:
        return None
    gav = GAV(gav.group_id, gav.artifact_id, resolved_version)
    same_coordinates = bool(
        analysis and (analysis.get("group_id"), analysis.get("artifact_id"), analysis.get("version"))
        == (gav.group_id, gav.artifact_id, gav.version)
    )
    confirmed = same_coordinates and analysis.get("version_verified") is True
    already_checked = same_coordinates and analysis.get("version_verified") is False
    if not confirmed and not already_checked:
        for base in _maven_repository_bases(location):
            pom_url = location.pom_url if base == location.repository_base_url else None
            evidence = await asyncio.to_thread(_fetch_verified_pom, gav, base, pom_url)
            if evidence:
                confirmed = True
                break
    if not confirmed:
        logger.info(f"Could not verify Maven version {resolved_version} for {gav.group_id}:{gav.artifact_id}")
        return None

    return f"https://mvnrepository.com/artifact/{gav.group_id}/{gav.artifact_id}/{resolved_version}"


def _http_get(url: str) -> Tuple[Optional[str], Optional[int]]:
    """Best effort helper to perform a GET request and return the text body and status.

    This function will attempt to use the :mod:`requests` library if
    available.  If ``requests`` is not installed it will fall back to
    Python's built‑in urllib.  Both approaches return a tuple of
    ``(text, status_code)``.  If the request fails, ``(None, None)`` is
    returned.
    """
    logger = logging.getLogger("maven_utils.http")
    # Use a browser-like User-Agent to avoid simple bot-blocking
    headers = {
        "User-Agent": "Mozilla/5.0 (Windows NT 10.0; Win64; x64) AppleWebKit/537.36 (KHTML, like Gecko) LicenseDetector/1.0",
        "Accept": "text/html,application/xhtml+xml,application/xml;q=0.9,*/*;q=0.8",
    }

    # Simple retry loop for transient network issues or temporary blocks
    attempts = 3
    for attempt in range(1, attempts + 1):
        try:
            logger.debug(f"HTTP GET (attempt {attempt}): {url}")
            if _HAS_REQUESTS and requests is not None:
                resp = requests.get(url, timeout=10, headers=headers, allow_redirects=True)
                logger.debug(f"HTTP GET status: {resp.status_code} for {url}")
                logger.debug(f"Response headers: {dict(resp.headers)}")
                logger.debug(f"Response content length: {len(resp.text) if resp.text else 0}")
                
                # 检查内容类型
                content_type = resp.headers.get('content-type', '')
                logger.debug(f"Content-Type: {content_type}")
                
                # 如果是HTML内容，可能不是有效的POM文件
                if 'html' in content_type.lower():
                    logger.warning(f"Response appears to be HTML, not a POM file: {url}")
                    return resp.text, resp.status_code
                
                return resp.text, resp.status_code
            elif urllib is not None:
                req = urllib.request.Request(url, headers=headers)
                with urllib.request.urlopen(req, timeout=10) as fh:
                    charset = fh.headers.get_content_charset() or "utf-8"
                    body = fh.read().decode(charset, errors="replace")
                    status = fh.getcode()
                    logger.debug(f"HTTP GET status: {status} for {url}")
                    logger.debug(f"Response content length: {len(body)}")
                    return body, status
            else:
                # Neither requests nor urllib is available
                logger.error(f"No HTTP client available for request to {url}")
                return None, None
        except Exception as exc:
            logger.warning(f"HTTP GET attempt {attempt} failed for {url}: {exc}")
            if attempt == attempts:
                logger.error(f"HTTP GET ultimately failed for {url} after {attempts} attempts")
                return None, None
            # short backoff
            try:
                import time

                time.sleep(0.5 * attempt)
            except Exception:
                pass
    
    # 如果循环完成但没有返回，确保返回默认值
    return None, None


def parse_mvnrepository_url(url: str) -> GAV:
    """Parse a mvnrepository.com / central.sonatype.com URL and return its GAV components.

    The expected URL forms are::

        https://mvnrepository.com/artifact/<group>/<artifact>
        https://mvnrepository.com/artifact/<group>/<artifact>/<version>
        https://central.sonatype.com/artifact/<group>/<artifact>
        https://central.sonatype.com/artifact/<group>/<artifact>/<version>

    两个站点的 ``/artifact/<group>/<artifact>[/<version>]`` 路径语法完全一致。
    The groupId may contain dots, the artifactId is assumed to be the
    second path segment and the optional version is the third.  Any
    query parameters or fragments will be ignored.

    Parameters
    ----------
    url: str
        A URL pointing at a mvnrepository.com or central.sonatype.com artefact page.

    Returns
    -------
    :class:`GAV`
        The parsed groupId, artifactId and version (if present).

    Raises
    ------
    MavenURLParseError
        If the URL does not point at a supported host or does not follow
        the expected path structure.
    """
    logger = logging.getLogger("maven_utils.parse")
    logger.debug(f"Parsing mvnrepository/sonatype URL: {url}")
    parsed = urlparse(url)
    if not parsed.netloc or not is_maven_artifact_page_host(parsed.netloc):
        raise MavenURLParseError(f"Unsupported host in URL: {url}")

    # Normalise path: remove leading/trailing slashes and decode percent encoding.
    path = unquote(parsed.path.strip("/"))
    parts = path.split("/")

    # Expected prefix is 'artifact', followed by at least group and artifact.
    if len(parts) < 3 or parts[0] != "artifact":
        raise MavenURLParseError(f"Unexpected path structure: {path}")

    group_id = parts[1]
    artifact_id: str = parts[2] if len(parts) > 2 else ""
    version: Optional[str] = parts[3] if len(parts) > 3 else None

    if not group_id or not artifact_id:
        raise MavenURLParseError(f"Missing group or artifact in URL: {url}")

    gav = GAV(group_id=group_id, artifact_id=artifact_id, version=version)
    logger.info(f"Parsed GAV: {gav}")
    return gav


def _parse_maven_metadata(xml_text: str) -> Optional[str]:
    """Extract the latest or release version from a maven‑metadata.xml.

    When analysing URLs without an explicit version the maven metadata
    file hosted on Maven Central can be used to discover the latest
    available version.  This helper prefers the ``<release>`` element
    inside ``<versioning>``.  If that is not present it falls back to
    ``<latest>`` or the last entry in the list of ``<version>`` elements.

    Parameters
    ----------
    xml_text: str
        The contents of a maven‑metadata.xml file.

    Returns
    -------
    str or None
        The chosen version string, or ``None`` if it cannot be
        determined.
    """
    try:
        root = ET.fromstring(xml_text)
        versioning = root.find("versioning")
        if versioning is not None:
            release = versioning.findtext("release")
            if release:
                return release.strip()
            latest = versioning.findtext("latest")
            if latest:
                return latest.strip()
            versions = versioning.find("versions")
            if versions is not None:
                version_list = [v.text for v in versions.findall("version") if v.text]
                if version_list:
                    return version_list[-1].strip()
        return None
    except ET.ParseError:
        return None


def resolve_latest_version(
    gav: GAV,
    repository_base_url: str = _DEFAULT_MAVEN_CENTRAL_BASE,
) -> Optional[str]:
    """Attempt to resolve the latest version of a given group/artifact.

    This helper fetches the ``maven‑metadata.xml`` from Maven Central
    and parses it to find a suitable version.  If network access fails
    or the metadata does not contain a version a ``None`` is returned.

    Parameters
    ----------
    gav: :class:`GAV`
        A GAV with ``version`` attribute set to ``None``.

    Returns
    -------
    str or None
        The resolved version string, or ``None``.
    """
    logger = logging.getLogger("maven_utils.resolve")
    metadata_url = _join_repository_url(
        repository_base_url,
        f"{gav.group_id.replace('.', '/')}/{gav.artifact_id}/maven-metadata.xml",
    )
    logger.debug(f"Resolving latest version using metadata URL: {metadata_url}")
    text, status = _http_get(metadata_url)
    if status and 200 <= status < 300 and text:
        ver = _parse_maven_metadata(text)
        logger.info(f"Resolved latest version for {gav.group_id}:{gav.artifact_id} -> {ver}")
        return ver
    logger.info(f"Could not resolve latest version for {gav.group_id}:{gav.artifact_id} (status={status})")
    return None


def _extract_license_from_pom(pom_xml: str) -> Tuple[List[Dict], Optional[str], Optional[str]]:
    """Parse a POM file and extract licence information.

    Returns a tuple ``(licenses_list, license_url, copyright)``.  Each
    element may be ``None`` if it is not present in the POM.  When
    multiple licences are declared only the first one is returned to
    simplify downstream processing. Copyright notices use the shared LLM
    extraction routine.
    """
    logger = logging.getLogger("maven_utils.pom")
    try:
        root = ET.fromstring(pom_xml)
    except ET.ParseError as exc:
        logger.warning(f"Failed to parse POM XML: {exc}")
        return [], None, None

    # licence extraction - 提取所有license
    licenses_list = []
    licenses = root.find("licenses")
    if licenses is not None:
        licence_elems = licenses.findall("license")
        for lic_elem in licence_elems:
            # Extract name and url if present
            name_text = lic_elem.findtext("name")
            url_text = lic_elem.findtext("url")
            if name_text or url_text:
                licenses_list.append({
                    "name": name_text.strip() if name_text else None,
                    "url": url_text.strip() if url_text else None
                })

    copyright_notice = _extract_pom_copyright(pom_xml)

    logger.debug(f"Extracted from POM - licenses: {licenses_list}, copyright_notice: {copyright_notice}")
    return licenses_list, None, copyright_notice


def _snapshot_pom_url(
    gav: GAV,
    repository_base_url: str,
) -> Optional[str]:
    """Resolve a timestamped snapshot POM from version-level metadata."""

    if not gav.version or not gav.version.endswith("-SNAPSHOT"):
        return None
    metadata_url = _join_repository_url(
        repository_base_url,
        f"{gav.as_path()}/maven-metadata.xml",
    )
    metadata_text, status = _http_get(metadata_url)
    if not (status and 200 <= status < 300 and metadata_text):
        return None
    try:
        root = ET.fromstring(metadata_text)
    except ET.ParseError:
        return None

    for snapshot_version in root.findall("./versioning/snapshotVersions/snapshotVersion"):
        if (snapshot_version.findtext("extension") or "").strip() != "pom":
            continue
        classifier = (snapshot_version.findtext("classifier") or "").strip()
        value = (snapshot_version.findtext("value") or "").strip()
        if value and not classifier:
            return _join_repository_url(
                repository_base_url,
                f"{gav.as_path()}/{gav.artifact_id}-{value}.pom",
            )

    timestamp = (root.findtext("./versioning/snapshot/timestamp") or "").strip()
    build_number = (root.findtext("./versioning/snapshot/buildNumber") or "").strip()
    if timestamp and build_number:
        snapshot_value = gav.version[:-len("SNAPSHOT")] + f"{timestamp}-{build_number}"
        return _join_repository_url(
            repository_base_url,
            f"{gav.as_path()}/{gav.artifact_id}-{snapshot_value}.pom",
        )
    return None


def _pom_coordinate_values(pom_xml, inherited_properties=None):
    """Read coordinates and interpolation values without changing POM contents."""
    try:
        root = ET.fromstring(pom_xml)
    except ET.ParseError:
        return None
    if root.tag not in {"project", "{http://maven.apache.org/POM/4.0.0}project"}:
        return None
    ns = "{http://maven.apache.org/POM/4.0.0}" if root.tag.startswith("{") else ""
    parent = root.find(f"{ns}parent")
    properties = dict(inherited_properties or {})
    property_node = root.find(f"{ns}properties")
    if property_node is not None:
        properties.update({child.tag.removeprefix(ns): (child.text or "").strip()
                           for child in property_node})
    values = dict(properties)
    coordinates = {}
    for key in ("groupId", "artifactId", "version"):
        value = root.findtext(f"{ns}{key}")
        if not value and key != "artifactId" and parent is not None:
            value = parent.findtext(f"{ns}{key}")
        coordinates[key] = (value or "").strip()
        values[f"project.{key}"] = coordinates[key]
        values[f"pom.{key}"] = coordinates[key]
        if parent is not None:
            values[f"project.parent.{key}"] = (parent.findtext(f"{ns}{key}") or "").strip()
    parent_coordinates = None if parent is None else tuple(
        (parent.findtext(f"{ns}{key}") or "").strip()
        for key in ("groupId", "artifactId", "version")
    )
    return properties, coordinates, values, parent_coordinates


def _expand_pom_value(value, values):
    for _ in range(10):
        updated = re.sub(r"\$\{([^}]+)\}", lambda m: values.get(m[1], m[0]), value)
        if updated == value:
            break
        value = updated
    return value


def _pom_matches_gav(pom_xml: str, gav: GAV, inherited_properties=None) -> bool:
    """Verify coordinates using local and, when available, verified parent values."""
    model = _pom_coordinate_values(pom_xml, inherited_properties)
    if model is None:
        return False
    _, coordinates, values, _ = model
    return tuple(_expand_pom_value(coordinates[key], values)
                 for key in ("groupId", "artifactId", "version")) == (
        gav.group_id, gav.artifact_id, gav.version,
    )


def _verified_pom_properties(pom_xml, gav, repository_base_url, cache, seen, depth=5,
                             needed=(), descendant_values=None):
    """Resolve only properties needed to verify coordinates, with bounded parents."""
    model = _pom_coordinate_values(pom_xml)
    if model is None:
        return None
    properties, coordinates, values, parent_coordinates = model
    resolved = tuple(_expand_pom_value(coordinates[key], values)
                     for key in ("groupId", "artifactId", "version"))
    expected = (gav.group_id, gav.artifact_id, gav.version)
    if any("${" not in value and value != target for value, target in zip(resolved, expected)):
        return None  # Parent properties cannot repair an explicit coordinate mismatch.
    # Inherited expressions can refer to a child's properties. Parent GAV
    # verification still uses the parent's own context above.
    descendant_context = {**values, **(descendant_values or {})}
    pending = list(resolved) + [
        _expand_pom_value(descendant_context.get(key, "${" + key + "}"), descendant_context)
        for key in needed
    ]
    missing = {key for value in pending for key in re.findall(r"\$\{([^}]+)\}", value)}
    if not missing:
        return properties
    if depth <= 0 or parent_coordinates is None:
        return None
    parent_coordinates = tuple(_expand_pom_value(value, values) for value in parent_coordinates)
    if any(not value or "${" in value for value in parent_coordinates) or parent_coordinates in seen:
        return None
    parent_gav = GAV(*parent_coordinates)
    # Match the existing parent-license lookup: input source, then Central.
    for base in dict.fromkeys((repository_base_url, _DEFAULT_MAVEN_CENTRAL_BASE)):
        parent_url = _join_repository_url(
            base, f"{parent_gav.as_path()}/{parent_gav.artifact_id}-{parent_gav.version}.pom",
        )
        if parent_url not in cache:
            cache[parent_url] = _http_get(parent_url)
        parent_text, status = cache[parent_url]
        if not (status and 200 <= status < 300 and parent_text):
            continue
        inherited = _verified_pom_properties(
            parent_text, parent_gav, base, cache, seen | {parent_coordinates}, depth - 1, missing,
            descendant_context,
        )
        if inherited is None:
            continue
        model = _pom_coordinate_values(pom_xml, inherited)
        properties, _, values, _ = model
        descendant_context = {**values, **(descendant_values or {})}
        if (_pom_matches_gav(pom_xml, gav, inherited)
                and all("${" not in _expand_pom_value(
                    descendant_context.get(key, "${" + key + "}"), descendant_context)
                        for key in needed)):
            return properties
    return None


def _fetch_verified_pom(
    gav: GAV,
    repository_base_url: str,
    pom_url: Optional[str] = None,
) -> Optional[Tuple[str, str]]:
    """Fetch a concrete POM and accept it only when its GAV matches the request."""
    logger = logging.getLogger("maven_utils.fetch")
    if not gav.version:
        return None
    pom_url = pom_url or _join_repository_url(
        repository_base_url, f"{gav.as_path()}/{gav.artifact_id}-{gav.version}.pom",
    )
    try:
        cache = {}
        seen = {(gav.group_id, gav.artifact_id, gav.version)}
        pom_text, status = _http_get(pom_url)
        cache[pom_url] = (pom_text, status)
        if (status and 200 <= status < 300 and pom_text
                and _verified_pom_properties(pom_text, gav, repository_base_url, cache, seen) is not None):
            return pom_text, pom_url
        snapshot_url = _snapshot_pom_url(gav, repository_base_url)
        if snapshot_url and snapshot_url != pom_url:
            pom_text, status = _http_get(snapshot_url)
            if (status and 200 <= status < 300 and pom_text
                    and _verified_pom_properties(pom_text, gav, repository_base_url, cache, seen) is not None):
                return pom_text, snapshot_url
        logger.info("POM unavailable or coordinates unverified for %s:%s:%s (status=%s)",
                    gav.group_id, gav.artifact_id, gav.version, status)
    except Exception as exc:
        logger.warning("POM verification failed for %s (%s)", pom_url, type(exc).__name__)
    return None


def fetch_license_from_maven_repository(
    gav: GAV,
    repository_base_url: str,
    pom_url: Optional[str] = None,
) -> Tuple[Optional[str], Optional[str], Optional[str]]:
    """
    Download and analyze a POM from the repository supplied by the input URL.
    """
    logger = logging.getLogger("maven_utils.fetch")
    version = gav.version
    if not version:
        logger.debug(f"No version provided for {gav.group_id}:{gav.artifact_id}, attempting to resolve latest")
        version = resolve_latest_version(gav, repository_base_url)
        if not version:
            logger.info(f"Unable to determine version for {gav.group_id}:{gav.artifact_id}")
            return None, None, None

    gav = GAV(gav.group_id, gav.artifact_id, version)
    evidence = _fetch_verified_pom(gav, repository_base_url, pom_url)
    if evidence is None:
        return None, None, None
    expression, url, notice = _analyze_verified_pom(gav, repository_base_url, *evidence)
    if isinstance(notice, copyright_scope.Notices):
        notice = notice.render(copyright_scope.default_notice(f"{gav.group_id}:{gav.artifact_id}"))
    return expression, url, notice


def _analyze_verified_pom(gav, repository_base_url, pom_text, pom_url):
    """Reuse the existing license and LLM copyright extraction on verified bytes."""
    licenses, _, copyright_notice = _extract_license_from_pom_recursive(
        pom_text, gav, repository_base_url=repository_base_url,
    )
    if licenses and (licenses[0]["name"] or licenses[0]["url"]):
        spdx_expression = _convert_licenses_to_spdx(licenses)
        logging.getLogger("maven_utils.fetch").info(
            "POM license for %s:%s:%s -> %s", gav.group_id, gav.artifact_id, gav.version, spdx_expression,
        )
        return spdx_expression, pom_url, copyright_notice
    return None, None, copyright_notice


def fetch_license_from_maven_central(gav: GAV) -> Tuple[Optional[str], Optional[str], Optional[str]]:
    """Backward-compatible Maven Central wrapper."""

    return fetch_license_from_maven_repository(
        gav,
        _DEFAULT_MAVEN_CENTRAL_BASE,
    )


def _extract_license_from_pom_recursive(
    pom_xml: str,
    gav: GAV,
    max_depth: int = 5,
    repository_base_url: str = _DEFAULT_MAVEN_CENTRAL_BASE,
    copyright_target: Optional[str] = None,
) -> Tuple[List[Dict], Optional[str], str | copyright_scope.Notices | None]:
    """
    递归提取POM中的license信息，直到找到license或达到最大深度。
    """
    logger = logging.getLogger("maven_utils.pom_recursive")
    
    if max_depth <= 0:
        logger.debug("Maximum recursion depth reached")
        return [], None, None
        
    try:
        root = ET.fromstring(pom_xml)
        logger.debug(f"Successfully parsed POM XML for {gav.group_id}:{gav.artifact_id}:{gav.version}")
    except ET.ParseError as exc:
        logger.warning(f"Failed to parse POM XML for {gav.group_id}:{gav.artifact_id}:{gav.version}: {exc}")
        return [], None, None

    # 处理XML命名空间
    namespaces = {'maven': 'http://maven.apache.org/POM/4.0.0'}
    
    # 提取当前POM的license信息
    licenses_list = []
    # 先尝试带命名空间的查找，如果找不到再尝试不带命名空间的查找
    licenses = root.find("maven:licenses", namespaces)
    if licenses is None:
        licenses = root.find("licenses")
        
    if licenses is not None:
        licence_elems = licenses.findall("maven:license", namespaces)
        if not licence_elems:
            licence_elems = licenses.findall("license")
            
        logger.debug(f"Found {len(licence_elems)} license elements in {gav.group_id}:{gav.artifact_id}:{gav.version}")
        for lic_elem in licence_elems:
            # 同样处理命名空间 - 正确的方式
            name_elem = lic_elem.find("maven:name", namespaces)
            if name_elem is None:
                name_elem = lic_elem.find("name")
                
            url_elem = lic_elem.find("maven:url", namespaces)
            if url_elem is None:
                url_elem = lic_elem.find("url")
                
            name_text = name_elem.text if name_elem is not None else None
            url_text = url_elem.text if url_elem is not None else None
            
            logger.debug(f"License element - name: {name_text}, url: {url_text}")
            if name_text or url_text:
                licenses_list.append({
                    "name": name_text.strip() if name_text else None,
                    "url": url_text.strip() if url_text else None
                })

    target = copyright_target or f"{gav.group_id}:{gav.artifact_id}"
    copyright_notice = _extract_pom_copyright(pom_xml, target=target, is_parent_pom=bool(copyright_target))

    logger.debug(f"Current POM {gav.group_id}:{gav.artifact_id}:{gav.version} - Licenses found: {len(licenses_list)}, Copyright: {copyright_notice}")

    # 如果当前POM有license信息，直接返回
    if licenses_list and len(licenses_list) > 0:
        logger.debug(f"Found licenses in current POM: {licenses_list}")
        return licenses_list, None, copyright_notice

    # 如果当前POM没有license，尝试从parent POM获取
    # 先尝试带命名空间的查找，如果找不到再尝试不带命名空间的查找
    parent = root.find("maven:parent", namespaces)
    if parent is None:
        parent = root.find("parent")
        
    if parent is not None:
        # 同样处理命名空间 - 正确的方式
        group_elem = parent.find("maven:groupId", namespaces)
        if group_elem is None:
            group_elem = parent.find("groupId")
            
        artifact_elem = parent.find("maven:artifactId", namespaces)
        if artifact_elem is None:
            artifact_elem = parent.find("artifactId")
            
        version_elem = parent.find("maven:version", namespaces)
        if version_elem is None:
            version_elem = parent.find("version")
        
        parent_group_id = group_elem.text if group_elem is not None else None
        parent_artifact_id = artifact_elem.text if artifact_elem is not None else None
        parent_version = version_elem.text if version_elem is not None else None
        
        logger.debug(f"Parent POM info - Group: {parent_group_id}, Artifact: {parent_artifact_id}, Version: {parent_version}")
        
        if parent_group_id and parent_artifact_id and parent_version:
            # 构造parent POM的URL并下载
            parent_group_path = parent_group_id.replace('.', '/')
            parent_pom_path = f"{parent_group_path}/{parent_artifact_id}/{parent_version}/{parent_artifact_id}-{parent_version}.pom"
            parent_pom_url = _join_repository_url(repository_base_url, parent_pom_path)
            logger.debug(f"Fetching parent POM from: {parent_pom_url}")
            parent_pom_text, parent_status = _http_get(parent_pom_url)
            if (
                not (parent_status and 200 <= parent_status < 300 and parent_pom_text)
                and repository_base_url.rstrip("/") != _DEFAULT_MAVEN_CENTRAL_BASE
            ):
                central_parent_url = _join_repository_url(
                    _DEFAULT_MAVEN_CENTRAL_BASE,
                    parent_pom_path,
                )
                logger.debug("Private repository missed parent POM; trying Maven Central: %s", central_parent_url)
                parent_pom_text, parent_status = _http_get(central_parent_url)
            logger.debug(f"Parent POM download result - status: {parent_status}, content length: {len(parent_pom_text) if parent_pom_text else 0}")
            
            if parent_status and 200 <= parent_status < 300 and parent_pom_text:
                # 检查parent POM内容
                if parent_pom_text.strip().startswith('<?xml') or '<project' in parent_pom_text:
                    logger.debug("Parent POM content appears to be valid XML")
                else:
                    logger.warning("Parent POM content does not appear to be valid XML")
                    logger.debug(f"First 500 characters of parent POM content: {parent_pom_text[:500]}")
                    
                parent_gav = GAV(group_id=parent_group_id, artifact_id=parent_artifact_id, version=parent_version)
                logger.debug(f"Recursively calling _extract_license_from_pom_recursive for parent POM")
                # 修复：正确处理递归调用的返回值
                parent_licenses, parent_url, parent_copyright = _extract_license_from_pom_recursive(
                    parent_pom_text,
                    parent_gav,
                    max_depth - 1,
                    repository_base_url=repository_base_url,
                    copyright_target=target,
                )
                if (isinstance(parent_copyright, copyright_scope.Notices)
                        and isinstance(copyright_notice, copyright_scope.Notices)):
                    copyright_notice = copyright_scope.Notices(
                        copyright_notice.project or parent_copyright.project,
                        copyright_notice.additional + parent_copyright.additional,
                    )
                # 如果parent POM找到了license信息，返回parent的结果
                if parent_licenses and len(parent_licenses) > 0:
                    logger.debug(f"Found licenses in parent POM: {parent_licenses}")
                    # 如果当前POM没有copyright但parent有，使用parent的copyright
                    if not copyright_notice and parent_copyright:
                        copyright_notice = parent_copyright
                    return parent_licenses, parent_url, copyright_notice
                else:
                    # 如果parent也没有license，但可能有copyright，合并copyright信息
                    if not copyright_notice and parent_copyright:
                        copyright_notice = parent_copyright
                    logger.debug("Parent POM also has no licenses, returning current results with possible copyright")
            else:
                logger.warning(f"Failed to fetch parent POM from {parent_pom_url}, status: {parent_status}")
        else:
            logger.warning(f"Incomplete parent POM information: group_id={parent_group_id}, artifact_id={parent_artifact_id}, version={parent_version}")
    else:
        logger.debug("No parent POM found in current POM")
    
    # 返回当前的结果（可能包含从parent获取的copyright）
    logger.debug(f"Returning results - Licenses: {licenses_list}, Copyright: {copyright_notice}")
    return licenses_list, None, copyright_notice


def _convert_licenses_to_spdx(licenses_list: List[Dict]) -> Optional[str]:
    """
    使用大模型将license信息转换为SPDX expression。
    """
    if not licenses_list:
        return None
        
    logger = logging.getLogger("maven_utils.spdx")
    
    try:
        # 导入必要的模块
        from core.llm_service import complete_sync
        from core.config import LLM_CONFIG
        import yaml
        import os
        import json
        import re
        
        # 加载prompt
        with open("prompts.yaml", "r", encoding="utf-8") as f:
            prompts = yaml.safe_load(f)
            
        # 构造prompt
        licenses_str = "\n".join([f"- Name: {lic['name'] or 'N/A'}, URL: {lic['url'] or 'N/A'}" for lic in licenses_list])
        prompt = prompts["license_standardize"].format(license_string=licenses_str)
        
        logger.info("License Standardization Request:")
        logger.info(f"Prompt: {prompt}")
        
        # 调用大模型
        try:
            response = complete_sync("license_standardize", prompt)
        except RuntimeError as e:
            if "This event loop is already running" in str(e):
                logger.warning("Event loop is already running, skipping LLM-based license standardization")
                # 如果大模型调用失败，直接返回第一个license的名称
                if licenses_list and licenses_list[0]["name"]:
                    return licenses_list[0]["name"]
                return None
            else:
                # 重新抛出其他RuntimeError异常
                raise e
        
        logger.info("License Standardization Response:")
        logger.info(f"Response: {response}")
        
        if response:
            json_match = re.search(r'\{.*\}', response, re.DOTALL)
            if json_match:
                result = json.loads(json_match.group())
                spdx_identifier = result.get("spdx_identifier")
                if spdx_identifier and spdx_identifier != "UNKNOWN":
                    return spdx_identifier
                    
    except Exception as e:
        logger.error(f"Failed to convert licenses to SPDX: {str(e)}", exc_info=True)
        
    # 如果大模型转换失败，返回第一个license的名称
    if licenses_list and licenses_list[0]["name"]:
        return licenses_list[0]["name"]
        
    return None


def _extract_pom_copyright(
    pom_xml: str, *, target: str = "", is_parent_pom: bool = False,
) -> str | copyright_scope.Notices | None:
    """Use the existing LLM extractor on POM metadata, excluding build templates."""
    logger = logging.getLogger("maven_utils.copyright")
    try:
        # Preserve real notices in XML comments; plugin configuration is not
        # package copyright evidence (e.g. Javadoc's templated <bottom> text).
        from io import StringIO

        parser = ET.XMLParser(target=ET.TreeBuilder(insert_comments=True))
        events = ET.iterparse(StringIO(pom_xml), events=("start", "end", "comment"), parser=parser)
        depth = 0
        outer_comments = []
        for event, node in events:
            if event == "start":
                depth += 1
            elif event == "end":
                depth -= 1
            elif depth == 0:
                # POM copyright headers often precede <project>.
                outer_comments.append(ET.tostring(node, encoding="unicode"))
        root = events.root
        for parent in root.iter():
            for child in list(parent):
                if isinstance(child.tag, str) and child.tag.rsplit("}", 1)[-1] in {"build", "reporting"}:
                    parent.remove(child)
        from core.utils import extract_copyright_info

        content = "\n".join([*outer_comments, ET.tostring(root, encoding="unicode")])
        if copyright_scope.enabled():
            from core.utils import scoped_copyright

            if is_parent_pom:
                target += " (parent POM evidence, only notices explicitly covering this child apply)"
            notices = scoped_copyright(content, target)
            if not notices.project and not notices.additional:
                return None
            if target:
                return notices
            return notices.render(copyright_scope.default_notice(root.findtext("{*}artifactId") or ""))
        notice = extract_copyright_info(content)
        if isinstance(notice, str) and notice.strip().lower() not in {"", "none", "null"}:
            return notice.strip()
    except Exception as exc:
        logger.warning("POM copyright extraction failed: %s", exc)
    return None


def _fallback_extract_license_from_html(url: str) -> Tuple[Optional[str], Optional[str], Optional[str]]:
    """
    已废弃：不再从 mvnrepository.com HTML 页面抓取 license，直接返回 None。
    """
    logging.getLogger("maven_utils.fallback").info(f"Fallback HTML extraction skipped for {url}")
    return None, None, None


def analyze_maven_repository_url(
    url: str,
    version: Optional[str] = None,
) -> Dict[str, Any]:
    """Analyse a Maven repository URL, reading its POM before other fallbacks.

    This high level helper ties together the various parsing and
    extraction routines.  It will always return a dictionary with the
    keys ``group_id`` and ``artifact_id``.  When a version can be
    determined it will be included under the ``version`` key.  If
    licence information is available the keys ``license``,
    ``license_url`` and ``copyright`` will be present as well.  Any
    value may be ``None`` if not resolvable.

    The resolution strategy proceeds as follows:

    1. Parse the URL to obtain the GAV and originating repository root.
    2. Download the POM from that same repository (including snapshot POMs).
    3. Try Google Maven for AndroidX and the existing Central fallback when
       the originating POM does not provide a license.

    Parameters
    ----------
    url: str
        A Maven Central, mvnrepository.com, central.sonatype.com,
        Nexus/Artifactory, Tencent mirror,
        or configured private-repository artifact URL.

    Returns
    -------
    dict
        A dictionary of extracted metadata.  The keys ``license``,
        ``license_url`` and ``copyright`` will be omitted if no
        corresponding value can be found.

    Raises
    ------
    MavenURLParseError
        If the URL cannot be parsed into a GAV.
    """
    logger = logging.getLogger("maven_utils.analyze")
    logger.info(f"Analyze Maven URL: {url}")
    
    location = parse_maven_repository_location(url, version)
    gav = location.gav
    result: Dict[str, Any] = {
        "group_id": gav.group_id,
        "artifact_id": gav.artifact_id,
        "repository_base_url": location.repository_base_url,
        "license_source": None,
        "version_verified": False,
    }
    if gav.version:
        result["version"] = gav.version
    for base in _maven_repository_bases(location):
        if not gav.version:
            resolved_version = resolve_latest_version(gav, base)
            if not resolved_version:
                continue
            gav = GAV(gav.group_id, gav.artifact_id, resolved_version)
            result["version"] = resolved_version
        pom_url = location.pom_url if base == location.repository_base_url else None
        evidence = _fetch_verified_pom(gav, base, pom_url)
        if evidence is None:
            continue
        pom_text, verified_url = evidence
        lic_name, lic_url, cp_notice = _analyze_verified_pom(gav, base, pom_text, verified_url)
        if lic_name or not result["version_verified"]:
            # Preserve the first verified version even if license extraction fails.
            result.update(repository_base_url=base, pom_url=verified_url, version_verified=True)
            result.pop("copyright", None)
            result.pop("copyright_additional", None)
            if isinstance(cp_notice, copyright_scope.Notices):
                if cp_notice.project:
                    result["copyright"] = cp_notice.render("")
                elif cp_notice.additional:
                    result["copyright_additional"] = list(cp_notice.additional)
            elif cp_notice:
                result["copyright"] = cp_notice
        if lic_name:
            result["license"] = lic_name
            result["license_url"] = lic_url
            result["license_source"] = (
                "maven_central" if urlparse(base).hostname in {"repo1.maven.org", "repo.maven.apache.org"}
                else "maven_repository_pom"
            )
            break

    logger.info(f"analyze_maven_repository_url result for {url}: {result}")

    return result


def build_maven_repository_result(
    analysis: Dict[str, Any],
    input_url: str,
    input_version: Optional[str] = None,
    name: Optional[str] = None,
) -> Optional[Dict[str, Any]]:
    """Convert POM analysis into the application's standard success record.

    A missing license is deliberately not converted into a successful record;
    callers can then continue with repository discovery and ultimately emit an
    ``Unknown``/``Unreachable`` result rather than a false ``Unlicensed`` one.
    """

    license_expression = analysis.get("license")
    if not license_expression:
        return None
    group_id = analysis.get("group_id")
    artifact_id = analysis.get("artifact_id")
    resolved_version = analysis.get("version") or input_version
    if not (group_id and artifact_id):
        # Compatibility for callers that supply a partial analysis dictionary.
        gav = parse_maven_repository_location(input_url, resolved_version).gav
        group_id, artifact_id = gav.group_id, gav.artifact_id
        resolved_version = resolved_version or gav.version
    license_page = f"https://mvnrepository.com/artifact/{group_id}/{artifact_id}"
    if resolved_version:
        license_page += f"/{resolved_version}"
    notice = analysis.get("copyright")
    if copyright_scope.enabled() and not notice and analysis.get("copyright_additional"):
        default = copyright_scope.default_notice(name or f"{group_id}:{artifact_id}")
        notice = copyright_scope.Notices(additional=tuple(analysis["copyright_additional"])).render(default)
    return {
        "input_url": input_url,
        "repo_url": None,
        "input_version": input_version,
        "resolved_version": analysis.get("version"),
        "used_default_branch": False,
        "component_name": name or analysis.get("artifact_id"),
        "license_files": license_page,
        "license_analysis": {
            "license_determination_reason": "Fetched from Maven repository POM",
            "license_source": analysis.get("license_source"),
        },
        "license_type": license_expression,
        "has_license_conflict": False,
        "readme_license": None,
        "license_file_license": license_expression,
        "copyright_notice": notice,
        "status": "success",
        "input_name": name,
    }


# For backwards compatibility some projects may import ``analyse_maven_repository_url``.
# Provide an alias to avoid breaking existing users.
def analyse_maven_repository_url(
    url: str,
    version: Optional[str] = None,
) -> Dict[str, Any]:  # pragma: no cover
    return analyze_maven_repository_url(url, version)
