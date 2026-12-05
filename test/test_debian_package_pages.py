"""packages.debian.org adapts to the existing deb pipeline, without live calls."""
from unittest.mock import AsyncMock

import pandas as pd
import pytest

import core.deb_utils as deb
from core.purl_fallback import retry_with_purl


ROOT = "https://packages.debian.org"
VERSION = "1:1.2.13.dfsg-1+deb12u1"
OLD = "1:1.2.13.dfsg-1"
DEP5 = """Format: https://www.debian.org/doc/packaging-manuals/copyright-format/1.0/
Upstream-Name: zlib
Source: https://zlib.net/

Files: *
Copyright: 1995-2024 Jean-loup Gailly and Mark Adler
License: Zlib
"""


def metadata(version=VERSION, source="zlib", component="main"):
    return (f"{deb.DEBIAN_METADATA}//{component}/{deb.pool_prefix(source)}/{source}/"
            f"{source}_{deb.strip_epoch(version)}_copyright")


def source_page(version=VERSION, source="zlib", copyright_url=None, component="main"):
    # Same selectors/English headings as the official source-package page.
    return (f'<meta name="Keywords" content="Debian, bookworm, {component}, libs">'
            f'<h1>Source Package: {source} ({version}) [<strong>security</strong>]</h1>'
            f'<a href="{copyright_url or metadata(version, source, component)}">Copyright File</a>')


def binary_page(version=VERSION, architecture="amd64", source="zlib", suite="bookworm"):
    path = f"/{architecture}" if architecture else ""
    return (f'<div id="pnavbar"><a href="/bookworm{path}/">bookworm (oldstable)</a></div>'
            f'<h1>Package: zlib1g ({version}) [<strong>security</strong>]</h1>'
            f'<div id="psource"><a href="/source/{suite}{path}/{source}" '
            f'title="Source package building this package">{source}</a></div>')


def mock_http(monkeypatch, pages):
    calls = []

    async def get(url, as_json=False):
        calls.append(url)
        return pages.get(url)

    monkeypatch.setattr(deb, "_http_get", get)
    # Reaching the old resolver would discard the suite/architecture.
    monkeypatch.setattr(deb, "resolve_deb_package", AsyncMock(side_effect=AssertionError("generic deb resolution")))
    monkeypatch.setattr(deb, "analyze_license_content_async", AsyncMock(side_effect=AssertionError("unexpected LLM")))
    return calls


def pages(architecture="amd64", version=VERSION, binary_version=None):
    path = f"/{architecture}" if architecture else ""
    return {
        f"{ROOT}/bookworm{path}/zlib1g?lang=en": binary_page(binary_version or version, architecture),
        f"{ROOT}/source/bookworm{path}/zlib?lang=en": source_page(version),
        metadata(version): DEP5,
    }


@pytest.mark.parametrize("path,name", [
    ("/bookworm/zlib1g", "zlib1g"),
    ("/bookworm/amd64/zlib1g", "zlib1g"),
    ("/source/bookworm/zlib", "zlib"),
    ("/source/bookworm/amd64/zlib", "zlib"),
    ("/sid/arm64/libstdc++6/", "libstdc++6"),
    ("/en/source/bookworm/amd64/zlib", "zlib"),
    ("/zh-cn/bookworm/zlib1g", "zlib1g"),
])
def test_package_url_routing(path, name):
    assert deb.is_deb_package_url(ROOT + path)
    assert deb.parse_deb_url(ROOT + path) == ("debian", name, None)


@pytest.mark.parametrize("url", [
    ROOT, ROOT + "/", ROOT + "/bookworm/", ROOT + "/source/bookworm/",
    ROOT + "/search?keywords=zlib", ROOT + "/search/bookworm",
    ROOT + "/bookworm/amd64/zlib1g/download", ROOT + "/bookworm/allpackages",
    ROOT + "/bookworm/zlib1g/filelist", ROOT + "/bookworm/amd64/../zlib1g",
    ROOT + "/bookworm/%2e%2e", "https://packages.debian.org.example/bookworm/zlib1g",
    "ftp://packages.debian.org/bookworm/zlib1g",
])
def test_non_package_urls_rejected(url):
    assert not deb.is_deb_package_url(url)


@pytest.mark.asyncio
@pytest.mark.parametrize("architecture", [None, "amd64", "arm64"])
async def test_binary_source_mapping_reuses_dep5(monkeypatch, architecture):
    data = pages(architecture)
    if architecture is None:
        data[f"{ROOT}/bookworm/zlib1g?lang=en"] = binary_page(VERSION + " and others", None)
    calls = mock_http(monkeypatch, data)
    path = f"/{architecture}" if architecture else ""
    result = await deb.process_deb_package(f"{ROOT}/bookworm{path}/zlib1g", VERSION, "input name")
    assert result["status"] == "success"
    assert result["input_version"] == VERSION
    assert result["resolved_version"] == VERSION
    assert result["used_default_branch"] is False
    assert result["component_name"] == "input name"
    assert result["license_files"] == metadata()
    assert result["license_type"] == "Zlib"
    assert result["copyright_notice"] == "1995-2024 Jean-loup Gailly and Mark Adler"
    assert result["license_analysis"]["license_source"] == "dep5"
    assert len(calls) == 3


@pytest.mark.asyncio
@pytest.mark.parametrize("version", [None, float('nan'), '', '  ', VERSION, "1.2.13.dfsg-1+deb12u1"])
async def test_source_page_and_optional_version(monkeypatch, version):
    mock_http(monkeypatch, pages(None))
    result = await deb.process_deb_package(f"{ROOT}/source/bookworm/zlib", version)
    assert result["status"] == "success"
    assert result["resolved_version"] == VERSION
    assert result["input_version"] == (None if version is None or pd.isna(version) or not version.strip() else version)
    assert result["license_files"] == metadata()


@pytest.mark.asyncio
@pytest.mark.parametrize("language", ["en", "zh-cn"])
async def test_language_prefixed_source_links_are_normalized(monkeypatch, language):
    data = pages()
    key = f"{ROOT}/bookworm/amd64/zlib1g?lang=en"
    data[key] = data[key].replace('/source/bookworm/', f'/{language}/source/bookworm/')
    calls = mock_http(monkeypatch, data)
    result = await deb.process_deb_package(f"{ROOT}/{language}/bookworm/amd64/zlib1g", VERSION)
    assert result["status"] == "success"
    assert result["license_files"] == metadata()
    assert all(f"/{language}/" not in url for url in calls)


@pytest.mark.asyncio
@pytest.mark.parametrize("component", ["contrib", "non-free", "non-free-firmware"])
async def test_archive_component_is_taken_from_copyright_link(monkeypatch, component):
    data = {f"{ROOT}/source/bookworm/zlib?lang=en": source_page(component=component),
            metadata(component=component): DEP5}
    mock_http(monkeypatch, data)
    result = await deb.process_deb_package(f"{ROOT}/source/bookworm/zlib", VERSION)
    assert result["status"] == "success"
    assert result["license_files"] == metadata(component=component)


@pytest.mark.asyncio
async def test_binary_rebuild_keeps_source_version(monkeypatch):
    mock_http(monkeypatch, pages(binary_version=VERSION + "+b2"))
    result = await deb.process_deb_package(f"{ROOT}/bookworm/amd64/zlib1g", VERSION + "+b2")
    assert result["status"] == "success"
    assert result["resolved_version"] == VERSION
    assert result["used_default_branch"] is False
    assert "+b2" not in result["license_files"]


@pytest.mark.asyncio
@pytest.mark.parametrize("source_entry", [False, True])
@pytest.mark.parametrize("evidence", ["sources", "metadata"])
async def test_unversioned_url_prefers_input_version_link(monkeypatch, source_entry, evidence):
    data = pages(None)
    exact_info = dict(vendor="debian", source_name="zlib", source_version=OLD, component="main")
    exact_link = deb.build_copyright_urls(exact_info)[0 if evidence == "sources" else 1]
    data[exact_link] = DEP5.replace("Zlib", "Expat")
    calls = mock_http(monkeypatch, data)
    url = f"{ROOT}/source/bookworm/zlib" if source_entry else f"{ROOT}/bookworm/zlib1g"
    result = await deb.process_deb_package(url, OLD)
    assert result["status"] == "success"
    assert result["input_version"] == result["resolved_version"] == OLD
    assert result["used_default_branch"] is False
    assert result["license_files"] == exact_link
    assert result["license_type"] == "MIT"
    assert metadata() not in calls  # Never fetch the newer page's license first.


@pytest.mark.asyncio
async def test_requested_version_missing_uses_page_version_with_reason(monkeypatch):
    calls = mock_http(monkeypatch, pages())
    result = await deb.process_deb_package(f"{ROOT}/bookworm/amd64/zlib1g", OLD)
    assert result["status"] == "success"
    assert result["input_version"] == OLD
    assert result["resolved_version"] == VERSION
    assert result["used_default_branch"] is True
    assert OLD in result["license_determination_reason"]
    assert VERSION in result["license_determination_reason"]
    assert "使用页面版本" in result["license_determination_reason"]
    assert result["license_files"] == metadata()
    assert all("launchpad" not in url and "snapshot" not in url for url in calls)


@pytest.mark.asyncio
@pytest.mark.parametrize("suite,arch,source,accepted", [
    ("oldstable", "amd64", "zlib", True),
    ("bookworm", "amd64", "zlib", True),
    ("unstable", "amd64", "zlib", False),
    ("oldstable", "arm64", "zlib", False),
    ("oldstable", "amd64", "other", False),
])
async def test_exact_binary_version_index_respects_coordinates(monkeypatch, suite, arch, source, accepted):
    requested = OLD + "+b3"
    data = pages()
    data[f"{deb.DEBIAN_MADISON}?package=zlib1g&f=json"] = [
        {"zlib1g": {suite: {requested: {
            "source": source, "source_version": OLD, "component": "main", "architectures": [arch],
        }}}},
    ]
    old_link = deb.build_copyright_urls(dict(vendor="debian", source_name="zlib", source_version=OLD))[0]
    data[old_link] = DEP5
    mock_http(monkeypatch, data)
    result = await deb.process_deb_package(f"{ROOT}/bookworm/amd64/zlib1g", requested)
    assert result["status"] == "success"
    assert result["resolved_version"] == (OLD if accepted else VERSION)
    assert result["used_default_branch"] is (not accepted)
    assert result["license_files"] == (old_link if accepted else metadata())


@pytest.mark.asyncio
@pytest.mark.parametrize("failure", ["page", "source", "source_identity", "suite", "architecture", "listing", "copyright"])
async def test_failed_pages_never_start_another_ecosystem(monkeypatch, failure):
    data = pages()
    binary_url = f"{ROOT}/bookworm/amd64/zlib1g?lang=en"
    source_url = f"{ROOT}/source/bookworm/amd64/zlib?lang=en"
    if failure == "page":
        data[binary_url] = None
    elif failure == "source":
        data[source_url] = None
    elif failure == "source_identity":
        data[source_url] = source_page(source="wrong")
    elif failure == "suite":
        data[binary_url] = binary_page(suite="sid")
    elif failure == "architecture":
        data[binary_url] = binary_page(architecture="arm64")
    elif failure == "listing":
        data[binary_url] = '<h1>All packages in section libs</h1>'
    else:
        data[metadata()] = None
    mock_http(monkeypatch, data)
    result = await deb.process_deb_package(f"{ROOT}/bookworm/amd64/zlib1g", VERSION)
    assert result["status"] == "no_license_found"
    retry = AsyncMock(side_effect=AssertionError("unexpected purl retry"))
    assert await retry_with_purl(dict(github_url=f"{ROOT}/bookworm/amd64/zlib1g",
                                     package_manager="deb", name="zlib1g", version=VERSION), result, retry) is result
    retry.assert_not_awaited()


@pytest.mark.asyncio
@pytest.mark.parametrize("bad_link", [
    metadata(OLD), metadata(source="other"),
    "https://github.com/example/zlib/blob/main/LICENSE",
    "https://metadata.ftp-master.debian.org.example/changelogs/main/z/zlib/zlib_1_copyright",
])
async def test_wrong_copyright_link_uses_existing_exact_urls(monkeypatch, bad_link):
    data = pages(None)
    data[f"{ROOT}/source/bookworm/zlib?lang=en"] = source_page(copyright_url=bad_link)
    good = deb.build_copyright_urls(dict(vendor="debian", source_name="zlib", source_version=VERSION))[0]
    data[good] = DEP5
    calls = mock_http(monkeypatch, data)
    result = await deb.process_deb_package(f"{ROOT}/source/bookworm/zlib", VERSION)
    assert result["license_files"] == good
    assert bad_link not in calls


@pytest.mark.asyncio
async def test_html_error_is_not_license_evidence(monkeypatch):
    data = pages(None)
    data[metadata()] = '<!DOCTYPE html><html><body>Access denied</body></html>'
    good = deb.build_copyright_urls(dict(vendor="debian", source_name="zlib", source_version=VERSION))[0]
    data[good] = DEP5
    mock_http(monkeypatch, data)
    result = await deb.process_deb_package(f"{ROOT}/source/bookworm/zlib", VERSION)
    assert result["license_files"] == good


@pytest.mark.asyncio
async def test_free_text_reuses_existing_llm(monkeypatch):
    data = pages(None)
    text = "Copyright 2024 Example. Permission is granted under the MIT license."
    data[metadata()] = text
    mock_http(monkeypatch, data)
    llm = AsyncMock(return_value={"spdx_expression": "MIT"})
    monkeypatch.setattr(deb, "analyze_license_content_async", llm)
    result = await deb.process_deb_package(f"{ROOT}/source/bookworm/zlib", VERSION)
    assert result["license_type"] == "MIT"
    assert result["license_analysis"]["license_source"] == "llm"
    llm.assert_awaited_once_with(text, metadata())


@pytest.mark.asyncio
@pytest.mark.parametrize("entry", ["cli", "api"])
@pytest.mark.parametrize("failure", [False, True])
async def test_cli_api_dispatch_and_no_generic_fallback(monkeypatch, tmp_path, entry, failure):
    import api
    import main
    data = pages()
    if failure:
        data[metadata()] = None
    mock_http(monkeypatch, data)
    module = main if entry == "cli" else api
    github = AsyncMock(side_effect=AssertionError("GitHub must not run"))
    monkeypatch.setattr(module, "process_github_repository", github)
    monkeypatch.chdir(tmp_path)
    df = pd.DataFrame([dict(github_url=f"{ROOT}/bookworm/amd64/zlib1g", version=VERSION,
                            name="zlib1g", package_manager="deb", serial_number="001")])
    results = await (main.process_all_repos(None, df) if entry == "cli"
                     else api._process_repositories(None, df))
    assert len(results) == 1
    result = results[0]
    assert result["status"] == ("no_license_found" if failure else "success")
    assert result["input_url"] == df.iloc[0]["github_url"]
    assert result["package_manager"] == "deb"
    assert result["serial_number"] == "001"
    if not failure:
        assert result["license_files"] == metadata()
        assert result["license_type"] == "Zlib"
    github.assert_not_awaited()


@pytest.mark.parametrize("entry", ["cli", "api"])
@pytest.mark.parametrize("input_version", [OLD, None])
def test_excel_version_column_controls_native_output(monkeypatch, tmp_path, entry, input_version):
    import asyncio
    import io
    import api
    import main
    from fastapi.testclient import TestClient
    from openpyxl import load_workbook

    data = pages(None)
    link = (deb.build_copyright_urls(dict(vendor="debian", source_name="zlib", source_version=OLD))[0]
            if input_version else metadata())
    data[link] = DEP5.replace("Zlib", "Expat")
    mock_http(monkeypatch, data)
    monkeypatch.chdir(tmp_path)
    input_url = f"{ROOT}/bookworm/zlib1g"
    buffer = io.BytesIO()
    pd.DataFrame([dict(name="zlib1g", version=input_version, github_url=input_url,
                       package_manager="deb", serial_number="001")]).to_excel(buffer, index=False)
    if entry == "cli":
        monkeypatch.setattr(main, "initialize_api", AsyncMock(return_value=object()))
        (tmp_path / "input.xlsx").write_bytes(buffer.getvalue())
        asyncio.run(main.main_async())
        content = (tmp_path / "outputs/output_latest.xlsx").read_bytes()
    else:
        monkeypatch.setattr(api, "get_github_api", AsyncMock(return_value=object()))
        with TestClient(api.app) as client:
            response = client.post("/api/v1/analyze-and-download", files={
                "file": ("input.xlsx", buffer.getvalue(),
                         "application/vnd.openxmlformats-officedocument.spreadsheetml.sheet")})
        assert response.status_code == 200
        content = response.content
    wb = load_workbook(io.BytesIO(content))
    rows = list(wb["分析结果"].values)
    output = dict(zip(rows[0], rows[1]))
    wb.close()
    assert output["license_files"] == link
    assert output["concluded_license"] == "MIT"
    assert output["input_url"] == input_url
    assert output["serial_number"] == "001"
    assert output["package_manager"] == "deb"
