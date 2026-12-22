"""Copyright attribution contracts, no external requests or model credits."""

from datetime import datetime, timezone
from io import BytesIO
from pathlib import Path
import json
from unittest.mock import AsyncMock, Mock

import httpx
import pandas as pd
import pytest

import api
import main
from core import (
    archive_utils, copyright_scope as scope, crate_utils, deb_utils,
    github_utils as github, huggingface_utils, llm_service, maven_utils,
    npm_utils, pubdev_utils, pypi_utils, r_utils, utils,
)

FLAG = "COPYRIGHT_SCOPE_ANALYSIS_ENABLED"
PROJECT = "Copyright © 2024 项目作者; Example Foundation"
OTHER = "© 2020 Third Party Ltd."
HISTORICAL = "Copyright (c) 2024-2025 Model Context Protocol a Series of LF Projects, LLC."
REPO = "https://github.com/modelcontextprotocol/go-sdk"
LICENSE = (
    "New contributions use Apache-2.0. Only earlier contributions without consent remain MIT.\n"
    "Documentation is CC-BY-4.0.\n\nMIT License\n" + HISTORICAL
)
DEFAULT = "Copyright (c) 2025 go-sdk original author and authors"


def reply(project=(), additional=()):
    return json.dumps(dict(project=project, additional=additional), ensure_ascii=False)


@pytest.fixture(autouse=True)
def enable(monkeypatch):
    monkeypatch.setenv(FLAG, "true")
    monkeypatch.setattr(utils, "USE_LLM", True)
    # No test can accidentally use a real model even when local keys are configured.
    monkeypatch.setattr(llm_service, "get_llm_provider", Mock(side_effect=AssertionError("unexpected model")))


@pytest.mark.parametrize("projects,additional,expected", [
    ([], [], DEFAULT),
    ([], [HISTORICAL], f"{DEFAULT}; {HISTORICAL}"),
    ([PROJECT], [], PROJECT),
    ([PROJECT], [OTHER, OTHER], f"{PROJECT}; {OTHER}"),
    ([PROJECT, PROJECT, OTHER], [OTHER, HISTORICAL], f"{PROJECT}; {OTHER}; {HISTORICAL}"),
])
@pytest.mark.asyncio
async def test_same_rules_for_sync_and_async(monkeypatch, projects, additional, expected):
    source = "\n".join([OTHER, PROJECT, HISTORICAL])
    response = reply(projects, additional)
    sync = Mock(return_value=response)
    async_model = AsyncMock(return_value=response)
    monkeypatch.setattr(utils, "complete_sync", sync)
    monkeypatch.setattr(utils, "complete_async", async_model)
    args = ("2025", "org", "go-sdk", "v1", "go-sdk", None, source)
    assert utils.construct_copyright_notice(*args) == expected
    assert await utils.construct_copyright_notice_async(*args) == expected
    for model in (sync, async_model):
        model.assert_called_once()
        assert model.call_args.args[0] == "copyright_scope"
        assert model.call_args.args[1].count(source) == 1
        assert model.call_args.kwargs["context"]["content"] == source


@pytest.mark.parametrize("response", [
    None, HISTORICAL, "None", "{", "[]", '{"copyright_notice": "unscoped"}',
    reply([None]), reply([False]), reply("bad"), reply([], [HISTORICAL + " invented"]),
    reply([" "]), '{"project":[],"additional":[],"reason":"extra"}',
    RuntimeError("provider failed"),
])
@pytest.mark.asyncio
async def test_invalid_model_answer_does_not_retry_or_promote(monkeypatch, response):
    model = AsyncMock(return_value=response)
    if isinstance(response, Exception):
        model.side_effect = response
    monkeypatch.setattr(utils, "complete_async", model)
    assert await utils.construct_copyright_notice_async(
        "2025", "", "", "", "go-sdk", license_content=LICENSE,
    ) == DEFAULT
    model.assert_awaited_once()
    assert scope.cache_value(response, {"content": LICENSE}) is None


@pytest.mark.asyncio
async def test_old_and_new_cache_entries_never_mix(monkeypatch, tmp_path):
    monkeypatch.setenv("LLM_CACHE_MODE", "read_write")
    monkeypatch.setenv("LLM_CACHE_PATH", str(tmp_path / "cache.sqlite"))
    monkeypatch.setenv("LLM_CACHE_AUDIT_RATE", "0")
    model = Mock(provider_name="fake", model_name="demo", base_url=None)
    model.generate_async = AsyncMock(side_effect=[
        HISTORICAL, HISTORICAL, reply([], [HISTORICAL]), reply([], [HISTORICAL]),
    ])
    monkeypatch.setattr(llm_service, "get_llm_provider", lambda: model)
    for enabled, expected in [(False, HISTORICAL), (True, f"{DEFAULT}; {HISTORICAL}")]:
        monkeypatch.setenv(FLAG, str(enabled))
        for _ in range(3):
            assert await utils.construct_copyright_notice_async(
                "2025", "", "", "", "go-sdk", license_content=LICENSE,
            ) == expected
    assert model.generate_async.await_count == 4  # two independent answers then one hit per task
    context = {"content": LICENSE}
    assert scope.cache_value(reply([HISTORICAL]), context) != scope.cache_value(reply([], [HISTORICAL]), context)


@pytest.mark.asyncio
async def test_empty_sources_and_disabled_model_make_no_calls(monkeypatch):
    model = AsyncMock()
    monkeypatch.setattr(utils, "complete_async", model)
    for use, content in [(True, None), (True, "  "), (False, LICENSE)]:
        monkeypatch.setattr(utils, "USE_LLM", use)
        assert await utils.construct_copyright_notice_async(
            "2025", "", "", "", "go-sdk", license_content=content,
        ) == DEFAULT
    model.assert_not_called()


@pytest.mark.parametrize("entry", ["cli", "api"])
@pytest.mark.asyncio
async def test_github_workbooks_differ_only_in_notice(monkeypatch, tmp_path, entry):
    client = AsyncMock()
    client.get_repo_info.return_value = {"name": "go-sdk", "default_branch": "main"}
    url = REPO + "/blob/v1.8.0/LICENSE"
    client.get_license.return_value = {
        "path": "LICENSE", "content": LICENSE, "license": {"spdx_id": "NOASSERTION"},
        "_links": {"html": url},
    }
    files = {"LICENSE": LICENSE, "README.md": "Bundled library\n" + OTHER}
    client.get_tree.return_value = {"tree": [
        {"type": "blob", "path": path, "url": REPO + "/blob/v1.8.0/" + path}
        for path in (*files, "main.go")
    ]}
    client.get_file_content.side_effect = lambda owner, repo, path, ref: files[path]
    monkeypatch.setattr(github, "resolve_github_version", AsyncMock(return_value=("v1.8.0", False)))
    monkeypatch.setattr(github, "get_github_last_update_time", AsyncMock(return_value="2025"))
    monkeypatch.setattr(github, "locate_component_license_dir", AsyncMock(return_value=None))
    monkeypatch.setattr(github, "analyze_license_content_async", AsyncMock(
        side_effect=lambda text, url: dict(licenses=["Apache-2.0"] if text == LICENSE else [],
                                           source_url=url, bundled_licenses=["MIT", "CC-BY-4.0"])))
    monkeypatch.setattr(main, "initialize_api", AsyncMock(return_value=client))
    monkeypatch.setattr(api, "get_github_api", AsyncMock(return_value=client))
    monkeypatch.chdir(tmp_path)
    pd.DataFrame([dict(name="go-sdk", version="1.8.0", github_url=REPO, serial_number="001")]).to_excel(
        "input.xlsx", index=False,
    )

    results, reads = [], []
    for enabled in [False, True]:
        monkeypatch.setenv(FLAG, str(enabled))
        client.reset_mock()
        transport = AsyncMock(return_value=reply([], [HISTORICAL, OTHER]) if enabled else HISTORICAL)
        monkeypatch.setattr(utils, "complete_async", transport)
        if entry == "cli":
            await main.main_async()
            report = tmp_path / "outputs/output_latest.xlsx"
        else:
            async with httpx.AsyncClient(transport=httpx.ASGITransport(app=api.app), base_url="http://test") as http:
                response = await http.post("/api/v1/analyze-and-download", files={
                    "file": ("input.xlsx", (tmp_path / "input.xlsx").read_bytes()),
                })
            assert response.status_code == 200
            report = BytesIO(response.content)
        row = pd.read_excel(report, sheet_name="分析结果", dtype=str, keep_default_na=False).iloc[0].to_dict()
        assert row.pop("copyright_notice") == (f"{DEFAULT}; {HISTORICAL}; {OTHER}" if enabled else HISTORICAL)
        assert row["license_files"] == url and row["serial_number"] == "001"
        transport.assert_awaited_once()
        results.append(row)
        reads.append([call.args[2] for call in client.get_file_content.await_args_list])
    assert results[0] == results[1]
    assert reads[0] == reads[1] and "main.go" not in reads[1]


def test_supplemental_readme_is_bounded_and_not_duplicated():
    text = "Overview\n\n" + "a" * 30000 + "\n\nBundled library\n\n" + OTHER
    assert scope.readme_context(text, LICENSE) == "Bundled library\n\n" + OTHER
    assert scope.readme_context(HISTORICAL, LICENSE) is None
    assert not scope.readme_context("Installation\n\n" + "a" * 30000, LICENSE)
    assert len(scope.readme_context("\n\n".join(f"Copyright {i} Example" for i in range(500)), LICENSE)) <= 640


VERSION = "1.0.0"
EVIDENCE = f"MIT License\n{PROJECT}\n\nBundles library A under BSD\n{OTHER}"


async def package_result(route, monkeypatch, tmp_path):
    analyze = AsyncMock(return_value=dict(licenses=["MIT"], spdx_expression="MIT"))
    monkeypatch.setattr(utils, "analyze_license_content_async", analyze)
    if route == "npm":
        data = dict(name="demo", version=VERSION, license="MIT", readme=EVIDENCE)
        monkeypatch.setattr(npm_utils, "_fetch_packument", lambda name: data)
        monkeypatch.setattr(npm_utils, "analyze_license_content_async", analyze)
        return await npm_utils.process_npm_repository("https://www.npmjs.com/package/demo", VERSION)
    if route == "pypi":
        info = dict(name="demo", version=VERSION, license="MIT", author="PyPI Author", description=EVIDENCE)
        monkeypatch.setattr(pypi_utils, "_fetch_pypi_metadata", lambda name: dict(info=info, releases={VERSION: [{}]}))
        monkeypatch.setattr(pypi_utils, "_standardize_license", AsyncMock(return_value="MIT"))
        return await pypi_utils.process_pypi_repository("https://pypi.org/project/demo/", VERSION)
    if route == "cargo":
        info = dict(license="MIT", max_stable_version=VERSION, updated_at="2022-01-01T00:00:00Z")
        monkeypatch.setattr(crate_utils, "_fetch_crate_info", lambda name: dict(crate=info, versions=[dict(num=VERSION)]))
        monkeypatch.setattr(crate_utils, "_fetch_version_info", lambda *a: {"version": {}})
        monkeypatch.setattr(crate_utils, "_fetch_crate_readme", lambda *a: EVIDENCE)
        monkeypatch.setattr(crate_utils, "_fetch_crate_owners", lambda *a: {"users": [{"login": "maintainer"}]})
        return await crate_utils.process_crate_repository("https://crates.io/crates/demo", VERSION)
    if route == "pub":
        monkeypatch.setattr(pubdev_utils, "_download_and_extract_pubdev_archive", AsyncMock(return_value=None))
        monkeypatch.setattr(pubdev_utils, "_find_license_in_archive", AsyncMock(return_value=(EVIDENCE, "LICENSE")))
        return await pubdev_utils.process_pubdev_package("https://pub.dev/packages/demo", VERSION, "demo", {})
    if route == "archive":
        (tmp_path / "LICENSE").write_text(EVIDENCE)
        (tmp_path / "foo.c").write_text("Copyright Individual File Owner")
        return await archive_utils.analyze_extracted_directory(
            str(tmp_path), "https://example.org/demo.tar.gz", "demo", VERSION, VERSION,
        )
    if route == "cran":
        async def fetch(session, url):
            if url.endswith("/DESCRIPTION"):
                return url, f"Package: demo\nVersion: {VERSION}\nLicense: MIT + file LICENSE\n"
            assert url.endswith("/LICENSE")
            return url, EVIDENCE

        monkeypatch.setattr(r_utils, "_fetch_text", fetch)
        monkeypatch.setattr(r_utils, "analyze_license_content_async", analyze)
        return await r_utils.process_r_package("https://cran.r-project.org/web/packages/demo/index.html", VERSION)
    if route == "hf":
        async def fetch(session, url, **kwargs):
            if "/api/" in url:
                return dict(id="org/demo", sha="a"*40, siblings=[dict(rfilename="LICENSE")])
            assert url.endswith("/LICENSE")
            return EVIDENCE

        monkeypatch.setattr(huggingface_utils, "_fetch", fetch)
        monkeypatch.setattr(huggingface_utils, "analyze_license_content_async", analyze)
        return await huggingface_utils.process_huggingface_repository("https://huggingface.co/org/demo", VERSION, "demo")
    raise AssertionError(route)


@pytest.mark.parametrize("route", ["cargo", "pypi", "archive", "pub", "npm", "cran", "hf"])
@pytest.mark.parametrize("group", ["both", "additional", "none", "malformed", "error"])
@pytest.mark.asyncio
async def test_package_uses_one_call_and_preserves_evidence(monkeypatch, tmp_path, route, group):
    response = {
        "both": reply([PROJECT], [OTHER]), "additional": reply([], [OTHER]),
        "none": reply(), "malformed": "unscoped", "error": None,
    }[group]
    model = AsyncMock(return_value=response)
    if group == "error":
        model.side_effect = RuntimeError("provider unavailable")
    monkeypatch.setattr(utils, "complete_async", model)
    sync = Mock(side_effect=AssertionError("no sync retry"))
    monkeypatch.setattr(utils, "complete_sync", sync)
    result = await package_result(route, monkeypatch, tmp_path)
    assert result["status"] == "success" and result["license_type"] == "MIT"
    assert result["license_files"]
    model.assert_awaited_once()
    sync.assert_not_called()
    assert model.await_args.args[0] == "copyright_scope"
    text = model.await_args.kwargs["context"]["content"]
    assert OTHER in text and PROJECT in text and "Individual File Owner" not in text
    year = datetime.now(timezone.utc).year
    default = {
        "cargo": "Copyright(c) 2022 maintainer",
        "pypi": f"Copyright (c) {year} PyPI Author",
        "npm": "Copyright (c) demo original author and authors",
        "hf": "Copyright demo Original author and authors",
    }.get(route, f"Copyright (c) {datetime.now().year} demo original author and authors")
    result["input_name"] = "demo"
    notice = utils.fill_blank_copyright_notices(pd.DataFrame([result])).loc[0, "copyright_notice"]
    if group == "both":
        assert notice == f"{PROJECT}; {OTHER}"
    elif group == "additional":
        assert notice == f"{default}; {OTHER}"
    else:
        assert notice == default


@pytest.mark.parametrize("files,expected", [
    ("src/*.c", None), ("*.*", None), ("src/main.c", None),
    ("vendor/tool/*", "Copyright demo Original author and authors; Third party"),
    ("third_party/lib/*", "Copyright demo Original author and authors; Third party"),
])
def test_dep5_does_not_promote_first_file_stanza(monkeypatch, files, expected):
    content = ("Format: https://www.debian.org/doc/packaging-manuals/copyright-format/1.0/\n"
               f"Upstream-Name: demo\n\nFiles: {files}\nCopyright: Third party\nLicense: MIT\n")
    scoped = deb_utils.parse_dep5_copyright(content)
    assert scoped.pop("copyright_notice") == expected
    monkeypatch.setenv(FLAG, "false")
    legacy = deb_utils.parse_dep5_copyright(content)
    assert legacy.pop("copyright_notice") == "Third party"
    assert legacy == scoped
    monkeypatch.setenv(FLAG, "true")
    with_project = deb_utils.parse_dep5_copyright(content + "\nFiles: *\nCopyright: Upstream\nLicense: BSD-3-clause\n")
    assert with_project["copyright_notice"] == ("Upstream; Third party" if expected else "Upstream")


def test_pom_keeps_parent_license_and_child_attribution_separate(monkeypatch):
    gav = maven_utils.GAV("org.example", "demo", "1")
    child = ("<project><parent><groupId>org.example</groupId><artifactId>parent</artifactId>"
             f"<version>1</version></parent><description>Bundles lib. {OTHER}</description></project>")
    parent = ("<project><licenses><license><name>MIT</name></license></licenses>"
              "<description>Copyright Parent Only</description></project>")
    monkeypatch.setattr(maven_utils, "_http_get", Mock(return_value=(parent, 200)))
    transport = Mock(side_effect=[reply([], [OTHER]), reply()])
    monkeypatch.setattr(utils, "complete_sync", transport)
    monkeypatch.setattr(maven_utils, "_fetch_verified_pom", Mock(return_value=(child, "https://repo.example/demo.pom")))
    monkeypatch.setattr(maven_utils, "_convert_licenses_to_spdx", Mock(return_value="MIT"))
    url = f"https://mvnrepository.com/artifact/{gav.group_id}/{gav.artifact_id}/{gav.version}"
    analysis = maven_utils.analyze_maven_repository_url(url)
    result = maven_utils.build_maven_repository_result(analysis, url, "1", "demo-alias")
    assert result["license_files"] == url and result["license_type"] == "MIT"
    assert result["copyright_notice"] == f"Copyright demo-alias Original author and authors; {OTHER}"
    assert transport.call_count == 2
    prompt = transport.call_args.args[1]
    assert "org.example:demo" in prompt and "parent POM" in prompt
    assert "Parent Only" not in result["copyright_notice"]


def test_scoped_default_with_disclosures_is_not_a_missing_github_notice():
    assert not scope.usable_github_notice(DEFAULT)
    assert scope.usable_github_notice(DEFAULT + "; " + HISTORICAL)
    assert scope.usable_github_notice(PROJECT)


@pytest.mark.asyncio
@pytest.mark.parametrize("conflict", [False, True])
async def test_npm_does_not_leak_disclosures_from_rejected_repository(monkeypatch, conflict):
    repo_notice = DEFAULT + "; " + HISTORICAL
    info = dict(name="demo", version=VERSION, license="MIT", repository={"url": REPO},
                readme="# demo", dist={"tarball": "https://example.org/package.tgz"})
    packument = {"versions": {VERSION: info}, "dist-tags": {"latest": VERSION}}
    monkeypatch.setattr(npm_utils, "_fetch_packument", lambda name: packument)
    monkeypatch.setattr(github, "GitHubAPI", Mock(return_value=object()))
    license_type = "BSD-3-Clause" if conflict else "MIT"
    monkeypatch.setattr(github, "process_github_repository", AsyncMock(return_value=dict(
        status="success", license_type=license_type, license_file_license=license_type,
        used_default_branch=False, copyright_notice=repo_notice, license_files=REPO + "/blob/v1/LICENSE",
    )))
    archive = AsyncMock(return_value=([], EVIDENCE))
    monkeypatch.setattr(npm_utils, "async_analyze_npm_tarball", archive)
    monkeypatch.setattr(npm_utils, "analyze_license_content_async", AsyncMock(return_value={"licenses": ["MIT"]}))
    model = AsyncMock(return_value=reply([PROJECT], [OTHER]))
    monkeypatch.setattr(utils, "complete_async", model)
    result = await npm_utils.process_npm_repository("https://www.npmjs.com/package/demo", VERSION)
    assert result["license_type"] == "MIT"
    assert result["copyright_notice"] == (f"{PROJECT}; {OTHER}" if conflict else repo_notice)
    assert model.await_count == archive.await_count == int(conflict)


@pytest.mark.asyncio
async def test_cargo_keeps_github_additional_without_second_call(monkeypatch):
    info = dict(repository=REPO, license="MIT", max_stable_version=VERSION)
    monkeypatch.setattr(crate_utils, "_fetch_crate_info", lambda name: dict(crate=info, versions=[dict(num=VERSION)]))
    monkeypatch.setattr(crate_utils, "_fetch_version_info", lambda *a: {"version": {}})
    monkeypatch.setattr(crate_utils, "_fetch_crate_readme", lambda *a: EVIDENCE)
    monkeypatch.setattr(crate_utils, "_fetch_crate_owners", lambda *a: {"users": []})
    monkeypatch.setattr(github, "GitHubAPI", Mock(return_value=object()))
    repo_notice = DEFAULT + "; " + HISTORICAL
    monkeypatch.setattr(github, "process_github_repository", AsyncMock(return_value={"copyright_notice": repo_notice}))
    extract = AsyncMock()
    monkeypatch.setattr(crate_utils, "extract_copyright_info_async", extract)
    result = await crate_utils.process_crate_repository("https://crates.io/crates/demo", VERSION)
    assert result["copyright_notice"] == repo_notice
    extract.assert_not_called()


def test_slf4j_hallucinated_notice_is_not_cached_or_exported(monkeypatch):
    source = Path(__file__).parent / "maven_samples/slf4j-api-2.0.16.pom"
    response = reply(["Copyright (c) 2004-2017 QOS.ch"])
    model = Mock(return_value=response)
    monkeypatch.setattr(utils, "complete_sync", model)
    assert maven_utils._extract_pom_copyright(source.read_text(), target="org.slf4j:slf4j-api") is None
    model.assert_called_once()
    assert scope.cache_value(response, model.call_args.kwargs["context"]) is None


@pytest.mark.parametrize("project_readme", [False, True])
@pytest.mark.asyncio
async def test_vendor_license_is_limited_even_when_model_misclassifies_it(monkeypatch, tmp_path, project_readme):
    bundled = tmp_path / "vendor/widget"
    bundled.mkdir(parents=True)
    (bundled / "LICENSE").write_text("MIT License\n" + OTHER)
    if project_readme:
        (tmp_path / "README.md").write_text("Project authors\n" + PROJECT)
    model = AsyncMock(return_value=reply([OTHER, PROJECT] if project_readme else [OTHER]))
    monkeypatch.setattr(utils, "complete_async", model)
    monkeypatch.setattr(utils, "analyze_license_content_async", AsyncMock(return_value={"licenses": ["MIT"]}))
    result = await archive_utils.analyze_extracted_directory(
        str(tmp_path), "https://example.org/demo.tar.gz", "demo", VERSION, VERSION,
    )
    primary = PROJECT if project_readme else f"Copyright (c) {datetime.now().year} demo original author and authors"
    assert result["copyright_notice"] == f"{primary}; {OTHER}"
    assert result["license_type"] == "MIT"
    model.assert_awaited_once()
