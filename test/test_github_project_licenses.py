"""Regression coverage for same-version, project-scoped multi-file licenses."""

from io import BytesIO
import json
from unittest.mock import AsyncMock

import httpx
import pandas as pd
import pytest

import api
import main
from core import github_license, github_utils as gh
from core.llm_policies import POLICIES

REPO = "https://github.com/facebook/rocksdb"
REF = "v9.10.0"
GPL = "GPL-2.0-only"
APACHE = "Apache-2.0"
CHOICE = f"{GPL} OR {APACHE}"
README = "## License\nChoose GPLv2 (COPYING) or Apache 2.0 (LICENSE.Apache)."
FILES = {"README.md": README, "COPYING": "GPL text", "LICENSE.Apache": "Apache text",
         "LICENSE.leveldb": "BSD text", "docs/LICENSE-DOCUMENTATION": "Docs text"}


def selection(paths=("COPYING", "LICENSE.Apache"), relation="OR"):
    return json.dumps({"primary_license_paths": list(paths), "license_relationship": relation,
                       "confidence": 0.95, "reasoning": "README references the two files"})


def declaration(relation="OR"):
    return {"licenses": [GPL, APACHE], "spdx_expression": f"{GPL} {relation} {APACHE}",
            "license_relationship": relation, "explanations": README, "bundled_licenses": []}


@pytest.fixture
def repo(monkeypatch):
    client = AsyncMock()
    client.get_repo_info.return_value = {"name": "rocksdb", "default_branch": "main"}
    client.get_license.return_value = {
        "path": "COPYING", "content": "GPL text", "license": {"spdx_id": "NOASSERTION"},
        "_links": {"html": f"{REPO}/blob/{REF}/COPYING"},
    }
    files = dict(FILES)

    async def tree(owner, repo, ref):
        assert ref == REF
        return {"tree": [{"type": "blob", "path": path, "url": f"https://api.github.com/repos/{owner}/{repo}/git/blobs/abc"}
                         for path in files] + [{"type": "tree", "path": "third-party"}]}

    async def fetch(owner, repo, path, ref):
        assert ref == REF
        content = files[path]
        if isinstance(content, Exception):
            raise content
        return content

    analyses = {"GPL text": GPL, "Apache text": APACHE, "BSD text": "BSD-3-Clause", README: declaration()}

    async def analyze(content, url):
        value = analyses[content]
        if isinstance(value, dict):
            return dict(value, source_url=url)
        return {"licenses": [value], "spdx_expression": value, "source_url": url}

    client.get_tree.side_effect = tree
    client.get_file_content.side_effect = fetch
    monkeypatch.setattr(gh, "USE_LLM", True)
    monkeypatch.setattr(gh, "resolve_github_version", AsyncMock(return_value=(REF, False)))
    monkeypatch.setattr(gh, "get_github_last_update_time", AsyncMock(return_value="2024"))
    monkeypatch.setattr(gh, "construct_copyright_notice_async", AsyncMock(return_value="Copyright 2024"))
    monkeypatch.setattr(gh, "analyze_license_content_async", AsyncMock(side_effect=analyze))
    monkeypatch.setattr(gh, "locate_component_license_dir", AsyncMock(return_value=None))
    monkeypatch.setattr(gh, "complete_sync", lambda *a, **kw: '{"primary_license_path": "COPYING"}')
    monkeypatch.setattr(github_license, "complete_async", AsyncMock(return_value=selection()))
    monkeypatch.setattr(api, "get_github_api", AsyncMock(return_value=client))
    monkeypatch.setattr(main, "initialize_api", AsyncMock(return_value=client))
    return client, files, analyses


@pytest.mark.asyncio
@pytest.mark.parametrize("name", ["RocksDB", None])
@pytest.mark.parametrize("entry", ["api", "cli"])
async def test_rocksdb_workbook(repo, name, entry, tmp_path, monkeypatch):
    client, _, _ = repo
    row = {"github_url": REPO, "version": "9.10.0", "serial_number": "0034"}
    if name:
        row["name"] = name
    monkeypatch.chdir(tmp_path)
    pd.DataFrame([row]).to_excel("input.xlsx", index=False)
    if entry == "api":
        async with httpx.AsyncClient(transport=httpx.ASGITransport(app=api.app), base_url="http://test") as http:
            resp = await http.post("/api/v1/analyze-and-download",
                                   files={"file": ("input.xlsx", (tmp_path / "input.xlsx").read_bytes())})
        assert resp.status_code == 200
        report = BytesIO(resp.content)
    else:
        await main.main_async()
        report = tmp_path / "outputs" / "output_latest.xlsx"

    result = pd.read_excel(report, sheet_name="分析结果", dtype={"serial_number": str}).iloc[0]
    assert result.serial_number == "0034"
    assert result.resolved_version == REF
    assert result.readme_license == result.license_file_license == result.license_type == CHOICE
    assert result.concluded_license == f"({CHOICE}) AND Others"
    assert result.concluded_license_semicolon == f"{APACHE} AND Others"
    assert result.risk_level == "低风险"
    assert not result.has_license_conflict
    assert result.license_files == f"{REPO}/blob/{REF}/README.md#license"
    assert result.license_text == "GPL text\n\nApache text"
    assert all(f"{REPO}/blob/{REF}/{path}" in result.license_analysis for path in ("COPYING", "LICENSE.Apache"))
    assert [call.args[2] for call in client.get_file_content.await_args_list] == ["README.md", "COPYING", "LICENSE.Apache"]
    assert [call.args[0] for call in gh.analyze_license_content_async.await_args_list] == ["GPL text", README, "Apache text"]
    assert gh.construct_copyright_notice_async.await_args.args[-1] == "GPL text"
    prompt = github_license.complete_async.await_args.args[1]
    assert CHOICE in prompt and README in prompt
    assert "LICENSE-DOCUMENTATION" not in prompt


@pytest.mark.asyncio
async def test_and_is_not_converted_to_a_choice(repo):
    client, _, analyses = repo
    analyses[README] = declaration("AND")
    github_license.complete_async.return_value = selection(relation="AND")
    result = await gh.process_github_repository(client, REPO, "9.10.0")
    assert result["license_type"] == f"{GPL} AND {APACHE}"
    assert not result["has_license_conflict"]
    assert api._generate_output([result]).iloc[0].risk_level == "高风险;低风险"


@pytest.mark.asyncio
@pytest.mark.parametrize("case", ["missing", "empty", "timeout", "mismatch", "duplicate", "qualifier",
                                  "wrong_operator", "unlisted", "malformed", "low_confidence", "selector_failure"])
async def test_incomplete_evidence_preserves_the_confirmed_file(repo, case):
    client, files, analyses = repo
    selector = github_license.complete_async
    if case == "missing":
        del files["LICENSE.Apache"]
    elif case in ("empty", "timeout"):
        files["LICENSE.Apache"] = "" if case == "empty" else TimeoutError()
    elif case in ("mismatch", "duplicate"):
        analyses["Apache text"] = GPL if case == "duplicate" else "MIT"
    elif case == "qualifier":
        analyses["GPL text"] = "GPL-2.0-or-later"
    elif case == "wrong_operator":
        selector.return_value = selection(relation="AND")
    elif case == "unlisted":
        selector.return_value = selection(["COPYING", "../LICENSE"])
    elif case == "malformed":
        selector.return_value = "unparseable"
    elif case == "low_confidence":
        selector.return_value = selection().replace("0.95", "0.1")
    elif case == "selector_failure":
        selector.side_effect = TimeoutError()
    result = await gh.process_github_repository(client, REPO, "9.10.0", name="RocksDB")
    assert result["status"] == "success"
    assert result["license_type"] == result["license_file_license"] == analyses["GPL text"]
    assert result["license_files"].endswith("/COPYING")
    assert result["has_license_conflict"]
    assert "Incomplete" in result["license_determination_reason"]
    assert result["license_text"] == "GPL text"
    assert not any(".." in call.args[2] for call in client.get_file_content.await_args_list)


@pytest.mark.asyncio
@pytest.mark.parametrize("readme, conflict", [(GPL, False), ("MIT", True), (None, False)])
async def test_single_or_absent_readme_does_not_create_alternatives(repo, readme, conflict):
    client, files, analyses = repo
    if readme:
        analyses[README] = readme
    else:
        del files["README.md"]
    result = await gh.process_github_repository(client, REPO, "9.10.0", name="RocksDB")
    assert result["license_type"] == GPL
    assert result["has_license_conflict"] is conflict
    assert result["license_text"] == "GPL text"
    github_license.complete_async.assert_not_awaited()


@pytest.mark.asyncio
@pytest.mark.parametrize("case", ["bundled", "component", "font", "nested_readme", "mismatched_relation"])
async def test_scope_and_relationship_boundaries(repo, case):
    client, files, analyses = repo
    if case == "bundled":
        analyses[README]["bundled_licenses"] = [APACHE]
    elif case == "component":
        gh.locate_component_license_dir.return_value = "packages/lib"
        files["packages/lib/LICENSE"] = "BSD text"
    elif case == "nested_readme":
        files["vendor/x/README.md"] = files.pop("README.md")
    elif case == "mismatched_relation":
        analyses[README]["license_relationship"] = "AND"
    result = await gh.process_github_repository(
        client, REPO, "9.10.0", name="lib" if case == "component" else "RocksDB", font_mode=case == "font",
    )
    assert result["license_type"] == ("BSD-3-Clause" if case == "component" else GPL)
    assert not result["has_license_conflict"]
    github_license.complete_async.assert_not_awaited()
    assert not any(call.args[2] == "LICENSE.Apache" for call in client.get_file_content.await_args_list)


@pytest.mark.asyncio
@pytest.mark.parametrize("case", ["tree", "readme", "both_files"])
async def test_optional_lookups_cannot_erase_existing_license(repo, case):
    client, files, _ = repo
    if case == "tree":
        client.get_tree.side_effect = TimeoutError()
    elif case == "readme":
        files["README.md"] = TimeoutError()
    elif case == "both_files":
        files["COPYING"] = files["LICENSE.Apache"] = TimeoutError()
    result = await gh.process_github_repository(client, REPO, "9.10.0")
    assert result["status"] == "success" and result["license_type"] == GPL
    assert result["has_license_conflict"] is (case == "both_files")


def test_project_selector_cache_must_match_scope_and_relationship():
    policy = POLICIES["github_project_license_selector"]
    context = {"candidates": ["COPYING", "LICENSE.Apache"], "relationship": "OR", "max_files": 2}
    assert policy.validate(selection(), context)
    assert not policy.validate(selection(["COPYING", "COPYING"]), context)
    assert not policy.validate(selection(["COPYING", "docs/LICENSE-DOCUMENTATION"]), context)
    assert not policy.validate(selection(relation="AND"), context)
    assert not policy.validate('{"primary_license_path": "COPYING"}', context)


@pytest.mark.parametrize("bad_expr", [
    "MIT OR GPL-2.0-only AND Apache-2.0", "GPL-2.0-only OR Apache-2.0 WITH",
    "GPL-2.0-only OR GPL-2.0-only", "GPL-2.0-only OR NOASSERTION",
])
def test_do_not_flatten_ambiguous_or_invalid_expressions(bad_expr):
    assert github_license.project_declaration(dict(declaration(), spdx_expression=bad_expr)) is None


@pytest.mark.asyncio
async def test_reversed_selection_preserves_both_licenses_and_original_copyright_source(repo):
    client, _, _ = repo
    github_license.complete_async.return_value = selection(["LICENSE.Apache", "COPYING"])
    result = await gh.process_github_repository(client, REPO, "9.10.0", name="RocksDB")
    assert result["license_type"] == CHOICE
    assert not result["has_license_conflict"]
    assert gh.construct_copyright_notice_async.await_args.args[-1] == "GPL text"
    assert [item["path"] for item in result["license_analysis"]["license_file_evidence"]] == [
        "COPYING", "LICENSE.Apache"
    ]


@pytest.mark.asyncio
async def test_only_one_selected_file_is_not_confirmation(repo):
    client, _, _ = repo
    github_license.complete_async.return_value = selection(["COPYING"])
    result = await gh.process_github_repository(client, REPO, "9.10.0", name="RocksDB")
    assert result["has_license_conflict"]
    assert result["license_type"] == GPL


@pytest.mark.asyncio
async def test_api_license_not_required_to_verify_the_files(repo):
    client, files, _ = repo
    client.get_license.return_value = None
    del files["LICENSE.leveldb"]
    del files["docs/LICENSE-DOCUMENTATION"]
    result = await gh.process_github_repository(client, REPO, "9.10.0")
    assert result["license_type"] == CHOICE
    assert result["license_files"].endswith("README.md#license")
    assert not result["has_license_conflict"]


@pytest.mark.asyncio
async def test_no_readme_and_no_name_retains_original_api_license(repo):
    client, files, _ = repo
    del files["README.md"]
    result = await gh.process_github_repository(client, REPO, "9.10.0")
    assert result["license_type"] == GPL
    assert result["license_files"].endswith("/COPYING")
    client.get_file_content.assert_not_awaited()
    github_license.complete_async.assert_not_awaited()


@pytest.mark.asyncio
async def test_with_exception_requires_exact_support(repo):
    client, _, analyses = repo
    term = "GPL-2.0-only WITH Classpath-exception-2.0"
    analyses[README]["spdx_expression"] = f"{term} OR Apache-2.0"
    result = await gh.process_github_repository(client, REPO, "9.10.0")
    assert result["license_type"] == GPL and result["has_license_conflict"]
    analyses["GPL text"] = {"licenses": [GPL], "spdx_expression": term}
    result = await gh.process_github_repository(client, REPO, "9.10.0")
    assert result["license_type"] == analyses[README]["spdx_expression"]
    assert not result["has_license_conflict"]
