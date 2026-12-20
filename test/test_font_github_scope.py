"""Font evidence must stay within the requested family and ref."""

from io import BytesIO
from unittest.mock import AsyncMock

import httpx
import pandas as pd
import pytest

import api
import main
from core import font_utils as font, github_utils as gh, utils

GOOGLE = "https://github.com/google/fonts"
REPO = "https://github.com/example/packages"
NOTICE = "Copyright 2017, The Mozilla Foundation"
OFL = NOTICE + "\n\nSIL OPEN FONT LICENSE Version 1.1"
META = 'license: "OFL"\n  copyright: "Copyright other attribution"'
FAMILY = "ofl/zillaslabhighlight"


def family_client(monkeypatch, files, notice=NOTICE):
    async def copyright_model(task, prompt, **kwargs):
        assert task == "copyright_analysis"
        content = kwargs["context"]["content"]
        if notice in content:
            return notice
        if 'Copyright A, with Reserved Font Name "Family"' in content:
            return 'Copyright A, with Reserved Font Name "Family"'
        return "None"

    monkeypatch.setattr(utils, "complete_async", copyright_model)
    client = AsyncMock()
    client._make_request.return_value = [
        {"name": name, "type": "file"} for name in files if "/" not in name
    ]

    async def read(owner, repo, path, ref):
        assert (owner, repo) == ("google", "fonts")
        return files[path.split("/")[-1]]

    client.get_file_content.side_effect = read
    for module, method in [(gh, "process_github_repository"), (font, "_github_readme_font_license")]:
        monkeypatch.setattr(module, method, AsyncMock(side_effect=AssertionError("escaped font directory")))
    return client


@pytest.mark.asyncio
@pytest.mark.parametrize("mode", ["api", "cli"])
@pytest.mark.parametrize("notice", [NOTICE, "Copyright 2017, Example Studio,\nwith Reserved Font Name 'Example'.\n© 2018 Second Studio"])
async def test_zilla_workbook_preserves_family_order_and_metadata(mode, notice, monkeypatch, tmp_path):
    source = OFL.replace(NOTICE, notice)
    client = family_client(monkeypatch, {"OFL.txt": source, "METADATA.pb": META, "article/images-license.txt": "MIT"}, notice)
    monkeypatch.setattr(api, "get_github_api", AsyncMock(return_value=client))
    monkeypatch.setattr(main, "initialize_api", AsyncMock(return_value=client))
    monkeypatch.chdir(tmp_path)
    urls = [f"{GOOGLE}/tree/main/{FAMILY}", f"{GOOGLE}/blob/main/{FAMILY}/OFL.txt"]
    pd.DataFrame({"name": ["Zilla Slab Highlight"] * 2, "version": ["无"] * 2,
                  "package_manager": ["cargo"] * 2, "serial_number": ["0001", "0002"],
                  "github_url": urls}).to_excel("input.xlsx", index=False)
    if mode == "api":
        async with httpx.AsyncClient(transport=httpx.ASGITransport(app=api.app), base_url="http://test") as http:
            resp = await http.post("/api/v1/analyze-and-download", data={"font": "true"},
                                   files={"file": ("input.xlsx", (tmp_path / "input.xlsx").read_bytes())})
            assert resp.status_code == 200
            output = BytesIO(resp.content)
    else:
        await main.main_async(font_mode=True)
        output = "outputs/output_latest.xlsx"
    result = pd.read_excel(output, dtype=str)
    assert result["input_url"].tolist() == urls
    assert result["serial_number"].tolist() == ["0001", "0002"]
    assert result["package_manager"].tolist() == ["cargo"] * 2
    assert result["concluded_license"].tolist() == ["OFL-1.1"] * 2
    assert result["license_files"].tolist() == [urls[1]] * 2
    assert result["copyright_notice"].tolist() == [notice] * 2
    assert result["license_text"].tolist() == [source] * 2
    gh.process_github_repository.assert_not_awaited()


@pytest.mark.asyncio
@pytest.mark.parametrize("family,filename,code,expected", [
    ("ofl/savate", "OFL.txt", "OFL", "OFL-1.1"),
    ("ufl/ubuntu", "UFL.txt", "UFL", "Ubuntu Font License 1.0"),
    ("ufl/ubuntusans", "LICENCE.txt", "UFL", "Ubuntu Font License 1.0"),
    ("apache/example", "LICENSE.txt", "APACHE2", "Apache-2.0"),
    ("apache/jsmathcmr10", None, "APACHE2", "Apache-2.0"),
])
async def test_metadata_copyright_and_exact_evidence(monkeypatch, family, filename, code, expected):
    metadata = f'license: "{code}"\n' + r'copyright: "Copyright A, with Reserved Font Name \"Family\""'
    files = {"METADATA.pb": metadata}
    if filename:
        files[filename] = 'License terms\n"Font Software" refers to files released by the Copyright Holder'
    client = family_client(monkeypatch, files)
    url = f"{GOOGLE}/tree/v1.2/{family}"
    result = await font.process_font_entry(client, "Example", "irrelevant", url)
    assert result["license_type"] == expected
    assert result["license_files"] == f"{GOOGLE}/blob/v1.2/{family}/{filename or 'METADATA.pb'}"
    assert result["license_text"] == files.get(filename)
    assert result["copyright_notice"] == 'Copyright A, with Reserved Font Name "Family"'
    client._make_request.assert_awaited_once_with(f"/repos/google/fonts/contents/{family}", params={"ref": "v1.2"})
    assert all(c.args[2].startswith(family + "/") and c.args[3] == "v1.2"
               for c in client.get_file_content.await_args_list)


@pytest.mark.asyncio
@pytest.mark.parametrize("files,expected", [
    ({}, "not_found"), ({"article/images-license.txt": "MIT", "file.ttf": "binary"}, "skipped"),
    ({"OFL.txt": None}, "error"), ({"METADATA.pb": 'name: "Example"'}, "error"),
    ({"OFL.txt": "", "METADATA.pb": META}, "success"),
])
async def test_missing_evidence_never_uses_root_or_another_family(monkeypatch, files, expected):
    client = family_client(monkeypatch, files)
    result = await font.process_font_entry(client, "Example", None, f"{GOOGLE}/tree/main/ofl/example")
    assert result["status"] == expected
    if expected == "success":
        assert result["license_files"].endswith("/ofl/example/METADATA.pb")
        assert not result["license_text"]
    else:
        assert not result["license_files"] and not result["license_type"]
    client._make_request.assert_awaited_once()
    gh.process_github_repository.assert_not_awaited()
    font._github_readme_font_license.assert_not_awaited()


@pytest.mark.parametrize("url", [GOOGLE, GOOGLE + "/tree/main/ofl", GOOGLE + "/tree/main/tools/foo",
                                 GOOGLE + "/blob/main/ofl/example/article/images-license.txt",
                                 REPO + "/tree/main/ofl/example", GOOGLE + "-fork/tree/main/ofl/example"])
def test_unrelated_urls_keep_github_routing(url):
    assert font.classify_font_source(url) == "github"


def repo_client(monkeypatch, files):
    client = AsyncMock()
    client.get_repo_info.return_value = {"name": "packages", "default_branch": "main"}
    client.get_license.return_value = None
    client.get_tree.return_value = {"tree": [{"type": "blob", "path": path} for path in files]}
    client.get_file_content.side_effect = lambda owner, repo, path, ref: files[path]
    monkeypatch.setattr(gh, "resolve_github_version", AsyncMock(return_value=("main", True)))
    monkeypatch.setattr(gh, "get_github_last_update_time", AsyncMock(return_value="2026"))
    monkeypatch.setattr(gh, "USE_LLM", True)
    monkeypatch.setattr(gh, "locate_component_license_dir", AsyncMock(return_value="other"))
    monkeypatch.setattr(gh, "analyze_license_content_async", AsyncMock(return_value={"licenses": []}))
    monkeypatch.setattr(utils, "complete_async", AsyncMock(return_value="None"))
    return client


@pytest.mark.asyncio
@pytest.mark.parametrize("filename", ["OFL.txt", "ufl.TXT", "LICENCE.txt", "LICENCE", "LICENCE.md"])
async def test_shared_github_filename_matching(monkeypatch, filename):
    path = "pkg/" + filename
    client = repo_client(monkeypatch, {path: OFL, "pkg/profile.ofl.txt": "", "pkg/OFL.txt.bak": ""})
    gh.analyze_license_content_async.return_value = {"licenses": ["OFL-1.1"]}
    result = await gh.process_github_repository(client, REPO + "/tree/main/pkg", None, name="pkg")
    assert result["license_files"] == REPO + "/blob/main/" + path
    client.get_file_content.assert_awaited_once_with("example", "packages", path, "main")
    gh.locate_component_license_dir.assert_not_awaited()


@pytest.mark.asyncio
@pytest.mark.parametrize("existing,truncated", [(True, False), (False, True), (False, False)])
async def test_software_relocation_requires_missing_scope(monkeypatch, existing, truncated):
    files = {"other/LICENSE": "MIT"}
    if existing:
        files["pkg/index.js"] = ""
    client = repo_client(monkeypatch, files)
    client.get_tree.return_value["truncated"] = truncated
    gh.analyze_license_content_async.return_value = {"licenses": ["MIT"]}
    result = await gh.process_github_repository(client, REPO + "/tree/main/pkg", "1", name="pkg")
    assert result["status"] == "success"
    if existing or truncated:
        gh.locate_component_license_dir.assert_not_awaited()
        assert not result["license_files"]
    else:
        gh.locate_component_license_dir.assert_awaited_once()
        assert result["license_files"] == REPO + "/blob/main/other/LICENSE"


def test_readme_scope_does_not_leak_sibling_ci_or_nested_readmes():
    tree = [{"type": "blob", "path": path} for path in
            [".ci/README.md", "pkg2/README.md", "pkg/tools/README.md", "pkg/README.md", "README.md"]]
    assert utils.find_readme(tree, "") == "README.md"
    assert utils.find_readme(tree, "pkg") == "pkg/README.md"
    assert utils.find_readme(tree, "pkg/README.md") == "pkg/README.md"
    assert utils.find_readme(tree[:3], "pkg") is None
    assert utils.find_readme(tree[:3], "") is None
    assert utils.find_readme(tree[:1]) == ".ci/README.md"  # Existing recursive archive lookup.


@pytest.mark.asyncio
@pytest.mark.parametrize("actual", ["pkg/README.md", "README.md"])
async def test_scoped_custom_font_readme_and_deferred_copyright(monkeypatch, actual):
    client = repo_client(monkeypatch, {"README.md": "Wrong README", "LICENSE": "MIT",
                                       "pkg/README.md": "Free for commercial use"})
    client._make_request.return_value = {"path": actual, "content": "Free for commercial use\n" + NOTICE}
    utils.complete_async.side_effect = lambda task, prompt, **kw: NOTICE if NOTICE in kw["context"]["content"] else "None"
    monkeypatch.setattr(font, "_llm_extract_license",
                        AsyncMock(return_value={"license_type": "Free", "copyright_notice": "Designer"}))
    result = await font.process_font_entry(client, "pkg", None, REPO + "/tree/main/pkg")
    client.get_license.assert_not_awaited()
    client._make_request.assert_awaited_once_with("/repos/example/packages/readme/pkg", params={"ref": "main"})
    if actual == "README.md":
        font._llm_extract_license.assert_not_awaited()
        assert not result["license_files"] and not result["copyright_notice"]
    else:
        assert result["license_files"] == REPO + "/blob/main/pkg/README.md"
        assert result["copyright_notice"] == NOTICE


@pytest.mark.asyncio
@pytest.mark.parametrize("link,expected", [
    ("`SIL_Open_Font_License_1.1.txt`", NOTICE),
    ("[terms](./SIL_Open_Font_License_1.1.txt)", NOTICE),
    ("[terms](../SIL_Open_Font_License_1.1.txt)", None),
    ("[terms](https://wrong.example/SIL_Open_Font_License_1.1.txt)", None),
    ("No reference to the neighboring license", None),
])
async def test_readme_only_supplements_copyright_from_cited_sibling(monkeypatch, link, expected):
    path = "pkg/SIL_Open_Font_License_1.1.txt"
    client = repo_client(monkeypatch, {
        "pkg/README.md": "OFL-1.1 " + link, path: OFL, "SIL_Open_Font_License_1.1.txt": "wrong project"
    })
    gh.analyze_license_content_async.return_value = {"licenses": ["OFL-1.1"]}
    utils.complete_async.side_effect = lambda task, prompt, **kw: NOTICE if NOTICE in kw["context"]["content"] else "None"
    url = REPO + "/blob/main/pkg/README.md"
    result = await font.process_font_entry(client, "pkg", None, url)
    assert result["copyright_notice"] == expected
    assert result["license_files"] == url and result["license_type"] == "OFL-1.1"
    expected_reads = ["pkg/README.md"] + ([path] if expected else [])
    assert [c.args[2] for c in client.get_file_content.await_args_list] == expected_reads
    if expected:
        assert result["license_analysis"]["copyright_source"] == REPO + "/blob/main/" + path
