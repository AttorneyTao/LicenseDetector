"""Exercise the font audit with local evidence and a mocked model transport."""

import json
from io import BytesIO
from unittest.mock import AsyncMock

import pandas as pd
import pytest
from fontTools.ttLib import TTCollection, TTFont, newTable

from core import font_copyright as evidence, font_utils as font, github_utils as gh, utils


GOOGLE = "https://github.com/google/fonts/tree/release/ofl/sample"
NOTICE = 'This typeface is Copyright © 2012, Example Studio\n(contact@example.org),\nwith Reserved Font Names "A" and "B".'
PORTION = "Latin designs © 2019 Another Studio"
LICENSE = NOTICE + "\n\n" + PORTION + "\n\nThis Font Software is licensed under the SIL Open Font License, Version 1.1."
OTHER = "Copyright 2025 Example Studio"


def client_for(files):
    api = AsyncMock()
    api._make_request.return_value = [{"name": path, "type": "file"} for path in files]

    async def read(owner, repo, path, ref):
        assert (owner, repo, ref) == ("google", "fonts", "release")
        return files[path.split("/")[-1]]

    api.get_file_content.side_effect = read
    return api


@pytest.fixture(autouse=True)
def offline(monkeypatch):
    monkeypatch.setattr(utils, "USE_LLM", True)
    monkeypatch.setattr(utils, "complete_async", AsyncMock(return_value="None"))
    monkeypatch.setattr(evidence, "_download", AsyncMock(side_effect=AssertionError("unexpected download")))


@pytest.mark.asyncio
async def test_extra_attribution_instructions_are_limited_to_font_mode():
    utils.complete_async.return_value = OTHER
    assert await evidence.font_notice("Sample", license_text=OTHER) == OTHER
    font_prompt = utils.complete_async.await_args.args[1]
    assert "continuation lines" in font_prompt
    if utils.copyright_scope.enabled():
        utils.complete_async.return_value = json.dumps({"project": [OTHER], "additional": []})
    assert await utils.construct_copyright_notice_async(
        "2025", "org", "repo", "main", "Sample", license_content=OTHER
    ) == OTHER
    package_prompt = utils.complete_async.await_args.args[1]
    if utils.copyright_scope.enabled():
        assert package_prompt == utils.PROMPTS["copyright_scope"].format(target="Sample", content=OTHER)
    else:
        assert package_prompt == utils.PROMPTS["copyright_analysis"].format(combined_content=OTHER)
    assert "continuation lines" not in package_prompt


@pytest.mark.asyncio
async def test_license_and_metadata_reach_the_same_model_without_dropping_lines():
    source = "\ufeff" + LICENSE
    api = client_for({"OFL.txt": source, "METADATA.pb": f'license: "OFL"\n  copyright: "{OTHER}"\n'
                      f'  copyright: "{OTHER}"', "Sample.ttf": None})
    expected = "; ".join([NOTICE, PORTION, OTHER])
    utils.complete_async.return_value = expected
    result = await font.process_font_entry(api, "Sample", None, GOOGLE)
    utils.complete_async.assert_awaited_once()
    task, prompt = utils.complete_async.await_args.args
    assert task == "copyright_analysis" and NOTICE in prompt and PORTION in prompt
    assert prompt.count(OTHER) == 1 and "\ufeff" not in prompt
    assert result["copyright_notice"] == expected
    assert result["license_files"] == GOOGLE.replace("/tree/", "/blob/") + "/OFL.txt"
    assert result["license_text"] == source
    assert result["license_type"] == "OFL-1.1"
    evidence._download.assert_not_awaited()


@pytest.mark.asyncio
async def test_quoted_metadata_without_a_license_file():
    meta = 'license: "OFL"\n' + r'copyright: "Copyright 2011, A with Reserved Font Name \"Example\"."'
    api = client_for({"METADATA.pb": meta})
    notice = 'Copyright 2011, A with Reserved Font Name "Example".'
    utils.complete_async.return_value = notice
    out = await font.process_font_entry(api, "Sample", None, GOOGLE)
    assert notice in utils.complete_async.await_args.args[1]
    assert out["copyright_notice"] == notice
    assert out["license_files"].endswith("METADATA.pb")


@pytest.mark.asyncio
@pytest.mark.parametrize("response", [None, "None", "Copyright 2024 Invented", "Copyright missing"])
async def test_no_invented_notice_or_early_default(response):
    api = client_for({"OFL.txt": LICENSE})
    utils.complete_async.return_value = response
    out = await font.process_font_entry(api, "Sample", None, GOOGLE)
    assert out["status"] == "success" and out["license_type"] == "OFL-1.1"
    assert out["copyright_notice"] is None
    assert utils.fill_blank_copyright_notices(pd.DataFrame([out])).loc[0, "copyright_notice"] == (
        "Copyright Sample Original author and authors"
    )


def face(family, notice):
    f = TTFont()
    f["name"] = newTable("name")
    f["name"].setName(family, 1, 3, 1, 1033)
    f["name"].setName(notice, 0, 3, 1, 1033)
    return f


def binary(*faces):
    buf = BytesIO()
    if len(faces) > 1:
        item = TTCollection()
        item.fonts = list(faces)
    else:
        item = faces[0]
    item.save(buf)
    return buf.getvalue()


def test_ttc_face_and_language_matching_and_legacy_duplicates():
    target = face("Sample", "© 2024 Studio")
    target["name"].setName("版权 2024 工作室", 0, 3, 1, 2052)
    target["name"].setName("? 2024 Studio", 0, 1, 0, 0)
    data = binary(face("Different", "© Unrelated"), target)
    assert evidence._font_fields(data, "sample") == ["© 2024 Studio", "版权 2024 工作室"]
    assert evidence._font_fields(data, "Sam") == []


def test_model_span_is_restored_from_original_without_reconstructing_names():
    damaged = "Copyright Ana D�az\nand Author B."
    assert evidence.source_text("Copyright Ana Daz and Author B.", [damaged]) == damaged
    assert evidence.source_text("Copyright Ana Díaz and Author B.", [damaged]) is None
    assert evidence.source_text("Copyright Ana Daz and Author B.; © Unrelated", [damaged]) is None


@pytest.mark.asyncio
async def test_bad_faces_are_skipped_and_license_is_unchanged(monkeypatch):
    api = client_for({"LICENSE.txt": "Apache License", "Sample-Regular.ttf": None,
                      "Sample-Bold.otf": None, "Sample-Light.ttc": None, "Sample-Other.ttf": None})
    download = AsyncMock(side_effect=[binary(face("Sample", "copyright missing")),
                                     binary(face("Wrong family", "© Wrong")),
                                     binary(face("Sample", OTHER))])
    monkeypatch.setattr(evidence, "_download", download)
    url = GOOGLE.replace("ofl/", "apache/")
    result = await font.process_font_entry(api, "Sample", None, url)
    assert result["copyright_notice"] == OTHER
    assert result["license_type"] == "Apache-2.0"
    assert result["license_files"].endswith("/apache/sample/LICENSE.txt")
    assert result["license_analysis"]["copyright_source"].endswith("Sample-Light.ttc")
    assert download.await_count == 3
    for call in download.await_args_list:
        assert call.args[0].startswith("https://raw.githubusercontent.com/google/fonts/release/apache/sample/")


@pytest.mark.asyncio
async def test_mftrace_is_not_copyright_even_when_present_in_both_sources(monkeypatch):
    generated = "Generated from MetaFont bitmap by mftrace 1.0.33, https://example.org"
    api = client_for({"METADATA.pb": f'license: "APACHE2"\ncopyright: "{generated}"', "Sample.ttf": None})
    monkeypatch.setattr(evidence, "_download", AsyncMock(return_value=binary(face("Sample", generated))))
    result = await font.process_font_entry(api, "Sample", None, GOOGLE.replace("ofl/", "apache/"))
    assert result["copyright_notice"] is None and result["license_type"] == "Apache-2.0"
    assert result["license_files"].endswith("METADATA.pb")


@pytest.mark.asyncio
@pytest.mark.parametrize("page", ["https://www.maoken.com/freefonts/123", "https://studio.example/font"])
async def test_footer_must_not_be_used_or_change_license_url(monkeypatch, page):
    html = """<main>Free for commercial use. Designer: Jane</main>
              <footer>© Website owner<a href="/footer/Sample.ttf">Mirror</a></footer>
              <div role="contentinfo">Copyright website</div>
              <a href="https://other.example/Sample.ttf">Mirror</a>
              <a href="/files/Sample.ttf">Download</a>"""
    monkeypatch.setattr(font, "_fetch_html", AsyncMock(return_value=html))
    extract = AsyncMock(return_value={"license_type": "LicenseRef-Example", "copyright_notice": "© Website owner"})
    monkeypatch.setattr(font, "_llm_extract_license", extract)
    dl = AsyncMock(return_value=binary(face("Sample", OTHER)))
    monkeypatch.setattr(evidence, "_download", dl)
    out = await font.process_font_entry(None, "Sample", None, page)
    assert "© Website owner" in extract.await_args.args[-1]
    assert "© Website owner" not in utils.complete_async.await_args.args[1]
    assert "Copyright website" not in utils.complete_async.await_args.args[1]
    assert out["license_files"] == page and out["license_type"] == "LicenseRef-Example"
    assert out["copyright_notice"] == OTHER
    dl.assert_awaited_once_with(page.rsplit("/", 1)[0].replace("/freefonts", "") + "/files/Sample.ttf")


@pytest.mark.asyncio
async def test_github_subdirectory_binary_fallback_cannot_leak_siblings(monkeypatch):
    api = AsyncMock()
    api.get_repo_info.return_value = {"name": "fonts", "default_branch": "main"}
    api.get_license.return_value = None
    api.get_tree.return_value = {"tree": [{"type": "blob", "path": x} for x in
        ("family/LICENSE", "family/Sample.ttf", "family/other/Sample.ttf", "Sample.ttf", "other/Sample.ttf")]}
    api.get_file_content.return_value = "Full license body"
    monkeypatch.setattr(gh, "resolve_github_version", AsyncMock(return_value=("release", True)))
    monkeypatch.setattr(gh, "analyze_license_content_async", AsyncMock(return_value={"licenses": ["MIT"]}))
    dl = AsyncMock(return_value=binary(face("Sample", OTHER)))
    monkeypatch.setattr(evidence, "_download", dl)
    result = await font.process_font_entry(api, "Sample", None, "https://github.com/acme/fonts/tree/release/family")
    dl.assert_awaited_once_with("https://raw.githubusercontent.com/acme/fonts/release/family/Sample.ttf")
    assert result["copyright_notice"] == OTHER
    assert result["license_files"].endswith("/family/LICENSE")
    assert result["license_type"] == "MIT"


@pytest.mark.asyncio
async def test_corrupt_font_or_error_does_not_destroy_license_result(monkeypatch):
    api = client_for({"OFL.txt": LICENSE, "Sample.ttf": None, "Sample2.ttf": None})
    utils.complete_async.side_effect = RuntimeError("provider unavailable")
    monkeypatch.setattr(evidence, "_download", AsyncMock(side_effect=[b"not a font", TimeoutError()]))
    out = await font.process_font_entry(api, "Sample", None, GOOGLE)
    assert out["status"] == "success" and out["license_type"] == "OFL-1.1"
    assert out["license_text"] == LICENSE and out["copyright_notice"] is None


@pytest.mark.asyncio
async def test_license_call_cannot_supply_an_unverified_author(monkeypatch):
    html = '<article>Free for commercial use. Designer: Jane</article><footer>© Website</footer>'
    monkeypatch.setattr(font, "_fetch_html", AsyncMock(return_value=html))
    license_model = AsyncMock(return_value={"license_type": "LicenseRef-Foundry", "copyright_notice": "Jane"})
    monkeypatch.setattr(font, "_llm_extract_license", license_model)
    url = "https://example.org/font"
    out = await font.process_font_entry(None, "Sample", None, url)
    assert out["license_type"] == "LicenseRef-Foundry" and out["license_files"] == url
    assert out["copyright_notice"] is None
    license_model.assert_awaited_once_with("Sample", url, "Free for commercial use. Designer: Jane\n© Website")
    assert "© Website" not in utils.complete_async.await_args.args[1]


@pytest.mark.asyncio
async def test_existing_page_notice_blocks_binary_fetch(monkeypatch):
    html = f'<article>{OTHER}</article><a href="/Sample.otf">download</a>'
    monkeypatch.setattr(font, "_fetch_html", AsyncMock(return_value=html))
    monkeypatch.setattr(font, "_llm_extract_license", AsyncMock(return_value={"license_type": "OFL-1.1"}))
    utils.complete_async.return_value = OTHER
    out = await font.process_font_entry(None, "Sample", None, "https://example.org/font")
    assert out["copyright_notice"] == OTHER
    evidence._download.assert_not_awaited()


@pytest.mark.asyncio
async def test_wrong_or_oversized_files_stay_out_of_candidate_list():
    entries = [
        {"path": "family/large.ttf", "size": 64 * 1024**2},
        {"path": "family/other/Sample.ttf"},
        {"path": "family/../Sample.ttf"},
        {"path": "family/other.zip"},
        {"path": "family/name.ttf", "type": "symlink"},
        {"path": "family/Font A.otf"},
    ]
    assert evidence.github_fonts("owner", "repo", "v1", "family", entries) == [
        "https://raw.githubusercontent.com/owner/repo/v1/family/Font%20A.otf"
    ]
