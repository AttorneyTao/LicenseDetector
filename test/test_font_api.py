"""Offline tests for per-upload font routing and the standard Excel responses."""

import asyncio
from io import BytesIO
from pathlib import Path
from unittest.mock import AsyncMock, Mock

import httpx
import pandas as pd
import pytest

import api
from core import font_utils, github_utils


ENDPOINTS = ["analyze", "analyze-and-download", "analyze-stream", "analyze-stream-email", "analyze-stream-download"]
GITHUB = "https://github.com/example/font"
GOOGLE = "https://fonts.google.com/specimen/Adamina"
NOTICE = "Copyright (c) 2011, Cyreal (www.cyreal.org), with Reserved Font Name 'Adamina'."


def test_font_is_optional_in_all_upload_schemas():
    schema = api.app.openapi()
    paths = schema["paths"]
    for endpoint in ENDPOINTS:
        body = paths[f"/api/v1/{endpoint}"]["post"]["requestBody"]["content"]
        ref = body["multipart/form-data"]["schema"]["$ref"]
        form = schema["components"]["schemas"][ref.rsplit("/", 1)[1]]
        assert "font" not in form["required"]
        assert form["properties"]["font"]["type"] == "boolean"
        assert form["properties"]["font"]["default"] is False
    assert "font" not in schema["components"]["schemas"]["DetectLicenseRequest"]["properties"]


def upload(rows):
    workbook = BytesIO()
    pd.DataFrame(rows).to_excel(workbook, index=False)
    return {"file": ("input.xlsx", workbook.getvalue())}


def read_report(content):
    return pd.read_excel(BytesIO(content), sheet_name="分析结果", dtype=str, keep_default_na=False)


@pytest.fixture
def github(monkeypatch):
    client = AsyncMock()
    monkeypatch.setattr(api, "get_github_api", AsyncMock(return_value=client))
    return client


@pytest.mark.asyncio
@pytest.mark.parametrize("endpoint", ENDPOINTS)
@pytest.mark.parametrize("mode", ["true", "false", None])
async def test_upload_modes(monkeypatch, github, endpoint, mode):
    font = mode == "true"
    font_repo = AsyncMock(return_value={"status": "success", "license_type": "OFL-1.1"})
    package_repo = AsyncMock(return_value={"status": "success", "license_type": "MIT"})
    monkeypatch.setattr(github_utils, "process_github_repository", font_repo)
    monkeypatch.setattr(api, "process_github_repository", package_repo)
    attachments = []

    def send(**kwargs):
        assert kwargs["recipient_email"] == "test@example.org"
        assert kwargs["subject"] == "Audit"
        attachments.append(Path(kwargs["output_file_path"]).read_bytes())
        return True

    monkeypatch.setattr(api, "send_analysis_result", send)
    data = {} if mode is None else {"font": mode}
    email = endpoint in ("analyze", "analyze-stream-email")
    if email:
        data.update(email="test@example.org", email_subject="Audit")
    files = upload([{"name": "Example", "version": "1.2.3", "github_url": GITHUB,
                     "package_manager": "npm", "serial_number": "00017"}])
    async with httpx.AsyncClient(transport=httpx.ASGITransport(app=api.app), base_url="http://test") as client:
        response = await client.post(f"/api/v1/{endpoint}", files=files, data=data)

    assert response.status_code == 200
    if font:
        font_repo.assert_awaited_once_with(github, GITHUB, None, name="Example", font_mode=True)
        package_repo.assert_not_awaited()
    else:
        package_repo.assert_awaited_once_with(github, GITHUB, "1.2.3", name="Example")
        font_repo.assert_not_awaited()
    assert len(attachments) == int(email)
    if endpoint == "analyze":
        assert response.json()["email_sent"] is True
        assert response.json()["processed_rows"] == 1
    elif endpoint.endswith("download"):
        assert "spreadsheetml.sheet" in response.headers["content-type"]
    else:
        assert "[SUCCESS]" in response.text and "[ERROR]" not in response.text
        assert "[PROGRESS] 已完成 1/1" in response.text
        assert ("开始处理字体" if font else "开始处理仓库") in response.text
        if endpoint == "analyze-stream":
            return
    report = read_report(attachments[0] if email else response.content)
    assert report["concluded_license"].tolist() == ["OFL-1.1" if font else "MIT"]
    assert report["input_url"].tolist() == [GITHUB]
    assert report["serial_number"].tolist() == ["00017"]
    assert report["package_manager"].tolist() == ["npm"]


@pytest.mark.asyncio
async def test_concurrent_google_font_and_package_uploads(monkeypatch, github):
    # Keep both requests in flight until each has entered its own handler.
    monkeypatch.setattr("core.utils.complete_async", AsyncMock(return_value=NOTICE))
    barrier = asyncio.Barrier(2)

    async def listing(path):
        assert path == "/repos/google/fonts/contents/ofl/adamina"
        await asyncio.wait_for(barrier.wait(), 3)
        return [{"name": "OFL.txt"}, {"name": "METADATA.pb"}]

    async def package(*args, **kwargs):
        await asyncio.wait_for(barrier.wait(), 3)
        return {"status": "success", "license_type": "MIT"}

    github._make_request.side_effect = listing
    monkeypatch.setattr(font_utils, "_fetch_html", AsyncMock(side_effect=[NOTICE + "\n", 'license: "OFL"']))
    monkeypatch.setattr(api, "process_github_repository", package)
    async with httpx.AsyncClient(transport=httpx.ASGITransport(app=api.app), base_url="http://test") as client:
        url = "/api/v1/analyze-and-download"
        fonts, packages = await asyncio.gather(
            client.post(url, files=upload([{"name": "Adamina", "github_url": GOOGLE}]), data={"font": "true"}),
            client.post(url, files=upload([{"name": "Example", "github_url": GITHUB}])),
        )
    result = read_report(fonts.content).iloc[0]
    assert result["concluded_license"] == "OFL-1.1"
    assert result["copyright_notice"] == NOTICE
    assert result["license_files"] == "https://github.com/google/fonts/blob/main/ofl/adamina/OFL.txt"
    assert read_report(packages.content)["concluded_license"].tolist() == ["MIT"]


@pytest.mark.asyncio
async def test_font_failures_keep_order_and_skip_package_fallbacks(monkeypatch):
    forbidden = Mock(side_effect=AssertionError("unexpected package routing"))
    monkeypatch.setattr(github_utils, "resolve_input_ref", forbidden)
    for key in ("process_direct_archive_url", "retry_with_purl", "prefer_license_webpage"):
        monkeypatch.setattr(api, key, forbidden)

    async def font_entry(client, name, version, url):
        if name == "missing":
            await asyncio.sleep(0)
            return {"input_name": name, "status": "not_found"}
        if name == "broken":
            raise RuntimeError("invalid font")
        return {"input_name": name, "status": "success", "license_type": "OFL-1.1"}

    monkeypatch.setattr(api, "process_font_entry", font_entry)
    rows = pd.DataFrame([
        {"name": name, "github_url": f"https://example.org/{name}.tar.gz", "version": "1.0.0",
         "package_manager": "npm", "serial_number": str(i)}
        for i, name in enumerate(("missing", "broken", "ok"))
    ])
    queue = asyncio.Queue()
    results = await api._process_repositories(None, rows, queue, font=True)
    forbidden.assert_not_called()
    assert [r["status"] for r in results] == ["not_found", "error", "success"]
    assert [r["serial_number"] for r in results] == ["0", "1", "2"]
    assert results[1]["error"] == "invalid font"
    assert results[1]["input_url"] == rows.iloc[1]["github_url"]
    assert queue.qsize() == 3
    for count in range(1, 4):
        assert f"已完成 {count}/3" in queue.get_nowait()


@pytest.mark.asyncio
@pytest.mark.parametrize("endpoint", ENDPOINTS)
async def test_invalid_font_value_rejected_before_processing(monkeypatch, github, endpoint):
    process = AsyncMock()
    monkeypatch.setattr(api, "_process_repositories", process)
    async with httpx.AsyncClient(transport=httpx.ASGITransport(app=api.app), base_url="http://test") as client:
        response = await client.post(f"/api/v1/{endpoint}", data={"font": "invalid", "email": "test@example.org"},
                                     files=upload([{"github_url": GOOGLE}]))
    assert response.status_code == 422
    assert response.json()["detail"][0]["loc"] == ["body", "font"]
    process.assert_not_awaited()
