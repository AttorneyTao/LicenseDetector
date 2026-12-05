"""Unmapped Debian short names use the existing SPDX standardization task."""
import json
from unittest.mock import AsyncMock

import pytest

import core.deb_utils as deb
from api import _generate_output


TEXT = """Format: https://www.debian.org/doc/packaging-manuals/copyright-format/1.0/
Upstream-Name: procps
Source: https://example.com/procps

Files: *
Copyright: 2024 Original Authors
License: LGPL-2.1+

Files: tools/*
Copyright: 2023 Tool Authors
License: GPL-2.0+

Files: other-tools/*
Copyright: 2022 Other Authors
License: GPL-2.0+

Files: library/*
Copyright: 2021 Library Authors
License: LGPL-2.0+
"""


def prepare(monkeypatch, text=TEXT):
    info = dict(vendor="debian", source_name="procps", source_version="2:4.0.4-9",
                component="main", matched_requested=True)
    monkeypatch.setattr(deb, "resolve_deb_package", AsyncMock(return_value=info))
    monkeypatch.setattr(deb, "_http_get", AsyncMock(return_value=text))
    whole_file = AsyncMock(side_effect=AssertionError("Do not re-audit the whole file"))
    monkeypatch.setattr(deb, "analyze_license_content_async", whole_file)
    return whole_file


def reply(identifier, confidence=0.99):
    return json.dumps(dict(spdx_identifier=identifier, confidence=confidence))


@pytest.mark.asyncio
async def test_procps_unmapped_aliases_are_standardized_once_each(monkeypatch):
    whole_file = prepare(monkeypatch)

    async def standardize(task, prompt):
        assert task == "license_standardize"
        return reply("LGPL-2.0-or-later" if "License string: LGPL-2.0+" in prompt
                     else "GPL-2.0-or-later")

    llm = AsyncMock(side_effect=standardize)
    monkeypatch.setattr(deb, "complete_async", llm)
    result = await deb.process_deb_package("https://sources.debian.org/src/procps/2:4.0.4-9/")
    expected = "LGPL-2.1-or-later AND GPL-2.0-or-later AND LGPL-2.0-or-later"
    assert result["status"] == "success"
    assert result["license_type"] == expected
    assert result["license_analysis"]["primary_license"] == "LGPL-2.1-or-later"
    assert result["license_analysis"]["bundled_licenses"] == ["GPL-2.0-or-later", "LGPL-2.0-or-later"]
    assert result["license_analysis"]["unresolved_licenses"] == []
    assert result["license_analysis"]["license_source"] == "dep5+llm"
    assert result["copyright_notice"] == "2024 Original Authors"
    assert result["resolved_version"] == "2:4.0.4-9"
    assert result["license_files"].endswith("/2:4.0.4-9/debian/copyright")
    assert "License: GPL-2.0+" in result["license_text"]  # Original evidence is retained.
    assert llm.await_count == 2
    whole_file.assert_not_awaited()


@pytest.mark.asyncio
async def test_known_mapping_never_calls_standardizer(monkeypatch):
    prepare(monkeypatch, TEXT.replace("GPL-2.0+", "GPL-2+"))
    llm = AsyncMock(side_effect=AssertionError("Known aliases must keep the existing mapping"))
    monkeypatch.setattr(deb, "complete_async", llm)
    result = await deb.process_deb_package("https://sources.debian.org/src/procps/")
    assert result["status"] == "success"
    assert result["license_analysis"]["license_source"] == "dep5"
    llm.assert_not_awaited()


@pytest.mark.asyncio
async def test_unmapped_in_or_preserves_full_expression_and_selects_display(monkeypatch):
    text = TEXT.replace("License: GPL-2.0+", "License: GPL-2.0+ or Expat")
    prepare(monkeypatch, text)
    llm = AsyncMock(side_effect=[reply("GPL-2.0-or-later"), reply("LGPL-2.0-or-later")])
    monkeypatch.setattr(deb, "complete_async", llm)
    result = await deb.process_deb_package("https://sources.debian.org/src/procps/")
    assert "(GPL-2.0-or-later OR MIT)" in result["license_type"]
    output = _generate_output([result]).iloc[0]
    assert output.concluded_license == result["license_type"]
    assert output.concluded_license_semicolon == "LGPL-2.1-or-later; MIT; LGPL-2.0-or-later"
    assert output.risk_level == "中风险;低风险;中风险"
    assert llm.await_count == 2


@pytest.mark.asyncio
@pytest.mark.parametrize("response", [
    "invalid JSON", None, reply("UNKNOWN"), reply("NOASSERTION"),
    reply("GPL-2.0-or-later", 0.2), reply("GPL-2.0-or-later", True),
    reply("GPL-2.0-or-later", 2), RuntimeError("provider unavailable"),
])
async def test_failed_standardization_does_not_publish_raw_or_partial_expression(monkeypatch, response):
    whole_file = prepare(monkeypatch)
    llm = (AsyncMock(side_effect=response) if isinstance(response, Exception)
           else AsyncMock(return_value=response))
    monkeypatch.setattr(deb, "complete_async", llm)
    result = await deb.process_deb_package("https://sources.debian.org/src/procps/")
    assert result["status"] == "no_license_found"
    assert result["license_type"] is None
    assert result["license_analysis"]["spdx_expression"] is None
    assert result["license_analysis"]["unresolved_licenses"] == ["GPL-2.0+", "LGPL-2.0+"]
    assert "未完成 SPDX 标准化" in result["license_determination_reason"]
    assert result["copyright_notice"] == "2024 Original Authors"
    assert result["license_files"].endswith("/2:4.0.4-9/debian/copyright")
    whole_file.assert_not_awaited()


@pytest.mark.asyncio
@pytest.mark.parametrize('definition_location', ['standalone', 'inline'])
async def test_custom_name_uses_definition_and_existing_prompt(monkeypatch, definition_location):
    text = TEXT.replace("License: LGPL-2.0+", "License: Expat").replace("License: GPL-2.0+", "License: Acme-license")
    definition = "License: Acme-license\n Permission granted subject to a research-only restriction.\n"
    if definition_location == 'standalone':
        text += '\n' + definition
    else:
        text = text.replace('License: Acme-license\n', definition)
    prepare(monkeypatch, text)
    llm = AsyncMock(return_value="```json\n" + reply("LicenseRef-Acme") + "\n```")
    monkeypatch.setattr(deb, "complete_async", llm)
    result = await deb.process_deb_package("https://sources.debian.org/src/procps/")
    assert result["status"] == "success"
    assert "LicenseRef-Acme" in result["license_type"]
    task, prompt = llm.await_args.args
    assert task == "license_standardize"
    assert "research-only restriction" in prompt
    assert "NONSTANDARD LICENSE AND CUSTOM SPDX IDENTIFIER RULES" in prompt
    llm.assert_awaited_once()
