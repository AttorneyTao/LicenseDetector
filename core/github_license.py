"""Reconcile project-level GitHub README declarations with same-ref license texts."""

from dataclasses import dataclass
import json
import logging
import re

from .llm_policies import project_license_paths
from .llm_service import complete_async

logger = logging.getLogger("substep")


@dataclass(frozen=True)
class Declaration:
    expression: str
    relationship: str
    terms: tuple[str, ...]


def project_declaration(analysis: dict | None) -> Declaration | None:
    """Only split explicit, uniform project AND/OR expressions. Keep WITH intact."""
    if not analysis or analysis.get("bundled_licenses") or analysis.get("has_third_party_licenses"):
        return None
    expression = analysis.get("spdx_expression")
    licenses = analysis.get("licenses")
    if not isinstance(expression, str) or not isinstance(licenses, list):
        return None
    rel = str(analysis.get("license_relationship") or "").upper()
    if rel not in ("AND", "OR"):
        return None
    value = expression.strip()
    if value.startswith("(") and value.endswith(")"):
        value = value[1:-1].strip()
    terms = tuple(re.split(rf"\s+{rel}\s+", value))
    if len(terms) < 2 or len(set(terms)) != len(terms):
        return None
    # Match exact SPDX terms, without the risk table's GPL version normalization.
    for term in terms:
        if not re.fullmatch(r"[a-zA-Z0-9.+-]+(?: WITH [a-zA-Z0-9.-]+)?", term):
            return None
        if term.upper() in {"NONE", "UNKNOWN", "NOASSERTION", "OTHERS"}:
            return None
    if not all(isinstance(item, str) for item in licenses):
        return None
    if set(licenses) not in (set(terms), {term.split(" WITH ")[0] for term in terms}):
        return None
    return Declaration(value, rel, terms)


async def select_project_files(files, scope, declaration, readme, prompt_template):
    """Return only real, in-scope files. A selector cannot introduce an operator."""
    license_dirs = {f"{scope}/{name}".lstrip("/").casefold() for name in ("license", "licenses")}
    candidates = {
        item["path"]: item for item in files
        if item["directory"] == scope or item["directory"].casefold() in license_dirs
    }
    if len(candidates) < 2:
        return list(candidates.values())

    context = {"candidates": list(candidates), "relationship": declaration.relationship,
               "max_files": len(declaration.terms)}
    prompt = prompt_template.format(
        license_files_info=json.dumps(list(candidates), ensure_ascii=False),
        expression=declaration.expression,
        explanation=readme.get("explanations") or "",
    )
    try:
        response = await complete_async("github_project_license_selector", prompt, context=context)
        paths = project_license_paths(response, context)
        if paths:
            logger.info("README %s: selected project licenses %s", declaration.expression, paths)
            return [candidates[path] for path in paths]
        logger.warning("Invalid multi-file selection for %s", declaration.expression)
    except Exception as exc:
        logger.warning("Could not select project licenses: %s", exc)
    return []


@dataclass
class FileEvidence:
    path: str
    url: str
    content: str
    analysis: dict

    @property
    def expression(self):
        return self.analysis.get("spdx_expression") or self.analysis["licenses"][0]


def verified_project_analysis(declaration, readme, readme_url, readme_content, evidence):
    """Require one distinct, independently supported file per exact README term."""
    if len(evidence) != len(declaration.terms):
        return None
    by_term = {}
    for item in evidence:
        if (item.analysis.get("bundled_licenses") or item.analysis.get("has_third_party_licenses")
                or len(item.analysis["licenses"]) != 1 or item.expression not in declaration.terms
                or item.analysis["licenses"][0] not in (item.expression, item.expression.split(" WITH ")[0])):
            return None
        by_term[item.expression] = item
    if set(by_term) != set(declaration.terms):
        return None
    if re.search(r"(?im)^#{1,6}[ \t]+license[ \t]*#*[ \t]*\r?$", readme_content):
        readme_url += "#license"
    return {
        **readme,
        "source_url": readme_url,
        "spdx_expression": declaration.expression,
        "license_file_evidence": [
            {"path": by_term[term].path, "url": by_term[term].url, "spdx_expression": term}
            for term in declaration.terms
        ],
    }
