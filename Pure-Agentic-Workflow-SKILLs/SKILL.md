---
name: licensedetector-audit-workflow
description: "Directly audit software components and fonts from names, versions, URLs, purls, or Excel. Use agent reasoning and public source evidence to identify applicable licenses, extract copyright notices, evaluate SPDX expressions and risk, and deliver a verified Excel workbook or authorized email. Runs independently of any audit application or service."
---

# Pure Agentic License Audit

Perform the audit yourself. Identify the actual artifact, retrieve its evidence, read and interpret that evidence, choose the applicable license expression, extract copyright, calculate risk, and assemble the result. The instructions and risk policy in this folder contain the audit logic.

Use available web/search, registry HTTP, repository browsing, file reading, safe archive inspection, spreadsheet, and authorized email tools. Small disposable code may handle transport, parsing, hashes, expression arithmetic, or workbook writing. Keep license applicability, source selection, copyright interpretation, and fallback decisions in the agent. No application checkout, audit CLI, audit HTTP service, scanner installation, external model endpoint, server worker, or companion skill is required. Public registry APIs provide source evidence.

## Read the relevant guidance

- For every audit: [evidence and fallback](references/evidence-and-fallback.md) and [license, copyright, and risk](references/license-copyright-risk.md).
- For each source encountered: its section in [ecosystem audit rules](references/audit-rules.md).
- Before assembling or delivering results: [output and validation](references/output-and-validation.md).
- For classification: the bundled [risk policy](references/risk-policy.yaml). It is the existing product policy, including its output labels; do not substitute an improvised mapping.
- When validating changes to this skill: the offline acceptance scenarios in [validation cases](references/validation-cases.json).

## 1. Establish the records

Accept a pasted list, a table, URLs/purls, or a local spreadsheet. Capture the optional `name`, `version`, `package_manager`, and `serial_number` plus the source locator `github_url` (the historical field name accepts all ecosystems). Preserve original strings, order, duplicates, leading zeros, and Excel hyperlink targets. Resolve a missing locator from explicit package coordinates when possible. Keep unresolved rows.

Retain the original name, requested version, locator, and identifier. Distinguish them from effective coordinates and actual version. A version embedded in a purl or artifact URL binds that source; record any conflict with a separate version column. Apply the version rules in the source-specific reference. Never silently label a default release as the requested release.

Use a task-owned directory for evidence and output. Identify each row by its original position even when names or serial numbers repeat. Reuse already retrieved evidence only for the same ecosystem, identity, version, build and path. No production batch is started by reading this skill.

## 2. Resolve the source and version

Route to the ecosystem established by the locator or explicit package coordinates. Read the applicable ecosystem section. Query primary package pages or registry metadata first. For repository inputs, resolve the repository, revision and subdirectory; for distributions, confirm package name, version and applicable build.

Resolve version conflicts and aliases visibly. A verified latest/default release remains a useful result when the source rules allow it. Record the actual version and why a fallback was used. Keep missing, inaccessible, unsupported, and license-free evidence as distinct conditions.

## 3. Collect scoped evidence

Inspect the relevant license files, manifest/license metadata, README license sections, NOTICE/COPYRIGHT files, and explicit linked terms. Use repository evidence only after establishing the package-to-repository relationship and matching artifact scope. In a monorepo, confirm the subpackage at the selected revision and the applicable license path.

Download a verified package only when web evidence is insufficient for the needed field or when the ecosystem requires archive confirmation. Reuse the same generic archive-reading capability across ecosystems. Read files as data; never build, install, import, or run downloaded code. HF model/data weights remain excluded.

Track license and copyright evidence independently. A successful license conclusion survives a failed supplementary copyright download. Read source text directly; a search snippet, familiar project name, or an attractive link does not prove the license.

## 4. Decide the license and copyright

Follow [license, copyright, and risk](references/license-copyright-risk.md). Cite the actual supporting text and its scope in the evidence record. Distinguish the package's main terms, bundled material, alternative grants, exceptions and unresolved conflicts. Preserve the original declarations alongside the concluded expression.

Extract actual software copyright notices with language understanding, including unusual formats and multiple holders. Exclude license-template placeholders, generic references to a copyright notice, site footers, and copyright in the license document itself. Do not replace this reading step with a regex catalog or infer ownership from author/maintainer fields.

## 5. Apply bounded fallback and select the link

Use only the next eligible transition in [evidence and fallback](references/evidence-and-fallback.md). Keep a per-row record of attempts and visited sources. Stop license fallback after adequate applicable evidence. Never traverse every ecosystem in search of a more convenient answer.

Prefer a verified license webpage or a package/version page containing the license. A package download URL is the final link only when no suitable webpage can be established. Link improvement may change the link alone; it cannot change the package, version, expression, copyright, or risk.

Preserve Maven's versioned `mvnrepository.com` presentation and Conda's verified release API presentation under their source rules. Keep exact provenance separately, including POM and package-internal paths.

## 6. Calculate output and verify

Keep the full concluded expression. Produce the separate deduplicated semicolon display and one risk entry per displayed item using the bundled policy. Preserve `AND Others` as a third-party hint. Retain the existing OR-selection display convention explained in the risk reference; the display never replaces the raw SPDX expression.

Assemble the standard workbook described in [output and validation](references/output-and-validation.md). Only after every row and output field is assembled, fill each blank `copyright_notice` with exactly:

```text
Copyright <input_name> Original author and authors
```

Record that this notice was generated. Keep every nonempty extracted notice unchanged. Do not invent a year or holder.

Reopen the exported workbook and verify row coverage, identity, version, evidence links, display/risk alignment, actual notices and generated notices. Correct errors within the requested audit before delivery.

## 7. Deliver the artifact

Return the actual Excel file. Preserve a user-supplied output template exactly when one is provided; otherwise use the bundled output contract. Email only through an available authorized mail tool to an established recipient. If sending is unavailable, deliver the workbook and state the delivery limitation. Never claim sent, completed, or verified without evidence.

Do not modify application code, deploy a service, start an unrelated batch, publish results, or expand recipients as part of an audit. These actions require their own user instruction. On interrupted delivery, reuse the verified workbook and check send state before retrying.
