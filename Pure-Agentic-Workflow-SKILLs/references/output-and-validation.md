# Output, Validation and Delivery

## Input preservation

For spreadsheet input, read the actual data region and hyperlink targets; do not assume a presentation title is the header row. Standard fields are `name, version, github_url, package_manager, serial_number`. Keep all as text, including empty versions and leading-zero identifiers. The source locator field accepts registries, repositories, downloads and purls. Retain rows with missing evidence and distinguish repeated rows by original position.

When the user supplies a particular input/output template or a fixed column arrangement, preserve it exactly. Do not add unrequested columns or sheets. Use the following established contract when no different template is supplied.

## Standard workbook

Create a real `.xlsx` with one results worksheet named `分析结果`. Use these columns in this order:

```text
serial_number
package_manager
input_url
repo_url
component_name
input_version
resolved_version
used_default_branch
concluded_license
concluded_license_semicolon
license_files
risk_level
copyright_notice
license_type
license_analysis
has_license_conflict
readme_license
license_file_license
status
license_determination_reason
license_text
error
```

Use existing names and meanings. `repo_url` is the adopted project/registry source and need not be GitHub. `component_name` is the actual audited identity; the original name stays in `license_analysis.input_name`. `input_url` and `input_version` preserve submitted values. Record URL/purl-bound effective version separately in `license_analysis`. `resolved_version` describes only the actual audited release/ref, with commit details in the analysis record. `used_default_branch` also marks registry default-version adoption for compatibility.

`license_type` is the package's primary declaration/conclusion. `license_file_license` and `readme_license` preserve applicable source-specific findings; leave absent findings blank. `concluded_license` is the full supported expression, including applicable bundled terms and the explicit compatibility hint if needed. Use the same expression/item list for its display and risk fields.

`license_files` contains the selected evidence/presentation link, with multiple genuinely applicable evidence links on separate lines only when necessary. Preserve raw archive/POM/internal paths in `license_analysis`. An unverified Maven presentation link is explicitly marked there and in the reason. `license_text` contains retrieved relevant text within available tool/quotation limits; an empty cell never means that full terms were read. Keep source references for omitted content.

Serialize `license_analysis` as readable JSON in one text cell. Include original name/row, effective identity, actual release/ref/build, source URLs with relevant evidence and outcomes, license relationships, original declarations, copyright provenance and generated status, visited fallback stages and decision reasons. For Conda preserve raw `metadata_licenses`, matching build declarations, manifest/hash checks and copyright source states within this JSON; for HF preserve raw card labels, repository type, commit and paths. If an explicitly supplied template has extra ecosystem columns, fill those without changing its structure.

Use `status=success` when a scoped audit completed, `status=error` for blocking retrieval/processing failures, and `status=skipped` for unsupported/undetermined cases. A successful readable audit may still conclude `Unlicensed`; partial ambiguous evidence remains `Unknown` with its limitation explained. A copyright-only error leaves a confirmed license result successful and is recorded as a supplement limitation. Do not suppress unresolved records.

`license_determination_reason` explains source choice, version/default adoption, conflicts, rejected candidates, copyright supplementation and any generated notice. `error` records actual failures, without overwriting successful fields.

## Final copyright fill

After all rows, links, expressions, risk and fields have been assembled, inspect every `copyright_notice` for null, empty or whitespace-only content. Fill only those cells with:

```text
Copyright <input_name> Original author and authors
```

Substitute the original submitted name exactly. If that field was empty, keep it empty in this substitution and record missing input-name provenance; do not silently infer a holder. Mark generated status and its reason within `license_analysis` and `license_determination_reason`. Do not add a new copyright-status column to the standard workbook. Preserve every nonempty actual notice and its original content. No current year, channel name or maintainer is invented.

## File mechanics

Use the available spreadsheet/file library to write the workbook directly. No audit application's exporter is needed. Use plain black text, no colored fills, and no merged cells. Keep identifiers, versions and source text in string cells; write source values beginning with `=`, `+`, `-` or `@` as literal text rather than executable formulas. Keep line breaks and full URLs.

Do not silently truncate a long evidence record to fit a cell. If a cell exceeds Excel's limits, keep a meaningful bounded excerpt and a reference to a task-owned UTF-8 evidence file, and deliver that file with the workbook when required to preserve the record. Do not add a sidecar merely for decoration or substitute it for the requested workbook.

When a retrieval or quotation limit prevents including requested text, state the limitation and provide the direct source link plus useful search terms. Keep the evidence distinction between having retrieved, having read, and having reproduced a source.

## Verify the actual exported file

Reopen the saved workbook with a reader independent of its in-memory write objects. Check:

1. Worksheet and column order, including the semicolon column immediately after the full expression.
2. The complete row count, original order, duplicates, original name/URL/version mapping, and literal leading-zero identifiers.
3. Every adopted release/default against the source record; no historical request silently represented by a current-page license.
4. Actual package scope for every final license, and the URL/version/build applicability of the returned link.
5. One risk entry per deduplicated selected license item, no display parentheses, intact WITH exceptions and `AND Others`, and the original raw expression retained.
6. No empty copyright cells after the final pass; nonempty notices unchanged; generated notices visibly recorded as generated in existing fields.
7. Successful license decisions unaffected by failed supplementary copyright or link probes.
8. No accidental formulas, corrupt cells, unexplained truncation or missing evidence sidecars.

Review unresolved/error counts and a sample from every source/fallback path actually used. A filename or a write-tool success message alone does not verify the exported artifact. Check the behavioral scenarios in [validation cases](validation-cases.json) when changing this workflow; fixture review does not establish live registry/network coverage.

## Delivery

Return the verified workbook with a usable attachment or file link, the record count, unresolved count, and material version/evidence limitations. Keep any requested explanatory summary separate from the raw workbook.

Send email only when the user has authorized it and the recipient is established. Use the available mail tool with the verified file as attachment; do not assume a particular provider, SMTP account, server, recipient or installed companion. If no sending tool is available, deliver the file and report that email was unavailable. Check existing send state before retrying an interrupted send. A mail service's acceptance supports an accepted/sent state; it does not prove inbox receipt. A delivery retry reuses the existing workbook and does not restart the audit.
