# Native Output and Validation

## Preserve the output contract

Deliver the existing exported workbook with its original worksheet names, configured column order, labels and unresolved values. Do not translate or relabel the native schema, add decorative colors/merged cells, or replace it with a condensed custom report unless requested. Additional explanation belongs in a separate artifact or message.

The standard fields include original input, actual source/version, concluded license, semicolon display, evidence link, risk, copyright, processor status and determination reason. `serial_number` and `package_manager` remain traceable to input. Ecosystem metadata is retained where the exporter already provides it.

## License and risk

- Use `get_concluded_license` and the selected version's current field precedence. It normally prefers `license_file_license`, then `readme_license`, then `license_type` under its validity checks.
- Preserve the original SPDX expression in `concluded_license`.
- Use the existing `concluded_license_semicolon` formatter to flatten AND items, remove grouping parentheses and deduplicate complete display items. Keep OR/WITH content within an item. Preserve the `AND Others` hint without manufacturing a separate risk item.
- Calculate risk from the same deduplicated items with `license_risk.yaml`. Within an OR item use the existing lower-known-risk rule; preserve configured unknown handling. Separate entries with semicolons, including repeated risk labels for distinct license items.
- Keep `Unreachable`, `Unknown` and `Unlicensed` according to processor/exporter semantics. These are audit outcomes, not license grants.

## Copyright

Use existing LLM extraction from the selected package/version evidence. Keep nonempty notices unchanged by the final blank-fill stage. After complete output assembly, final blank notices use:

```text
Copyright <input_name> Original author and authors
```

Earlier processors may already provide another generic notice, such as `Copyright (c) <year> <component_name> original author and authors`. Do not present either form as an extracted owner statement. Missing publication dates must not silently become an invented historical year.

Conda may preserve API license text while separately reading package copyright evidence. Its `conda_copyright_sources` states describe readable sources, not successful copyright extraction. The HF and Conda `metadata_licenses` columns have different source-specific meanings; do not conflate them with concluded SPDX expressions.

## Verify the actual workbook

1. Reopen the generated native workbook. Verify readable sheets, output row count, input order and source mapping.
2. Compare identifiers as strings, including leading zeros, and compare original input URLs/purls and requested versions.
3. Check resolved version and determination reason for defaults or mismatches. The boolean `used_default_branch` alone does not prove a matching release.
4. Inspect final license, display and risk alignment, evidence URL, copyright and unresolved outcomes. Keep unresolved rows in delivery and report their count.
5. Confirm an error in a supplementary field did not replace a known license, version or link. An attractive webpage does not establish artifact scope.
6. Verify delivery using the actual attachment, worker state, API `email_sent`, or SMTP result. Report SMTP acceptance accurately without claiming confirmed inbox receipt.

## When application changes are separately requested

Use the target revision's documented isolated regression approach. Check both CLI and API dispatch and actual Excel export, not only mocked result dictionaries. Include success and missing-evidence paths, network/model errors, identity/version/build/hash mismatches, bounded purl retries, poorer candidate retention, and source-specific protections.

For copyright changes, read fixture archives and run the original copyright function while mocking the external model transport. A fixed mocked copyright return value alone does not prove that actual text reaches extraction. Keep expected failures, skips and deselections separate from passed tests. Production reruns require their own task scope; offline tests do not authorize them.

Testing, reviewing and explaining an existing audit never authorize opportunistic changes to prompts, risk definitions, regex extraction, download paths, version fallbacks, or unrelated features.
