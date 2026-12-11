# License, Copyright and Risk Decisions

## Analyze the retrieved text

Use explicit text from the selected artifact's evidence. An identifiable grant/body, `License:` field, `SPDX-License-Identifier`, readable license badge, or explicit licensing sentence may establish terms after identity/version/scope checks. A familiar project name, an install guide, dependency names, the bare word license, or a link to unread terms cannot.

For every identified license, record the supporting source and passage, applicable files/package and whether it is a main grant, bundled-component obligation, alternative, or exception. Keep the observed declaration separately from a normalized identifier. Use the [SPDX License List](https://spdx.org/licenses/) to verify exact standard IDs and distinguish similarly named variants. For custom terms use a stable `LicenseRef-...` with the actual terms and source recorded; do not label an unfamiliar license MIT-like merely because it seems permissive.

When text only names an external license file, read it before deciding. A notice or copyright statement without licensing language does not establish a license. Treat missing sources, inaccessible sources and ambiguous relationships distinctly.

## Build the concluded expression

- Use AND for simultaneous applicable licenses, including bundled material actually within the audited scope.
- Use OR only for evidenced alternative grants. Two disagreeing pages or a metadata array alone do not prove alternatives.
- Keep a license's `WITH` exception attached to that license. Preserve `-only`, `-or-later` and `+` semantics; a bare GNU family name does not establish a version.
- Preserve grouping and the standard SPDX precedence: WITH, then AND, then OR. Use explicit parentheses whenever the observed relationship needs clarification.
- A declared runtime dependency is not proof that its code is bundled. Do not turn a dependency list into an exhaustive AND expression.

Among applicable sources, use scoped license-file evidence, then explicit scoped README evidence, then a verified release declaration. Resolve scope/conflict before applying that preference. Preserve rejected declarations and reasons. A more specific bundled license is not automatically inconsistent with the main grant.

Set `has_license_conflict=true` when applicable sources genuinely disagree about the same material, or their relationship remains unresolved. Do not combine contradictory assertions into an invented solution. If a reliable scoped source settles the issue, retain that conclusion and explain the conflict; otherwise use `Unknown` and preserve the raw declarations.

When no license is concluded, use `Unreachable` for evidence retrieval/processing failure, `Unknown` for unsupported/ambiguous or incomplete determination, and `Unlicensed` only after a completed readable-scope review found no grant. An explicit npm `UNLICENSED` is a no-grant declaration. These markers describe audit outcomes; none is an open-source grant. An error in a supplemental copyright task never converts a confirmed license into one of these markers.

Record discovered bundled/third-party paths. Use `AND Others` only as a compatibility hint when actual third-party material was found and its licensing remains unresolved. Keep it separate from valid SPDX semantics and retain the reason/path; it is no substitute for auditing known bundled terms. Never add this hint merely for an external dependency list.

Reference: [SPDX license expressions](https://spdx.github.io/spdx-spec/v2.3.1/SPDX-license-expressions/).

## Limited Conda intersection rule

Retain every original matching-build declaration before normalization. For the selected Conda build set, an AND group can reduce a standalone pair with the same GNU family and version from `X-only AND X-or-later` to `X-only`. Apply this only to GPL, LGPL or AGPL pairs such as `GPL-3.0-only` and `GPL-3.0-or-later`.

Do not reduce across different families, versions, OR alternatives, or WITH exceptions. Nested conjunctions may be flattened only within their own group. Do not remove a constraint outside a branch using a term inside that branch. Other relationships require the ordinary SPDX expression analysis above. In particular, `GPL-2.0-only AND GPL-3.0-or-later`, `GPL-3.0-only OR GPL-3.0-or-later`, and `GPL-3.0-only AND (GPL-3.0-or-later WITH Classpath-exception-2.0)` retain their relationships.

This reduction is scoped to aggregating Conda declarations across the selected build set. It is not a general cleanup rule for every component's declared expression. Raw `metadata_licenses` never loses the original statements.

## Extract software copyright

Read the actual evidence using language understanding. Capture exact notices, including nonstandard phrasing, symbols, years/ranges, multiple holders, line breaks and names as published. Return all distinct applicable notices, separated by semicolons if a single-cell representation is needed. Keep source paths and which material each notice covers.

Exclude:

- License placeholders such as `Copyright [yyyy] [name of copyright owner]` and unfilled sample notices.
- Generic obligations referring to a copyright notice, including Apache's general references to retaining notices.
- The copyright of a license document itself when it does not identify the audited software's owner.
- Unrelated website footers, advertising, dependency examples, POM descriptions, author/maintainer lists and package/channel owners presented without an actual notice.

The holder's name alone is not a reason for rejection: a real software notice naming a license publisher can still be valid. Determine the role of the text. Do not restrict extraction to a finite regex list, infer a year, or manufacture a holder from repository coordinates. An explicit scoped `Copyright:` metadata field can supply evidence; bare authorship cannot be relabeled copyright.

If one source lacks a notice, inspect other scoped license/NOTICE/COPYRIGHT/README or publisher-linked text. Use a verified package where the ecosystem permits a copyright supplement. A failed supplement preserves all confirmed license fields. Keep `copyright_notice` empty until final assembly when no actual notice was found; the final fill rule is defined in the output reference.

## Risk policy

Load [risk-policy.yaml](risk-policy.yaml) from this skill. This is a product classification policy, including historical aliases and output labels. It does not rewrite license identity or decide actual legal compatibility. Preserve it unless the user explicitly changes the policy. Unknown custom terms remain unknown; a risk alias does not authorize asserting an SPDX license.

Match IDs case-insensitively. For risk lookup only, strip terminal `+`, `-only` or `-or-later`; treat WITH as the base license's configured risk and preserve the exception in all license fields. Ignore the structural `Others` marker. Known categories and their bundled aliases retain their configured low/medium/high values. The default is unknown. Output the configured labels, including their original language.

For an SPDX expression's overall risk, respect parentheses and standard operator precedence. AND takes the highest category according to the supplied severity order; unknown does not override a known level under this inherited policy. OR chooses the lowest determinate risk; if all branches are unknown, its risk is unknown. Keep unresolved terms visible in the evidence record even when the selected alternative has a known risk. WITH does not adjust the base risk under this policy.

## Semicolon display and matching risk entries

`concluded_license` retains the original complete expression. Produce `concluded_license_semicolon` and `risk_level` from the same selected and deduplicated item list.

The inherited presentation policy chooses a lower-risk OR option before listing AND items. Its presentation grammar treats WITH as one item, parentheses as grouping, OR choice before surrounding AND enumeration, and semicolons as AND separators. This display convention also applies to mixed unparenthesized legacy input. It is distinct from standard SPDX parsing; never feed the display back into license evidence or alter the raw expression to match it.

For each OR group, compare each alternative's overall risk; an alternative containing an AND group uses that group's highest configured risk for comparison. Select the lowest determinate alternative. Ties retain the first alternative in source order. Recurse within the selected branch, then flatten the surviving AND items in their original order. Keep WITH attached to its license. Deduplicate complete items by case-insensitive text and normalized whitespace; preserve the first spelling. Distinct exceptions and distinct GNU suffixes remain distinct items unless the Conda-only rule already applied.

Join items with `; ` and omit grouping parentheses from this display. Append any original `AND Others` hint once, preserving its case/wording; never produce `; Others` or a risk entry for it. Look up risk for each deduplicated item and join configured labels with `;`. Different license items can have identical risk labels, so retain repeated labels. A row with no actual items has the configured unknown label.

| Raw expression | Semicolon display | Risk keys before label lookup |
| --- | --- | --- |
| `MIT AND (Apache-2.0 AND MIT)` | `MIT; Apache-2.0` | `low;low` |
| `(MIT OR GPL-3.0-only) AND LGPL-2.1` | `MIT; LGPL-2.1` | `low;medium` |
| `MIT OR GPL-3.0-only AND LGPL-2.1` | `MIT; LGPL-2.1` | `low;medium` |
| `GPL-3.0-only OR (MIT AND LGPL-2.1)` | `MIT; LGPL-2.1` | `low;medium` |
| `(MIT AND GPL-3.0-only) OR (Apache-2.0 AND MPL-2.0)` | `Apache-2.0; MPL-2.0` | `low;medium` |
| `MIT OR Apache-2.0` | `MIT` | `low` |
| `LicenseRef-Unmapped OR MIT` | `MIT` | `low` |
| `GPL-2.0-only WITH Classpath-exception-2.0 AND MIT` | `GPL-2.0-only WITH Classpath-exception-2.0; MIT` | `high;low` |
| `MIT AND MIT and others` | `MIT and others` | `low` |
| `GPL-3.0-only AND GPL-3.0-or-later` outside Conda normalization | `GPL-3.0-only; GPL-3.0-or-later` | `high;high` |

For malformed raw expressions, retain the original and its raw declarations, record the syntax problem and avoid making a new OR-choice licensing claim. Attempt correction only when the source unambiguously supplies the intended relationship. An unresolved malformed expression must remain `Unknown` with its evidence retained. This protects the audit from treating display cleanup as a substantive grant.
