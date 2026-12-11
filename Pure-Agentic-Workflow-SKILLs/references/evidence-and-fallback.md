# Evidence and Bounded Fallback

## Evidence record

For each row, retain original input and effective ecosystem coordinates, requested and actual version, ref/commit, subpath and build when relevant. For every source record its URL, retrieval outcome, package/version relationship, relevant text or file path, and the field it supports. A local archive additionally needs its source URL, available digest and manifest check. Record inaccessible evidence without treating it as absent license evidence.

Keep this record in `license_analysis` and a task-owned working record when more detail is needed. It must be sufficient to explain why the selected license covers the selected artifact. A generated link, package name similarity, HTTP 200, or repository badge cannot replace this relationship.

## Source applicability

Evaluate evidence in this order: identity, version, package/subdirectory/build scope, then license content. Exclude an unrelated or mismatched source before applying content priority. Among applicable sources, a package-specific license file normally leads an explicit package README statement, followed by the selected release's registry declaration. A registry's current metadata must not override a historical artifact's verified terms.

Conflicting evidence requires reading the scope and publisher's wording. Retain both declarations and explain the chosen result. Do not mechanically join mutually inconsistent declarations with AND or OR. A same-version archive can clarify which terms were actually shipped. A website's general footer governs that website unless it explicitly covers the component.

For a monorepo, confirm the nearest package manifest's identity/version, the selected revision and package path. A root license may be used only when its applicability to that package is established. Preserve separate bundled-file terms. An upstream link in metadata alone does not establish any of these facts.

## Transition rules

Maintain a row-local `attempts` list with stage, source, purpose and outcome. The same coordinates/stage are not restarted after a failure. A transient retrieval failure may be retried twice; move on or record the limitation after that. Cache successful reads for identical source identity and revision. Respect rate limits and stop when required access or tool support is unavailable.

| Current state | Eligible next action | Preservation rule |
| --- | --- | --- |
| Scoped license evidence is adequate | Finish license decision; collect missing copyright separately | No further license search solely to obtain a different label or prettier URL |
| Registry page/metadata lacks an explicit usable declaration | Read explicit linked terms or a verified same-release repository path | Same package, version, and scope must be established |
| Repository fails to verify the package's requested release | Read that ecosystem's selected-release metadata/page, then verified archive if necessary | Keep the requested version separate from any adopted default |
| Web evidence for a supported distribution is insufficient or conflicting | Inspect a verified distribution with the common archive procedure | Do not install it or search another ecosystem |
| All eligible source stages lack a license, or a versioned GitHub input resolved only to the default branch | One coordinate-based purl retry, if eligible below | Retain a better existing result if the candidate fails |
| License confirmed but copyright absent | Read additional scoped text; Conda may inspect matching builds | Never replace license, version or license link through this supplement |
| Final link is a download | Verify a source-related license or containing webpage | Only `license_files` may change |
| All eligible stages exhausted | Return the supported outcome and recorded reason | Do not invent a grant or hide the row |

Some sources have protected transitions: HF never leaves its own repository path; Conda never enters an outer generic archive/purl loop; font audits never enter software purl fallback; CRAN/Bioconductor archive failures never trigger an invented R purl mapping. Explicit GitHub source archives remain bound to their repository/ref/path. A `packages.debian.org` input retains its suite and architecture rather than being reconstructed as a generic distribution-free purl.

## Version fallback

Follow the source-specific rules for latest/default behavior. Do not return `Unknown` solely because a requested release was unavailable if a valid same-package default is permitted. A default result must include actual version/ref and reason, with `used_default_branch=true` for compatibility even on registries. A hard artifact pin is not silently replaced by another archive. Authorization for an audit does not authorize guessing a namespace, distribution, channel, build or unrelated project.

When a requested version remains unverified, the available result describes only the actual audited version. Never put the requested version into the result merely to make it appear exact. A verified registry release outranks a default-branch license for an exact-version request.

## One final coordinate retry

This is an agent lookup using package coordinates; no existing purl processor or audit API is required.

Eligible managers and aliases are cargo/crates.io, npm/yarn/pnpm, pypi/pip, maven/gradle, golang/go, pub/dart/flutter, nuget, and deb/apt. Require supplied package-manager and name coordinates; preserve namespace and supplied version. Maven needs `groupId:artifactId` or `groupId/artifactId`, Go a full module path, npm its full scoped name, and Debian its established distribution. Do not fabricate missing coordinates. Percent-encode purl components correctly and decode only for identity comparison.

Try at most once per original row. Inputs already expressed as purls have already used this route. Skip protected sources above. The retry may read the matching registry's evidence and its eligible archive; it may not call the original fallback controller recursively. Treat package download and webpage probes as evidence stages of this same attempt.

Adopt only a candidate with an applicable license. For a supplied version, require verified matching release evidence and a link representing that release; include the proof in the record. String similarity in a URL is insufficient. Preserve an original exact-release result. On timeout, unresolved identity, wrong version, invalid expression, or a poorer candidate, keep the original result and record the failed attempt.

## Common archive procedure

Use generic download and archive/file tools. First associate the distribution with the selected registry release or explicit input. Verify a published digest when available. Reject a mismatched name, version, build or artifact path. Check available HTTP sizes and enforce finite download/extraction limits appropriate to the task; report limits that prevent complete inspection.

List entries before reading or extracting. Prevent absolute/traversal paths, symlink escapes and decompression expansion beyond the working limits. Inspect the manifest and relevant text without executing hooks, installers, binaries or source. Never require a full dependency installation to read a license.

Read actual `LICENSE*`, `LICENCE*`, `COPYING*`, `NOTICE*`, `COPYRIGHT*`, scoped README license sections and manifest license fields. R `DESCRIPTION` is a first-class evidence file, including its explicitly referenced files. Follow local license references within the package boundary. Include clearly bundled third-party evidence, with scope recorded. Do not recursively download dependency graphs unless requested.

Handle tar/zip and ecosystem containers through the same capability. A `.crate` first uses the standard crate evidence route; `.nupkg`/wheel are zip containers; R source packages are tarballs; `.conda` requires only its info metadata archive for this audit. If compression support is unavailable, report the limitation and preserve existing evidence.

## Final evidence link

Select a reachable license file webpage, or a verified package/version page containing the applicable declaration. Prefer the precise subpackage path and revision over a repository root. An unversioned page can support a requested version only when the evidence relationship is established; otherwise explain its actual/default scope.

Maven uses the applicable versioned `mvnrepository.com` page as its presentation link while retaining the verified POM as provenance. Probe the page; if inaccessible, record that condition and keep the verified versioned target as an explicitly unverified presentation link, without claiming its content was read. Conda API-success results retain their verified release API link even when copyright came from downloads. HF returns commit-pinned license/card blob pages only.

If a proposed replacement page is unavailable, has different terms, loses version/package scope, or cannot be read, retain the existing valid link and reason. A downloadable package is the final fallback when no suitable evidence webpage exists. A universal license-text page identifies terms but does not establish which package uses them; retain a package-applicable source as the final link.
