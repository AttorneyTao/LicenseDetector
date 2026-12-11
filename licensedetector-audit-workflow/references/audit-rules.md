# Ecosystem and Evidence Rules

Use this reference for the sources in the requested batch. These are implementation notes, checked against the workspace on 2026-12-01, not a substitute for inspecting a newer selected revision.

## Dispatch and evidence

The CLI and API maintain separate batch dispatchers over shared processors. PyPI/pythonhosted and some NuGet handling also occur inside the shared repository entry. Font mode uses a separate CLI dispatcher.

| Source | Evidence and boundary |
| --- | --- |
| GitHub | Resolve repository, ref and subpath; read license files and README in the selected scope. Default-branch fallback remains possible and must be visible in the result. |
| npm | Select the registry release. The workspace's package-boundary check requires a matching ref/blob path and nearest `package.json` identity/version before accepting GitHub evidence. Otherwise inspect the selected tarball and manifest. Preserve the selected npm version and its default/latest semantics. Verify whether this workspace patch is present in the target deployment. |
| PyPI | Use metadata from the selected release and validate the upstream project relationship. Unmatched GitHub versions must not replace known release-specific license evidence. Preserve existing latest fallback and report the resolved version. |
| pythonhosted | Parse supported sdist/wheel filenames and verify name, version, filename and download path against that release's PyPI JSON before entering the normal PyPI workflow. A download hostname alone is insufficient. |
| crates.io | Normalize a versioned API `/download` URL to the versioned crate page and use the standard crate processor. Do not recreate the removed standalone `.crate` audit path. |
| Maven | Verify license information using the original repository POM, necessary parent POMs, properties and coordinates. Return the applicable versioned `mvnrepository.com` evidence link under the existing normalization rules. |
| Go | Resolve the module and upstream repository. A versioned pkg.go.dev link may be used after the existing Go proxy checks. Do not confuse versioned link selection with a fresh audit of an entire dependency graph. |
| pub | Use pubspec repository coordinates first; when GitHub fails to confirm the release, inspect the selected pub package through its existing processor. |
| NuGet | Use supported package metadata/license evidence; retain the current repository discovery behavior when unavailable. |
| Debian/Ubuntu | Resolve the source package/version, including supported binary-to-source mappings. Read versioned `debian/copyright`; parse DEP-5 before the existing text/LLM fallback. |
| CRAN/Bioconductor | Prefer verified package pages, DESCRIPTION and explicitly linked license files. Historical versions cannot borrow the current page's license. Bioconductor history follows published same-package release links. Reuse shared archive analysis after a web-evidence miss. |
| Conda | Resolve channel, package, actual version, and selected builds/label. Keep API license determination separate from package-download copyright supplementation; see below. |
| Hugging Face | Read metadata and permitted small text at the resolved commit. No weights, snapshots, full repositories, or generic archive downloads. Unsupported/missing HF inputs remain isolated from other ecosystems, final purl retry and generic link optimization. |
| Fonts | Use the existing font CLI mode and site adapters. Keep the original requested version without claiming a verified historical font version unless the processor actually confirms it. Do not apply the software dispatcher wholesale. |

## Conda field-specific evidence

For a successful release API license analysis:

- Keep the verified release API URL, license expression, actual version and risk input.
- Read the specified build, or all matching builds of the selected version when unspecified. Deduplicate basenames and evidence text; current per-row download concurrency is three.
- Reuse the shared downloader, available SHA-256 checks, and manifest validation for name/version/build and available platform data.
- Read the implemented metadata/license/copyright/README locations. `.conda` extraction reads its info archive, not the binary payload. Arbitrary nested source and binary inspection are outside this supplement.
- Send collected text to the original LLM copyright function. Copy only copyright and provenance into the API result, never the archive's license/link/status fields.
- Missing files, network failures, manifest/hash errors, or model failures preserve the API license result. A provenance state of `read` proves text was read, not that a genuine copyright notice was found.

When no recognizable API license exists, the older license fallback is separate: a uniquely selected build may be downloaded and audited. Multiple unspecified builds do not permit selecting one arbitrary archive to represent the whole version. A pinned file may use manifest-validated fallback when API access fails. Without verified API evidence, do not fabricate an API license link.

Retain every raw build license declaration in the existing metadata fields. Only identical GNU-family, identical-version standalone `-only` / `-or-later` pairs may narrow to `-only`. Expression cleanup applies this reduction to AND siblings, preserving OR branches and WITH exceptions. Other license relationships continue through SPDX analysis.

## Final fallbacks and links

- Use the application's existing conditions for shared archive analysis. Official Conda URLs skip the outer duplicate archive audit; HF skips it entirely. Some other ecosystems retain their own download helpers.
- Final purl retry applies when prior license evidence is unavailable or eligible versioned GitHub requests used the default branch. Each original row gets at most one such retry; an input already expressed as purl is not recursively retried.
- Supported construction currently includes cargo, npm, pypi, maven, golang, pub, nuget and deb with configured aliases. Do not invent missing namespaces or add Conda/R mappings.
- Adopt a purl candidate only under the existing license and version-link checks. Retain the original when the candidate is invalid, poorer or fails.
- Final webpage selection changes `license_files` only. Keep accurate license/containing pages when available; retain the download link when no suitable page can be verified. This stage cannot repair an earlier wrong package/license association by making its URL look better.

## Source map to inspect

Use the target revision's `main.py`, `api.py`, `core/github_utils.py`, ecosystem `*_utils.py`, `core/archive_utils.py`, `core/purl_fallback.py`, `core/license_links.py`, `core/utils.py`, `core/conda_spdx.py`, `prompts.yaml`, and `license_risk.yaml` as authoritative implementation references. Project `docs/AUDIT_FLOW.md`, `docs/CONDA.md`, `docs/HUGGINGFACE.md` and `docs/INPUT_OUTPUT.md` provide navigation when present.
