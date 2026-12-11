# Ecosystem Audit Rules

Read only the sections needed for the input. Public registry APIs, metadata, package pages and source hosts are evidence sources; the agent makes the audit decisions directly.

## Routing and coordinates

Recognize the actual hostname and path, not a substring in a query or an arbitrary lookalike domain. Use explicit coordinates when a URL is missing or generic. Preserve raw input and record normalization. Decode scoped names and purls without losing namespace, version, qualifiers or subpath. A URL/purl-embedded package identity and version bind that source; explain conflicts with separate input columns.

| Ecosystem | Coordinates and primary evidence |
| --- | --- |
| GitHub/source repository | owner, repository, revision, subpath; files at the resolved revision |
| npm | full package name and selected release; registry release metadata and package manifest |
| PyPI | normalized project name and selected release; release JSON and distribution metadata |
| crates.io | crate and selected release; version registry declaration and package page |
| Maven | groupId, artifactId, version and repository; verified POM and necessary parents |
| Go | full case-sensitive module path and module version; proxy metadata, go.mod and scoped source |
| pub | package and release; release API, pubspec and package/source license |
| NuGet | package ID and release; service-index-discovered registration, nuspec and license |
| Debian/Ubuntu | distribution, source package, version, suite/architecture when supplied; versioned copyright |
| CRAN/Bioconductor | case-sensitive package, package version and Bioconductor release/section; package page and DESCRIPTION |
| Conda | channel, package, version, optional label/subdir/build; release API and verified build info |
| Hugging Face | repository type, owner/repository, revision and optional path; commit-pinned card and small text |
| Fonts | family, publisher, requested release/source; actual font license and publisher statements |

For other source hosts, use their public repository file/tree interfaces and explicit revision identifiers under the repository rules. When no reliable package/project identity can be established, retain the row as unresolved. A search can discover a candidate; primary evidence must establish the relationship before acceptance.

## GitHub and source repositories

1. Resolve owner/repository, tree/blob/archive revision and path. Inspect tags/branches or commit metadata to verify requested versions, including component-prefixed monorepo tags. Do not equate a substring match with a version. Resolve slash-containing refs using actual refs; pin accepted evidence to the resolved ref or commit.
2. Read applicable package-local license/README/NOTICE and explicitly applicable ancestor terms. Confirm nearest manifest identity/version in monorepos. Keep root and subpackage terms separate when their applicability differs.
3. If the requested release cannot be established, inspect the same repository's default branch when allowed. Record its actual ref/commit and `used_default_branch=true`. A supplied package-manager/name permits the final coordinate retry for a version-accurate package release.
4. An explicit source archive stays bound to its repository/ref/path. Inspect that source if web files cannot be read. Do not reinterpret the archive name as an unrelated registry package. An external repository must be tied to the requested project by primary source information.

Tag pagination may be needed to locate historical releases. Search targeted refs before traversing every tag; record a tool/rate-limit boundary if history remains incomplete.

## npm

Use `https://registry.npmjs.org/<encoded-name>` to inspect available versions, dist-tags and repository coordinates, and the selected version record for license, repository/directory, gitHead and `dist` information. Preserve `@scope/name`. The versioned presentation page is `https://www.npmjs.com/package/<name>/v/<actual-version>`.

Try the exact requested release and evidenced tag/range resolution. If the requested version is missing, a matching repository release is usable only after verifying the package manifest and applicable license at that ref. If neither npm nor the repository can confirm the request, the same package's registry default/latest may be audited; record actual version and reason. Do not return a fabricated requested-version result.

Repository evidence requires a selected ref, a readable package-scoped file and the nearest `package.json` with matching `name` and `version`. Use `repository.directory` as a locator to verify, not automatic proof. A monorepo root MIT license cannot override a published subpackage BSD declaration without establishing scope.

When repository scope is unverified, declarations conflict, or web evidence is insufficient, inspect the selected record's `dist.tarball`. Verify published integrity/digest when available and the archive's `package.json`. Read shipped license/NOTICE files and any `SEE LICENSE IN <file>` reference. Keep the selected release's terms and actual version. An author/maintainer entry is not a copyright statement. Never run npm install or package lifecycle scripts.

Reference: [package.json fields](https://docs.npmjs.com/cli/v11/configuring-npm/package-json/).

## PyPI and pythonhosted

Read `https://pypi.org/pypi/<name>/<version>/json` for the selected release. Use current project JSON only to resolve the default or available releases. Inspect `license_expression`, `license`, classifiers, description and explicit project URLs together; preserve differing declarations and verify current versus historical scope. A GitHub/default-branch license cannot displace verified release-specific terms.

For a download input, parse the supported source/wheel filename and verify name, version, filename and complete download path against that release's JSON `urls`. A `files.pythonhosted.org` hostname by itself proves neither identity nor version. Prefer `https://pypi.org/project/<name>/<actual-version>/` as containing evidence where it shows the terms.

Missing requested releases may use the same project's verified default/latest when exact-release evidence cannot be established; record the reason and actual version. Use a verified sdist or wheel only for missing/conflicting fields, reading `PKG-INFO`, `METADATA`, license files and notices. Do not import/install the distribution. Do not select a similarly named project.

Reference: [PyPI JSON API](https://docs.pypi.org/api/json/).

## crates.io

Normalize `https://crates.io/api/v1/crates/<crate>/<version>/download` to `https://crates.io/crates/<crate>/<version>` before auditing. Use the standard crate route for all such inputs. Read version metadata at `https://crates.io/api/v1/crates/<crate>/<version>` and the package page; the version's license declaration is primary scoped registry evidence. Preserve its SPDX alternatives and any `license_file` reference.

Use the declared repository only after checking revision/package scope; do not borrow current root terms for an older release. Resolve missing requested versions against the same crate's published versions/default and report any actual default. If necessary, inspect the verified release through the common archive procedure and its Cargo manifest. This stays within the crate route and has no separate recursive `.crate` workflow.

Reference: [Cargo manifest license fields](https://doc.rust-lang.org/cargo/reference/manifest.html#the-license-and-license-file-fields).

## Maven

Recover full GAV coordinates from an artifact page, repository path or explicit input. For a supplied versioned URL retain that version; conflicting input is recorded. Fetch the original repository's POM at `<base>/<group/path>/<artifact>/<version>/<artifact>-<version>.pom`. Google Maven hosts AndroidX; do not assume every artifact is in Maven Central. Use the relevant repository's metadata for genuinely unversioned inputs. Snapshot versions require the published timestamped artifact mapping.

Verify effective GAV, including inherited properties, before accepting a POM. Read direct `<licenses>`; if absent, follow verified `<parent>` coordinates and license inheritance, resolving property placeholders. Bound parent traversal to five levels with cycle detection. A dependency POM or unrelated parent project must not replace the requested artifact. Retain all applicable declarations; infer OR only from actual alternative-grant evidence.

POM license content can establish the license. Missing copyright may be sought in the same artifact's source/license files. `<developers>`, organization names, project descriptions and maintainer lists do not constitute copyright notices. Avoid treating every POM comment or license-document attribution as software copyright.

Present the final license link as `https://mvnrepository.com/artifact/<groupId>/<artifactId>/<actual-version>`. Retain verified POM/parent URLs and relevant text in provenance. If that presentation page cannot be read, mark it unverified while preserving the exact versioned target and POM evidence. A default-branch GitHub page cannot replace this exact-release presentation. If the artifact has no license declaration, verify its linked source release, then use only the eligible bounded fallback.

Reference: [Maven POM licenses](https://maven.apache.org/pom.html#licenses).

## Go

Keep the full module path, major-version suffix and submodule boundary. Query a verified Go proxy's `<escaped-module>/@v/<version>.info` and `.mod`; use `@latest` only for allowed default selection. Go proxy paths escape uppercase letters; do not lowercase the module identity. Match pseudo-versions to the published commit/time evidence.

Read pkg.go.dev's versioned license section and the corresponding scoped repository files. Verify `go.mod` module identity and module subdirectory at the source ref. When GitHub version resolution fails, a verified proxy release and its actual license evidence can support `https://pkg.go.dev/<module>@<actual-version>?tab=licenses`. A successful version-info request alone does not prove a license. If required, inspect the verified module source zip using the common procedure. Do not fetch the dependency graph as part of a single-module audit.

Reference: [Go module proxy protocol](https://go.dev/ref/mod#goproxy-protocol).

## pub

Read `https://pub.dev/api/packages/<name>` and `/versions/<actual-version>`. Verify `pubspec.name`, selected version, repository/homepage and returned archive URL. Resolve requested versions against published releases; record a selected default when exact resolution fails. Prefer `https://pub.dev/packages/<name>/versions/<actual-version>` when it contains applicable license evidence.

Check repository evidence at the package's matching release and subdirectory. If that release cannot be confirmed or its scope is uncertain, read the selected pub archive's pubspec, LICENSE and notices through the common procedure. Preserve a valid pub release when a repository fallback fails.

Reference: [pub repository API](https://github.com/dart-lang/pub/blob/master/doc/repository-spec-v2.md).

## NuGet

Discover endpoints from `https://api.nuget.org/v3/index.json`. Read registration/catalog data for the selected package ID/version, including paginated registration leaves where needed. Inspect `licenseExpression`, `licenseUrl`, package project/repository information and published file references; do not confuse catalog entries for other versions. Present the verified containing page at `https://www.nuget.org/packages/<id>/<actual-version>`.

When metadata refers to an embedded license or lacks usable terms, read the verified `.nupkg` as a zip: check nuspec ID/version and its `<license type="expression|file">`, then the referenced file and notices. A repository is supplementary and needs matching release/package scope. Do not execute assemblies or restore dependencies. Record any default-version adoption explicitly.

Reference: [NuGet license metadata](https://learn.microsoft.com/en-us/nuget/reference/nuspec#license).

## Debian and Ubuntu

Retain distribution, source/binary package, version, suite and architecture. Use official package metadata to map binary packages to their corresponding source and version. Do not confuse an epoch-stripped display with a different source release. `packages.debian.org`, sources.debian.org, Debian snapshot and Ubuntu/Launchpad evidence have distinct distributions and history; preserve those constraints.

Read the applicable source release's `debian/copyright`, for example `https://sources.debian.org/src/<source>/<version>/debian/copyright/`. Parse DEP-5 stanzas, their `Files`, `Copyright`, license names and referenced license paragraphs; preserve primary versus bundled-file scope. For non-DEP-5 text, read it directly and interpret actual grants. Read a corresponding source archive only if necessary. A generic `deb` coordinate retry must not discard a supplied suite/architecture or switch Debian to Ubuntu.

Reference: [machine-readable copyright format](https://www.debian.org/doc/packaging-manuals/copyright-format/1.0/).

## CRAN and Bioconductor

Recognize official CRAN/package pages, known CRAN mirrors and versioned source tarball paths. Parse `<Package>_<version>.tar.gz` with case preserved. For CRAN first inspect `https://cran.r-project.org/web/packages/<Package>/index.html` and the published DESCRIPTION. The page's Package and Version must support the requested artifact before using its License field.

For Bioconductor retain `release`, `devel` or a numeric release plus `bioc`, `data/annotation`, `data/experiment` or `workflows`. Inspect `https://bioconductor.org/packages/<release>/<section>/html/<Package>.html`. Resolve release aliases to the actual numeric release where available. Follow only published same-package historical release links; a numeric-release input is not an invitation to traverse unrelated releases.

Read `DESCRIPTION` as DCF with continuation lines. `License: MIT + file LICENSE` requires both the named license and its referenced file; `file LICENSE` alone is not a known SPDX license. In R license syntax, `|` provides alternatives and version constraints need exact translation: `GPL (>= 3)` supports `GPL-3.0-or-later`; `GPL-3` supports the specified version. Preserve unclear declarations without guessing their relationship. Review Author/Copyright fields as evidence candidates; authorship alone does not establish a notice.

A current webpage with a different package version cannot establish the historical request's terms. If matching page/description/files are insufficient, inspect the exact verified source tarball, including archive-history paths. Reuse the common archive procedure. No separate R downloader, guessed GitHub project or invented R purl fallback is needed. Return a matching evidence webpage when possible; otherwise retain the audited download URL.

Reference: [Writing R Extensions: licensing](https://cran.r-project.org/doc/manuals/R-exts.html#Licensing).

## Conda and Anaconda

Parse explicit `anaconda.org`, `api.anaconda.org` and `conda.anaconda.org` package/release/download coordinates. Preserve channel, name, label, version, subdir and build basename. Read package metadata at `https://api.anaconda.org/package/<channel>/<name>` and the selected release at `https://api.anaconda.org/release/<channel>/<name>/<version>`. Confirm identity, selected version and matching distributions from the response.

A package-level URL may select the verified default/latest when the requested version is unavailable; record that result. An explicitly pinned release/build is not silently changed to another version. An unspecified build does not identify a unique platform: retain all matching builds and all distinct nonempty raw license declarations in `metadata_licenses` and the evidence record. Do not choose one favorable build.

Analyze the retained declarations as constraints covering the requested build set. Keep each build's SPDX alternatives and exceptions. Only identical GNU-family, identical-version standalone `-only`/`-or-later` pairs can reduce to `-only` in a conjunctive set. Preserve raw declarations, OR branches and WITH exceptions. See the exact reduction rules in the license reference; do not invent other intersections.

After release API licensing succeeds, keep its expression, version and API link. Download the matching build(s) solely to supplement missing software copyright. Verify available SHA-256 and `info/index.json` name/version/build/subdir against metadata. Inspect `info/about.json`, `info/licenses`, `info/recipe`, `info/test` license references and relevant small text. Deduplicate repeated sources/notices. For `.conda`, read only the info archive, including zstd handling; exclude the binary payload.

Copyright errors, unreadable files or digest failures leave the confirmed API license intact. Record each source and outcome. If metadata has no usable license, a uniquely determined build can be audited for license through the common archive procedure. Multiple unspecified builds do not permit one arbitrary archive to represent the whole release. A pinned file may be examined after API failure only when its manifest verifies the input, and cannot produce a fabricated API-success link. No outer generic/purl retry follows this route.

Reference: [Anaconda package API](https://api.anaconda.org/docs).

## Hugging Face

Distinguish model repositories from `/datasets/` and exclude Spaces, collections and user pages. Use the repository's metadata API to resolve the requested revision, then pin all evidence to its actual commit. A missing revision permits only the same repository's main revision, recorded as a default. Verify input file/directory existence in that commit's file list.

Read the scoped LICENSE/README/NOTICE and card metadata at the pinned commit. Check ancestor terms only when applicable. License links explicitly declared by the publisher may be followed as text evidence; never send private credentials to an external host. Card links to base models, training data or example code do not automatically govern the audited repository. A list of card license labels does not establish AND or OR.

Do not download weights, dataset shards, repository snapshots or archives, clone the repository or load a model. This includes `.safetensors`, `.bin`, `.gguf`, `.pt`, `.pth`, `.ckpt` and `.onnx`. Check redirects and content types before body reads. Use only metadata and small license/card text; retain finite text/file-count limits and report unreadable evidence. Present commit-pinned license/card blob pages. Missing evidence, access denial or unsupported HF paths never enter another ecosystem, archive fallback, coordinate retry or generic link rewrite.

Reference: [Hugging Face Hub API](https://huggingface.co/docs/hub/api).

## Fonts

Confirm family, actual font distribution/publisher and available version; record historical-version limits. For Google Fonts inspect the actual family directory, METADATA and its license file rather than assuming OFL. For Fontshare inspect the actual family's published `itf_ffl`/`sil_ofl` terms, preserving custom ITF terms separately from OFL-1.1. For other sites read the actual authorization/licensing section and explicitly applicable terms; a free-download button proves no grant.

Read font-specific exceptions, reserved names, embedding statements and copyright as actual evidence. A family designer/website owner is not automatically the copyright holder. Repository fonts use the same revision and path checks as other repositories. Keep fonts within this source route; do not apply software package purl fallback. An unlisted font remains unresolved rather than automatically permitted or prohibited.
