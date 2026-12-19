# Release Process

This project uses Semantic Versioning (`MAJOR.MINOR.PATCH`) and Conventional
Commits. The version is stored in three places and kept in sync by
`scripts/release.py`:

- `src/version.py`
- `pyproject.toml`
- `frontend/package.json`

## Versioning policy

- `MAJOR`: incompatible API, data contract or configuration changes.
- `MINOR`: backward-compatible features (new endpoints, models, workflows).
- `PATCH`: backward-compatible fixes, documentation and test-only changes.

Pre-1.0 releases use `0.MINOR.PATCH`; breaking changes still bump `MINOR` and
are marked with a `!` and `BREAKING CHANGE:` footer in the Conventional Commit.

## Release steps

1. Ensure `main` is green and every merged change has a Conventional Commit subject.
2. Bump the version:
   ```bash
   python -m scripts.release --bump minor
   ```
3. Move the `Unreleased` section in `CHANGELOG.md` to the new version and date.
4. Commit:
   ```bash
   git commit -am "chore(release): v0.2.0"
   git tag -a v0.2.0 -m "Release v0.2.0"
   git push origin main --follow-tags
   ```
5. `.github/workflows/release.yml` validates the tag against the version files
   and `CHANGELOG.md`, generates notes with `scripts/release_notes.py` from
   commits in the tag range plus merged pull requests from `gh pr list`, and
   creates or updates the GitHub Release.

## Release notes generation

`python -m scripts.release_notes --from-tag v0.1.0 --to-ref v0.2.0 --version v0.2.0 --pr-json prs.json --out release-notes.md`
groups commits by Conventional Commit type (`feat`, `fix`, `perf`, `security`,
`docs`, `test`, `build`) and appends merged pull request titles. Commit bodies
and subjects referencing `#123` include that reference in the note.

## Post-release

- Verify the GitHub Release asset notes match `CHANGELOG.md`.
- Rollback a bad model with `python -m scripts.check_drift --rollback-previous`.
- Record incidents in the operations runbook process.
