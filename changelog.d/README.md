# Changelog entries of the next release

Each change brings its entry as a file of its own, so that two open pull requests do not meet in
`CHANGELOG.md`. Name it after the issue or pull request, a word or two, and the group:

    changelog.d/3013-pool-flows.added.md

The groups are `added`, `changed`, `deprecated`, `removed`, `fixed` and `security`. The file holds
the entry as it will stand in `CHANGELOG.md`: one or more list items that start with `- `, with
further lines indented by two spaces. A change with entries in two groups has two files.

Do not edit `CHANGELOG.md` itself, except to correct what is there. At a release,
`python scripts/collect_changelog.py` moves the entries into its `[Unreleased]` section and deletes
the files (`RELEASE.md` section 7). `python scripts/collect_changelog.py --check` says whether the
files are well formed, and `python/tests/test_changelog_entries.py` checks the same.
