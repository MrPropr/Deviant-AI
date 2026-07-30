# Repository Governance

The following are recommended maintainer actions for the GitHub `main` branch.
They are not claimed to be enabled by this repository change.

- Require pull requests before merging.
- Require at least one approving review.
- Dismiss stale approvals when relevant commits change.
- Require the CI `test` job and, where workable, require branches to be up to
  date before merging.
- Block force pushes, branch deletion, and direct pushes to `main`.
- Do not permit draft pull requests to merge.
- Keep auto-merge disabled for research changes so the final scientific review
  remains deliberate.
- Review changed scientific CSV and PNG artifacts separately from code and
  prose. Confirm their public inputs, numeric provenance, and privacy status.

Applying these settings requires repository-admin action and remains
`MANUAL_REPOSITORY_SETTING_REQUIRED`. Branch rules should be verified in
GitHub after configuration; documentation alone does not enforce them.

No project license has been selected. Choosing one requires the copyright
holder's decision and is `BLOCKED_USER_DECISION`. A citation file also remains
`BLOCKED_USER_DECISION` until the authors provide an unambiguous academic name,
preferred title/version, release date, and any ORCID, affiliation, or DOI they
want included. A GitHub username is not treated as an academic identity.
