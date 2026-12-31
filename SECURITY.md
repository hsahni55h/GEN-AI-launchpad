# Security policy

## Supported versions

Only the latest code on the `main` branch gets security fixes. There are no
older releases to patch.

## Reporting a vulnerability

Please report security problems **privately**, not in a public issue, so
nobody can misuse them before they are fixed:

1. Open the [Security tab](https://github.com/hsahni55h/GEN-AI-launchpad/security)
   of this repository.
2. Click **Report a vulnerability** and fill in the form. Only the maintainer
   can see it.

Helpful things to include:

- what the problem is and what an attacker could do with it
- the steps to make it happen (a small example or request is ideal)
- the file or endpoint involved, and the commit you tested
- any idea you have for a fix

## What happens next

This is a personal project, looked after in spare time, so replies are best
effort. I aim to answer within a week, then fix the problem and credit you
in the fix (unless you would rather not be named). Please wait for the fix
before you share details publicly.

Secrets (API keys, database passwords) belong in your own `.env` file or your
cloud's secret store, never in this repository. If you find one here, report
it the same way.
