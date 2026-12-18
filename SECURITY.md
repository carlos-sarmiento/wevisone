# Security policy

## Reporting a vulnerability

Please report security vulnerabilities privately through GitHub's private
vulnerability reporting:

<https://github.com/carlos-sarmiento/wevisone/security/advisories/new>

Do not open a public issue, pull request or discussion for a security bug.

Include what you found, how to reproduce it, and the version or commit you
tested.

## Scope

The service has no authentication by design (see the README's "Security
model" section): anyone who can reach its port can run inference and read
its metrics. Reports that only restate this are out of scope. Bugs that let
a request reach beyond that, such as reading or writing files, fetching
remote URLs, executing code, or crashing or exhausting the service despite
its request limits, are in scope.

## Supported versions

Only the latest commit on the default branch is supported.
