# Security policy

## Supported versions

Security fixes go into the latest release on [PyPI](https://pypi.org/project/gcframer/) and the matching Blender add-on. Please upgrade to it before reporting.

## Reporting a vulnerability

Please don't open a public issue. Report it privately through GitHub instead: on the repository's **Security** tab, choose **[Report a vulnerability](https://github.com/VishalRamKN/gcframer/security/advisories/new)**. Only the maintainer can see the report.

Include what an attacker could do, the gcframer version, and the steps or files that show it. For example: a timeline or media file that makes gcframer run a command, or read or write files outside the paths it names.

You should get a reply within a week. Once it's fixed, a release goes out and the advisory is published. You'll be credited unless you'd rather not be.

## Things to know

- A timeline names files to read and write, and gcframer runs `ffmpeg` on them. Treat timelines from people you don't trust like scripts: read them before you render.
- The Blender add-on runs gcframer as a separate program, using the path set in the add-on's preferences.
