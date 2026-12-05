# FileSystemSkillSource Platform Support

## v1 decision

`FileSystemSkillSource` supports POSIX filesystem semantics only. It requires
POSIX descriptor-relative file operations to preserve its path-safety and
TOCTOU protections. Unsupported platforms fail with
`SkillUnsupportedPlatformError` instead of using a weaker fallback.

Filesystem snapshots also require the same filesystem and path layout when a
workflow is replayed. Cross-host, container-relocated, and cross-platform
snapshot replay are out of scope for v1.

## Out of scope

Windows support is deferred until a platform-specific implementation can
preserve the source's path-safety guarantees for Windows reparse points and
file handles. The v1 implementation must not silently weaken those guarantees.

## Documentation follow-up

The Dapr Agents documentation follow-up should document:

- POSIX-only support for `FileSystemSkillSource` in v1
- Native Windows as unsupported
- Same-filesystem and path-layout requirements for snapshot replay
- Future Windows support as a separate implementation concern
