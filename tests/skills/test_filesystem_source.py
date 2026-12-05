#
# Copyright 2026 The Dapr Authors
# Licensed under the Apache License, Version 2.0 (the "License");
# you may not use this file except in compliance with the License.
# You may obtain a copy of the License at
#     http://www.apache.org/licenses/LICENSE-2.0
# Unless required by applicable law or agreed to in writing, software
# distributed under the License is distributed on an "AS IS" BASIS,
# WITHOUT WARRANTIES OR CONDITIONS OF ANY KIND, either express or implied.
# See the License for the specific language governing permissions and
# limitations under the License.
#

import errno
import os
from pathlib import Path
from typing import Any

import pytest

from dapr_agents.skills._sources import filesystem as filesystem_source
from dapr_agents.skills import (
    MAX_INSTRUCTIONS_BYTES,
    MAX_RESOURCE_BYTES,
    FileSystemSkillSource,
    SkillAccessError,
    SkillCatalogError,
    SkillMalformedError,
    SkillNotFoundError,
    SkillSizeLimitError,
    SkillTransientAccessError,
    SkillUnsafePathError,
    SkillUnsupportedPlatformError,
)


def _write_skill(
    root: Path,
    name: str,
    *,
    frontmatter: str | None = None,
    instructions: str = "Follow the procedure.",
) -> Path:
    skill_dir = root / name
    skill_dir.mkdir(parents=True, exist_ok=True)
    metadata = frontmatter or f"name: {name}\ndescription: A useful skill."
    (skill_dir / "SKILL.md").write_text(
        f"---\n{metadata}\n---\n\n{instructions}", encoding="utf-8"
    )
    return skill_dir


@pytest.mark.parametrize("skill_paths", ["skills", Path("skills"), []])
def test_source_rejects_bare_or_empty_skill_paths(skill_paths: Any) -> None:
    with pytest.raises((TypeError, ValueError)):
        FileSystemSkillSource(skill_paths)


@pytest.mark.parametrize(
    "skill_path", ["skills/*", "skills/**", "skills?", "skills[0]", Path("skills/*")]
)
def test_source_rejects_glob_skill_paths(skill_path: str | Path) -> None:
    with pytest.raises(
        ValueError,
        match="skill_paths must be explicit directories",
    ):
        FileSystemSkillSource([skill_path])


def test_source_rejects_unsupported_platform(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    monkeypatch.setattr(filesystem_source.os, "name", "nt")

    with pytest.raises(
        SkillUnsupportedPlatformError,
        match="does not support platform",
    ):
        FileSystemSkillSource([tmp_path])


def test_source_rejects_invalid_configuration(tmp_path: Path) -> None:
    with pytest.raises(TypeError):
        FileSystemSkillSource([object()])
    with pytest.raises(ValueError):
        FileSystemSkillSource([tmp_path], max_depth=-1)
    with pytest.raises(ValueError):
        FileSystemSkillSource([tmp_path], max_depth=17)
    with pytest.raises(ValueError):
        FileSystemSkillSource([tmp_path], max_instructions_bytes=0)
    with pytest.raises(ValueError):
        FileSystemSkillSource(
            [tmp_path], max_instructions_bytes=MAX_INSTRUCTIONS_BYTES + 1
        )
    with pytest.raises(ValueError):
        FileSystemSkillSource([tmp_path], max_resource_bytes=MAX_RESOURCE_BYTES + 1)


@pytest.mark.asyncio
@pytest.mark.parametrize(
    "error_number",
    [
        errno.EAGAIN,
        errno.EINTR,
        errno.EIO,
        getattr(errno, "ESTALE", errno.EIO),
        errno.ETIMEDOUT,
    ],
)
async def test_transient_filesystem_errors_are_retryable(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch, error_number: int
) -> None:
    """Retryable filesystem errno values become transient public access errors."""
    source = FileSystemSkillSource([tmp_path])

    def fail_discovery() -> str:
        raise OSError(error_number, "temporary filesystem failure")

    monkeypatch.setattr(source, "_discover_sync", fail_discovery)

    with pytest.raises(SkillTransientAccessError):
        await source.resolve_snapshot()


@pytest.mark.asyncio
@pytest.mark.parametrize("error_number", [errno.ENOENT, errno.EACCES, errno.EPERM])
async def test_permanent_filesystem_errors_are_not_retryable(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch, error_number: int
) -> None:
    """Permanent filesystem errno values remain non-retryable access errors."""
    source = FileSystemSkillSource([tmp_path])

    def fail_discovery() -> str:
        raise OSError(error_number, "permanent filesystem failure")

    monkeypatch.setattr(source, "_discover_sync", fail_discovery)

    with pytest.raises(SkillAccessError):
        await source.resolve_snapshot()


def test_skill_paths_are_normalized_and_deduplicated(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    """Normalize relative, trailing-slash, and home-relative aliases to one root."""
    root = tmp_path / "skills"
    root.mkdir()
    monkeypatch.chdir(tmp_path)
    monkeypatch.setenv("HOME", str(tmp_path))

    source = FileSystemSkillSource([Path("skills"), "skills/", "~/skills"])

    assert source.skill_paths == (root.resolve(),)


def test_skill_path_symlink_aliases_are_normalized(tmp_path: Path) -> None:
    """Deduplicate configured roots after resolving a directory symlink alias."""
    root = tmp_path / "skills"
    root.mkdir()
    alias = tmp_path / "skills-alias"
    try:
        alias.symlink_to(root, target_is_directory=True)
    except OSError:
        pytest.skip("symlinks are unavailable")

    source = FileSystemSkillSource([root, alias])

    assert source.skill_paths == (root.resolve(),)


@pytest.mark.asyncio
async def test_discovery_deduplicates_roots_and_obeys_depth(tmp_path: Path) -> None:
    """Discover the root skill once while excluding skills beyond max_depth."""
    _write_skill(tmp_path, "direct-skill")
    _write_skill(tmp_path / "group", "nested-skill")
    (tmp_path / "not-a-skill").mkdir()
    (tmp_path / "not-a-skill" / "README.md").write_text("not a skill")

    source = FileSystemSkillSource([tmp_path, tmp_path], max_depth=1)

    metadata = await source.list_metadata()

    assert [item.name for item in metadata] == ["direct-skill"]


@pytest.mark.asyncio
async def test_discovery_supports_multiple_roots(tmp_path: Path) -> None:
    first = tmp_path / "first"
    second = tmp_path / "second"
    _write_skill(first, "first-skill")
    _write_skill(second, "second-skill")

    source = FileSystemSkillSource([first, second])

    assert {item.name for item in await source.list_metadata()} == {
        "first-skill",
        "second-skill",
    }


@pytest.mark.asyncio
async def test_discovery_deduplicates_in_root_symlink_aliases(tmp_path: Path) -> None:
    """Avoid discovering the same skill again through an in-root directory alias."""
    _write_skill(tmp_path, "linked-skill")
    alias = tmp_path / "alias"
    try:
        alias.symlink_to(tmp_path, target_is_directory=True)
    except OSError:
        pytest.skip("symlinks are unavailable")

    metadata = await FileSystemSkillSource([tmp_path]).list_metadata()

    assert [item.name for item in metadata] == ["linked-skill"]


@pytest.mark.asyncio
async def test_frontmatter_is_typed_and_unknown_fields_are_preserved(
    tmp_path: Path,
) -> None:
    """Known frontmatter is typed while unrecognized fields remain available."""
    _write_skill(
        tmp_path,
        "incident-investigation",
        frontmatter=(
            "name: incident-investigation\n"
            "description: Investigate incidents.\n"
            "license: Apache-2.0\n"
            "compatibility: Requires read-only access.\n"
            "metadata:\n"
            "  team: sre\n"
            "allowed-tools: read_file\n"
            "x-owner: platform"
        ),
    )

    metadata = (await FileSystemSkillSource([tmp_path]).list_metadata())[0]

    assert metadata.license == "Apache-2.0"
    assert metadata.compatibility == "Requires read-only access."
    assert metadata.metadata == {"team": "sre"}
    assert metadata.extra_frontmatter == {
        "allowed-tools": "read_file",
        "x-owner": "platform",
    }


@pytest.mark.asyncio
@pytest.mark.parametrize(
    "frontmatter",
    [
        "description: missing name",
        "name: bad_name\ndescription: invalid name",
        "name: valid-name\ndescription:",
        "name: valid-name\ndescription: valid\nmetadata: [bad]",
        "- not-a-mapping",
        "name: valid-name\ndescription: [not a string]",
    ],
)
async def test_malformed_frontmatter_fails_closed(
    tmp_path: Path, frontmatter: str
) -> None:
    _write_skill(tmp_path, "valid-name", frontmatter=frontmatter)

    with pytest.raises(SkillMalformedError):
        await FileSystemSkillSource([tmp_path]).list_metadata()


@pytest.mark.asyncio
async def test_skill_directory_name_must_match_frontmatter_name(tmp_path: Path) -> None:
    _write_skill(
        tmp_path,
        "directory-name",
        frontmatter="name: metadata-name\ndescription: mismatch",
    )

    with pytest.raises(SkillMalformedError):
        await FileSystemSkillSource([tmp_path]).list_metadata()


@pytest.mark.asyncio
async def test_missing_frontmatter_fails_closed(tmp_path: Path) -> None:
    skill_dir = tmp_path / "missing-frontmatter"
    skill_dir.mkdir()
    (skill_dir / "SKILL.md").write_text("instructions only", encoding="utf-8")

    with pytest.raises(SkillMalformedError):
        await FileSystemSkillSource([tmp_path]).list_metadata()


@pytest.mark.asyncio
async def test_activation_and_resource_reads_are_lazy(tmp_path: Path) -> None:
    """Discovery lists resources without reading bytes until an exact read."""
    skill_dir = _write_skill(tmp_path, "lazy-skill", instructions="Use the guide.")
    resource_path = skill_dir / "docs" / "guide.data"
    resource_path.parent.mkdir()
    resource_path.write_bytes(b"exact bytes\x00")

    source = FileSystemSkillSource([tmp_path])
    await source.list_metadata()
    skill = await source.load_skill("lazy-skill")

    assert skill.instructions == "Use the guide."
    assert list(skill.resources) == ["docs/guide.data"]
    assert skill.resources["docs/guide.data"].content == b""

    resource = await source.read_resource("lazy-skill", "docs/guide.data")

    assert resource.content == b"exact bytes\x00"
    assert resource.media_type == "application/octet-stream"


@pytest.mark.asyncio
async def test_empty_instructions_are_preserved(tmp_path: Path) -> None:
    _write_skill(tmp_path, "empty-skill", instructions="")

    skill = await FileSystemSkillSource([tmp_path]).load_skill("empty-skill")

    assert skill.instructions == ""


@pytest.mark.asyncio
async def test_instruction_limit_rejects_without_truncating(tmp_path: Path) -> None:
    skill_dir = _write_skill(tmp_path, "large-skill", instructions="x" * 100)
    document_size = (skill_dir / "SKILL.md").stat().st_size

    with pytest.raises(SkillSizeLimitError):
        await FileSystemSkillSource(
            [tmp_path], max_instructions_bytes=document_size - 1
        ).list_metadata()


@pytest.mark.asyncio
async def test_resource_limit_rejects_without_truncating(tmp_path: Path) -> None:
    skill_dir = _write_skill(tmp_path, "limited-skill")
    resource = skill_dir / "reference.txt"
    resource.write_bytes(b"12345")
    source = FileSystemSkillSource([tmp_path], max_resource_bytes=4)

    await source.list_metadata()
    with pytest.raises(SkillSizeLimitError):
        await source.read_resource("limited-skill", "reference.txt")


@pytest.mark.asyncio
@pytest.mark.parametrize(
    "path",
    [
        "/absolute.txt",
        "../escape.txt",
        "nested/../../escape.txt",
        ".hidden.txt",
        "nested/.hidden.txt",
        "bad\\\\path.txt",
        "bad\x00path.txt",
        "*.txt",
        "**/*.txt",
        "question?.txt",
        "bracket[0].txt",
        "SKILL.md",
        "scripts/run.sh",
    ],
)
async def test_resource_paths_are_rejected_before_access(
    tmp_path: Path, path: str
) -> None:
    _write_skill(tmp_path, "safe-skill")
    source = FileSystemSkillSource([tmp_path])

    with pytest.raises(SkillUnsafePathError):
        await source.read_resource("safe-skill", path)


@pytest.mark.asyncio
async def test_missing_and_non_regular_resources_are_not_read(tmp_path: Path) -> None:
    skill_dir = _write_skill(tmp_path, "safe-skill")
    (skill_dir / "directory").mkdir()
    source = FileSystemSkillSource([tmp_path])

    with pytest.raises(SkillNotFoundError):
        await source.read_resource("safe-skill", "missing.txt")
    with pytest.raises(SkillNotFoundError):
        await source.read_resource("safe-skill", "directory")


@pytest.mark.asyncio
async def test_in_skill_symlink_is_allowed_but_escape_is_rejected(
    tmp_path: Path,
) -> None:
    """Symlinks may target files inside the skill but never escape its root."""
    skill_dir = _write_skill(tmp_path, "safe-skill")
    target = skill_dir / "target.txt"
    target.write_text("inside", encoding="utf-8")
    inside_link = skill_dir / "inside-link.txt"
    try:
        inside_link.symlink_to(target)
    except OSError:
        pytest.skip("symlinks are unavailable")

    source = FileSystemSkillSource([tmp_path])
    assert (
        await source.read_resource("safe-skill", "inside-link.txt")
    ).content == b"inside"

    outside = tmp_path / "outside.txt"
    outside.write_text("outside", encoding="utf-8")
    escape_link = skill_dir / "escape-link.txt"
    escape_link.symlink_to(outside)
    with pytest.raises(SkillUnsafePathError):
        await source.read_resource("safe-skill", "escape-link.txt")


@pytest.mark.asyncio
async def test_binary_bytes_remain_available_to_the_core_runtime(
    tmp_path: Path,
) -> None:
    """The filesystem source preserves binary bytes for runtime media validation."""
    skill_dir = _write_skill(tmp_path, "binary-skill")
    (skill_dir / "data.bin").write_bytes(b"\x00\xff")

    resource = await FileSystemSkillSource([tmp_path]).read_resource(
        "binary-skill", "data.bin"
    )

    assert resource.content == b"\x00\xff"
    assert resource.media_type == "application/octet-stream"


@pytest.mark.asyncio
async def test_duplicate_skill_names_fail_at_source_discovery(tmp_path: Path) -> None:
    first = tmp_path / "first"
    second = tmp_path / "second"
    _write_skill(first, "same-skill")
    _write_skill(second, "same-skill")

    with pytest.raises(SkillCatalogError):
        await FileSystemSkillSource([first, second]).list_metadata()


@pytest.mark.asyncio
async def test_skill_document_symlink_escape_is_rejected(tmp_path: Path) -> None:
    """The canonical skill document must remain inside its configured root."""
    root = tmp_path / "skills"
    skill_dir = root / "escaped-skill"
    skill_dir.mkdir(parents=True)
    outside = tmp_path / "outside.md"
    outside.write_text(
        "---\nname: escaped-skill\ndescription: outside\n---\n\nsecret",
        encoding="utf-8",
    )
    try:
        (skill_dir / "SKILL.md").symlink_to(outside)
    except OSError:
        pytest.skip("symlinks are unavailable")

    with pytest.raises(SkillUnsafePathError):
        await FileSystemSkillSource([root]).list_metadata()


@pytest.mark.asyncio
async def test_external_resource_symlink_is_rejected_during_discovery(
    tmp_path: Path,
) -> None:
    """Discovery rejects resource symlinks whose targets leave the skill tree."""
    skill_dir = _write_skill(tmp_path, "safe-skill")
    outside = tmp_path / "outside.txt"
    outside.write_text("outside", encoding="utf-8")
    try:
        (skill_dir / "reference.txt").symlink_to(outside)
    except OSError:
        pytest.skip("symlinks are unavailable")

    with pytest.raises(SkillUnsafePathError):
        await FileSystemSkillSource([tmp_path]).list_metadata()


@pytest.mark.asyncio
async def test_persisted_snapshot_reopens_with_a_new_source_instance(
    tmp_path: Path,
) -> None:
    """Reopen the run catalog and source-backed bytes on a fresh adapter."""
    skill_dir = _write_skill(tmp_path, "replayable-skill")
    resource = skill_dir / "reference.txt"
    resource.write_text("stable", encoding="utf-8")

    from dapr_agents.skills._runtime import SkillRuntimeAdapter

    catalog = await SkillRuntimeAdapter(
        [FileSystemSkillSource([tmp_path])]
    ).discover_catalog()
    restarted = SkillRuntimeAdapter([FileSystemSkillSource([tmp_path])])

    loaded = await restarted.load("run-1", "replayable-skill", catalog)
    read = await restarted.read_resource(
        "run-1", "replayable-skill", "reference.txt", catalog
    )

    assert loaded.available_resources == ["reference.txt"]
    assert read.content == "stable"


@pytest.mark.asyncio
async def test_snapshot_ids_are_manifest_digests(tmp_path: Path) -> None:
    """Expose snapshot IDs as SHA-256 digests of canonical manifests."""
    _write_skill(tmp_path, "replayable-skill")
    snapshot_id = await FileSystemSkillSource([tmp_path]).resolve_snapshot()

    assert snapshot_id.startswith("sha256:")
    assert len(snapshot_id) == len("sha256:") + 64


@pytest.mark.asyncio
async def test_snapshot_manifest_ignores_worker_local_file_identity(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    """Worker-local device and inode changes do not alter a snapshot ID."""
    _write_skill(tmp_path, "portable-skill")
    source = FileSystemSkillSource([tmp_path])
    snapshot_id = await source.resolve_snapshot()
    original_stat = filesystem_source.os.stat

    class DifferentWorkerStat:
        def __init__(self, current: os.stat_result) -> None:
            self._current = current

        @property
        def st_dev(self) -> int:
            return self._current.st_dev + 1

        @property
        def st_ino(self) -> int:
            return self._current.st_ino + 1

        def __getattr__(self, name: str) -> Any:
            return getattr(self._current, name)

    def different_worker_identity(
        path: str | bytes | os.PathLike[str] | os.PathLike[bytes],
        *args: Any,
        **kwargs: Any,
    ) -> DifferentWorkerStat:
        return DifferentWorkerStat(original_stat(path, *args, **kwargs))

    monkeypatch.setattr(filesystem_source.os, "stat", different_worker_identity)
    restarted = FileSystemSkillSource([tmp_path])

    assert await restarted.resolve_snapshot(snapshot_id=snapshot_id) == snapshot_id


@pytest.mark.asyncio
async def test_snapshot_digest_includes_source_configuration(tmp_path: Path) -> None:
    """Keep roots and source limits part of the snapshot-manifest digest."""
    first_root = tmp_path / "first"
    second_root = tmp_path / "second"
    first_root.mkdir()
    second_root.mkdir()

    first = await FileSystemSkillSource(
        [first_root], max_depth=1, max_resource_bytes=100
    ).resolve_snapshot()
    second = await FileSystemSkillSource(
        [second_root], max_depth=1, max_resource_bytes=100
    ).resolve_snapshot()

    assert first != second


@pytest.mark.asyncio
async def test_snapshot_digest_rejects_catalog_changes(tmp_path: Path) -> None:
    """Reject replay when discovered skill metadata changes after snapshotting."""
    skill_dir = _write_skill(tmp_path, "replayable-skill")
    source = FileSystemSkillSource([tmp_path])
    snapshot_id = await source.resolve_snapshot()

    (skill_dir / "SKILL.md").write_text(
        "---\nname: replayable-skill\ndescription: changed\n---\n",
        encoding="utf-8",
    )

    with pytest.raises(SkillCatalogError):
        await FileSystemSkillSource([tmp_path]).resolve_snapshot(
            snapshot_id=snapshot_id
        )


@pytest.mark.asyncio
async def test_snapshot_reopens_and_rejects_unavailable_source(
    tmp_path: Path,
) -> None:
    """Reopen a valid snapshot but fail closed when its source disappears."""
    _write_skill(tmp_path, "replayable-skill")
    source = FileSystemSkillSource([tmp_path])
    snapshot_id = await source.resolve_snapshot()

    restarted = FileSystemSkillSource([tmp_path])
    reopened = await restarted.resolve_snapshot(snapshot_id=snapshot_id)
    metadata = await restarted.list_metadata(snapshot_id=reopened)

    assert [item.name for item in metadata] == ["replayable-skill"]

    with pytest.raises(SkillCatalogError):
        await FileSystemSkillSource([tmp_path / "unavailable"]).resolve_snapshot(
            snapshot_id=snapshot_id
        )


@pytest.mark.asyncio
async def test_resource_mutation_after_snapshot_fails_closed(tmp_path: Path) -> None:
    """Reject resource reads after the pinned resource metadata changes."""
    skill_dir = _write_skill(tmp_path, "stable-skill")
    resource = skill_dir / "reference.txt"
    resource.write_text("initial", encoding="utf-8")

    from dapr_agents.skills._runtime import SkillRuntimeAdapter

    source = FileSystemSkillSource([tmp_path])
    adapter = SkillRuntimeAdapter([source])
    catalog = await adapter.discover_catalog()
    await adapter.load("run-1", "stable-skill", catalog)
    resource.write_text("changed", encoding="utf-8")

    with pytest.raises(SkillAccessError):
        await adapter.read_resource("run-1", "stable-skill", "reference.txt", catalog)


@pytest.mark.asyncio
async def test_resource_open_rejects_file_replacement_during_read(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    """Reject a file replacement between live validation and descriptor open."""
    skill_dir = _write_skill(tmp_path, "toctou-skill")
    resource = skill_dir / "reference.txt"
    resource.write_text("stable", encoding="utf-8")
    source = FileSystemSkillSource([tmp_path])
    snapshot_id = await source.resolve_snapshot()
    original_open = FileSystemSkillSource._open_relative_path
    original_bytes = resource.read_bytes()
    original_stat = resource.stat()

    def replace_before_open(
        current_source: FileSystemSkillSource,
        root: Path,
        target: Path,
        skill_name: str,
        path: str,
    ) -> tuple[int, Path]:
        replacement = resource.with_name("replacement.txt")
        replacement.write_bytes(original_bytes)
        os.utime(
            replacement,
            ns=(original_stat.st_atime_ns, original_stat.st_mtime_ns),
        )
        os.replace(replacement, resource)
        return original_open(current_source, root, target, skill_name, path)

    monkeypatch.setattr(
        FileSystemSkillSource, "_open_relative_path", replace_before_open
    )

    with pytest.raises(SkillAccessError):
        await source.read_resource(
            "toctou-skill", "reference.txt", snapshot_id=snapshot_id
        )
