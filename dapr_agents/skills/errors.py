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

from __future__ import annotations


class SkillError(Exception):
    """Base exception for stable public Agent Skills error categories."""

    category = "skill"

    def __init__(
        self,
        skill_name: str | None = None,
        path: str | None = None,
    ) -> None:
        self.skill_name = skill_name
        self.path = path
        context = []
        if skill_name is not None:
            context.append(f"skill={skill_name!r}")
        if path is not None:
            context.append(f"path={path!r}")
        suffix = f" ({', '.join(context)})" if context else ""
        super().__init__(f"Skill {self.category} error{suffix}")


class SkillNotFoundError(SkillError):
    """Raised when the requested skill cannot be found."""

    category = "not found"


class SkillMalformedError(SkillError):
    """Raised when skill metadata or content is malformed."""

    category = "malformed"


class SkillUnsafePathError(SkillError):
    """Raised when a skill resource path is unsafe or excluded."""

    category = "unsafe path"


class SkillAccessError(SkillError):
    """Raised when a skill source operation cannot access its content."""

    category = "access"


class SkillTransientAccessError(SkillAccessError):
    """Raised when a skill source operation may succeed after retrying."""

    category = "transient access"


class SkillUnsupportedMediaTypeError(SkillError):
    """Raised when a skill resource uses an unsupported media type."""

    category = "unsupported media type"


class SkillSizeLimitError(SkillError):
    """Raised when skill content exceeds a configured size limit."""

    category = "size limit"


class SkillCatalogError(SkillError):
    """Raised when a skill catalog is invalid or cannot be constructed."""

    category = "catalog"


class SkillUnsupportedPlatformError(SkillError):
    """Raised when a skill source requires unsupported platform semantics."""

    category = "unsupported platform"

    def __init__(self, platform: str) -> None:
        self.platform = platform
        super().__init__()
        self.args = (f"Skill source does not support platform {platform!r}",)


__all__ = [
    "SkillError",
    "SkillNotFoundError",
    "SkillMalformedError",
    "SkillUnsafePathError",
    "SkillAccessError",
    "SkillTransientAccessError",
    "SkillUnsupportedMediaTypeError",
    "SkillSizeLimitError",
    "SkillCatalogError",
    "SkillUnsupportedPlatformError",
]
