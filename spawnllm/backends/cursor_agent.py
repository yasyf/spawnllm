"""CliBackend for Cursor's `cursor-agent` CLI."""

from __future__ import annotations

from typing import TYPE_CHECKING, ClassVar

from spawnllm.backends.base import CliBackend

if TYPE_CHECKING:
    from spawnllm.types import ProviderName, TModel


class CursorAgentCliBackend(CliBackend):
    """`CliBackend` for Cursor's `cursor-agent` CLI.

    The core plans a `cursor-agent --print --output-format json --trust`
    invocation with the prompt delivered over stdin, passing `--mode ask` for
    read-only runs and `--force` when `agent=True`. Structured output appends
    the JSON schema and an instruction to emit only conforming JSON. By default
    `CURSOR_API_KEY` is stripped so the CLI authenticates through the logged-in
    Cursor subscription (`cursor-agent status`); set `api_auth=True` to inherit
    `CURSOR_API_KEY`.

    Attributes:
        models: Mapping from abstract model size to a Cursor model name.

    Example:
        >>> from spawnllm.spec import RunSpec
        >>> CursorAgentCliBackend().invocation(RunSpec(prompt="hi", model="composer-2.5-fast")).argv[:5]
        ['cursor-agent', '--print', '--output-format', 'json', '--trust']
    """

    models: ClassVar[dict[TModel, str]] = {
        "small": "composer-2.5-fast",
        "medium": "composer-2.5",
        "large": "claude-opus-5-5-high",
    }
    provider: ClassVar[ProviderName] = "cursor-agent"
    binary: ClassVar[str] = "cursor-agent"
    install_hint: ClassVar[str] = "curl https://cursor.com/install -fsS | bash"
