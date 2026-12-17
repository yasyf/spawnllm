"""CliBackend for the OpenAI `codex` CLI."""

from __future__ import annotations

import os
import tomllib
from pathlib import Path
from typing import TYPE_CHECKING, Any, ClassVar

from spawnllm.backends.base import CliBackend
from spawnllm.spec import CodexConfig

if TYPE_CHECKING:
    from spawnllm.spec import RunSpec
    from spawnllm.types import ProviderName, TModel


def codex_mcp_servers(env: dict[str, str] | None = None) -> list[str]:
    codex_home = (env or {}).get("CODEX_HOME") or os.environ.get("CODEX_HOME")
    config_path = Path(codex_home) / "config.toml" if codex_home else Path.home() / ".codex" / "config.toml"
    try:
        raw = config_path.read_text()
    except FileNotFoundError:
        return []
    data = tomllib.loads(raw)
    servers = data.get("mcp_servers")
    return sorted(servers) if isinstance(servers, dict) else []


class CodexCliBackend(CliBackend):
    """`CliBackend` for the OpenAI `codex` CLI.

    The core plans a `codex exec` argv that runs an ephemeral session in a
    read-only sandbox, resolving the schema to an `--output-schema` file and the
    final message to an `-o` file. It pins `service_tier=fast` by default (an
    isolated run passes `--ignore-user-config`, dropping a user-level tier pin, and
    the standard tier turns long prompts into multi-minute runs).

    Attributes:
        models: Mapping from abstract model size to an OpenAI model name.

    Example:
        >>> from spawnllm.spec import RunSpec
        >>> CodexCliBackend().invocation(RunSpec(prompt="hi", model="gpt-5.5")).argv[:4]
        ['codex', 'exec', '--ephemeral', '--sandbox']
    """

    models: ClassVar[dict[TModel, str]] = {
        "small": "gpt-6-luna:low",
        "medium": "gpt-6-luna:medium",
        "large": "gpt-5.5:medium",
    }
    provider: ClassVar[ProviderName] = "codex"
    binary: ClassVar[str] = "codex"
    install_hint: ClassVar[str] = "npm install -g @openai/codex"
    schema_dialect: ClassVar[str | None] = "openai"

    def plan_host(self, spec: RunSpec) -> dict[str, Any]:
        """Return host facts for `codex exec`, including user MCP server names for non-isolated MCP-off runs."""
        host = super().plan_host(spec)
        if spec.isolated or spec.agent or ((cfg := spec.config_for(CodexConfig)) is not None and cfg.enable_mcp):
            return host
        if servers := codex_mcp_servers(spec.env):
            return host | {"codex_mcp_servers": servers}
        return host
