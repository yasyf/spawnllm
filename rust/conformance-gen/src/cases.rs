use serde_json::{Value, json};
use spawnllm_core::wire::{
    AppleConfig, AppleGuardrails, AppleSampling, AppleUseCase, ClaudeConfig, CodexConfig,
    GeminiConfig, OpenAiEndpoint, ReasoningEffort, RunSpec,
};

pub struct Case {
    pub op: &'static str,
    pub name: String,
    pub input: Value,
}

const HOME_DARWIN: &str = "/Users/testuser";
const HOME_LINUX: &str = "/home/testuser";

fn strs(items: &[&str]) -> Vec<String> {
    items.iter().map(|item| (*item).to_owned()).collect()
}

fn schema_value() -> Value {
    json!({"type": "object", "properties": {"answer": {"type": "string"}}, "required": ["answer"]})
}

fn spec(prompt: &str, model: &str) -> RunSpec {
    RunSpec {
        prompt: prompt.to_owned(),
        model: model.to_owned(),
        agent: false,
        isolated: true,
        timeout: 180,
        max_attempts: 5,
        api_auth: false,
        schema: None,
        apple: None,
        claude: None,
        codex: None,
        gemini: None,
        openai_endpoint: None,
    }
}

fn claude() -> ClaudeConfig {
    ClaudeConfig {
        append_system_prompt: None,
        disable_slash_commands: false,
        disallowed_tools: Some(vec![]),
        max_budget_usd: None,
        max_turns: None,
        mcp_config: None,
        output_format: None,
        permission_mode: None,
        setting_sources: None,
        settings: None,
        strict_mcp: false,
        system_prompt: None,
        tools: None,
        verbose: false,
    }
}

fn codex() -> CodexConfig {
    CodexConfig {
        bypass_approvals_and_sandbox: false,
        developer_instructions: None,
        enable_hooks: false,
        enable_mcp: false,
        sandbox: None,
        service_tier: Some("fast".to_owned()),
    }
}

fn gemini() -> GeminiConfig {
    GeminiConfig {
        approval_mode: None,
        extensions: None,
    }
}

fn plan_case(name: &str, provider: &'static str, spec: RunSpec) -> Case {
    plan_case_with_host(name, provider, spec, json!({"platform": "darwin"}))
}

fn plan_case_with_host(name: &str, provider: &'static str, spec: RunSpec, host: Value) -> Case {
    Case {
        op: "plan",
        name: name.to_owned(),
        input: json!({
            "provider": provider,
            "spec": serde_json::to_value(&spec).unwrap(),
            "host": host,
        }),
    }
}

fn apple_cfg_case(name: &str, cfg: AppleConfig) -> Case {
    plan_case(
        name,
        "apple",
        RunSpec {
            apple: Some(cfg),
            ..spec("hi", "")
        },
    )
}

fn claude_cfg_case(name: &str, cfg: ClaudeConfig) -> Case {
    plan_case(
        name,
        "claude",
        RunSpec {
            claude: Some(cfg),
            ..spec("hi", "haiku")
        },
    )
}

fn codex_cfg_case(name: &str, cfg: CodexConfig) -> Case {
    plan_case(
        name,
        "codex",
        RunSpec {
            codex: Some(cfg),
            ..spec("hi", "gpt-5.5")
        },
    )
}

fn gemini_cfg_case(name: &str, cfg: GeminiConfig) -> Case {
    plan_case(
        name,
        "gemini",
        RunSpec {
            gemini: Some(cfg),
            ..spec("hi", "gemini-2.5-flash")
        },
    )
}

fn endpoint_case(
    name: &str,
    schema: Option<Value>,
    reasoning_effort: Option<ReasoningEffort>,
) -> Case {
    plan_case(
        name,
        "openai_endpoint",
        RunSpec {
            schema,
            openai_endpoint: Some(OpenAiEndpoint {
                api_key: "sk-test".to_owned(),
                base_url: "http://local.test/v1".to_owned(),
                model: "qwen3".to_owned(),
                reasoning_effort,
            }),
            ..spec("ping", "qwen3")
        },
    )
}

fn plan_cases() -> Vec<Case> {
    vec![
        plan_case("claude-default", "claude", spec("hi", "haiku")),
        plan_case(
            "claude-api-auth",
            "claude",
            RunSpec {
                api_auth: true,
                ..spec("hi", "haiku")
            },
        ),
        plan_case(
            "claude-isolated-false",
            "claude",
            RunSpec {
                isolated: false,
                ..spec("hi", "haiku")
            },
        ),
        plan_case(
            "claude-agent",
            "claude",
            RunSpec {
                agent: true,
                ..spec("hi", "opus")
            },
        ),
        claude_cfg_case(
            "claude-permission-mode",
            ClaudeConfig {
                permission_mode: Some("bypassPermissions".to_owned()),
                ..claude()
            },
        ),
        claude_cfg_case(
            "claude-mcp-config",
            ClaudeConfig {
                mcp_config: Some(r#"{"mcpServers":{}}"#.to_owned()),
                ..claude()
            },
        ),
        claude_cfg_case(
            "claude-append-system-prompt",
            ClaudeConfig {
                append_system_prompt: Some("extra instructions".to_owned()),
                ..claude()
            },
        ),
        claude_cfg_case(
            "claude-system-prompt",
            ClaudeConfig {
                system_prompt: Some("You are terse.".to_owned()),
                ..claude()
            },
        ),
        claude_cfg_case(
            "claude-settings",
            ClaudeConfig {
                settings: Some(r#"{"model":"opus"}"#.to_owned()),
                ..claude()
            },
        ),
        claude_cfg_case(
            "claude-disallowed-tools",
            ClaudeConfig {
                disallowed_tools: Some(strs(&["Bash", "Write"])),
                ..claude()
            },
        ),
        plan_case(
            "claude-strict-mcp",
            "claude",
            RunSpec {
                isolated: false,
                claude: Some(ClaudeConfig {
                    strict_mcp: true,
                    ..claude()
                }),
                ..spec("hi", "haiku")
            },
        ),
        plan_case(
            "claude-setting-sources-host",
            "claude",
            RunSpec {
                isolated: false,
                claude: Some(ClaudeConfig {
                    setting_sources: Some(strs(&["user", "project", "local"])),
                    ..claude()
                }),
                ..spec("hi", "haiku")
            },
        ),
        plan_case(
            "claude-setting-sources-empty",
            "claude",
            RunSpec {
                isolated: false,
                claude: Some(ClaudeConfig {
                    setting_sources: Some(vec![]),
                    ..claude()
                }),
                ..spec("hi", "haiku")
            },
        ),
        claude_cfg_case(
            "claude-setting-sources-isolated",
            ClaudeConfig {
                setting_sources: Some(strs(&["project"])),
                ..claude()
            },
        ),
        claude_cfg_case(
            "claude-max-turns",
            ClaudeConfig {
                max_turns: Some(3),
                ..claude()
            },
        ),
        claude_cfg_case(
            "claude-explicit-max-budget",
            ClaudeConfig {
                permission_mode: Some("acceptEdits".to_owned()),
                max_budget_usd: Some(2.5),
                ..claude()
            },
        ),
        claude_cfg_case(
            "claude-tools-empty",
            ClaudeConfig {
                tools: Some(vec![]),
                ..claude()
            },
        ),
        claude_cfg_case(
            "claude-tools-list",
            ClaudeConfig {
                tools: Some(strs(&["Bash", "Read"])),
                ..claude()
            },
        ),
        claude_cfg_case(
            "claude-disable-slash-commands",
            ClaudeConfig {
                disable_slash_commands: true,
                ..claude()
            },
        ),
        claude_cfg_case(
            "claude-output-format",
            ClaudeConfig {
                output_format: Some("stream-json".to_owned()),
                ..claude()
            },
        ),
        claude_cfg_case(
            "claude-verbose",
            ClaudeConfig {
                verbose: true,
                ..claude()
            },
        ),
        plan_case(
            "claude-schema",
            "claude",
            RunSpec {
                schema: Some(schema_value()),
                ..spec("hi", "haiku")
            },
        ),
        plan_case(
            "claude-full-explicit-agent",
            "claude",
            RunSpec {
                agent: true,
                schema: Some(schema_value()),
                claude: Some(ClaudeConfig {
                    permission_mode: Some("bypassPermissions".to_owned()),
                    mcp_config: Some(r#"{"mcpServers":{}}"#.to_owned()),
                    strict_mcp: true,
                    disallowed_tools: Some(strs(&["Bash"])),
                    append_system_prompt: Some("extra".to_owned()),
                    settings: Some(r#"{"model":"opus"}"#.to_owned()),
                    max_budget_usd: Some(5.0),
                    system_prompt: Some("terse".to_owned()),
                    max_turns: Some(2),
                    tools: Some(strs(&["Read"])),
                    disable_slash_commands: true,
                    verbose: true,
                    ..claude()
                }),
                ..spec("hi", "opus")
            },
        ),
        plan_case("codex-default", "codex", spec("hi", "gpt-5.5")),
        plan_case(
            "codex-api-auth",
            "codex",
            RunSpec {
                api_auth: true,
                ..spec("hi", "gpt-5.5")
            },
        ),
        plan_case(
            "codex-isolated-false",
            "codex",
            RunSpec {
                isolated: false,
                ..spec("hi", "gpt-5.5")
            },
        ),
        plan_case_with_host(
            "codex-isolated-false-mcp-servers",
            "codex",
            RunSpec {
                isolated: false,
                ..spec("hi", "gpt-5.5")
            },
            json!({
                "platform": "darwin",
                "codex_mcp_servers": ["slack", "node_repl", "computer-use", "node_repl"],
            }),
        ),
        plan_case_with_host(
            "codex-isolated-true-ignores-mcp-servers",
            "codex",
            spec("hi", "gpt-5.5"),
            json!({
                "platform": "darwin",
                "codex_mcp_servers": ["node_repl"],
            }),
        ),
        plan_case_with_host(
            "codex-enable-mcp-isolated-false",
            "codex",
            RunSpec {
                isolated: false,
                codex: Some(CodexConfig {
                    enable_mcp: true,
                    ..codex()
                }),
                ..spec("hi", "gpt-5.5")
            },
            json!({
                "platform": "darwin",
                "codex_mcp_servers": ["node_repl"],
            }),
        ),
        plan_case(
            "codex-agent",
            "codex",
            RunSpec {
                agent: true,
                ..spec("hi", "gpt-6-luna")
            },
        ),
        plan_case(
            "codex-effort-suffix",
            "codex",
            spec("hi", "gpt-6-luna:medium"),
        ),
        codex_cfg_case(
            "codex-service-tier-none",
            CodexConfig {
                service_tier: None,
                ..codex()
            },
        ),
        codex_cfg_case(
            "codex-sandbox-override",
            CodexConfig {
                sandbox: Some("workspace-write".to_owned()),
                ..codex()
            },
        ),
        codex_cfg_case(
            "codex-bypass-approvals-and-sandbox",
            CodexConfig {
                bypass_approvals_and_sandbox: true,
                ..codex()
            },
        ),
        codex_cfg_case(
            "codex-enable-hooks",
            CodexConfig {
                enable_hooks: true,
                ..codex()
            },
        ),
        codex_cfg_case(
            "codex-enable-mcp",
            CodexConfig {
                enable_mcp: true,
                ..codex()
            },
        ),
        plan_case(
            "codex-schema",
            "codex",
            RunSpec {
                schema: Some(schema_value()),
                ..spec("hi", "gpt-5.5")
            },
        ),
        codex_cfg_case(
            "codex-dev-instructions-multiline",
            CodexConfig {
                developer_instructions: Some("Be terse.\nCite sources.".to_owned()),
                ..codex()
            },
        ),
        codex_cfg_case(
            "codex-dev-instructions-literal-true",
            CodexConfig {
                developer_instructions: Some("true".to_owned()),
                ..codex()
            },
        ),
        codex_cfg_case(
            "codex-dev-instructions-unicode",
            CodexConfig {
                developer_instructions: Some("café ☕ 你好".to_owned()),
                ..codex()
            },
        ),
        codex_cfg_case(
            "codex-dev-instructions-control-char",
            CodexConfig {
                developer_instructions: Some("a\u{7f}b".to_owned()),
                ..codex()
            },
        ),
        plan_case("gemini-default", "gemini", spec("hi", "gemini-2.5-flash")),
        plan_case(
            "gemini-api-auth",
            "gemini",
            RunSpec {
                api_auth: true,
                ..spec("hi", "gemini-2.5-flash")
            },
        ),
        plan_case(
            "gemini-agent",
            "gemini",
            RunSpec {
                agent: true,
                ..spec("hi", "gemini-2.5-flash")
            },
        ),
        gemini_cfg_case(
            "gemini-approval-mode",
            GeminiConfig {
                approval_mode: Some("auto".to_owned()),
                ..gemini()
            },
        ),
        gemini_cfg_case(
            "gemini-extensions-list",
            GeminiConfig {
                extensions: Some(strs(&["search", "fs"])),
                ..gemini()
            },
        ),
        gemini_cfg_case(
            "gemini-extensions-empty",
            GeminiConfig {
                extensions: Some(vec![]),
                ..gemini()
            },
        ),
        plan_case(
            "gemini-schema",
            "gemini",
            RunSpec {
                schema: Some(schema_value()),
                ..spec("hi", "gemini-2.5-flash")
            },
        ),
        plan_case(
            "antigravity-default",
            "antigravity",
            spec("hi", "gemini-3.5"),
        ),
        plan_case(
            "antigravity-api-auth",
            "antigravity",
            RunSpec {
                api_auth: true,
                ..spec("hi", "gemini-3.5")
            },
        ),
        plan_case(
            "antigravity-agent",
            "antigravity",
            RunSpec {
                agent: true,
                ..spec("hi", "gemini-3.5")
            },
        ),
        plan_case(
            "antigravity-schema",
            "antigravity",
            RunSpec {
                schema: Some(schema_value()),
                ..spec("hi", "gemini-3.5")
            },
        ),
        plan_case(
            "cursor-agent-default",
            "cursor-agent",
            spec("hi", "composer-2.5-fast"),
        ),
        plan_case(
            "cursor-agent-api-auth",
            "cursor-agent",
            RunSpec {
                api_auth: true,
                ..spec("hi", "composer-2.5-fast")
            },
        ),
        plan_case(
            "cursor-agent-agent",
            "cursor-agent",
            RunSpec {
                agent: true,
                ..spec("hi", "composer-2.5")
            },
        ),
        plan_case(
            "cursor-agent-schema",
            "cursor-agent",
            RunSpec {
                schema: Some(schema_value()),
                ..spec("hi", "composer-2.5-fast")
            },
        ),
        plan_case("cursor-agent-empty-model", "cursor-agent", spec("hi", "")),
        plan_case("apple-default", "apple", spec("hi", "")),
        plan_case(
            "apple-schema",
            "apple",
            RunSpec {
                schema: Some(schema_value()),
                ..spec("hi", "")
            },
        ),
        apple_cfg_case(
            "apple-session",
            AppleConfig {
                instructions: Some("You are terse.".to_owned()),
                use_case: AppleUseCase::ContentTagging,
                guardrails: AppleGuardrails::PermissiveContentTransformations,
                ..AppleConfig::default()
            },
        ),
        apple_cfg_case(
            "apple-decoding",
            AppleConfig {
                temperature: Some(0.2),
                maximum_response_tokens: Some(256),
                ..AppleConfig::default()
            },
        ),
        apple_cfg_case(
            "apple-sampling-greedy",
            AppleConfig {
                sampling: Some(AppleSampling::Greedy),
                ..AppleConfig::default()
            },
        ),
        apple_cfg_case(
            "apple-sampling-random",
            AppleConfig {
                sampling: Some(AppleSampling::Random),
                sampling_top: Some(20),
                sampling_seed: Some(7),
                ..AppleConfig::default()
            },
        ),
        apple_cfg_case(
            "apple-sampling-threshold",
            AppleConfig {
                sampling: Some(AppleSampling::Random),
                sampling_probability_threshold: Some(0.9),
                sampling_seed: Some(7),
                ..AppleConfig::default()
            },
        ),
        endpoint_case("openai-endpoint-plain", None, None),
        endpoint_case("openai-endpoint-schema", Some(schema_value()), None),
        endpoint_case(
            "openai-endpoint-reasoning-effort",
            None,
            Some(ReasoningEffort::None),
        ),
    ]
}

fn resolve_case(
    name: &str,
    provider: &str,
    raw: &str,
    returncode: i64,
    stderr: &str,
    wants_value: bool,
) -> Case {
    Case {
        op: "resolve",
        name: name.to_owned(),
        input: json!({
            "provider": provider,
            "raw": raw,
            "returncode": returncode,
            "stderr": stderr,
            "wants_value": wants_value,
        }),
    }
}

const CODEX_400_ECHOED_PROMPT: &str = r#"codex exited 1: user
Cap the sandbox at 512 MiB and retry on a 503.
ERROR: {"type":"error","status":400,"error":{"type":"invalid_request_error","message":"The 'gpt-5.4-mini' model is not supported when using Codex with a ChatGPT account."}}"#;

fn resolve_cases() -> Vec<Case> {
    vec![
        resolve_case(
            "claude-ok-dict",
            "claude",
            r#"{"type": "result", "is_error": false, "result": "hello world"}"#,
            0,
            "",
            false,
        ),
        resolve_case(
            "claude-ok-stream-list",
            "claude",
            r#"[{"type": "system"}, {"type": "result", "is_error": false, "result": "answer", "structured_output": {"answer": "42"}}]"#,
            0,
            "",
            true,
        ),
        resolve_case(
            "claude-is-error",
            "claude",
            r#"{"type": "result", "is_error": true, "result": "Overloaded"}"#,
            0,
            "",
            false,
        ),
        resolve_case(
            "claude-truncated-garbage",
            "claude",
            r#"{"type": "result", "resu"#,
            0,
            "",
            false,
        ),
        resolve_case(
            "claude-exit-nonzero",
            "claude",
            "",
            1,
            "claude: fatal boom",
            false,
        ),
        resolve_case(
            "claude-exit-envelope",
            "claude",
            r#"{"type": "result", "is_error": true, "result": "Failed to authenticate: OAuth session expired and could not be refreshed", "total_cost_usd": 0, "usage": {"input_tokens": 0, "output_tokens": 0}}"#,
            1,
            "",
            false,
        ),
        resolve_case(
            "claude-exit-raw-tail",
            "claude",
            "panic: mid-stream crash tail",
            1,
            "",
            false,
        ),
        resolve_case(
            "claude-float-cost",
            "claude",
            r#"{"type": "result", "is_error": false, "result": "hi", "total_cost_usd": 0.0123, "usage": {"input_tokens": 12, "output_tokens": 7}}"#,
            0,
            "",
            false,
        ),
        resolve_case(
            "claude-huge-int-usage",
            "claude",
            r#"{"type": "result", "is_error": false, "result": "hi", "usage": {"input_tokens": 999999999999999999999, "output_tokens": 7}}"#,
            0,
            "",
            false,
        ),
        resolve_case("codex-ok-text", "codex", "plain answer text", 0, "", false),
        resolve_case(
            "codex-ok-value",
            "codex",
            r#"{"block": true, "reason": "policy"}"#,
            0,
            "",
            true,
        ),
        resolve_case("codex-empty", "codex", "", 0, "", false),
        resolve_case(
            "codex-exit-nonzero",
            "codex",
            "",
            42,
            "codex exec failed",
            false,
        ),
        resolve_case(
            "codex-exit-400-echoed-prompt",
            "codex",
            "",
            1,
            CODEX_400_ECHOED_PROMPT.trim_start_matches("codex exited 1: "),
            false,
        ),
        resolve_case(
            "codex-exit-raw-tail",
            "codex",
            "stream tail before the crash",
            1,
            "",
            false,
        ),
        resolve_case(
            "gemini-ok",
            "gemini",
            r#"{"response": "hi there", "stats": {"models": {"g": {"api": {"totalErrors": 0}}}}}"#,
            0,
            "",
            false,
        ),
        resolve_case(
            "gemini-total-errors",
            "gemini",
            r#"{"response": "", "stats": {"models": {"g": {"api": {"totalErrors": 1}}}}}"#,
            0,
            "",
            false,
        ),
        resolve_case(
            "gemini-ok-value",
            "gemini",
            r#"{"response": "```json\n{\"answer\": \"7\"}\n```", "stats": {"models": {"g": {"api": {"totalErrors": 0}}}}}"#,
            0,
            "",
            true,
        ),
        resolve_case(
            "openai-ok",
            "openai_endpoint",
            r#"{"choices": [{"message": {"role": "assistant", "content": "pong"}}]}"#,
            0,
            "",
            false,
        ),
        resolve_case(
            "openai-http-error",
            "openai_endpoint",
            "service overloaded",
            503,
            "service overloaded",
            false,
        ),
        resolve_case(
            "openai-2xx-error-body",
            "openai_endpoint",
            r#"{"error": {"message": "no such model"}}"#,
            0,
            "",
            false,
        ),
        resolve_case(
            "openai-ok-value",
            "openai_endpoint",
            r#"{"choices": [{"message": {"role": "assistant", "content": "{\"answer\": \"9\"}"}}]}"#,
            0,
            "",
            true,
        ),
        resolve_case(
            "antigravity-ok-text",
            "antigravity",
            "  the answer  \n",
            0,
            "",
            false,
        ),
        resolve_case(
            "antigravity-ok-value",
            "antigravity",
            "```json\n{\"answer\": \"7\"}\n```",
            0,
            "",
            true,
        ),
        resolve_case(
            "antigravity-exit-nonzero",
            "antigravity",
            "",
            1,
            "agy print failed",
            false,
        ),
        resolve_case(
            "cursor-agent-ok-text",
            "cursor-agent",
            r#"{"type": "result", "subtype": "success", "is_error": false, "duration_ms": 1200, "result": "hello world", "session_id": "sess-1"}"#,
            0,
            "",
            false,
        ),
        resolve_case(
            "cursor-agent-ok-value",
            "cursor-agent",
            r#"{"type": "result", "subtype": "success", "is_error": false, "result": "```json\n{\"answer\": \"7\"}\n```"}"#,
            0,
            "",
            true,
        ),
        resolve_case(
            "cursor-agent-is-error",
            "cursor-agent",
            r#"{"type": "result", "subtype": "error", "is_error": true, "result": "Overloaded"}"#,
            0,
            "",
            false,
        ),
        resolve_case(
            "cursor-agent-malformed-envelope",
            "cursor-agent",
            "not json",
            0,
            "",
            false,
        ),
        resolve_case(
            "cursor-agent-exit-nonzero",
            "cursor-agent",
            "",
            1,
            "cursor-agent: auth expired",
            false,
        ),
        resolve_case(
            "cursor-agent-exit-envelope",
            "cursor-agent",
            r#"{"type": "result", "subtype": "error", "is_error": true, "result": "Not logged in"}"#,
            1,
            "",
            false,
        ),
        resolve_case(
            "apple-ok-text",
            "apple",
            r#"{"status": "ok", "text": "hello world"}"#,
            0,
            "",
            false,
        ),
        resolve_case(
            "apple-ok-value",
            "apple",
            r#"{"status": "ok", "text": "{\"answer\": \"42\"}"}"#,
            0,
            "",
            true,
        ),
        resolve_case(
            "apple-rate-limited",
            "apple",
            r#"{"status": "error", "kind": "RateLimitedError", "message": "too many requests"}"#,
            0,
            "",
            false,
        ),
        resolve_case(
            "apple-concurrent-requests",
            "apple",
            r#"{"status": "error", "kind": "ConcurrentRequestsError", "message": "a session is already responding"}"#,
            0,
            "",
            false,
        ),
        resolve_case(
            "apple-guardrail-violation",
            "apple",
            r#"{"status": "error", "kind": "GuardrailViolationError", "message": "the prompt was blocked"}"#,
            0,
            "",
            false,
        ),
        resolve_case(
            "apple-malformed-envelope",
            "apple",
            "not json",
            0,
            "",
            false,
        ),
        resolve_case(
            "apple-exit-nonzero",
            "apple",
            "",
            1,
            "spawnllm-apple: bad request",
            false,
        ),
    ]
}

const STRICT_SCHEMA_FIXTURES: [(&str, &str); 9] = [
    ("flat", include_str!("../fixtures/strict_schema/flat.json")),
    (
        "optional-field",
        include_str!("../fixtures/strict_schema/optional-field.json"),
    ),
    (
        "nested-refs",
        include_str!("../fixtures/strict_schema/nested-refs.json"),
    ),
    (
        "arrays",
        include_str!("../fixtures/strict_schema/arrays.json"),
    ),
    (
        "enums",
        include_str!("../fixtures/strict_schema/enums.json"),
    ),
    (
        "defaults",
        include_str!("../fixtures/strict_schema/defaults.json"),
    ),
    (
        "list-of-models",
        include_str!("../fixtures/strict_schema/list-of-models.json"),
    ),
    (
        "union",
        include_str!("../fixtures/strict_schema/union.json"),
    ),
    (
        "constrained",
        include_str!("../fixtures/strict_schema/constrained.json"),
    ),
];

fn strict_schema_cases() -> Vec<Case> {
    STRICT_SCHEMA_FIXTURES
        .iter()
        .flat_map(|(case, src)| {
            let schema: Value = serde_json::from_str(src).unwrap();
            ["anthropic", "openai", "apple"]
                .into_iter()
                .map(move |dialect| Case {
                    op: "strict_schema",
                    name: format!("{case}-{dialect}"),
                    input: json!({"dialect": dialect, "schema": schema}),
                })
        })
        .collect()
}

fn extract_case(name: &str, text: &str) -> Case {
    Case {
        op: "extract_json",
        name: name.to_owned(),
        input: json!({"text": text}),
    }
}

fn extract_cases() -> Vec<Case> {
    vec![
        extract_case("fenced-json", "```json\n{\"x\": 1}\n```"),
        extract_case("fenced-no-tag", "```\n{\"x\": 2}\n```"),
        extract_case("bare-object", r#"{"x": 3}"#),
        extract_case("bare-array", "[1, 2, 3]"),
        extract_case("leading-prose", "Here is the result: {\"x\": 4} — done."),
        extract_case("trailing-prose", "{\"x\": 5}\n\nHope that helps!"),
        extract_case("first-value-wins", r#"{"first": 1} and then {"second": 2}"#),
        extract_case("nested-braces-in-string", r#"{"path": "a{b}c", "n": 6}"#),
        extract_case("no-json", "just some plain text with no json at all"),
    ]
}

fn retry_case(name: &str, attempt: u32, max_attempts: u32, error_msg: Option<&str>) -> Case {
    Case {
        op: "retry_decision",
        name: name.to_owned(),
        input: json!({"attempt": attempt, "max_attempts": max_attempts, "error_msg": error_msg}),
    }
}

fn retry_cases() -> Vec<Case> {
    vec![
        retry_case(
            "transient-529-attempt-0",
            0,
            5,
            Some("Error 529 overloaded"),
        ),
        retry_case(
            "transient-rate-limit-attempt-1",
            1,
            5,
            Some("hit rate limit, retry later"),
        ),
        retry_case(
            "transient-503-attempt-2",
            2,
            5,
            Some(
                r#"API Error: 503 {"type":"error","error":{"type":"api_error","message":"Service Unavailable"}}"#,
            ),
        ),
        retry_case(
            "transient-500-attempt-3-caps-at-60",
            3,
            5,
            Some(
                r#"ERROR: {"type":"error","status":500,"error":{"type":"server_error","message":"internal error"}}"#,
            ),
        ),
        retry_case(
            "transient-overloaded-attempt-0",
            0,
            5,
            Some("the service is overloaded"),
        ),
        retry_case(
            "transient-last-attempt-no-retry",
            4,
            5,
            Some("529 overloaded"),
        ),
        retry_case("transient-max-attempts-one", 0, 1, Some("529 overloaded")),
        retry_case(
            "transient-codex-retry-limit-502",
            0,
            5,
            Some(
                "codex exited 1: user\nCap the sandbox at 512 MiB.\nERROR: exceeded retry limit, last status: 502 Bad Gateway",
            ),
        ),
        retry_case(
            "non-transient-codex-400-echoed-prompt",
            0,
            5,
            Some(CODEX_400_ECHOED_PROMPT),
        ),
        retry_case(
            "non-transient-rate-limit-in-echoed-prompt",
            0,
            5,
            Some(
                "codex exited 1: user\nBack off when you hit a rate limit.\nERROR: stream closed unexpectedly",
            ),
        ),
        retry_case(
            "non-transient-attempt-0",
            0,
            5,
            Some("invalid request: bad schema"),
        ),
        retry_case("no-error-msg", 0, 5, None),
    ]
}

fn auth_probe_case(name: &str, provider: &str, platform: &str, home: &str) -> Case {
    Case {
        op: "auth_probes",
        name: name.to_owned(),
        input: json!({"provider": provider, "host": {"platform": platform, "home": home}}),
    }
}

fn auth_probe_cases() -> Vec<Case> {
    vec![
        auth_probe_case("claude-darwin", "claude", "darwin", HOME_DARWIN),
        auth_probe_case("codex-darwin", "codex", "darwin", HOME_DARWIN),
        auth_probe_case("gemini-darwin", "gemini", "darwin", HOME_DARWIN),
        auth_probe_case("gemini-linux", "gemini", "linux", HOME_LINUX),
        auth_probe_case("antigravity-darwin", "antigravity", "darwin", HOME_DARWIN),
        auth_probe_case("antigravity-linux", "antigravity", "linux", HOME_LINUX),
        auth_probe_case("cursor-agent-darwin", "cursor-agent", "darwin", HOME_DARWIN),
        auth_probe_case("cursor-agent-linux", "cursor-agent", "linux", HOME_LINUX),
        auth_probe_case("apple-darwin", "apple", "darwin", HOME_DARWIN),
        auth_probe_case("openai-endpoint", "openai_endpoint", "darwin", HOME_DARWIN),
    ]
}

fn capabilities_cases() -> Vec<Case> {
    vec![Case {
        op: "capabilities",
        name: "capabilities".to_owned(),
        input: json!({}),
    }]
}

struct IsoHost {
    platform: &'static str,
    home: &'static str,
    config_dir_env: Option<&'static str>,
    securestorage_config_dir_env: Option<&'static str>,
    custom_oauth_url_env: Option<&'static str>,
    oauth_token_env: Option<&'static str>,
}

const ISO_DARWIN: IsoHost = IsoHost {
    platform: "darwin",
    home: HOME_DARWIN,
    config_dir_env: None,
    securestorage_config_dir_env: None,
    custom_oauth_url_env: None,
    oauth_token_env: None,
};

const ISO_LINUX: IsoHost = IsoHost {
    platform: "linux",
    home: HOME_LINUX,
    ..ISO_DARWIN
};

fn iso_sources_case(name: &str, host: IsoHost) -> Case {
    Case {
        op: "claude_isolation_sources",
        name: name.to_owned(),
        input: json!({
            "host": {
                "platform": host.platform,
                "home": host.home,
                "claude_config_dir_env": host.config_dir_env,
                "claude_securestorage_config_dir_env": host.securestorage_config_dir_env,
                "claude_code_custom_oauth_url_env": host.custom_oauth_url_env,
                "claude_code_oauth_token_env": host.oauth_token_env,
            }
        }),
    }
}

fn iso_api_case(name: &str, host: IsoHost) -> Case {
    let mut case = iso_sources_case(name, host);
    case.input["api_auth"] = json!(true);
    case
}

fn iso_sources_cases() -> Vec<Case> {
    vec![
        iso_api_case("api-auth-darwin", ISO_DARWIN),
        iso_sources_case("default-home-darwin", ISO_DARWIN),
        iso_sources_case("default-home-linux", ISO_LINUX),
        iso_sources_case(
            "config-dir-env-darwin",
            IsoHost {
                config_dir_env: Some("/Users/testuser/.acct"),
                ..ISO_DARWIN
            },
        ),
        iso_sources_case(
            "config-dir-env-trailing-slash-darwin",
            IsoHost {
                config_dir_env: Some("/Users/testuser/.acct/"),
                ..ISO_DARWIN
            },
        ),
        iso_sources_case(
            "config-dir-env-linux",
            IsoHost {
                config_dir_env: Some("/home/testuser/.acct"),
                ..ISO_LINUX
            },
        ),
        iso_sources_case(
            "config-dir-env-empty-darwin",
            IsoHost {
                config_dir_env: Some(""),
                ..ISO_DARWIN
            },
        ),
        iso_sources_case(
            "config-dir-env-default-path-darwin",
            IsoHost {
                config_dir_env: Some("/Users/testuser/.claude"),
                ..ISO_DARWIN
            },
        ),
        iso_sources_case(
            "config-dir-env-decomposed-darwin",
            IsoHost {
                config_dir_env: Some("/Users/testuser/re\u{0301}sume\u{0301}"),
                ..ISO_DARWIN
            },
        ),
        iso_sources_case(
            "securestorage-env-darwin",
            IsoHost {
                securestorage_config_dir_env: Some("/Users/testuser/.secure"),
                ..ISO_DARWIN
            },
        ),
        iso_sources_case(
            "securestorage-env-empty-over-config-dir-darwin",
            IsoHost {
                config_dir_env: Some("/Users/testuser/.acct"),
                securestorage_config_dir_env: Some(""),
                ..ISO_DARWIN
            },
        ),
        iso_sources_case(
            "securestorage-env-over-config-dir-darwin",
            IsoHost {
                config_dir_env: Some("/Users/testuser/.acct"),
                securestorage_config_dir_env: Some("/Users/testuser/.secure/"),
                ..ISO_DARWIN
            },
        ),
        iso_sources_case(
            "custom-oauth-url-darwin",
            IsoHost {
                custom_oauth_url_env: Some("https://oauth.example.test"),
                ..ISO_DARWIN
            },
        ),
        iso_sources_case(
            "custom-oauth-url-empty-darwin",
            IsoHost {
                config_dir_env: Some("/Users/testuser/.acct"),
                custom_oauth_url_env: Some(""),
                ..ISO_DARWIN
            },
        ),
        iso_sources_case(
            "oauth-token-env-darwin",
            IsoHost {
                oauth_token_env: Some("sk-ant-oat01-inherited"),
                ..ISO_DARWIN
            },
        ),
        iso_sources_case(
            "oauth-token-env-empty-darwin",
            IsoHost {
                oauth_token_env: Some(""),
                ..ISO_DARWIN
            },
        ),
    ]
}

fn iso_seed_case(
    name: &str,
    account_json: Option<&str>,
    credentials_json: &[&str],
    rejected_tokens: &[&str],
) -> Case {
    Case {
        op: "claude_isolation_seed",
        name: name.to_owned(),
        input: json!({
            "account_json": account_json,
            "credentials_json": credentials_json,
            "rejected_tokens": rejected_tokens,
        }),
    }
}

const KEYCHAIN_CREDENTIALS: &str = r#"{"claudeAiOauth": {"accessToken": "kc-tok"}}"#;
const FILE_CREDENTIALS: &str = r#"{"claudeAiOauth": {"accessToken": "file-tok"}}"#;

fn iso_seed_cases() -> Vec<Case> {
    vec![
        iso_seed_case(
            "both-files-mcp-popped",
            Some(
                r#"{"oauthAccount": {"accountUuid": "a"}, "mcpServers": {"semble": {"command": "x"}}}"#,
            ),
            &[r#"{"claudeAiOauth": {"accessToken": "tok"}}"#],
            &[],
        ),
        iso_seed_case(
            "account-only",
            Some(r#"{"oauthAccount": {"accountUuid": "b"}, "mcpServers": {"s": {}}}"#),
            &[],
            &[],
        ),
        iso_seed_case("credentials-only", None, &[KEYCHAIN_CREDENTIALS], &[]),
        iso_seed_case("both-null", None, &[], &[]),
        iso_seed_case(
            "account-without-mcp-servers",
            Some(r#"{"oauthAccount": {"accountUuid": "c"}}"#),
            &[],
            &[],
        ),
        iso_seed_case(
            "first-credentials-win",
            None,
            &[KEYCHAIN_CREDENTIALS, FILE_CREDENTIALS],
            &[],
        ),
        iso_seed_case(
            "rejected-token-falls-through",
            None,
            &[KEYCHAIN_CREDENTIALS, FILE_CREDENTIALS],
            &["kc-tok"],
        ),
        iso_seed_case(
            "all-rejected-keeps-first",
            None,
            &[KEYCHAIN_CREDENTIALS, FILE_CREDENTIALS],
            &["file-tok", "kc-tok"],
        ),
        iso_seed_case(
            "credentials-without-oauth-skipped",
            None,
            &[r#"{"mcpOAuth": {}}"#, FILE_CREDENTIALS],
            &[],
        ),
    ]
}

fn auth_rejected_case(name: &str, error_msg: &str) -> Case {
    Case {
        op: "claude_auth_rejected",
        name: name.to_owned(),
        input: json!({"error_msg": error_msg}),
    }
}

fn auth_rejected_cases() -> Vec<Case> {
    vec![
        auth_rejected_case(
            "oauth-token-revoked",
            "claude exited 1: Failed to authenticate: OAuth token revoked. Please log in again or contact your administrator.",
        ),
        auth_rejected_case(
            "oauth-session-expired",
            "claude exited 1: Failed to authenticate: OAuth session expired and could not be refreshed",
        ),
        auth_rejected_case(
            "api-401-authentication-error",
            r#"API Error: 401 {"type":"error","error":{"type":"authentication_error","message":"Invalid bearer token"}}"#,
        ),
        auth_rejected_case(
            "access-token-has-been-revoked",
            r#"API Error: 401 {"type":"error","error":{"type":"permission_error","message":"OAuth access token has been revoked"}}"#,
        ),
        auth_rejected_case(
            "overloaded-is-not-rejected",
            r#"API Error: 529 {"type":"error","error":{"type":"overloaded_error","message":"Overloaded"}}"#,
        ),
        auth_rejected_case(
            "nonzero-exit-is-not-rejected",
            "claude exited 1: tool use failed",
        ),
    ]
}

fn decide_questions() -> Value {
    json!([
        {"type": "binary", "id": "is_rollback_request", "instructions": "Does the message ask to roll back a release?"},
        {"type": "label", "id": "action", "instructions": "Which release action does the message ask for?", "options": [
            {"value": "none", "description": "No release action"},
            {"value": "release", "description": "Ship a new release"},
            {"value": "rollback", "description": "Roll back a release"},
        ]},
        {"type": "score", "id": "urgency", "instructions": "How urgent is the message?", "levels": [
            {"label": "Not urgent", "description": null},
            {"label": "Somewhat urgent", "description": null},
            {"label": "Blocking, needs action now", "description": "customers are blocked"},
        ]},
    ])
}

const DECIDE_STATE: &str = "Help! Our nightly release has been failing for 3 days and customers are blocked. Please roll it back now.";

fn decide_plan_case(
    name: &str,
    provider: &str,
    model: &str,
    state: Value,
    questions: Value,
) -> Case {
    Case {
        op: "decide_plan",
        name: name.to_owned(),
        input: json!({
            "provider": {"name": provider, "model": model},
            "api_key": "test-key",
            "state": state,
            "questions": questions,
        }),
    }
}

fn decide_plan_cases() -> Vec<Case> {
    let binary_with_criteria = json!([{
        "type": "binary",
        "id": "is_urgent",
        "instructions": "Does this convey urgency?",
        "yes": "Explicitly time-sensitive",
        "no": "No urgency expressed",
    }]);
    let structured = json!({"thread": [{"from": "user", "text": "ship it"}, {"from": "bot", "text": "queued", "attempt": 2}]});
    vec![
        decide_plan_case(
            "jev-three-questions",
            "jev",
            "jev-1.13.0",
            json!(DECIDE_STATE),
            decide_questions(),
        ),
        decide_plan_case(
            "openai-three-questions",
            "openai",
            "gpt-6-luna",
            json!(DECIDE_STATE),
            decide_questions(),
        ),
        decide_plan_case(
            "jev-binary-criteria",
            "jev",
            "jev-1.13.0",
            json!(DECIDE_STATE),
            binary_with_criteria.clone(),
        ),
        decide_plan_case(
            "openai-binary-criteria",
            "openai",
            "gpt-6-luna",
            json!(DECIDE_STATE),
            binary_with_criteria.clone(),
        ),
        Case {
            op: "decide_plan",
            name: "jev-base-url".to_owned(),
            input: json!({
                "provider": {"name": "jev", "model": "jev-1.13.0"},
                "api_key": "test-key",
                "base_url": "https://gateway.test/v1/gateway/typesafe/conn",
                "state": DECIDE_STATE,
                "questions": binary_with_criteria,
            }),
        },
        decide_plan_case(
            "jev-structured-state-verbatim",
            "jev",
            "jev-1.13.0",
            structured.clone(),
            decide_questions(),
        ),
        decide_plan_case(
            "openai-structured-state-compact",
            "openai",
            "gpt-6-luna",
            structured,
            decide_questions(),
        ),
    ]
}

fn decide_resolve_case(
    name: &str,
    provider: &str,
    status: Option<u16>,
    body: &str,
    retry_after: Option<&str>,
    retry_after_ms: Option<&str>,
    attempt: u32,
) -> Case {
    Case {
        op: "decide_resolve",
        name: name.to_owned(),
        input: json!({
            "provider": {"name": provider, "model": "m"},
            "questions": decide_questions(),
            "status": status,
            "body": body,
            "retry_after": retry_after,
            "retry_after_ms": retry_after_ms,
            "attempt": attempt,
        }),
    }
}

const JEV_RECORDED: &str = r#"{"model":"jev-1.13.0","answers":{"is_rollback_request":{"type":"noul","noul":0.99},"action":{"type":"choice","choice":"rollback","confidence":1.0,"probabilities":{"release":0.0,"rollback":1.0,"none":0.0}},"urgency":{"type":"score","score":2.0,"confidence":1.0,"legend":{"0":"Not urgent","1":"Somewhat urgent","2":"Blocking, needs action now"},"probabilities":{"0":0.0,"1":0.0,"2":1.0}}},"usage":{"input_tokens":414,"output_tokens":73}}"#;

const OPENAI_RECORDED: &str = r#"{"model":"gpt-6-luna","answers":[{"type":"predicate","name":"is_rollback_request","probability":1.0},{"type":"choice","name":"action","choice":"rollback","probabilities":[{"value":"none","probability":0.0},{"value":"release","probability":0.0},{"value":"rollback","probability":1.0}],"confidence":1.0},{"type":"score","name":"urgency","score":2.0,"probabilities":[{"value":0,"label":"Not urgent","probability":0.0},{"value":1,"label":"Somewhat urgent","probability":0.0},{"value":2,"label":"Blocking, needs action now","probability":1.0}],"confidence":1.0}],"usage":{"input_tokens":419,"input_tokens_details":{"cached_tokens":0,"cache_write_tokens":0},"output_tokens":0,"output_tokens_details":{"reasoning_tokens":0},"total_tokens":419}}"#;

const OPENAI_REFUSAL: &str = r#"{"model":"gpt-6-luna","answers":[{"type":"refusal","name":"is_rollback_request"},{"type":"choice","name":"action","choice":"none","probabilities":[{"value":"rollback","probability":0.1},{"value":"none","probability":0.8},{"value":"release","probability":0.1}],"confidence":0.7},{"type":"score","name":"urgency","score":0.9,"probabilities":[{"value":2,"label":"Blocking, needs action now","probability":0.2},{"value":0,"label":"Not urgent","probability":0.3},{"value":1,"label":"Somewhat urgent","probability":0.5}],"confidence":0.2}],"usage":{"input_tokens":419}}"#;

fn decide_resolve_cases() -> Vec<Case> {
    vec![
        decide_resolve_case(
            "jev-recorded-reorders-to-declared",
            "jev",
            Some(200),
            JEV_RECORDED,
            None,
            None,
            0,
        ),
        decide_resolve_case(
            "openai-recorded",
            "openai",
            Some(200),
            OPENAI_RECORDED,
            None,
            None,
            0,
        ),
        decide_resolve_case(
            "openai-refusal-beside-answers",
            "openai",
            Some(200),
            OPENAI_REFUSAL,
            None,
            None,
            0,
        ),
        decide_resolve_case(
            "openai-misnamed-answer-fails",
            "openai",
            Some(200),
            r#"{"model":"gpt-6-luna","answers":[{"type":"refusal","name":"urgency"},{"type":"refusal"},{"type":"refusal"}],"usage":{"input_tokens":1}}"#,
            None,
            None,
            0,
        ),
        decide_resolve_case(
            "jev-missing-answer-fails",
            "jev",
            Some(200),
            r#"{"model":"jev-1.13.0","answers":{},"usage":{"input_tokens":1}}"#,
            None,
            None,
            0,
        ),
        decide_resolve_case(
            "success-body-not-json-fails",
            "jev",
            Some(200),
            "<html>",
            None,
            None,
            0,
        ),
        decide_resolve_case(
            "jev-529-first-backoff",
            "jev",
            Some(529),
            "overloaded",
            None,
            None,
            0,
        ),
        decide_resolve_case(
            "jev-429-retry-after-seconds",
            "jev",
            Some(429),
            "",
            Some("2"),
            None,
            0,
        ),
        decide_resolve_case(
            "openai-429-retry-after-ms-wins",
            "openai",
            Some(429),
            "",
            Some("2"),
            Some("250"),
            1,
        ),
        decide_resolve_case(
            "openai-503-http-date-retry-after-backs-off",
            "openai",
            Some(503),
            "",
            Some("Wed, 21 Oct 2026 07:28:00 GMT"),
            None,
            2,
        ),
        decide_resolve_case(
            "openai-500-backoff-caps-at-5s",
            "openai",
            Some(500),
            "",
            None,
            None,
            6,
        ),
        decide_resolve_case("jev-408-retries", "jev", Some(408), "", None, None, 1),
        decide_resolve_case("no-response-retries", "jev", None, "", None, None, 0),
        decide_resolve_case(
            "openai-401-fails",
            "openai",
            Some(401),
            r#"{"error":{"message":"Incorrect API key provided","type":"invalid_request_error"}}"#,
            None,
            None,
            0,
        ),
        decide_resolve_case(
            "jev-422-fails",
            "jev",
            Some(422),
            r#"{"detail":[{"loc":["body","questions","urgency","criteria"],"msg":"too short"}]}"#,
            None,
            None,
            0,
        ),
    ]
}

pub fn all_cases() -> Vec<Case> {
    let mut cases = plan_cases();
    cases.extend(resolve_cases());
    cases.extend(strict_schema_cases());
    cases.extend(extract_cases());
    cases.extend(retry_cases());
    cases.extend(auth_probe_cases());
    cases.extend(capabilities_cases());
    cases.extend(iso_sources_cases());
    cases.extend(iso_seed_cases());
    cases.extend(auth_rejected_cases());
    cases.extend(decide_plan_cases());
    cases.extend(decide_resolve_cases());
    cases
}

pub fn contract_schemas() -> [(&'static str, &'static str); 3] {
    [
        (
            "run_spec",
            include_str!("../fixtures/schema/run_spec.schema.json"),
        ),
        (
            "invocation_plan",
            include_str!("../fixtures/schema/invocation_plan.schema.json"),
        ),
        (
            "resolved",
            include_str!("../fixtures/schema/resolved.schema.json"),
        ),
    ]
}
