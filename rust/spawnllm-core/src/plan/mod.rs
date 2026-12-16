mod antigravity;
mod apple;
mod claude;
mod codex;
mod cursor_agent;
mod gemini;
mod openai;

use serde::Deserialize;
use serde_json::Value;

use crate::wire::{InvocationPlan, RunSpec};
use crate::{OpError, OpResult, from_input};

#[derive(Debug, Clone, Copy, Deserialize)]
#[serde(rename_all = "snake_case")]
enum Provider {
    Claude,
    Codex,
    #[serde(rename = "cursor-agent")]
    CursorAgent,
    Gemini,
    Antigravity,
    Apple,
    OpenaiEndpoint,
}

#[derive(Debug, Clone, Default, Deserialize)]
pub(super) struct PlanHost {
    #[serde(default)]
    pub(super) codex_mcp_servers: Vec<String>,
}

#[derive(Debug, Clone, Deserialize)]
struct PlanInput {
    provider: Provider,
    spec: RunSpec,
    #[serde(default)]
    host: PlanHost,
}

fn plan(input: PlanInput) -> InvocationPlan {
    match input.provider {
        Provider::Claude => claude::plan(&input.spec),
        Provider::Codex => codex::plan(&input.spec, &input.host),
        Provider::CursorAgent => cursor_agent::plan(&input.spec),
        Provider::Gemini => gemini::plan(&input.spec),
        Provider::Antigravity => antigravity::plan(&input.spec),
        Provider::Apple => apple::plan(&input.spec),
        Provider::OpenaiEndpoint => openai::plan(&input.spec),
    }
}

pub(crate) fn dispatch(input: Value) -> OpResult {
    serde_json::to_value(plan(from_input::<PlanInput>(input)?)).map_err(OpError::internal)
}
