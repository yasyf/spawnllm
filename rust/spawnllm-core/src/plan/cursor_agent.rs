use std::collections::BTreeMap;

use serde_json::Value;

use crate::auth::CURSOR_AGENT_API_KEY_VARS;
use crate::wire::{ExecPlan, InvocationPlan, ReadResultFrom, RunSpec};

const SCHEMA_PROMPT: &str = "Respond with ONLY a single JSON object that conforms to this JSON Schema. No prose, no explanation, no markdown code fences.\nJSON Schema:";

pub(super) fn plan(spec: &RunSpec) -> InvocationPlan {
    let mut argv = vec![
        "cursor-agent".into(),
        "--print".into(),
        "--output-format".into(),
        "json".into(),
        "--trust".into(),
    ];
    if !spec.model.is_empty() {
        argv.extend(["--model".into(), spec.model.clone()]);
    }
    if spec.agent {
        argv.push("--force".into());
    } else {
        argv.extend(["--mode".into(), "ask".into()]);
    }

    let stdin = spec.schema.as_ref().map_or_else(
        || spec.prompt.clone(),
        |schema| {
            let schema = match schema {
                Value::String(schema) => schema.clone(),
                schema => schema_json(schema),
            };
            format!("{}\n\n{SCHEMA_PROMPT}\n{schema}", spec.prompt)
        },
    );

    InvocationPlan::Exec(ExecPlan {
        argv,
        stdin,
        files: Vec::new(),
        stdout_to_file: false,
        read_result_from: ReadResultFrom::Stdout,
        env: BTreeMap::new(),
        env_unset: if spec.api_auth {
            Vec::new()
        } else {
            CURSOR_AGENT_API_KEY_VARS
                .iter()
                .map(|var| (*var).to_owned())
                .collect()
        },
        needs_claude_isolation: false,
    })
}

fn schema_json(value: &Value) -> String {
    match value {
        Value::Null => "null".into(),
        Value::Bool(value) => value.to_string(),
        Value::Number(value) => value.to_string(),
        Value::String(value) => {
            serde_json::to_string(value).expect("string serialization cannot fail")
        }
        Value::Array(values) => format!(
            "[{}]",
            values
                .iter()
                .map(schema_json)
                .collect::<Vec<_>>()
                .join(", ")
        ),
        Value::Object(object) => {
            let mut entries = object.iter().collect::<Vec<_>>();
            entries.sort_by(|(left, _), (right, _)| {
                schema_key_rank(left)
                    .cmp(&schema_key_rank(right))
                    .then_with(|| left.cmp(right))
            });
            format!(
                "{{{}}}",
                entries
                    .into_iter()
                    .map(|(key, value)| {
                        format!(
                            "{}: {}",
                            serde_json::to_string(key)
                                .expect("object key serialization cannot fail"),
                            schema_json(value)
                        )
                    })
                    .collect::<Vec<_>>()
                    .join(", ")
            )
        }
    }
}

fn schema_key_rank(key: &str) -> u8 {
    match key {
        "type" => 0,
        "properties" => 1,
        "required" => 2,
        _ => 3,
    }
}
