use std::collections::{BTreeSet, HashMap};
use std::path::{Path, PathBuf};

pub(crate) fn platform() -> &'static str {
    if cfg!(target_os = "macos") {
        "darwin"
    } else {
        std::env::consts::OS
    }
}

pub(crate) fn home() -> String {
    std::env::var("HOME").unwrap_or_default()
}

pub(crate) fn cache_dir() -> PathBuf {
    let home = PathBuf::from(home());
    if cfg!(target_os = "macos") {
        return home.join("Library/Caches");
    }
    match std::env::var_os("XDG_CACHE_HOME") {
        Some(dir) => PathBuf::from(dir),
        None => home.join(".cache"),
    }
}

pub(crate) fn which(binary: &str) -> Option<PathBuf> {
    let path = std::env::var_os("PATH")?;
    std::env::split_paths(&path).find_map(|dir| {
        let candidate = dir.join(binary);
        is_executable(&candidate).then_some(candidate)
    })
}

#[cfg(unix)]
fn is_executable(path: &Path) -> bool {
    use std::os::unix::fs::PermissionsExt;

    std::fs::metadata(path)
        .is_ok_and(|meta| meta.is_file() && meta.permissions().mode() & 0o111 != 0)
}

#[cfg(not(unix))]
fn is_executable(path: &Path) -> bool {
    path.is_file()
}

pub(crate) fn codex_mcp_servers(spec_env: Option<&HashMap<String, String>>) -> Vec<String> {
    let codex_home = spec_env
        .and_then(|env| env.get("CODEX_HOME"))
        .filter(|value| !value.is_empty())
        .cloned()
        .or_else(|| {
            std::env::var("CODEX_HOME")
                .ok()
                .filter(|value| !value.is_empty())
        });
    let config_path = match codex_home {
        Some(dir) => PathBuf::from(dir).join("config.toml"),
        None => {
            let home = home();
            if home.is_empty() {
                return Vec::new();
            }
            PathBuf::from(home).join(".codex").join("config.toml")
        }
    };
    let Ok(raw) = std::fs::read_to_string(config_path) else {
        return Vec::new();
    };
    parse_codex_mcp_servers(&raw)
}

#[derive(Clone, Copy, PartialEq, Eq)]
enum TomlSection {
    Root,
    McpServers,
    Other,
}

fn parse_codex_mcp_servers(raw: &str) -> Vec<String> {
    let mut names = BTreeSet::new();
    let mut section = TomlSection::Root;
    let mut multiline: Option<(&'static [u8], bool)> = None;

    for line in raw.lines() {
        if let Some((delim, escaped)) = multiline {
            if find_multiline_end(line.as_bytes(), delim, escaped).is_some() {
                multiline = None;
            }
            continue;
        }
        let trimmed = line.trim_start_matches([' ', '\t']);
        if trimmed.is_empty() || trimmed.starts_with('#') {
            continue;
        }
        if let Some(rest) = trimmed.strip_prefix("[[") {
            if let Some(header) = find_closing_bracket(rest, true) {
                let keys = parse_dotted_keys(header);
                if keys.len() >= 2 && keys[0] == "mcp_servers" {
                    names.insert(keys[1].clone());
                }
            }
            section = TomlSection::Other;
            continue;
        }
        if let Some(rest) = trimmed.strip_prefix('[') {
            if let Some(header) = find_closing_bracket(rest, false) {
                let keys = parse_dotted_keys(header);
                if keys.len() == 1 && keys[0] == "mcp_servers" {
                    section = TomlSection::McpServers;
                } else if keys.len() >= 2 && keys[0] == "mcp_servers" {
                    names.insert(keys[1].clone());
                    section = TomlSection::Other;
                } else {
                    section = TomlSection::Other;
                }
            }
            continue;
        }
        let Some((lhs, rhs)) = split_key_value(trimmed) else {
            continue;
        };
        let keys = parse_dotted_keys(lhs);
        match section {
            TomlSection::McpServers if !keys.is_empty() => {
                names.insert(keys[0].clone());
            }
            TomlSection::Root if keys.len() >= 2 && keys[0] == "mcp_servers" => {
                names.insert(keys[1].clone());
            }
            _ => {}
        }
        multiline = opens_multiline(rhs.as_bytes());
    }

    names.into_iter().collect()
}

fn find_closing_bracket(s: &str, double: bool) -> Option<&str> {
    let bytes = s.as_bytes();
    let mut in_basic = false;
    let mut in_literal = false;
    let mut escaped = false;
    for (i, &byte) in bytes.iter().enumerate() {
        if in_basic {
            if escaped {
                escaped = false;
            } else if byte == b'\\' {
                escaped = true;
            } else if byte == b'"' {
                in_basic = false;
            }
        } else if in_literal {
            if byte == b'\'' {
                in_literal = false;
            }
        } else {
            match byte {
                b'"' => in_basic = true,
                b'\'' => in_literal = true,
                b'#' => return None,
                b']' if !double => return Some(&s[..i]),
                b']' if bytes.get(i + 1) == Some(&b']') => return Some(&s[..i]),
                _ => {}
            }
        }
    }
    None
}

fn split_key_value(s: &str) -> Option<(&str, &str)> {
    let bytes = s.as_bytes();
    let mut in_basic = false;
    let mut in_literal = false;
    let mut escaped = false;
    for (i, &byte) in bytes.iter().enumerate() {
        if in_basic {
            if escaped {
                escaped = false;
            } else if byte == b'\\' {
                escaped = true;
            } else if byte == b'"' {
                in_basic = false;
            }
        } else if in_literal {
            if byte == b'\'' {
                in_literal = false;
            }
        } else {
            match byte {
                b'"' => in_basic = true,
                b'\'' => in_literal = true,
                b'#' => return None,
                b'=' => return Some((&s[..i], &s[i + 1..])),
                _ => {}
            }
        }
    }
    None
}

fn parse_dotted_keys(s: &str) -> Vec<String> {
    let bytes = s.as_bytes();
    let mut keys = Vec::new();
    let mut i = 0;
    while i < bytes.len() {
        while i < bytes.len() && matches!(bytes[i], b' ' | b'\t') {
            i += 1;
        }
        if i >= bytes.len() {
            break;
        }
        let key = match bytes[i] {
            b'"' => {
                i += 1;
                let mut out = String::new();
                let mut closed = false;
                while i < bytes.len() {
                    let ch = s[i..].chars().next().unwrap();
                    i += ch.len_utf8();
                    if ch == '"' {
                        closed = true;
                        break;
                    }
                    if ch == '\\' {
                        let Some(next) = s[i..].chars().next() else {
                            return Vec::new();
                        };
                        i += next.len_utf8();
                        match next {
                            '"' => out.push('"'),
                            '\\' => out.push('\\'),
                            'n' => out.push('\n'),
                            'r' => out.push('\r'),
                            't' => out.push('\t'),
                            other => out.push(other),
                        }
                    } else {
                        out.push(ch);
                    }
                }
                if !closed {
                    return Vec::new();
                }
                out
            }
            b'\'' => {
                i += 1;
                let start = i;
                while i < bytes.len() && bytes[i] != b'\'' {
                    i += 1;
                }
                if i >= bytes.len() {
                    return Vec::new();
                }
                let out = s[start..i].to_owned();
                i += 1;
                out
            }
            _ => {
                let start = i;
                while i < bytes.len()
                    && (bytes[i].is_ascii_alphanumeric() || matches!(bytes[i], b'_' | b'-'))
                {
                    i += 1;
                }
                if i == start {
                    return Vec::new();
                }
                s[start..i].to_owned()
            }
        };
        keys.push(key);
        while i < bytes.len() && matches!(bytes[i], b' ' | b'\t') {
            i += 1;
        }
        if i < bytes.len() {
            if bytes[i] == b'.' {
                i += 1;
            } else {
                return Vec::new();
            }
        }
    }
    keys
}

fn find_multiline_end(bytes: &[u8], delim: &[u8], escaped: bool) -> Option<usize> {
    let mut i = 0;
    while i < bytes.len() {
        if escaped && bytes[i] == b'\\' {
            i += 2;
            continue;
        }
        if bytes[i..].starts_with(delim) {
            let mut end = i + delim.len();
            let mut extra = 0;
            while extra < 2 && end < bytes.len() && bytes[end] == delim[0] {
                end += 1;
                extra += 1;
            }
            return Some(end);
        }
        i += 1;
    }
    None
}

fn opens_multiline(bytes: &[u8]) -> Option<(&'static [u8], bool)> {
    let mut i = 0;
    while i < bytes.len() {
        match bytes[i] {
            b'#' => return None,
            b'"' if bytes[i..].starts_with(b"\"\"\"") => {
                i += 3;
                match find_multiline_end(&bytes[i..], b"\"\"\"", true) {
                    Some(end) => i += end,
                    None => return Some((b"\"\"\"", true)),
                }
            }
            b'\'' if bytes[i..].starts_with(b"'''") => {
                i += 3;
                match find_multiline_end(&bytes[i..], b"'''", false) {
                    Some(end) => i += end,
                    None => return Some((b"'''", false)),
                }
            }
            b'"' => {
                i += 1;
                while i < bytes.len() {
                    if bytes[i] == b'\\' {
                        i += 2;
                    } else if bytes[i] == b'"' {
                        i += 1;
                        break;
                    } else {
                        i += 1;
                    }
                }
            }
            b'\'' => {
                i += 1;
                while i < bytes.len() && bytes[i] != b'\'' {
                    i += 1;
                }
                if i < bytes.len() {
                    i += 1;
                }
            }
            _ => i += 1,
        }
    }
    None
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn parse_codex_mcp_servers_handles_tables_subtables_quotes_and_multiline_strings() {
        let toml = r#"
# [mcp_servers.commented]
instructions = """
[mcp_servers.fake_multiline]
command = "nope"
"""
mcp_servers.top_level.command = "/bin/true"

[mcp_servers.node_repl]
command = "/Applications/Codex.app/Contents/Resources/cua_node/bin/node_repl"

[mcp_servers.node_repl.env]
CODEX_HOME = "/Users/example/.codex"

[mcp_servers.computer-use] # trailing comment
enabled = false

[mcp_servers."quoted-server"]
command = "echo"

[mcp_servers]
inline_table = { command = "npx" }
dotted_child.url = "https://example.com"

[plugins."computer-use@openai-bundled"]
enabled = true
"#;
        assert_eq!(
            parse_codex_mcp_servers(toml),
            vec![
                "computer-use",
                "dotted_child",
                "inline_table",
                "node_repl",
                "quoted-server",
                "top_level",
            ]
        );
    }
}
