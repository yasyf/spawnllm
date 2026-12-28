package spawnllm

import (
	"os"
	"path/filepath"
	"runtime"
	"slices"
	"strings"
	"unicode/utf8"
)

func platform() string { return runtime.GOOS }

func home() string { return os.Getenv("HOME") }

func configDirEnv() string { return os.Getenv("CLAUDE_CONFIG_DIR") }

func codexMCPServers(specEnv map[string]string) []string {
	codexHome := specEnv["CODEX_HOME"]
	if codexHome == "" {
		codexHome = os.Getenv("CODEX_HOME")
	}
	var configPath string
	switch {
	case codexHome != "":
		configPath = filepath.Join(codexHome, "config.toml")
	case home() != "":
		configPath = filepath.Join(home(), ".codex", "config.toml")
	default:
		return nil
	}
	data, err := os.ReadFile(configPath) // #nosec G703 -- launcher intentionally reads caller-selected Codex config like the other hosts
	if err != nil {
		return nil
	}
	return parseCodexMCPServers(string(data))
}

type tomlSection int

const (
	tomlSectionRoot tomlSection = iota
	tomlSectionMCPServers
	tomlSectionOther
)

func parseCodexMCPServers(raw string) []string {
	names := map[string]struct{}{}
	section := tomlSectionRoot
	var multilineDelim string
	multilineEscaped := false

	for line := range strings.SplitSeq(strings.ReplaceAll(raw, "\r\n", "\n"), "\n") {
		if multilineDelim != "" {
			if _, ok := findMultilineEnd(line, multilineDelim, multilineEscaped); ok {
				multilineDelim = ""
			}
			continue
		}
		trimmed := strings.TrimLeft(line, " \t")
		if trimmed == "" || trimmed[0] == '#' {
			continue
		}
		if rest, ok := strings.CutPrefix(trimmed, "[["); ok {
			if header, ok := findClosingBracket(rest, true); ok {
				keys := parseDottedKeys(header)
				if len(keys) >= 2 && keys[0] == "mcp_servers" {
					names[keys[1]] = struct{}{}
				}
			}
			section = tomlSectionOther
			continue
		}
		if rest, ok := strings.CutPrefix(trimmed, "["); ok {
			if header, ok := findClosingBracket(rest, false); ok {
				keys := parseDottedKeys(header)
				switch {
				case len(keys) == 1 && keys[0] == "mcp_servers":
					section = tomlSectionMCPServers
				case len(keys) >= 2 && keys[0] == "mcp_servers":
					names[keys[1]] = struct{}{}
					section = tomlSectionOther
				default:
					section = tomlSectionOther
				}
			}
			continue
		}
		lhs, rhs, ok := splitKeyValue(trimmed)
		if !ok {
			continue
		}
		keys := parseDottedKeys(lhs)
		switch {
		case section == tomlSectionMCPServers && len(keys) > 0:
			names[keys[0]] = struct{}{}
		case section == tomlSectionRoot && len(keys) >= 2 && keys[0] == "mcp_servers":
			names[keys[1]] = struct{}{}
		}
		multilineDelim, multilineEscaped = opensMultiline(rhs)
	}

	out := make([]string, 0, len(names))
	for name := range names {
		out = append(out, name)
	}
	slices.Sort(out)
	return out
}

func findClosingBracket(s string, double bool) (string, bool) {
	inBasic := false
	inLiteral := false
	escaped := false
	for i := range len(s) {
		b := s[i]
		if inBasic {
			switch {
			case escaped:
				escaped = false
			case b == '\\':
				escaped = true
			case b == '"':
				inBasic = false
			}
			continue
		}
		if inLiteral {
			if b == '\'' {
				inLiteral = false
			}
			continue
		}
		switch b {
		case '"':
			inBasic = true
		case '\'':
			inLiteral = true
		case '#':
			return "", false
		case ']':
			if !double {
				return s[:i], true
			}
			if i+1 < len(s) && s[i+1] == ']' {
				return s[:i], true
			}
		}
	}
	return "", false
}

func splitKeyValue(s string) (string, string, bool) {
	inBasic := false
	inLiteral := false
	escaped := false
	for i := range len(s) {
		b := s[i]
		if inBasic {
			switch {
			case escaped:
				escaped = false
			case b == '\\':
				escaped = true
			case b == '"':
				inBasic = false
			}
			continue
		}
		if inLiteral {
			if b == '\'' {
				inLiteral = false
			}
			continue
		}
		switch b {
		case '"':
			inBasic = true
		case '\'':
			inLiteral = true
		case '#':
			return "", "", false
		case '=':
			return s[:i], s[i+1:], true
		}
	}
	return "", "", false
}

func parseDottedKeys(s string) []string {
	var keys []string
	i := 0
	for i < len(s) {
		for i < len(s) && (s[i] == ' ' || s[i] == '\t') {
			i++
		}
		if i >= len(s) {
			break
		}
		var key string
		switch s[i] {
		case '"':
			i++
			var b strings.Builder
			closed := false
			for i < len(s) {
				r, size := utf8.DecodeRuneInString(s[i:])
				i += size
				if r == '"' {
					closed = true
					break
				}
				if r == '\\' {
					if i >= len(s) {
						return nil
					}
					next, nsize := utf8.DecodeRuneInString(s[i:])
					i += nsize
					switch next {
					case '"':
						b.WriteByte('"')
					case '\\':
						b.WriteByte('\\')
					case 'n':
						b.WriteByte('\n')
					case 'r':
						b.WriteByte('\r')
					case 't':
						b.WriteByte('\t')
					default:
						b.WriteRune(next)
					}
					continue
				}
				b.WriteRune(r)
			}
			if !closed {
				return nil
			}
			key = b.String()
		case '\'':
			i++
			start := i
			for i < len(s) && s[i] != '\'' {
				i++
			}
			if i >= len(s) {
				return nil
			}
			key = s[start:i]
			i++
		default:
			start := i
			for i < len(s) && isBareKeyByte(s[i]) {
				i++
			}
			if i == start {
				return nil
			}
			key = s[start:i]
		}
		keys = append(keys, key)
		for i < len(s) && (s[i] == ' ' || s[i] == '\t') {
			i++
		}
		if i < len(s) {
			if s[i] != '.' {
				return nil
			}
			i++
		}
	}
	return keys
}

func isBareKeyByte(b byte) bool {
	return (b >= 'a' && b <= 'z') || (b >= 'A' && b <= 'Z') || (b >= '0' && b <= '9') || b == '_' || b == '-'
}

func findMultilineEnd(s, delim string, escaped bool) (int, bool) {
	for i := 0; i < len(s); {
		if escaped && s[i] == '\\' {
			i += 2
			continue
		}
		if strings.HasPrefix(s[i:], delim) {
			end := i + len(delim)
			for extra := 0; extra < 2 && end < len(s) && s[end] == delim[0]; extra++ {
				end++
			}
			return end, true
		}
		i++
	}
	return 0, false
}

func opensMultiline(s string) (string, bool) {
	for i := 0; i < len(s); {
		switch {
		case s[i] == '#':
			return "", false
		case strings.HasPrefix(s[i:], `"""`):
			i += 3
			end, ok := findMultilineEnd(s[i:], `"""`, true)
			if !ok {
				return `"""`, true
			}
			i += end
		case strings.HasPrefix(s[i:], `'''`):
			i += 3
			end, ok := findMultilineEnd(s[i:], `'''`, false)
			if !ok {
				return `'''`, false
			}
			i += end
		case s[i] == '"':
			i++
		basic:
			for i < len(s) {
				switch s[i] {
				case '\\':
					i += 2
				case '"':
					i++
					break basic
				default:
					i++
				}
			}
		case s[i] == '\'':
			i++
			for i < len(s) && s[i] != '\'' {
				i++
			}
			if i < len(s) {
				i++
			}
		default:
			i++
		}
	}
	return "", false
}
