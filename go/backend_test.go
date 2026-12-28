package spawnllm

import (
	"bytes"
	"context"
	"encoding/json"
	"errors"
	"os"
	"path/filepath"
	"slices"
	"strings"
	"testing"
)

func TestSelectBackendPicksFirstReady(t *testing.T) {
	withFakeBin(t)
	b, err := SelectBackend(context.Background(), SelectOpts{})
	if err != nil {
		t.Fatalf("SelectBackend: %v", err)
	}
	if b.Provider() != ProviderClaude {
		t.Fatalf("selected %s, want claude (first in priority)", b.Provider())
	}
}

func TestSelectBackendSpecialtyPromotes(t *testing.T) {
	withFakeBin(t)
	b, err := SelectBackend(context.Background(), SelectOpts{Specialty: SpecialtyDebugging})
	if err != nil {
		t.Fatalf("SelectBackend: %v", err)
	}
	if b.Provider() != ProviderCodex {
		t.Fatalf("debugging selected %s, want codex", b.Provider())
	}
}

func TestSelectBackendUnavailable(t *testing.T) {
	t.Setenv("PATH", t.TempDir())
	_, err := SelectBackend(context.Background(), SelectOpts{})
	var unavailable *BackendUnavailableError
	if !errors.As(err, &unavailable) {
		t.Fatalf("expected *BackendUnavailableError, got %v", err)
	}
	if _, ok := unavailable.Statuses[ProviderGemini]; ok {
		t.Fatal("gemini should be excluded from auto-selection")
	}
	if st := unavailable.Statuses[ProviderClaude]; st.State != BackendNotInstalled {
		t.Fatalf("claude status = %v, want NotInstalled", st.State)
	}
}

func TestSelectBackendReturnsCanceledContext(t *testing.T) {
	t.Setenv("PATH", t.TempDir())
	ctx, cancel := context.WithCancel(context.Background())
	cancel()
	_, err := SelectBackend(ctx, SelectOpts{})
	if !errors.Is(err, context.Canceled) {
		t.Fatalf("SelectBackend error = %v, want context.Canceled", err)
	}
}

func TestSelectionOrderGatesTierRestrictedBackends(t *testing.T) {
	caps, err := capabilitiesOnce()
	if err != nil {
		t.Fatalf("capabilities: %v", err)
	}
	for _, tt := range []struct {
		name      string
		model     ModelTier
		reachable bool
	}{
		{name: "small", model: Small, reachable: true},
		{name: "unspecified", model: "", reachable: false},
		{name: "medium", model: Medium, reachable: false},
		{name: "large", model: Large, reachable: false},
	} {
		t.Run(tt.name, func(t *testing.T) {
			order, err := selectionOrder(caps, "", tt.model)
			if err != nil {
				t.Fatalf("selectionOrder: %v", err)
			}
			if got := slices.Contains(order, ProviderApple); got != tt.reachable {
				t.Fatalf("apple in %v = %t, want %t", order, got, tt.reachable)
			}
			if !slices.Contains(order, ProviderClaude) {
				t.Fatalf("the tier gate dropped an unrestricted backend: %v", order)
			}
		})
	}
}

func TestExplicitBackendBypassesTheTierGate(t *testing.T) {
	backend, err := resolveBackend(context.Background(), CallOpts{Backend: AppleBackend(), Model: Large})
	if err != nil {
		t.Fatalf("resolveBackend: %v", err)
	}
	if backend.Provider() != ProviderApple {
		t.Fatalf("resolved %s, want apple", backend.Provider())
	}
}

func TestRunOnRejectsAppleSamplingKnobsWithoutRandom(t *testing.T) {
	_, err := RunOn(context.Background(), AppleBackend(), RunSpec{
		Prompt:    "hi",
		Providers: ProviderConfigs{Apple: &AppleConfig{SamplingSeed: 7}},
	})
	if err == nil || !strings.Contains(err.Error(), "require sampling='random'") {
		t.Fatalf("RunOn error = %v, want a random-only knob rejection", err)
	}
}

func TestRunOnRejectsAppleTopWithProbabilityThreshold(t *testing.T) {
	_, err := RunOn(context.Background(), AppleBackend(), RunSpec{
		Prompt: "hi",
		Providers: ProviderConfigs{Apple: &AppleConfig{
			Sampling:                     AppleSamplingRandom,
			SamplingTop:                  20,
			SamplingProbabilityThreshold: 0.9,
		}},
	})
	if err == nil || !strings.Contains(err.Error(), "not both") {
		t.Fatalf("RunOn error = %v, want a conflicting-knob rejection", err)
	}
}

func TestCoreSpecDefaults(t *testing.T) {
	cs := RunSpec{Prompt: "p", Model: "m"}.core()
	if !cs.Isolated {
		t.Error("zero UseHostConfig should isolate")
	}
	if cs.Timeout != 180 {
		t.Errorf("timeout = %d, want 180", cs.Timeout)
	}
	if cs.MaxAttempts != 5 {
		t.Errorf("max_attempts = %d, want 5", cs.MaxAttempts)
	}
	if cs.Claude != nil || cs.Codex != nil || cs.Gemini != nil {
		t.Error("absent provider configs should map to nil")
	}
	if cs.Schema != nil {
		t.Error("absent schema should map to nil")
	}
}

func TestCoreSpecUseHostConfig(t *testing.T) {
	if (RunSpec{UseHostConfig: true}).core().Isolated {
		t.Fatal("UseHostConfig true should not isolate")
	}
}

func TestCoreSpecAPIAuth(t *testing.T) {
	for _, tt := range []struct {
		name    string
		apiAuth bool
	}{
		{name: "true", apiAuth: true},
		{name: "false", apiAuth: false},
	} {
		t.Run(tt.name, func(t *testing.T) {
			if got := (RunSpec{APIAuth: tt.apiAuth}).core().APIAuth; got != tt.apiAuth {
				t.Errorf("APIAuth = %t, want %t", got, tt.apiAuth)
			}
		})
	}
}

func TestCodexServiceTierDefault(t *testing.T) {
	cs := RunSpec{Providers: ProviderConfigs{Codex: &CodexConfig{}}}.core()
	if cs.Codex.ServiceTier == nil || *cs.Codex.ServiceTier != "fast" {
		t.Fatalf("default service tier = %v, want fast", cs.Codex.ServiceTier)
	}
	explicit := "flex"
	cs = RunSpec{Providers: ProviderConfigs{Codex: &CodexConfig{ServiceTier: &explicit}}}.core()
	if *cs.Codex.ServiceTier != "flex" {
		t.Fatalf("explicit service tier = %v, want flex", *cs.Codex.ServiceTier)
	}
	empty := ""
	cs = RunSpec{Providers: ProviderConfigs{Codex: &CodexConfig{ServiceTier: &empty}}}.core()
	if cs.Codex.ServiceTier != nil {
		t.Fatalf("empty service tier = %v, want nil", *cs.Codex.ServiceTier)
	}
	_, plan, _, err := corePlan(ProviderCodex, cs, nil)
	if err != nil {
		t.Fatalf("corePlan: %v", err)
	}
	for _, arg := range plan.Argv {
		if strings.Contains(arg, "service_tier") {
			t.Fatalf("empty service tier emitted flag in argv: %v", plan.Argv)
		}
	}
}

func TestParseCodexMCPServers(t *testing.T) {
	toml := `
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
`
	got := parseCodexMCPServers(toml)
	want := []string{"computer-use", "dotted_child", "inline_table", "node_repl", "quoted-server", "top_level"}
	if !slices.Equal(got, want) {
		t.Fatalf("parseCodexMCPServers = %v, want %v", got, want)
	}
}

func TestCodexMCPOffHostPlan(t *testing.T) {
	dir := t.TempDir()
	cfg := "[mcp_servers.node_repl]\ncommand = \"node_repl\"\n\n[mcp_servers.computer-use]\ncommand = \"cua\"\n"
	if err := os.WriteFile(filepath.Join(dir, "config.toml"), []byte(cfg), 0o600); err != nil {
		t.Fatalf("write config.toml: %v", err)
	}
	env := map[string]string{"CODEX_HOME": dir}

	_, plan, _, err := corePlan(ProviderCodex, RunSpec{Prompt: "hi", Model: "gpt-5.5", UseHostConfig: true}.core(), env)
	if err != nil {
		t.Fatalf("corePlan non-isolated: %v", err)
	}
	if slices.Contains(plan.Argv, "features.mcp_servers=false") {
		t.Fatalf("argv kept dead features.mcp_servers=false: %v", plan.Argv)
	}
	for _, want := range []string{
		"plugins",
		"apps",
		"notify=[]",
		"mcp_servers.computer-use.enabled=false",
		"mcp_servers.node_repl.enabled=false",
	} {
		if !slices.Contains(plan.Argv, want) {
			t.Fatalf("non-isolated argv missing %q: %v", want, plan.Argv)
		}
	}

	_, isolated, _, err := corePlan(ProviderCodex, RunSpec{Prompt: "hi", Model: "gpt-5.5"}.core(), env)
	if err != nil {
		t.Fatalf("corePlan isolated: %v", err)
	}
	for _, arg := range isolated.Argv {
		if strings.HasPrefix(arg, "mcp_servers.") {
			t.Fatalf("isolated argv emitted per-server override %q: %v", arg, isolated.Argv)
		}
	}

	for _, spec := range []RunSpec{
		{Prompt: "hi", Model: "gpt-5.5", UseHostConfig: true, Providers: ProviderConfigs{Codex: &CodexConfig{EnableMCP: true}}},
		{Prompt: "hi", Model: "gpt-5.5", UseHostConfig: true, Agent: true},
	} {
		_, kept, _, err := corePlan(ProviderCodex, spec.core(), env)
		if err != nil {
			t.Fatalf("corePlan opt-out: %v", err)
		}
		if slices.Contains(kept.Argv, "--disable") || slices.Contains(kept.Argv, "notify=[]") {
			t.Fatalf("opt-out argv unexpectedly disabled MCP/plugins: %v", kept.Argv)
		}
		for _, arg := range kept.Argv {
			if strings.HasPrefix(arg, "mcp_servers.") {
				t.Fatalf("opt-out argv unexpectedly disabled server %q: %v", arg, kept.Argv)
			}
		}
	}
}

func TestCodexMCPServersFollowsSymlinkConfig(t *testing.T) {
	base := t.TempDir()
	dotfilesDir := filepath.Join(base, "dotfiles")
	codexDir := filepath.Join(base, "codex")
	if err := os.MkdirAll(dotfilesDir, 0o700); err != nil {
		t.Fatalf("mkdir dotfiles: %v", err)
	}
	if err := os.MkdirAll(codexDir, 0o700); err != nil {
		t.Fatalf("mkdir codex: %v", err)
	}
	target := filepath.Join(dotfilesDir, "config.toml")
	cfg := "[mcp_servers.node_repl]\ncommand = \"node_repl\"\n\n[mcp_servers.computer-use]\ncommand = \"cua\"\n"
	if err := os.WriteFile(target, []byte(cfg), 0o600); err != nil {
		t.Fatalf("write target config.toml: %v", err)
	}
	if err := os.Symlink(target, filepath.Join(codexDir, "config.toml")); err != nil {
		t.Fatalf("symlink config.toml: %v", err)
	}

	got := codexMCPServers(map[string]string{"CODEX_HOME": codexDir})
	want := []string{"computer-use", "node_repl"}
	if !slices.Equal(got, want) {
		t.Fatalf("codexMCPServers = %v, want %v", got, want)
	}
}

func TestCallRejectsUnknownModelTier(t *testing.T) {
	_, err := Call(context.Background(), "ping", CallOpts{Backend: ClaudeBackend(), Model: ModelTier("unknown")})
	if err == nil || !strings.Contains(err.Error(), `unknown model tier "unknown"`) {
		t.Fatalf("Call error = %v, want unknown model tier", err)
	}
}

type capturingBackend struct {
	spec RunSpec
}

func (*capturingBackend) Provider() Provider { return ProviderCodex }

func (*capturingBackend) CheckStatus(context.Context) BackendStatus {
	return BackendStatus{State: BackendReady}
}

func (b *capturingBackend) execute(_ context.Context, spec RunSpec, wantsValue bool) (*attempt, error) {
	b.spec = spec
	result := &Result{Raw: "ok"}
	if wantsValue {
		result.Parsed = json.RawMessage(`{"value":"ok"}`)
	}
	return &attempt{resp: &Response{Spec: spec, Result: result}}, nil
}

func TestCallOptsAPIAuth(t *testing.T) {
	tests := []struct {
		name string
		run  func(Backend) error
	}{
		{
			name: "Call",
			run: func(backend Backend) error {
				_, err := Call(context.Background(), "ping", CallOpts{Backend: backend, APIAuth: true})
				return err
			},
		},
		{
			name: "Extract",
			run: func(backend Backend) error {
				_, err := Extract[struct {
					Value string `json:"value"`
				}](context.Background(), "ping", CallOpts{Backend: backend, APIAuth: true})
				return err
			},
		},
	}

	for _, tt := range tests {
		t.Run(tt.name, func(t *testing.T) {
			backend := &capturingBackend{}
			if err := tt.run(backend); err != nil {
				t.Fatalf("%s: %v", tt.name, err)
			}
			if !backend.spec.APIAuth {
				t.Fatal("RunSpec.APIAuth = false, want true")
			}
		})
	}
}

func TestClaudeToolsNilVsEmpty(t *testing.T) {
	nilTools := RunSpec{Providers: ProviderConfigs{Claude: &ClaudeConfig{}}}.core()
	raw, err := json.Marshal(nilTools.Claude)
	if err != nil {
		t.Fatal(err)
	}
	if !bytes.Contains(raw, []byte(`"tools":null`)) {
		t.Fatalf("nil Tools should serialize to null: %s", raw)
	}
	emptyTools := RunSpec{Providers: ProviderConfigs{Claude: &ClaudeConfig{Tools: []string{}}}}.core()
	raw, err = json.Marshal(emptyTools.Claude)
	if err != nil {
		t.Fatal(err)
	}
	if !bytes.Contains(raw, []byte(`"tools":[]`)) {
		t.Fatalf("empty Tools should serialize to []: %s", raw)
	}
}

func TestClaudeSettingSourcesNilVsList(t *testing.T) {
	unset := RunSpec{Providers: ProviderConfigs{Claude: &ClaudeConfig{}}}.core()
	raw, err := json.Marshal(unset.Claude)
	if err != nil {
		t.Fatal(err)
	}
	if !bytes.Contains(raw, []byte(`"setting_sources":null`)) {
		t.Fatalf("nil SettingSources should serialize to null: %s", raw)
	}
	host := ClaudeConfig{SettingSources: []string{"user", "project", "local"}}
	raw, err = json.Marshal(RunSpec{Providers: ProviderConfigs{Claude: &host}}.core().Claude)
	if err != nil {
		t.Fatal(err)
	}
	if !bytes.Contains(raw, []byte(`"setting_sources":["user","project","local"]`)) {
		t.Fatalf("SettingSources should serialize verbatim: %s", raw)
	}
}

func TestClaudeConfigOptionalsSerializeNull(t *testing.T) {
	raw, err := json.Marshal(RunSpec{Providers: ProviderConfigs{Claude: &ClaudeConfig{}}}.core().Claude)
	if err != nil {
		t.Fatal(err)
	}
	for _, field := range []string{
		`"permission_mode":null`, `"mcp_config":null`, `"append_system_prompt":null`,
		`"system_prompt":null`, `"settings":null`, `"output_format":null`,
		`"max_turns":null`, `"max_budget_usd":null`,
	} {
		if !bytes.Contains(raw, []byte(field)) {
			t.Errorf("missing %s in %s", field, raw)
		}
	}
}

func schemaMap(t *testing.T, provider Provider) map[string]any {
	t.Helper()
	raw, err := extractSchema[echoResult](provider)
	if err != nil {
		t.Fatalf("extractSchema: %v", err)
	}
	var m map[string]any
	if err := json.Unmarshal(raw, &m); err != nil {
		t.Fatalf("decode schema %s: %v", raw, err)
	}
	if _, ok := m["$schema"]; ok {
		t.Errorf("schema still carries $schema draft key: %s", raw)
	}
	return m
}

func TestExtractSchemaAnthropicStrict(t *testing.T) {
	m := schemaMap(t, ProviderClaude)
	if m["additionalProperties"] != false {
		t.Fatalf("anthropic schema missing additionalProperties:false: %v", m)
	}
}

func TestExtractSchemaOpenAIStrict(t *testing.T) {
	m := schemaMap(t, ProviderCodex)
	if m["additionalProperties"] != false {
		t.Fatalf("openai schema missing additionalProperties:false: %v", m)
	}
	required, ok := m["required"].([]any)
	if !ok || len(required) != 1 || required[0] != "echo" {
		t.Fatalf("openai strict schema required = %v, want [echo]", m["required"])
	}
}

func TestAppleConfigDefaultsAndPlan(t *testing.T) {
	cs := RunSpec{Prompt: "hi", Providers: ProviderConfigs{Apple: &AppleConfig{}}}.core()
	if cs.Apple.UseCase != AppleUseCaseGeneral || cs.Apple.Guardrails != AppleGuardrailsDefault {
		t.Fatalf("zero AppleConfig = %s/%s, want general/default", cs.Apple.UseCase, cs.Apple.Guardrails)
	}
	if cs.Apple.Sampling != nil {
		t.Fatalf("zero Sampling = %v, want nil", *cs.Apple.Sampling)
	}
	_, plan, _, err := corePlan(ProviderApple, cs, nil)
	if err != nil {
		t.Fatalf("corePlan: %v", err)
	}
	if len(plan.Argv) != 1 || plan.Argv[0] != "spawnllm-apple" {
		t.Fatalf("argv = %v, want [spawnllm-apple]", plan.Argv)
	}
	want := `{"prompt":"hi","instructions":null,"use_case":"general","guardrails":"default","options":null,"schema":null}`
	if plan.Stdin != want {
		t.Fatalf("stdin = %s, want %s", plan.Stdin, want)
	}
}

func TestAppleConfigKnobsReachThePlan(t *testing.T) {
	cs := RunSpec{
		Prompt: "hi",
		Providers: ProviderConfigs{Apple: &AppleConfig{
			Instructions: "Tag it.",
			UseCase:      AppleUseCaseContentTagging,
			Guardrails:   AppleGuardrailsPermissiveContentTransformations,
			Temperature:  0.5,
			Sampling:     AppleSamplingRandom,
			SamplingTop:  20,
			SamplingSeed: 7,
		}},
	}.core()
	_, plan, _, err := corePlan(ProviderApple, cs, nil)
	if err != nil {
		t.Fatalf("corePlan: %v", err)
	}
	want := `{"prompt":"hi","instructions":"Tag it.","use_case":"content_tagging","guardrails":"permissive_content_transformations",` +
		`"options":{"temperature":0.5,"maximum_response_tokens":null,` +
		`"sampling":{"mode":"random","top":20,"probability_threshold":null,"seed":7}},"schema":null}`
	if plan.Stdin != want {
		t.Fatalf("stdin = %s, want %s", plan.Stdin, want)
	}
}

func TestAppleBackendResolvesFromCapabilities(t *testing.T) {
	if backendForProvider(ProviderApple).Provider() != ProviderApple {
		t.Fatal("backendForProvider(apple) should return the apple backend")
	}
	model, err := modelTier(AppleBackend(), Small)
	if err != nil {
		t.Fatalf("modelTier: %v", err)
	}
	if model != "" {
		t.Fatalf("apple model = %q, want empty (the device hosts one model)", model)
	}
}

func TestCursorAgentBackendResolvesFromCapabilities(t *testing.T) {
	if backendForProvider(ProviderCursorAgent).Provider() != ProviderCursorAgent {
		t.Fatal("backendForProvider(cursor-agent) should return the cursor-agent backend")
	}
	model, err := modelTier(CursorAgentBackend(), Small)
	if err != nil {
		t.Fatalf("modelTier: %v", err)
	}
	if model != "composer-2.5-fast" {
		t.Fatalf("cursor-agent small model = %q, want composer-2.5-fast", model)
	}
	caps, err := capabilitiesOnce()
	if err != nil {
		t.Fatalf("capabilities: %v", err)
	}
	order, err := selectionOrder(caps, "", Large)
	if err != nil {
		t.Fatalf("selectionOrder: %v", err)
	}
	if !slices.Contains(order, ProviderCursorAgent) {
		t.Fatalf("cursor-agent missing from selection order: %v", order)
	}
}
