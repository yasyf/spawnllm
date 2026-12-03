package spawnllm

import (
	"context"
	"errors"
	"fmt"
	"net/http"
	"os"
	"os/exec"
	"slices"
	"sync"
	"time"

	"github.com/yasyf/spawnllm/go/internal/sidecar"
)

// Provider identifies an LLM backend's provider.
type Provider string

// The providers a Backend can identify as.
const (
	ProviderClaude         Provider = "claude"
	ProviderCodex          Provider = "codex"
	ProviderCursorAgent    Provider = "cursor-agent"
	ProviderGemini         Provider = "gemini"
	ProviderAntigravity    Provider = "antigravity"
	ProviderApple          Provider = "apple"
	ProviderOpenAIEndpoint Provider = "openai_endpoint"
)

// Specialty scopes backend auto-selection to the backend that serves it.
type Specialty string

// The specialties the routing table maps to a preferred backend.
const (
	SpecialtyDebugging Specialty = "debugging"
	SpecialtyReview    Specialty = "review"
	SpecialtyGeneral   Specialty = "general"
)

// BackendState is the readiness of a backend reported by CheckStatus.
type BackendState int

// The readiness states CheckStatus reports.
const (
	BackendReady BackendState = iota
	BackendNotInstalled
	BackendNotAuthenticated
)

// BackendStatus is a backend's readiness plus its CLI binary and install hint.
type BackendStatus struct {
	State       BackendState
	Binary      string
	InstallHint string
}

// Ready reports whether the backend is installed and authenticated.
func (s BackendStatus) Ready() bool { return s.State == BackendReady }

// Backend executes a RunSpec against one provider. The set is sealed to this
// package's constructors: ClaudeBackend, CodexBackend, CursorAgentBackend,
// GeminiBackend, AntigravityBackend, AppleBackend, and OpenAIEndpoint.
type Backend interface {
	Provider() Provider
	CheckStatus(ctx context.Context) BackendStatus
	execute(ctx context.Context, spec RunSpec, wantsValue bool) (*attempt, error)
}

// BackendUnavailableError reports that no backend was installed and
// authenticated, carrying each candidate's status for diagnosis.
type BackendUnavailableError struct {
	Specialty Specialty
	Statuses  map[Provider]BackendStatus
}

func (e *BackendUnavailableError) Error() string {
	return "spawnllm: no installed, authenticated LLM backend found"
}

// BackendCallError reports a provider error: a nonzero exit with stderr, or an
// error envelope on a clean exit.
type BackendCallError struct {
	Provider Provider
	ExitCode int
	Stderr   string
	Msg      string
}

func (e *BackendCallError) Error() string { return e.Msg }

// ErrTimeout is the cause of a RunError when an attempt outlives its timeout.
var ErrTimeout = errors.New("spawnllm: backend call timed out")

var capabilitiesOnce = sync.OnceValues(coreCapabilities)

type cliBackend struct {
	provider Provider
}

func (b *cliBackend) Provider() Provider { return b.provider }

func (b *cliBackend) CheckStatus(ctx context.Context) BackendStatus {
	return checkStatusViaProbes(ctx, b.provider)
}

// ClaudeBackend returns a backend for the Anthropic claude CLI.
func ClaudeBackend() Backend { return &cliBackend{provider: ProviderClaude} }

// CodexBackend returns a backend for the OpenAI codex CLI.
func CodexBackend() Backend { return &cliBackend{provider: ProviderCodex} }

// CursorAgentBackend returns a backend for Cursor's cursor-agent CLI.
func CursorAgentBackend() Backend { return &cliBackend{provider: ProviderCursorAgent} }

// GeminiBackend returns a backend for Google's gemini CLI. It is never
// auto-selected; reach it only by passing it explicitly.
func GeminiBackend() Backend { return &cliBackend{provider: ProviderGemini} }

// AntigravityBackend returns a backend for the Antigravity agy CLI.
func AntigravityBackend() Backend { return &cliBackend{provider: ProviderAntigravity} }

// AppleBackend returns a backend for the spawnllm-apple on-device Foundation
// Models sidecar. It hosts one small model, so Model is inert, auto-selection
// reaches it only for the Small tier, and every other tier reaches it only by
// passing it explicitly.
func AppleBackend() Backend { return &cliBackend{provider: ProviderApple} }

// ReasoningEffort is the reasoning_effort an OpenAIEndpoint backend sends with
// every request. The empty string sends none, leaving the server default.
type ReasoningEffort string

// The reasoning efforts an OpenAI-compatible /chat/completions server accepts.
const (
	ReasoningEffortNone    ReasoningEffort = "none"
	ReasoningEffortMinimal ReasoningEffort = "minimal"
	ReasoningEffortLow     ReasoningEffort = "low"
	ReasoningEffortMedium  ReasoningEffort = "medium"
	ReasoningEffortHigh    ReasoningEffort = "high"
	ReasoningEffortXhigh   ReasoningEffort = "xhigh"
)

// OpenAIOpts configures an OpenAIEndpoint backend. APIKey "" becomes "local";
// Client nil uses http.DefaultClient; ReasoningEffort "" sends no
// reasoning_effort.
type OpenAIOpts struct {
	APIKey          string
	Client          *http.Client
	ReasoningEffort ReasoningEffort
}

// OpenAIEndpoint returns a backend that POSTs to an OpenAI-compatible
// /chat/completions endpoint. It is never auto-selected.
func OpenAIEndpoint(baseURL, model string, opts OpenAIOpts) Backend {
	apiKey := opts.APIKey
	if apiKey == "" {
		apiKey = "local"
	}
	client := opts.Client
	if client == nil {
		client = http.DefaultClient
	}
	return &openaiBackend{baseURL: baseURL, model: model, apiKey: apiKey, reasoningEffort: opts.ReasoningEffort, client: client}
}

func backendForProvider(p Provider) Backend {
	switch p {
	case ProviderClaude:
		return ClaudeBackend()
	case ProviderCodex:
		return CodexBackend()
	case ProviderCursorAgent:
		return CursorAgentBackend()
	case ProviderGemini:
		return GeminiBackend()
	case ProviderAntigravity:
		return AntigravityBackend()
	case ProviderApple:
		return AppleBackend()
	default:
		return nil
	}
}

// SelectOpts configures SelectBackend. Specialty promotes its backend to the
// front of the chain; Model is the abstract tier the run wants, gating backends
// core restricts to a subset of tiers, and its zero value names no tier — the
// shape Run takes, whose spec carries a concrete provider model id — which
// excludes every tier-restricted backend; Timeout bounds each readiness probe
// (0 → 10s).
type SelectOpts struct {
	Specialty Specialty
	Model     ModelTier
	Timeout   time.Duration
}

// SelectBackend returns the first installed, authenticated backend in priority
// order, promoting Specialty's backend to the front and skipping the auto-select
// exclusions plus every backend whose tier restriction excludes Model. It returns
// a *BackendUnavailableError when none is ready.
func SelectBackend(ctx context.Context, opts SelectOpts) (Backend, error) {
	timeout := opts.Timeout
	if timeout <= 0 {
		timeout = 10 * time.Second
	}
	caps, err := capabilitiesOnce()
	if err != nil {
		return nil, err
	}
	order, err := selectionOrder(caps, opts.Specialty, opts.Model)
	if err != nil {
		return nil, err
	}
	statuses := make(map[Provider]BackendStatus, len(order))
	for _, p := range order {
		b := backendForProvider(p)
		probeCtx, cancel := context.WithTimeout(ctx, timeout)
		st := b.CheckStatus(probeCtx)
		cancel()
		statuses[p] = st
		if st.Ready() {
			return b, nil
		}
	}
	if err := ctx.Err(); err != nil {
		return nil, err
	}
	return nil, &BackendUnavailableError{Specialty: opts.Specialty, Statuses: statuses}
}

func selectionOrder(caps capabilities, specialty Specialty, model ModelTier) ([]Provider, error) {
	excluded := make(map[string]bool, len(caps.AutoSelectExcludes))
	for _, e := range caps.AutoSelectExcludes {
		excluded[e] = true
	}
	seen := map[string]bool{}
	var order []Provider
	if specialty != "" {
		p, ok := caps.Specialties[string(specialty)]
		if !ok {
			return nil, fmt.Errorf("spawnllm: unknown specialty %q", specialty)
		}
		order = append(order, Provider(p))
		seen[p] = true
	}
	for _, p := range caps.Priority {
		if seen[p] || excluded[p] {
			continue
		}
		if tiers, restricted := caps.AutoSelectTiers[p]; restricted && !slices.Contains(tiers, string(model)) {
			continue
		}
		order = append(order, Provider(p))
		seen[p] = true
	}
	return order, nil
}

func modelTier(b Backend, tier ModelTier) (string, error) {
	if ob, ok := b.(*openaiBackend); ok {
		return ob.model, nil
	}
	caps, err := capabilitiesOnce()
	if err != nil {
		return "", err
	}
	tiers, ok := caps.Models[string(b.Provider())]
	if !ok {
		return "", fmt.Errorf("spawnllm: no model tiers for provider %q", b.Provider())
	}
	return tiers.tier(tier)
}

func checkStatusViaProbes(ctx context.Context, provider Provider) BackendStatus {
	probes, err := coreAuthProbes(provider)
	if err != nil {
		return BackendStatus{State: BackendNotAuthenticated}
	}
	launch, err := resolveBinary(probes.Binary)
	if err != nil {
		return BackendStatus{State: BackendNotInstalled, Binary: probes.Binary, InstallHint: installHint(probes)}
	}
	for _, p := range probes.Probes {
		if runProbe(ctx, launch, p) {
			return BackendStatus{State: BackendReady, Binary: probes.Binary}
		}
	}
	return BackendStatus{State: BackendNotAuthenticated, Binary: probes.Binary}
}

// resolveBinary returns the argv prefix that runs binary, reporting an error
// when it is not installed. Every CLI but the Apple sidecar must be on PATH; the
// sidecar falls back to binrun against its pinned descriptor.
func resolveBinary(binary string) ([]string, error) {
	if binary == sidecar.Binary {
		return sidecar.Launch()
	}
	path, err := exec.LookPath(binary)
	if err != nil {
		return nil, err
	}
	return []string{path}, nil
}

func installHint(probes authProbes) string {
	if probes.Binary == sidecar.Binary {
		return sidecar.InstallHint
	}
	if probes.InstallHint == nil {
		return ""
	}
	return *probes.InstallHint
}

func runProbe(ctx context.Context, launch []string, p authProbe) bool {
	switch p.Kind {
	case "exec_exit0":
		argv := append(append([]string{}, launch...), p.Argv[1:]...)
		return exec.CommandContext(ctx, argv[0], argv[1:]...).Run() == nil
	case "keychain_exists":
		return exec.CommandContext(ctx, "security", "find-generic-password", "-s", p.Service, "-a", p.Account).Run() == nil
	case "env_any":
		for _, v := range p.Vars {
			if os.Getenv(v) != "" {
				return true
			}
		}
		return false
	case "file_exists":
		_, err := os.Stat(p.Path)
		return err == nil
	default:
		return false
	}
}
