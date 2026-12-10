# hermes-antigravity-acp

[![Release](https://img.shields.io/github/v/release/rhgo1749/hermes-antigravity-acp)](https://github.com/rhgo1749/hermes-antigravity-acp/releases/latest)
[![CI](https://github.com/rhgo1749/hermes-antigravity-acp/actions/workflows/ci.yml/badge.svg)](https://github.com/rhgo1749/hermes-antigravity-acp/actions/workflows/ci.yml)
[![License: MIT](https://img.shields.io/badge/License-MIT-blue.svg)](LICENSE)

Use Google's **official Antigravity ACP server** as a model provider for
[Hermes Agent](https://github.com/NousResearch/hermes-agent), through standard
ACP v1 JSON-RPC over stdio. No Hermes Core patch, TUI scraping, or private
transport reimplementation is required.

The default **Parked-MCP** engine keeps tool execution in Hermes while
preserving the official ACP session. The alternative Replay engine remains
selectable. This is an independent project, not affiliated with Google.
It neither redistributes Google's proprietary binaries nor extracts, copies,
or emulates Google OAuth tokens.

![How Hermes connects to the official Antigravity ACP server](docs/images/how-it-works.svg)

- **Hermes-owned tools:** native execution is not auto-approved; the default
  engine parks MCP tool calls until Hermes returns their results.
- **Live model discovery:** server-advertised model IDs, no curated fallback list.
- **Session continuity:** scoped to the conversation, including delegated children.
- **Cross-platform installer:** publisher-pinned official server downloads,
  explicit lifecycle management, and no self-update.
- **One provider package:** Parked-MCP by default, Replay by explicit opt-in.

## Status at a glance

| Topic | Status |
|---|---|
| Standalone | [v0.12.2](https://github.com/rhgo1749/hermes-antigravity-acp/releases/tag/v0.12.2), ACP server 1.5.2 |
| Hermes | `>=0.21.6` CI-proven floor; stable baseline v1.0.0 |
| OS evidence | Ubuntu 24.04 x86_64 dedicated-UID clean room; Linux aarch64, macOS arm64, Windows x64/arm64 native hosted-CI lifecycle evidence |
| Catalog (checked 2026-12-08) | Listed for Linux, macOS, and Windows at 0.12.0; see [official entry](https://github.com/NousResearch/hermes-agent/blob/main/plugin-catalog/antigravity-acp-provider.yaml) for the current pin |
| Download | Explicit install only, HTTPS from `dl.google.com`, publisher SHA-256 verified before extraction. No self-update; no redistribution. |
| Live validation | Credential-free CI does not validate authentication or real inference. An earlier supervised canary returned a response; no published end-to-end authentication or inference result for this release. |
| Usage | Both engines return only an adapter-local estimate in `completion.usage` (never server-reported figures); `/quota` is unavailable. |

## 5-minute Quick Start (single account, credential-free)

Requires Hermes `>=0.21.6`, Python 3, Git and a supported target.
No Docker, sudo, account mux, or Hermes fork is needed.

On Linux or macOS:

```bash
git clone --branch v0.12.2 https://github.com/rhgo1749/hermes-antigravity-acp.git
cd hermes-antigravity-acp
python3 scripts/install_acp.py install
python3 scripts/install_acp.py status
python3 scripts/install_acp.py verify
```

On Windows, clone the same tag and run [install-windows.cmd](install-windows.cmd)
from the checkout (double-click or run it in Command Prompt). It uses Hermes'
Python when available, otherwise the Windows Python launcher.

Start or reload Hermes and select **Antigravity ACP** in its provider/model
selector. Optional provider admission validation from the checkout:

```bash
hermes plugins validate hermes-plugin/antigravity-acp --install-deps
```

**What is verified:** the hosted clean-room runs the install and handshake
route (see [historical evidence](docs/official-server-1.4.4-clean-room-e2e-2026-11-07.md)).
There is no published end-to-end authentication or inference result for v0.12.2.

**Harness behavior (observable, ours):** `verify` requires no credentials, its
own code reads no credential stores, and the probe sends exactly one
unauthenticated `initialize` with no auth method, no prompt, and no credential material.
**Vendor behavior (not observed, no claim):** `verify` starts Google's
proprietary server as a child process with the caller's environment and no filesystem
sandbox, so what that binary reads or writes under your account is not observable
from this repository — it is neither claimed nor excluded here; see the vendor
attribution in `docs/data-and-permissions.md`.

Authentication and the first model call are outside this Quick Start.
Read [the terms and authentication boundary](#important-personal-antigravity-oauth-and-third-party-harnesses)
before signing in. See [full lifecycle and profile options](docs/quick-start.md).

## Installation paths: standalone or catalog

**Standalone:** the combined installer manages both the server and provider.
It targets the selected Hermes home by default; use `--all-profiles` or
`--hermes-home` only when needed. Update and delete via the same installer.
It refuses catalog-managed or provenance-unknown provider directories;
a provider refusal does not roll back a completed server install.

**Catalog path (Linux, macOS, Windows) — provider and server are separate.**

1. Run `hermes plugins install antigravity-acp-provider`. This step installs no Google binary.
2. Read the [official catalog entry](https://github.com/NousResearch/hermes-agent/blob/main/plugin-catalog/antigravity-acp-provider.yaml)
   and check out this repository at that entry's exact `sha` (not `main`).
   Run `python3 scripts/install_official.py` from that checkout.

Do not use `scripts/install_acp.py install` for this step: the combined installer
would attempt to manage catalog-owned provider files. Use Hermes plugin
update/remove for those files. The catalog 0.12.0 and standalone 0.12.2 pins
both use ACP server 1.5.2; always follow the catalog SHA rather than guessing.

The server-only installer supports `--status`, `--verify`, and `--uninstall`.
It leaves provider files untouched. All downloads verify Google's publisher
SHA-256 before opening or extracting the archive. See the
[ACP Registry entry](https://github.com/agentclientprotocol/registry/tree/main/antigravity-acp)
and [installer lifecycle](docs/quick-start.md).

## Important: personal Antigravity OAuth and third-party harnesses

Google's [Antigravity Terms](https://antigravity.google/terms) restrict
third-party use of personal Antigravity OAuth and describe account suspension
or termination for breaches. The [FAQ](https://www.antigravity.google/docs/faq/)
recommends Gemini Enterprise or Google AI Studio API keys for third-party
coding agents. Organizational access requires the applicable administrator grant.

The official ACP server advertising an auth method does **not** prove that
the method is permitted in a third-party client. Do not treat a personal
subscription as a third-party API substitute or use account rotation to evade
quotas. This project does not automate personal OAuth or hold Google credentials.

### Attended official-server login

Sign in only through Google's official runtime using a route permitted by
your account's terms. The included attended login driver sends ACP
`initialize` and `authenticate` only, requires confirmation and validates
the installer-managed binary. A successful authenticate response is not proof
of model access. See [terms and licensing](docs/terms-and-licensing.md) and
[authentication troubleshooting](docs/troubleshooting.md).

## Hermes provider plugin

### Engines: Parked-MCP (default) and Replay (selectable)

| Provider ID | Engine | Registration |
|---|---|---|
| `antigravity-acp` | Parked-MCP | Default since 0.9.0 |
| `antigravity-acp-replay` | Replay | Explicit opt-in |

The Parked-MCP engine was authored by [Nanako0129](https://github.com/Nanako0129)
(MIT licensed) and integrated as the default in v0.9.0. It exposes a per-session
loopback Streamable-HTTP MCP endpoint that parks requests for Hermes to execute.
The Replay engine is not deprecated. Existing `antigravity-acp-mcp` and
`agy-mcp` IDs resolve as aliases of the default provider.

To enable Replay, set the following in the installed provider's
`launch_config.json` under the selected Hermes home's
`plugins/model-providers/antigravity-acp/`, retaining existing settings:

```json
{"extra_providers": ["antigravity-acp-replay"]}
```

Restart Hermes, then select the Replay provider. Engine choice is explicit;
there is no automatic fallback or cross-engine retry of side-effecting tools.
The default connection resolves the official launcher and launches an official
server child from it for each ACP session or attempt.

### Model listing is live-only

Model discovery uses server-advertised IDs; no guessed catalog is shipped.
Availability depends on the account, engine, and server. See
[provider runtime](docs/provider-runtime.md) and [Parked-MCP contracts](docs/design-c-opt-in.md).

### Plugin settings (`Settings > Plugins` and `hermes plugins config`)

Operational defaults declared in [`plugin.yaml`](hermes-plugin/antigravity-acp/plugin.yaml)
(`config_schema`) can be configured under `Settings > Plugins` in Hermes or via
`hermes plugins config antigravity-acp-provider`, which write to
`plugins.entries.<id>.settings` in `${HERMES_HOME}/config.yaml`.

Resolution precedence (strict):
1. Explicit function or constructor argument
2. Non-empty `HERMES_ANTIGRAVITY_ACP_*` environment variable
3. `${HERMES_HOME}/config.yaml` (`plugins.entries.<plugin_id>.settings.<key>`)
4. Code default

| Setting key | Type / Choices | Default | Environment override |
|---|---|---|---|
| `thinking_level` | `auto` / `low` / `medium` / `high` / `xhigh` | `"auto"` | `HERMES_ANTIGRAVITY_ACP_MCP_THINKING_LEVEL` / `HERMES_ANTIGRAVITY_ACP_THINKING_LEVEL` |
| `collapse_effort_models` (Parked-MCP only) | `bool` | `true` | `HERMES_ANTIGRAVITY_ACP_MCP_COLLAPSE_EFFORT_MODELS` |
| `max_idle_warm` | `int` (>=0) | `4` | `HERMES_ANTIGRAVITY_ACP_MCP_MAX_IDLE_WARM` |
| `idle_ttl_seconds` | `float` (>=0) | `1800.0` | `HERMES_ANTIGRAVITY_ACP_MCP_IDLE_TTL_SECONDS` |
| `parked_disk_resume` (Parked-MCP only) | `bool` | `true` | `HERMES_ANTIGRAVITY_ACP_PARKED_DISK_RESUME` |
| `parked_resume_ttl_seconds` (Parked-MCP only) | `float` (>=0) | `604800.0` | `HERMES_ANTIGRAVITY_ACP_PARKED_RESUME_TTL_SECONDS` |
| `max_sessions_per_conn` | `int` (>=1) | `3` | `HERMES_ANTIGRAVITY_ACP_MCP_MAX_SESSIONS_PER_CONN` |
| `step_deadline_seconds` | `float` (>=1) | `300.0` | `HERMES_ANTIGRAVITY_ACP_MCP_STEP_DEADLINE_SECONDS` |
| `initialize_timeout_seconds` | `float` (>=1) | `60.0` | `HERMES_ANTIGRAVITY_ACP_MCP_INITIALIZE_TIMEOUT_SECONDS` |
| `discovery_ttl_seconds` | `float` (0..86400) | `600.0` | `HERMES_ANTIGRAVITY_ACP_MCP_DISCOVERY_TTL_SECONDS` |
| `max_failovers` | `int` (0..2) | `1` | `HERMES_ANTIGRAVITY_ACP_MCP_MAX_FAILOVERS` |
| `warm_max_total` | `int` (>=0) | `6` | `HERMES_ANTIGRAVITY_ACP_WARM_MAX_TOTAL` |
| `warm_max_per_key` | `int` (>=0) | `2` | `HERMES_ANTIGRAVITY_ACP_WARM_MAX_PER_KEY` |
| `warm_ttl_seconds` | `float` (>=0) | `30.0` | `HERMES_ANTIGRAVITY_ACP_WARM_TTL_SECONDS` |
| `rate_limit_retries` | `int` (0..8) | `2` | `HERMES_ANTIGRAVITY_ACP_RATE_LIMIT_RETRIES` |
| `probe_timeout_seconds` | `float` (>0) | `60.0` | `HERMES_ANTIGRAVITY_ACP_PROBE_TIMEOUT_SECONDS` |
| `discovery_timeout_seconds` | `float` (>0) | `60.0` | `HERMES_ANTIGRAVITY_ACP_DISCOVERY_TIMEOUT_SECONDS` |
| `state_ttl_seconds` | `int` (>0) | `86400` | `HERMES_ANTIGRAVITY_ACP_STATE_TTL_SECONDS` |
| `state_max_entries` | `int` (>0) | `512` | `HERMES_ANTIGRAVITY_ACP_STATE_MAX_ENTRIES` |
| `limit_ttl_seconds` | `int` (>0) | `604800` | `HERMES_ANTIGRAVITY_ACP_LIMIT_TTL_SECONDS` |
| `trace` | `bool` | `false` | `HERMES_ANTIGRAVITY_ACP_TRACE` |
| `trace_silence_seconds` | `float` (>0) | `60.0` | `HERMES_ANTIGRAVITY_ACP_TRACE_SILENCE_SECONDS` |

> **Note (`collapse_effort_models` opt-out):** Effort-model collapsing is on by default. To keep the individual `-low`/`-medium`/`-high`/`-xhigh` picker rows, set `collapse_effort_models: false` in the plugin settings or export `HERMES_ANTIGRAVITY_ACP_MCP_COLLAPSE_EFFORT_MODELS=0` — per the shared bool-flag convention only `1` enables it and any other non-empty value (`0`, `false`, `off`, …) disables it, and an explicit opt-out is never silently overridden.

> **Note (`collapse_effort_models` mid-thread effort changes):** When switching between explicit composite models in the picker, Hermes warns about accumulated context before changing models. With `collapse_effort_models` on (the default), changing `reasoning_effort` mid-conversation keeps the same base model ID in the picker so that warning does not trigger—Parked-MCP re-selects on the live ACP session when thinking changes mid-conversation (the server records the selection and rebuilds its agent at the start of the next turn with the persisted trajectory, so no history replay); a fresh session with a full replay happens only when the tool list changes or the switch RPC fails.

> **Note (`collapse_effort_models` with multi-account mux):** The multiplexer matches a collapsed `<base>` model id against each lane's cached `<base>-{low,medium,high,xhigh}` sibling group (2+ variants, mirroring the plugin's grouping rule), so `ACP_MUX_MODEL` pre-filtering, `ACP_MUX_AFFINITY` pinning, and `lru`/quota-aware routing keep working when a collapsed base id is requested. Effort-suffixed composite ids and singleton families keep exact-match semantics, and an unsupported-model error naming only the synthetic base id is not recorded in `excluded_models`—the real rejected sibling named in the error is evicted instead.

> **Note (`parked_disk_resume` checkpoint store):** Enabled by default, Parked-MCP writes `0600` idle checkpoints to `<owner_home>/cache/antigravity-acp-parked-sessions.json` (override with `HERMES_ANTIGRAVITY_ACP_PARKED_STATE_FILE`) storing hashed conversation keys/fingerprints plus the raw native ACP `session_id` needed for `session/resume` and zero prompt/reply/image text. Checkpoints are cleared while a turn is in flight and excluded for auxiliary, `background_review`, `side_question`, stateless, and delegated child calls. Opt out with `parked_disk_resume: false` or `HERMES_ANTIGRAVITY_ACP_PARKED_DISK_RESUME=0` (or set `HERMES_ANTIGRAVITY_ACP_PARKED_RESUME_TTL_SECONDS=0`).

> **Note (`plugins/model-providers/` manual installs):** Plugins installed via the catalog or `hermes plugins install` (`${HERMES_HOME}/plugins/<id>/`) appear in Hermes Desktop under `Settings > Plugins`. Manual or developer deployments placed under `${HERMES_HOME}/plugins/model-providers/<id>/` may be hidden in Hermes Desktop due to an upstream UI filter treating `model-providers/` entries as built-in providers; in that layout, configure settings via `hermes plugins config`, `${HERMES_HOME}/config.yaml` (`plugins.entries.model-providers/antigravity-acp.settings`), or `HERMES_ANTIGRAVITY_ACP_*` environment variables.

## Data, permissions, and processes (summary)

- **Runtime data to Google flows through the official server.** Hermes prompts,
  tool payloads, session references and attached media references reach the child
  over stdio; every model/protocol request that this runtime sends onward to Google
  originates from that Google-distributed binary. The plugin does not directly
  connect to Google's model service. Parked-MCP binds an authenticated HTTP
  endpoint to `127.0.0.1`. Distinctly, the standalone installer fetches the pinned
  server archive over HTTPS from `dl.google.com` during an explicit install command.
  Other networking inside the proprietary binary is not observed or bounded here.
- **Environment:** the ACP child receives a minimum-enumerated environment
  allowlist carrying no ambient provider API keys, gateway tokens, or session
  identity variables, plus a deliberately synthesized bounded set of `ACP_MUX_*`
  routing/session metadata (not Google credentials). The vendor child runs under
  the invoking account with no filesystem sandbox. The subprocess `HOME`/`GEMINI_HOME`
  default to a plugin-managed home directory (see the isolated-home section
  below).
- **Tools:** native `run_command` is disabled at launch; native mutation/command
  permission requests are rejected. Hermes tools follow Hermes policy and approvals.
  Replay reads are policy-guarded; native writes are denied.
- **State:** Replay checkpoints include native session IDs for resume; telemetry
  uses hashes. See the data disclosure for permissions, TTLs and cache scope.
- **Processes:** the default topology launches one official server child per ACP
  session or attempt, so concurrency/retries can yield more than one child over a
  Hermes process lifetime. A healthy child is parked after its session ends and
  reused by the next session with matching affinity and launch identity (120s TTL).
  Failed children are terminated; active and parked children have cleanup paths.
  Not daemonized services.
- **Usage:** both engines return only an adapter-local token estimate in
  `completion.usage` — a CJK-aware count of the text the adapter itself sent
  and received, never server-reported figures (issue #102 contamination stays
  structurally impossible). Prompt-result consumption is discarded;
  `usage_update` observations never populate request usage buckets. Replay
  exposes non-billing `context_occupancy` and `turn_consumption` and persists
  frame sums; Parked-MCP exposes unverified `antigravity_usage_observations`
  without persisting those observations. Core records the estimates as ordinary
  per-model usage rows; they are estimates, not billing. A contaminated
  occupancy anchor from a pre-#102 release is replaced by the next recorded
  turn. Billed tokens, context occupancy and consumption differ; `/quota` is
  unavailable.

### Isolated home (default on)

By default the plugin points each official-server subprocess at a
plugin-managed home directory, created `0700` and starting empty, so the
vendor runtime's `$HOME/.gemini` state (`GEMINI.md`, global skills/rules,
native session stores) stays out of Hermes turns and out of the user's
regular home. The plugin never reads or copies vendor credential files into
it. This is environment-variable routing by the plugin, not a security
boundary around the subprocess: there is no filesystem sandbox for it, and
its direct file operations under the invoking account are not observed or
prevented by the plugin.

Roots:

- **Hermes runtime:** `<HERMES_HOME>/plugin-data/antigravity-acp/isolated-home`
  (naturally per-profile under multiplexed gateways).
- **Standalone:** `${XDG_STATE_HOME:-~/.local/state}/hermes-antigravity-acp/isolated-home`.
- **Mux launches:** bypass the routing automatically — the MUX owns per-account
  lane homes and flock leases.

`HERMES_ANTIGRAVITY_ACP_ISOLATED_HOME` selects the mode:

| Value | Behavior |
|---|---|
| unset or empty (default) | non-mux launches use the default home; mux launches bypass |
| `0` / `false` / `off` / `disabled` (case-insensitive) | opt out — subprocesses keep the resolved user home (immediate rollback) |
| an absolute directory path | use that home; must already exist (fail-closed); combining it with a mux launch fails closed |

**One-time re-login after upgrading.** The default home starts empty and
credential copying is deliberately not a migration path, so run the provider
login command once to authenticate into the resolved home
(`setup_status` reports it as `login_command`; `login.py --isolated-home PATH`
targets an explicit home, and the opt-out tokens above disable that routing
for one login). Vendor-side native session state does not move with the
upgrade: the new home starts empty, so pre-upgrade native session references
are not visible to subprocesses launched there, while Hermes-side continuation
checkpoints are unaffected (they live under the Hermes home).

Platform matrix (environment-variable routing; there is no filesystem sandbox
for the subprocess): on Linux the managed home covers the vendor's file-based
state; on macOS `GEMINI_HOME` routes `GEMINI.md`/global skills while Keychain
credential storage stays OS-managed; Windows credential-store behavior is out
of scope. The native session stores (`conversations/`, `brain/` under
`<isolated-home>/.gemini/antigravity-acp/`) accumulate inside the managed home
and are **not** swept by the opt-in native GC — cleanup there is the
operator's responsibility, and a container/image rebuild that discards the
home requires the one-time re-login again.

See [data and permissions](docs/data-and-permissions.md) and
[usage telemetry](docs/acp-usage-telemetry.md) for exact contracts.

## OS support and verification tiers

| Platform | Evidence |
|---|---|
| Linux x86_64 (Ubuntu 24.04) | Dedicated OS UID, real-binary clean-room lifecycle |
| Linux aarch64 | Native hosted CI |
| macOS arm64 | Native hosted CI |
| Windows x64 / arm64 | Native hosted CI |

Historical [clean-room evidence](docs/official-server-1.4.4-clean-room-e2e-2026-11-07.md):
the earlier shared-UID container lifecycle was NOT EXECUTED as clean-room
acceptance evidence; an environment scrub does not establish a separate OS UID.

The [v0.10.0 release gate](https://github.com/rhgo1749/hermes-antigravity-acp/actions/runs/47081474991)
passed all five platforms on the exact release SHA. Hosted checks do not prove
auth, live model discovery, real inference or support for other architectures.

The registry pins are checked by tests; that credential-free `fake-acp`
registry/regression job performs no live feed fetch, no authentication, and no
real-binary execution. Real-binary execution in CI belongs to the dedicated-UID
`acp-clean-room` job described above and to the platform install lanes.

### CI tier structure (issue #9)

`CI gate` is the required verdict; release dispatch additionally requires an
exact-SHA Release gate. See [verification matrix](docs/release-verification-matrix.md),
[CI scope policy](docs/ci-main-push-scope.md) and [evidence ledger](docs/clean-env-e2e-smoke.md).

### Four distinct evidence classes (never conflated)

Authentication, ACP initialize, model discovery and real model inference are
separate evidence classes. A credential-free handshake proves neither auth
nor inference. Live canaries require separate approval; see [live canary](docs/live-canary.md).

## Antigravity ACP MUX (optional, preview)

The optional MUX is excluded from the default install and routes configured
accounts only when explicitly selected. Review applicable terms; it is not
a quota-evasion mechanism. See [MUX packaging](docs/mux-packaging.md).

## Troubleshooting

Run `python3 scripts/install_acp.py status` first for standalone installs.
See [troubleshooting](docs/troubleshooting.md) for missing launchers, auth,
version mismatches, tampered downloads, profile conflicts and gateway failures.

- [Hermes compatibility](docs/hermes-compatibility.md) · [ACP path contract](docs/acp-path-contract.md)
- [Server protocol notes](docs/official-server-1.2.1-contract.md) · [model surfaces](docs/official-server-1.4.4-model-surface.md)
- [Web research bridge](docs/web-research-bridge.md)

## License

Project code is MIT licensed. Google's official binaries and services remain
subject to Google's licenses and terms. See [LICENSE](LICENSE),
[NOTICE.md](NOTICE.md) and [terms and licensing](docs/terms-and-licensing.md)
for non-affiliation and Hermes Agent (Nous Research) attribution.
