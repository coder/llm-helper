# Changelog

All notable changes to this project are documented here.

The format follows [Keep a Changelog](https://keepachangelog.com/en/1.1.0/),
and this project adheres to [Semantic Versioning](https://semver.org/spec/v2.0.0.html).
Entries for 0.3.1 and earlier were reconstructed from the commit history after
the fact.

## [Unreleased]

### Added

- Models from an external drive: `llm-helper export <org/model>... <drive-path>`
  copies models from the Hugging Face cache onto a drive, and
  `llm-helper import <drive-path>` copies them into the cache the server
  reads, from a drive written by `export`, a copy of a cache, an
  `hf download --local-dir` folder or a model folder. Files are verified
  against their hashes as they are copied, an interrupted copy resumes,
  incomplete models (including a split GGUF missing a piece) and a drive that
  is too small or FAT32 are refused, `export` records file hashes so `import`
  can check a plain copy, and
  `import --recipe <id>` stages the models a tested recipe pins. See the new
  "Offline machines and external drives" page.
- Offline machines: with `HF_HUB_OFFLINE=1` in `config.env`, or once the Hub
  does not answer, `new`, `inspect` and `search` read the local cache instead
  of the Hub, and a new profile tells its server to stay off the network
  (`HF_HUB_OFFLINE=1` for vLLM and MLX, `--offline` for a llama.cpp that lists
  it). Engines declare this in `offline` and `hub_cache_env`.
- `doctor` prints the model cache the server reads and its free space, and
  warns when the shell's `HF_HOME` or `HF_HUB_CACHE` points elsewhere.
- Grace Hopper and Grace Blackwell (GH200, GB200, GB300, including the DGX
  Station GB300): a mixture-of-experts model too big for the GPU's own memory
  can keep part of its experts in the Grace CPU's memory. `inspect` and the
  panel recommend the largest copy that fits on the GPU, and only when none
  does, the largest that fits with offload. `new` gives such a profile
  vLLM's `--cpu-offload-gb` and `--cpu-offload-params experts`; llama.cpp
  places experts itself. `doctor` and `setup` print the CPU memory available
  for it. Engines declare this in a new `offload` field.
- On a machine whose GPUs are different models, such as a DGX Station's GB300
  and its display GPU, `setup` records the GPUs with the most memory in
  `config.env` as `CUDA_VISIBLE_DEVICES`, by UUID, and `doctor` warns until
  it is set.
- Warm-up: a profile's `WARMUP_FILE` names a chat request that llm-helper
  sends when `up`, `restart` or `switch` sees the server healthy, and that the router sends when a
  server comes back, so the server has the client's fixed prompt cached
  before the first chat. `llm-helper warmup capture` records one from a real
  request through the router, and `llm-helper warmup` sends it and reports
  how much came from the cache.
- The router counts prompt tokens and cached prompt tokens per model.
  `status`, the panel and `/router/stats` show how much of each model's
  prompts came from the cache. vLLM is started with
  `--enable-prompt-tokens-details` so it reports them.
- Docs: how llama.cpp's prompt cache works on hybrid models and how to size
  it with `--cache-ram`.
- Model types: what an architecture needs to run correctly is now data, one
  file per HuggingFace `model_type` in `catalogue/model-types/`. `new` applies
  the file for the repo's `model_type` and the profile's engine.
  `llm-helper model-types list` and `show` print them, and a file in
  `model-types.d/` in the config directory adds one or replaces a shipped one
  without a rebuild.
- `new` on a DeepSeek V4 repo (`deepseek_v4`: Flash, Pro, Flash Vision) adds
  `--tokenizer-mode deepseek_v4` and the `deepseek_v4` tool-call and reasoning
  parsers. The repos ship no chat template, so a profile without the tokenizer
  mode could not serve chat requests.
- Thinking models: `inspect` says when a model's chat template has a thinking
  switch and whether it is on by default, `new` records it as `THINKING` in the
  profile, and `list` and `status` show it. `new --thinking on|off` and the
  panel's Thinking control set the default through vLLM's
  `--default-chat-template-kwargs`. Covers Qwen3, Qwen3.5, GLM-4.5 and later,
  DeepSeek V3.1 and V4, and SmolLM3; the switch lives in each model type's
  catalogue file.
- `inspect` prints the engine's note on hybrid models, whose layers are not
  all attention. llama.cpp's note
  says to keep the system prompt and tools identical between chats, since it
  reuses a cached prompt on these models only up to the start of a user
  message.
- `glm-5.3-flash-tf-ablit-2spark` recipe: the GLM-5.3 Flash TensorFold launch
  across two DGX Sparks with the abliterated checkpoint, thinking kept on.
- `deepseek-v4.1-flash-4spark` recipe: DeepSeek V4.1 Flash (the 1017
  checkpoint) sharded TP=4 across four DGX Sparks with DSpark speculative
  decoding, at 131072 context.
- `inkling-2-small-4spark` recipe: Inkling 2 Small (NVFP4) sharded TP=4
  across four DGX Sparks, at 114688 context.
- A recipe can declare a `model` deviation when it serves a different
  checkpoint than its upstream names, and `recipediff` still compares the
  rest of the upstream file.
- Several models at once: every running model is an instance with its own
  port, service and log. `llm-helper up <profile>` starts one next to the
  others on the next free port from `PORT` (or `--port`), after checking it
  fits in the memory the running ones on the same GPUs leave (on Apple
  silicon, the Metal limit); `--mem-util` and `--kv-cache` give it a smaller
  share. Two `up` runs at once, or `up` and the panel, never pick the same
  port. `down <profile>` stops one. On Linux each instance
  is a unit of the `llm-helper@.service` template; on macOS each is its own
  launchd job, `com.coder.llm-helper.<profile>`. After a reboot they start
  oldest first, and one that no longer fits exits with status 78 instead of
  loading. See the new "Several models at once" page.
- `llm-helper default <profile>` picks the model Coder selects first,
  recorded as `DEFAULT_PROFILE`. Without it, the instance started first is
  the default.
- `llm-helper router`: an opt-in router that serves every instance on one
  port (8000 by default) and dispatches by the request's `model`.
  `router install-service` runs it as a service and records `ROUTER_PORT`;
  point the Coder AI provider at it to offer every running model. With
  `VLLM_API_KEY` set it requires that key as a bearer token, and a recipe
  instance is reached on the machine that runs its head.
- `llm-helper migrate` moves a model started by an earlier release from the
  single `vllm.service` (or `com.coder.vllm`) unit to an instance on the same
  port. That unit keeps serving until `migrate` runs, `doctor` reports when it
  is still needed, and `up` refuses to start a model until then. For a recipe
  profile it also rewrites the recipe's service and health watchdog units.
- Panel: one row per instance with Restart, Stop and Make default, and Run
  for saved profiles that are not running. New API: `GET /api/instances` and
  `POST /api/instances/{name}/up|down|restart|default`; `/api/logs` takes
  `?instance=`.
- `recipes install-service` follows `SERVICE_SCOPE`. With `user` it installs
  the recipe unit and its watchdog in `~/.config/systemd/user`, enables
  lingering so they start at boot, and needs no sudo.
- AMD Ryzen AI Max (Strix Halo): the machine is recognised by its PCI id and
  sized against the GPU's GTT limit, the system memory amdgpu lets it map,
  rather than as a CPU-only box. A hardware definition can now match by
  `pci_devices`, and `hardware report` records `gtt_bytes`.
- `setup` records the server named by the provider's key in the environment,
  such as `LLAMA_SERVER_BIN`, instead of the one on PATH, and refuses to run
  when that key names something that is not an executable. With a
  `config.env` already in place, it keeps the file and says when the key in
  the environment differs from it.
- `setup --service-scope user` writes a config whose model services run in
  the user's service manager, which needs no sudo. On Linux, `doctor` warns
  when lingering is off for that user, since the models then do not start at
  boot.
- Docs: llama.cpp on an AMD GPU under Linux (the release's Vulkan and ROCm
  builds, and the `render` group), and DeepSeek V4 Flash Vision measured on a
  Ryzen AI Max with both.
- `doctor` shows the GTT limit on a Strix Halo and, when it is well below
  90% of RAM, the ttm `pages_limit` that raises it; see docs/memory.md.
- `doctor` warns when an amdgpu GPU is present but the user cannot open
  `/dev/kfd` or `/dev/dri/renderD*`, which makes llama.cpp's ROCm build fail
  with "no ROCm-capable device is detected", and names the `usermod` fix.

### Changed

- Grace Hopper and Grace Blackwell GPUs are sized by their own HBM rather
  than as one pool with system memory, which promised a GH200 about 480 GB
  for a 96 GB GPU, and `--gpu-memory-utilization` is no longer capped on
  them as on a DGX Spark.
- Multimodal mixture-of-experts repos that keep their experts in
  `text_config`, such as GLM-5.3-Flash, are now recognised as MoE, so they
  can be offered expert offload and their GGUF builds get the same plugin
  warning as other MoE models.
- gpt-oss profiles now carry `TIKTOKEN_ENCODINGS_BASE` themselves, and
  `setup` no longer writes it into `config.env`. Existing configs keep the
  line, and existing profiles serve as before.
- `doctor` no longer reports whether the tiktoken vocab files are on disk,
  and its JSON drops `harmony_vocab`. `new` fetches the files when a model
  needs them.
- The chat template fix for a system message after the first turn applies to
  Qwen3.5 repos (`qwen3_5` and `qwen3_5_moe`, which includes Ornith), not to
  any repo whose template contains the same text.
- `stop` is another name for `down`. `restart`, `logs` and `status` take a
  profile name, and act on the only instance when exactly one runs; `status`
  lists every instance.
- `switch` is deprecated and hidden: it stops every other instance and runs
  the one named. Use `up` and `down`. It will be removed in a later release.
- `new`, `search` and the panel's "Pull and run" start the model as an
  instance next to the running ones instead of replacing them.
- Coder sync offers every running instance. Without the router, only the one
  on `PORT` is enabled, since the provider has one base URL, and sync names
  the ones it left out.
- `setup` no longer installs a service unit; `up` installs each instance's.
- A running profile can't be removed; stop it first.
- The panel's sudoers line covers `llm-helper@*.service`, one unit per
  command.
- The recipe health watchdog keeps its launch and stopped markers per
  profile, so stopping or launching one recipe no longer pauses another's
  watchdog. Markers left by an earlier release are ignored.
- The router answers a request for a model whose instance is still loading
  with 503 and `Retry-After`, as llama.cpp does, instead of 404
  `model_not_found`. OpenAI-compatible clients, Coder among them, retry it
  instead of failing the chat. A request to an instance that does not answer
  also gets 503 instead of 502, with an OpenAI-style JSON error body; so does
  a pool backend.

### Removed

- The single-model state: `state/active.env`, `state/active-profile` and the
  idea of one active profile. `migrate` converts them.
- The panel API's `/api/switch`, `/api/restart` and `/api/stop`, replaced by
  the per-instance endpoints.

### Fixed

- `inspect <repo>:<quant>`, the form a llama.cpp profile's `MODEL` takes,
  failed with "hub lookup: HTTP 401" because the quant was sent as part of
  the repo id. It now looks up the repo and reports that quant's size.
- `inspect`, `new` and the panel sized the KV cache of GLM-5.3-Flash about
  50 times too large: its 34 linear-attention layers counted as full
  attention, and its 11 latent-attention layers as 64 full heads. A
  `linear_attention` layer now holds no cache, and a latent-attention layer
  (`kv_lora_rank`, as in DeepSeek V2 and V3 and GLM-5) holds its latent, rotary
  key and indexer key. DeepSeek V3's estimate falls about 25 times with it.
- Profiles for Qwen3 hybrid models got `--reasoning-parser deepseek_r1` from
  the card's `vllm serve` line. With thinking turned off
  (`enable_thinking: false`), a non-streaming reply then came back with
  `content` empty and the answer in `reasoning`. When the card's SGLang
  command names a different parser and the installed vLLM has one by that
  name (Qwen3's cards name `qwen3`), that parser is used, and `inspect` and
  `new` say so. Existing profiles keep their parser; change one with
  `llm-helper set`.

## [0.6.0] - 2026-11-04

### Added

- Providers: a profile can run on an inference server other than vLLM. The
  first is MLX (`mlx_lm.server` from mlx-lm) on Apple Silicon. A profile
  records its server in `PROVIDER=`, and one without it is vLLM, so every
  existing profile serves as before. `PROVIDER` in `config.env` picks the
  server for new profiles only, and `setup --provider mlx` writes it with
  `MLX_LM_BIN`. vLLM-only steps (model-card flags, parser checks, KV sizing,
  GGUF quants, shards) are skipped or refused for an MLX profile. See
  `docs/providers.md`.
- llama.cpp provider: `llama-server` serves GGUF models on Metal, CUDA or the
  CPU. `setup --provider llamacpp` writes `LLAMA_SERVER_BIN`, and
  `new <repo> --quant Q4_K_M` picks one GGUF file out of a repo. Unlike MLX it
  checks `VLLM_API_KEY`, so it listens on every interface as vLLM does; with
  no key set it stays on `127.0.0.1`. The key reaches `llama-server` as
  `LLAMA_API_KEY` in its environment, not as `--api-key`, so `ps` does not
  show it.
- macOS serves on the Apple Silicon GPU through vllm-metal. llm-helper asks
  the Python beside `VLLM_BIN` whether `vllm_metal` is importable and reads the
  Metal working set from MLX; `setup` and `doctor` say which backend is in use.
  Under vllm-metal, new profiles default `GPU_MEMORY_UTILIZATION` to `0.9` of
  the working set, the model budget is measured against the working set rather
  than RAM, and `doctor` skips the source-build toolchain. `setup` finds the
  `vllm` that Homebrew and the install script put off `PATH`. A headless Mac
  runs the server as a LaunchDaemon with `SERVICE_SCOPE=system`. The CPU
  backend still works where vllm-metal is not installed. vllm-metal 0.32.0
  ignores `--kv-cache-memory-bytes`, so there `new` leaves the KV cache to
  vllm-metal and says so, and plans a size only for builds that honor it.
- `metal-limit` shows and sets the GPU's wired memory limit on macOS, and
  installs a boot-time daemon to reapply it, since the sysctl resets on
  reboot. A higher limit gives vllm-metal more of the RAM at the cost of
  headroom for macOS.
- `node add` describes the node's hardware over SSH (memory and NVIDIA GPUs,
  using only `/proc/meminfo` and `nvidia-smi` there, so llm-helper need not
  be installed on it), and `node ls` shows it. A node that cannot be reached
  is still added; `node probe` describes it later, and `--no-probe` skips it.
- Hardware definitions: what llm-helper knows about specific machines (how a
  GPU's memory is shared, its architecture, the flags that abort there, PCI
  vendors) is data in `catalogue/hardware/`, one file per entry, each with a
  reason, in `machines/`, `architectures/` and `vendors/`. Files in the same
  folders under `hardware.d` in the config directory add definitions without
  a rebuild but cannot change shipped ones. `hardware list` shows the
  definitions in effect and `hardware report` prints a machine's readings,
  without host identifiers, to contribute a new one. Every shipped machine is
  tested against a report in `catalogue/hardware/reports/`, and no two may
  match the same GPU. See `docs/hardware.md`.
- Detection reads more than GPU names: compute capability and addressing
  mode from `nvidia-smi`, Jetson markers, the PCI bus and the cgroup memory
  limit. `doctor` shows which definition matched and what decided whether
  memory is shared, lists AMD GPUs and other accelerators it does not drive
  yet, and warns when an NVIDIA GPU has no working driver, when the driver's
  device node is present but `nvidia-smi` fails, when the machine is sized for
  the CPU backend despite an accelerator, when a `hardware.d` file
  was skipped, when more than one definition matches a GPU, and when memory
  on a unified machine is already in use.
- Engines: each inference server (vLLM, MLX, llama.cpp) is a definition in
  its own file in `catalogue/engines/`, named after it, rather than Go code:
  its command, how it takes the model and the API key, where it listens, its
  health check and the reason for each. `*.json` files in `engines.d` in the
  config directory add engines without a rebuild but cannot change shipped
  ones. `engines list` and `engines show` print the engines in effect. See
  "Contributing an engine" in `docs/providers.md`.
- Recipes can run engines other than vLLM. A recipe names its engine in
  `provider`, the hardware it needs in `requires`, Hugging Face models pinned
  to a revision in `models`, and engine settings in `params`. Each shipped
  recipe is its own file in `catalogue/recipes/`, named after it.
  `recipes launch` checks each node's GPU vendor against the engine, and
  checks the pinned revisions are fully downloaded in each node's Hugging
  Face cache, printing the `hf download` command for any that is missing or
  incomplete. It waits on the engine's own health path, asked on the head
  node itself, so an engine that listens only on loopback is still seen to
  serve. `*.json` files in `recipes.d` add local recipes, which
  `recipes list` marks as local. See
  "Contributing a source" in `docs/recipes.md`.
- TensorFold (`tensorfold-python`) engine and the
  `glm-5.3-flash-tf-2spark` recipe: GLM-5.3 Flash sharded across two DGX
  Sparks at a 1M-token context, derived from MiaAI-Lab's launcher. Its
  drafter, `incoai/GLM-5.3-Flash-DFlash2`, is CC BY-NC-ND 4.0, for
  non-commercial use only.

### Changed

- The tool is now called llm-helper. Releases ship the binary as both
  `llm-helper` and `vllm-helper`, archives are named `llm-helper_*`, and the
  help, version, docs and the commands that messages suggest use the new name.
  Nothing on disk changes: the config and state directories, `VLLM_HELPER_*`
  overrides, `VLLM_BIN`, `VLLM_API_KEY` and the `vllm.service` /
  `com.coder.vllm` units keep their names, and `vllm-helper upgrade` from
  0.5.0 and earlier finds the new build as before. That upgrade installs only
  `vllm-helper`, so link `llm-helper` beside it as `docs/install.md` shows.
- `spark doctor` and `spark install-prereqs` use the same build toolchain
  checks as `doctor`. Python headers are looked for where the vllm venv's own
  interpreter expects them, rather than at `/usr/include/python3.12`, and
  only missing packages are installed.
- `recipes list` shows the hardware each recipe was measured on instead of
  calling it "this hardware", and a recipe launched on a node that matched
  different hardware says so.
- The docs sidebar, on the docs site and in the panel, folds the CLI
  reference. It opens when the page you are on is inside it, and the arrow
  beside it opens and closes it.

### Fixed

- On a machine with more than one NVIDIA GPU only the first was read, so
  `doctor`, `setup` and the panel described one card. Every GPU is now listed,
  and the budget, still one GPU's worth because that is what a server without
  `--tensor-parallel-size` uses, says so.
- `CUDA_VISIBLE_DEVICES` was ignored when sizing models and fitting
  `--gpu-memory-utilization`, so a server limited to one card was sized
  against GPU 0. The value the server is started with, from `config.env`, the
  profile or the environment, now decides which GPU is described, and `doctor`
  says how many it hides. Servers are started with
  `CUDA_DEVICE_ORDER=PCI_BUS_ID`, so an index names the GPU `nvidia-smi` gives
  that index. A shard reads the profile it serves rather than the active one,
  and a switch made from the CLI reaches a running panel.
- Flags known to abort vLLM on an architecture, such as SM100-only kernels on
  a GB10, were only refused when a tested recipe launched. They are now
  refused for `start`, a profile's `EXTRA_ARGS` and shards, and a recipe or
  shard checks each node's own architecture. A shard's head is checked against
  the GPU it will run on before any node is stopped.
- With `CUDA_VISIBLE_DEVICES` hiding every GPU, the budget was still a GPU's
  worth. It is now zero, on a Jetson too, and `doctor` says why. `inspect` and
  the panel say nothing fits, rather than that no budget is configured.
- A hung `nvidia-smi` hung `doctor`, `search` and the panel. It now gets 10
  seconds.
- Inside a container or a unit with a cgroup memory limit, the budget was
  sized for the host's RAM. It is now held to the limit.
- Adding a node again to correct its `--host` dropped its SSH target and
  probed hardware unless `--ssh` was repeated.
- macOS system-scope LaunchDaemons ran as root, so the server read root's
  config and model cache rather than the ones `setup` wrote. They now run as
  the installing user, with `HOME` set. `setup` keeps an existing plist, so a
  daemon installed by 0.5.0 or earlier has to be removed and set up again;
  `docs/macos.md` has the steps.
- `adopt` records the scope of the unit it finds even when the name already
  matches `SERVICE_NAME`, so a system-scope job under the default name is no
  longer controlled as a user-scope one.
- Running `setup` again fills in a `VLLM_BIN` the first run left empty, once
  a `vllm` can be found, instead of keeping the empty value. A config whose
  `PROVIDER` names another server is left alone.
- The Python beside a symlinked `vllm`, as Homebrew installs it, is found by
  following the link. A Homebrew Cellar path is recorded as the stable `opt`
  path, so `brew upgrade` no longer leaves `VLLM_BIN` pointing at nothing.
- A user-scope service that fails to load over SSH now says why: a
  LaunchAgent needs a GUI login session, and launchd reports only error 125.
  The message points at `SERVICE_SCOPE=system`.
- `status` and `doctor` read a macOS system-scope job's state without `sudo`.
  Going through `sudo` failed without a terminal, so a serving job was
  reported as inactive. Only `start`, `stop`, `restart` and `switch` need it.

## [0.5.0] - 2026-10-30

### Added

- Documentation, served by the binary itself: `vllm-helper serve` now has a
  **Docs** tab with a quickstart, the profile and memory knobs, the Coder
  integration, and a CLI reference generated from the command tree. The same
  Markdown lives in `docs/` and stays readable on GitHub.
- A public docs website: `cmd/vllm-helper-docs` serves the same pages without
  the panel, with each page's Markdown source, `/llms.txt`, `/llms-full.txt`
  and a sitemap, and `Dockerfile.docs` deploys it on Railway. It is a separate
  binary, so `vllm-helper` itself gains no unauthenticated routes.
- Recipes: launch configurations that have been run and measured, rather than
  inferred. An entry pins the model, the image by digest, the exact argv and
  the numbers it produced on named hardware, and `recipes list` / `recipes show`
  report where every setting came from. `recipes launch` starts the containers
  over SSH on the nodes you name — a recipe may span machines — writes a profile
  of the same name, and points Coder at what is now serving, so the picker and
  the server cannot disagree, then watches the load like `switch` does.
  `recipes stop` clears them again.
- `status`, `logs`, `restart` and `stop` follow whatever is actually serving.
  They used to assume the init-system service and would report systemd as
  healthy while a container did the work, or print "Stopped vllm.service" about
  a two-node cluster.
- `recipes install-service` installs a unit that keeps the active recipe
  serving, plus a timer that relaunches it when the endpoint stops answering.
  It stands the native unit down, which cannot serve a container, and holds
  off while a launch is in flight: a model takes minutes to load, and a
  watchdog that reads that silence as an outage restarts the previous profile
  over the top of the new one. A deliberate `stop` or `systemctl stop` is left
  stopped. The web panel shows a recipe's health and log, but its buttons do
  not drive recipes yet; use the CLI.
- Switching between a recipe and a native profile stops the one being left,
  so neither keeps the GPUs and port the other needs.
- Declared deviations. Where an entry differs from the upstream recipe it came
  from, it says so as data — the setting, upstream's value, ours, and why.
  `tools/recipediff` expands the upstream recipe and reports any difference
  that has not been declared, comparing content rather than commit ids so a
  pin that merely trails upstream is not reported as drift.
- More than one machine. `node add` records a machine once, by the URL it
  serves on and the SSH target that drives it; `pool`, `shard` and
  `recipes launch` refer to it by name. `pool serve` puts a router in front of
  replicas serving the same model and keeps a conversation on the node that
  already has its prefix cached; `pool install-service` runs it as a unit.
  `shard start` splits one model across machines with Ray or vLLM's
  multiprocessing executor, for trying a split before there is a recipe for
  it, and `shard install-ray` prepares the nodes. `spark doctor` and
  `spark install-prereqs` cover the build packages a DGX Spark needs.

### Changed

- Coder entries are matched by model rather than by profile name. A renamed
  profile, or a second machine serving the same model, now adopts the existing
  entry instead of adding a second row the picker would offer twice.
- `doctor` warns when the Coder token is within two days of expiring. Coder
  caps token lifetime and an expired token simply stops the picker being
  updated, with no other signal.
- `CODER_MAX_OUTPUT_TOKENS` raises Coder's server-side reply cap for the models
  this machine serves. Unset sends nothing, so whatever is configured in Coder
  stays.

## [0.4.0] - 2026-09-07

### Added

- A web panel, `vllm-helper serve`: what's loaded and whether it's serving,
  memory in use against what this machine can give a model, the saved profiles
  with a switch button, and the server log. It can also search HuggingFace and
  add or remove models, measuring a result against this machine before saving.
  Control plane only — inference goes straight to vLLM. Localhost and a token
  unless `--listen` says otherwise.
- Choosing which quantization to serve, for GGUF repos that ship several:
  `new --quant Q8_0`, a prompt in `search`, a dropdown in the panel. Saved as
  `MODEL=repo:QUANT` with the `--tokenizer` such a model needs.
- `install-gguf` installs the plugin vLLM now needs to read GGUF at all, into
  the interpreter that owns the configured vLLM. Applies from the next switch.
- `upgrade` replaces the binary from a published release, checked against the
  release's checksum. `--check` reports without installing.
- A dev channel: `upgrade --channel dev` follows a build of `main` from every
  commit that passes CI; `--channel stable` returns to tagged releases.
- macOS (Apple Silicon): launchd, memory from `sysctl`, `doctor` checks the
  cmake/ninja/clang toolchain with `brew` hints.
- `stop`, `restart`, `logs`, `inspect`, `edit`, and `set KEY=VALUE`.
- `switch`, `new`, and `restart` watch the boot, report when the model is
  actually serving, and fail fast on a crash loop. `--wait`, `--no-follow`,
  `--timeout`.
- `--json` for `status`, `list`, `search`, and `doctor`.
- `coder-sync prune` clears Coder entries for models this machine can't serve.
  Reports by default, deletes with `--yes`.
- `CODER_ORGANIZATION`, for Coder deployments with more than one.
- `version` prints the commit, which is what tells two dev builds apart.
- `doctor` verifies Coder and HuggingFace credentials against their APIs.

### Changed

- **Long flags need two dashes.** The old parser also accepted `-json`; the new
  one reads that as a bundle of short flags. `logs -n` still works.
- **An argument too many is an error** instead of being dropped, so
  `vllm-helper status runing` fails rather than reporting on something else.
- The KV cache is sized for the model being served instead of taking whatever
  vLLM finds left over. Every profile carried `GPU_MEMORY_UTILIZATION=0.85`, and
  that fraction is what decided the cache: a 1.1 GB model took 101.77 GiB of it.
  New profiles get `KV_CACHE_MEMORY_BYTES`, computed from the model's attention
  shape and `KV_CONTEXT_TARGET` full contexts (four by default), and
  `--gpu-memory-utilization` becomes a ceiling rather than the cache size.
  Existing profiles are untouched. A profile written here names a flag older
  vLLM builds don't have.
- The model budget is measured from the machine rather than fixed at 70% of
  unified memory or 80% of VRAM, both of which were invented — on a 128 GB
  machine the first held back 37 GiB for an OS that measures under 6 GiB. It is
  re-measured every run, so `MODEL_BUDGET_GB` is now an override and `setup`
  writes it commented out. **If you ran `setup` on an earlier version, that
  number is still in your `config.env` and now pins the budget; comment it out.**
  `doctor` says when an override is in force.
- `inspect`, `search` and the panel list every quant in a repo and lead with the
  biggest that fits, rather than reporting only the smallest — a 32B repo was
  being shown as 9.0 GB, which was its 2-bit quant. They also report how much
  context the model can hold on this machine.
- Quants vLLM can't load are marked, not offered: it addresses GGUF by name and
  only for a single file at the repo root, so split-file and subfolder copies
  are listed as unselectable, and a machine without the plugin is told before
  the pull rather than after the restart.
- GGUF builds of MoE models are marked unsupported. The plugin maps fused expert
  weights for OLMoE and MiniMax-M2 only; every other MoE fails at load, after
  the restart has already taken down what was serving.
- Coder sync is now a plugin behind a small interface. Nothing changes for
  users — same verbs, same config, same state file; it keeps the churn of an
  undocumented experimental API in one package.
- Commands are built on [cobra](https://github.com/spf13/cobra): grouped
  `--help`, per-command flags, cobra's wording for unknown ones. Exit codes
  unchanged. `--help` now works on `set`, `edit`, `remove`, and `coder-sync`.
- The boot log banner says that Ctrl+C stops watching and leaves the server
  loading. People were interrupting a first-run download believing they had
  killed it.
- Non-interactive sessions never prompt, tail, or block on `sudo`, which makes
  the CLI usable from scripts and a UI backend.
- `EXTRA_ARGS` is split shell-style, so a quoted value with spaces survives.
- `coder-sync register-all` only backfills what's missing.
- `start` exits cleanly when no model is active, instead of sending
  `Restart=on-failure` into a crash loop with nothing to serve.

### Fixed

- gpt-oss models work. Their cards carry no `vllm serve` snippet, so profiles
  were written with no flags, and served that way the model answers chat but
  returns an empty message for anything involving tools. `new` now adds the
  parsers and fetches the vocab files, where the installed vLLM confirms them.
- Model-card flags are checked against the vLLM installed here before reaching a
  profile. Anything this build won't accept used to be copied verbatim and
  surface as a crash loop on the next switch. Nothing is substituted
  automatically: parsers one character apart are different parsers.
- More of a card's flags are adopted — only five were recognised, so settings
  like `--max-num-seqs` were dropped without a word.
- `--gpu-memory-utilization` is capped where the GPU shares memory with the host
  (GB10, Jetson, Thor). The old guard asked whether an NVIDIA GPU was present,
  which is right for discrete VRAM and wrong for unified, where overshooting can
  wedge the host below the CUDA runtime rather than OOM cleanly. Linux hosts
  with no GPU are clamped to what's free, and no longer charged for a CUDA
  context they never create — a 7 GB CPU-only box was told nothing would run.
- Fit checks were 7.4% pessimistic: HuggingFace reports decimal GB and memory
  was read as GiB, so models that fit were called too big.
- Weights are measured wherever they live. The listing only looked at the repo
  root, so a model keeping weights one level down measured as 0 and read as
  "unknown", and a sharded repo past one page was never counted in full.
- Coder sync follows the model-config collection to
  `/api/v2/organizations/{org}/chats/models`. Against Coder 2.37 every sync
  failed with a 404 that read like a bad URL or token — which is what `doctor`
  said. Both generations stay supported.
- `status` tells a service that is failing to start from one still loading.
  Reporting a crash-looping unit as "still loading" sent people off to wait for
  a server that was never coming up; it now shows the last log line.
- The capability probe had stopped working wherever a vLLM plugin was installed:
  plugin registration on stdout meant the probe's JSON no longer parsed, so flag
  validation silently stopped and an installed GGUF plugin read as missing.
- `inspect` and the panel's model detail ran `vllm --version` before consulting
  the cache, which imports vLLM: 10.1s per lookup on a DGX Spark, now 0.25s.
- Installing the GGUF plugin from the panel no longer holds a request open for
  the whole source build. It runs on the server and the page polls it, so a
  reload rejoins an install in progress.
- `new` clamps `MAX_MODEL_LEN` to the model's `max_position_embeddings` even
  when the card has no snippet — the clamp sat behind an early return taken on
  exactly those cards, so `facebook/opt-125m` got 131072 and vLLM refused.
- `set` and `edit` refuse a `MAX_MODEL_LEN` that isn't a positive number, and
  `set` validates the whole batch before writing anything.
- A bad `MAX_MODEL_LEN` is reported before it reaches Coder, instead of becoming
  a context limit of 0 and an HTTP 400 that names nothing.
- Bare JSON in `EXTRA_ARGS` was mangled by shell-style splitting, turning
  `{"thinking":true}` into `{thinking:true}`, which vLLM rejects.
- Profile values round-trip: unusual leading or trailing whitespace was written
  unquoted and read back empty, and a NUL byte came back as a backslash.
- `adopt` saved a lossy copy of the server it took over — seven flags were
  recognised and the rest dropped, and `--gpu-memory-utilization` was hardcoded
  to `0.85`, so a server tuned to `0.92` came back with less KV cache. It could
  also carry credential-bearing flags into a profile and into `doctor --json`.
- `upgrade --check` no longer claims an update when you're already on that
  channel, and no longer writes `UPDATE_CHANNEL` while reporting.
- `--version` prints the commit, matching `version`.
- Redirecting to `/dev/null` no longer looks like a terminal, so
  `vllm-helper logs > /dev/null` prints and exits instead of following forever.
- `switch` could wait forever: only a `failed` unit ended the wait, so a service
  that went inactive left it polling a health endpoint that never answered.
- `doctor --yes` hung on a `sudo` prompt with no terminal to answer it.
- `status` reports the host's service manager rather than always saying systemd.
- `--` is honored as an end-of-flags terminator.

## [0.3.1] - 2026-08-03

### Fixed

- Chat templates that raise when a system message appears anywhere but first.
  Long-running conversations insert one mid-thread, which trips it reliably, and
  no vLLM flag controls the behavior. `new` now fetches the model's
  `chat_template.jinja`, patches it to drop a misplaced system message instead
  of raising, and points the profile at the patched copy.

## [0.3.0] - 2026-07-30

### Added

- Thinking mode is detected from the model card: the `deepseek_v3` and
  `poolside_v1` reasoning parsers get
  `--default-chat-template-kwargs {"thinking":true}` automatically, which vLLM
  silently no-ops without.
- `doctor` checks for the build packages vLLM's JIT kernel compilation needs.

### Changed

- **Breaking:** the Go binary is the only implementation. The bash version,
  its installer, the service template, and the curated model profiles are gone.
  Users define their own profiles, and `setup` and `adopt` handle installation.

### Fixed

- Env-file quoting for JSON-valued flags, broken in 0.2.0. Values like
  `--default-chat-template-kwargs {"thinking":true}` now round-trip correctly.

## [0.2.0] - 2026-07-30

### Added

- A Go CLI with full parity to the bash implementation. Both read and write the
  same XDG config, profile, and state files, so they were interchangeable during
  the transition.
- `adopt` detects an already-running vLLM server, saves its live command line as
  a profile, and takes over managing it without a restart. It scans host
  processes with container awareness, enumerates Docker and Podman containers,
  and probes localhost endpoints.
- `doctor` reports a hardware summary, an inventory of running servers, and
  warnings when the config has drifted from what's actually running.
- `setup`, a first-run wizard for binary installs: a hardware-aware model budget
  that distinguishes unified memory from discrete VRAM, vllm detection, secrets
  generation, and systemd unit installation in system or user scope.
- Release pipeline via GoReleaser and GitHub Actions, building linux/amd64,
  linux/arm64, and darwin/arm64 on every tag, plus CI covering gofmt, vet,
  cross-compilation, tests, and shellcheck.

## [0.1.0] - 2026-07-30

### Added

- Initial public release. A CLI for running a single-model,
  OpenAI-compatible vLLM server and switching models through saved profiles,
  with HuggingFace search, flag detection from model cards, and optional Coder
  Agents sync.
- An installable layout: config, secrets, state, and data split across XDG
  directories, with nothing written into the checkout, no hardcoded paths or
  users, and an idempotent `install.sh` supporting system- and user-scope
  systemd units.

[Unreleased]: https://github.com/coder/vllm-helper/compare/v0.6.0...HEAD
[0.6.0]: https://github.com/coder/vllm-helper/compare/v0.5.0...v0.6.0
[0.5.0]: https://github.com/coder/vllm-helper/compare/v0.4.0...v0.5.0
[0.4.0]: https://github.com/coder/vllm-helper/compare/v0.3.1...v0.4.0
[0.3.1]: https://github.com/coder/vllm-helper/compare/v0.3.0...v0.3.1
[0.3.0]: https://github.com/coder/vllm-helper/compare/v0.2.0...v0.3.0
[0.2.0]: https://github.com/coder/vllm-helper/compare/v0.1.0...v0.2.0
[0.1.0]: https://github.com/coder/vllm-helper/releases/tag/v0.1.0
