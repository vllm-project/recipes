# Recipe YAML schema

The authoritative reference for a recipe YAML, `models/<hf_org>/<hf_repo>.yaml`,
whichever repository the file lives in (`recipes/` in vllm-project/vllm,
vllm-omni, or this repo). It is versioned with the renderer that reads it:
change it in the same pull request as any code that adds or changes a field.
[CONTRIBUTING.md](CONTRIBUTING.md), [CLAUDE.md](CLAUDE.md) and the
[add-recipe skill](.agents/skills/add-recipe/SKILL.md) link here rather than
repeating it.

Two tools enforce and assist it:

- **Machine-readable schema** — [`/recipe.schema.json`](https://recipes.vllm.ai/recipe.schema.json),
  generated from `taxonomy.yaml` and `strategies/` by `src/lib/recipe-schema.js`. Every build checks
  every recipe against it: unknown or misspelled keys, wrong types, and ids outside the vocabulary are
  errors (the renderer would otherwise ignore them silently). Point your editor at it for completion
  and inline errors — with the YAML language server (VS Code's Red Hat YAML extension), start the file
  with `# yaml-language-server: $schema=https://recipes.vllm.ai/recipe.schema.json`.
- **Starter template** — [`templates/recipe.yaml`](templates/recipe.yaml): the required fields
  plus the common ones (text or multimodal, dense or MoE), with `TODO`s to fill in.

- [Annotated example](#annotated-example) — every field in order, with inline notes.
- [Field reference](#field-reference) — semantics, precedence, and rendering consequences.
- [VRAM formula](#vram-formula)

## Annotated example

Top-level keys, in this order:

```yaml
meta:
  title: "DeepSeek-V3.2"                          # display name
  slug: "deepseek-v3.2"                           # kebab-case; keep consistent with title
  provider: "DeepSeek"                            # human-readable label
  description: "…"                                # one-sentence summary
  date_added: 2026-04-20                          # model's public release date; never change
  date_updated: 2026-04-20                        # latest material recipe change
  tasks:
    - text                                        # one or more of: text, multimodal, omni, embedding
  performance_headline: "…"                       # optional pithy line for cards
  related_recipes: ["deepseek-ai/DeepSeek-V3.1"]  # optional "<org>/<repo>" ids or slugs; the org half is matched case-insensitively
  # Optional — `verified` only for GPUs you've ACTUALLY tested end-to-end;
  # `supported` lists a restricted profile without that claim; `unsupported`
  # marks a confirmed blocker. Missing GPUs are assumed to work silently.
  hardware:
    h200: verified
    mi355x: verified
  supported_variants:                            # optional, exact hardware profile ids only
    h200: [default]                              # only the original FP8 checkpoint
    b200: [default, nvfp4]                       # allow either checkpoint
  default_variant:
    b200: nvfp4                                  # required when several variants are allowed

model:
  model_id: "deepseek-ai/DeepSeek-V3.2"           # MUST match the filename path
  min_vllm_version: "0.18.0"                      # earliest vLLM release that supports this model — always a release number, never "nightly" (that's `nightly_required`); for unreleased support, the release the support PR will ship in
  docker_image: "vllm/vllm-openai:v0.18.0"        # optional — override the Docker image:tag shown in Install → Docker. String form pins NVIDIA only (AMD/TPU still use their brand defaults). For per-brand pins, use the object form:
                                                  #   docker_image:
                                                  #     nvidia: "vllm/vllm-openai:gemma4"
                                                  #     amd:    "vllm/vllm-openai-rocm:gemma4"
                                                  #     tpu:    "vllm/vllm-tpu:gemma4"
                                                  # Missing keys fall back to `:latest` for that brand (vllm/vllm-openai, vllm/vllm-openai-rocm, vllm/vllm-tpu).
  nightly_required: true                          # optional — set when `min_vllm_version` hasn't shipped yet. The Install header shows a "nightly" pill. The default NVIDIA pip command is the one from vLLM's install guide, `uv pip install -U vllm --torch-backend=auto --extra-index-url https://wheels.vllm.ai/nightly` (no `--pre`, which would also pull pre-release dependencies). Nightly wheels are built for CUDA 13.2, so the note asks for a driver that supports it.
  # Optional — control the Install block's pip/Docker tabs. Each key accepts
  # either `false` (hide the tab entirely) or an object with { command?, note? }.
  # Use `note` for a one-liner above the code block; use `command` to fully
  # replace the generated install script (e.g. nightly wheel, pinned version).
  #
  # Tab ORDER follows the YAML key order. Put `docker` before `pip` to make
  # Docker the first tab and the default when the block opens (useful when the
  # recipe is easier via Docker — e.g. a pinned image vs. a multi-step pip).
  install:
    docker:                                       # listed first → Docker is the default tab
      note: "Recommended: the pinned image ships all dependencies"
    pip:
      command: "uv pip install vllm --pre --index-url https://wheels.vllm.ai/nightly"
      note: "nightly wheel required — stable release does not yet support this model"
  architecture: moe                               # dense | moe
  parameter_count: "671B"                         # official total params with B/T suffix (model card / name)
  active_parameters: "37B"                        # same as parameter_count for dense models
  context_length: 163840                          # integer (tokens)
  supports_dcp: true                              # optional — MLA-attention models (DeepSeek, Kimi-K2 family)
  base_args:                                      # flags always needed
    - "--trust-remote-code"
  base_env:                                       # env vars always needed
    VLLM_USE_DEEP_GEMM: "0"                       # MoE kernel selection itself is done via --moe-backend args
  default_frontend: rust                          # optional — python (default) | rust; preselects the Frontend pill
  rust_frontend: unsupported                      # optional — only when Rust is confirmed to fail (e.g. a parser it hasn't registered); explain why in the guide

# Optional JSON POST clients with literal request data. Omit for automatic
# endpoint detection; Omni uses its own task-specific declarations. See JSON POST clients.
# client:
#   endpoint: /v1/rerank
#   request_body:
#     query: "A sample query, including any required instruction/template"
#     documents: ["A sample document, including any required template suffix"]
#   benchmark:
#     backend: vllm-rerank
#     dataset_name: random-rerank
#     args: ["--random-input", "200", "--num-prompts", "100"]

# Optional — extra install steps beyond `uv pip install -U vllm`.
# Rendered as a code block above the vllm serve command.
dependencies:
  - note: "DeepGEMM required for FP8 MoE kernels"
    command: "uv pip install git+https://github.com/deepseek-ai/DeepGEMM.git@v2.1.1.post3 --no-build-isolation"
  - note: "Set VLLM_USE_DEEP_GEMM=0 to skip DeepGEMM (recommended on H20)"
    command: "export VLLM_USE_DEEP_GEMM=0"
    optional: true

features:
  tool_calling:                                   # names are conventions, not required keys
    description: "Enable …"
    args: ["--enable-auto-tool-choice", "--tool-call-parser", "<name>"]
  reasoning:
    description: "…"
    args: ["--reasoning-parser", "<name>"]
  spec_decoding:                                  # USE spec_decoding, NOT mtp — unified key for MTP / Eagle3 / ERNIE-MTP
    description: "…"
    args: ["--speculative-config", '{"method":"mtp","num_speculative_tokens":1}']
  long_context:                                   # RoPE/YaRN context extension — always opt-in (see below)
    description: "…"
    args: ["--hf-overrides", '{"rope_parameters":{"rope_type":"yarn","factor":4.0,"original_max_position_embeddings":32768}}',
           "--max-model-len", "131072"]
    env:                                          # optional — env set only while the feature is on
      VLLM_ALLOW_LONG_MAX_MODEL_LEN: "1"          # needed when the window exceeds max_position_embeddings

opt_in_features:                                  # features that default OFF (users tick them on)
  - spec_decoding                                 # spec decoding is opt-in unless docs insist
  - long_context                                  # always opt-in: static YaRN costs short-prompt quality

variants:
  default:                                        # ALWAYS include a `default` variant
    precision: fp8                                # bf16|fp8|nvfp4|fp4|int4|int8|awq|gptq|mxfp4
    vram_minimum_gb: 805                          # weights GB × 1.2 (see formula below)
    description: "…"
  nvfp4:                                          # optional additional variants
    model_id: "nvidia/*-NVFP4"                    # only if the quantized checkpoint is a different HF repo
    # hub: modelscope                             # optional download source; see field reference
    precision: nvfp4
    vram_minimum_gb: 403
    extra_args: ["--kv-cache-dtype", "fp8", "--moe-backend", "flashinfer_cutlass"]

# A variant's hub selects its download source and checkpoint link.
# ModelScope uses a process-wide vLLM setting, including for external drafts.

compatible_strategies:                            # subset of the 8 strategy ids in strategies/*.yaml
  - single_node_tp                                # always include as baseline
  - single_node_tep                               # for MoE
  - single_node_dep                               # for MoE
  - multi_node_tp
  - multi_node_tp_pp                              # TP within node + PP across — vLLM's recommended multi-node default
  - multi_node_dep                                # for MoE
  - multi_node_tep                                # for MoE
  - pd_cluster                                    # only if the recipe documents PD

# Optional — per-recipe status of the KV Offload options. Options with
# `requires_opt_in` in taxonomy.yaml (Offloading tiers, IAXL, UMBP) render only
# when listed `verified`; `unsupported` hides any option.
kv_offload_support:
  offloading_cpu: verified
  iaxl: verified

# Optional per-hardware tweaks. Keys: a family key — `arch:<compute_arch>` >
# generation (`hopper`, `blackwell`, `rubin`, `amd`, …) > lowercase brand
# (`nvidia`, …) > `default`, the most specific present wins — and/or an exact
# GPU id, which adds to the family entry on that GPU only.
hardware_overrides:
  blackwell:
    extra_args: []
    extra_env: {}
  amd:
    extra_args: []
    extra_env:
      VLLM_ROCM_USE_AITER: "1"
  rtx_4090:
    extra_args: ["--max-model-len", "8192"]       # this GPU only, after the `ada`/`nvidia` entry

# A variant's `hardware_overrides.<exact_gpu_id>` block may also declare that an
# install path does not exist on that GPU. Use it only when the pinned image
# carries kernels that are not in vLLM main, so the flags this hardware
# generates would abort on an official wheel — not merely because Docker is the
# easier route. The pip tab disappears on that GPU alone; every other hardware
# keeps it.
#
#   variants:
#     default:
#       hardware_overrides:
#         dgx_spark_gb10:
#           docker_image: "eugr/spark-vllm-b12x:latest"
#           install:
#             pip: false

# Optional per-strategy tweaks. Rare. PD recipes use this to shape each pool.
#
# For `pd_cluster`, each role (prefill / decode) accepts:
#   nodes        — how many dedicated nodes the pool uses (default 1)
#   parallelism  — "tp" | "tep" (tensor + expert parallel) | "dep" (data + expert parallel)
#                  default "tp", or "dep" when dp > 1
#   dp           — number of DP replicas in the service instance (dp > 1 requires DEP)
#   tp           — tensor parallel width per replica. With explicit dp, automatic TP is
#                  pool_devices / (dp × pp × pcp). With dp omitted, DEP defaults to TP1
#                  and automatic TP/TEP width is pool_devices / (pp × pcp). TP/TEP roles
#                  can set their engine width through a role preset or structured PCP.
#   pp           — pipeline stages per replica (default 1). DEP requires pp=1 when dp is omitted.
#   pcp          — Prefill context parallel width (default 1) for native NIXL or Ascend Mooncake PD
#   data_parallel_lb — "internal" or "external" for explicit DP or inferred Ascend DEP
#   Each field above also accepts a hardware-keyed map
#   (e.g. { default: tp, gb300: dep } for parallelism).
#   vllm_args    — extra flags appended to this role's `vllm serve`
#   env          — extra env vars for this role
#   remove_env   — names of inherited env vars to omit for this role
#   parallel_flag — (rare) override the auto-selected flag for parallelism=tp
#
# The Nodes row in the UI exposes `nodes` as per-pool inputs; the values here
# set the defaults. Kimi-K2.5 on GB200 illustrates the DEP-PD pattern:
strategy_overrides:
  pd_cluster:
    prefill:
      nodes: 1
      parallelism: dep
      tp: 1                                     # DP = nodes × gpus_per_node / tp = 4
      env: {}
    decode:
      nodes: 4
      parallelism: dep
      tp: 1                                     # DP = 16 on 4x GB200
      vllm_args: ["--compilation-config", '{"cudagraph_mode":"FULL_DECODE_ONLY"}']
      env: {}
  # Default TP-per-role PD (simpler pattern, one engine per pool):
  # pd_cluster:
  #   prefill: { nodes: 1, parallelism: tp }   # TP = gpus_per_node
  #   decode:  { nodes: 1, parallelism: tp }
  #
  # Cap TP below the node's gpu_count for small models that fit on fewer GPUs
  # (Gemma 4 runs on 1 GPU even on an 8-GPU node):
  # single_node_tp:
  #   tp: 1                                    # clamped to [1, gpu_count];
  #                                            # UI shows "using N of M GPUs"
  #                                            # under the Hardware pill when
  #                                            # effective TP < gpu_count.
  # multi_node_tp:
  #   tp: 8                                    # total TP width across the selected nodes

# Optional — tuned presets: named configurations qualified on one GPU (and
# optionally one strategy and some variants), e.g. a benchmark lane. Each is a
# delta on the baseline command; the builder's Preset row offers it next to
# Baseline, and its points (if any) in a row below: "Concurrency" when every
# point sets `concurrency`, else "Point".
presets:
  gb200_agentx_pd:
    label: "AgentX 1P1D"
    hardware: gb200                               # exact GPU id (required)
    strategy: pd_cluster                          # optional; absent = every strategy
    variants: [default]                           # optional, defaults to all variants allowed on this hardware
    workload: "Agentic (InferenceX AgentX)"       # optional free-text tag
    default: true                                 # applied unless the user picks Baseline; omit = opt-in
    description: "…"
    source: { label: "InferenceX #4322", href: "https://github.com/SemiAnalysisAI/InferenceX/pull/4322", key: "<lane config key>", revision: b7eee97 }
    image:                                        # or a plain string (the vLLM image)
      vllm: "vllm/vllm-openai:nightly-e68efc68…"  # pins this GPU's docker command
      dynamo: "ffbbaaa6…"                         # shown with the preset; also pip: [...], model_revision
    select:                                       # builder choices the preset implies
      pd_router: dynamo                           # vllm | dynamo | smg | ascend (pd_cluster only)
      pd_connector: moriio                        # nixl | mooncake | mooncake_ascend | moriio: KV transfer
      frontend: rust
      features: { tool_calling: false, spec_decoding: false }   # true/false, or a mode key
      dcp: 16
      kv_offload: simple                          # a taxonomy kv_offload id or kv_store id; off/false
    args: ["--decode-context-parallel-size", "16"]   # every node / both PD roles
    env: { NCCL_NET_PLUGIN: "none" }
    remove_env: [NCCL_DEBUG]
    remove_args: ["--block-size"]                 # drop an inherited flag (and its value)
    json_args:                                    # edit keys inside a JSON-valued flag; null deletes
      --speculative-config: { num_speculative_tokens: 4 }
    roles:                                        # pd_cluster only
      decode: { nodes: 4, parallelism: tp, args: ["--max-num-batched-tokens", "1024"] }
    points:                                       # optional named operating points
      c16:
        label: "16"                               # the bare concurrency; extras in parentheses: "16 (TP4)"
        concurrency: 16                           # informational; on every point, the row reads Concurrency
        default: true                             # else the first point
        roles: { decode: { args: ["--max-num-seqs", "32"] } }
      c32:
        label: "32"
        concurrency: 32
        roles: { decode: { args: ["--max-num-seqs", "64"] } }
    runbook: |                                    # prose only: evidence, reproduction, limits
      Services, frontend, per-concurrency tuning the builder can't express…
  gb300_tp4_pcp2:
    label: "TP4 × PCP2"
    hardware: gb300
    strategy: multi_node_tp
    tp: 4                                         # total tensor-parallel width across both nodes
    pcp: 2                                        # prefill context-parallel width
    select:
      nodes: 2                                    # two four-GPU GB300 trays for TP4 × PCP2

# Optional — configuration-scoped notes and known issues. Rendered below the
# builder and filtered by its selection: `when` keys AND together, values OR
# together (hardware: exact id / generation / brand / arch:<isa>; strategies;
# variants; features = while one of them is on).
notes:                                            # under the command; `when` required
  - title: "MNNVL environments"
    when: { hardware: [gb200, gb300] }
    body: |
      Add `NCCL_MNNVL_ENABLE=1`, `NCCL_CUMEM_ENABLE=1` and `NCCL_NVLS_ENABLE=1`.
troubleshooting:                                  # Troubleshooting tab; matching entries first
  - title: "DeepGEMM warmup too slow"
    when: { hardware: [nvidia] }                  # optional; absent = always relevant
    body: |
      Set `VLLM_USE_DEEP_GEMM=0` to skip the long warmup.

# Markdown guide. Rendered on the recipe page under the command builder.
# Covers Overview, Prerequisites, Client usage, References — not launch
# commands (the builder renders those) and not configuration-specific notes
# or known issues (use `notes` / `troubleshooting`).
guide: |
  ## Overview
  ...

  ## Prerequisites
  - **Hardware**: 8x H200
  - **vLLM**: >= 0.18.0

  ## Client Usage
  ```python
  client.chat.completions.create(model="deepseek-ai/DeepSeek-V3.2", messages=[...],
      extra_body={"chat_template_kwargs": {"thinking": True}})
  ```

  ## References
  - [Model card](https://huggingface.co/deepseek-ai/DeepSeek-V3.2)
```

### Multiple speculative-decoding methods

Keep the flat `features.spec_decoding.args` form when a recipe has one method.
When the same served checkpoint can use multiple mutually exclusive methods,
replace `args` with a `modes` map:

```yaml
features:
  spec_decoding:
    description: "Speculative decoding — pick a drafting method."
    default_mode: mtp
    modes:
      mtp:
        label: "MTP"
        description: "Native multi-token prediction head."
        args: ["--speculative-config", '{"method":"mtp","num_speculative_tokens":2}']
      eagle3:
        label: "EAGLE3"
        description: "Community-trained external draft model."
        args: ["--speculative-config", '{"method":"eagle3","model":"community/model-eagle3","num_speculative_tokens":5}']

opt_in_features: [spec_decoding]
```

`default_mode` is the recommended selection when the feature is enabled. A
mode can use `variants: [default, fp8]` to limit it to particular served
checkpoints and `hardware: { hopper: unsupported }` to disable it on a GPU
family. Per-mode `hardware_overrides.<generation>.args` can replace its config
for one hardware generation.

The served checkpoint and speculative method are separate axes: only a
variant's `model_id` changes `vllm serve <checkpoint>`; a mode contributes only
the speculative arguments. If a draft is baked into a separately served
checkpoint, model it as a variant and couple its recommended method with
`default_modes`:

```yaml
variants:
  fused_eagle3:
    model_id: "community/model-with-eagle3"
    label: "EAGLE3"
    precision: fp8
    vram_minimum_gb: 128
    default_modes:
      spec_decoding: eagle3
```

Declaring `default_modes` also enables that feature by default for the variant,
even when it appears in `opt_in_features`. The build validator rejects mixed
`args` + `modes`, unknown mode/variant references, and variants with no usable
mode.

### Long-context extension (`long_context`)

Add this feature only when the **model card documents a specific extension
config** — never invent a YaRN factor. Keep it in `opt_in_features`: every card
that ships one says the same thing, that static YaRN applies a constant scaling
factor and therefore costs quality on short prompts, and the wider window also
inflates the KV budget.

Two things to get right when translating a model card:

1. **Use `--hf-overrides`, not `--rope-scaling`.** Most cards still print
   `--rope-scaling '{...}'`, but that flag was removed from vLLM's `ModelConfig`
   by 0.26 — a recipe emitting it breaks on any current wheel, even when the
   recipe's `min_vllm_version` floor is old enough that the flag once existed.
2. **Use the `rope_parameters` key.** Transformers v5 renamed the config field
   `rope_scaling` → `rope_parameters`, and vLLM 0.29 reads
   `hf_config.rope_parameters`. On a VL/omni checkpoint the block nests under
   `text_config` — a top-level override silently misses the decoder's config.

So a card's `--rope-scaling '{"rope_type":"yarn","factor":4.0,"original_max_position_embeddings":32768}'`
becomes:

```yaml
  long_context:
    description: "YaRN RoPE scaling to the card's validated 131,072-token context. …"
    args:
      - "--hf-overrides"
      - '{"rope_parameters":{"rope_type":"yarn","factor":4.0,"original_max_position_embeddings":32768}}'
      - "--max-model-len"
      - "131072"
```

Add `env: { VLLM_ALLOW_LONG_MAX_MODEL_LEN: "1" }` whenever the target window
exceeds the checkpoint's `max_position_embeddings` (cards show it in the launch
line when it's needed). Features emit last and arg dedupe is last-wins, so both
flags cleanly shadow a `--max-model-len` already present in `base_args` — don't
edit `base_args` to make room.

Some cards describe an extension path that is **not** a flag toggle: a local
`config.json` swap, a removed engine (`VLLM_USE_V1=0`), or instructions given
only for another serving framework. Leave those out of the feature and describe
them in the `guide` instead.

Unreleased, source-only support: put the complete clone/checkout/build
sequence in `model.install.pip.command` and set `model.install.docker: false`.

### Recipes an overlay source owns

An overlay source (vllm-ascend) may own a whole recipe for a model vLLM has
none for yet, covering only its own hardware. The assembler then gives each
variant that serves the page's own checkpoint (no `model_id` of its own, or
the page's) a `<variant>_generic` sibling for NVIDIA and AMD, listed first,
labeled with its precision and described as derived and unverified. The
Variant row shows one pill per checkpoint, the sibling on NVIDIA and AMD and
the original on the platform's hardware, and it reads the same on both: the
precision, and the sibling's description, which says what each hardware runs.
The original's own `label` and `description` (e.g. `BF16 (Ascend)`) show only
in its JSON. Write such a
recipe so that what reaches other hardware is right there:

- **Carries over:** `model.base_args`, the variant's `base_args`, `extra_args`
  and `tp`, features and their parsers. Keep them hardware-agnostic: platform
  flags belong in `hardware_overrides.<npu id>`.
- **Stays on the platform:** `model.base_env` and the variant's `extra_env`,
  `model.install`, `model.docker_image`, `hub`, `hardware_overrides`, presets,
  and unbranded `dependencies` (they gain the source's brand). Multi-node and
  PD strategies stay platform-only.
- **Label and description:** a variant that gets a sibling shows only its
  precision and the sibling's description on the page, so its own `label` and
  `description` don't reach the reader. Put nothing there that distinguishes
  the checkpoint or the configuration (an MTP draft, a context limit): model
  a different checkpoint as its own variant with its `model_id`, and anything
  hardware-specific in `hardware_overrides`, `notes` or the guide. Variants
  without a sibling keep their `label` and `description`.
- **No sibling** for a variant serving another checkpoint (an Ascend W8A8
  repo), or whose args name an absolute path, such as a chat template inside
  the platform's image.
- **No siblings at all** with `meta.generic_variants: false`. Set it when the
  model doesn't run on stock vLLM elsewhere, e.g. an architecture or kernel only
  the platform plugin implements: the page then keeps the "not covered" note
  instead of offering a command that can't work. It has no effect on a recipe
  a core source owns.

Each build renders every platform profile, variant and preset before and after
adding the siblings. If anything differs, the recipe keeps only its platform
variants and the build warns. When vllm adds the model itself, vllm's recipe
wins (`defers_to`) and the siblings go with the copy.

### Removing inherited environment variables

Use `remove_env` to omit named variables from the generated shell exports,
Docker `-e` arguments and JSON `env` map. For example, an overlay can drop an
inherited layout setting for one checkpoint on Ascend 910B.

```yaml
variants:
  ascend_w4a8_mtp:
    hardware_overrides:
      ascend_910b:
        remove_env: [VLLM_SSM_CONV_STATE_LAYOUT]
```

Names are case-sensitive. Missing names and empty lists have no effect.
Within a layer, removal wins over assignment.

Under `hardware_overrides`, use `remove_env` only on an exact hardware ID
whose brand in `taxonomy.yaml` is `Huawei`, such as `ascend_910b` or
`ascend_910c`. Family keys (`huawei`, `npu`, `arch:…` and `default`) cannot
remove variables. The exact entry adds to the selected family settings,
preserving unrelated flags and variables.

Outside hardware overrides, variants, strategy overrides, PD roles, presets,
points and independent PD instances can use `remove_env` on any hardware.
Features and modes do not support it, including in their hardware overrides.

In a variant's exact hardware entry, `extra_env` is applied early, but
`remove_env` runs after generic strategy, PD role and family settings.
For example, if no other layer sets `LAYOUT`:

- A variant's `extra_env: { LAYOUT: x }` on `ascend_910b` yields `DS` when
  `strategy_overrides.pd_cluster.prefill.env` sets `LAYOUT: DS`. Replacing
  that variant assignment with `remove_env: [LAYOUT]` omits the variable.
- If the variant still sets `LAYOUT: x`, a generic strategy's
  `remove_env: [LAYOUT]` leaves the exact hardware value `x` in place.
  A later exact strategy or role assignment can restore a removed variable.

The frontend and any explicit model hub apply their settings later. The
Ascend router and SMG gRPC set `VLLM_USE_RUST_FRONTEND=0`. Shared-node PD
and roles with explicit `devices` derive their visibility mask from those IDs.

## Field reference

Top-level keys, in this order:

- `meta` — title, slug, provider, description, date_added, date_updated, difficulty (deprecated — nothing reads it; omit it in new recipes), tasks[], performance_headline, related_recipes[] — `related_recipes` takes either an HF id (`"<org>/<repo>"`) or a legacy `slug`; the id is matched case-insensitively, because the HuggingFace org is always lowercase while the directory that derives `hf_id` keeps the author's casing (`models/Google/…` → `Google/gemma-4-31B-it`). The build reports an entry that resolves to neither, since a link the page can't resolve renders as nothing at all; it warns rather than fails because a partial tree (a single-recipe fixture) or a recipe that lives in another source repo can leave a link dangling through no fault of this file's author. Optional `default_hardware`, optional `default_variant`, optional `hardware: { gpu_id: verified | unsupported }`. `default_variant` is a map in the variant-`tp` keyspace (exact GPU id > generation > brand > `default`), e.g. `{ amd: mxfp4 }`: when the active variant can't run on the selected hardware, `pickFittingVariant` switches to this variant if it runs there, instead of the largest-footprint fit. For a hardware-only page link or parent JSON API hardware rendering, a compatible author recommendation also takes precedence when the default variant can run there. Without a recommendation, these entry points retain a runnable default; when it cannot run, they prefer an exact hardware match before compatibility fallback. A compatible explicit UI selection is retained on hardware switches. Promoted checkpoint API endpoints retain their own checkpoint identity. A value naming no variant is a build error: the lookup misses silently and the reader gets the largest-footprint fit instead, which is the choice the key exists to override. `meta.platforms` is checked the same way against `platforms.yaml` — an unknown id there renders no Deploy option at all. Overlay sources may add `meta.default_variant` entries for hardware keys granted by their scope, e.g. `{ ascend_910c: ascend_int8 }` (or `npu` / `huawei` for a Huawei scope), referencing a variant in the merged recipe. These entries are add-only: an identical existing value is allowed, but a conflicting value, the global `default` key, or hardware outside the scope is rejected. `split-overlay.mjs` moves the scoped defaults into the overlay with its variants. `date_added` is the model's public release date (the day its weights or announcement went public, not the Hugging Face repo's `createdAt`, which can predate launch while the repo is private), set once and never changed; it drives the homepage's "Latest recipes" ranking; `date_updated` records the latest material recipe change. Hardware states: `verified` = tested end-to-end (green ✓ badge); `unsupported` = not yet runnable on this hardware today — compat gap / missing kernel / upstream blocker that could lift later (pill rendered but disabled + struck through, tooltip says "Not yet supported"); `supported` = declared without a verified claim — only needed for a `restricted` profile (DGX Spark/Station, RTX Pro, TPU, Xeon), which appears in the picker only when listed here; absent = silent default, assumed to work. Any other value is a schema error. Don't use `unsupported` for "untested" — only when you've confirmed it currently fails. `default_hardware` is a single GPU profile id (`b300`, `dgx_spark_gb10`, …) — the hardware the page and the JSON API open on. **Precedence: URL `?hardware=` > the user's stored global preference (set only by an explicit pill click) > `default_hardware` > the `pickDefaultHardware` heuristic (B200 for Blackwell-constrained variants, else H200).** A returning visitor's own GPUs therefore still win — this key only replaces the model-blind heuristic. It's validated and fail-open: an id that's unknown to the taxonomy, precision-incompatible with the resolved variant, marked `unsupported`, or a `restricted` profile the recipe doesn't declare in `meta.hardware` falls through silently to the heuristic. **Authoring rule: set it to the hardware the guide's numbers, the `performance_headline` and the `verified` badge were taken on — not to the biggest GPU.** Landing on a `verified` profile is what makes the command block's green "Verified on <hw>" badge the built-in explanation for the choice, so no extra banner is needed; pointing it at an unverified GPU loses that badge and is worse than leaving the key absent. Most important for the JSON API, which has no URL or localStorage — `default_hardware` is the only way an author steers `recommended_command` (everything else stays addressable under `by_hardware`), optional `default_hardware`, optional `default_variant`, optional [`supported_variants`](#choosing-variants-by-hardware), optional `hardware: { gpu_id: verified | unsupported }`. `default_variant` is a map in the variant-`tp` keyspace (exact GPU id > generation > brand > `default`), e.g. `{ amd: mxfp4 }`: when the active variant can't run on the selected hardware, `pickFittingVariant` switches to this variant if it runs there, instead of the largest-footprint fit. For a hardware-only page link or parent JSON API hardware rendering, a compatible author recommendation also takes precedence when the default variant can run there. Without a recommendation, these entry points retain a runnable default; when it cannot run, they prefer an exact hardware match before compatibility fallback. A compatible explicit UI selection is retained on hardware switches. Promoted checkpoint API endpoints retain their own checkpoint identity. A value naming no variant is a build error: the lookup misses silently and the reader gets the largest-footprint fit instead, which is the choice the key exists to override. `meta.platforms` is checked the same way against `platforms.yaml` — an unknown id there renders no Deploy option at all. Overlay sources may add `meta.default_variant` entries for hardware keys granted by their scope, e.g. `{ ascend_910c: ascend_int8 }` (or `npu` / `huawei` for a Huawei scope), referencing a variant in the merged recipe. These entries are add-only: an identical existing value is allowed, but a conflicting value, the global `default` key, or hardware outside the scope is rejected. `split-overlay.mjs` moves the scoped defaults into the overlay with its variants. `date_added` is the model's public release date (the day its weights or announcement went public, not the Hugging Face repo's `createdAt`, which can predate launch while the repo is private), set once and never changed; it drives the homepage's "Latest recipes" ranking; `date_updated` records the latest material recipe change. Hardware states: `verified` = tested end-to-end (green ✓ badge); `unsupported` = not yet runnable on this hardware today — compat gap / missing kernel / upstream blocker that could lift later (pill rendered but disabled + struck through, tooltip says "Not yet supported"); `supported` = declared without a verified claim — only needed for a `restricted` profile (DGX Spark/Station, RTX Pro, TPU, Xeon), which appears in the picker only when listed here; absent = silent default, assumed to work. Any other value is a schema error. Don't use `unsupported` for "untested" — only when you've confirmed it currently fails. `default_hardware` is a single GPU profile id (`b300`, `dgx_spark_gb10`, …) — the hardware the page and the JSON API open on. **Precedence: URL `?hardware=` > the user's stored global preference (set only by an explicit pill click) > `default_hardware` > the `pickDefaultHardware` heuristic (B200 for Blackwell-constrained variants, else H200).** A returning visitor's own GPUs therefore still win — this key only replaces the model-blind heuristic. It's validated and fail-open: an id that's unknown to the taxonomy, precision-incompatible with the resolved variant, marked `unsupported`, or a `restricted` profile the recipe doesn't declare in `meta.hardware` falls through silently to the heuristic. **Authoring rule: set it to the hardware the guide's numbers, the `performance_headline` and the `verified` badge were taken on — not to the biggest GPU.** Landing on a `verified` profile is what makes the command block's green "Verified on <hw>" badge the built-in explanation for the choice, so no extra banner is needed; pointing it at an unverified GPU loses that badge and is worse than leaving the key absent. Most important for the JSON API, which has no URL or localStorage — `default_hardware` is the only way an author steers `recommended_command` (everything else stays addressable under `by_hardware`).
- `model` — `model_id`, `min_vllm_version` (a release number such as `"0.34.0"` — the renderer compares it numerically, so a word like `"nightly"` reads as version 0; unreleased support is the upcoming release plus `nightly_required: true`, and the flag comes off when that release ships), `architecture` (`dense` or `moe`), `parameter_count` (the official figure from the model card or name, e.g. `"4B"`; when the checkpoint holds much more, such as embedding tables or an MTP module, say so in `meta.description`), `active_parameters`, `context_length`, `base_args[]`, `base_env{}`, optional `default_frontend: python | rust` (defaults to Python), optional `rust_frontend: unsupported`. Frontends are defined once in `taxonomy.yaml → frontends` (`{ label, env? }`, pill order = key order); synthesis merges the selected frontend's `env` into every rendering — Rust's is `VLLM_USE_RUST_FRONTEND: "1"`, Python sets nothing. Keep that variable in the taxonomy entry, never in `base_env`; use `default_frontend` to express recipe defaults. Set `default_frontend: rust` for recipes that recommend it. The selector is saved per recipe and in `?frontend=python|rust`; the JSON API uses the same recipe default. `rust_frontend: unsupported` (the general form is `<frontend_id>_frontend`; Python is the baseline and can't be opted out) disables the Rust pill with a tooltip, and `resolveFrontend` falls back to Python for every path — URL, saved state, JSON API — so no rendering ever carries the Rust env for that recipe. Same rule as `meta.hardware: unsupported`: only when Rust is confirmed to fail today (typically a `--tool-call-parser`/`--reasoning-parser` the Rust frontend hasn't registered, which aborts startup), not for "untested"; put the reason in the guide, and remove the key once a vLLM release fixes it. The build rejects unknown frontend ids, any value other than `unsupported`, and `default_frontend` naming an unsupported frontend.
  - `base_env` and other recipe environment maps can pass through a host variable by referring to its own key, for example `NCCL_IB_HCA: "$NCCL_IB_HCA"`.
    Docker commands use `-e NCCL_IB_HCA` and bare commands use `export NCCL_IB_HCA`. An unset variable stays unset in the child process.
    References to a different variable retain normal shell expansion.
    For a JSON object or array, use a YAML string such as `ASCEND_LOCAL_COMM_RES: '{"version":"1.3"}'`. The renderer quotes the JSON for shell commands and keeps the original string in the API's env map and Docker argv.
- `client` (optional) — `{ endpoint, request_body, benchmark: { backend, dataset_name, args? } }`: JSON POST verification and serving benchmark clients for non-Omni endpoints. The selected variant supplies the model and the deployment supplies the target. See [JSON POST clients](#json-post-clients) for reserved arguments, request formatting, public output and browser-local endpoint behavior.
- `dependencies` (optional) — list of `{ command, note?, optional?, brand?, install_modes? }`. Rendered as the "extra install" block above `vllm serve`. Use this for DeepGEMM pins, `vllm[audio]`, pinned transformers commits, vllm-omni source installs, etc. `optional: true` dims the entry and excludes it from the block's "Copy all" button (the user must copy it explicitly). `brand: NVIDIA | AMD | Intel` (or array) hides the entry when the current hardware pill is a different brand — use for CUDA-only kernels (xformers, DeepGEMM) or ROCm-only wheels. Omit `brand` for platform-agnostic deps (diffusers from source, transformers commits, etc.). `install_modes` gates the entry by Install tab, and **absent means `[pip]`** — the block is pip-scoped by default because the Docker image already bundles the pip installs, so repeating them beside `docker run` is noise. `install_modes: [pip, docker]` opts an entry into both tabs; reserve it for **host-side prerequisites Docker cannot satisfy**, i.e. a gated checkpoint `hf download` must place on disk before `buildDockerRun` can bind-mount it (MiniMax-H3). A pip install never wants this. Keep the runnable fetch step here rather than as a `#` comment on the command — the block's "Copy all" yields executable lines, a comment does not.
- `features` — map of `{feature_key: { description, args[], env?, label? }}`. Naming convention: `tool_calling`, `reasoning`, `spec_decoding` (the unified key for MTP / Eagle3 / ERNIE-MTP — **don't use `mtp`**, it was renamed across all recipes), `long_context` (RoPE/YaRN context extension — see below). Each feature is a boolean toggle by default. Optional `label` overrides the pill text (default: title-cased key).
  - **`env{}`** — env vars set only while the feature is on. Emitted from `buildEnv` as the mirror of the feature `args` block in `buildArgs` (step 7): applied after every override layer so an enabled feature wins, and gated identically (strategy allowlist, Mooncake-companion skip, active mode) so a feature's env and args can never disagree about whether it's on. A `modes` entry may carry `env` too, and `hardware_overrides.<key>.env` REPLACES it the same way `args` does. Use it for features whose documented launch line is env + flags rather than flags alone — `long_context` needs `VLLM_ALLOW_LONG_MAX_MODEL_LEN: "1"` wherever the target window exceeds the checkpoint's `max_position_embeddings`. Propagates to every rendering: single-node, head + each worker on multi-node (one env map per deployment), both PD roles, and the Docker `-e` flags.
  - **`long_context`** — the context-extension toggle, ALWAYS in `opt_in_features`: static YaRN holds its scaling factor constant regardless of input length, so leaving it on costs short-prompt quality, and the longer window inflates the KV budget. Args are `--hf-overrides '<rope json>'` + `--max-model-len <extended>`; because features emit last and `dedupeArgs` is last-wins, both cleanly shadow a `--max-model-len` already in `base_args`. **Use `--hf-overrides`, never `--rope-scaling`** — the latter is what most model cards still print, but it was removed from vLLM's `ModelConfig` by 0.26, and transformers v5 renamed the config field `rope_scaling` → `rope_parameters` (vLLM 0.29 reads `hf_config.rope_parameters`). So a card's `--rope-scaling '{...}'` translates to `--hf-overrides '{"rope_parameters":{...}}'`, and on a VL/omni checkpoint the block nests under `text_config` (a top-level override silently misses the decoder's config). Only add this feature where the model card documents a specific extension config — don't invent a factor.
  - **Single-select sub-modes** — when one feature has several *mutually exclusive* methods (e.g. a model offering more than one speculative method: MTP / DSpark / DFlash), replace the feature's flat `args[]` with a `modes` map and it renders as a "pick one" segmented row under the feature toggle instead of a boolean. **A mode contributes only `args` (the `--speculative-config`) — the method, never the served checkpoint.** Shape: `{ description, default_mode?, modes: { <mode_key>: { label?, description?, args[], variants?, hardware_overrides?, hardware? } } }`. Only the selected mode's `args` are emitted, so exactly one `--speculative-config` is ever produced — no dedupe conflict between sibling methods, and no `disables_features` gymnastics. `default_mode` picks the initial mode (else the first key). A mode may restrict itself to specific checkpoints with `variants: [<variant_key>, …]` — e.g. the dspark method only exists on the fused DSpark checkpoint, so FP8/NVFP4 offer MTP only (a mode with no `variants` is available everywhere). **The row renders only when ≥2 modes are available for the current variant** — a single available method is left to the boolean feature toggle (no redundant one-pill row, no disabled cross-axis buttons). The effective mode is resolved by `resolveModeKey` (variant + hardware availability, then user pick → `variant.default_modes` → `feature.default_mode` → first available). Keep the boolean `args[]` form for recipes that ship a single method — the two forms coexist and single-method recipes need no change. Selected mode syncs to the URL as `?fmode=spec_decoding:dflash` (default omitted). Synthesis + UI helpers: `defaultModeFor`/`isModeSupported` in `command-synthesis.js`.
    - **Method vs. checkpoint — the two axes stay separate.** The **served checkpoint** (`vllm serve <X>`) is always owned by the **Variant** row (`variant.model_id`); a **mode** only picks the `--speculative-config` method. So: a method that adds an *externally-trained* draft (a separate speculator repo named **inside** the config `model`, e.g. GLM's `RedHatAI/GLM-5.2-speculator.dspark-preview`) is a pure **mode** — `<X>` is unchanged. A method that ships as a *fused checkpoint you serve instead* (the draft is baked in, `--speculative-config` carries **no** `model`, e.g. official `deepseek-ai/DeepSeek-V4-Pro-DSpark`) is a **variant** (its `model_id`) **plus** a mode for the config. Couple them with **`variant.default_modes: { <feature>: <mode> }`** (see `variants` below): selecting the DSpark variant flips `spec_decoding` to the dspark method by default, while the checkpoint still runs MTP if the user switches the mode back. Don't put `--speculative-config` in a variant's `extra_args` (last-wins dedupe would let the boolean/mode feature shadow it) — keep it in the mode.
    - **Per-mode hardware gating** — a mode may carry `hardware_overrides.<gen>.args` (per-generation arg swap, same semantics as feature-level) and a tri-state `hardware: { <gen_or_gpu_id>: unsupported }` to gate a mode to specific GPUs (e.g. a DFlash draft that only ships for Blackwell → `hardware: { hopper: unsupported }`); the pill is struck-through on incompatible hardware and the selection auto-falls-back to the first supported mode.
  - **Per-hardware gating** — a feature may declare `hardware: { <hw_key>: unsupported }` when its path doesn't exist on that hardware (a CUDA-only decode path on TPU). The keyspace is the same as a mode's `hardware`: most specific wins, exact GPU id > `arch:<compute_arch>` > generation > lowercase brand > `default`, so `{ blackwell: unsupported, b300: supported }` leaves B300 on. The pill renders struck through and the toggle state is kept for when the reader returns; synthesis skips the feature's args, env and companion, and `notes` / `troubleshooting` `when.features` treat it as off.
  - **Per-strategy gating** — a feature may declare `strategies: [<strategy_id>, …]` (allowlist; absent = every strategy). Gate a feature when its args collide with a strategy's own flags or its setup doesn't generalize (e.g. a `--kv-transfer-config` that would clobber pd_cluster's NixlConnector — features emit last, so last-wins dedupe would win). On excluded strategies the pill renders disabled ("Not available with this strategy"); the toggle state is preserved and synthesis independently skips the feature's args and companion. Helper: `isFeatureAllowedForStrategy` in `command-synthesis.js`. NB: KV offloading itself is NOT a per-recipe feature in this repo — it lives on the universal KV Offload row (taxonomy `kv_offload` + `kv_store/`), which reuses the same gating idea via `isKvOffloadAllowedForStrategy`.
  - **KV connector** — a feature may declare `kv_connector` (one connector's config, as in a `MultiConnector` child) instead of `args`, for a connector the model needs beside any other: HiSparse, which keeps a sparse-attention model's main KV cache in host memory. Synthesis adds it to the command's `--kv-transfer-config` rather than replacing it: alone when there is none, otherwise as a `MultiConnector` child after the PD transfer connector and before any KV Offload tier. Its toggle renders at the end of the builder's KV Offload row, after a divider, instead of on the Features row: it composes with whichever offload option is picked. `pd_roles: [prefill | decode]` names the PD roles it joins (absent = both, like a feature's `args`). The feature's `hardware_overrides.<hw_key>.kv_connector` is deep-merged into its `kv_connector` on that hardware (most specific key wins, as for `args`), for a value that depends on the GPU: HiSparse's `host_pool_gib`, the host pool of one data-parallel replica. Size it to serve the model's full context length on that GPU without host memory capping concurrency ([HiSparse calculator](https://matthewbonanni.github.io/hisparse-calculator/), minimum host pool / DP rank at the maximum sequence length). Gate strategies whose per-node total (one pool per replica on the node) would not fit in host RAM through `strategies`. `replica_scaled: { <dotted key path>: <amount per device> }` (deprecated; removed once recipes move to `hardware_overrides`) sets each key to the amount times the devices one data-parallel replica occupies on a node (min of TP × PP × PCP and the node's GPUs).

    ```yaml
    features:
      hisparse:
        label: "HiSparse"
        description: "Keep the sparse-attention KV cache in host memory; under PD, on decode."
        kv_connector: { kv_connector: HiSparseConnector, kv_role: kv_both }
        pd_roles: [decode]
        hardware: { default: unsupported, h200: supported, b200: supported, b300: supported }
        strategies: [single_node_tp, single_node_tep, multi_node_tp, pd_cluster]
        hardware_overrides:
          h200: { kv_connector: { kv_connector_extra_config: { host_pool_gib: 220 } } }
          b200: { kv_connector: { kv_connector_extra_config: { host_pool_gib: 702 } } }
          b300: { kv_connector: { kv_connector_extra_config: { host_pool_gib: 2063 } } }
    opt_in_features: [hisparse]
    ```
  - **Companion process** — a feature may declare `companion: { label, description?, command }` for a helper that must run alongside `vllm serve` on the same node. While the feature is on, the single-node command block renders PD-style tabs (`vLLM Serve · <label>`); the companion tab shows the raw command (no docker wrap, no env prelude) with the description as a `#` comment line. Carried in the JSON API as `companions[]` on single-node renderings. The taxonomy's `kv_offload.<key>.companion` (LMCache's `lmcache server`) flows through the same machinery.
- `opt_in_features[]` — subset of feature keys that default OFF; others default ON. Keys naming no feature are build errors, as are the feature lists in `hardware_opt_in_features.<gpu_id>[]` and a `default_strategy` the recipe doesn't offer: each of those misses silently and leaves the feature ON (or the recipe on the TP-first heuristic), the opposite of what was written. Typically `spec_decoding` is opt-in. (For a modes-feature, opt-in still governs the on/off toggle; the mode row only appears once the feature is on.)
- `variants` — must include a `default` variant. Each has `precision`, `vram_minimum_gb`, optional `description`, optional `model_id` override (for quantized checkpoints shipped under a different HF repo, e.g. `nvidia/*-NVFP4`), optional `extra_args`/`extra_env`, optional `label` (overrides the pill text, which otherwise shows `precision.toUpperCase()` — use it to disambiguate two variants of the same precision, e.g. a fused-spec checkpoint → `label: "DSpark"`), optional `default_modes: { <feature>: <mode> }` (steers a modes-feature's default mode when this variant is selected **and** auto-enables that feature even if it's in `opt_in_features` — e.g. the DSpark checkpoint variant turns `spec_decoding` on and defaults to the dspark method; see spec_decoding modes above), optional `min_vllm_version` / `nightly_required` (bump the recipe baseline for a variant that needs a newer vLLM — the Install block shows the higher version and, if `nightly_required`, switches to the nightly wheel index + tag; e.g. the DSpark checkpoint requires 0.25.0, currently nightly), optional `tp` (per-variant single-node TP override; either a bare number or a hardware-aware map keyed by exact GPU id, generation, brand, or `default`, e.g. `{ b300: 1, h200: 2 }`. Use it when a variant has documented per-GPU layouts or stricter sharding constraints — typically FP8-block-quantized siblings whose `moe_intermediate_size / TP` must stay divisible by `block_n=128`. Do **not** put `--tensor-parallel-size` inside `extra_args`; it gets silently overridden by the strategy emitter), optional `hardware_overrides`, keyed like the recipe-level map (see `hardware_overrides` below): the args and env under a **family** key (e.g. `hopper`, `blackwell`, `rubin`, `amd`, or `ppu`) layer **ADDITIVELY** on top of the recipe-level `hardware_overrides.<gen>` baseline. This applies to **every variant including `default`** (unlike the top-level variant `extra_args`, which is a non-default checkpoint delta; the generation HO is hardware-conditional config, so `default` uses it too). Use it for a per-variant hw delta that only *some* precisions want: e.g. the FP8 checkpoints of DeepSeek-V4 add `--moe-backend deep_gemm_mega_moe` (an FP8-only MoE kernel) on Blackwell while the NVFP4 variant adds nothing — the recipe-level `blackwell` block holds only the shared `--attention_config.use_fp4_indexer_cache=True`. Precedence: a per-strategy `strategy_overrides.<s>.hardware_overrides.<gen>` still **REPLACES** both the recipe baseline *and* the variant delta (e.g. `single_node_tp` dropping the mega-kernel), so strategy HO > (recipe HO + variant HO). An **exact-GPU-id** key (e.g. `b200` or `mi355x`) adds its args and env too, and only it can set `vram_minimum_gb` (the GPU-resident budget after CPU offload, used by `fitsSingleNode`) and `docker_shm_size` (e.g. `"320g"` for runtimes that need a larger container-local IPC namespace); the schema rejects either under a family key, where synthesis would ignore it.
  Both generation and exact GPU overrides can set `docker_image`, `docker_serve_command`, and `install`. Use a generation key such as `ppu` for an image shared across the platform. Image precedence is preset > exact GPU > generation > hardware profile. PPU Docker commands require an explicit PPU image.
  `docker_entrypoint` on a variant hardware override sets a single executable for `docker run --entrypoint` in both shell and argv outputs. It accepts an executable name or path, not arguments; pair it with `docker_serve_command` for the CMD prefix. For example, `docker_entrypoint: vllm` and `docker_serve_command: serve` render `--entrypoint vllm IMAGE serve MODEL`. Exact hardware overrides win over the family entry. Hygon HCU profiles require an explicit image in a variant hardware override, hardware profile, or preset; they never use a generic NVIDIA/ROCm image or model-wide image pin. HCU containers mount `/dev/kfd`, `/dev/dri` and the two read-only host hyhal directories, use host networking and IPC, and allow locked memory. Generic pip installation is disabled by the BW1100 profile; only an explicit qualified install command can enable it. The profile requires explicit KV-offload brand support, so currently only Off is offered.
  `docker_run: { detach: true }` on the same override emits `docker run -d` in both shell and argv outputs. Exact entries override matching family keys. The selected variant's `hub` supplies its download environment and cache mount.
  Set `docker_serve_command` (e.g. `"vllm serve"`) when the pinned image needs the serve command in its Docker CMD before the model id.
  The hardware `install` block can hide an install path or supply a pip command of its own. Its Docker entry accepts a boolean or `{ note?, vllm_version? }`.
  If you set `install.docker.vllm_version`, include `docker_image` in the same override. The version describes that image and is displayed only when that image is selected.
  `pip: false` declares that no wheel can run this recipe on that GPU so the Install block hides the pip tab there (and the command block renders `docker run`) while leaving pip intact on every other hardware. Use it when the pinned image carries kernels that aren't in vLLM main, so the generated args would abort on an official wheel — DeepSeek-V4-Flash's B12X flags on DGX Spark. Not for "docker is easier here": a pip path that merely isn't the recommended one stays offered. `docker: false` declares that no published image runs it there: the Docker tab disappears and the command renders as bare `vllm serve`. `pip: { command, note? }` gives that GPU its own install, for hardware served through something other than the stock wheel (a source build of a platform plugin such as vLLM-TorchTPU). It outranks everything that would otherwise hide the tab, namely `model.install.pip: false` and the TPU/XPU default of no pip tab; while it is shown, the Install header and the Markdown form drop the recipe's `min_vllm_version` and nightly state (the command brings its own vLLM, so say which in the `note`), and the JSON API carries it as `install.pip` on that hardware's renderings. Give the complete sequence, since it is the only install step the reader sees. Always leave one path: `{ pip: false, docker: false }` leaves a bare `vllm serve` with no way to get it.
  To share host IPC between NPU processes, set `variants.<variant>.hardware_overrides.<npu_id>.docker_ipc: host` on the exact NPU profile. Its Docker commands then use `--ipc=host`. With container-local IPC, `docker_shm_size` controls the shared-memory size.
  Ascend Docker commands expose the assigned NPUs, driver and management devices without privileged mode. On hosts using [cgroup v2](https://docs.docker.com/engine/containers/runmetrics/#running-docker-on-cgroup-v2), use Docker Engine 20.10 or later. Verify that the devices exist and that each mount source is the expected file or directory on every host. Docker `-v` can create a directory for a missing file.

  A2, A3 and 300I Duo add `/dev/devmm_svm`. The 950 profiles mount `/usr/local/sbin`. Eight-device 950DT and 950PR profiles also map `/dev/ummu`, `/dev/uburma` and `/usr/bin/urma_admin` for UB communication, independently of topology file selection. Eight-device 950 PD workers and pools request unlimited locked memory.

  A2/A3 prefill and decode (PD) workers and their KV pool containers mount `/etc/hccn.conf` read-only. On 950 hosts, request this file only when the deployment needs it. Use `docker_pd_volumes` for PD workers and their pools, or `pd_launch.container.volumes` for a specific pool preset. Use `docker_volumes` if ordinary single-node or multi-node deployments also require it.

  The following fields apply only to an exact Ascend profile under `variants.<variant>.hardware_overrides`. They also apply to the variant's pool containers. Use the pool preset's `pd_launch.container` for storage or host-specific mounts.

  Each device or volume list accepts literal absolute host paths without prior registration. Use one path per entry. Docker flags, source-to-target mappings, shell expressions and relative path components are invalid. Review the requested resources before running a recipe. Path validation does not determine whether a host device or file is safe to expose.

  - `docker_devices` adds device nodes such as `[/dev/loop0, /dev/accel/aux-1]`. An explicit PD assignment still controls which `/dev/davinciN` devices the role can access.
  - `docker_volumes` binds additional host files and directories read-only at their original paths, for example `[/etc/hccn.conf, /opt/vendor/runtime]`. The writable exception is `/var/log/npu`, mapped to `/usr/slog` for device logs. Existing hardware mounts retain their modes. A host library directory can hide system libraries in the image. Only request it with a verified host/image pairing.
  - `docker_pd_volumes` has the same format and adds mounts only for disaggregated workers and their pools.
  - `docker_memlock: unlimited` adds `--ulimit memlock=-1:-1`. The host runtime must allow this limit.
  - `docker_ub: true` on 950DT adds `/etc/hccl_rootinfo.json`, `/etc/hixlep` and `/lib/route.conf` for deployments that use the [full UB configuration](https://docs.vllm.ai/projects/ascend/en/v0.32.0rc/tutorials/models/GLM5.2.html#4-installation). For automatic topology discovery, omit this setting and list only the required files in `docker_volumes` or `docker_pd_volumes`.

  - `base_args` replaces `model.base_args` for this variant; `extra_args` still appends. Use it when a backend needs a different launch baseline.
  - `install` overrides `model.install` per tab, with the same `false` or `{ command?, note? }` format. Used by the site, promoted variant JSON, and that variant's command renderings.
  - `supported_features` limits the inherited feature controls. Omit to inherit all; `[]` offers none. Required flags can still live in `base_args`.
  - `supported_frontends` limits the frontend choices. Python remains the fallback; `[python]` disables Rust for a variant that cannot use it.
  - Hardware profiles with `requires_variant_opt_in: true` require an explicit `supported_hardware` match.
  - Hardware profiles may set `unified_memory: true` for shared-memory descriptions and `requires_kv_offload_opt_in: true` to require an explicit match in a KV-offload option's `brands` list. `scalable: false` disables multi-node scaling hints.
  - `precision_hardware` (optional, variant-level) — overrides the default hardware constraint implied by `precision`, using `{ brand?, generation? }`. Use only for exceptional checkpoints whose runtime fallback expands compatibility beyond the stored format, such as NVFP4 weights that vLLM dequantizes to BF16 on Hopper.
  - `hub` (optional, variant-level) — a key in `taxonomy.yaml → model_hubs`, currently `huggingface` or `modelscope`. It selects the checkpoint link, download environment on every worker node, Docker cache mount, pip client install step when supported by the selected variant and hardware, and router fallbacks. Omitting it uses Hugging Face links and cache mounts without setting a download environment variable. Explicit `hub: huggingface` sets `VLLM_USE_MODELSCOPE=False` to override a recipe-level setting. `hub: modelscope` sets it to `True` process-wide, including external draft models and tokenizers, which must also be available from ModelScope. Dynamo and SMG fall back to vLLM Router for ModelScope until their tokenizer paths are verified.
    When a checkpoint is also published on ModelScope, offer it as its own variant rather than a link in the guide: copy the Hugging Face variant's `precision` and `vram_minimum_gb`, add `hub: modelscope`, and set `model_id` to the ModelScope repo whenever its org or name differs (WeVisOne-VL-4B is `tencent-community/WeVisOne-VL-4B` there); give it a `label` such as `BF16 · ModelScope`. Check the mirror holds the same files (sizes in `https://modelscope.cn/api/v1/models/<org>/<repo>/repo/files?Recursive=true`). The served model name follows the selected variant's `model_id`, so a client example in the guide that hard-codes one id must say which variant it is for.
  - `supported_hardware` (optional, variant-level) — an eligibility allowlist of exact profile ids or `arch:<compute_arch>` selectors, where `compute_arch` is the GPU ISA recorded once in `taxonomy.yaml` (e.g. `sm90`, `sm100`, `sm103`, `sm107`, `sm120`, `gfx942`, `gfx950`). Eligibility is not a verified serving claim; only `meta.hardware.<id>: verified` makes that claim. Nor is leaving hardware out a claim that it fails: when no variant lists a whole brand, the page says the recipe has no configuration for it and doesn't know whether it works (`src/lib/recipe-coverage.js`). In a recipe an overlay source owns (vllm-ascend), the list limits only where the platform's own configuration applies: NVIDIA and AMD get a derived variant with vLLM's defaults instead (see [Recipes an overlay source owns](#recipes-an-overlay-source-owns)); set `meta.generic_variants: false` when the model doesn't run there. When you've confirmed a GPU fails, mark it `meta.hardware.<id>: unsupported` as well, so the pill reads "Not yet supported" instead. Use an architecture selector only when the checkpoint and generated runtime path work across that ISA; combine it with exact ids for profiles that need special kernels, images, or topology. This lets a new same-ISA profile inherit eligible variants after its taxonomy entry is classified, without treating every Blackwell or AMD GPU as interchangeable. Omit the list when the precision constraint alone suffices. Keep exact ids for hardware-specific checkpoints or runtime paths, and use `meta.hardware.<id>: unsupported` only for a confirmed recipe-wide blocker. Restricted profiles still require an explicit `meta.hardware.<id>` declaration before they appear in the picker, including when selected through a URL.
- `compatible_strategies[]` — subset of the serving strategy ids. Dense models typically only get `single_node_tp` + `multi_node_tp`; MoE models can have every serving strategy. Membership doubles as the default support state per GPU: listed = supported on every hardware, unlisted = supported nowhere — `strategy_hardware` overrides either default per hardware, and a strategy granted `supported` there joins the offered set without being listed here (appended after the listed ones; helper `effectiveCompatibleStrategies` in `command-synthesis.js`). Do NOT list `kv_store_*_mooncake` ids here — KV-offload options (Simple + both Mooncake modes) are implicit on every non-omni recipe and feed the "KV Offload" row, not the Strategy row.
- `strategy_min_gpus` (optional) — minimum GPUs a strategy needs **for this model**. Either a bare number (one bar for every strategy) or a map keyed by strategy id (`{ multi_node_dep: 16, multi_node_tp: 8 }`) so one parallelism can demand more than another — e.g. Kimi-K3 runs TP/TEP from 8 GPUs but needs 16 for DEP. The map takes a second, disjoint keyspace: an **exact GPU id** (`h100: 32`, or nested per-strategy `h100: { multi_node_dep: 32 }`) layering a hardware-conditional floor on top of the strategy bars, **highest wins**. Use it when one GPU needs a bigger cluster than the recipe baseline — K3's ~1.68 TB of weights fits 2 H200 nodes but needs 4 on H100, so `h100: 32`, which also drops `single_node_tp` from the H100 pill row for free (8 GPUs can't clear a 32-GPU bar). Only exact GPU ids are read, never generations: GPUs of one generation differ in VRAM, which is exactly what moves the floor. Opt-in and fail-open: absent = no floor, so existing recipes are unaffected. A multi-node strategy stays offered and *grows the node count* to meet its bar when picked (the Nodes row gains the count that first clears it, e.g. 4 on a 4-GPU NVL tray); a single-node strategy can't scale, so it drops out when the floor exceeds one node's GPUs. Applies to PD pools too, keyed by pool parallelism (`tp`/`tep`/`dep` → the matching `multi_node_*` entry) — each pool is sized to its own floor. Helpers: `minGpusForStrategy` / `nodesForStrategy` / `isStrategyReachable` in `command-synthesis.js`, shared by the builder and the JSON API. Distinct from the (currently unread) `hardware_match.min_gpus` in `strategies/*.yaml`, which is a per-strategy structural minimum rather than a per-recipe one.
- `kv_cache_strategy_hardware` (optional) — per-strategy/per-GPU opt-OUT for the Mooncake pills: `{ <kv_store_id>: { <gpu_id>: unsupported } }`. Follows the repo's fail-open hardware convention: absent = assumed to work (pill enabled on any scalable GPU); `unsupported` disables the pill and makes the JSON API skip that strategy on that hardware. "Off" and "Simple" need no gating (Simple is defined once in `taxonomy.yaml → kv_offload`).
- `kv_offload_support` (optional) — per-recipe status for the composing KV Offload options, `{ <taxonomy.kv_offload key>: verified | unsupported }`. Options are fail-open by default (Simple, LMCache: offered unless marked `unsupported`), but an option with `requires_opt_in: true` in the taxonomy is fail-CLOSED: it renders only on recipes that list it as `verified` — the Offloading Connector tiers (`offloading_cpu`, `offloading_fs`), IAXL KVShrink (`iaxl`, Intel Xeon CPU and NVIDIA-on-Xeon-host inference), and MORI UMBP (`umbp`, AMD, with a node-local standalone server). Mark `verified` only after an end-to-end run with that option on this model, as with `meta.hardware`. The option's own taxonomy entry still gates it by brand, hardware and strategy, and may swap its install line / env / setup per hardware (`hardware_overrides`, e.g. IAXL's CPU vs CUDA build), so the recipe only records the model-level result.
- `strategy_hardware` (optional) — per-serving-strategy hardware overrides, `{ <strategy_id>: { <hw_key>: unsupported | supported } }`, layered on the membership default from `compatible_strategies` (listed = supported everywhere, unlisted = nowhere). Each per-strategy map takes the variant-`tp` keyspace — **exact GPU id > generation > brand (lowercase) > `default`**, first key present wins, an explicit `default:` beating the membership baseline — so both directions are one line per hardware key: `unsupported` opts a listed strategy out of a GPU/generation/brand; `supported` opts an unlisted strategy in, which also adds it to the offered set (no `compatible_strategies` entry needed — e.g. Kimi-K3 offers `multi_node_tp_dp` only via `{ h200: supported, gb200: supported, gb300: supported }`). `unsupported` renders the Strategy pill disabled with a tooltip, keeps it out of the recommended/active fallback, and makes the JSON API skip that strategy on that GPU. Use `unsupported` when a listed strategy is genuinely unusable on specific hardware (e.g. multi-node pure-TP on Hopper, which has no cross-node NVLink) — not for "untested". Helpers: `isStrategySupportedOnHardware` + `effectiveCompatibleStrategies` in `command-synthesis.js` (shared by the builder and the JSON API).
- `hardware_overrides` — optional per-hardware tweaks, each `{ extra_args[], extra_env{} }`. Every `hardware_overrides` map at the recipe, variant and strategy level takes the same keys and resolves them the same way (`hardwareOverrideEntries` in `command-synthesis.js`): one **family** entry, the most specific of `arch:<compute_arch>` > generation (`hopper`, `blackwell`, `rubin`, `amd`, …) > lowercase brand (`nvidia`, …) > `default`, so a `hopper` block takes precedence over an `nvidia` fallback; then the GPU's **exact** id entry, which adds to the family entry rather than replacing it; where both set the same flag or variable, the exact value wins. A `blackwell` block does not apply on Rubin (`vr200`): add a `rubin` block for what the recipe has qualified there. A per-strategy family entry (`strategy_overrides.<s>.hardware_overrides.<family>`) replaces the recipe and variant family entries; exact-GPU entries always add. PD role overrides (`strategy_overrides.pd_cluster.<role>.hardware_overrides`) take exact GPU ids only.
- `decode_context_parallel` (optional) — `{ sizes, comm_backend?, match_tp? }` adds a **Decode Context Parallelism** control to the command builder: its own row for aggregated strategies, and a `DCP` line inside the **Nodes** row (beside the Prefill/Decode TP/TEP/DEP controls) under `pd_cluster`, where one shared pick covers both roles. `sizes` lists the DCP sizes qualified for the recipe, either a bare list or a hardware-keyed map of lists (exact GPU id > generation > brand > `default`), so a size is never offered on hardware it was not run on. The row offers **Off** and each configured size valid for every role. At PCP1 a size must divide TP. With structured PCP greater than one, vLLM accepts DCP equal to PCP or TP × PCP. The selected connector may further restrict these choices. `match_tp: true` narrows that to sizes *equal* to TP, for recipes qualified only at DCP = TP. For pools with different TP widths, this leaves no shared DCP size above one. The default follows each role's qualified `--decode-context-parallel-size`. A PCP preset can retain different Prefill and Decode values. Selecting a size overrides both roles, and selecting Preset restores their individual values. A pick rewrites that flag in every role's command (and adds it, with `comm_backend` as `--dcp-comm-backend`, when absent); **Off** drops both flags. Hardware with no `sizes` entry shows no row and is left untouched. The pick syncs to the URL as `?dcp=<size>` (`1` = Off) and is exposed on the resolved command as `dcp: { sizes, baseline, selected, tp }`. PCP layouts also expose `pcp`, and asymmetric defaults expose `roleDefaults`.
- `strategy_overrides` — optional per-strategy tweaks (rare). For `pd_cluster` specifically: `prefill`/`decode` sub-objects set each pool's `nodes`, `parallelism` (`tp`|`tep`|`dep`, or a hardware-keyed map of them like `nodes`), and `dp` / `tp` / `pp` / `pcp` (positive integers or hardware-keyed maps). TP/TEP derives `pool_devices / (pp × pcp)` when the role has no applicable TP width. When a DEP role omits `dp`, the renderer derives local DP as `devices_per_node / (tp × pcp)` at PP1. See [explicit parallel layouts](#explicit-parallel-layouts) to combine DEP and PP. The [native PCP section](#native-prefill-context-parallelism-pcp) describes how presets and points inherit role widths. `router.intra_node_data_parallel_size` pins the router flag that otherwise derives from the pools' `max(dp_local)`; plus optional `pool_modes: [<mode>, …]` — narrows the PD-pool parallelism pills INDEPENDENTLY of the Strategy row. PD-pool modes are otherwise derived from `compatible_strategies[]` suffixes (via `pdPoolModes`), so `pool_modes` is how you offer TP/TEP as standalone serving strategies while locking disaggregated PD to a subset (e.g. `pool_modes: [dep]` → both pools DEP-only, single mode hides the pills; synthesis snaps any resolved mode not in the set to the first allowed one, so the JSON API stays consistent too).
- `presets` (optional) — tuned presets, `{ <key>: { label, hardware, strategy?, variants?, workload?, description?, default?, source?, image?, dp?, tp?, pp?, pcp?, shared_node?, select?, args?, env?, remove_env?, remove_args?, json_args?, companion_overrides?, roles?, points?, runbook? } }`: a named configuration qualified on one exact GPU — and, with `strategy` / `variants`, one serving strategy and some checkpoints — such as a benchmark lane. It is a **delta on the baseline command**, applied after every other override layer: `args`/`env` reach every node (both roles under PD); `roles.<prefill|decode>` adds per-role `args`/`env` (and `remove_env`/`remove_args`/`json_args`) and sets that pool's `nodes` / `parallelism` / `dp` / `tp` / `pp` / `pcp` on this GPU, so the lane's topology travels with its flags. Synthesis mounts the active preset into the exact-GPU layers (`strategy_overrides.<s>.hardware_overrides.<gpu>`, `strategy_overrides.pd_cluster.<role>.hardware_overrides.<gpu>` and the role's `nodes`/`parallelism`/`dp`/`tp`/`pp`/`pcp` maps). **`remove_args`** drops a flag (and its value) whichever layer emitted it, base args and features included — for flags with no `--no-` form. **`json_args`** edits keys inside a JSON-valued flag (`--speculative-config`, `--compilation-config`, `--attention-config`, `--kv-transfer-config`, …): the edit deep-merges into the flag's last occurrence, whose value must be a JSON object; an absent flag is added, except one a toggle owns (any feature's or KV Offload option's flag, e.g. `--speculative-config`), which is only edited while its toggle is on, so switching spec decoding off never leaves a half-built config; `null` deletes a key, and `_`/`-` spellings match alike — so a lane changes `num_speculative_tokens` without restating the feature's whole JSON, or sizes the Simple offload through its `--kv-transfer-config`; a KV connector's name as a key (`MoRIIOConnector: {…}`, `SimpleCPUOffloadConnector: {…}`) edits that connector, the value itself or the matching child of a MultiConnector, so a PD lane tunes one connector of the composed config. A connector edit applies only while that connector is in the config, like a toggle-owned flag: the builder skips it while the reader has switched the connector's KV Offload option off. The build renders each preset with its own `select` applied, and there a connector missing from the config is an error, whether the name is misspelled or the `select` doesn't turn on the option that adds it. **`points`** are named operating points (one per benchmark concurrency, or arms such as eval vs throughput), keyed by id because concurrency values can repeat: each has a `label`, optional `concurrency` / `description` / `default` (the builder titles the row **Concurrency** when every point sets `concurrency`, else **Point**, so give each concurrency point its own integer rather than a range; label a concurrency point with the bare number, plus what else it changes in parentheses, e.g. `8` or `8 (TP4)`, since the row title already says concurrency), and the preset's own delta fields (`args`, `env`, `remove_env`, `remove_args`, `json_args`, `companion_overrides`, `dp`, `tp`, `pp`, `pcp`, `shared_node`, `roles` incl. `nodes`/`parallelism`/`dp`/`tp`/`pp`/`pcp`, `select`, `image`), layered on the preset; a point can't change the hardware, strategy or variants (that is another preset). On `single_node_tp` and `multi_node_tp` presets and points, `tp` sets the engine's total tensor-parallel width and `pcp` sets its Prefill context-parallel width. PD presets set these widths under `roles`. **`select`** names the builder choices the preset implies — `nodes` (multi_node_* presets: the node count, e.g. TP16 over four 4-GPU trays), `pd_router`, `pd_connector` (the PD KV transfer connector, a `strategies/pd_cluster.yaml` `connectors` key: `nixl` default, `mooncake`, `mooncake_ascend`, `moriio`; validated against the preset's hardware brand and `pd_router`), `frontend`, `features` (`true`/`false`, or a mode key, which also turns the feature on), `dcp`, `kv_offload` — and is applied when the preset (or point) becomes active, except for what a shared URL sets explicitly; the JSON API renders with them too. **`image`** (a string, or `{ vllm, dynamo?, pip?, model_revision? }`) pins the docker command on this GPU for the variants the preset covers; the rest is shown with the preset and published. **`companion_overrides`** (single_node_* presets) reconfigures a companion process the configuration already runs, such as the UMBP server of a lane with an SSD tier; see [Reconfiguring a companion process](#reconfiguring-a-companion-process). When the selected hardware has presets, its pill says so ("preset" / "N presets") and the builder shows a Preset row (nested under Strategy) listing all of them — presets of another strategy or variant are tagged and switch it when picked — plus **Baseline**; the selection syncs to `?preset=<key>` and `?point=<key>` (`baseline` opts out). A `default: true` preset is selected on its GPU + strategy until the user picks Baseline, and the JSON API's renderings bake it in and name it as `preset` / `preset_point`; every preset is also rendered at each point under `/<hf_id>/presets/<key>.json`, and a preset or point that fails to render fails the build (and the source repo's PR check). At most one default per GPU + strategy + variants; `baseline` is a reserved key; `roles` needs `strategy: pd_cluster`. Mark a preset `default: true` only when it is the configuration this GPU should serve with by default — a benchmark lane with benchmark-only settings stays opt-in. Put what the builder can't express — services, multi-engine placement, site specifics, benchmark parameters, evidence — in `runbook` (markdown), rendered server-side on its card in the Presets tab (anchor `#preset-<key>`), never launch commands or builder instructions; a companion's launch command for the lane goes in `companion_overrides`. Use a preset for an evidence-backed configuration with a `source`, not for general hardware support: kernels or flags every workload on that GPU needs stay in `hardware_overrides`. An overlay source may add presets whose `hardware` is in its scope. Helpers: `src/lib/recipe-presets.js`.
  **Dynamo-only parser overrides** (`--dyn-tool-call-parser` / `--dyn-reasoning-parser`) belong in a preset with `select.pd_router: dynamo`. Do not put them in general feature or model args: those also reach native `vllm serve`, which does not accept these flags. Strict preset rendering fails if a parser has no Dynamo mapping.
- `omni` (optional) — vllm-omni online-serving config. Required when `meta.tasks` includes `omni`. Shape: `{ serve_binary?, port?, task_label?, task_hint?, tasks: [...] }`. `tasks` accepts bare ids from the catalog (`t2i`, `i2i`, `t2v`, `i2v`, `ti2v`, `t2a`) or `{ id, key?, model_id?, vram_minimum_gb?, description?, extra_args?, curl?, benchmark? }` overrides — Wan2.2 uses overrides to swap the served checkpoint per task. `benchmark` is a static command override for diffusion or other non-LLM endpoints that cannot use the default `vllm bench serve` command. `serve_binary: "vllm-omni serve"` swaps the binary; currently unused, and needed only for recipes pinned below vLLM 0.20.0, where the `vllm` console-script does not yet delegate to vllm-omni on `--omni`. Catalog lives at `src/lib/omni-tasks.js`.
  `key` is the unique selector and URL identity when multiple request presets share one catalog `id`; absent `key` falls back to `id`. `task_label` and `task_hint` customize that selector row.
- `notes` (optional) — `[{ title?, when, body }]`: configuration-specific guidance, shown in the command block (beside the hardware note, titles listed and bodies expandable) only while `when` matches the builder's selection. `when` is `{ hardware?, strategies?, variants?, features? }`, each a non-empty list: keys AND together, values within a key OR together; `hardware` takes the hardware-map keyspace (exact GPU id, generation, lowercase brand, `arch:<compute_arch>`), `features` matches while one of those features is on. `when` is required — a note that applies to every configuration belongs in `guide`. Use it for what a reader of *this* command needs (an env to add on MNNVL, why a flag is set on Blackwell), not for flags the builder should emit itself. Overlays may append notes only when `when.hardware` is non-empty and every selector is in the source's hardware scope. Identical notes are not duplicated.
- `troubleshooting` (optional) — `[{ title, when?, body }]`: known issues, rendered in the **Troubleshooting** tab (beside Guide and Presets): entries whose `when` matches (or that have none) first, the rest folded under "Other configurations"; the tab gets a dot when a conditional entry matches. `title` is the symptom (an error message, "warmup too slow"), and becomes the anchor `#issue-<slug>`. The build rejects `when.variants` / `when.features` naming a variant or feature the recipe doesn't have. Helpers: `src/lib/recipe-context.js`.
- `guide` — markdown string (`|`-block), rendered with `react-markdown` + `remark-gfm` + `rehype-slug`. Its `## ` sections follow the annotated example: Overview, Prerequisites (hardware and the vLLM version), Client Usage, and References (model card, vLLM support PR, upstream inference code, paper). The build warns when `## Prerequisites` or `## References` is missing.

### Choosing variants by hardware

Use `meta.supported_variants` to limit which checkpoints a hardware profile
can serve. In the [example above](#annotated-example), H200 offers only
`default` and B200 offers both checkpoints with `nvfp4` preselected.
Adding a third variant leaves those two lists unchanged. Other profiles and
recipes that omit the field keep their existing selection rules.

- Use exact profile ids from `taxonomy.yaml`. Each list must contain one or
  more distinct keys from the assembled recipe's `variants`. To disable a
  profile entirely, set `meta.hardware.<id>` to `unsupported` and omit its list.
- A single entry supplies the default. With multiple entries, set
  `meta.default_variant` for that hardware. Any matching recommendation
  must be in the list, even when inherited from a broader hardware key.
- Each entry must satisfy the existing hardware, precision and memory
  constraints, including `variants.<key>.supported_hardware`. Restricted
  profiles still require `meta.hardware`. The default must have a runnable
  serving configuration.
- A preset's `variants` must be a subset of the hardware's list. Presets
  without `variants` and Baseline follow the same limits. Explicit links
  to excluded combinations keep the requested hardware and variant and
  show an error. Dynamic JSON and Markdown return HTTP 422 without commands
  for excluded variants and for presets unavailable on the selected hardware
  or variant. Strategy and node-count conflicts follow the usual fallback
  rules. Check `selection.adjusted` for a preset the renderer could not apply.
- On a promoted checkpoint URL, an explicit `variant=default` always means
  that checkpoint's `variants.default`. Omit `variant` to let hardware or
  a preset choose among configurations of the same checkpoint.

An overlay can add lists for profiles in its source's hardware scope.
It can reference core and overlay variants. Repeating an identical list is
allowed during migration. Changing an existing list fails the build.
For example, a Huawei overlay can retain the core checkpoint on 950DT
and limit 910C to a variant defined in the overlay.

```yaml
meta:
  hardware: { ascend_950dt: supported, ascend_910c: supported }
  supported_variants:
    ascend_950dt: [default]
    ascend_910c: [ascend_w8a8]
```

### Reconfiguring a companion process

A companion is a helper process that runs beside `vllm serve` on the same
node and renders as its own tab in the command block: a feature's `companion`,
the active KV Offload option's (LMCache's `lmcache server`, the UMBP server),
or the strategy's (`single_node_dpa_tp`'s router). Only single-node commands
have companions.

When a lane was measured with the same helper configured differently, set
`companion_overrides` on a `single_node_*` preset or point. Key each entry by
the companion's id, as the JSON API publishes it in `companions[].feature`: a
feature key, `kv_offload:<option>` or `strategy:<strategy>`. An entry has at
least one of:

- `command`, which replaces the companion's command;
- `description`, which replaces its description (a KV Offload option's
  `Requires:` install line is kept);
- `env`, rendered as `export KEY=value` lines after the command's leading `#`
  comments. A `null` value drops a variable the preset sets. An export reaches
  only what the command reads from the environment: if the command assigns the
  variable itself (`KEY=value server …` or `export KEY=value`) without
  referring back to it (`KEY=${KEY:-default}`), the export can't change it, and
  the build reports the override; replace the `command` instead.

A point's entry layers on the preset's: `command` and `description` replace,
`env` merges by key. Put the values that change between points in `env` and
keep the command once on the preset.

```yaml
presets:
  mi355x_umbp_ssd:
    label: UMBP SSD
    hardware: mi355x
    strategy: single_node_tp
    select: { kv_offload: umbp }
    companion_overrides:
      kv_offload:umbp:
        description: "SSD-tiered UMBP server: a 64 GB DRAM pool over local NVMe."
        env: { UMBP_DRAM_CAPACITY: "64000000000", SSD_BYTES: "2000000000000", UMBP_SSD_EVICTED_TRACK_KEYS: "2000000" }
        command: |
          # Writes the DRAM + SSD backend policy, then starts the server.
          …
    points:
      c32: { label: "32", concurrency: 32 }
      c96_eager:
        label: "96 (6 TB, eager)"
        concurrency: 96
        companion_overrides:
          kv_offload:umbp: { env: { SSD_BYTES: "6000000000000", UMBP_SSD_EVICTED_TRACK_KEYS: null } }
```

An override changes the configuration of a companion, never whether it runs:
the companion still appears only while its feature, KV Offload option or
strategy is active, so the preset's `select` turns it on. In the builder, an
override whose companion is not running (the reader switched the option off)
has no effect. The build renders each preset with its own `select` applied,
and there an override naming a companion that does not run is an error.

### Internal load balancing in multi-node DP presets

A preset for `multi_node_tp_dp` or `multi_node_dep` can set
`data_parallel_lb: internal` to serve HTTP on the head node and run each
follower with `--headless`. Set the policy on the preset itself. All its
operating points inherit it.

```yaml
presets:
  a2_tp_dp:
    label: Two-node TP + DP
    hardware: ascend_910b
    strategy: multi_node_tp_dp
    select: { nodes: 2 }
    data_parallel_lb: internal
    args: ["--api-server-count", "2"]
```

Here the head runs two API server processes. The renderer keeps the explicit
`--api-server-count` on the head and omits it from every follower. Omit the
count to use vLLM's default. Each follower still receives its calculated
`--data-parallel-start-rank`. Omitting `data_parallel_lb` keeps the strategy's
existing load-balancing behavior.

### Explicit parallel layouts

A serving preset or point can declare the global `dp` of one vLLM instance
along with its `pp`, `pcp`, and `tp` widths. Each DP replica uses
`pp × pcp × tp` devices. All four widths must be positive integers. The
renderer checks that the ranks fit the selected allocation and divide evenly
across its hosts. A host can hold multiple whole replicas, or one replica
can span an equal number of hosts per replica. DCP partitions work within
existing ranks and does not add devices to this product.

Use the documented vLLM flag names or their documented aliases in raw args.
Numeric `--device-ids` index the host's ordered visible devices. A role with
an explicit device list already sets that order. Use the platform visibility
environment when the host supplies device IDs at launch.

For dense models with multiple DP replicas, place whole replicas on each
host. vLLM resets each dense DP engine to an independent instance. A dense
replica spanning hosts requires a separate MP rendezvous per instance.

For a standalone service, use these fields on a `single_node_tp`,
`single_node_tep`, `single_node_dep`, `multi_node_tp`, `multi_node_tep`,
`multi_node_dep`, `multi_node_tp_dp`, or `multi_node_tp_pp` preset. A point
inherits each width unless it overrides it. Explicit `dp` selects this layout,
including `dp: 1`. Any omitted TP, PP or PCP width inherits its applicable
strategy override and otherwise defaults to 1. The renderer adds PP and
PCP flags for widths greater than 1. The standalone service
uses internal load balancing. Node 0 serves the API and subsequent hosts join
headless. The GLM A3 high-throughput configuration uses two nodes.
[GLM tutorial](https://docs.vllm.ai/projects/ascend/en/v0.34.0rc/tutorials/models/GLM5.html#52-multi-node-deployment)

```yaml
label: A3 high throughput
hardware: ascend_910c
strategy: multi_node_dep
select: { nodes: 2 }
dp: 8
pp: 1
pcp: 4
tp: 1
```

Each of the two 16-device hosts runs four DP replicas with four devices per
replica. The second host starts at DP rank 4.

For `pd_cluster`, write the widths in `roles.prefill` and `roles.decode`.
Set `parallelism: dep` for `dp > 1`. Explicit DP on either role supports
vLLM Router or, with an Ascend hardware preset that selects it, Ascend Router.
A shared link requesting an incompatible router returns the supported choice
in `selection.adjusted`. The node stepper skips counts that cannot run the
selected layout. If a typed count or a shared link cannot fit a structured
role, the builder restores that role's configured count and updates the URL.
Direct Markdown requests list these adjustments, and JSON requests include
them in `selection.adjusted`.
On one 16-device A3 host, the following
layout assigns eight devices to each role. Each internal-DP role serves
one HTTP endpoint, and the connector receives each role's global DP width.

```yaml
label: A3 shared-host PD
hardware: ascend_910c
strategy: pd_cluster
shared_node: true
select: { pd_router: ascend, pd_connector: mooncake_ascend }
roles:
  prefill: { parallelism: dep, dp: 2, pp: 2, pcp: 1, tp: 2, data_parallel_lb: internal }
  decode:
    parallelism: dep
    dp: 4
    tp: 2
    data_parallel_lb: internal
    args: ["--port", "7200"]
```

### Native prefill context parallelism (PCP)

Use `tp` and `pcp` in a preset or point for `single_node_tp` or `multi_node_tp`.
Both fields also accept a size or a hardware-keyed map under
`strategy_overrides.<strategy>`. Multi-node TP now honors an explicit `tp`
even at PCP1. For example, on two eight-GPU H200 nodes,
`strategy_overrides.multi_node_tp.tp: 8` produces TP8. Earlier renderers
derived TP16 from the full allocation. vLLM splits a prompt across the PCP
ranks and shards model weights across the TP ranks. Each replica needs
`TP × PCP × PP` devices.
Standalone TEP presets without an explicit `dp` use the full-node TP layout. For a qualified TP1/PCP4
engine with expert parallelism, select a TP strategy and include
`--enable-expert-parallel` in its args. PD roles also support the TEP mode.
Qualify the model, attention backend and runner in the recipe. For example,
the upstream vLLM tests use TP1/PCP4 on NVIDIA B200 and TP1/PCP2 on AMD MI355X.
[B200 configuration](https://github.com/vllm-project/vllm/blob/5df63a7203cdb9328d824a27b682e77c7b9928be/tests/evals/gsm8k/configs/GLM-5.2-NVFP4-TP1-PCP4-EP.yaml)
· [MI355X configuration](https://github.com/vllm-project/vllm/blob/5df63a7203cdb9328d824a27b682e77c7b9928be/tests/evals/gsm8k/configs/DeepSeek-V2-Lite-Instruct-FP8-TP1-PCP2-ROCm.yaml)

For example, a preset on four devices can declare this topology. The ordinary
`vllm serve` command receives `--tensor-parallel-size 1 --prefill-context-parallel-size 4`.

```yaml
hardware: b200
strategy: single_node_tp
tp: 1
pcp: 4
```

For disaggregated serving, set `roles.prefill.pcp`. With vLLM Router and NIXL,
place Prefill and Decode on dedicated nodes. TP/TEP uses one HTTP serving
head per pool. DEP uses native data parallelism with one HTTP endpoint per
node. Its local DP size is `devices_per_node / (TP × PCP)`. Decode retains
PCP1. The NIXL Prefill connector must use `kv_producer` with unidirectional
transfer. Combining PCP and DCP in this producer requires TP1 and DCP equal
to PCP. [Upstream NIXL validation](https://github.com/vllm-project/vllm/blob/5df63a7203cdb9328d824a27b682e77c7b9928be/vllm/distributed/kv_transfer/kv_connector/v1/nixl/connector.py#L105-L132)

For example, on two four-device GB300 nodes this gives one TP1/PCP4 producer
and one TP4 consumer. Model-specific arguments and backend settings belong in
the preset. [Mistral-Large-4 configuration](https://github.com/vllm-project/vllm/blob/601066c91ca20f07975c344af5b4e63bf7e4b026/recipes/models/mistralai/Mistral-Large-4-1T-A52B.yaml#L329)

```yaml
hardware: gb300
strategy: pd_cluster
select: { pd_router: vllm, pd_connector: nixl }
roles:
  prefill: { nodes: 1, parallelism: tp, tp: 1, pcp: 4 }
  decode: { nodes: 1, parallelism: tp }
```

PCP changes the number of devices each replica needs, so declare it as topology.
Set the role's default DCP through `--decode-context-parallel-size`; use
`decode_context_parallel.sizes` for qualified alternatives and `select.dcp`
to choose a shared override. Leaving the selector at its preset value preserves
the Prefill and Decode defaults independently.

A preset or point that repeats the role's existing parallelism mode inherits
its TP width. For example, a four-GPU Prefill role with `parallelism: tp`,
`tp: 1` and `pcp: 2` keeps TP1 when a preset repeats `parallelism: tp`.
When switching modes, a preset or point can specify a width for the new
mode. A TP/TEP width declared with `nodes` is tied to that node count.
Selecting a different node count derives TP from the new allocation unless
the preset or point supplies a width for that allocation.
DEP keeps the TP width of each replica as nodes are added. For compatibility,
existing strategy-level role `tp` in recipes without a structured `pcp`
continues to size DEP replicas. Their TP/TEP pools use the derived width
unless a preset or point explicitly sets `tp`. A strategy role can declare
`pcp: 1` to use its explicit TP/TEP width with a single context rank.

Native PD PCP currently supports direct NIXL transfer. The builder shows KV
offload as Off and explains the limit. A page selection or its JSON or Markdown
export uses the direct NIXL command even if a URL, preset or point requests an
offload tier. Strict preset validation rejects an authored `select.kv_offload`
that selects a tier for this layout. Omit the selection or set it to `off`
in published presets and points.

### Ascend PD presets

A dedicated external-DP Prefill pool can declare `roles.prefill: { nodes: 1,
parallelism: dep, tp: 1, pcp: 4 }` with Ascend Router and Mooncake (Ascend).
The renderer emits one `vllm serve` per node. The runtime's multi-port
supervisor must assign `tp × pcp` NPUs to each local Prefill rank for this PP1 configuration.
Pin the exact image tag or digest tested with that layout in `presets.<key>.image`.

A Prefill role can span hosts with pipeline and context parallelism under
`MooncakeConnectorV2` transfer. A role may use V2 directly or wrap it as
the first child of a `MultiConnector`. On Decode, a preset may append
`PreemptOffloadConnector` as the second child. The wrapper and each child
use `kv_producer` on Prefill and `kv_consumer` on Decode. The renderer writes
the peer topology on the V2 transfer connector and preserves the offload
child's configuration. The separate KV Offload selector remains off.
For example,
`{ nodes: 4, parallelism: tp, dp: 1, pp: 4, pcp: 8, tp: 1 }` starts one
Prefill service on four eight-device hosts. Rank 0 serves HTTP and the
other three nodes run headless. A preset can set `--master-port` and
`VLLM_PP_LAYER_PARTITION` on the role. See the
[Kimi 950DT example](https://docs.vllm.ai/projects/ascend/en/v0.34.0rc/tutorials/models/Kimi-K3.1-Pro.html#51-pd-deployment).

Ascend uses the same Prefill/Decode pools and node commands as other PD routers.
**Ascend Router** and **Mooncake (Ascend)** appear only on Ascend hardware under
PD disaggregation. Each remains disabled unless the active model preset (including
its selected point) explicitly declares the corresponding choice:
`select.pd_router: ascend` or `select.pd_connector: mooncake_ascend`.
The preset must match the hardware and variant;
Baseline or an unrelated preset does not opt in, and URL/API parameters cannot
bypass this requirement. Select the matching preset in the Presets tab to apply
its configuration. An overlay can add an opt-in preset such as this
illustrative MoE topology on eight-device nodes (supply the qualified variant,
runtime image and verification source for the actual model):

```yaml
presets:
  ascend_pd:
    label: Ascend PD
    hardware: ascend_950dt
    strategy: pd_cluster
    default: false
    select: { pd_router: ascend, pd_connector: mooncake_ascend, frontend: python }
    roles:
      prefill:
        nodes: 4
        parallelism: tp
        pp: 4
      decode:
        nodes: 4
        parallelism: dep
        tp: 4
        pp: 1
```

This uses one TP8/PP4 prefill pool and one DP8/TP4 decode pool: each decode node
has local DP2 and its starting rank is 0, 2, 4 or 6. Expanding Prefill from four
to eight nodes with PP4 changes TP8 to TP16; expanding Decode to eight nodes
keeps TP4/local DP2 and raises global DP8 to DP16. Set role `pp` and DEP `tp` through these topology fields,
not raw arguments, so commands, connector metadata and router endpoints agree.
Use the existing preset role
`remove_args` and `json_args` for role-specific flag and speculative-config
changes; a speculative-config edit remains inactive when that feature is off.
Overlays may add in-scope hardware keys to role `dp`, `tp`, `pp`, `pcp`, and `data_parallel_lb`
maps. If the owner uses a scalar for a field, set it through a preset.

With global DP1, the role runs a single TP/EP service without DP rank or
load-balancing flags, and the Ascend router lists one endpoint. With global
DP > 1 and local DP1, each node runs `--data-parallel-external-lb` with its rank.
With local DP > 1, it runs one native
`--data-parallel-multi-port-external-lb` command: vLLM assigns each local rank its
TP device slice and HTTP port `base_port + local_rank`, and the router lists all
of those endpoints. Use dedicated Prefill and Decode hosts, with an image whose
`vllm serve --help` includes the multi-port flag and which supports the selected
connector. Keep child HTTP ports clear of the supervisor health port (9256 by
default), and use the Ascend proxy script from the matching runtime. This example
is not an NPU validation claim.

With explicit `dp`, both Ascend Router and vLLM Router honor the role's
`data_parallel_lb`. The mode resolves from point → preset → role config →
router default. Ascend Router defaults to `external` and vLLM Router defaults
to `internal`. Internal DP exposes one HTTP endpoint for the instance, even
across multiple hosts. External DP exposes one endpoint per DP rank.

With inferred DP, only Ascend Router honors this setting for DEP roles.
It defaults to `external`. A role on one dedicated host may use `internal`
to share one HTTP endpoint across local DP ranks, as below. A Prefill DEP
role with inferred DP and PCP > 1 requires `external` on Ascend Router.
The connector's DP metadata describes the full pool in either mode.

```yaml
points:
  local_dp2_internal:
    label: "Single-node DP2 · one HTTP endpoint"
    roles:
      decode: { nodes: 1, parallelism: dep, tp: 4, data_parallel_lb: internal }
```

The single **Mooncake (Ascend)** option (`mooncake_ascend`) supplies catalog
configurations for both roles, defaulting to `MooncakeConnectorV2` with producer /
consumer roles, KV ports 36000 / 36100, and both pools' DP/TP/PP metadata. The
example above inherits these defaults. With PCP1, use the existing preset
`roles.<role>.json_args` to select V1, V2, Hybrid or another implementation
supported by the model's runtime. For external-DP Prefill with PCP > 1,
the renderer validates the V2 configurations described above and direct
`MooncakeHybridConnector`, including producer/consumer roles and peer topology.
Hybrid requires DCP1 and Prefill TP ≥ Decode TP. When Prefill uses PCP > 1,
Hybrid requires PP1. Apply this edit to each
role that needs Hybrid and complete its settings from the model's verified source.

```yaml
json_args:
  --kv-transfer-config:
    MooncakeConnectorV2:
      kv_connector: MooncakeHybridConnector
      # Other keys override the catalog defaults; null deletes a key.
```

The named edit addresses the default transfer connector both on its own and
inside `MultiConnector` when KV offload is enabled. Edit offload settings by
its connector name in the same `json_args` object. Do not change the root
`kv_connector` when editing a composed config, since that root is
`MultiConnector`. Normal preset-to-role precedence applies: apply shared settings
first and rename the connector in the final role edit. A whole
config supplied via raw args follows normal override/composition ordering;
prefer named edits to preserve enabled offload tiers. Final Ascend transfer
configs must be JSON objects with a non-empty connector name.

PD connector configs, including recipe-supplied configs, can use `{prefill_dp_size}`, `{prefill_tp_size}`,
`{prefill_pp_size}` and the corresponding `{decode_*_size}` placeholders. Whole
placeholder values resolve to numbers before JSON serialization; the existing
`{port}` substitution remains available. Role env values such as
`HCCL_IF_IP: "$PREFILL_NODE_1"` or `VLLM_HOST_IP: "$DECODE_NODE_1"` follow the
node being rendered; DP/master addresses still point to the pool's first node.

For a PD role without an instance list, JSON `node_commands[]` covers every
node in the role. For a role with instances, it covers the selected instance.
Each entry includes `node_rank`, command, argv, env and available Docker forms.
The singular role command follows the selected node. Markdown lists all launches.

### Prefill and Decode on a shared node

Set `shared_node: true` on a `pd_cluster` preset or point when both roles
run on one physical host. NVIDIA, AMD and Huawei hardware profiles with an even
number of devices (at least two) support this layout. Prefill uses the first half of the local device IDs
and Decode uses the second half. Both roles use the host address `$PD_WORKER_HOST`.
Omit `roles.<role>.nodes` or set it to `1`.

```yaml
presets:
  a3_single_host_pd:
    label: Single-host PD
    hardware: ascend_910c
    strategy: pd_cluster
    shared_node: true
    select: { pd_router: ascend, pd_connector: mooncake_ascend }
    roles:
      prefill: { parallelism: tp, pp: 4 }
      decode: { parallelism: dep, tp: 2 }
```

On this 16-device profile, Prefill uses devices 0–7 with TP2 × PP4.
Decode uses devices 8–15 for four TP2 replicas. Synthesis sets each role's
device mask. Give the roles disjoint listening ports on the shared host. An Ascend
external DEP pool uses consecutive HTTP ports starting at its final `--port`,
one per local rank. An internal DEP pool serves one HTTP endpoint.

For Ascend Mooncake, `kv_port` is a base port. In V2 pull mode the producer
binds one scheduler port per DP rank, starting at `kv_port + TP × PP × PCP × DP`.
In the A3 example above, a Prefill `kv_port` of 36000 makes port 36008
unavailable for Decode HTTP. Hybrid producers use worker ports starting at
`kv_port`. On runtimes that support layerwise push, the consumer binds its
worker ports followed by its scheduler ports. The shared-node check compares
these listeners with the HTTP, DP RPC and connector ports on the same host.
Native vLLM Mooncake uses its local bootstrap port when it starts a bootstrap
server. An externally managed bootstrap endpoint does not reserve a worker port.

A point inherits `shared_node` and can set it to `false` to use
dedicated nodes. When a point switches between shared and dedicated nodes,
TP/TEP derives its width from the new allocation unless the point supplies
`tp`. DEP retains the TP width of each replica.

### Select devices on dedicated PD nodes

When each role has its own hosts, `roles.<role>.devices` records the local
device IDs on which that role's configuration was qualified. Each node in the
role uses the IDs in the declared order. A role without a list uses its node's
full device count.

For example, the DeepSeek-V4.1-Flash `gb300_agentx_pd` preset runs its
Prefill pool on GPUs 0 and 1 of a four-GPU GB300 tray. Its device mask and
two data-parallel size flags can be expressed with the following role topology.
The other role settings and operating points come from the
[source preset](https://github.com/vllm-project/vllm/blob/760b17929490a339d05de5bbe52311d22c419875/recipes/models/deepseek-ai/DeepSeek-V4.1-Flash.yaml#L1749).

```yaml
# Excerpt from presets.gb300_agentx_pd, using the structured device list
roles:
  prefill: { nodes: 1, parallelism: dep, devices: [0, 1] }
  decode: { nodes: 4, parallelism: dep }
```

Prefill uses TP1 with two local DP ranks. Decode uses all four GPUs per tray,
giving it 16 ranks on four trays or 32 when a point selects eight trays.
Device IDs may overlap across hosts. Each list must contain at least one ID,
with unique integers from zero through the hardware's device count minus one.
NVIDIA, AMD and Huawei profiles support per-role device masks. On Ascend the
worker Docker commands also mount the selected NPUs.

A point inherits each role's list and can replace it with its own list.
Changing the number of devices rederives TP/TEP unless the point supplies
`tp`. DEP retains its per-replica TP width. A point that switches to
`shared_node: true` drops inherited lists and uses the shared-node halves.
Specify device IDs only on dedicated presets or points.

### Independent Prefill and Decode instances

An Ascend PD preset using `select.pd_router: ascend` and
`select.pd_connector: mooncake_ascend` can declare `roles.<role>.instances`.
Each list entry starts an independent vLLM service on dedicated nodes.
The role's `nodes`, DP, PP, PCP, TP, and DP load-balancing mode apply to
**each** service. For example, two instances of a role with `dp: 4` each
run four DP ranks.
A role without a list uses its existing single group. A point can replace
either list as a whole. On dedicated hosts, a role's ordered `devices` list
applies on every host of each instance. A point switching to `shared_node: true`
drops inherited instance lists and runs one group per role. Set its role node
counts to one if the dedicated preset used larger groups.

```yaml
# Excerpt from a pd_cluster preset on eight-device nodes
select: { pd_router: ascend, pd_connector: mooncake_ascend, frontend: python }
roles:
  prefill:
    nodes: 2
    parallelism: tp
    tp: 8
    pp: 2
    args: [--port, "8000"]
    instances:
      - engine_id: prefill-0
      - engine_id: prefill-1
        json_args:
          --kv-transfer-config:
            kv_port: "30200"
            MooncakeConnectorV2: { kv_port: "30200" }
  decode:
    nodes: 2
    parallelism: dep
    tp: 1
    data_parallel_lb: external
    args: [--port, "8000"]
    instances:
      - engine_id: decode-0
      - engine_id: decode-1
        args: [--port, "8100"]
```

This 2P2D deployment uses eight worker hosts. The two Prefill heads are
`$PREFILL_NODE_1` and `$PREFILL_NODE_3`. Their followers connect to their
own head with node rank 1. Each Decode instance starts its own DP16 group
at rank zero. The first serves ports 8000–8007 on each of `$DECODE_NODE_1`
and `$DECODE_NODE_2`. The second serves ports 8100–8107 on each of
`$DECODE_NODE_3` and `$DECODE_NODE_4`. Keeping only `decode-0` yields a
six-host 2P1D deployment.

An entry inherits the role's command. `args`, `env`, `remove_env`, `remove_args`,
and `json_args` apply to that instance across all its nodes. Only the role can
set or remove variables that define device placement, ranks or host addresses.
The router uses each instance's resolved HTTP port.
In native and Docker worker commands, environment values expand named shell
variables such as `/opt/mooncake:$LD_LIBRARY_PATH` and `${CACHE_ROOT}/models`
as a single shell word. Quotes, semicolons and command substitutions in the
value are literal. JSON `env` and `docker_argv` retain the variable references.
The example changes the KV port at the root and on the named transfer
connector so it also applies when KV offload composes a MultiConnector.
`engine_id` is the base string passed to vLLM. An empty entry (`{}`)
uses `prefill-0`, `decode-0`, etc. IDs must distinguish independent
instances. The runtime can add its own suffixes.

The instances of a role share their parallel layout and KV compatibility
requirements. The Ascend proxy can select any registered worker of a role;
each instance must accept the requests offered to that role. The host
variables represent distinct machines.

In an instance's role arguments and JSON options, `$PREFILL_NODE_1` for
Prefill or `$DECODE_NODE_1` for Decode refers to that instance's head.
The same references in `--host`, `HCCL_IF_IP`, `VLLM_HOST_IP`, and
`VLLM_NIXL_SIDE_CHANNEL_HOST` bind to the node running the command.
In DEP, role environment references also use the current node, except
that `MASTER_ADDR` always uses the instance head. Both `$NAME` and
`${NAME}` work inside strings. Other numbered hosts and references to
the opposite role keep their physical host numbers.

Select an instance with `prefill_instance` or `decode_instance` in the URL
(zero-based); the existing rank parameters select a node within it. For a
role with an instance list, JSON publishes `instances[].node_commands[]`
for every instance of that role and role-level `node_commands[]` for the selected
instance. Markdown lists each instance's commands in launch order.

### Ascend Store pool launches

For a single engine on one Huawei host, add `single_engine_pool` to the
model's hardware- and variant-specific serving preset. Select its backend in
the existing **KV Offload** row. The normal single-node TP, TEP or DEP
strategy supplies the parallelism. For example:

```yaml
strategy: single_node_tp
select: {kv_offload: ascend_store_memcache}
env:
  MMC_LOCAL_CONFIG_PATH: ${MMC_LOCAL_CONFIG_PATH}
single_engine_pool:
  memcache_storage: dram
  extra_config: {lookup_rpc_port: '1', use_layerwise: false}
```

This produces one `vllm serve` command with an `AscendStoreConnector` and
`kv_role: kv_both`. The renderer sets the connector backend from the
selection. For `ascend_store_mooncake`, supply `MOONCAKE_CONFIG_PATH`.
For Memcache, omitting `memcache_storage` selects the strict SSD reuse
check described below. Use `single_engine_pool.setup_url` to link the
model's storage preparation instructions. In the JSON rendering, `command`
and `argv` include the startup check. `single_engine_pool.serve_argv` holds
the engine arguments for inspection.

For an existing pool, an opt-in Huawei `pd_cluster` preset can declare a fixed
process layout. Set `select.pd_router: ascend`, `select.pd_connector: mooncake_ascend`
and `select.kv_offload` to `ascend_store_mooncake` or `ascend_store_memcache`.
Name the qualified hardware and variants. Selecting the backend in KV Offload
chooses the applicable preset. Ordinary PD and other hardware retain their
existing defaults.

- Use `pd_launch.setup_url` to link to the model tutorial's pool prerequisites.
  The KV Offload row and Markdown use the backend's `docs_url` when the preset omits this link.
- A Memcache preset with preparation steps defaults to `pool_mode=existing`. Each Store worker's
  approved LocalService file is checked read-only, including the explicit `ubsio.standalone.force_new_disk=false`
  requirement for SSD reuse. Pool Service checks the MetaService and ConfigStore addresses read from those files.
  Use `container.reuse_host_prep` for read-only checks of the approved directory and devices on the host.
- To offer `pool_mode=new`, choose how **each** Memcache file is supplied.
  - For a complete INI from the model tutorial, set `memcache_template: false`
    and put the file in `text: |`. Keep the tutorial's key order, comments,
    spacing and model-specific settings. Use unique `key=value` entries.
  - If the tutorial edits a file shipped in the image, set `memcache_template`
    to `mmc-meta.conf` or `mmc-local.conf`. Put only the overrides in `text`.
    The optional shell command reads the template from `memcache_hybrid/config`
    or `MEMCACHE_TEMPLATE_DIR` and preserves unrelated keys in the new file.
    The destination filename can differ from the template name.
  - Both shell commands refuse to replace an existing file. If any file
    omits `memcache_template`, the preset retains its existing-pool flow.
  - For a new SSD LocalService, follow the model tutorial. Set
    `ubsio.standalone.force_new_disk` to `true`, `false` or a single site
    variable such as `${MEMCACHE_FORCE_NEW_DISK}`. Omitting it preserves
    the image template or SDK default. **With `true` (the v0.34.0rc SDK
    default), every LocalService start clears the configured SSDs.**
    Use dedicated cache devices and link the model's provisioning instructions.
    Before restarting without disk initialization, set
    `ubsio.standalone.force_new_disk=false` in each SSD LocalService INI
    and select **Use existing pool**. The [v0.34.0rc Memcache guide](https://docs.vllm.ai/projects/ascend/en/v0.34.0rc/user_guide/feature_guide/kv_cache_pool_ascend_store.html#scenario-2-memcache-backend)
    documents the default and the lack of fault recovery.
    Pool Config exposes a separate `warning` in JSON and displays it above
    the file. Copying an INI keeps the original file contents.
- `pd_launch.hosts` lists the physical host IDs. A host may serve both roles.
  `proxy.host` selects the host that runs the proxy. `proxy.bind` selects its
  listening interface, e.g. `$HOST_P0` for host ID `p0`, and defaults to
  `0.0.0.0`. `router_port` sets its HTTP port and `proxy.args` accepts
  `--workers` and `--max-retries` for the standard proxy. With
  MooncakeConnectorV2 live layerwise push, `proxy.mode: layerwise` selects the
  Decode-first proxy. Set `proxy.bind` to an address reachable from Decode for
  its callback. This proxy supports `--max-retries` and runs a single worker.
  A layerwise **Store** alone does not change the proxy. An optional `model_path` points to mounted
  weights. Otherwise each role uses the variant's checkpoint. `pd_launch.unset_env`
  clears variables in the worker shell before it exports explicit settings.
  A role's `remove_env` omits a preset value from those exports. A process
  can still set its own value in `env`.
- In each role, set `tp`, optional `pp` and `dcp`, and one `processes` entry
  per launch command. For example, Prefill processes `p0` through `p7` in a
  single DP8 service share one DP address and use `dp_start` 0 through 7.
  If a pooled role also declares `dp`, it must equal the number of distinct
  DP ranks covered by its processes. Members of one model-parallel group
  share a rank range and count only once.
  A pooled preset supports one service per role. A second independent service
  needs its own engine ID and rank space outside this process list.
  Prefill can also set `pcp`. With PCP1, DCP must divide TP. With PCP greater
  than one, DCP can be 1, PCP, or TP × PCP.
  DCP reuses those ranks and does not increase the number of devices. Each entry
  has a unique `id`, a `host`, visible `devices`, `dp_start` and `local_dp`.
  To share a physical host, assign P and D processes to the same host ID.
  With `pd_launch`, specify devices on processes and omit `shared_node`.
- Use the same `group` across members of a multi-host model-parallel replica.
  Assign `node_rank` from zero, with the group's master on rank zero and
  `headless: true` on its followers. Group members share a DP range and have
  equal device counts. Their combined device count is TP × PP × PCP × local DP.
  A pooled role can span hosts as one model-parallel group with DP1. Use role `rank_arg: rank`
  for individually launched external DP ranks or `rank_arg: start_rank`
  for a process serving a slice of a distributed DP group.
  Use `data_parallel_lb: internal` for a DP head with headless DP peers.
- Each serving process declares its `http_port`. A native multi-port external
  DP process additionally declares `http_ports`, one consecutive port per local
  rank starting at `http_port`. Assign all local devices to that process.
  Ascend v0.34.0rc1 includes the supervisor patch that assigns
  TP × PP × PCP devices to each child, including Prefill with PCP greater than one.
  Use an image carrying that patch for multi-port PCP launches.
  Headless members may omit `http_port`.
  Proxy registration and HTTP readiness use the advertised endpoints.
- Role `args/env/json_args` carry model tuning. Processes can override role
  arguments or environment variables with `args` or `env`. Supply the live
  connector alone in `--kv-transfer-config` to compose it with the selected
  Store, or provide the complete role-specific `MultiConnector` JSON to
  preserve outer fields, ordered children and Store options. A complete tree
  includes one live Mooncake V1, V2 or Hybrid connector. Include one
  `AscendStoreConnector` on each worker that uses the selected pool. For a
  Prefill-only pool, supply a complete Decode tree containing just the live
  connector. At least one worker must use the Store. Additional children such
  as `PreemptOffloadConnector` retain their order. Optional process `kv_port`
  (transfer base) and `lookup_id` (Store IPC identifier) override the
  corresponding fields. Preserve the tutorial's JSON types. Multiple ranks
  can use the same transfer base when their actual listening ports differ.
- Pool environment values can refer to shell variables. Use `${VAR:-}` to
  substitute an empty string when a variable is unset. To append an inherited
  library path, use `${VAR:+:${VAR}}` or `${VAR:+:$VAR}`. To prepend it
  before another directory, use `${VAR:+$VAR:}`. These forms also work under
  `set -u`. Paths entered in the builder are treated as literal values.
- Memcache defaults to `pd_launch.memcache_storage: ssd`. The optional
  file creation command checks new DRAM LocalService settings before writing.
  Because files can be copied by hand or prepared in another shell, a new
  DRAM worker also checks the actual file at `MMC_LOCAL_CONFIG_PATH` before
  startup. A new SSD worker or standalone provider reads its own file
  from Pool Config on the same host. A missing or empty file stops startup.
  An SSD path without a matching LocalService step retains the reuse check.
  In existing mode, each Store worker checks every local file on its host,
  including standalone providers, even when the user copies that worker
  command alone. Each reused SSD file must contain exactly one explicit
  `ubsio.standalone.force_new_disk=false`. Choose `dram` only for memory-only
  engine LocalService configurations. Its check only requires
  `ock.mmc.local_service.storage.enabled` to be absent (the SDK defaults it
  to `false`) or set to exactly one explicit `false`. Other settings are
  parsed by the SDK, including fractional capacities such as `2.5GB` and
  bare byte counts. Disabled SSD settings may remain in the official template,
  including `force_new_disk=true`; they do not enable SSD storage. Recipes
  does not rewrite these files during startup. A worker with
  only the live connector starts without a Store file or storage check.
- Optionally set `pd_launch.stages` when a model requires a particular
  startup order. A `start` list names processes or `proxy`.
  `wait: http_ready` specifies which serving processes need to be ready.
  Use `wait: {http_ready: [d1, d2]}` for named services or
  `wait: {process: d1, log_contains: "Started DP Coordinator process"}`
  for a coordinator prerequisite. Processes in one `start` list share a
  step number. The corresponding tabs offer only the hosts and processes
  in that stage, with its readiness condition after the launch command.

A preset can also declare the three steps that precede its workers. The page
then numbers its tabs from left to right: Container, Pool Config, Pool
Service, each worker group, and the proxy. Without them, only the worker and
proxy steps are shown.

- `pd_launch.container` starts one container on every host before anything
  else. The command uses the preset image and the hardware's NPU flags; the
  preset adds what pooling needs on top. `volumes` are extra `-v` mounts,
  `devices` are extra `--device` mappings such as a dedicated SSD, and
  `passthrough_env` passes `-e NAME` with the value from the host shell.
  Hardware, pool and model-cache mounts share one destination map. Identical
  mounts appear once. Conflicting sources or permissions for a destination
  report the host and both declarations.
  `shm_size` or `ipc: host` replaces the hardware default, and `host_prep`
  runs on the host first, for example to create the SSD directory. `note`
  renders as comment lines.
- `pd_launch.pool_config` lists files to write inside the containers. Each
  entry has an `id`, a `path` that names the environment variable the workers
  read (`$MOONCAKE_CONFIG_PATH` or `${MEMCACHE_CONFIG_DIR}/mmc-meta.conf`),
  and either `content` (JSON) or `text` (verbatim, or key/value overrides when
  `memcache_template` is set). `roles` limits the file to
  the hosts of those roles. Use `host` to select a single physical host,
  such as one of two Decode hosts. When specifying both, the host must
  serve a selected role. Paths and contents resolve `$HOST_IP` and role
  references such as `$PREFILL_NODE_1` like worker settings.
  Each selected host gets its own file and command using its
  local path and values. Co-located roles can share a file when their
  configurations agree. `default` supplies a `:-` default when the path is
  a single variable; workers on the same hosts then export that default too.
  Give each host a single source for its paths. For instance, set
  `MMC_LOCAL_CONFIG_PATH: ${MEMCACHE_CONFIG_DIR}/mmc-local.conf` on the
  worker and use the same path for its file. Supply `MEMCACHE_CONFIG_DIR`
  via the host input or the shell. Redefining that variable in the worker
  can point the service at a different file and is rejected for unbound paths.
- Pool Config and its Copy button show the file or labeled template overrides.
  Use `content` for Mooncake JSON to keep nested values and types. Fill in
  placeholders before saving files by hand. The shell helper requires any
  missing values at runtime. Markdown uses the same file text. In JSON,
  `pd_launch.steps.config[]` supplies `file_content`, `format`, optional
  `default_path` and the source template name for overrides. The executable
  `command` remains available. Existing-pool checks only expose commands.
- `pd_launch.pool_service` lists the pool's own processes in startup order. Each entry runs
  `command` on one declared `host`. Use `ready_when` to show the expected readiness signal.
  For a standalone Memcache LocalService, set `memcache_config` to the ID of a pool configuration on that host
  and `memcache_storage` to `dram` or `ssd`. The command checks and exports that file as `MMC_LOCAL_CONFIG_PATH`.
  The storage rules apply separately to the embedded client and each standalone provider on the same host.
  Existing-pool checks include provider endpoints and readiness instructions.
  Set `pd_launch.memcache_client_only: true` with `memcache_storage: dram` when embedded clients must contribute
  zero capacity. This requires an explicit zero DRAM size (for example `0`, `0GB`, or `0.0GB`)
  and, when present, zero HBM size. Limits such as
  `max.dram.size` still allow the nonzero ceiling specified by the SDK.
- An operating point can override `memcache_storage`, `container`, `pool_config`, or `pool_service` under its own
  `pd_launch` to offer DRAM and SSD setups for the same topology. Container properties merge. Lists are replaced.

Select the host, file, service or process when a step has several. Copy
includes the environment, any required read-only configuration checks and the displayed
command. Markdown and the JSON `pd_launch.steps` list the same commands.

The JSON rendering includes `pd_launch` and per-role
`node_commands[].processes[]`. Use a node's `command/argv` to start all its
processes, or a process's `command/argv` to start one. `serve_argv` exposes
the model arguments for inspection. Run the commands in the indicated existing
containers. Site bindings entered in the builder stay out of shared URLs.

Model-specific pool presets belong in the Ascend source's `recipes/overlays/`
directory. Recipes loads them with its normal source lock. Run
`pnpm test:ascend-pools` to check the launch renderer and exports.

### Router ports in PD presets

Set `router_port` on a `pd_cluster` preset to choose its client-facing port
(1–65535). A point inherits the preset's port unless it supplies its own.
The router, cURL and Bench use this port. Readers can override it in the
Cluster env panel. Configure the Prefill and Decode HTTP ports separately.

JSON exposes the configured port as `router.port` and uses `$ROUTER_PORT` in
command templates. Markdown sets the default in router and registration commands.

## JSON POST clients

`client` supplies the non-Omni builder's cURL and Bench examples, including
checkpoint-specific instruction text or a custom JSON POST endpoint.
The builder uses the declaration first. When it is omitted, serving arguments
and the selected model identify chat, embeddings or reranking examples.
Unidentified pooling tasks leave the example buttons disabled. Omni recipes
use `omni.tasks` and cannot also declare `client`.

The object has exactly three required fields:

- `endpoint`: an absolute path on the selected server, such as `/v1/rerank`.
  It cannot include a scheme, hostname, query string or fragment.
- `request_body`: a non-empty JSON object, excluding a top-level `model` key.
  The renderer injects the selected variant's model id. All other values stay
  literal: include the complete instruction, query prefix, document labels and
  suffixes required by the checkpoint. This is data, with no placeholder or
  model-name substitution inside strings.
- `benchmark`: `{ backend, dataset_name, args? }`. The first two are non-empty
  strings; `args` is an optional array of individual argument tokens for
  `vllm bench serve`. The renderer supplies `--model`, `--host`, `--port`,
  `--endpoint`, `--backend` and `--dataset-name`. Do not repeat them in `args`
  (including `--flag=value` spellings); `--base-url` and dataset-name aliases
  are reserved too. Set `--served-model-name` on the server, never in benchmark
  `args`, so the verification request and benchmark use the same model name.
  No arbitrary benchmark executable is accepted.

The builder, static JSON renderings and query-based JSON/Markdown share one
client renderer. Opt-in JSON renderings add
`clients: { endpoint, model_id, host, port, verify_command, benchmark_command }`;
Markdown adds Verify and Benchmark sections. The cURL command fails on HTTP
errors and quotes JSON without expanding shell variables in request data.
The benchmark uses its declared workload; a synthetic throughput run is not
an accuracy measurement.

Client targets follow the existing deployment routing: PD and routed KV-store
use the router; a routerless KV-store uses its engine; multi-node uses the head;
single-node uses the local server. The interactive Endpoints controls override
host and port from browser-local storage. Shared links do not carry those
overrides: static JSON and query-based JSON/Markdown use the deployment's
default client target. Editing these controls does not change the server's
launch port. No client host/port query parameters are introduced.

## VRAM formula

`vram_minimum_gb = ceil(weights_GB × 1.2)`, where `weights_GB` is the size of
the weights vLLM loads onto the GPU, measured from the checkpoint rather than
derived from `parameter_count` (names round, and quantized checkpoints often
keep some layers at higher precision). For most checkpoints that is
`total_size` in `model.safetensors.index.json`, or the size of the single
`model.safetensors`:

```bash
curl -sL "https://huggingface.co/<org>/<repo>/resolve/main/model.safetensors.index.json" \
  | python3 -c "import json,sys; print(json.load(sys.stdin)['metadata']['total_size']/1e9)"
```

Leave out weights that stay in host memory (Qwen4's N-gram tables). Count every
MoE expert: inactive experts still live in VRAM. For a checkpoint that isn't
published yet, estimate with bytes per parameter (bf16 2, fp8/int8 1, 4-bit 0.5)
and replace the estimate once it is.
