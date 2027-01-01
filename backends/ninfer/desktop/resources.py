"""Embed the checked-out server's options and model catalog. No network access."""
from pathlib import Path
import hashlib
import json
import re
import sys

here = Path(__file__).parent
root = here.parent
source = (root / "src/serve/serve_options.cpp").read_text(encoding="utf-8")
source += "".join(p.read_text(encoding="utf-8") for p in (root / "src/product").glob("*_options.h"))
switches = set(re.findall(r'switch_option\(\w+,\s*"([\w-]+)"', source))
arguments = set(re.findall(r'(?:arg|option|flag)\s*[!=]=\s*"--([\w-]+)"', source))
options = {}


def add(key, kind, default, help_text, group):
    if key.startswith("no-") and key[3:] in switches:
        key = key[3:]
    if key == "vram-headroom-mib":
        return
    if key in switches:
        kind = "switch"
        if re.search(r"\bon\.?$", default.split(" (")[0]):
            default = "on"
    if key not in switches | arguments | {"config", "cuda-backend"}:
        raise ValueError(f"Unknown option {key}")
    options[key] = [group, kind or "flag", default, help_text]


def clean(s):
    return re.sub(r"\[([^]]+)\]\([^)]+\)", r"\1", s).replace(chr(96), "").strip()


reference = (root / "docs/server-options.md").read_text(encoding="utf-8")
for chapter in re.split("^### ", reference, flags=re.M)[1:]:
    title, *sections = re.split("^#### ", chapter, flags=re.M)
    for section in sections:
        head, body = section.split("\n", 1)
        # A following level-two heading ends the last flag in the chapter.
        body = re.split("^## ", body, maxsplit=1, flags=re.M)[0].strip()
        usage = next((line for line in body.splitlines() if "**Default**" in line), "")
        syntax, _, default = usage.partition("**Default**")
        if not usage:
            syntax, default = body.strip().splitlines()[0], "off"
        names = re.findall(r"`--([\w-]+)([^`]*)`", syntax)
        if not usage:
            names = names[:1]
        # Retain later paragraphs and multiline defaults for offline reading.
        # The short summary starts with the explanation, not the syntax line.
        paragraphs = []
        details = ""
        for paragraph in body.split("\n\n"):
            if usage and usage in paragraph:
                details = "Default " + clean(paragraph.partition("**Default**")[2])
            else:
                paragraphs.append(clean(paragraph))
        if details:
            paragraphs.append(details)
        help_text = "\n\n".join(paragraphs)
        for key, kind in names or [(head.strip("`")[2:], "")]:
            add(key, kind.strip(), clean(default).split(";")[0], help_text, title.strip())

add("vision-offload", "on|off", "off", "Move vision weights to host memory.", "Vision")
add("auto-resume", "switch", "on", "Resume a suspended model on request.", "Several models and model suspend")
add("draft-gemv-order", "switch", "off", "Fixed DFlash2 single-token reduction order.", "Speculative decoding")
add("config", "FILE", "unset", "INI or JSON files in order, one path per line.", "Network and identity")
add("cuda-backend", "auto|12|13", "auto", "CUDA backend of the portable package.", "Graphs and device clocks")
missing = switches | arguments
missing -= options.keys() | {"vram-headroom-mib"}
if missing:
    raise ValueError(f"Missing desktop argument metadata: {sorted(missing)}")
catalog = (root / "catalog/models.json").read_bytes()
resources = dict(options=options, catalog=json.loads(catalog), digest=hashlib.sha256(catalog).hexdigest(), license=(root / "LICENSE").read_text(encoding="utf-8"))
for key in ["routes", "labels"]:
    resources[key] = json.loads((here / f"{key}.json").read_text(encoding="utf-8"))
# Names use the same language order as languageIndex. A key into labels.json
# shares a translation that is also used outside the expert list.
names = json.loads((here / "option_names.json").read_text(encoding="utf-8"))
if options.keys() != names.keys():
    raise ValueError(f"Check desktop/option_names.json for {sorted(options.keys() ^ names.keys())}")
values = json.loads((here / "option_values.json").read_text(encoding="utf-8"))


def translations(key, row):
    if isinstance(row, str):
        row = [row, *resources["labels"][row]]
    if not isinstance(row, list) or len(row) != 8 or not all(isinstance(s, str) and s.strip() for s in row):
        raise ValueError(f"Expected eight translations for {key}")
    return row


# Names and command syntax can be identical. Help paragraphs must be translations.
def guidance(key, row, original):
    text = translations(key, row)
    english = {" ".join(s.split()) for s in (text[1], original)}
    for index, value in enumerate(text):
        if index != 1 and " ".join(value.split()) in english:
            raise ValueError(f"English help for {key} in language slot {index}")
    return text


for label in resources["labels"]:
    translations(label, label)

# Protocol and product names do not change with the interface language.
route_names = {"OpenAI", "Anthropic", "System One", "LoRA", "Prometheus", "llama.cpp", "MCP"}
for route in resources["routes"]:
    for label in route[3:5]:
        if label not in route_names:
            translations(label, label)

# The reference also describes conditional defaults in prose. An empty base
# means that there is no literal to put in the edit field or compare to argv.
# Only the presentation layer sees these labels.
conditional = {
    "model": "prefill-chunk rope-scaling-original-context experts-per-token expert-profile ngram-table "
             "spec loop-adapter no-ngram-table vision-min-merged host-cache-sharing",
    "adapter": "loop-passes loop-cd-ref",
    "draft": "draft-tokens draft-experts draft-confidence ngram-draft-tokens",
    "cache": "kv-capacity host-cache-mib expert-prefill-buffers progress-anchor-tokens long-anchor-spacing",
    "concurrency": "max-pending-requests prefill-stall-budget-ms device-state-slots "
                   "max-private-continuations max-shared-prefixes kv-lease-growth",
    "memory": "expert-host-mib expert-locked-mib cuda-graph-allowance-mib device-snapshot-slots",
    "preset": "post-thinking-temperature post-thinking-top-p post-thinking-top-k post-thinking-sampler",
    "disabled": "stats-port request-log-jsonl draft-tree draft-min-joint-p expert-tail-skip "
                "prefix-cache-file disk-kv-path slot-save-path gpu-clock-floor",
    "built-in": "context-cost-presets thinking-budget-message",
    "template": "preserve-thinking chat-template",
    "auto": "cuda-graph default-max-tokens max-long-anchors-per-continuation",
    "gpu": "fast-prefill-kernel",
    "thread": "expert-cpu-threads",
    "table": "ngram-hot-profile",
    "ngram": "ngram-ram-mib",
    "batch": "batch-draft-tokens",
    "console": "log-colours",
    "conditional": "lm-head-draft",
    "layer-range": "control-vector-layer-range",
    "vision": "vision-embedding-cache",
    "seed": "seed",
    "stage-layers": "stage-layers",
    "tensor-split": "tensor-split",
    "model-id": "model-id",
    "device-profile-path": "device-profile-path",
    "webui": "webui",
}
descriptions = {key: title for title, keys in conditional.items() for key in keys.split()}
fixed = {
    "on": "draft-probes prefill-a8 structured-output-instruction endpoint-anchors",
    "off": "nvfp4-w4a8-int int4-w4a8 gdn-state-fp16 disk-kv-restore disk-kv-directstorage "
           "decision-max-cot-share",
}
literals = {key: value for value, keys in fixed.items() for key in keys.split()}
# Numeric sentinels are valid arguments. Preserve the number as well as its meaning.
suffix = {
    "request-log-max-mib": "unlimited",
    "kv-page-budget": "separate",
    "decode-rounds-per-prefill": "prompt",
    "rope-yarn-factor": "rope",
}
if options.keys() != values["hints"].keys():
    raise ValueError(f"Check desktop option hints for {sorted(options.keys() ^ values['hints'].keys())}")
# Related settings can share a guide. Each option still has its own short hint.
details = {}
for group, row in values["details"].items():
    for key in group.split():
        if key not in options:
            raise ValueError(f"Unknown option in desktop help: {key}")
        if key in details:
            raise ValueError(f"Duplicate option details for {key}")
        details[key] = guidance(key, row, options[key][3])
if details.keys() != options.keys():
    raise ValueError(f"Check desktop option details for {sorted(options.keys() ^ details.keys())}")
for keys in (descriptions, literals, suffix):
    unknown = keys.keys() - options.keys()
    if unknown:
        raise ValueError(f"Unknown option names in value metadata: {sorted(unknown)}")

# Technical names keep their spelling across languages.
formats = "bf16 fp16 int8 fp8 fp32 fp8_e4m3 rk8v4 rk4v4 rk4v4-e8 rk2v4-e8 nvfp4 k8v4 bf16p sk4v4 sk4v2 sk2v2 mxfp8"
technical = {s: s.upper() for s in formats.split()}
technical.update(mtp="MTP", dmtp="DMTP", dflash="DFlash", dflash2="DFlash2", dspark="DSpark",
                 dspine="DSpine", dfly2="DFly2", eagle3="EAGLE3")
options["default-reasoning-effort"][1] = "none|off|minimal|low|medium|high|xhigh|max"
for key, option in options.items():
    _, kind, base, _ = option
    choices = {}
    if kind in {"switch", "flag"} or "|" in kind:
        for token in ("on|off" if kind in {"switch", "flag"} else kind).split("|"):
            if not token[0].islower():
                continue
            if token in technical:
                choices[token] = [technical[token]] * 8
            else:
                row = values["choices"].get(f"{key}:{token}") or values["choices"][token]
                choices[token] = translations(token, row)

    label = descriptions.get(key)
    if label:
        base = ""
    elif key in literals:
        base = literals[key]
    elif base in ("unset", "none"):
        base = ""
    elif base.startswith(("auto:", "auto (")) and "auto" in choices:
        base = "auto"
    elif key in suffix or re.match(r"^\d+ \(off\)", base):
        base, label = base.split()[0], suffix.get(key, "disabled")
    elif base not in choices and not re.fullmatch(r"-?\d+(\.\d+)?", base) and key != "host":
        raise ValueError(f"Specify a default for --{key}: {base}")

    option[2] = base
    title = translations(key, values["defaults"][label]) if label else []
    hint = guidance(key, values["hints"][key], option[3])
    option.extend([translations(key, names[key]), choices, title, hint, details[key]])
payload = json.dumps(resources, ensure_ascii=False, separators=(",", ":"))
print(f"{len(options)} server options, {len(resources['catalog']['published'])} models")
with Path(sys.argv[1]).open("w", encoding="utf-8") as out:
    print("static constexpr const char *resources[] = {", file=out)
    for start in range(0, len(payload), 3500):
        print(json.dumps(payload[start:start+3500], ensure_ascii=False) + ",", file=out)
    print("};", file=out)
