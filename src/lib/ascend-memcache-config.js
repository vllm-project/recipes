// These scripts run inside the selected image, where the SDK and site INIs live.
// Paths and overrides are passed as argv, outside the quoted Python heredoc.
export const createMemcacheConfig = String.raw`import os, re, sys, tempfile
from importlib.util import find_spec
from pathlib import Path

destination, template_name, *settings = sys.argv[1:]
target = Path(destination)
if target.exists() or target.is_symlink():
    sys.exit(f"{target} already exists. Use the existing pool or choose a new configuration directory.")
source = None
lines = []
if template_name != "-":
    directory = os.getenv("MEMCACHE_TEMPLATE_DIR")
    if not directory:
        sdk = find_spec("memcache_hybrid")
        if not sdk or not sdk.submodule_search_locations:
            sys.exit("Set MEMCACHE_TEMPLATE_DIR to the configuration directory shipped with this image.")
        directory = Path(next(iter(sdk.submodule_search_locations))) / "config"
    source = Path(directory) / template_name
    with source.open(newline="") as template:
        lines = template.readlines()
updates = dict(value.split("=", 1) for value in settings)
if any("\n" in value or "\r" in value for value in updates.values()):
    sys.exit("Memcache settings must be single-line values.")
seen = set()
for i, line in enumerate(lines):
    match = re.match(r"^([ \t]*)([\w.-]+)([ \t]*=[ \t]*)", line)
    if not match or match[2] not in updates:
        continue
    key = match[2]
    if key in seen:
        sys.exit(f"{source}: duplicate setting {key}")
    seen.add(key)
    lines[i] = line[:match.end()] + updates[key] + "\n"
if lines and not lines[-1].endswith("\n"):
    lines[-1] += "\n"
lines.extend(f"{key} = {value}\n" for key, value in updates.items() if key not in seen)
target.parent.mkdir(parents=True, exist_ok=True)
with tempfile.NamedTemporaryFile(mode="w", newline="", dir=target.parent) as ready:
    ready.writelines(lines)
    ready.flush()
    os.link(ready.name, target)  # publish only a complete file, never replace an existing one
print(f"Created {target}")`;

export const checkMemcacheEndpoints = `import socket, sys
from pathlib import Path
from urllib.parse import urlsplit

keys = ("ock.mmc.meta_service_url", "ock.mmc.local_service.config_store_url")
for name in sys.argv[1:]:
    config = Path(name)
    values = {}
    for line in config.read_text().splitlines():
        key, sep, value = line.partition("=")
        key = key.strip()
        if sep and key in keys:
            if key in values:
                sys.exit(f"{config}: duplicate {key}")
            values[key] = value.strip()
    for key in keys:
        value = values.get(key, "")
        uri = urlsplit(value if "://" in value else "//" + value)
        if not uri.hostname or not uri.port:
            sys.exit(f"{config}: missing host or port for {key}")
        with socket.create_connection((uri.hostname, uri.port), timeout=5):
            print(f"{config}: {key} reachable at {value}")`;
