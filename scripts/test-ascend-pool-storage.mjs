import assert from "node:assert/strict";
import { spawnSync } from "node:child_process";
import fs from "node:fs";
import os from "node:os";
import path from "node:path";
import { test } from "node:test";
import { memcachePdPreset } from "./fixtures/ascend-pool.mjs";
import { renderAscendPoolLaunch, validateAscendPoolLaunch } from "../src/lib/ascend-pool-launch.js";

const storage = "ock.mmc.local_service.storage.enabled";
const force = "ubsio.standalone.force_new_disk";

// Step-5-Preview's DRAM client omits storage.enabled. GLM5.3 explicitly sets
// it to false and uses max.dram.size instead of a per-node HCOM endpoint.
const step5 = [
  "ock.mmc.meta_service_url = tcp://192.0.2.1:5000",
  "ock.mmc.local_service.config_store_url = tcp://192.0.2.1:6000",
  "ock.mmc.log_level = info",
  "ock.mmc.local_service.world_size = 256",
  "ock.mmc.local_service.protocol = device_urma",
  "ock.mmc.local_service.dram.size = 64GB",
  "ock.mmc.local_service.hcom_url = tcp://192.0.2.2:27000",
].join("\n") + "\n";
const glm = step5.replace("device_urma", "device_rdma").replace("64GB", "40GB")
  .replace("ock.mmc.local_service.hcom_url = tcp://192.0.2.2:27000", "ock.mmc.local_service.max.dram.size = 1024GB\n" + storage + " = false");

function environment(t) {
  const dir = fs.mkdtempSync(path.join(os.tmpdir(), "pool guard-"));
  t.after(() => fs.rmSync(dir, { recursive: true, force: true }));
  fs.writeFileSync(path.join(dir, "vllm"), "#!/bin/sh\necho worker-started\n", { mode: 0o755 });
  if (process.platform === "win32") fs.writeFileSync(path.join(dir, "python3"), '#!/bin/sh\nexec python "$@"\n');
  const bash = process.platform === "win32" ? path.join(process.env.ProgramFiles, "Git/bin/bash.exe") : "bash";
  const run = (command) => {
    const result = spawnSync(bash, ["-c", command], { encoding: "utf8", timeout: 10000,
      env: { ...process.env, PATH: dir + path.delimiter + process.env.PATH } });
    assert.ifError(result.error);
    return result;
  };
  return { dir: dir.replaceAll("\\", "/"), run };
}

function presetFor(mode, sharedConfig = false) {
  const preset = memcachePdPreset(sharedConfig);
  if (mode !== undefined) preset.pd_launch.memcache_storage = mode;
  return preset;
}

function render(dir, preset) {
  validateAscendPoolLaunch(preset, { brand: "Huawei", gpu_count: 16 });
  return renderAscendPoolLaunch({ preset, poolInputs: { MEMCACHE_CONFIG_DIR: dir, HOST_PD0: "127.0.0.1" },
    proxy: { script: "proxy.py" }, selectedConnector: "mooncake_ascend",
    build(role) {
      const lane = preset.roles[role];
      return { argv: ["vllm", "serve", "test-model", ...lane.args],
        env: { MMC_LOCAL_CONFIG_PATH: lane.env.MMC_LOCAL_CONFIG_PATH } };
    },
  });
}

test("only Memcache presets can select an explicit storage mode", () => {
  for (const mode of ["auto", "", null, true]) {
    const preset = presetFor(mode);
    assert.throws(() => validateAscendPoolLaunch(preset, { brand: "Huawei", gpu_count: 8 }), /memcache_storage/);
  }
  for (const mode of ["dram", "ssd"]) {
    const preset = presetFor(mode);
    preset.select.kv_offload = "ascend_store_mooncake";
    assert.throws(() => validateAscendPoolLaunch(preset, { brand: "Huawei", gpu_count: 8 }), /memcache_storage/);
  }
});

test("DRAM guard accepts the documented LocalService files and checks both roles before either starts", (t) => {
  const { dir, run } = environment(t);
  const result = render(dir, presetFor("dram"));
  const [check] = result.pdLaunch.preflight;
  const [p, d] = check.paths;
  assert.equal(check.paths.length, 2);
  for (const file of check.paths) assert.equal(path.dirname(file), dir);
  fs.writeFileSync(p, step5);
  fs.writeFileSync(d, glm);
  const commands = [check.command, result.prefill.command, result.decode.command];
  for (const [i, command] of commands.entries()) {
    const ok = run(command);
    assert.equal(ok.status, 0, ok.stderr);
    if (i) assert.match(ok.stdout, /worker-started/);
  }
  for (const file of [p, d]) {
    const before = fs.readFileSync(file, "utf8");
    fs.writeFileSync(file, before + force + " = true\n");
    for (const command of commands) {
      const stopped = run(command);
      assert.equal(stopped.status, 1, stopped.stderr);
      assert.ok(stopped.stderr.includes(path.basename(file)));
      assert.doesNotMatch(stopped.stdout, /worker-started/);
    }
    assert.equal(fs.readFileSync(file, "utf8"), before + force + " = true\n");
    fs.writeFileSync(file, before);
  }
});

test("DRAM preflight rejects ambiguous, disk-backed, unknown and missing LocalService files", (t) => {
  const { dir, run } = environment(t);
  const [check] = render(dir, presetFor("dram", true)).pdLaunch.preflight;
  assert.equal(check.paths.length, 1, "the shared P/D config is checked once");
  const [file] = check.paths;
  assert.equal(path.dirname(file), dir);
  assert.equal(fs.existsSync(file), false);
  const missing = run(check.command);
  assert.equal(missing.status, 1, missing.stderr);
  for (const text of ["", storage + "=false", "ock.mmc.meta_service_url=tcp://localhost:5000",
    step5 + storage + "=true", step5 + storage + "=off", glm + "\n" + storage + "=false",
    step5 + storage.toUpperCase() + "=true", step5 + "UBSIO.STANDALONE.FORCE_NEW_DISK=true",
    step5 + force + "=unknown", step5 + force + "=false\n" + force + "=false",
    step5 + "ubsio.disk.path=/dev/loop0", glm + "\nubsio.mem.size_in_gb=10",
    step5 + "include=/etc/other.conf", "[local]\n" + glm, step5 + "setting without equals",
    step5.replace("64GB", "unknown"), step5.replace("device_urma", "unknown")]) {
    fs.writeFileSync(file, text);
    const result = run(check.command);
    assert.equal(result.status, 1, text);
    assert.ok(result.stderr.includes(path.basename(file)));
    assert.equal(fs.readFileSync(file, "utf8"), text);
  }
  const embedded = step5.replace("64GB", "0GB") + force + " = false";
  fs.writeFileSync(file, embedded);
  assert.equal(run(check.command).status, 0);
  assert.equal(fs.readFileSync(file, "utf8"), embedded);
});

test("unspecified and explicit SSD both retain the existing disk reuse guard", (t) => {
  const { dir, run } = environment(t);
  const [existing] = render(dir, presetFor()).pdLaunch.preflight;
  const [ssd] = render(dir, presetFor("ssd")).pdLaunch.preflight;
  assert.deepEqual(ssd, existing);
  for (const file of ssd.paths) fs.writeFileSync(file, glm);
  assert.equal(run(ssd.command).status, 1, "a DRAM-only file cannot opt out through SSD mode");
  const safe = storage + "=true\nubsio.disk.path=/dev/loop0\n" + force + "=false\n";
  for (const file of ssd.paths) fs.writeFileSync(file, safe);
  const ok = run(ssd.command);
  assert.equal(ok.status, 0, ok.stderr);
  for (const file of ssd.paths) assert.equal(fs.readFileSync(file, "utf8"), safe);
});

test("a colocated live-only Decode starts without a cache file; Prefill still rejects unsafe SSD reuse", (t) => {
  const { dir, run } = environment(t);
  const preset = presetFor("ssd"), decode = preset.roles.decode;
  const live = JSON.parse(decode.args[1]);
  decode.args[1] = JSON.stringify({ kv_connector: "MultiConnector", kv_role: live.kv_role,
    kv_connector_extra_config: { connectors: [live] } });
  delete decode.instances[0].lookup_id;
  const result = render(dir, preset);
  const [check] = result.pdLaunch.preflight;
  const file = dir + "/mmc-local-p.conf";
  assert.deepEqual(check.paths, [file]);
  const unsafe = force + "=true\n";
  fs.writeFileSync(file, unsafe);
  for (const command of [check.command, result.prefill.command]) {
    const blocked = run(command);
    assert.equal(blocked.status, 1, blocked.stderr);
    assert.doesNotMatch(blocked.stdout, /worker-started/);
  }
  assert.equal(fs.readFileSync(file, "utf8"), unsafe);
  const independent = run(result.decode.command);
  assert.equal(independent.status, 0, independent.stderr);
  assert.match(independent.stdout, /worker-started/);
  fs.writeFileSync(file, force + "=false\n");
  const allowed = run(result.prefill.command);
  assert.equal(allowed.status, 0, allowed.stderr);
  assert.match(allowed.stdout, /worker-started/);
});
