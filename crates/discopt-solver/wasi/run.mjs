#!/usr/bin/env -S node --no-warnings
// Run a wasm32-wasip1 program under Node's WASI, with the whole file system mounted.
// There is no working directory, so paths must be absolute.
// Cargo's runner for that target (.cargo/config.toml); needs Node 20 or later.
import { readFile } from "node:fs/promises";
import { WASI } from "node:wasi";

const [, , module, ...args] = process.argv;
const wasi = new WASI({
  version: "preview1",
  args: [module, ...args],
  env: process.env,
  preopens: { "/": "/" },
});
// Not Node's functions themselves: V8 calls those straight from optimised wasm, and a garbage
// collection that starts in one (`fd_write`) crashes on that frame (SIGSEGV in
// `CommonFrame::IterateTurbofanOptimizedFrame`, Node 22.24).
const imports = Object.fromEntries(
  Object.entries(wasi.getImportObject()).map(([space, functions]) => [
    space,
    Object.fromEntries(Object.entries(functions).map(([name, f]) => [name, (...a) => f(...a)])),
  ]),
);
const { instance } = await WebAssembly.instantiate(await readFile(module), imports);
process.exitCode = wasi.start(instance);
