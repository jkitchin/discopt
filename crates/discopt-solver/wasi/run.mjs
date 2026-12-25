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
const { instance } = await WebAssembly.instantiate(await readFile(module), wasi.getImportObject());
process.exitCode = wasi.start(instance);
