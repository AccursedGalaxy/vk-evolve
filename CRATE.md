# vk-evolve

Find out why Vulkan inference is slow in `llama.cpp` or `whisper.cpp`. Inspect Vulkan devices, read a `GGML_VK_PERF_LOGGER` log and see which patches fit your hardware and source tree.

## Install

Use Rust 1.88 or later, or download a [Linux or Windows binary](https://github.com/AccursedGalaxy/vk-evolve/releases).

```sh
cargo install vk-evolve --locked
vk-evolve doctor --json
```

## Diagnose a slow run

Set `GGML_VK_PERF_LOGGER=1` for your usual Vulkan command and save its output and errors to `vk-perf.log`. With Git installed, point `--checkout` at the source tree you used to build the runtime.

```sh
vk-evolve profile --log vk-perf.log --json
vk-evolve recommend --repo llama.cpp --checkout ./llama.cpp --profile-log vk-perf.log --json
```

For Whisper, use `--repo whisper.cpp --checkout ./whisper.cpp`. The check leaves the checkout untouched. If you only have a binary, omit `--checkout`. A hardware match alone leaves source compatibility unverified.

## Use the agent skill

The [vk-evolve skill](https://github.com/AccursedGalaxy/vk-evolve/tree/main/skills/vk-evolve) also works with stock benchmark tools. Install it separately in the project where you run your agent.

```sh
npx skills add AccursedGalaxy/vk-evolve --skill vk-evolve
```

See the [troubleshooting guide](https://accursedgalaxy.github.io/vk-evolve/docs/troubleshooting-slow-vulkan.html) for AMD Radeon, Intel Arc and handheld GPUs.
