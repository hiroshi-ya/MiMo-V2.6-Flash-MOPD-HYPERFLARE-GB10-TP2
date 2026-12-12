---
license: mit
pipeline_tag: image-text-to-text
tags:
  - hyperflare
  - flare
  - mimo-v2.6-flash-mopd
  - sm121
  - gb10
  - long-context
  - tensor-parallel
  - image-text-to-text
base_model:
  - XiaomiMiMo/MiMo-V2.6-Flash-MOPD
---

# MiMo-V2.6-Flash-MOPD HYPERFLARE — TP2, GB10

A prepared [Hyperflare](https://github.com/NVIDIA/hyperflare-inference) (at `bad1fa34`) runtime
package for **MiMo-V2.6-Flash-MOPD** running across two **DGX Sparks** (GB10 / SM121). The base checkpoint for the model is
[`XiaomiMiMo/MiMo-V2.6-Flash-MOPD`](https://huggingface.co/XiaomiMiMo/MiMo-V2.6-Flash-MOPD)
at `a4e75e0`. This package can be served with vision support, a full 1,048,576-token context, and around **4.1 million KV tokens**.

[![Static Badge](https://img.shields.io/badge/github-repo-black?style=for-the-badge&logo=github)](https://github.com/hiroshi-ya/MiMo-V2.6-Flash-MOPD-HYPERFLARE-GB10-TP2 ) &nbsp; [![Static Badge](https://img.shields.io/badge/hugging%20face-model%20card-%23FFD21E?style=for-the-badge&logo=huggingface)](https://huggingface.co/hiroshiya/MiMo-V2.6-Flash-MOPD-HYPERFLARE-GB10-TP2 )

## About Hyperflare

Hyperflare (formerly known as Flare) is [NVIDIA's open-source inference runtime](https://github.com/NVIDIA/flare-local-inference)
for local DGX and GPU systems. It is written in Rust and serves prepared, signed packages directly on the GPU using precompiled kernels and captured execution graphs, with no Python and no runtime compilation. It supports tensor-parallel serving across multiple GPUs or hosts through Orbit, verifies publisher signatures before loading, and exposes an OpenAI-compatible API. The same packages run from a container image or from the `flare` executable
installed through the signed APT repository.

## Throughput measurements

You can find some [`llama-benchy`](https://github.com/eugr/llama-benchy) results generated on a dual Asus GX10 setup in [BENCH.md](BENCH.md).

## How to serve

Prerequisites:

1. A relatively new pair of `rustc` and `cargo` (if you want to build `flare` from source).
2. Two DGX Sparks (FE or variants) connected via ConnectX7. For this package, tensor parallel cannot be set to 4; if you need TP=4, you must export your own package (see [Reproduction](#reproduction)).
3. At least ~180 GiB of available storage space: `flare` needs about 10 GiB to compile, and this package is about 177 GiB.
4. A way to download large files from huggingface.
5. Working Nvidia driver (R580 or later) on both nodes.

### Package properties


| Model                | MiMo-V2.6-Flash-MOPD                |
| -------------------- | ----------------------------------- |
| license              | mit                                 |
| architecture         | sm_121                              |
| context              | 1,048,576 tokens                    |
| prefill chunk        | 4,096 tokens                        |
| concurrency          | 4 requests · 2 ranks                |
| default output limit | remaining context                   |
| vocabulary           | 152,576                             |
| cache histories      | continuation state, paged key value |
| speculation          | widths 1, 8                         |

> [!NOTE]
> CUDA runtime and NCCL are not required for serving. `flare`'s cross-node parallelism runs directly on RoCE.

### Obtain `flare`

You can obtain the latest release from [here](https://github.com/NVIDIA/hyperflare-inference/releases). However, Hyperflare is evolving rapidly, and there may be breaking changes between releases. If the latest release does not work for you, you may compile a known working version from source.

Install the following build dependencies on both nodes:
```console
# apt install build-essential cmake ninja-build pkg-config protobuf-compiler libssl-dev python3-dev liburing-dev libibverbs-dev
```
If on Fedora:
```console
# dnf install @development-tools cmake ninja-build pkgconf-pkg-config protobuf-compiler openssl-devel python3-devel liburing-devel rdma-core-devel libnl3
```

Then, on one node:
```console
$ git clone https://github.com/NVIDIA/hyperflare-inference
$ cd hyperflare-inference
$ git checkout bad1fa34 # in case a breaking change happens
$ cargo build --release --manifest-path flare-cli/Cargo.toml
```
After a successful compilation, the `flare` executable binary will be generated in `hyperflare-inference/flare-cli/target/release/`. You can either compile from source again on your second node, or simply copy the executable binary over there if both nodes are running the same Linux distribution.

### Obtain this model package
If you have the `hf` CLI tool:
```console
$ hf download hiroshiya/MiMo-V2.6-Flash-MOPD-HYPERFLARE-GB10-TP2 \
    --revision gb10 \
    --local-dir /your/desired/path/
```
> [!IMPORTANT]
> You have to specify `--revision` because the `main` branch of this repo does not include the model.

If you do not have `hf`, `flare` itself comes with a `download` function:
```console
$ flare download hiroshiya/MiMo-V2.6-Flash-MOPD-HYPERFLARE-GB10-TP2@gb10
```

The `gb10` branch (in the huggingface repository) contains the Hyperflare core that was exported via `ignition`:
```console
$ ignition export XiaomiMiMo/MiMo-V2.6-Flash-MOPD \
  --ranks        2 \
  --rendezvous   $HOST:$PORT \
  --gpus         0 \
  --max-concurrency 4 \
  --mtp-draft-tokens 7
```

If you are not using a shared storage between two nodes, I recommend that you only download the full weights on one node and let `flare` handle the model copy for you since the worker node only needs the `rank-1` weights in its local storage. However, `flare` **will not** copy the `publisher.json` over, so you will have to manually copy/download that file.

### Connect your DGX Sparks
If you have not done so, connect your DGX Sparks with a QSFP-56 cable to utilize the 200 GbE ConnectX-7. After you plug in the cable, properly configure your RoCE setup. Refer to Nvidia's [guide](https://build.nvidia.com/spark/connect-multiple-sparks/overview) if you don't know how to.

> [!NOTE]
> CUDA runtime and NCCL are not required for serving. `flare`'s cross-node parallelism runs directly on RoCE.

### Serve
Verify the existence of the model:
```console
$ export $MODEL_PATH= # if using /a/customized/path
$ flare inspect $MODEL_PATH
$ # flare inspect XiaomiMiMo/MiMo-V2.6-Flash-MOPD # if you downloaded the model using `flare download`
```

Then, start the head node:
```console
$ export HEAD_IP=       # IP address of your head node
$ export HEAD_PORT=     # which port to use for head-worker communication
$ export SERVER_IP=     # IP address of your serving address
$ export SERVER_PORT=   # Port of your serving address
$ export MODEL_PATH=    # /path/to/MiMo-V2.6-Flash-MOPD-HYPERFLARE-GB10-TP2
$ flare run $MODEL_PATH \
    --publisher-keys $MODEL_PATH/publisher.json \
    --rendezvous $HEAD_IP:$HEAD_PORT \
    --host $SERVER_IP \
    --port $SERVER_PORT \
    --rank 0 \
    --gpus 0
```

After that, start the worker node:
```console
$ export HEAD_IP=       # IP address of your head node
$ export HEAD_PORT=     # which port to use for head-worker communication
$ flare run \
    --publisher-keys $MODEL_PATH/publisher.json \
    --rendezvous $HEAD_IP:$HEAD_PORT \
    --rank 1 \
    --gpus 0
```

Without specifying model's path on the worker node, `flare` will copy the `rank-1` weights to your worker node for you. You still need to download the `publisher.json` file on your worker node if you have never run a model published by `hiroshiya` on your worker node before.

When serving for the first time, `flare` will ask you if you trust the publisher (on both nodes). After you trust the publisher, `flare` will generate/update the `trust.toml` in `~/.config/flare/` by default, and the `--publisher-keys` argument will no longer be needed in the future.

After the server is ready:

```console
$ curl http://$SERVER_IP:$SERVER_PORT/v1/models # check if alive
$ curl http://$SERVER_IP:$SERVER_PORT/v1/chat/completions \
  -H "Content-Type: application/json" \
  -d '{
    "model": "XiaomiMiMo/MiMo-V2.6-Flash-MOPD",
    "messages": [
      {"role": "user", "content": "hi how are you"}
    ]
  }'
```

## Reproduction

The `mimo-v2.6-flash-mopd` recipe has been merged to `hyperflare-recipes@cf17a4e`:

```console
$ git clone https://github.com/local-inference-lab/hyperflare-recipes
$ cd hyperflare-recipes
$ uv sync --extra test
$ .venv/bin/ignition export -h # check if `mimo-v2.6-flash-mopd` is available
$ . .venv/bin/activate # activate venv

$ # on the head node:
$ ignition export XiaomiMiMo/MiMo-V2.6-Flash-MOPD \
  --ranks        2 \
  --rendezvous   $HOST:$PORT \
  --gpus         0 \
  --max-concurrency 4 \
  --mtp-draft-tokens 7

$ # on the worker node:
$ ignition join $HOST:$PORT --rank 1 --ranks 2
```

For a TP=4 (quad DGX Sparks) setup, pass `--ranks 4` instead of `--ranks 2`, and adjust `--rank <N>` accordingly. TP=3 is currently unsupported. If you want finer control, refer to the full argument list:
```console
$ ignition export mimo-v2.6-flash-mopd -h
```

If a breaking change makes the recipe export fail, use a known working branch instead:
```console
$ git clone https://github.com/hiroshi-ya/hyperflare-recipes.git
$ cd hyperflare-recipes
$ git switch fix-mimo
$ uv sync --extra test
```

## Credits

This repository is a packaging, validation, and publication effort only. The model, runtime, base recipes, kernels, and benchmark tooling are the work of others. No authorship claim is made over any upstream work, other than the migrated `mimo-v2.6-flash-mopd` recipe mentioned in [Reproduction](#reproduction).

- **Local Inference Lab and the NVIDIA Hyperflare (formerly Flare) authors and contributors** — runtime, `mimo_v2` base recipes, package format, and documentation ([`NVIDIA/hyperflare-inference`](https://github.com/NVIDIA/hyperflare-inference)).
- **MiMo V2.6 Flash MOPD** — the MiMo-V2.6-Flash-MOPD checkpoint ([`XiaomiMiMo/MiMo-V2.6-Flash-MOPD`](https://huggingface.co/XiaomiMiMo/MiMo-V2.6-Flash-MOPD)).


Packaged, validated, and published on a dual Asus GX10 setup. The package's publisher identity is a signing identity, not an authorship claim.
All credits for the model, engine, kernels, and fixes (other than the migrated `mimo-v2.6-flash-mopd` recipe mentioned in [Reproduction](#reproduction)) belong to the projects and people listed above.

## License

Weights were derived from
[`XiaomiMiMo/MiMo-V2.6-Flash-MOPD`](https://huggingface.co/XiaomiMiMo/MiMo-V2.6-Flash-MOPD), licensed under `mit`.

Hyperflare is licensed under `Apache-2.0`.