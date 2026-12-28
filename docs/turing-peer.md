# RTX 20-series card as an expert peer for an RTX 30-series card

Experimental. Tested on one PC, with one model and one quantization: Qwen4-35B-A3B UD-Q4_K_M.

> **My 2080 Ti is not stable (28 December 2026).** Two continuous runs ended in an NVIDIA Xid fault after 18-19 minutes. A separate
> memory test without any Basalt code also caught this card reading wrong data, so the card itself is the most likely cause. See
> [Stability](#stability). Do not run the pair unattended until this is settled.

The model does not fit in a 10 GB RTX 3080. Basalt normally keeps the remaining experts in system RAM. Here they live in the
VRAM of an old RTX 2080 Ti instead, and the 2080 Ti computes them itself.

| | RTX 3080 (main) | RTX 2080 Ti (peer) |
|---|---|---|
| Holds | dense layers, K/V cache, drafter, the 32% most used experts | the other 68% of the experts |
| Computes | everything except the peer's experts | its own experts, for the prompt and for decode |

## Results

The first table uses the fixtures of `basalt-bench --community` (66K context, int8 K/V, DFlash 2 on, one request at a time,
350 W / 280 W), so it can be compared with the [community runs](community.md). It was run with this Q4_K_M pack, not the NVFP4 pack
that most community runs use. Two runs each. The RAM caps are container limits. Prompt speed is the engine's own count, as in the
community table; measured from outside, the 16K prompt runs at 5,993-6,071, 4,929-4,931 and 5,362-5,375 tok/s.

| tok/s | 3080 alone, 30 GB cap | 3080 + 2080 Ti, 12 GB cap | 3080 + 2080 Ti, 30 GB cap |
|---|---|---|---|
| Decode, all three together | 243-245 | **267-268** | 271-286 |
| Decode, structured | 304-306 | **343-352** | 353-358 |
| Decode, conversation | 144-145 | **159-171** | 177-178 |
| Decode, prose | 135-139 | **144-148** | 144-147 |
| Prompt, 16K | 6,072-6,153 | 5,448-5,453 | 6,260-6,277 |
| Prompt, 64K | 6,364-6,391 | 5,672-5,688 | 6,417-6,422 |

All of these runs had a limit of 8 CPUs on the container. The 3080 alone depends more on the CPU, so it was measured again with 18
threads: 238-247 all together, 306-311 structured, 147-155 conversation, 137-138 prose, and the same prompt speeds. That is within the
noise here. On my own set of 18 prompts the limit cost it 4-6%.

About 93% of the drafts are accepted in the structured test and 60-67% in the other two, which is why it is so much faster.

My own prompts, which gain more or less depending on how much of their work would otherwise fall to the CPU:

| | 3080 alone, 30 GB cap, 40K context | 3080 + 2080 Ti, 12 GB cap, 256K context |
|---|---|---|
| System RAM taken | ~25 GB | ~8 GB |
| Decode, Vietnamese chat | 112-114 tok/s | ~112 tok/s |
| Decode, short code answer | 147-155 tok/s | ~235 tok/s |
| Decode, table | 142-156 tok/s | ~174 tok/s |
| Decode after a 32K prompt | 120-124 tok/s | 145-165 tok/s |
| Prompt, 32K | 6,368-6,508 tok/s | 5,332-5,339 tok/s |

Time to first token of the pair at a 12 GB cap, in seconds. "Before" is the same binary with `--exp peer_share=0`: the peer holds
experts and computes them for decode only.

| Prompt | Before | After | Runs |
|---|---|---|---|
| 4K | 4.45 | 1.15-1.17 | ABBA, 2 each |
| 16K | 5.90-5.98 | 3.30-3.31 | ABBA, 2 each |
| 32K | 10.05-10.14 | 6.03 | ABBA, 2 each |
| 64K | 18.4-18.5 | 11.7 | ABBA, 2 each |
| 120K | 39.7 | 22.1 | 1 each |
| 240K | 115.9 | 48.0 | 1 each |

Follow-up messages in a chat that is already cached:

| New tokens typed | Before | After |
|---|---|---|
| 20 | 0.09-0.14 | 0.10-0.11 |
| 100 | 1.93-2.12 | 0.17-0.27 |
| 300 | 2.71-2.91 | 0.21-0.23 |
| 1,000 | 3.44-3.64 | 0.40-0.41 |
| 3,000 | 4.07-4.15 | 0.82-0.83 |

RAM caps: 10 GB is close to 12 GB (32K prompt 6.15 s, one run). Before this work, 8 GB already broke down because experts had to be
read from the SSD.

## Test machine

| Part | Detail |
|---|---|
| CPU | Intel Core i5-14600K, limited to 150 W, no AVX-512 |
| RAM | 64 GB DDR5 (4 x 16 GB Apacer) running at 4200 MT/s, 58 GB/s measured read |
| Model SSD | KIOXIA Exceria Plus G3 2 TB, PCIe 4.0 x4, about 3.6 GB/s measured (3 MB blocks) |
| Main GPU | RTX 3080 10 GB, PCIe 4.0 x8, 350 W |
| Peer GPU | RTX 2080 Ti modded to 22 GB, eGPU dock at PCIe 3.0 x4, about 3.3 GB/s measured, 280 W, own power supply, memory overclocked from 6,800 to 8,000 MHz |
| Software | Ubuntu 24.04, kernel 7.0, NVIDIA driver 595.99.02, CUDA 13.0 |

The driver runs with the [gpu-unlock](https://github.com/Zagitta/gpu-unlock) patch, so a stock RTX 3080 may give different numbers.
RAM speed matters mostly for the 3080 alone. SSD speed matters for loading and for the first seconds of a new prompt, because the
n-gram table is read from the drive in many small random reads.

## Build and run

```sh
cmake -S . -B build -G Ninja -DCMAKE_BUILD_TYPE=Release -DCMAKE_CUDA_ARCHITECTURES=86 \
      -DPEER_TURING=ON -DBASALT_MODELS=qwen4exp
cmake --build build

# the pack: a GGUF plus the DFlash 2 drafter (about 40 GB written)
python3 tools/convert/convert.py --gguf Qwen4-35B-A3B-UD-Q4_K_M-00001-of-00002.gguf --mmproj mmproj-BF16.gguf --compat-bf16 \
      --name "Qwen4-35B-A3B UD-Q4_K_M" --out Qwen4-35B-A3B-UD-Q4_K_M.basalt
python3 tools/convert/convert.py --drafter DFLASH2_FOLDER --into Qwen4-35B-A3B-UD-Q4_K_M.basalt --undo-dir undo

# little system RAM: share prompt chunks of any size with the peer
bin/basalt serve Qwen4-35B-A3B-UD-Q4_K_M.basalt --gpu 0,1 --gpu-mode peer --kv int8 --max-context 262144 \
      --prefill 16384 --exp peer_smin=20000 --exp peer_head=4096
```

GPU 0 must be the 30-series card (`CUDA_DEVICE_ORDER=PCI_BUS_ID` helps). The 12 GB figure comes from running the engine in a
container with `--memory 12g --memory-swap 12g`; it then keeps no RAM copy of the peer's experts by itself.

With about 30 GB of RAM to spare, leave out the last line of flags. Long chunks are then faster from RAM, and sharing them makes a
32K prompt slower (6.70 s instead of 5.40 s).

| Switch | Default on a Turing peer | Effect |
|---|---|---|
| `--exp peer_share=0` | on | the peer computes no prompt experts |
| `--exp peer_smin=N` | the engine's limit | chunks of N tokens or more are streamed to the main card instead of shared |
| `--exp peer_head=N` | 0 | first chunk of N tokens, so the n-gram rows of the rest are read meanwhile |

## How the prompt path was made faster

Each step was measured before the next one was chosen.

1. **Kernels for `sm_75`.** The prompt kernels from jackhax's branch run on the 2080 Ti. They are about 1.75 times slower than on the
   3080, so compute was not the main limit. The cable was.
2. **Sum on the peer.** The peer used to return one row per expert and token, about 209 MB per layer for a 4K chunk. It now adds the
   weighted rows and returns one per token, about 41 MB. 4K went from 2.43 s to 1.61 s.
3. **Smaller transfers.** Experts are read in place instead of copied, and sums return as BF16 instead of FP32.
   16K went from 5.49 s to 4.42 s.
4. **Overlap.** Receive, compute and return ran one after another. They now run at the same time on different token blocks.
   32K went from 7.85 s to 6.47 s.
5. **Batching.** Experts are ordered by row count and run in batches of up to 64, so less padding is computed.
6. **Short first chunk.** The n-gram table reads of the remaining prompt start while the first chunk computes.

What did not help: splitting into token blocks before step 4 made 16K slower (4.40 s to 5.60 s at eight blocks), and sharing long
chunks when there is enough RAM is slower than streaming them.

## Is the output still right?

- `prefill_mmq_tiles_test`: the 2080 Ti matches the 3080 bit for bit, 1,461 of 1,461 rows.
- `peer_share_parity` and `turing_mma_parity` pass on the 2080 Ti.
- Against llama.cpp with the same GGUF, 597 positions of three 4K prompts, same top choice: 3080 alone 488, pair without sharing 496
  and 502, pair with sharing 506 and 491. The new path is within the noise that was already there.
- A secret code hidden in long prompts was found in every run.

## Stability

Passed on the pair at a 12 GB cap: images, tool calls, reasoning, two requests at once, a chat of 202K tokens, the disk cache, and 20
reloads in a row.

Failed: two continuous runs, both with a Xid fault on the 2080 Ti in the kernel that computes experts during decode.

| Run | Memory clock of the 2080 Ti | Fault after | Good requests before it |
|---|---|---|---|
| 1 | 8,000 MHz (overclocked) | 19 min | 527 |
| 2 | 6,800 MHz (stock) | 18 min | 498 |

A GPU core dump from run 2 showed 32-byte blocks of wrong data in a thread's local memory. A small CUDA test with no Basalt code, which
only fills memory and reads it back under load, then caught the same card returning 8,056 wrong values in one pass after 388 seconds
(one event so far). The wrong blocks were intact data that belong to another address. The RTX 3080 ran the same test at the same time
for 9 minutes without an error.

So the fault does not need this engine to happen. The same test was then repeated on the 2080 Ti alone, changing one group of things
at a time, and it kept failing:

| Setup | Wrong reads |
|---|---|
| eGPU dock, own power supply, gpu-unlock | 14 bursts in 20 minutes |
| same, 1,500 MHz core, 250 W, memory lowered to 6,000 MHz | 3 bursts in 7 minutes, first after 5 |
| inside the PC at PCIe 3.0 x8, the PC's power supply, gpu-unlock | 5 bursts in 11 minutes |
| inside the PC, no gpu-unlock (FP16 speed confirmed at the stock level) | first after 5 minutes, 6 large bursts in about 11 minutes, then lasting errors in memory |

That leaves the card itself, a 2080 Ti modded to 22 GB, as the most likely cause.

A card that reads wrong data can also give wrong output without crashing. The speed tables above are from runs that finished, but the
checks of the output below should be repeated on a healthy card.

## Limits

- Only Qwen4-35B-A3B UD-Q4_K_M was measured. Other models and quantizations may work, but were not tried.
- Linux only.
- A dense model has no experts to share, so it gains nothing here.

## Credits

- [jesdga95/basalt](https://github.com/jesdga95/basalt) by Jesús Gulfo: the engine.
- [KurrynDev13/Basalt-Ada](https://github.com/KurrynDev13/Basalt-Ada) and whiteh4cker-tr's Basalt-Ampere: the RTX 40 and RTX 30 ports.
  The Basalt-Ampere repository could not be reached on 28 December 2026, so this repository starts from a copy of its
  v0.9.0-ampere.6 source, without the release workflow.
- jackhax: Turing peer support ([PR #4680](https://github.com/jesdga95/basalt/pull/4680)) and the first prompt sharing work
  (branches `pr2-turing-prompt` and `pr3-peer-share-tuning` of [jackhax/basalt](https://github.com/jackhax/basalt)).
- The changes from "the peer sums its expert rows" onward were written and measured with Claude Code on the machine above.
