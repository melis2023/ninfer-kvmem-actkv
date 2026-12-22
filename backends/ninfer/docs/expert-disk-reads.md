# Disk expert reads

With `--expert-residency disk` the routed experts stay in the artifact's files, and each call reads
the experts that its device cache lacks. Two options change [how those reads reach the
GPU](#how-the-experts-are-read): `--expert-mirror` spreads them over a second drive, and
`--expert-direct` lets the drive write them into device memory. Both apply to every family that has
disk experts: native Qwen MoE models, Qwen3.8-Flash-Next, Gemma 4, Flint, DeepSeek-V4.1, Inkling 2
and Mistral 5 Nano. Neither option changes a result: the experts arrive byte for byte as stored, so
tokens, log probabilities and perplexity keep their bits.

Both options require `--expert-residency disk`; startup refuses `--expert-mirror` and
`--expert-direct on` with another residency.

## How the experts are read

Eight threads read a call's missing experts into pinned host memory, up to 512 KiB at a time, and
each expert leaves for the GPU as soon as its own bytes have arrived. The threads fill one of two 8
MiB halves of that memory while the GPU copies the experts of the other. With the file in the page
cache and no drafts, halves of 64 MiB took 2.03 to 2.05 and 9.39 to 9.40 s to the first token of
4,096 and 64,000 tokens of Mistral 5 Nano on an RTX 4090 against 1.87 to 1.88 and 9.23 to 9.25 s,
1.33 to 1.77 and 6.66 to 6.70 s against 0.97 to 1.03 and 6.28 to 6.35 s on an RTX 5090, and 0.60 to
0.69 and 6.52 to 6.57 s against 0.46 to 0.49 and 5.88 to 5.89 s for 4,782 and 72,014 tokens of Gemma
4 26B-A4B with a 4 GiB cache on the RTX 5090, and Nano's 2.89 to 3.06 and 19.13 to 19.44 s against
2.46 to 2.49 and 18.94 to 18.97 s on an RTX 3090 with an EPYC 7B12; decode kept its rate. Halves of
4 MiB were slower on the RTX 4090 (2.00 to 2.01 and 9.38 to 9.39 s), about as fast on the RTX
5090 and slightly faster on the RTX 3090 (2.34 to 2.37 and 18.73 to 18.78 s); halves of 2 and 1 MiB
were slower on the RTX 5090. Qwen3.8-Flash-Next has readers
of its own, also with several threads. The reads are ordinary positioned reads, which containers
allow.

A decode or verification call's CPU share (`--expert-dma-share`) reads its experts in the same
submission as the call's last copies, so its reads overlap theirs instead of starting after the last
copy leaves; the automatic share counts their part of that submission's time, by bytes, as the
CPU's. With the file in the page cache, Mistral 5 Nano then decoded at 74.8 to 76.7 tok/s after
4,096 tokens and 77.7 to 80.8 after 64,000 instead of 72.3 to 73.6 and 74.8 to 76.9 on an RTX 4090,
at 129.1 to 134.4 and 139.9 to 140.8 instead of 128.7 to 131.9 and 131.6 to 132.2 on an RTX 5090
(177.5 to 178.7 and 185.8 to 187.4 instead of 157.2 to 157.7 and 173.5 to 173.6 with MTP), and at
55.0 to 55.2 and 54.9 to 57.6 instead of 51.1 to 51.8 and 53.2 to 54.6 on an RTX 3090 with an EPYC
7B12; with a 4 GiB cache on the RTX 5090, Gemma 4 26B-A4B kept its rate (109.2 to 110.8 tok/s after
4,782 tokens) and Qwen3.6-35B-A3B decoded at 104.6 to 106.8 and 71.3 to 73.6 instead of 101.5 to
106.2 and 68.6 to 70.5. The first token came as soon.

They go through the operating system's page cache, and NInfer keeps no other copy in RAM. The first
read of an expert takes the drive's time. Later reads copy it from RAM for as long as the system
keeps the file there, so free RAM of the artifact's size brings disk experts closest to
`--expert-residency host`. To fill the page cache before a start, read the file once:

```bash
cat model.ninfer > /dev/null
```

With the file in the page cache, a greedy request with 128 new tokens and no drafts ran at these
rates, each card at its default power limit. `--expert-cache-mib` limited the caches of Flint and
Gemma 4, which hold most of their experts on these cards otherwise:

| Model | Card | GPU expert cache | Input tokens | First token | Decode tok/s |
|---|---|---:|---:|---:|---:|
| Mistral 5 Nano | RTX 5090, 575 W | 20.1 GiB | 64,000 | 5.6 s | 131.0 |
| | RTX 4090, 450 W | 12.5 GiB | 64,000 | 7.9 s | 72.4 |
| | RTX 3090, 350 W | 12.7 GiB | 64,000 | 17.0 s | 47.2 |
| Flint UD-Q4_K_XL | RTX 4090, 450 W | 4.0 GiB | 3,968 | 1.0 s | 36.0 |
| | | | 62,383 | 6.9 s | 33.0 |
| Gemma 4 26B-A4B QAT Q4_0 | RTX 3090, 350 W | 2.0 GiB | 4,782 | 1.3 s | 27.6 |
| | | | 72,014 | 15.3 s | 27.4 |

The Mistral 5 Nano rows are from release 2026-12-19.10;
[its table](https://iamwavecut.github.io/ninfer-all/docs/mistral5.html#measurements) has the same
requests with the experts in RAM.

## A second drive: `--expert-mirror DIR`

`DIR` holds a copy of each of the artifact's files, under the same file name, on another drive.
Reads alternate by 1 MiB stripe of the file offset: a read that starts in an even stripe comes from
the artifact's file, a read that starts in an odd stripe from the copy. The misses of one call thus
spread over both drives. An expert's bytes always come from the same copy, so the OS page cache
holds them once.

At startup each copy must be a regular file of the original's size whose first and last 64 KiB
equal the original's. Startup refuses a missing copy or one that differs there. A copy that differs
elsewhere is not detected, so verify a copy after you make it:

```bash
cp model.ninfer /mnt/nvme1/mirror/ && cmp model.ninfer /mnt/nvme1/mirror/model.ninfer
```

The tests read every disk expert reader's experts through a mirror of real copies and compare them
with the file's bytes. An end-to-end check with Qwen3.8-Flash-Next's disk experts gave the same
bytes with and without a mirror (21 of 21 answers). That mirror was a link to the artifact's own
file, so the speed of two drives is not measured.

## Direct reads into device memory: `--expert-direct auto|on|off`

On Linux, with NInfer's two kernel modules loaded, the NVMe drive writes the bytes of the missing
experts straight into a window of device memory (peer-to-peer DMA across PCIe), and a CUDA copy
moves them from the window to the expert bank or cache. Host memory carries none of these bytes, and
no host bounce copy runs.

| Mode | Behavior |
|---|---|
| `auto` (default) | The direct path when the modules are loaded and a self-test read over the window returns the same bytes as a normal read; otherwise reads go through host memory. Startup prints the reason on stderr unless the modules are not loaded. |
| `on` | The direct path; startup fails with the reason when it is not available. |
| `off` | Reads go through host memory. |

The self-test reads up to 1 MiB of each file at an offset inside a block and compares the bytes
with a normal read. When the direct path is in use, the startup log shows one line for each reader
and device.

### State

The direct path has not run on hardware. The tests run every reader through a host window instead:
pinned host memory that ordinary reads fill. That covers the 4 KiB covers, the window offsets, the
CUDA copies out of the window and the self-test. It leaves out the NVIDIA driver calls that export
and register the window, the file extent lookup (unit tests check the extent arithmetic on worked
cases), the kernel modules and the drive's DMA. The kernel modules compile against Ubuntu's Linux
6.8, 7.0 and 7.3 headers (7.x with GCC 14). The NVIDIA driver interfaces were checked against the
headers of drivers 595.99.02 and 620.70.06; other driver versions are not checked.

### Requirements

- Linux with `CONFIG_PCI_P2PDMA=y`. `load.sh` checks the kernel configuration.
- An NVIDIA driver that exports `nvidia_p2p_get_pages_persistent`.
- Resizable BAR enabled. Each window must fit in the GPU's BAR1 aperture, which is 256 MiB without
  Resizable BAR, and the driver keeps part of that.
- The GPU and the NVMe drive on a PCIe path that allows peer-to-peer DMA. The kernel refuses a pair
  of devices that cannot reach each other.
- The artifact's files (and the mirror's) on an NVMe drive, in a filesystem whose extents are
  aligned to 4 KiB, such as ext4 or XFS. Compressed, encrypted, inline or unwritten extents refuse
  the direct path.
- Read access to the raw block device (`/dev/nvme0n1` and so on): membership in group `disk`. That
  group can read and write every drive on the machine, so give it only to a user that you trust with
  the whole machine.
- Secure Boot: the kernel loads only signed modules. Sign the modules with a key that the machine
  trusts (MOK), or turn Secure Boot off.

### Window sizes

Each reader takes a window of device memory on each device, in addition to its usual memory, and
then uses no pinned host staging:

| Reader | Families | Window per device |
|---|---|---|
| Expert delivery | native Qwen MoE, Gemma 4, Flint, DeepSeek-V4.1, Inkling 2, Mistral 5 Nano | 128 MiB, plus the larger of 8 MiB and the largest expert (rounded up to 4 KiB) |
| Expert stream | Qwen3.8-Flash-Next, native experts | 256 MiB |
| Expert misses | Qwen3.8-Flash-Next, GGUF experts | the larger of 64 MiB and the largest expert projection |

The CPU share of a call (`--expert-dma-share`) still reads its experts through host memory.

### Build and load

The modules are in [`kernel/ninfer-direct`](https://iamwavecut.github.io/ninfer-all/kernel/ninfer-direct/) (GPL-2.0-only):

```bash
sudo apt install build-essential linux-headers-$(uname -r)
make -C kernel/ninfer-direct
sudo install -m 0644 kernel/ninfer-direct/99-ninfer-direct.rules /etc/udev/rules.d/
sudo udevadm control --reload
sudo kernel/ninfer-direct/load.sh
sudo usermod -aG disk "$USER"
```

Log in again after the `usermod` command. `sudo kernel/ninfer-direct/load.sh unload` removes the
modules.
