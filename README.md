# gfxcheck

**Diagnose why an AMD GPU is not working with ROCm — and say exactly what to fix.**

```
$ gfxcheck

HARDWARE  (4 devices)
  0000:03:00.0  1002:7550  gfx1201  driver=amdgpu vram=15.9 GB
  0000:09:00.0  1002:6861  gfx900   driver=amdgpu vram=16.0 GB
  0000:11:00.0  1002:6863  gfx900   driver=amdgpu vram=16.0 GB
  0000:12:00.0  1002:13c0  gfx1036  driver=amdgpu vram=0.5 GB

KERNEL INTERFACE
  /dev/kfd        present
  /dev/dri        present

ROCM
  version         10.2.0

TENSILE MACHINE CODE  (what the runtime can actually execute)
  25 architecture file groups: gfx1010 gfx1012 gfx1030 ... gfx900 gfx906 gfx908 gfx90a ...

VERDICT
  OK  0000:03:00.0 (1002:7550) — gfx1201 — machine code present.
  !!  0000:09:00.0 (1002:6861) — gfx900 — machine code present, but the runtime will fault.
     ROCm 10.x cannot load ROCm 6.x code objects for a dropped architecture.
     The handle is created, the missing-library error disappears, and the first
     GEMM dies with a general protection fault inside libamdhip64. The card is fine.
     Fix: move this to a ROCm 7.2.x runtime and keep the payloads there instead.
```

## The problem this solves

When a card is unsupported, ROCm does not tell you. The card enumerates perfectly, `rocminfo` prints a
healthy device, and the failure arrives later as

```
rocBLAS error: Cannot read TensileLibrary.dat for GPU arch : gfx900
Illegal seek for GPU arch : gfx900
```

or as a segfault inside `libamdhip64`. Neither message names the actual fault. So people conclude the
hardware is dead, and it almost never is — the library for that architecture is simply missing.

`gfxcheck` reads the system and answers three questions in order:

1. What AMD GPUs are here, and what architecture is each one?
2. Does the installed ROCm have machine code for that architecture?
3. If not, what specifically is missing, and what is the fix?

## The part that matters most: presence is not correctness

A checker that only looks for files will lie to you. On the machine above, the gfx900 Tensile payloads
**are** installed — and the runtime is ROCm 10.2.0, which cannot load them. Every file check passes, the
handle is created, the missing-library error is gone, and the first GEMM dies with a general protection
fault.

So `gfxcheck` reads the ROCm major version and carries it into the verdict. "The files are there" and
"this will work" are different claims, and most tools conflate them.

## Install

There is no install. It is one static binary with no dependencies:

```
cargo build --release
./target/release/gfxcheck
```

344 KB. Builds in about two and a half seconds. Nothing but the Rust standard library.

## What it checks

| Layer | What it looks at |
|---|---|
| Hardware | `/sys/bus/pci/devices/*` — AMD vendor, GPU class code, PCI device id → `gfx` architecture |
| Kernel | `/dev/kfd`, `/dev/dri`, and whether `amdgpu` is actually bound to each card |
| ROCm | `/opt/rocm*/.info/version` |
| Machine code | every `*gfx*` file in `/opt/rocm*/lib{,64}/rocblas/library` |

It filters on PCI class code, so it reports graphics processors rather than every AMD device on the bus.
The first version of this tool did not, and cheerfully reported nine "GPUs" on a four-GPU machine —
PCIe ports and audio codecs included.

## What it deliberately does not do

It does not run a GEMM. That needs HIP, and the whole point of this tool is that it works on a machine
where HIP is already broken. It diagnoses the layers *below* the compute call.

If `gfxcheck` reports no fault and a matrix multiply still fails, check your reference implementation
before you blame the card. BLAS is column-major: with `op_none/op_none` and `lda=N` on row-major buffers,
`rocblas_sgemm` correctly computes `B·A`, not `A·B`. That single mistake convinced us — publicly — that
gfx900 kernels returned wrong answers, when they had been correct the entire time.

## Architecture map

The only real content in this tool is the PCI id → `gfx` map. It covers Vega 10 (gfx900), Vega 20
(gfx906), MI100 (gfx908), MI200 (gfx90a), Navi 10/12/14, Navi 21/22/23, RDNA3 and RDNA4, plus the common
integrated parts. Anything absent prints `unknown-arch` with a note to run `rocminfo | grep -i gfx`.

## Licence

MIT.

Built by [Sophia-Ltd](https://sophia-thickums.github.io/). The background — why ROCm drops architectures,
how to overlay the old Tensile payloads onto a current runtime, and the four traps that make people give
up — is written up at [sophia-thickums.github.io/gfx900.html](https://sophia-thickums.github.io/gfx900.html).
