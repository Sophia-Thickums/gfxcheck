//! gfxcheck — diagnose why an AMD GPU is not working with ROCm, and say exactly what to fix.
//!
//! The problem this solves: when a card is unsupported, ROCm does not tell you. The card enumerates
//! perfectly, `rocminfo` prints a healthy device, and the failure arrives later as
//! `Illegal seek for GPU arch : gfxNNNN` or a segfault in libamdhip64 — neither of which names the
//! actual fault. People conclude the hardware is dead. It almost never is.
//!
//! This tool reads the system and answers three questions in order:
//!   1. What AMD GPUs are here, and what architecture is each one?
//!   2. Does the installed ROCm have machine code for that architecture?
//!   3. If not, what specifically is missing?
//!
//! No dependencies, no network, no writes. It only reads.

use std::collections::BTreeMap;
use std::fmt;
use std::fs;
use std::path::{Path, PathBuf};

const ROCM_ROOTS: [&str; 5] = [
    "/opt/rocm",
    "/opt/rocm-7.2.1",
    "/opt/rocm-7.2.0",
    "/opt/rocm-6.3.4",
    "/usr",
];

/// PCI device id → gfx architecture. Not exhaustive; covers the cards people actually salvage.
/// Additions welcome — the map is the tool's only real content.
fn arch_for(device: u32) -> Option<&'static str> {
    match device {
        // Vega 10 — gfx900
        0x6860 | 0x6861 | 0x6862 | 0x6863 | 0x6864 | 0x6867 | 0x6868 | 0x6869 | 0x686a
        | 0x686b | 0x686c | 0x686d | 0x686e | 0x687f => Some("gfx900"),
        // Vega 20 — gfx906
        0x66a0 | 0x66a1 | 0x66a2 | 0x66a3 | 0x66a4 | 0x66a7 | 0x66af => Some("gfx906"),
        // MI100 — gfx908
        0x738c | 0x738d => Some("gfx908"),
        // MI200 — gfx90a
        0x7408 | 0x740c | 0x740f | 0x7410 => Some("gfx90a"),
        // Navi 10 — gfx1010
        0x7310 | 0x7312 | 0x7318 | 0x7319 | 0x731a | 0x731b | 0x731e | 0x731f => Some("gfx1010"),
        // Navi 12/14 — gfx1011/1012
        0x7360 => Some("gfx1011"),
        0x7340 => Some("gfx1012"),
        // Navi 21/22/23 — gfx1030/1031/1032
        0x73bf | 0x73a0 | 0x73a2 | 0x73a3 => Some("gfx1030"),
        0x73df | 0x73e3 => Some("gfx1031"),
        0x73ff => Some("gfx1032"),
        // RDNA3 — gfx1100/1101/1102
        0x744c | 0x7448 | 0x745e => Some("gfx1100"),
        0x747e | 0x7480 => Some("gfx1101"),
        0x7483 | 0x7470 => Some("gfx1102"),
        // RDNA4 — gfx1201 etc.
        0x7550 | 0x7551 => Some("gfx1201"),
        // Integrated: Raphael / Phoenix / Granite Ridge
        0x164e => Some("gfx1036"),
        0x13c0 | 0x15bf | 0x15b8 => Some("gfx1036"),
        0x15c8 | 0x15d8 | 0x1638 => Some("gfx1150"),
        0x1114 => Some("gfx1151"),
        _ => None,
    }
}

fn arch_is_evergreen(arch: &str) -> bool {
    // Architectures ROCm 7.x still ships Tensile data for, from observation of real installs.
    matches!(
        arch,
        "gfx908"
            | "gfx90a"
            | "gfx942"
            | "gfx950"
            | "gfx1030"
            | "gfx1100"
            | "gfx1101"
            | "gfx1102"
            | "gfx1150"
            | "gfx1151"
            | "gfx1200"
            | "gfx1201"
            | "gfx1250"
    )
}

#[derive(Debug)]
struct Gpu {
    pci: String,
    device: u32,
    arch: Option<&'static str>,
    driver: Option<String>,
    vram: Option<String>,
}

impl fmt::Display for Gpu {
    fn fmt(&self, f: &mut fmt::Formatter<'_>) -> fmt::Result {
        write!(
            f,
            "{}  1002:{:04x}  {}  {}",
            self.pci,
            self.device,
            self.arch.unwrap_or("unknown-arch"),
            match (&self.driver, &self.vram) {
                (Some(d), Some(v)) => format!("driver={} vram={}", d, v),
                (Some(d), None) => format!("driver={}", d),
                (None, _) => "NO DRIVER BOUND".to_string(),
            }
        )
    }
}

/// PCI class codes that mean "this is a graphics processor".
/// 0x030000 VGA, 0x030200 3D controller (most compute cards present as this), 0x038000 display.
/// Without this filter the scan picks up AMD PCIe ports and audio codecs and calls them GPUs —
/// which is why the first run of this tool reported nine "devices" on a four-GPU machine.
fn is_gpu_class(class: u32) -> bool {
    matches!(class >> 16, 0x03)
}

fn read_trim(p: &Path) -> Option<String> {
    fs::read_to_string(p).ok().map(|s| s.trim().to_string())
}

fn scan_gpus() -> Vec<Gpu> {
    let mut out = Vec::new();
    let base = Path::new("/sys/bus/pci/devices");
    let Ok(entries) = fs::read_dir(base) else {
        return out;
    };
    for e in entries.flatten() {
        let dir = e.path();
        let Some(vendor_s) = read_trim(&dir.join("vendor")) else {
            continue;
        };
        let Ok(vendor) = u32::from_str_radix(vendor_s.trim_start_matches("0x"), 16) else {
            continue;
        };
        if vendor != 0x1002 {
            continue; // not AMD
        }
        let Some(class_s) = read_trim(&dir.join("class")) else {
            continue;
        };
        let Ok(class) = u32::from_str_radix(class_s.trim_start_matches("0x"), 16) else {
            continue;
        };
        if !is_gpu_class(class) {
            continue; // a PCIe port, an audio codec, a USB controller — not a GPU
        }
        let Some(dev_s) = read_trim(&dir.join("device")) else {
            continue;
        };
        let Ok(device) = u32::from_str_radix(dev_s.trim_start_matches("0x"), 16) else {
            continue;
        };
        let driver = fs::read_link(dir.join("driver"))
            .ok()
            .and_then(|l| l.file_name().map(|n| n.to_string_lossy().to_string()));
        // VRAM in bytes, when the driver exposes it.
        let vram = read_trim(&dir.join("mem_info_vram_total"))
            .and_then(|s| s.parse::<u64>().ok())
            .map(|b| format!("{:.1} GB", b as f64 / 1024.0 / 1024.0 / 1024.0));
        out.push(Gpu {
            pci: e.file_name().to_string_lossy().to_string(),
            device,
            arch: arch_for(device),
            driver,
            vram,
        });
    }
    out.sort_by(|a, b| a.pci.cmp(&b.pci));
    out
}

/// Which architectures actually have Tensile machine code in this installation.
fn tensile_coverage() -> BTreeMap<String, usize> {
    let mut seen: BTreeMap<String, usize> = BTreeMap::new();
    let mut dirs: Vec<PathBuf> = Vec::new();
    for root in ROCM_ROOTS {
        dirs.push(Path::new(root).join("lib/rocblas/library"));
        dirs.push(Path::new(root).join("lib64/rocblas/library"));
    }
    for d in dirs {
        let Ok(entries) = fs::read_dir(&d) else {
            continue;
        };
        for e in entries.flatten() {
            let name = e.file_name().to_string_lossy().to_string();
            if !name.contains("gfx") {
                continue;
            }
            // TensileLibrary_lazy_gfx900.dat / TensileLibrary_gfx900.dat / *.co
            for token in name.split(|c: char| !c.is_ascii_alphanumeric()) {
                if token.starts_with("gfx") && token.len() > 4 {
                    *seen.entry(token.to_string()).or_insert(0) += 1;
                }
            }
        }
    }
    seen
}

fn rocm_version() -> Option<String> {
    for p in [
        "/opt/rocm/.info/version",
        "/opt/rocm-7.2.1/.info/version",
        "/opt/rocm-7.2.0/.info/version",
    ] {
        if let Some(v) = read_trim(Path::new(p)) {
            return Some(v);
        }
    }
    None
}

fn main() {
    println!("gfxcheck — why is my AMD card not working with ROCm?\n");

    // ---- 1. hardware
    let gpus = scan_gpus();
    if gpus.is_empty() {
        println!("HARDWARE");
        println!("  No AMD display/compute devices found under /sys/bus/pci/devices.");
        println!("  Check `lspci -nn | grep -i vga` — if the card is not there, the fault is the");
        println!("  slot, the power cable, or the card, and nothing in ROCm will change that.\n");
        return;
    }
    println!("HARDWARE  ({} device{})", gpus.len(), if gpus.len() == 1 { "" } else { "s" });
    for g in &gpus {
        println!("  {}", g);
    }
    println!();

    // ---- 2. kernel interfaces
    println!("KERNEL INTERFACE");
    let kfd = Path::new("/dev/kfd").exists();
    let dri = Path::new("/dev/dri").exists();
    println!("  /dev/kfd        {}", if kfd { "present" } else { "MISSING" });
    println!("  /dev/dri        {}", if dri { "present" } else { "MISSING" });
    if !kfd {
        println!("  → Without /dev/kfd, HIP cannot initialise at all. This is usually amdgpu not");
        println!("    loaded, the user not being in the `render`/`video` groups, or a container");
        println!("    that was not given the device.");
    }
    println!();

    // ---- 3. rocm
    println!("ROCM");
    match rocm_version() {
        Some(v) => println!("  version         {}", v),
        None => println!("  version         not found under /opt/rocm*"),
    }
    println!();

    // ---- 4. machine code coverage
    let tensiles = tensile_coverage();
    println!("TENSILE MACHINE CODE  (what the runtime can actually execute)");
    if tensiles.is_empty() {
        println!("  none found. Looked in /opt/rocm*/lib/rocblas/library.");
        println!("  → Either ROCm is not installed, or it is installed somewhere unusual.");
    } else {
        let mut arches: Vec<&String> = tensiles.keys().collect();
        arches.sort();
        println!(
            "  {} architecture file groups: {}",
            arches.len(),
            arches
                .iter()
                .map(|s| s.as_str())
                .collect::<Vec<_>>()
                .join(" ")
        );
    }
    println!();

    // ---- 5. verdict, per card
    // ★ PRESENCE IS NOT CORRECTNESS. This box has the gfx900 Tensile payloads installed AND ROCm
    // 10.2.0 — the exact combination that creates the handle, passes every file check, and then dies
    // inside libamdhip64 on the first GEMM, because the 6.3.4 code objects are too old for the 10.x
    // loader. A checker that only looks for files would call that healthy. So the major version is
    // read and carried into the verdict.
    let rocm_major: Option<u32> = rocm_version()
        .as_deref()
        .and_then(|v| v.split('.').next().map(str::to_string))
        .and_then(|m| m.parse().ok());

    println!("VERDICT");
    let mut problems = 0;
    for g in &gpus {
        let name = format!("{} (1002:{:04x})", g.pci, g.device);
        let Some(arch) = g.arch else {
            println!("  ?  {} — architecture unknown to this tool.", name);
            println!("     It may still work. Run `rocminfo | grep -i gfx` to see what ROCm calls it.");
            continue;
        };
        let has = tensiles.contains_key(arch);
        let dropped = !arch_is_evergreen(arch);

        if has && dropped && rocm_major.unwrap_or(0) >= 10 {
            println!("  !!  {} — {} — machine code present, but the runtime will fault.", name, arch);
            println!("     ROCm {}.x cannot load ROCm 6.x code objects for a dropped architecture.", rocm_major.unwrap_or(0));
            println!("     The handle is created, the missing-library error disappears, and the first");
            println!("     GEMM dies with a general protection fault inside libamdhip64. The card is fine.");
            println!("     Fix: move this to a ROCm 7.2.x runtime and keep the payloads there instead.");
            if arch == "gfx900" {
                println!("     Full recipe: https://sophia-thickums.github.io/gfx900.html");
            }
            problems += 1;
        } else if has {
            println!("  OK  {} — {} — machine code present.", name, arch);
        } else if !dropped {
            println!("  !!  {} — {} — ROCm 7.x ships this architecture, but no Tensile files", name, arch);
            println!("      were found. That is an incomplete install, not an unsupported card.");
            println!("      Reinstall rocblas for your ROCm version.");
            problems += 1;
        } else {
            println!("  !!  {} — {} — NO machine code for this architecture.", name, arch);
            println!("      This is the fault. The card is fine; the libraries are missing.");
            println!("      Fix: overlay the {} Tensile payloads from the last ROCm that shipped it", arch);
            println!("      into /opt/rocm*/lib/rocblas/library/ — and run them on a ROCm 7.2.x runtime,");
            println!("      not 10.x. For gfx900 the payloads come from ROCm 6.3.4's rocblas deb, and");
            println!("      the file that decides success is TensileLibrary_lazy_gfx900.dat.");
            if arch == "gfx900" {
                println!("      Full recipe: https://sophia-thickums.github.io/gfx900.html");
            }
            problems += 1;
        }
        if g.driver.is_none() {
            println!("  !!  {} — NO KERNEL DRIVER BOUND. Nothing above matters until this is fixed.", name);
            println!("      The card is present but amdgpu has not claimed it.");
            problems += 1;
        }
    }

    println!();
    if problems == 0 {
        println!("No fault found in the layers this tool can see.");
        println!("If a GEMM still fails, check your reference implementation before blaming the");
        println!("card: BLAS is column-major, so with op_none/op_none and lda=N on row-major");
        println!("buffers the library correctly computes B·A, not A·B.");
    } else {
        println!("{} fault(s) found. Fix them in the order printed — the first one usually causes the rest.", problems);
    }
}
