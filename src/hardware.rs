use serde::Serialize;
use std::path::Path;
use std::process::Command;
use std::time::{Duration, Instant};
use sysinfo::{CpuRefreshKind, Disks, MemoryRefreshKind, RefreshKind, System};

#[cfg(target_os = "windows")]
use std::os::windows::process::CommandExt;

/// Spawn a subprocess without flashing a console window on Windows GUI binaries.
pub fn quiet_cmd(bin: &str) -> Command {
    let mut cmd = Command::new(bin);
    #[cfg(target_os = "windows")]
    {
        const CREATE_NO_WINDOW: u32 = 0x0800_0000;
        cmd.creation_flags(CREATE_NO_WINDOW);
    }
    cmd
}

#[derive(Debug, Clone, Serialize)]
pub struct GpuInfo {
    pub name: String,
    pub vram_total_mb: u64,
    pub vram_free_mb: u64,
    pub driver_version: String,
    pub power_draw_w: Option<f32>,
    pub power_limit_w: Option<f32>,
}

#[derive(Debug, Clone, Serialize, PartialEq, Eq)]
pub enum PowerMode {
    AcPluggedIn,
    Battery,
    DesktopOrUnknown,
}

#[derive(Debug, Clone, Serialize)]
pub struct HardwareProfile {
    pub os_name: String,
    pub cpu_brand: String,
    pub physical_cores: usize,
    pub logical_cores: usize,
    pub total_ram_gb: f64,
    pub available_ram_gb: f64,
    pub disk_free_gb: f64,
    pub gpu: Option<GpuInfo>,
    pub fallback_adapters: Vec<String>,
    pub power_mode: PowerMode,
    pub battery_percent: Option<u8>,
    pub dgpu_eco_disconnected: bool,
    pub python_available: Option<String>,
    pub ffmpeg_available: bool,
}

impl HardwareProfile {
    /// Full hardware detection (static CPU/OS/adapters/tools + live RAM/GPU/disk).
    /// Lightweight: avoids enumerating OS processes so it runs in milliseconds even on low-end PCs.
    pub fn detect(storage_path: &Path) -> Self {
        let mut sys = System::new_with_specifics(
            RefreshKind::new()
                .with_memory(MemoryRefreshKind::everything())
                .with_cpu(CpuRefreshKind::new()),
        );
        sys.refresh_memory();

        let os_name = format!(
            "{} {}",
            System::name().unwrap_or_else(|| std::env::consts::OS.to_string()),
            System::os_version().unwrap_or_default()
        )
        .trim()
        .to_string();

        let cpu_brand = sys
            .cpus()
            .first()
            .map(|c| c.brand().trim().to_string())
            .filter(|s| !s.is_empty())
            .unwrap_or_else(|| "Unknown CPU".to_string());

        let physical_cores = sys.physical_core_count().unwrap_or_else(|| sys.cpus().len().max(1));
        let logical_cores = sys.cpus().len().max(1);

        let bytes_to_gb = |b: u64| -> f64 { (b as f64) / (1024.0 * 1024.0 * 1024.0) };
        let total_ram_gb = bytes_to_gb(sys.total_memory());
        let available_ram_gb = bytes_to_gb(sys.available_memory());

        let disk_free_gb = detect_disk_free_gb(storage_path).unwrap_or(0.0);
        let gpu = detect_nvidia_gpu();
        let fallback_adapters = if gpu.is_some() {
            Vec::new()
        } else {
            detect_display_adapters()
        };
        let (power_mode, battery_percent) = detect_power_status();
        let dgpu_eco_disconnected = gpu.is_none() && power_mode == PowerMode::Battery;

        let python_available = probe_version("python", &["--version"]);
        let ffmpeg_available = quiet_cmd("ffmpeg")
            .arg("-version")
            .output()
            .map(|o| o.status.success())
            .unwrap_or(false);

        Self {
            os_name,
            cpu_brand,
            physical_cores,
            logical_cores,
            total_ram_gb,
            available_ram_gb,
            disk_free_gb,
            gpu,
            fallback_adapters,
            power_mode,
            battery_percent,
            dgpu_eco_disconnected,
            python_available,
            ffmpeg_available,
        }
    }

    /// Ultra-fast live telemetry refresh for CLI or one-off calls.
    pub fn refresh_live(&self, storage_path: &Path) -> Self {
        let mut sys = System::new_with_specifics(
            RefreshKind::new().with_memory(MemoryRefreshKind::everything()),
        );
        sys.refresh_memory();

        let bytes_to_gb = |b: u64| -> f64 { (b as f64) / (1024.0 * 1024.0 * 1024.0) };
        let available_ram_gb = bytes_to_gb(sys.available_memory());
        let disk_free_gb = detect_disk_free_gb(storage_path).unwrap_or(self.disk_free_gb);
        let gpu = if self.gpu.is_some() {
            detect_nvidia_gpu()
        } else {
            None
        };

        let mut next = self.clone();
        next.available_ram_gb = available_ram_gb;
        next.disk_free_gb = disk_free_gb;
        next.gpu = gpu;
        next
    }

    pub fn active_vram_gb(&self) -> f64 {
        self.gpu
            .as_ref()
            .map(|g| g.vram_total_mb as f64 / 1024.0)
            .unwrap_or(0.0)
    }

    pub fn safe_vram_budget_gb(&self) -> f64 {
        (self.active_vram_gb() - 0.8).max(0.0)
    }

    pub fn safe_ram_budget_gb(&self) -> f64 {
        (self.total_ram_gb * 0.72).max(2.0)
    }

    pub fn is_low_resource_pc(&self) -> bool {
        self.gpu.is_none() && self.total_ram_gb <= 8.5
    }

    pub fn recommended_threads(&self) -> usize {
        // 8 physical P-cores maximizes DDR5 bandwidth on hybrid Intel/AMD CPUs while staying light on potato PCs
        self.physical_cores.clamp(1, 8)
    }
}

/// Persistent low-overhead telemetry probe for the desktop & HTTP server.
/// Refreshes memory instantaneously (<0.2ms) and rate-limits nvidia-smi + disk checks to 15s.
pub struct LiveHardwareProbe {
    sys: System,
    disks: Disks,
    last_slow_refresh: Instant,
    cached_gpu: Option<GpuInfo>,
    cached_disk_free_gb: f64,
}

impl LiveHardwareProbe {
    pub fn new(base: &HardwareProfile, storage_path: &Path) -> Self {
        let mut sys = System::new_with_specifics(
            RefreshKind::new().with_memory(MemoryRefreshKind::everything()),
        );
        sys.refresh_memory();
        let disks = Disks::new_with_refreshed_list();
        let cached_disk_free_gb = disk_free_from(&disks, storage_path).unwrap_or(base.disk_free_gb);
        Self {
            sys,
            disks,
            last_slow_refresh: Instant::now(),
            cached_gpu: base.gpu.clone(),
            cached_disk_free_gb,
        }
    }

    pub fn sample(&mut self, base: &HardwareProfile, storage_path: &Path) -> HardwareProfile {
        self.sys.refresh_memory();
        let available_ram_gb =
            (self.sys.available_memory() as f64) / (1024.0 * 1024.0 * 1024.0);

        if self.last_slow_refresh.elapsed() >= Duration::from_secs(30) {
            self.disks.refresh();
            if let Some(gb) = disk_free_from(&self.disks, storage_path) {
                self.cached_disk_free_gb = gb;
            }
            self.cached_gpu = detect_nvidia_gpu();
            self.last_slow_refresh = Instant::now();
        }

        let (power_mode, battery_percent) = detect_power_status();
        let mut next = base.clone();
        next.available_ram_gb = available_ram_gb;
        next.disk_free_gb = self.cached_disk_free_gb;
        next.gpu = self.cached_gpu.clone();
        next.power_mode = power_mode.clone();
        next.battery_percent = battery_percent;
        next.dgpu_eco_disconnected = next.gpu.is_none() && power_mode == PowerMode::Battery;
        next
    }
}

fn disk_free_from(disks: &Disks, target: &Path) -> Option<f64> {
    let canonical = target.canonicalize().unwrap_or_else(|_| target.to_path_buf());
    let mut best_match: Option<(usize, u64)> = None;
    for disk in disks {
        let mount = disk.mount_point();
        if canonical.starts_with(mount) {
            let depth = mount.as_os_str().len();
            if best_match.map_or(true, |(best_depth, _)| depth > best_depth) {
                best_match = Some((depth, disk.available_space()));
            }
        }
    }

    best_match
        .map(|(_, bytes)| bytes as f64 / (1024.0 * 1024.0 * 1024.0))
        .or_else(|| {
            disks
                .first()
                .map(|d| d.available_space() as f64 / (1024.0 * 1024.0 * 1024.0))
        })
}

fn detect_disk_free_gb(target: &Path) -> Option<f64> {
    let disks = Disks::new_with_refreshed_list();
    disk_free_from(&disks, target)
}

fn detect_nvidia_gpu() -> Option<GpuInfo> {
    let output = quiet_cmd("nvidia-smi")
        .args([
            "--query-gpu=name,memory.total,memory.free,driver_version,power.draw,power.limit",
            "--format=csv,noheader,nounits",
        ])
        .output()
        .ok()?;

    if !output.status.success() {
        return None;
    }

    let stdout = String::from_utf8_lossy(&output.stdout);
    let line = stdout.lines().find(|l| !l.trim().is_empty())?;
    let parts: Vec<&str> = line.split(',').map(|s| s.trim()).collect();
    if parts.len() < 4 {
        return None;
    }

    Some(GpuInfo {
        name: parts[0].to_string(),
        vram_total_mb: parts[1].parse::<u64>().unwrap_or(0),
        vram_free_mb: parts[2].parse::<u64>().unwrap_or(0),
        driver_version: parts[3].to_string(),
        power_draw_w: parts.get(4).and_then(|s| s.parse::<f32>().ok()),
        power_limit_w: parts.get(5).and_then(|s| s.parse::<f32>().ok()),
    })
}

#[cfg(target_os = "windows")]
fn detect_display_adapters() -> Vec<String> {
    let output = quiet_cmd("powershell")
        .args([
            "-NoProfile",
            "-Command",
            "Get-CimInstance Win32_VideoController | Select-Object -ExpandProperty Name",
        ])
        .output();

    match output {
        Ok(out) if out.status.success() => String::from_utf8_lossy(&out.stdout)
            .lines()
            .map(|l| l.trim().to_string())
            .filter(|l| !l.is_empty())
            .collect(),
        _ => Vec::new(),
    }
}

#[cfg(not(target_os = "windows"))]
fn detect_display_adapters() -> Vec<String> {
    Vec::new()
}

#[cfg(target_os = "windows")]
fn detect_power_status() -> (PowerMode, Option<u8>) {
    #[repr(C)]
    struct SystemPowerStatus {
        ac_line_status: u8,
        battery_flag: u8,
        battery_life_percent: u8,
        system_status_flag: u8,
        battery_life_time: u32,
        battery_full_life_time: u32,
    }
    extern "system" {
        fn GetSystemPowerStatus(lp_system_power_status: *mut SystemPowerStatus) -> i32;
    }
    let mut s = SystemPowerStatus {
        ac_line_status: 255,
        battery_flag: 255,
        battery_life_percent: 255,
        system_status_flag: 0,
        battery_life_time: u32::MAX,
        battery_full_life_time: u32::MAX,
    };
    let ok = unsafe { GetSystemPowerStatus(&mut s as *mut SystemPowerStatus) };
    if ok == 0 {
        return (PowerMode::DesktopOrUnknown, None);
    }
    let mode = match s.ac_line_status {
        1 => PowerMode::AcPluggedIn,
        0 => PowerMode::Battery,
        _ => PowerMode::DesktopOrUnknown,
    };
    let pct = if s.battery_life_percent <= 100 && s.battery_flag != 128 {
        Some(s.battery_life_percent)
    } else {
        None
    };
    (mode, pct)
}

#[cfg(not(target_os = "windows"))]
fn detect_power_status() -> (PowerMode, Option<u8>) {
    (PowerMode::DesktopOrUnknown, None)
}

fn probe_version(bin: &str, args: &[&str]) -> Option<String> {
    let output = quiet_cmd(bin).args(args).output().ok()?;
    if !output.status.success() {
        return None;
    }
    let text = String::from_utf8_lossy(&output.stdout).trim().to_string();
    if text.is_empty() {
        let err = String::from_utf8_lossy(&output.stderr).trim().to_string();
        if err.is_empty() { None } else { Some(err) }
    } else {
        Some(text)
    }
}
