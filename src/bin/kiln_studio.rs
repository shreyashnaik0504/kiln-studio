#![cfg_attr(not(debug_assertions), windows_subsystem = "windows")]

use kiln::desktop::launch_desktop_window;
use kiln::registry::KilnPaths;
use std::fs;

fn main() {
    let paths = KilnPaths::resolve();
    if let Err(err) = launch_desktop_window(11435, 4096, "auto".to_string(), paths.clone()) {
        let _ = fs::create_dir_all(&paths.logs_dir);
        let _ = fs::write(paths.logs_dir.join("kiln-studio.log"), &err);
        eprintln!("kiln-studio error: {err}");
        std::process::exit(1);
    }
}
