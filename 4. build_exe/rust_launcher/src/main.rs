use std::env;
use std::fs::{self, File};
use std::io::{self, Write};
use std::path::Path;
use std::process::{Command, ExitCode};
use zip::ZipArchive;

const DATA_DIR_NAME: &str = "FontFinder_data";
const CORE_EXE_NAME: &str = "FontFinder_core.exe";
const MARKER_NAME: &str = ".extracted_ok";

fn extract_embedded_zip(exe_path: &Path, target_dir: &Path) -> Result<(), String> {
    let file = File::open(exe_path)
        .map_err(|e| format!("Failed to open executable {:?}: {}", exe_path, e))?;

    let mut archive = ZipArchive::new(file)
        .map_err(|e| format!("Failed to read embedded ZIP bundle: {}", e))?;

    if target_dir.exists() {
        let _ = fs::remove_dir_all(target_dir);
    }
    fs::create_dir_all(target_dir)
        .map_err(|e| format!("Failed to create directory {:?}: {}", target_dir, e))?;

    let total = archive.len();
    for i in 0..total {
        let mut entry = archive
            .by_index(i)
            .map_err(|e| format!("Failed to read archive entry {}: {}", i, e))?;

        let Some(rel_path) = entry.enclosed_name().map(|p| p.to_path_buf()) else {
            continue;
        };

        let out_path = target_dir.join(rel_path);

        if entry.is_dir() {
            fs::create_dir_all(&out_path)
                .map_err(|e| format!("Failed to create dir {:?}: {}", out_path, e))?;
        } else {
            if let Some(parent) = out_path.parent() {
                fs::create_dir_all(parent)
                    .map_err(|e| format!("Failed to create parent dir {:?}: {}", parent, e))?;
            }
            let mut out_file = File::create(&out_path)
                .map_err(|e| format!("Failed to create file {:?}: {}", out_path, e))?;
            io::copy(&mut entry, &mut out_file)
                .map_err(|e| format!("Failed to write file {:?}: {}", out_path, e))?;
        }
    }

    let marker_path = target_dir.join(MARKER_NAME);
    let mut marker = File::create(&marker_path)
        .map_err(|e| format!("Failed to write marker {:?}: {}", marker_path, e))?;
    writeln!(marker, "ok")
        .map_err(|e| format!("Failed to finalize marker {:?}: {}", marker_path, e))?;

    Ok(())
}

fn pause_on_error() {
    eprint!("Press Enter to exit...");
    let _ = io::stderr().flush();
    let mut buf = String::new();
    let _ = io::stdin().read_line(&mut buf);
}

fn run() -> Result<i32, String> {
    let exe_path = env::current_exe()
        .map_err(|e| format!("Cannot locate current executable: {}", e))?;
    let exe_dir = exe_path
        .parent()
        .ok_or_else(|| "Cannot determine executable directory".to_string())?;

    let data_dir = exe_dir.join(DATA_DIR_NAME);
    let core_exe = data_dir.join(CORE_EXE_NAME);
    let marker_path = data_dir.join(MARKER_NAME);

    if !marker_path.is_file() || !core_exe.is_file() {
        println!("[FontFinder] First run: extracting assets to \"{}\"...", data_dir.display());
        extract_embedded_zip(&exe_path, &data_dir)?;
        println!("[FontFinder] Extraction complete.");
    }

    let args: Vec<String> = env::args().skip(1).collect();
    let status = Command::new(&core_exe)
        .args(&args)
        .current_dir(&data_dir)
        .status()
        .map_err(|e| format!("Failed to launch {:?}: {}", core_exe, e))?;

    Ok(status.code().unwrap_or(0))
}

fn main() -> ExitCode {
    match run() {
        Ok(code) => ExitCode::from((code & 0xFF) as u8),
        Err(err) => {
            eprintln!("[FontFinder] Error: {}", err);
            pause_on_error();
            ExitCode::FAILURE
        }
    }
}
