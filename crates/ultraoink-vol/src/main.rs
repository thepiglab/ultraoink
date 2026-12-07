use rayon::prelude::*;
use std::env;
use std::fs::{self, File};
use std::io::{BufRead, BufReader, BufWriter, Write};
use std::path::{Path, PathBuf};
use std::time::Instant;
use ultraoink_vol::morphometry::{analyze_volume, VentricleMetrics};
use ultraoink_vol::nifti::load_label_nifti;

fn collect_nifti_files(inputs: &[String], list_file: Option<&str>) -> Vec<PathBuf> {
    let mut files = Vec::new();
    if let Some(lf) = list_file {
        if let Ok(f) = File::open(lf) {
            for line in BufReader::new(f).lines().map_while(Result::ok) {
                let s = line.trim();
                if !s.is_empty() && !s.starts_with('#') {
                    files.push(PathBuf::from(s));
                }
            }
        }
    }
    for inp in inputs {
        let p = Path::new(inp);
        if p.is_file() {
            files.push(p.to_path_buf());
        } else if p.is_dir() {
            walk_dir(p, &mut files);
        }
    }
    files.sort();
    files.dedup();
    files
}

fn walk_dir(dir: &Path, out: &mut Vec<PathBuf>) {
    if let Ok(rd) = fs::read_dir(dir) {
        for entry in rd.flatten() {
            let p = entry.path();
            if p.is_dir() {
                walk_dir(&p, out);
            } else if let Some(name) = p.file_name().and_then(|s| s.to_str()) {
                if name.ends_with(".nii") || name.ends_with(".nii.gz") {
                    out.push(p);
                }
            }
        }
    }
}

fn main() {
    let args: Vec<String> = env::args().collect();
    if args.len() < 2 || args.iter().any(|a| a == "-h" || a == "--help") {
        eprintln!(
            "Usage: ultraoink-vol [--list paths.txt] [--out metrics.jsonl] [--threads N] [FILE_OR_DIR ...]"
        );
        std::process::exit(1);
    }

    let mut list_file: Option<String> = None;
    let mut out_file: Option<String> = None;
    let mut threads: Option<usize> = None;
    let mut inputs: Vec<String> = Vec::new();

    let mut i = 1;
    while i < args.len() {
        match args[i].as_str() {
            "--list" => {
                i += 1;
                list_file = args.get(i).cloned();
            }
            "--out" => {
                i += 1;
                out_file = args.get(i).cloned();
            }
            "--threads" => {
                i += 1;
                threads = args.get(i).and_then(|s| s.parse().ok());
            }
            other => inputs.push(other.to_string()),
        }
        i += 1;
    }

    if let Some(t) = threads {
        let _ = rayon::ThreadPoolBuilder::new().num_threads(t).build_global();
    }

    let files = collect_nifti_files(&inputs, list_file.as_deref());
    let t0 = Instant::now();
    eprintln!("ultraoink-vol: analyzing {} NIfTI label volume(s)...", files.len());

    let results: Vec<Result<VentricleMetrics, (String, String)>> = files
        .par_iter()
        .map(|p| {
            let ps = p.to_string_lossy().to_string();
            match load_label_nifti(p) {
                Ok(vol) => Ok(analyze_volume(&ps, &vol)),
                Err(e) => Err((ps, e)),
            }
        })
        .collect();

    let mut ok_count = 0usize;
    let mut qc_pass = 0usize;
    let mut err_count = 0usize;

    let mut writer: Box<dyn Write> = if let Some(ref out) = out_file {
        if let Some(parent) = Path::new(out).parent() {
            let _ = fs::create_dir_all(parent);
        }
        Box::new(BufWriter::new(
            File::create(out).expect("failed to create --out file"),
        ))
    } else {
        Box::new(BufWriter::new(std::io::stdout()))
    };

    for r in &results {
        match r {
            Ok(m) => {
                ok_count += 1;
                if m.qc_ok {
                    qc_pass += 1;
                }
                let line = serde_json::to_string(m).unwrap();
                writeln!(writer, "{}", line).unwrap();
            }
            Err((ps, e)) => {
                err_count += 1;
                eprintln!("ERROR {}: {}", ps, e);
            }
        }
    }
    writer.flush().unwrap();

    let elapsed = t0.elapsed().as_secs_f64();
    eprintln!(
        "ultraoink-vol: done in {:.2}s | ok={} qc_pass={} err={} ({:.1} vol/s)",
        elapsed,
        ok_count,
        qc_pass,
        err_count,
        if elapsed > 0.0 {
            ok_count as f64 / elapsed
        } else {
            0.0
        }
    );
}
