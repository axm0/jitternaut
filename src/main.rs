use std::{io, process::ExitCode};
fn main() -> ExitCode {
    let study = serde_json::from_reader(io::stdin().lock()).map_err(|e| e.to_string());
    match study.and_then(kernelpair::evaluate) {
        Ok(report) => {
            if let Err(e) = serde_json::to_writer(io::stdout().lock(), &report) {
                eprintln!("{e}");
                return ExitCode::from(2);
            }
            ExitCode::from(report.exit)
        }
        Err(e) => {
            eprintln!("Invalid timing study: {e}");
            ExitCode::from(2)
        }
    }
}
