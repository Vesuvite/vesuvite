pub mod cpu_sampler;
pub mod crowding;
pub mod diff;
mod header;
mod inputs;
pub mod kinds;
pub mod perfetto;
pub mod query;
pub mod shaders;
pub mod stats;
pub mod stretches;
pub mod summary;
pub mod top_cpu;
mod top_cpu_text;
pub mod window;
mod window3d;

use std::ffi::OsString;
use std::io::{self, Write};
use std::path::PathBuf;

use anyhow::Context;
use clap::{ArgAction, Parser, Subcommand, ValueEnum};
use vesuvite_perf_format::{PairList, PairSelection, read_capture_file};

pub use crate::crowding::{CardState, CpuCrowding, card_state, cpu_crowding};
pub use crate::diff::{
    DiffReport, DiffRow, diff_captures, format_diff_markdown, format_diff_table,
};
pub use crate::inputs::{InputSummary, PairSummary};
pub use crate::perfetto::{export_perfetto, export_perfetto_to_file};
pub use crate::query::{MetricRow, QueryFormat, format_query, query_metrics};
pub use crate::shaders::{ShaderRankEntry, TopShadersReport, format_top_shaders_table, top_shaders};
pub use crate::stats::DistStats;
pub use crate::stretches::{FlightReport, FrameTimes, StretchTimes, flight_report, format_flight};
pub use crate::summary::{SummaryReport, format_summary_text, summarize};
pub use crate::top_cpu::{
    CpuFunctionEntry, CpuThreadEntry, TopCpuReport, format_top_cpu_text, top_cpu,
};
pub use crate::window::FrameWindow;
pub use crate::window3d::RankScope;

#[derive(Debug, Parser)]
#[command(
    name = "veprof",
    about = "Inspect, query, diff, and export Vesuvite .veprof performance captures"
)]
pub struct Cli {
    #[command(subcommand)]
    pub command: Command,
}

#[derive(Debug, Subcommand)]
pub enum Command {
    Summary {
        file: PathBuf,
        #[arg(long)]
        window: Option<FrameWindow>,
        #[arg(long)]
        json: bool,
    },
    /// The page on a camera flight (`vesuvite run --flight`): times of each measured stretch.
    Flight {
        file: PathBuf,
        #[arg(long)]
        json: bool,
    },
    Query {
        file: PathBuf,
        #[arg(long = "metric", value_delimiter = ',', action = ArgAction::Append, required = true)]
        metrics: Vec<String>,
        #[arg(long)]
        window: Option<FrameWindow>,
        #[arg(long, value_enum, default_value_t = QueryFormat::Table)]
        format: QueryFormat,
    },
    Diff {
        base: PathBuf,
        cand: PathBuf,
        #[arg(long)]
        markdown: bool,
        #[arg(long)]
        label: Option<String>,
        #[arg(long)]
        window: Option<FrameWindow>,
    },
    TopShaders {
        file: PathBuf,
        #[arg(long = "n", default_value_t = 20)]
        n: usize,
        #[arg(long)]
        window: Option<FrameWindow>,
        #[arg(long)]
        json: bool,
    },
    /// Rank functions by on-CPU samples of a `--cpu-profile` capture.
    TopCpu {
        file: PathBuf,
        #[arg(long = "n", default_value_t = 20)]
        n: usize,
        #[arg(long)]
        window: Option<FrameWindow>,
        /// Group by thread name, each group with its own top functions.
        #[arg(long)]
        by_thread: bool,
        #[arg(long)]
        json: bool,
    },
    /// Write the shader list of a pair capture (`VSV_CAPTURE_PAIRS=<file>`), for a run whose shaders carry no names.
    PairList {
        /// A JSON object of shader hash to name.
        names: PathBuf,
        /// characters, skinned, objects or all; several joined by commas.
        #[arg(long, default_value = "characters", value_parser = PairSelection::parse)]
        select: PairSelection,
        #[arg(long)]
        out: PathBuf,
    },
    Export {
        file: PathBuf,
        #[arg(long, value_enum, default_value_t = ExportFormat::Perfetto)]
        format: ExportFormat,
        #[arg(long)]
        out: PathBuf,
        #[arg(long)]
        window: Option<FrameWindow>,
    },
}

#[derive(Debug, Clone, Copy, PartialEq, Eq, ValueEnum)]
pub enum ExportFormat {
    Perfetto,
}

pub fn run_from_args<I, S>(args: I) -> anyhow::Result<()>
where
    I: IntoIterator<Item = S>,
    S: Into<OsString>,
{
    let mut stdout = io::stdout().lock();
    run_from_args_to_writer(args, &mut stdout)
}

pub fn run_from_args_to_writer<I, S, W>(args: I, out: &mut W) -> anyhow::Result<()>
where
    I: IntoIterator<Item = S>,
    S: Into<OsString>,
    W: Write,
{
    let os_args: Vec<OsString> = args.into_iter().map(Into::into).collect();
    let cli = Cli::try_parse_from(os_args)?;
    execute(cli.command, out)
}

fn execute<W: Write>(cmd: Command, out: &mut W) -> anyhow::Result<()> {
    match cmd {
        Command::Summary { file, window, json } => {
            let cap = read_capture_file(&file)
                .with_context(|| format!("failed to read capture {}", file.display()))?;
            let report = summarize(&cap, window.as_ref());
            if json {
                writeln!(out, "{}", serde_json::to_string_pretty(&report)?)?;
            } else {
                write!(out, "{}", format_summary_text(&report, window.as_ref()))?;
            }
        }
        Command::Flight { file, json } => {
            let cap = read_capture_file(&file)
                .with_context(|| format!("failed to read capture {}", file.display()))?;
            let report = flight_report(&cap);
            if json {
                writeln!(out, "{}", serde_json::to_string_pretty(&report)?)?;
            } else {
                write!(out, "{}", format_flight(&report).map_err(anyhow::Error::msg)?)?;
            }
        }
        Command::Query {
            file,
            metrics,
            window,
            format,
        } => {
            let cap = read_capture_file(&file)
                .with_context(|| format!("failed to read capture {}", file.display()))?;
            let rows = query_metrics(&cap, &metrics, window.as_ref())?;
            let rendered = format_query(&rows, format)?;
            write!(out, "{rendered}")?;
            if !rendered.ends_with('\n') {
                writeln!(out)?;
            }
        }
        Command::Diff {
            base,
            cand,
            markdown,
            label,
            window,
        } => {
            let base_cap = read_capture_file(&base)
                .with_context(|| format!("failed to read base capture {}", base.display()))?;
            let cand_cap = read_capture_file(&cand)
                .with_context(|| format!("failed to read candidate capture {}", cand.display()))?;
            let derived_label = label.or_else(|| {
                cand.file_stem()
                    .and_then(|s| s.to_str())
                    .map(ToOwned::to_owned)
            });
            let report = diff_captures(
                &base_cap,
                &cand_cap,
                window.as_ref(),
                derived_label.as_deref(),
            );
            if markdown {
                write!(out, "{}", format_diff_markdown(&report))?;
            } else {
                write!(out, "{}", format_diff_table(&report))?;
            }
        }
        Command::TopShaders {
            file,
            n,
            window,
            json,
        } => {
            let cap = read_capture_file(&file)
                .with_context(|| format!("failed to read capture {}", file.display()))?;
            let report = top_shaders(&cap, n, window.as_ref());
            if json {
                writeln!(out, "{}", serde_json::to_string_pretty(&report)?)?;
            } else {
                write!(out, "{}", format_top_shaders_table(&report, window.as_ref()))?;
            }
        }
        Command::TopCpu {
            file,
            n,
            window,
            by_thread,
            json,
        } => {
            let cap = read_capture_file(&file)
                .with_context(|| format!("failed to read capture {}", file.display()))?;
            let report = top_cpu(&cap, n, window.as_ref(), by_thread);
            if json {
                writeln!(out, "{}", serde_json::to_string_pretty(&report)?)?;
            } else {
                write!(out, "{}", format_top_cpu_text(&report, by_thread, window.as_ref()))?;
            }
        }
        Command::PairList { names, select, out: out_path } => {
            let text = std::fs::read_to_string(&names).with_context(|| format!("failed to read {}", names.display()))?;
            let names: std::collections::BTreeMap<String, String> = serde_json::from_str(&text).context("not an object of shader hash to name")?;
            let parsed: Vec<(u64, &str)> = names
                .iter()
                .map(|(hash, name)| Ok((u64::from_str_radix(hash, 16).with_context(|| format!("{hash:?} is no shader hash"))?, name.as_str())))
                .collect::<anyhow::Result<_>>()?;
            let list = PairList::from_names(parsed, &select);
            anyhow::ensure!(!list.is_empty(), "no shader in the file is part of a {} pair", select.label());
            std::fs::write(&out_path, list.render()).with_context(|| format!("failed to write {}", out_path.display()))?;
            writeln!(out, "Wrote {} shaders to {}", list.len(), out_path.display())?;
        }
        Command::Export {
            file,
            format,
            out: out_path,
            window,
        } => {
            let cap = read_capture_file(&file)
                .with_context(|| format!("failed to read capture {}", file.display()))?;
            match format {
                ExportFormat::Perfetto => {
                    export_perfetto_to_file(&cap, window.as_ref(), &out_path).with_context(
                        || format!("failed to export Perfetto trace to {}", out_path.display()),
                    )?;
                    writeln!(out, "Exported Perfetto trace to {}", out_path.display())?;
                }
            }
        }
    }
    Ok(())
}
