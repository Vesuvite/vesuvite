fn main() -> anyhow::Result<()> {
    vesuvite_perf::run_from_args(std::env::args_os())
}
