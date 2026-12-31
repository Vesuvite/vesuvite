fn main() -> Result<(), Box<dyn std::error::Error>> {
    println!("cargo:rerun-if-changed=../../proto/vesuvite/perf/v1/capture.proto");
    let fds = protox::compile(["vesuvite/perf/v1/capture.proto"], ["../../proto"])?;
    let mut config = prost_build::Config::new();
    config.type_attribute(".", "#[derive(serde::Serialize, serde::Deserialize)]");
    config.compile_fds(fds)?;
    Ok(())
}
