#![cfg(target_os = "linux")]

#[path = "shader_math_oracle/asm.rs"]
mod asm;
#[allow(dead_code)]
#[path = "shader_math_oracle/container.rs"]
mod container;
#[allow(dead_code)]
#[path = "shader_math_oracle/corpus_diff.rs"]
mod corpus_diff;
#[allow(dead_code)]
#[path = "shader_math_oracle/gpu.rs"]
mod gpu;
#[allow(dead_code)]
#[path = "shader_math_oracle/kernels.rs"]
mod kernels;
#[allow(dead_code)]
#[path = "shader_math_oracle/oracle.rs"]
mod oracle;
#[allow(dead_code)]
#[path = "shader_math_oracle/ref_eval.rs"]
mod ref_eval;

#[path = "shader_graphics_oracle/capture.rs"]
mod capture;
#[path = "shader_graphics_oracle/device.rs"]
mod device;
#[path = "shader_graphics_oracle/draw.rs"]
mod draw;
#[path = "shader_graphics_oracle/fixture.rs"]
mod fixture;
#[path = "shader_graphics_oracle/judge.rs"]
mod judge;
#[path = "shader_graphics_oracle/runner.rs"]
mod runner;
#[path = "shader_graphics_oracle/split_draw_tests.rs"]
mod split_draw_tests;

#[path = "playtest_replay/mod.rs"]
mod playtest_replay;
