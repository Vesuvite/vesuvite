//! Raw buffer views read at every edge, a dword at a time: a read past the end gives zero.
//! Constants at a fixed offset are read by whole `vec4`s at a card address without an end, so only what lies inside a view is asked of them; at an offset the shader works out, they are read by their slot.
use super::child::{ChildOutcome, run_set0_child, set0_child_active, set0_child_done};
use super::robust_ssbo_oob::{
    LANES, OUT_SENTINEL, Program, create_card_buffer_with_words, create_pso, dispatch_and_read, read_out_word, reset_out_tex, setup, table_words,
    translate_v2_d3, v2_device_spirv_options,
};
use super::*;
use vesuvite_gpu_abi::ViewWrite;
use vesuvite_gpu_abi::push_plan::Kind;
use vesuvite_gpu_abi::view_record::{START_SHIFT, start_in_descriptor};
use vesuvite_shader::ResourceType;

const CHILD: &str = "constant_view_rows::constant_view_rows_child";
const WORDS: u32 = 128;
/// Behind the slots of the fixture.
const FIRST_SLOT: u32 = 32;

/// A view of `asked` words from word `at` of the buffer on, which shows the first `shows` of them.
struct View {
    at: u32,
    asked: u32,
    shows: u32,
}

const VIEWS: [View; 6] = [
    View { at: 4, asked: 64, shows: 64 },
    // Ends where the buffer does.
    View { at: 116, asked: 64, shows: 12 },
    View { at: 20, asked: 20, shows: 20 },
    // Starts inside the 16 bytes a descriptor starts on.
    View { at: 1, asked: 12, shows: 12 },
    // These end inside a `vec4`.
    View { at: 4, asked: 5, shows: 5 },
    View { at: 8, asked: 6, shows: 6 },
];

/// The end of the 80-byte view: its last twelve bytes with the four past them, and those alone.
const PAST_80: [(u8, u32); 2] = [(4, 68), (1, 80)];

const FIXED: [(u8, u32); 14] = [
    (1, 0), (1, 12), (1, 20), (4, 0), (4, 16), (4, 4), (3, 12), (4, 40), (2, 44), (4, 240), (4, 252), (4, 256), (1, 1 << 20), (4, 0xFFFF_FFF0),
];

/// First word and number of words of the constants; the first of them is read at `16 * lane` too.
const CONSTANTS: [(u32, u32); 3] = [(0, WORDS), (4, 64), (116, 12)];
/// Inside each of [`CONSTANTS`].
const INSIDE: [(u8, u32); 7] = [(1, 0), (1, 20), (4, 0), (4, 16), (4, 4), (3, 12), (4, 32)];

/// View, offset (`None`: `16 * lane`) and dword behind an output word.
type Ask = (usize, Option<u32>, u32);

fn word(i: u32) -> u32 {
    0x1000_0000 | (i * 0x101 + 1)
}

/// Loads at the offsets `fixed` gives for each view, and at `16 * lane` where `lanes` says so.
fn program(views: usize, fixed: impl Fn(usize) -> Vec<(u8, u32)>, lanes: impl Fn(usize) -> bool) -> (Program, Vec<Ask>) {
    let (mut p, mut asks) = (Program::new(), Vec::new());
    for k in 0..views {
        p.bind_buf(k as u32);
        for (n, offset) in fixed(k) {
            p.load_buf(&format!("v{k}.{}", asks.len()), n, offset, 0, None);
            asks.extend((0..u32::from(n)).map(|d| (k, Some(offset), d)));
        }
        if lanes(k) {
            p.load_lane_rows(&format!("v{k}.lane"));
            asks.extend((0..4).map(|d| (k, None, d)));
        }
    }
    let p = p.finish();
    assert_eq!(asks.len(), p.labels.len());
    (p, asks)
}

fn raw_program() -> (Program, Vec<Ask>) {
    let own = |k| match k {
        0 => &FIXED[..],
        2 => &PAST_80[..],
        _ => &[],
    };
    program(VIEWS.len(), |k| own(k).iter().copied().chain([(4, 16), (1, 16), (4, 12)]).collect(), |_| true)
}

/// What the table gives [`constants_program`]: every address, and the slot of the first, which is also read at `16 * lane`.
fn constants_table(address: impl Fn(u32) -> u64, slot: u64) -> Vec<(u16, Kind, u64)> {
    let addresses = CONSTANTS.iter().zip(0..).map(|(&(at, _), entry)| (entry, Kind::Constant, address(at)));
    std::iter::once((0, Kind::Slot, slot)).chain(addresses).collect()
}

fn constants_program() -> (Program, Vec<Ask>) {
    program(CONSTANTS.len(), |_| INSIDE.to_vec(), |k| k == 0)
}

/// Shows `view` at `slot`; the slot word of its record.
fn show(backend: &records::Records, buffer: BufferId, slot: u32, view: &View) -> u64 {
    let at = backend.buffer_gpu_address(buffer) + u64::from(view.at) * 4;
    let status = if view.at + view.asked > WORDS {
        let desc = BufferSrvDesc {
            format: DxgiFormat::R32_TYPELESS,
            first_element: u64::from(view.at),
            num_elements: view.asked,
            structure_byte_stride: 0,
            flags: 1,
            byte_offset: 0,
        };
        assert_eq!(start_in_descriptor(at), 0);
        backend.write_srv_buffer_checked(backend.set(), slot, buffer, &desc)
    } else {
        backend.write_final_buffer(slot, at, u64::from(view.asked) * 4)
    };
    assert_eq!(status, ViewWrite::Written);
    u64::from(slot | start_in_descriptor(at) << START_SHIFT)
}

fn run_views(backend: &records::Records, mode: &str) {
    let words: Vec<u32> = (0..WORDS).map(word).collect();
    let buffer = create_card_buffer_with_words(backend, u64::from(WORDS) * 4, &words, false);
    let fx = setup(backend);
    let wave = backend.capabilities().max_wave_size.max(32);
    let run = |(prog, asks): (Program, Vec<Ask>), kind: ResourceType, views: usize, table: &[(u16, Kind, u64)], salt: u64, want: &dyn Fn(usize, u64) -> u32| {
        let shader = translate_v2_d3(&prog, kind, views as u32, wave, v2_device_spirv_options(backend, wave), "constant_view_rows");
        let pso = create_pso(backend, &shader, salt);
        reset_out_tex(backend, &fx.out);
        let bytes = dispatch_and_read(backend, &fx, pso, &table_words(&shader, backend.host_block(), table), false).0;
        backend.destroy_pipeline(pso);
        for lane in 0..LANES {
            for (label, &(view, offset, d)) in prog.labels.iter().zip(&asks) {
                let dword = u64::from(offset.unwrap_or(16 * lane)) / 4 + u64::from(d);
                let got = read_out_word(&bytes, &fx.out, &prog, label, lane);
                let ctx = format!("{mode}: {kind:?} {view} lane {lane} offset {offset:?} dword {d}");
                assert_ne!(got, OUT_SENTINEL, "{ctx}: unwritten");
                assert_eq!(got, want(view, dword), "{ctx}");
            }
        }
    };

    let slots: Vec<_> = VIEWS.iter().zip(0..).map(|(view, entry)| (entry, Kind::Slot, show(backend, buffer, FIRST_SLOT + u32::from(entry), view))).collect();
    run(raw_program(), ResourceType::Srv, VIEWS.len(), &slots, 0xC802, &|view, dword| {
        let View { at, shows, .. } = VIEWS[view];
        if dword < u64::from(shows) { word(at + dword as u32) } else { 0 }
    });
    let base = backend.buffer_gpu_address(buffer);
    let (at, asked) = CONSTANTS[0];
    let slot = show(backend, buffer, FIRST_SLOT + VIEWS.len() as u32, &View { at, asked, shows: asked });
    let table = constants_table(|at| base + u64::from(at) * 4, slot);
    run(constants_program(), ResourceType::Cbv, CONSTANTS.len(), &table, 0xC801, &|view, dword| {
        let (at, words) = CONSTANTS[view];
        assert!(dword < u64::from(words), "a read past the constants' end reaches whatever lies there");
        word(at + dword as u32)
    });
    backend.destroy_buffer(buffer);
    fx.destroy(backend);
}

/// Without a device: the raw views are asked for their slots alone, the constants for their addresses and, where the shader works the offset out, the slot, and no constant is asked for past its view.
#[test]
fn raw_views_go_by_slot_and_constants_by_address() {
    use vesuvite_shader::emit_spirv::SpirvOptions;
    for ((prog, asks), kind, views, table) in [
        (raw_program(), ResourceType::Srv, VIEWS.len(), (0..VIEWS.len() as u16).map(|entry| (entry, Kind::Slot, 7)).collect()),
        (constants_program(), ResourceType::Cbv, CONSTANTS.len(), constants_table(|_| 0x9_0000_0100, 7)),
    ] {
        let shader = translate_v2_d3(&prog, kind, views as u32, 32, SpirvOptions::default(), "constant_view_rows_unit");
        table_words(&shader, 0x5_0000_0040, &table);
        let plan = shader.push_plan.as_ref().expect("a plan under records");
        assert_eq!(plan.words.len(), 1 + table.len(), "{kind:?}: {plan:?}");
        if kind == ResourceType::Cbv {
            let last = |offset: Option<u32>| offset.unwrap_or(16 * (LANES - 1)) / 4;
            assert!(asks.iter().all(|&(view, offset, d)| last(offset) + d < CONSTANTS[view].1));
        }
    }
}

#[test]
fn raw_views_end_where_they_should_and_constants_read_by_vec4s_are_right() {
    for (descriptor_buffer, form) in [("0", "plain"), ("1", "buffer")] {
        let env = [
            ("VSV_VK_DESC_BUFFER", descriptor_buffer),
            ("VSV_VK_FINAL_SET", form),
            ("VSV_VK_COMPUTE_OBJECTS", "0"),
            ("VSV_VK_ROBUST_ACCESS", "0"),
            ("VSV_VK_ROBUST_SSBO_LOADS", "1"),
        ];
        assert_eq!(run_set0_child(CHILD, &env, &[]), ChildOutcome::Ran, "descriptor buffer {descriptor_buffer}");
    }
}

#[test]
#[ignore]
fn constant_view_rows_child() {
    if !set0_child_active(CHILD) {
        return;
    }
    let Some(backend) = records::own() else { return set0_child_done(ChildOutcome::Skipped("no final set 0".into())) };
    let caps = backend.capabilities();
    assert!(caps.pipeline_robustness_ssbo2 && caps.null_descriptor);
    run_views(&backend, if caps.supports_descriptor_buffer { "descbuf" } else { "classic" });
    set0_child_done(ChildOutcome::Ran);
}
