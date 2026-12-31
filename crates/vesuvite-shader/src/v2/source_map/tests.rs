use super::super::emit_spirv::ProgramEmitter;
use super::super::contracts::{SpirvEmitter, WavePlan};
use super::super::wave::Wave;
use super::super::wave::build::{Build, IntOp, args, caps, options};
use super::super::ir::{Op, SysValue, Ty, Width};
use super::*;

const LDS_AT: usize = 0x20;

/// `lds[id * 4] = id * 3`, with a known address on every step but the multiply.
fn module() -> Module {
    use super::super::wave::build::lds_store;
    let mut b = Build::cs(Width::W32, [64, 1, 1]);
    let lane = b.value(0, Ty::U32, Op::Sys(SysValue::LocalId(0)));
    let three = b.value(0, Ty::U32, Op::Bits(3));
    let data = b.value(0, Ty::U32, Op::Int(IntOp::Mul, args(&[lane, three])));
    let two = b.value(0, Ty::U32, Op::Bits(2));
    let at = b.value(0, Ty::U32, Op::Int(IntOp::Shl, args(&[lane, two])));
    let store = b.effect(0, |after| lds_store(after, at, data));
    b.m.lds_bytes = 256;
    b.m.values[data.index()].offset = 0;
    b.m.values[store.index()].offset = LDS_AT;
    b.m.verify().unwrap();
    b.m
}

fn mapped(m: Module) -> MappedModule {
    let plan = WavePlan::lower(&Wave, m, options(caps(Width::W32, true))).unwrap();
    let plain = ProgramEmitter { report_hash: 0, origins: false }.encode(&plan).unwrap();
    let marked = ProgramEmitter { report_hash: 0, origins: true }.encode(&plan).unwrap();
    assert_eq!(plain.words, marked.words, "recording origins changes no word");
    assert_eq!(plain.layout.origins, None);
    let lowered = IrGraph::of(plan.module());
    let values = origins(&lowered, &[]);
    let ids: Vec<_> = marked.layout.values.iter().map(|&(_, v, id)| (v, id)).collect();
    let rows = rows(&marked.words, marked.layout.origins.as_ref().unwrap(), &ids, &values);
    let guest = vec![GuestInst { addr: LDS_AT as u32, text: "ds_write_b32 v1, v2".into() }];
    let word_count = marked.words.len() as u32;
    let map = SourceMap { stage: HwStage::Cs, word_count, guest, values, rows };
    MappedModule { words: marked.words, map, lowered, constants: Vec::new() }
}

#[test]
fn rows_cover_the_module_and_name_the_value_each_word_lowers() {
    let mm = mapped(module());
    let (map, words) = (&mm.map, &mm.words);
    assert_eq!(map.rows.len(), instructions(words).count());
    let mut end = 5;
    for r in &map.rows {
        assert_eq!(r.word, end);
        end += words[r.word as usize] >> 16;
    }
    assert_eq!(end, map.word_count);

    let stores: Vec<&Row> = map.rows.iter().filter(|r| r.opcode == 62 && r.part == Part::Value).collect();
    assert_eq!(stores.len(), 1, "one LDS store");
    assert_eq!(stores[0].guest, [LDS_AT as u32]);
    assert_eq!(map.guest_of_word(stores[0].word + 1), [LDS_AT as u32], "an operand word maps like its instruction");
    assert!(map.rows_of_guest(LDS_AT as u32).any(|r| r == stores[0]));

    let product = map.rows.iter().find(|r| r.opcode == 132).expect("the multiply is emitted");
    let value = product.values[0];
    assert!(map.of_value(value).unwrap().op.contains("Int(Mul)"), "{:?}", map.of_value(value));
    assert_eq!(product.guest, [] as [u32; 0], "a dropped address stays unknown");
    assert!(map.rows_of_value(value).any(|r| r == product));
    assert_eq!(map.of_result(product.result), Some(product));
    assert_eq!((map.at_word(4), map.at_word(map.word_count)), (None, None));
}

#[test]
fn the_text_format_round_trips_and_rejects_damage() {
    let mut map = mapped(module()).map;
    map.values[2].pass = Some("opt::gvn".into());
    let text = map.to_string();
    assert_eq!(text.parse::<SourceMap>().unwrap(), map);
    assert!("".parse::<SourceMap>().is_err());
    assert!(text.replacen("vesuvite-source-map 1", "vesuvite-source-map 9", 1).parse::<SourceMap>().is_err());
    assert!(text.replacen("\nV v1 ", "\nV v7 ", 1).parse::<SourceMap>().is_err());
    assert!(format!("{text}X 1\n").parse::<SourceMap>().is_err());
}

#[test]
fn line_instructions_carry_the_guest_address_and_leave_a_valid_module() {
    let mm = mapped(module());
    let lined = mm.with_lines("shader.rdna2");
    crate::spirv_val::validate_words(&lined, "vulkan1.3").expect("the annotated module validates");
    let kept: Vec<u32> = instructions(&lined)
        .filter(|&(_, op, _)| !matches!(op, 7 | 8 | 317))
        .flat_map(|(at, _, len)| lined[at..at + len].to_vec())
        .collect();
    assert_eq!(kept, mm.words[5..], "only debug instructions are added");
    let mut line = None;
    for (at, op, _) in instructions(&lined) {
        match op {
            8 => line = Some(lined[at + 2]),
            317 => line = None,
            62 => assert_eq!(line, Some(LDS_AT as u32)),
            132 => assert_eq!(line, None),
            _ => {}
        }
    }
}
