//! Which messages are left to NVIDIA's library: with the ring the layer's callback fills, and the judge of the card tests.

use ash::vk::ObjectType;

use super::heard::{Heard, Judge, text_of_ngx};
use super::report::{NvidiasCall, Object, Report};
use crate::instance::recent::{MAX_RECENT_DEBUG_MESSAGES, Recent};

/// The texts of the card's log of 30 December 2026, which cut the first six at 900 characters. Their other fields were never kept, so no test can replay these messages whole.
const REAL: &str = include_str!("ngx_hazards.txt");

const LIST: u64 = 0x5555_0000;
const OUTPUT: u64 = 0x71;

fn real() -> Vec<String> {
    REAL.lines().map(str::to_owned).collect()
}

/// A report of `text` as NVIDIA's own would be: the written resource and the list among the objects, a region of NVIDIA's, during its call.
fn nvidias(text: &str) -> Report {
    let handle = text.split("0x").nth(1).map_or(1, |t| u64::from_str_radix(&t[..t.find(|c: char| !c.is_ascii_hexdigit()).unwrap_or(t.len())], 16).unwrap());
    let object = |kind, handle, name: &str| Object { kind, handle, name: name.into() };
    Report {
        text: text.into(),
        id: (0x5c0e_c5d6, "SYNC-HAZARD-WRITE-AFTER-WRITE".into()),
        objects: vec![object(ObjectType::COMMAND_BUFFER, LIST, ""), object(ObjectType::IMAGE, handle, "nv.ngx.dlssg.resource")],
        regions: vec!["nv.ngx.dlssg.Evaluate".into()],
        queue_regions: Vec::new(),
        thread: std::thread::current().id(),
        in_nvidias_call: true,
    }
}

fn hears(reports: impl IntoIterator<Item = Report>) -> Heard {
    let mut ring = Recent::new();
    reports.into_iter().for_each(|report| ring.push(report));
    ring.take()
}

fn judged(reports: impl IntoIterator<Item = Report>, list: Option<(u64, u64)>) -> (Vec<String>, bool) {
    let mut judge = Judge::default();
    judge.knows_ours([OUTPUT, 0x72]);
    judge.hears(hears(reports), list);
    judge.verdict()
}

#[track_caller]
fn is_red(begins: &str, report: Report) {
    let (lines, green) = judged([report.clone()], Some((LIST, 1)));
    assert!(!green && lines[0] == "1 messages" && lines[1].starts_with(begins) && lines[1].contains(&report.text), "{lines:#?}");
}

const OURS: &str = "RED names a handle of ours 1x";
const WHOSE: &str = "RED cannot tell whose 1x";
const RED: &str = "RED 1x";

fn clear() -> Report {
    nvidias(&real()[0])
}

#[test]
fn the_nine_texts_of_the_card_are_of_two_kinds() {
    let kinds: Vec<_> = real().iter().map(|text| text_of_ngx(text).expect("NVIDIA's own").0).collect();
    let count = |kind: &str| kinds.iter().filter(|k| *k == kind).count();
    assert_eq!(count("vkCmdClearColorImage WRITE_AFTER_WRITE behind vkCmdPipelineBarrier"), 6);
    assert_eq!(count("vkCmdFillBuffer WRITE_AFTER_WRITE behind vkCmdFillBuffer"), 3);
    assert!(!hears(real().iter().map(|text| nvidias(text))).complete(), "the ninth says that the layer's limit was reached");
}

#[test]
fn whole_reports_of_nvidias_own_are_counted_and_not_judged() {
    let copy = real()[6].replace("vkCmdFillBuffer", "vkCmdCopyBuffer");
    let (lines, green) = judged((0..1000).map(|i| nvidias(&real()[i % 8])).chain([nvidias(&copy)]), Some((LIST, 1)));
    assert!(green, "{lines:#?}");
    assert_eq!(lines[0], "1001 hazards inside NVIDIA's library, not judged, and no other messages");
    assert!(lines[1].starts_with(&format!("not judged, 750x vkCmdClearColorImage WRITE_AFTER_WRITE behind vkCmdPipelineBarrier, the first: {}", real()[0])));
    assert!(lines[2].starts_with("not judged, NEW KIND 1x vkCmdCopyBuffer WRITE_AFTER_WRITE behind vkCmdCopyBuffer"));
    assert!(lines[3].starts_with("not judged, 250x vkCmdFillBuffer") && lines.len() == 4);
}

#[test]
fn a_picture_of_ours_with_nvidias_name_is_red() {
    let text = real()[0].replacen("0x41c400000041c4", "0x71", 1);
    is_red(OURS, nvidias(&text));
    // In the text alone.
    let mut report = clear();
    report.text = text;
    is_red(OURS, report);
}

#[test]
fn an_object_or_a_region_of_ours_in_the_other_fields_is_red() {
    let with = |kind, handle, name: &str| {
        let mut report = clear();
        report.objects.push(Object { kind, handle, name: name.into() });
        report
    };
    is_red(OURS, with(ObjectType::IMAGE, OUTPUT, "vesuvite.framegen.input"));
    is_red(OURS, with(ObjectType::IMAGE_VIEW, 0x72, "nv.ngx.dlssg.resource"));
    is_red(OURS, with(ObjectType::COMMAND_BUFFER, LIST + 1, ""));
    // One that the listing of ours does not have.
    is_red(RED, with(ObjectType::SAMPLER, 0x99, ""));
    for regions in [vec!["vesuvite.flush_pending_barriers"], vec!["nv.ngx.dlssg.Evaluate", "a frame"], vec!["a pass", "nv.ngx.dlssg.Evaluate"]] {
        is_red(RED, Report { regions: regions.into_iter().map(String::from).collect(), ..clear() });
    }
    is_red(RED, Report { queue_regions: vec!["a frame".into()], ..clear() });
}

#[test]
fn a_command_of_ours_ahead_of_the_raw_call_is_red() {
    is_red(RED, Report { in_nvidias_call: false, ..clear() });
    // The mark itself: neither before nor behind the call, nor on another thread.
    let marked = || unsafe { Report::of(String::new(), std::ptr::null()) }.in_nvidias_call;
    NvidiasCall::count();
    assert!(!marked());
    let mark = NvidiasCall::begins();
    assert!(marked() && !std::thread::scope(|s| s.spawn(marked).join().unwrap()));
    drop(mark);
    assert!(!marked());
    assert_eq!((NvidiasCall::count(), NvidiasCall::count()), (1, 0));
}

#[test]
fn a_report_that_lacks_a_field_is_red() {
    is_red(WHOSE, Report { objects: Vec::new(), ..clear() });
    for missing in 0..2 {
        let mut report = clear();
        report.objects.remove(missing);
        is_red(WHOSE, report);
    }
    is_red(RED, Report { regions: Vec::new(), ..clear() });
    is_red(RED, Report { id: (0, String::new()), ..clear() });
}

#[test]
fn a_text_that_names_anything_else_is_red() {
    let [clear, fill] = [0, 6].map(|i| real()[i].clone());
    let (object, earlier) = ("[nv.ngx.dlssg.resource]", "[nv.ngx.dlssg.Evaluate]");
    let texts = [
        "vkCmdCopyBuffer(): WRITE_AFTER_WRITE hazard detected. vkCmdCopyBuffer writes to VkBuffer 0x4a[another], which was previously written by another vkCmdCopyBuffer command. ".into(),
        clear.replace(object, "[colour without the interface]"),
        clear.replace(object, ""),
        fill.replace(earlier, ""),
        fill.replace(earlier, "[frame generation]"),
        fill.replace(object, "[not nv.ngx.dlssg.resource]"),
        format!("{clear}{} VkImage 0x7b[another]", " ".repeat(2000)),
        format!("{clear}{} VkImage 0x7b", " ".repeat(2000)),
        "vkCmdClearColorImage(): image VkImage 0x4a[nv.ngx.dlssg.resource] was created without VK_IMAGE_USAGE_TRANSFER_DST_BIT. ".into(),
        clear.replace("WRITE_AFTER_WRITE hazard detected", "WRITE_AFTER_WRITE suspected"),
        clear.replace("vkCmdClearColorImage", "vkQueueSubmit2"),
    ];
    texts.iter().for_each(|text| is_red(RED, nvidias(text)));
    is_red(OURS, nvidias(&format!("{clear}{} VkImage 0x71", " ".repeat(2000))));
}

#[test]
fn a_list_of_more_or_less_than_one_evaluate_excuses_nothing() {
    for evaluates in [0, 2, 200] {
        let (lines, green) = judged([clear()], Some((LIST, evaluates)));
        assert!(!green && lines[1].starts_with(RED), "{evaluates}: {lines:#?}");
    }
    let (lines, green) = judged([clear()], None);
    assert!(!green && lines[1].starts_with(OURS), "in no list, so its command buffer is not the one recorded: {lines:#?}");
}

#[test]
fn a_dropped_message_is_red_and_nvidias_drop_none() {
    let other = |i: usize| nvidias(&format!("message {i}"));
    let (lines, green) = judged((0..MAX_RECENT_DEBUG_MESSAGES + 3).map(other), Some((LIST, 1)));
    assert!(!green && lines[0] == format!("{MAX_RECENT_DEBUG_MESSAGES} messages") && lines[1].starts_with("LOST: 3 messages"), "{lines:#?}");

    let heard = hears([other(0)].into_iter().chain((0..1000).map(|i| nvidias(&real()[i % 8]))));
    assert!(heard.complete());
    assert_eq!(heard.all().len(), 1001);
    let ring = (0..=MAX_RECENT_DEBUG_MESSAGES).map(other);
    assert_eq!(hears(ring).all().last().unwrap(), "1 messages were lost, 0 kinds limited");
}
