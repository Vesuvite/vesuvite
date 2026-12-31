//! The report's line of every list of a frame, read as whoever simulates another split or order from it reads it.

use super::*;
use crate::list::timeline::{Listed, Run, Span, take, waits_lines};
use crate::list::work::Cause;

fn number_at(line: &str, key: &str) -> i64 {
    let (_, rest) = line.split_once(&format!(" {key}=")).unwrap_or_else(|| panic!("{key} in {line}"));
    rest.split(' ').next().and_then(|n| n.parse().ok()).unwrap_or_else(|| panic!("{key} in {line}"))
}

#[derive(Debug)]
struct Read {
    list: usize,
    packets: i64,
    closed: i64,
    /// Who, from when, to when, packets.
    runs: Vec<(String, i64, i64, i64)>,
}

fn read_list(text: &str) -> Read {
    let mut fields = text.split(',');
    let mut number = || fields.next().and_then(|field| field.parse::<i64>().ok()).unwrap_or_else(|| panic!("{text}"));
    let (list, packets, closed) = (number() as usize, number(), number());
    let run = |run: &str| {
        let (who, times) = run.split_once('@')?;
        let (times, packets) = times.split_once('/')?;
        // A time before the first Close has a minus of its own.
        let (began, ended) = times.split_at(1 + times.get(1..)?.find('-')?);
        Some((who.to_owned(), began.parse().ok()?, ended[1..].parse().ok()?, packets.parse().ok()?))
    };
    let runs = fields.map(|text| run(text).unwrap_or_else(|| panic!("{text}"))).collect();
    Read { list, packets, closed, runs }
}

/// The calls of a line: when each was sent, and its lists.
fn read(line: &str) -> Vec<(i64, Vec<Read>)> {
    let calls = line.split_once(" calls=[").and_then(|(_, calls)| calls.strip_suffix("}]")).expect("calls");
    let call = |(n, call): (usize, &str)| {
        let (head, lists) = call.split_once('{').expect("lists");
        let (number, sent) = head.split_once('@').expect("a call's number and time");
        assert_eq!(number, n.to_string());
        (sent.parse().expect("a time"), lists.split("}{").map(read_list).collect())
    };
    calls.split("},").enumerate().map(call).collect()
}

#[test]
fn the_frames_line_holds_every_list_and_adds_up_to_the_waits_line() {
    let Some(_log) = with_workers("frame_line::the_frames_line_holds_every_list_and_adds_up_to_the_waits_line", 2) else { return };
    let _ = take();
    let lists: Vec<TitleList> = (0..40).map(|_| TitleList::new()).collect();
    for (n, list) in (0u32..).zip(&lists) {
        // One that a worker goes after before its Close, one that takes long, and the last is never sent.
        (0..if n == 0 { 5000 } else { 3 + n }).for_each(|_| state::stencil_ref(list.0, n));
        let since = std::time::Instant::now();
        while n == 0 && list.work().holds() && since.elapsed() < WAIT / 40 {
            std::thread::yield_now();
        }
        if n == 7 {
            state::stencil_ref(list.0, SLOW);
        }
        list.close_only();
    }
    let sent: [&[usize]; 3] = [&[3, 1, 2], &[0], &[7, 5, 4, 6]];
    for call in sent {
        settle_submitted(&call.iter().map(|&n| lists[n].0).collect::<Vec<_>>());
    }
    let rest: Vec<This> = lists[8..39].iter().map(|list| list.0).collect();
    settle_submitted(&rest);
    settle_submitted(&rest);
    let since = std::time::Instant::now();
    while lists[39].work().stage() != Stage::Done {
        assert!(since.elapsed() < WAIT);
        std::thread::yield_now();
    }
    // Two frames on, the first one is through.
    crate::queue::present_for_test();
    crate::queue::present_for_test();
    let next = TitleList::new();
    record(&next, 1);
    next.close_only();

    let lines = waits_lines();
    let [waits, frame] = &lines[..] else { panic!("{lines:?}") };
    println!("{waits}\n{frame}");
    assert!(waits.starts_with("list_waits: frames=1 ") && frame.starts_with("list_frame: ") && frame.contains(" part=1/1 "), "{lines:?}");
    assert_eq!((number_at(frame, "closed"), number_at(frame, "sent")), (40, 39));

    let calls = read(frame);
    let order: Vec<Vec<usize>> = calls.iter().map(|(_, lists)| lists.iter().map(|list| list.list).collect()).collect();
    assert_eq!(order[..3], sent);
    assert_eq!(order[3..], [(8..39).collect::<Vec<_>>()], "a list sent again stands where it was sent first");
    let (mut busy, mut last_end, mut ahead) = (0, 0, 0);
    for (sent, list) in calls.iter().flat_map(|(sent, lists)| lists.iter().map(move |list| (sent, list))) {
        assert!(list.runs.len() < 100, "a followed list's pieces are joined: {}", list.runs.len());
        assert!(list.closed <= *sent && list.runs.iter().map(|run| run.3).sum::<i64>() == list.packets && list.packets > 0, "{list:?}");
        for (who, began, ended, packets) in &list.runs {
            assert!(began <= ended && ["s", "w0", "w1"].contains(&who.as_str()), "{list:?}");
            if ended <= &list.closed {
                ahead += packets;
                continue;
            }
            last_end = last_end.max(*ended);
            busy += if who == "s" { 0 } else { ended - began.max(&list.closed) };
        }
    }
    // The list that was never sent is in the frame's sums alone: it is short, and each time is off by less than a microsecond.
    let near = |a: f64, b: f64, by: f64| assert!((a - b).abs() <= by, "{a} against {b}: {lines:?}");
    let of = |key: &str| waits.split_once(key).and_then(|(_, rest)| rest.split([' ', ',', ']']).next()?.parse::<f64>().ok()).unwrap_or_else(|| panic!("{key}"));
    let (span, busy_us) = (number_at(frame, "first_close_to_last_end_us") as f64, number_at(frame, "busy_us") as f64);
    near(span / 1e3, of("first_close_to_last_end_ms="), 0.01);
    near(busy_us / span, of("busy_workers="), 0.01);
    near(ahead as f64, of("followed=[packets="), 0.1);
    assert!(last_end as f64 <= span + 1.0 && span >= 60_000.0, "the long list's run is in it: {lines:?}");
    near(busy as f64, busy_us, 2_000.0);
}

#[test]
fn a_frame_too_long_for_one_line_goes_on_in_the_next_between_two_lists() {
    let run = |began, ended, packets, cause| Run { began, ended, packets, cause };
    let list = |number, sent, runs| Listed { number, closed: 1_000_000 + number * 10_000, sent, runs };
    let span = Span {
        frame: 9,
        first_close: 1_000_000,
        last_end: 3_000_000,
        busy: 20_000,
        closed: 4,
        lists: vec![list(1, 2_000_000, 0..2), list(0, 2_000_000, 2..3), list(3, 2_500_000, 3..3)],
        runs: vec![
            (run(400_000, 500_000, 7, Cause::Worker), Some(1)),
            (run(1_990_000, 2_010_000, 2, Cause::Object), None),
            (run(2_100_000, 2_200_000, 5, Cause::Submission), None),
        ],
        no_room: 2,
    };
    let line = |part, calls: String| format!("list_frame: frame=9 part={part} first_close_to_last_end_us=2000 busy_us=20 closed=4 sent=5 no_room=2 calls=[{calls}]");
    let [a, b, c] = ["{1,9,10,w1@-600--500/7,object@990-1010/2}", "{0,5,0,s@1100-1200/5}", "{3,0,30}"];
    assert_eq!(span.lines(1000), [line("1/1", format!("0@1000{a}{b},1@1500{c}"))]);
    assert_eq!(span.lines(80), [line("1/2", format!("0@1000{a}{b}")), line("2/2", format!("1@1500{c}"))]);
    assert_eq!(span.lines(60), [line("1/2", format!("0@1000{a}")), line("2/2", format!("0@1000{b},1@1500{c}"))]);
    let read = read(&span.lines(1000)[0]);
    assert_eq!((read[0].0, read[0].1[0].runs[0].clone(), read[1].1[0].runs.len()), (1000, ("w1".to_owned(), -600, -500, 7), 0));
}

#[test]
fn a_list_sent_when_its_frame_is_through_and_one_a_full_frame_has_no_room_for_are_counted() {
    let Some(_log) = with_workers("frame_line::a_list_sent_when_its_frame_is_through_and_one_a_full_frame_has_no_room_for_are_counted", 1) else { return };
    let _ = take();
    let closed = |n: u32| {
        let list = TitleList::new();
        record(&list, n);
        list.close_only();
        list
    };
    let present = || crate::queue::present_for_test();
    // The first frame goes on while nothing is presented: 1,024 lists fit.
    let late = closed(1);
    for n in 0..1030 {
        settle(closed(n).0);
    }
    present();
    present();
    let next = closed(1);
    settle(late.0);
    settle(next.0);
    let lines = waits_lines();
    assert!(lines[0].contains(" sent_late=1 "), "{}", lines[0]);
    let head = lines[1].split_once(" calls=").expect("a frame").0;
    assert_eq!((number_at(head, "closed"), number_at(head, "sent"), number_at(head, "no_room")), (1031, 1030, 6), "{head}");
    assert_eq!(lines[1..].iter().map(|line| line.matches('{').count()).sum::<usize>(), 1024);
}
