use std::sync::mpsc::channel;
use std::time::{Duration, Instant};

use super::*;

const LONG: Duration = Duration::from_secs(30);

fn until(what: &str, is: impl Fn() -> bool) {
    let began = Instant::now();
    while !is() {
        assert!(began.elapsed() < LONG, "{what}");
        std::thread::sleep(Duration::from_millis(1));
    }
}

#[test]
fn lines_are_said_on_their_own_thread_in_order_and_are_not_free_meanwhile() {
    static LINES: Lines = Lines::new();
    static OTHERS: Lines = Lines::new();
    let ((go, wait), (said, heard)) = (channel::<()>(), channel());
    assert!(LINES.free());
    let first = said.clone();
    LINES.say(move || {
        wait.recv().unwrap();
        first.send((1, std::thread::current().name().map(str::to_owned))).unwrap();
    });
    // The thread that handed them over goes on while they stand.
    assert!(!LINES.free() && OTHERS.free(), "each kind for itself");
    OTHERS.say(move || said.send((2, None)).unwrap());
    assert!(heard.try_recv().is_err());
    go.send(()).unwrap();
    assert_eq!(heard.recv_timeout(LONG).unwrap(), (1, Some("vesuvite-report".to_owned())));
    assert_eq!(heard.recv_timeout(LONG).unwrap().0, 2);
    until("they are out", || LINES.free() && OTHERS.free());
}

#[test]
fn a_line_that_panics_leaves_the_next_ones_a_thread() {
    static LINES: Lines = Lines::new();
    LINES.say(|| panic!("a line of the test's"));
    until("a broken line is over", || LINES.free());
    let (said, heard) = channel();
    LINES.say(move || said.send(()).unwrap());
    heard.recv_timeout(LONG).unwrap();
}
