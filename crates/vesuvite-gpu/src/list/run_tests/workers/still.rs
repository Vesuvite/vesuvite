//! [`while_none_records`]: every recording held at once, or none after the limit.

use super::*;
use crate::list::while_none_records;

#[test]
fn a_look_waits_for_the_thread_that_records_and_gives_up_after_its_limit() {
    let Some(_log) = with_workers("still::a_look_waits_for_the_thread_that_records_and_gives_up_after_its_limit", 0) else { return };
    let lists: Vec<TitleList> = (0..3).map(|_| TitleList::new()).collect();
    assert_eq!(while_none_records(WAIT, || 1), Some(1), "nobody records");
    let work = lists[1].work().clone();
    let done = Arc::new(AtomicBool::new(false));
    let (begun, on_begin) = mpsc::channel();
    let (let_go, on_let_go) = mpsc::channel::<()>();
    let thread = std::thread::spawn({
        let done = done.clone();
        move || {
            let held = work.lock();
            begun.send(()).unwrap();
            on_let_go.recv_timeout(WAIT).unwrap();
            // The look below stands and waits by now, or finds it done: it must see it either way.
            std::thread::sleep(Duration::from_millis(20));
            done.store(true, Ordering::Release);
            drop(held);
        }
    });
    on_begin.recv_timeout(WAIT).unwrap();
    assert_eq!(while_none_records(Duration::from_millis(5), || panic!("a thread still records")), None::<()>);
    drop(lists[0].work().lock());
    let_go.send(()).unwrap();
    assert_eq!(while_none_records(WAIT, || done.load(Ordering::Acquire)), Some(true));
    thread.join().unwrap();
    drop(TitleList::new());
    assert_eq!(while_none_records(WAIT, || 2), Some(2), "lists come and go afterwards");
}
