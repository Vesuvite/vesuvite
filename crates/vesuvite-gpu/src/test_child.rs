//! Runs a test alone in a child process, for state the whole process shares.

/// Runs `test_name` alone in a child process with `env_key` set: true in the child, false in the parent once the child's body ran and passed.
pub(crate) fn run_in_isolated_child_with<G>(
    env_key: &str,
    test_name: &str,
    setup: impl FnOnce(&mut std::process::Command) -> G,
) -> bool {
    let entered = format!("isolated child entered: {env_key}");
    if std::env::var_os(env_key).is_some() {
        println!("{entered}");
        return true;
    }
    let mut command = std::process::Command::new(std::env::current_exe().unwrap());
    command.args(["--exact", test_name, "--nocapture"]).env(env_key, "1");
    let _fixture = setup(&mut command);
    let output = command.output().expect("spawn isolated child test");
    let stdout = String::from_utf8_lossy(&output.stdout);
    let stderr = String::from_utf8_lossy(&output.stderr);
    assert!(
        output.status.success() && stdout.contains("1 passed; 0 failed") && stdout.contains(&entered),
        "child test {test_name} did not run this test's body and pass:\nstdout:\n{stdout}\nstderr:\n{stderr}",
    );
    false
}

/// Asks `wait` for one second at a time, at most `seconds` times; its first answer. Counted, not timed: however long the whole process is held, as jobs here are while the game runs, that is one wait.
pub(crate) fn within_waits<T>(seconds: u32, mut wait: impl FnMut(std::time::Duration) -> Option<T>) -> Option<T> {
    (0..seconds).find_map(|_| wait(std::time::Duration::from_secs(1)))
}

/// A title list with a packet that has not run, through the title's own calls; only for a test alone in its process ([`run_in_isolated_child_with`]), as calls on other threads would run it.
pub(crate) struct WaitingList(usize, std::sync::atomic::AtomicBool);

impl WaitingList {
    pub(crate) fn new() -> Self {
        let iid = crate::object::guid(0x5b160d0f, 0xac1b, 0x4185, [0x8b, 0xa8, 0xb3, 0xae, 0x42, 0xa5, 0xa4, 0x55]);
        let mut list: crate::object::This = std::ptr::null();
        let made = crate::list::create_list(std::ptr::null(), 0, 0, std::ptr::dangling(), std::ptr::null(), &raw const iid, &raw mut list);
        assert_eq!(made, crate::object::S_OK);
        let list = Self(list as usize, std::sync::atomic::AtomicBool::new(false));
        list.records();
        list
    }

    pub(crate) fn this(&self) -> crate::object::This {
        self.0 as crate::object::This
    }

    /// `lists`, closed and sent at once in this order.
    pub(crate) fn sends(lists: &[&Self]) {
        for list in lists {
            list.closes();
            list.1.store(true, std::sync::atomic::Ordering::Relaxed);
        }
        crate::list::settle_submitted(&lists.iter().map(|list| list.this()).collect::<Vec<_>>());
    }

    /// One more call of the title's (`IASetPrimitiveTopology`), in a new recording once it was sent.
    pub(crate) fn records(&self) {
        if self.1.swap(false, std::sync::atomic::Ordering::Relaxed) {
            self.resets(false);
        }
        let this = self.0 as crate::object::This;
        // SAFETY: a list of ours; its table's slot 20 takes the list and a topology.
        let topology: extern "win64" fn(crate::object::This, u32) = unsafe { std::mem::transmute(*(*this).table().add(20)) };
        topology(this, 4);
    }

    /// One more call of the title's (`WriteBufferImmediate`'s 32-bit form): a value into title memory at `address`.
    pub(crate) fn writes(&self, address: u64) {
        let this = self.0 as crate::object::This;
        // SAFETY: a list of ours; its table's slot 69 takes the list, an address, a value and two flags.
        let write: extern "win64" fn(crate::object::This, u64, u32, u32, u32) = unsafe { std::mem::transmute(*(*this).table().add(69)) };
        write(this, address, 7, 0, 0);
        assert!(self.waits());
    }

    /// Closed and sent: what it holds has run on return.
    pub(crate) fn sent(&self) {
        self.closes();
        self.1.store(true, std::sync::atomic::Ordering::Relaxed);
        crate::list::settle_submitted(&[self.0 as crate::object::This]);
        crate::list::releases::tests::emptied();
        assert!(!self.waits());
    }

    fn closes(&self) {
        let this = self.0 as crate::object::This;
        // SAFETY: a list of ours; slot 9 of its table closes it.
        let close: extern "win64" fn(crate::object::This) -> i32 = unsafe { std::mem::transmute(*(*this).table().add(9)) };
        assert_eq!(close(this), crate::object::S_OK);
    }

    /// The title's reset, of a list closed or open.
    pub(crate) fn resets(&self, closed: bool) {
        if closed {
            self.closes();
        }
        let this = self.0 as crate::object::This;
        // SAFETY: a list of ours; slot 10 of its table resets it with an allocator and a pipeline.
        unsafe {
            let reset: extern "win64" fn(crate::object::This, crate::object::This, crate::object::This) -> i32 = std::mem::transmute(*(*this).table().add(10));
            assert_eq!(reset(this, std::ptr::dangling(), std::ptr::null()), crate::object::S_OK);
        }
    }

    /// Whether it holds packets that have not run.
    pub(crate) fn waits(&self) -> bool {
        crate::list::pending().is_some()
    }
}

impl Drop for WaitingList {
    fn drop(&mut self) {
        let this = self.0 as crate::object::This;
        // SAFETY: as above; slot 2 is the release.
        let release: extern "win64" fn(crate::object::This) -> u32 = unsafe { std::mem::transmute(*(*this).table().add(2)) };
        assert_eq!(release(this), 0);
    }
}
