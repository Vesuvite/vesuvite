//! What a card test gave to the card: nothing of it is freed before the wait for exactly that submission has succeeded.

/// What one submission uses. Only [`Self::back`] gives it out again. In every other case, a failed wait and a failed check anywhere in between among them, it is leaked on purpose, said, and the test is red.
pub(crate) struct Held<T> {
    uses: Option<T>,
    what: &'static str,
}

impl<T> Held<T> {
    /// Holds `uses`, then submits: a submission that fails or panics half way may have reached the card too.
    pub(crate) fn sent(what: &'static str, uses: T, submit: impl FnOnce(&T)) -> Self {
        let held = Self { uses: Some(uses), what };
        submit(held.uses.as_ref().expect("held since the line above"));
        held
    }

    /// `through` waits, for a bounded time, for exactly this submission.
    pub(crate) fn back(mut self, through: impl FnOnce(&T) -> Result<(), String>) -> T {
        if let Err(why) = through(self.uses.as_ref().expect("only this call takes it")) {
            panic!("{}: the card is not known to be through with it: {why}", self.what);
        }
        self.uses.take().expect("only this call takes it")
    }
}

impl<T> std::ops::Deref for Held<T> {
    type Target = T;
    fn deref(&self) -> &T {
        self.uses.as_ref().expect("only `back` takes it")
    }
}

impl<T> Drop for Held<T> {
    fn drop(&mut self) {
        let Some(uses) = self.uses.take() else { return };
        std::mem::forget(uses);
        println!("LEAKED on purpose, the card may still use it: {}", self.what);
        assert!(std::thread::panicking(), "{}: sent, and nobody waited for it", self.what);
    }
}
