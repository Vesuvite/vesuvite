//! For card tests: the checked wait that [`Host::wait_idle`] is not.

use super::*;

impl Host {
    /// Waits `ns` at most for exactly the submission `list` went in, and says why the card is not known to be through with it.
    pub(crate) fn through_with(&self, list: &HostList, ns: u64) -> Result<(), String> {
        let value = list.last_submit.load(Ordering::Acquire);
        if value == 0 {
            return Err("it was never submitted".into());
        }
        match self.backend.fence_wait_cpu(self.fence, value, ns) {
            Ok(true) => {}
            Ok(false) => return Err(format!("value {value} did not come within {ns} ns, the card is at {}", self.completed_fence_value())),
            Err(error) => return Err(format!("the wait for value {value}: {error}")),
        }
        // A lost card may report every value as reached.
        let (done, sent) = (self.completed_fence_value(), self.fence_value.load(Ordering::Acquire));
        if !(value..=sent).contains(&done) {
            return Err(format!("the card reports value {done}, sent were {value} to {sent}"));
        }
        self.reap_in_flight();
        Ok(())
    }
}
