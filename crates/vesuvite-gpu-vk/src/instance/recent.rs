//! The validation layer's last messages.

use std::collections::VecDeque;

pub(crate) const MAX_RECENT_DEBUG_MESSAGES: usize = 64;

/// A test keeps the whole report of the callback.
#[cfg(not(test))]
type Message = String;
#[cfg(test)]
type Message = crate::card_test::report::Report;

pub(crate) struct Recent {
    kept: VecDeque<Message>,
    /// A test asks for every message: what is sorted out ahead of the ring, and what the ring lost.
    #[cfg(test)]
    heard: crate::card_test::heard::Heard,
}

impl Recent {
    pub(crate) fn new() -> Self {
        Self {
            kept: VecDeque::with_capacity(MAX_RECENT_DEBUG_MESSAGES),
            #[cfg(test)]
            heard: Default::default(),
        }
    }

    pub(crate) fn push(&mut self, msg: Message) {
        #[cfg(test)]
        let Some(msg) = self.heard.sorts_in(msg) else { return };
        if self.kept.len() >= MAX_RECENT_DEBUG_MESSAGES {
            self.kept.pop_front();
            #[cfg(test)]
            self.heard.lost_one();
        }
        self.kept.push_back(msg);
    }

    /// For the log alone: a test loses it.
    pub(super) fn pop_front(&mut self) -> Option<Message> {
        #[cfg(test)]
        if !self.kept.is_empty() {
            self.heard.lost_one();
        }
        self.kept.pop_front()
    }

    /// Everything since the last call.
    #[cfg(test)]
    pub(crate) fn take(&mut self) -> crate::card_test::heard::Heard {
        std::mem::take(&mut self.heard).with(self.kept.drain(..))
    }
}
