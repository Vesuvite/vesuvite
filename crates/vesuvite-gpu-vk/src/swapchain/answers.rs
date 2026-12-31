//! What the driver answered to each present, counted by what the present shows, on the present thread and behind `vkQueuePresentKHR` itself.

use vesuvite_gpu_abi::{PresentAnswers, Shows};

use super::*;

/// Accepted and refused.
#[derive(Default)]
struct Two([AtomicU64; 2]);

impl Two {
    fn get(&self) -> [u64; 2] {
        [0, 1].map(|i| self.0[i].load(Ordering::Relaxed))
    }
}

#[derive(Default)]
pub(super) struct Answers {
    real: Two,
    generated: Two,
}

impl Answers {
    /// What became of `plan`; `accepted` is asked about it only if the driver took it.
    pub(super) fn settle(&self, plan: &PresentPlan, presented: &Presented, accepted: impl FnOnce(&PresentPlan)) {
        let took = matches!(presented, Presented::Shown(PresentStatus::Ok | PresentStatus::Suboptimal));
        let of = match plan.shows {
            Shows::Uncounted => None,
            Shows::Real => Some(&self.real),
            Shows::Generated => Some(&self.generated),
        };
        if let Some(of) = of {
            of.0[usize::from(!took)].fetch_add(1, Ordering::Relaxed);
        }
        if took {
            accepted(plan);
        }
    }

    pub(super) fn get(&self) -> PresentAnswers {
        let ([real, real_refused], [generated, generated_refused]) = (self.real.get(), self.generated.get());
        PresentAnswers { real, generated, real_refused, generated_refused }
    }
}

impl SwapchainManager {
    /// Headless pictures go to no driver: nothing is ever counted for them.
    pub fn answers(&self) -> PresentAnswers {
        self.core.answers.get()
    }
}
