//! Whether the records' final set 0 is a plain descriptor set or lies in a descriptor buffer, decided once when the device is made.

use ash::vk;

use super::VkDevice;

pub(super) const SWITCH: &str = "VSV_VK_FINAL_SET";

/// What a plain final set needs of the device, by the feature that is on.
#[derive(Clone, Copy, Debug)]
pub(super) struct PlainSetFacts {
    pub null_descriptor: bool,
    pub partially_bound: bool,
    /// Threads write slots while lists that read others are recorded and run.
    pub update_after_bind: bool,
    pub update_unused_while_pending: bool,
    /// The same of ray structures; `None` without ray queries, where the set has no array of them.
    pub structures_after_bind: Option<bool>,
}

impl PlainSetFacts {
    pub(super) fn of(vk12: &vk::PhysicalDeviceVulkan12Features<'_>, null_descriptor: bool, structures_after_bind: Option<bool>) -> Self {
        let on = |feature| feature == vk::TRUE;
        Self {
            null_descriptor,
            partially_bound: on(vk12.descriptor_binding_partially_bound),
            update_after_bind: [
                vk12.descriptor_binding_sampled_image_update_after_bind,
                vk12.descriptor_binding_storage_image_update_after_bind,
                vk12.descriptor_binding_storage_buffer_update_after_bind,
                vk12.descriptor_binding_uniform_texel_buffer_update_after_bind,
                vk12.descriptor_binding_storage_texel_buffer_update_after_bind,
            ]
            .into_iter()
            .all(on),
            update_unused_while_pending: on(vk12.descriptor_binding_update_unused_while_pending),
            structures_after_bind,
        }
    }

    pub(super) fn missing(&self) -> Option<&'static str> {
        [
            (self.null_descriptor, "nullDescriptor is not there"),
            (self.partially_bound, "descriptorBindingPartiallyBound is not there"),
            (self.update_after_bind, "an array of the set has no update after bind"),
            (self.update_unused_while_pending, "descriptorBindingUpdateUnusedWhilePending is not there"),
            (self.structures_after_bind != Some(false), "descriptorBindingAccelerationStructureUpdateAfterBind is not there"),
        ]
        .into_iter()
        .find_map(|(met, why)| (!met).then_some(why))
    }
}

/// Whether the start asks for a plain set, whatever the device can.
pub(super) fn plain_asked() -> bool {
    std::env::var(SWITCH).is_ok_and(|word| word.trim() == "plain")
}

/// Whether the final set is a plain one. A word nobody knows, or a need that is not met, is an error: the run was started to have it.
pub(super) fn plain_wanted(asked: Option<&str>, facts: &PlainSetFacts) -> Result<bool, String> {
    match asked.map(str::trim) {
        None | Some("" | "buffer") => Ok(false),
        Some("plain") => facts.missing().map_or(Ok(true), |why| Err(format!("{SWITCH}=plain cannot be met: {why}"))),
        Some(other) => Err(format!("{SWITCH}={other:?} is neither \"plain\" nor \"buffer\"")),
    }
}

impl VkDevice {
    /// Whether set 0 of the title's pipelines, and so all of their sets, lie in descriptor buffers.
    pub(crate) fn binds_buffers(&self) -> bool {
        self.uses_descriptor_buffer() && !self.plain_final_set
    }
}

#[cfg(test)]
pub(super) mod tests {
    use super::*;

    pub(in crate::device) const ALL: PlainSetFacts =
        PlainSetFacts { null_descriptor: true, partially_bound: true, update_after_bind: true, update_unused_while_pending: true, structures_after_bind: Some(true) };

    #[test]
    fn a_plain_set_is_had_only_where_asked_for() {
        for off in [None, Some(""), Some("buffer"), Some(" buffer ")] {
            assert_eq!(plain_wanted(off, &ALL), Ok(false));
        }
        assert_eq!(plain_wanted(Some("plain"), &ALL), Ok(true));
        assert_eq!(plain_wanted(Some("plain"), &PlainSetFacts { structures_after_bind: None, ..ALL }), Ok(true), "no ray queries");
        assert!(plain_wanted(Some("1"), &ALL).is_err_and(|why| why.contains("\"1\"")), "a word nobody knows");
    }

    #[test]
    fn a_need_that_is_not_met_is_named_and_only_when_asked() {
        for (facts, name) in [
            (PlainSetFacts { null_descriptor: false, ..ALL }, "nullDescriptor"),
            (PlainSetFacts { partially_bound: false, ..ALL }, "PartiallyBound"),
            (PlainSetFacts { update_after_bind: false, ..ALL }, "update after bind"),
            (PlainSetFacts { update_unused_while_pending: false, ..ALL }, "UnusedWhilePending"),
            (PlainSetFacts { structures_after_bind: Some(false), ..ALL }, "AccelerationStructure"),
        ] {
            assert!(plain_wanted(Some("plain"), &facts).is_err_and(|why| why.contains(name)), "{name}");
            assert_eq!(plain_wanted(None, &facts), Ok(false));
        }
    }
}
