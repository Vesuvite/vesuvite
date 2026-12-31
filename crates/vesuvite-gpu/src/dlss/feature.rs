#[allow(unused_imports)]
use super::*;

const NON_PIXEL_SHADER_RESOURCE: u32 = 0x40;

#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub(super) enum OptionalInput {
    Absent,
    Ready(vesuvite_gpu_abi::ImageId),
    Failed,
}

pub(super) fn input_image_with(
    resource: This,
    alias_of: impl FnOnce(This) -> Option<This>,
    alias: impl FnOnce(This, This) -> bool,
    uses: impl FnOnce(This, u32),
    host_resource: impl FnOnce(This) -> Option<vesuvite_gpu_abi::ImageId>,
) -> Option<vesuvite_gpu_abi::ImageId> {
    if resource.is_null() {
        return None;
    }
    if let Some(source) = alias_of(resource)
        && !alias(resource, source)
    {
        return None;
    }
    uses(resource, NON_PIXEL_SHADER_RESOURCE);
    host_resource(resource)
}

pub(super) fn input_image(list: &crate::host::HostList, resource: This) -> Option<vesuvite_gpu_abi::ImageId> {
    input_image_with(
        resource,
        crate::resource::alias_of,
        |dst, src| crate::texture::alias(list, dst, src),
        |res, state| crate::list::uses(list, res, state),
        crate::resource::host_resource,
    )
}

pub(super) fn optional_input_image_with(
    resource: This,
    resolve: impl FnOnce(This) -> Option<vesuvite_gpu_abi::ImageId>,
) -> OptionalInput {
    if resource.is_null() {
        return OptionalInput::Absent;
    }
    match resolve(resource) {
        Some(image) => OptionalInput::Ready(image),
        None => OptionalInput::Failed,
    }
}

pub(super) fn output_image(list: &crate::host::HostList, resource: This) -> Option<vesuvite_gpu_abi::ImageId> {
    const UNORDERED_ACCESS: u32 = 0x8;
    if resource.is_null() {
        return None;
    }
    crate::list::uses(list, resource, UNORDERED_ACCESS);
    crate::resource::host_resource(resource)
}

/// Card-time zone name for DLSS upscaling (`crate::cardzones`).
pub(crate) const CARD_UPSCALING: &str = "layer: DLSS upscaling";

#[cfg(test)]
mod input_image_tests {
    use super::*;
    use vesuvite_gpu_abi::ImageId;

    const IMG: ImageId = ImageId::from_parts(42, 1);

    #[test]
    fn null_input_returns_none_without_side_effects() {
        let touched = std::cell::Cell::new(false);
        let got = input_image_with(
            std::ptr::null(),
            |_| {
                touched.set(true);
                None
            },
            |_, _| {
                touched.set(true);
                true
            },
            |_, _| touched.set(true),
            |_| {
                touched.set(true);
                Some(IMG)
            },
        );
        assert_eq!(got, None);
        assert!(!touched.get());
    }

    #[test]
    fn failed_alias_returns_none_without_marking_use_or_returning_image() {
        let res = 0x1000usize as This;
        let src = 0x2000usize as This;
        let mut alias_args = None;
        let mut used = false;
        let mut host_looked_up = false;
        let got = input_image_with(
            res,
            |_| Some(src),
            |dst, s| {
                alias_args = Some((dst, s));
                false
            },
            |_, _| used = true,
            |_| {
                host_looked_up = true;
                Some(IMG)
            },
        );
        assert_eq!(got, None);
        assert_eq!(alias_args, Some((res, src)));
        assert!(!used);
        assert!(!host_looked_up);
    }

    #[test]
    fn successful_or_unaliased_input_marks_non_pixel_srv_and_returns_image() {
        let res = 0x1000usize as This;
        let src = 0x2000usize as This;
        let mut used_state = None;
        let aliased = input_image_with(
            res,
            |_| Some(src),
            |_, _| true,
            |_, st| used_state = Some(st),
            |_| Some(IMG),
        );
        assert_eq!(aliased, Some(IMG));
        assert_eq!(used_state, Some(NON_PIXEL_SHADER_RESOURCE));

        let mut alias_called = false;
        let unaliased = input_image_with(
            res,
            |_| None,
            |_, _| {
                alias_called = true;
                false
            },
            |_, _| {},
            |_| Some(IMG),
        );
        assert_eq!(unaliased, Some(IMG));
        assert!(!alias_called);
    }
}
