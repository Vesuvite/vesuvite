use vesuvite_gpu_abi::DeviceCapabilities;

use super::test_device::with_test_device;
use super::{ActiveConfig, HostIdentity, Selector, SpirvProfile, active_config, build_hash_hex, build_hash_hex_for, refused_hash_hex, test_support};

const NO_DEVICE: &str = "v2 needs a device";
const NO_NULL_DESCRIPTOR: &str = "v2 needs the device's nullDescriptor";

#[test]
fn without_a_device_the_active_compiler_is_refused() {
    assert!(crate::backend::backend().is_none(), "tests that install a backend run in their own process");
    assert_eq!(active_config(), ActiveConfig::Refused(NO_DEVICE));
    let selector = Selector::active();
    assert_eq!(selector.config, ActiveConfig::Refused(NO_DEVICE));
    assert_eq!(selector.ready(), Err(format!("shader compiler refused: {NO_DEVICE}")));
    let (profile, host) = (SpirvProfile::active(), HostIdentity::active());
    assert_eq!(build_hash_hex(), refused_hash_hex(NO_DEVICE, &host));
    assert_ne!(build_hash_hex(), build_hash_hex_for(profile, &host), "no alias of a working compiler resolves");
}

#[test]
fn an_injected_device_is_judged_by_its_capabilities_until_its_guard_drops() {
    let caps = test_support::caps(1);
    {
        let _device = with_test_device(&caps);
        assert_eq!(active_config(), ActiveConfig::Ok);
        assert_eq!(Selector::active().ready(), Ok(()));
        {
            let _lacking = with_test_device(&DeviceCapabilities { null_descriptor: false, ..caps });
            assert_eq!(active_config(), ActiveConfig::Refused(NO_NULL_DESCRIPTOR));
        }
        assert_eq!(active_config(), ActiveConfig::Ok);
        let elsewhere = std::thread::spawn(active_config).join().expect("no panic");
        assert_eq!(elsewhere, ActiveConfig::Refused(NO_DEVICE), "an injected device never reaches another thread");
    }
    assert_eq!(active_config(), ActiveConfig::Refused(NO_DEVICE));
}
