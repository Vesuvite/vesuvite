//! `VSV_PLACED_MAPS=off`: the device is made as if its driver had no `VK_EXT_map_memory_placed`, which no Windows driver has.

use std::ffi::OsStr;

use super::*;

const NAME: &str = "VSV_PLACED_MAPS";

/// Whether the extension is to be used where the driver has it, by the switch, read here; said where it is not.
pub(super) fn wanted() -> BackendResult<bool> {
    let wanted = by(std::env::var_os(NAME).as_deref()).inspect_err(|error| tracing::error!(%error, "no device: a switch has a value that means nothing"))?;
    if !wanted {
        println!("placed maps    off (VSV_PLACED_MAPS=off): what the title writes is RAM shared with the card, as on Windows");
        tracing::warn!("VSV_PLACED_MAPS=off: the device is made without VK_EXT_map_memory_placed; what the title writes is RAM shared with the card, as on Windows");
    }
    Ok(wanted)
}

fn by(value: Option<&OsStr>) -> BackendResult<bool> {
    match value {
        None => Ok(true),
        Some(value) if value == "off" => Ok(false),
        Some(value) => Err(BackendError::InvalidArgument(format!("{NAME}={}: the only value is `off`; without the switch placed maps are used where the driver has them", value.to_string_lossy()))),
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn off_is_the_only_value_and_any_other_is_an_error_that_names_it() {
        assert_eq!(by(None), Ok(true));
        assert_eq!(by(Some(OsStr::new("off"))), Ok(false));
        for value in ["", "0", "1", "on", "OFF", " off", "false"] {
            let error = by(Some(OsStr::new(value))).expect_err(value).to_string();
            assert!(error.contains(&format!("VSV_PLACED_MAPS={value}: ")), "{error}");
        }
    }
}
