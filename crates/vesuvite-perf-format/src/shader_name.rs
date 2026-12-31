const NAME_END: &[u8] = b"_Wrapped";
/// The compiler's hash after the readable part, as in `PS_Clear_f05fef9c`.
const HASH_DIGITS: usize = 8;

/// The title's name for a shader container, `PS_Clear_f05fef9c` for one that holds `PS_Clear_f05fef9c_Wrapped`.
pub fn title_shader_name(container: &[u8]) -> Option<&str> {
    let end = container.windows(NAME_END.len()).position(|w| w == NAME_END)?;
    let start = container[..end].iter().rposition(|b| !(b.is_ascii_alphanumeric() || *b == b'_')).map_or(0, |i| i + 1);
    std::str::from_utf8(&container[start..end]).ok().filter(|name| !name.is_empty())
}

/// `name` without the compiler's trailing hash.
pub fn shader_family_name(name: &str) -> &str {
    match name.rsplit_once('_') {
        Some((base, hash)) if !base.is_empty() && hash.len() == HASH_DIGITS && hash.bytes().all(|b| b.is_ascii_hexdigit()) => base,
        _ => name,
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn the_name_is_the_identifier_before_wrapped() {
        assert_eq!(title_shader_name(b"DXBC\0TEXCOORD\0VS_Clear_f05fef9c_Wrapped\0\x01"), Some("VS_Clear_f05fef9c"));
        assert_eq!(title_shader_name(b"PS_A_Wrapped"), Some("PS_A"));
        assert_eq!(title_shader_name(b"DXBC\0main\0"), None);
        assert_eq!(title_shader_name(b"\0_Wrapped"), None);
    }

    #[test]
    fn the_family_drops_only_the_compiler_hash() {
        assert_eq!(shader_family_name("TL_PS_PBR_MATERIAL_SHEEN_42ad1e50"), "TL_PS_PBR_MATERIAL_SHEEN");
        assert_eq!(shader_family_name("CS_ScreenSpaceBentCones"), "CS_ScreenSpaceBentCones");
        assert_eq!(shader_family_name("_42ad1e50"), "_42ad1e50");
    }
}
