//! Who is told that a stencil moved between the depth image and its colour twin ([`crate::resource::stencil_home`]).

use super::*;

/// Shader views of title texture `resource`'s stencil show another image now: whoever keeps an answer for it, or for the memory it lies in, asks again.
pub(crate) fn tell_stencil_moved(resource: usize) {
    if resource == 0 {
        return;
    }
    stage::changed(resource as u64, resource as u64 + 1);
    if let Some((at, _)) = crate::resource::texture_memory(resource as This) {
        stage::changed(at as u64, at as u64 + 1);
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn a_moved_stencil_is_told_at_its_texture_and_at_its_memory() {
        const AT: u64 = 0x5_8600_0000;
        let mut desc = [0; 14];
        (desc[0], desc[4], desc[6], desc[7], desc[8], desc[9], desc[12]) = (3, 64, 64, 1 << 16 | 1, 45, 1, 6);
        let object = crate::resource::test_texture_at(AT, &desc);
        let before = stage::seq();
        let told = |at: u64| stage::met_since(before, (at, at + 1));
        assert!(!told(object as u64) && !told(AT));
        tell_stencil_moved(object as usize);
        assert!(stage::seq() >= before + 2);
        assert!(told(object as u64), "views that name the texture");
        assert!(told(AT), "views of the memory it lies in");
        crate::resource::test_release(object);
    }
}
