//! The one test host of the records interface: it lays the records of what a case bound and pushes the words its shaders' plans ask for. Every test program has it through `gpu`; none has another.
//!
//! A caller says what the title bound ([`form::Title`]), [`form::fill`] makes the form of it, [`memory::Ground::lay`] puts it on the card. It shares no code with the live walk, so a wrong walk cannot hide itself.

pub mod addresses;
pub mod bound;
pub mod form;
pub mod memory;

/// Whether the tests translate for records: `VSV_SHADER_INTERFACE` is `lists` or `records`. Lists without it, until the last oracle stands on this host.
pub fn on_records() -> bool {
    static ASKED: std::sync::OnceLock<bool> = std::sync::OnceLock::new();
    *ASKED.get_or_init(|| match std::env::var("VSV_SHADER_INTERFACE").as_deref() {
        Err(std::env::VarError::NotPresent) | Ok("lists") => false,
        Ok("records") => true,
        other => panic!("VSV_SHADER_INTERFACE is lists or records, got {other:?}"),
    })
}
