//! What the process says and ends with once its command is done.

use std::process::ExitCode;

use vesuvite_gpu::shader_interface::{EXIT_NO_RECORDS, RefusalKind, StartRefused};

/// As the standard library ends a `main` that gives a `Result`, but for a refused start: that one has a code of its own and says one sentence for the player, as the log has the rest.
pub fn of(done: anyhow::Result<()>, err: &mut impl std::io::Write) -> ExitCode {
    let Err(why) = done else { return ExitCode::SUCCESS };
    // A closed stderr changes nothing about how it ends.
    if let Some(refused) = why.downcast_ref::<StartRefused>() {
        _ = writeln!(err, "{}", refused.player_message());
        return ExitCode::from(EXIT_NO_RECORDS);
    }
    // Only a worker of a preparation ends with it as it is.
    if let Some(no_room) = why.downcast_ref::<vesuvite_gpu::pipeline::prepare::NoRoom>() {
        _ = writeln!(err, "{no_room}");
        return ExitCode::from(crate::translate::EXIT_NO_ROOM);
    }
    _ = writeln!(err, "Error: {why:?}");
    ExitCode::FAILURE
}

/// Why the title's run has no backend: a card without records is a refused start.
pub fn no_backend(why: vesuvite_gpu_vk::StartError) -> anyhow::Error {
    match why {
        vesuvite_gpu_vk::StartError::NoRecords(why) => match vesuvite_gpu::shader_interface::settle(Some(&why)) {
            Err(refused) => refused.into(),
            Ok(()) => unreachable!("a refusal was given"),
        },
        vesuvite_gpu_vk::StartError::NoWindow { card } => {
            let detail = vesuvite_core::i18n::format("start.no_window", &[&card]);
            StartRefused { kind: RefusalKind::Window, detail }.into()
        }
        vesuvite_gpu_vk::StartError::Backend(e) => anyhow::anyhow!("Vulkan backend init failed: {e}"),
    }
}

/// Addresses the title needs are in use in this process.
pub fn taken(why: String) -> StartRefused {
    StartRefused::of(RefusalKind::Taken, why)
}

/// A range of the title's has no memory at its own addresses.
pub fn no_title_memory(why: String) -> StartRefused {
    StartRefused::of(RefusalKind::TitleMemory, why)
}

/// The buffer areas' card memory was not made: large blocks too.
pub fn no_areas(why: String) -> StartRefused {
    StartRefused::of(RefusalKind::GraphicsHeap, why)
}

#[cfg(test)]
mod tests {
    use anyhow::Context as _;

    use super::*;

    fn ended(done: anyhow::Result<()>) -> (ExitCode, String) {
        let mut said = Vec::new();
        let code = of(done, &mut said);
        (code, String::from_utf8(said).unwrap())
    }

    fn refused(kind: RefusalKind) -> StartRefused {
        StartRefused { kind, detail: "words of the log".into() }
    }

    #[test]
    fn a_refused_start_ends_with_its_own_code_and_one_sentence() {
        assert_eq!(EXIT_NO_RECORDS, 78);
        let kinds = [RefusalKind::Addresses, RefusalKind::PlacedMaps, RefusalKind::Memory, RefusalKind::GraphicsHeap, RefusalKind::Switch, RefusalKind::TitleMemory, RefusalKind::Device];
        for refused in kinds.map(refused) {
            let sentence = format!("{}\n", refused.player_message());
            assert!(!sentence.contains("start.") && sentence.lines().count() == 1, "{sentence}");
            // As a run whose recording could not be closed either passes it on.
            for done in [Err(refused.clone().into()), Err(refused).context("veprof shutdown also failed")] {
                assert_eq!(ended(done), (ExitCode::from(78), sentence.clone()));
            }
        }
    }

    #[test]
    fn a_card_without_records_is_a_refused_start_and_a_failed_backend_is_none() {
        let (code, said) = ended(Err(no_backend(vesuvite_gpu_vk::StartError::NoRecords("no VK_EXT_map_memory_placed".into()))));
        assert_eq!((code, said), (ExitCode::from(78), format!("{}\n", refused(RefusalKind::PlacedMaps).player_message())));
        let why = format!("{}: out of memory: the heap", vesuvite_gpu_abi::records_limits::NO_HEAP);
        let (code, said) = ended(Err(no_backend(vesuvite_gpu_vk::StartError::NoRecords(why))));
        assert_eq!((code, said), (ExitCode::from(78), format!("{}\n", refused(RefusalKind::GraphicsHeap).player_message())));
        let (code, said) = ended(Err(no_backend(vesuvite_gpu_abi::BackendError::OutOfMemory("the heap".into()).into())));
        assert_eq!(code, ExitCode::FAILURE);
        assert!(said.contains("Vulkan backend init failed: out of memory: the heap"), "{said}");
    }

    #[test]
    fn a_card_that_shows_nothing_in_the_window_is_named_to_the_player() {
        let (code, said) = ended(Err(no_backend(vesuvite_gpu_vk::StartError::NoWindow { card: "NVIDIA GeForce RTX 4090".into() })));
        assert_eq!(code, ExitCode::from(78));
        assert_eq!(said, format!("{}\n", vesuvite_core::i18n::format("start.no_window", &[&"NVIDIA GeForce RTX 4090"])));
        assert!(said.contains("NVIDIA GeForce RTX 4090") && said.contains("VSV_VK_DEVICE") && said.lines().count() == 1, "{said}");
    }

    #[test]
    fn memory_and_addresses_missing_at_the_start_end_it_as_refused() {
        let why = || "the addresses of streamed memory, 0x10+0x20, are taken in this process".to_owned();
        assert_eq!(ended(Err(taken(why()).into())), (ExitCode::from(78), format!("{}\n", why())), "the log's own line");
        assert_eq!(ended(Err(taken("one\ntwo".into()).into())).1, "one\n");
        for (refusal, key) in [(no_areas(why()), "start.no_records_graphics_heap"), (StartRefused::of(RefusalKind::Addresses, why()), "start.no_records_addresses")] {
            let sentence = format!("{}\n", vesuvite_core::i18n::text(key));
            assert!(!sentence.starts_with("start."));
            assert_eq!(ended(Err(refusal.into())), (ExitCode::from(78), sentence));
        }
    }

    #[test]
    fn any_other_error_ends_as_before() {
        assert_eq!(ended(Ok(())), (ExitCode::SUCCESS, String::new()));
        let (code, said) = ended(Err(anyhow::anyhow!("no such file")).context("read it"));
        assert_eq!(code, ExitCode::FAILURE);
        assert!(said.starts_with("Error: read it") && said.contains("no such file"), "{said}");
    }
}
