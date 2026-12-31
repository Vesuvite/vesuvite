use super::*;
use crate::scene_save::Start;
use crate::scene_save::tests::Owner;

/// A scene run saves, saves again (which prunes) and deletes through the API's own steps, and the owner's files stay byte for byte.
#[test]
fn a_scene_run_that_saves_and_deletes_leaves_the_owners_saves_alone() {
    let owner = Owner::new("api");
    let theirs = Provider::open(&owner.0.join("saves"), Some("cfg")).unwrap();
    let put = |provider: &Provider, name: &str, data: &[u8]| {
        let update = Update {
            name: name.to_owned(),
            dir: container_dir(&provider.root, name),
            display: None,
            changes: vec![("SAVE".to_owned(), Some(data.to_vec()))],
        };
        assert_eq!(update.submit(), S_OK);
    };
    put(&theirs, "SARC0015", b"the owner's autosave");
    put(&theirs, "SARC0001", b"the owner's own save");
    let before = owner.own();

    let run = owner.prepare(Start::Pinned).unwrap();
    let title = runtime::Title { storage: run.storage(), ..Default::default() };
    assert!(title.saves().starts_with(run.dir()) && title.settings_file().starts_with(run.dir()));
    let ours = Provider::open(&title.saves(), Some("cfg")).unwrap();
    let names = |p: &Provider| containers(&p.root).into_iter().map(|(name, _)| name).collect::<Vec<_>>();
    assert_eq!(names(&ours), ["SARC0001", "SARC0015"], "the run sees the owner's saves");
    put(&ours, "SARC0015", b"the run's autosave");
    put(&ours, "SARC0015", b"the run's next autosave");
    assert_eq!(delete(&ours.root, "SARC0001"), S_OK);
    assert_eq!(names(&ours), ["SARC0015"]);

    assert_eq!(owner.own(), before);
    assert_eq!(names(&theirs), ["SARC0001", "SARC0015"]);
    let kept = current_named(&container_dir(&theirs.root, "SARC0015"), "SARC0015").unwrap().unwrap();
    assert_eq!(std::fs::read(kept.blob(0)).unwrap(), b"the owner's autosave");
}
