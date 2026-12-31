use super::super::copies_tests::{inputs, picture};
use super::super::matrices_tests::{camera, view};
use super::*;

/// Size and pixels of a picture this module wrote.
pub(crate) fn read_for_test(path: &Path) -> ([u32; 2], Vec<[u8; 3]>) {
    let file = std::fs::read(path).unwrap_or_else(|e| panic!("{}: {e}", path.display()));
    let word = |at: usize| u32::from_be_bytes(file[at..at + 4].try_into().unwrap());
    let (size, mut at, mut packed) = ([word(16), word(20)], 8, Vec::new());
    while at < file.len() {
        let long = word(at) as usize;
        if &file[at + 4..at + 8] == b"IDAT" {
            packed.extend_from_slice(&file[at + 8..at + 8 + long]);
        }
        at += long + 12;
    }
    let row = size[0] as usize * 3 + 1;
    let mut raw = vec![0; row * size[1] as usize];
    let long = raw.len();
    let (whole, rc) = zlib_rs::decompress_slice(&mut raw, &packed, zlib_rs::InflateConfig::default());
    assert_eq!((rc, whole.len()), (zlib_rs::ReturnCode::Ok, long), "{}", path.display());
    let pixels = whole.chunks_exact(row).flat_map(|row| row[1..].chunks_exact(3).map(|p| [p[0], p[1], p[2]])).collect();
    (size, pixels)
}

fn asked(vars: &[(&str, &str)]) -> Result<Option<Asked>, String> {
    Asked::read(|name| vars.iter().find(|(n, _)| *n == name).map(|(_, v)| (*v).to_owned()))
}

#[test]
fn it_is_asked_for_by_name_and_a_word_not_understood_saves_nothing() {
    let of = |first, every: Option<u64>| Ok(Some(Asked { folder: "/f".into(), first, every: every.map(Duration::from_secs) }));
    assert_eq!(asked(&[]), Ok(None));
    assert_eq!(asked(&[(FOLDER, "/f")]), of(300, Some(20)));
    assert_eq!(asked(&[(FOLDER, "/f"), (AT, "2"), (AGAIN, "0")]), of(2, None));
    for wrong in [&[(FOLDER, "/f"), (AT, "1")][..], &[(FOLDER, "/f"), (AT, "300,600")], &[(FOLDER, "/f"), (AGAIN, "often")], &[(AT, "300")]] {
        assert!(asked(wrong).is_err(), "{wrong:?}");
    }
}

#[test]
fn five_times_at_most_and_none_before_its_time() {
    let start = Instant::now();
    let mut watch = Watch::new("/f".into(), 300, Some(Duration::from_secs(20)));
    assert_eq!([298, 299, 300].map(|nth| watch.due(nth, start)), [false, true, true]);
    watch.next = Some(start + Duration::from_secs(20));
    assert_eq!([19, 20].map(|s| watch.due(400, start + Duration::from_secs(s))), [false, true]);
    watch.times = 4;
    assert!(watch.due(400, start + Duration::from_secs(20)));
    watch.times = 5;
    assert!(!watch.due(400, start + Duration::from_secs(20)));
    let once = Watch { times: 1, ..Watch::new("/f".into(), 300, None) };
    assert!(!once.due(400, start));
}

/// The camera turns a little, rendered at half the output's size: vectors that are its own agree in all nine points, and one that is not is told.
#[test]
fn the_titles_vectors_are_held_against_the_cameras_in_pixels_of_the_output() {
    let (size, render) = ([2560, 1440], [1280, 720]);
    let (before, now) = (view(&camera([10.0, 20.0, 3.0], 0.50, 0.0, 50.0), true), view(&camera([10.1, 20.0, 3.0], 0.51, 0.0, 50.0), true));
    let matrices = now.matrices(Some(&before)).expect("matrices");
    let formats = [picture(1280, 720, 40), picture(1280, 720, 34)];
    let copies = Arc::new(InputCopies { depth: ImageId::from_parts(1, 1), vectors: ImageId::from_parts(2, 1), made_for: formats });
    let scale = [-1280.0, 720.0];
    let inputs = Inputs { render, vectors_size: render, vectors_scale: scale, ..inputs(copies, false) };
    let pictures = Arc::new(Pictures { kept: ImageId::from_parts(3, 1), generated: ImageId::from_parts(4, 1), made_for: (0, 0, 0) });
    let seen = Seen { frame: 8, nth: Some(3), pictures: &pictures, size, format: DxgiFormat::R8G8B8A8_UNORM, inputs: &inputs, matrices: &matrices };
    let facts = Facts::of(&seen, 3, [7, 8]);
    assert_eq!(facts.unread, None);
    let mut points = texels(render).map(|at| {
        let camera = vector_of_camera(&matrices, at.map(|v| 2.0 * f64::from(v) + 1.0), 0.001, size).expect("ahead");
        assert!(camera[0].abs() > 5.0, "it does move: {camera:?}");
        Point { depth: 0.001, vector: std::array::from_fn(|a| (camera[a] / 2.0 / f64::from(scale[a])) as f32) }
    });
    let over_all = |points: &_| facts.compared(points).pop().unwrap();
    assert!(over_all(&points).starts_with("points within 1 pixel: 9 of 9"), "{:?}", facts.compared(&points));
    points[4].vector[0] += 3.0 / 1280.0;
    let lines = facts.compared(&points);
    assert!(lines[4].ends_with("apart 6.00"), "three pixels of the vectors are six of the output: {}", lines[4]);
    assert!(lines[9].starts_with("points within 1 pixel: 8 of 9"), "{}", lines[9]);
    points.iter_mut().for_each(|p| p.vector = p.vector.map(|v| -v));
    assert!(over_all(&points).starts_with("points within 1 pixel: 0 of 9"), "vectors that lead the other way");
    let text = facts.text(Ok(points));
    assert!(text.contains("1 is the title's frame 7, 2 was generated between 7 and 8, 3 is the title's frame 8") && text.matches("\npoint ").count() == 9, "{text}");

    let small = Inputs { render: [1281, 720], copies: inputs.copies.clone(), ..inputs };
    assert!(Facts::of(&Seen { inputs: &small, ..seen }, 3, [7, 8]).unread.is_some(), "a point outside the picture is never copied");
}

#[test]
fn texels_come_back_as_depth_and_two_halves() {
    let mut bytes = vec![0; 2 * POINTS * APART as usize];
    bytes[3 * APART as usize..][..4].copy_from_slice(&0.25f32.to_le_bytes());
    bytes[(POINTS + 3) * APART as usize..][..4].copy_from_slice(&[0x00, 0xC1, 0x00, 0x3C]);
    let read = points(&bytes);
    assert_eq!((read[3], read[4]), (Point { depth: 0.25, vector: [-2.5, 1.0] }, Point { depth: 0.0, vector: [0.0; 2] }));
}
