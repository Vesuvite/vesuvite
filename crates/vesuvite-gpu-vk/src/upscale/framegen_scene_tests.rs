//! The judge of a generated picture, on drawn ones.

use super::framegen_scene::{GROUND, Picture, Scene};

const SCENE: Scene = Scene { size: [640, 360], side: 80, speed: 24 };

#[test]
fn framegen_judge_passes_the_square_halfway() {
    let found = SCENE.judge(&SCENE.draw(2.5), 3).expect("halfway");
    assert!((found.centre - 0.5).abs() < 0.01 && found.fitted == 0.5, "{found:?}");
}

#[test]
fn framegen_judge_fails_copies_blends_and_untouched_pictures() {
    let (before, after) = (SCENE.draw(2.0), SCENE.draw(3.0));
    let blend = before.pixels.iter().zip(&after.pixels);
    let blend = blend.map(|(b, a)| std::array::from_fn(|c| ((u16::from(b[c]) + u16::from(a[c])) / 2) as u8)).collect();
    let even = |colour| Picture { size: SCENE.size, pixels: vec![colour; before.pixels.len()] };
    for (what, picture) in [
        ("blend", Picture { size: SCENE.size, pixels: blend }),
        ("black", even([0; 3])),
        ("untouched", even([255, 0, 255])),
        ("ground alone", even(GROUND)),
        ("a quarter of the way", SCENE.draw(2.25)),
        ("one before", SCENE.draw(1.5)),
        ("copy of the frame before", before),
        ("copy of the frame after", after),
    ] {
        let judged = SCENE.judge(&picture, 3);
        assert!(judged.is_err(), "{what}: {judged:?}");
    }
}
