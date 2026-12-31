//! The cases: what the title does with one texture's stencil, in its own order and in the orders that cross a move.

use super::*;

/// Every case for one format, each on textures of its own.
pub(super) fn run(card: &mut Card, format: Format) {
    a_view_made_during_the_move(card, format);
    lists_from_before_the_move(card, format);
    written_by_shaders_alone(card, format);
    cleared_in_the_twin(card, format);
    drawn_after_the_move(card, format);
    drawn_before_any_shader(card, format);
    copied_by_the_title(card, format);
    across_lists(card, format);
    recorded_in_parallel(card, format);
}

/// Whether a bind of records finds the view of `t` on `image`.
fn shown_on(t: &Texture, image: ImageId) -> bool {
    shown_in(slot_of(t.reads)) == image
}

/// One frame of the scene: into shaders, a write of every texel, out, a read. The copies it took by reason must be `took`.
#[track_caller]
fn frame(card: &Card, t: &mut Texture, seed: u32, from: u32, took: &[(CopyFor, u64)]) {
    let counted = Counted::now();
    let l = card.list();
    l.barrier(t, from, UNORDERED);
    l.write(t, seed);
    l.barrier(t, UNORDERED, SHADER_READ);
    let got = l.read(t);
    l.close();
    card.submit(&[&l]);
    l.done();
    let got = card.words(got);
    assert_same(&got, &t.expected(), "a frame's read");
    counted.took(took);
    t.check_images(card, "a frame");
    assert_same(&got, &card.old_way(t), "the old way's read");
}

/// The two frames a texture's stencil needs to live in the twin: one that writes it, and one behind the first list's end.
fn moved(card: &mut Card, format: Format) -> Texture {
    let mut t = Texture::new(card, format);
    frame(card, &mut t, 1, DEPTH_WRITE, &[(CopyFor::Bridge, 1), (CopyFor::BarrierOut, 1)]);
    assert!(t.twin.stencil.moving() && !t.twin.stencil.shows_twin());
    frame(card, &mut t, 2, SHADER_READ, &[]);
    assert!(!t.twin.stencil.moving() && t.twin.stencil.shows_twin());
    t
}

fn a_view_made_during_the_move(card: &mut Card, format: Format) {
    card.case("a view made on the depth image just ahead of the move", format);
    let mut t = Texture::new(card, format);
    let l = card.list();
    l.barrier(&t, DEPTH_WRITE, UNORDERED);
    l.write(&mut t, 50);
    l.barrier(&t, UNORDERED, SHADER_READ);
    l.close();
    card.submit(&[&l]);
    l.done();
    assert!(t.twin.stencil.moving() && !t.twin.stencil.shows_twin());
    let older = t.reads;
    t.reads = card.place();
    crate::descriptor::create_srv(std::ptr::null_mut(), t.this, &t.view_words(), t.reads);
    let ahead = slot_of(t.reads);
    assert_eq!(shown_in(ahead), t.host.image, "the move has not begun");
    t.twin.stencil.advance();
    assert!(t.twin.stencil.shows_twin(), "the move has ended");
    for handle in [older, t.reads] {
        assert_eq!(shown_in(slot_of(handle)), t.twin.colour.image, "the view shows the twin");
    }
    assert_ne!(slot_of(t.reads), ahead, "a list from ahead of the move keeps what its slot shows");
    frame(card, &mut t, 51, SHADER_READ, &[]);
    frame(card, &mut t, 52, SHADER_READ, &[]);
}

/// The scene's own order, over ten frames behind the move.
fn written_by_shaders_alone(card: &mut Card, format: Format) {
    card.case("ten frames of shader writes and reads copy nothing, and read what the replaced code read", format);
    let mut t = moved(card, format);
    assert!(shown_on(&t, t.twin.colour.image));
    for seed in 10..20 {
        frame(card, &mut t, seed, SHADER_READ, &[]);
    }
}

fn lists_from_before_the_move(card: &mut Card, format: Format) {
    card.case("a list from before the move that writes the depth image and reads it, sent frames later", format);
    let mut t = Texture::new(card, format);
    let before = t.model.clone();
    let old = card.list();
    old.clear(&mut t, 2, 0.0, 0x77, Some([5, 6, 88, 99]));
    old.barrier(&t, DEPTH_WRITE, SHADER_READ);
    let got = old.read(&t);
    old.close();
    t.model = before;
    frame(card, &mut t, 60, DEPTH_WRITE, &[(CopyFor::Bridge, 1), (CopyFor::BarrierOut, 1)]);
    for seed in 61..64 {
        frame(card, &mut t, seed, SHADER_READ, &[(CopyFor::BarrierOut, 1)]);
        assert!(t.twin.stencil.moving() && shown_on(&t, t.host.image), "the move waits for the old list");
    }
    for y in 6..99 {
        t.model[y * W as usize + 5..y * W as usize + 88].fill(0x77);
    }
    let counted = Counted::now();
    card.submit(&[&old]);
    assert_same(&card.words(got), &t.expected(), "the old list's read");
    counted.took(&[]);
    t.check_images(card, "the old list");
    t.twin.stencil.advance();
    assert!(!t.twin.stencil.shows_twin(), "the old list has run and may run again");
    old.done();
    frame(card, &mut t, 65, SHADER_READ, &[(CopyFor::Bridge, 1)]);
    assert!(shown_on(&t, t.twin.colour.image), "the view shows the twin behind the old list");
    frame(card, &mut t, 66, SHADER_READ, &[]);

    card.case("a list sent and not yet let go holds the move, whatever the card has done of it", format);
    let mut t = Texture::new(card, format);
    let running = card.list();
    let got = running.read(&t);
    running.close();
    let want = t.expected();
    card.send(&[&running]);
    let writer = card.list();
    writer.barrier(&t, DEPTH_WRITE, UNORDERED);
    writer.write(&mut t, 70);
    writer.barrier(&t, UNORDERED, SHADER_READ);
    writer.close();
    card.send(&[&writer]);
    t.twin.stencil.advance();
    assert!(t.twin.stencil.moving() && shown_on(&t, t.host.image));
    card.submit(&[]);
    assert_same(&card.words(got), &want, "the read ahead of the write");
    running.done();
    writer.done();
    frame(card, &mut t, 71, SHADER_READ, &[]);
    assert!(t.twin.stencil.shows_twin());
}

fn cleared_in_the_twin(card: &mut Card, format: Format) {
    let mut t = moved(card, format);
    card.case("a whole clear of the stencil, then a read", format);
    let counted = Counted::now();
    let l = card.list();
    l.barrier(&t, SHADER_READ, DEPTH_WRITE);
    l.clear(&mut t, 2, 0.0, 0x33, None);
    l.barrier(&t, DEPTH_WRITE, SHADER_READ);
    let got = l.read(&t);
    l.close();
    card.submit(&[&l]);
    l.done();
    assert_same(&card.words(got), &t.expected(), "a read behind a clear");
    counted.took(&[(CopyFor::BarrierRead, 1)]);
    t.check_images(card, "a clear");

    card.case("a clear of a part of what shaders wrote, then a read", format);
    frame(card, &mut t, 41, SHADER_READ, &[]);
    let counted = Counted::now();
    let l = card.list();
    l.barrier(&t, SHADER_READ, DEPTH_WRITE);
    l.clear(&mut t, 2, 0.0, 0xc4, Some([17, 9, 99, 101]));
    l.barrier(&t, DEPTH_WRITE, SHADER_READ);
    let got = l.read(&t);
    l.close();
    card.submit(&[&l]);
    l.done();
    assert_same(&card.words(got), &t.expected(), "a read behind a part's clear");
    counted.took(&[(CopyFor::Bridge, 1), (CopyFor::BarrierRead, 1)]);
    t.check_images(card, "a part's clear");
}

/// Shaders write the stencil first and draws later: it goes back once, and then costs what the replaced code cost, or less.
fn drawn_after_the_move(card: &mut Card, format: Format) {
    let mut t = moved(card, format);
    let marks = card.stencil_pipeline(format, 0x07, 0x80, 3);
    let writes = card.stencil_pipeline(format, 0xff, 0xff, 8);

    card.case("a list from ahead of the first draw runs behind it", format);
    let ahead = card.list();
    let drawn_first = t.model.clone();
    ahead.barrier(&t, SHADER_READ, UNORDERED);
    ahead.write(&mut t, 30);
    ahead.barrier(&t, UNORDERED, SHADER_READ);
    let got_ahead = ahead.read(&t);
    ahead.close();
    let want_ahead = t.expected();
    let model_ahead = std::mem::replace(&mut t.model, drawn_first);

    let counted = Counted::now();
    let l = card.list();
    l.barrier(&t, SHADER_READ, DEPTH_WRITE);
    l.draw(&mut t, &marks, 0x85, [3, 5, 201, 97], |s| if s & 7 == 5 { s | 0x80 } else { s });
    l.draw(&mut t, &marks, 0x82, [0, 0, 250, 130], |s| if s & 7 == 2 { s | 0x80 } else { s });
    l.barrier(&t, DEPTH_WRITE, SHADER_READ);
    let got = l.read(&t);
    l.close();
    card.submit(&[&l]);
    assert_same(&card.words(got), &t.expected(), "a read behind two draws");
    counted.took(&[(CopyFor::Bridge, 1), (CopyFor::BarrierRead, 1)]);
    t.check_images(card, "two draws");
    assert!(t.twin.stencil.moving() && t.twin.stencil.shows_twin(), "on its way back");
    l.done();
    card.submit(&[&ahead]);
    assert_same(&card.words(got_ahead), &want_ahead, "the list from ahead of the draws");
    t.model = model_ahead;
    t.check_images(card, "the list from ahead of the draws");
    assert!(shown_on(&t, t.twin.colour.image), "its view stays while it may run");
    ahead.done();

    card.case("frames of draws and reads behind the return copy nothing, a frame of shader writes two", format);
    for round in 0..4u8 {
        let counted = Counted::now();
        let l = card.list();
        l.barrier(&t, SHADER_READ, DEPTH_WRITE);
        l.draw(&mut t, &writes, 0x60 + round, [40, 20, 130 + i32::from(round), 90], |_| 0x60 + round);
        l.barrier(&t, DEPTH_WRITE, SHADER_READ);
        let got = l.read(&t);
        l.close();
        card.submit(&[&l]);
        l.done();
        assert!(t.twin.stencil.drawn() && shown_on(&t, t.host.image));
        assert_same(&card.words(got), &t.expected(), "a read behind a draw");
        counted.took(if round == 0 { &[(CopyFor::Bridge, 1)] } else { &[] });
        t.check_images(card, "a drawn frame");
    }
    frame(card, &mut t, 33, SHADER_READ, &[(CopyFor::Bridge, 1), (CopyFor::BarrierOut, 1)]);
    assert!(t.twin.stencil.drawn(), "it moves once each way");
}

fn drawn_before_any_shader(card: &mut Card, format: Format) {
    card.case("a drawn stencil stays in the depth image and is copied at the barriers", format);
    let mut t = Texture::new(card, format);
    let writes = card.stencil_pipeline(format, 0xff, 0xff, 8);
    for round in 0..3u32 {
        let counted = Counted::now();
        let l = card.list();
        l.barrier(&t, DEPTH_WRITE, DEPTH_WRITE);
        l.draw(&mut t, &writes, 0x60 + round as u8, [20, 30, 180, 111], |_| 0x60 + round as u8);
        l.barrier(&t, DEPTH_WRITE, SHADER_READ);
        let (drawn, want_drawn) = (l.read(&t), t.expected());
        l.barrier(&t, SHADER_READ, UNORDERED);
        l.write(&mut t, 100 + round);
        l.barrier(&t, UNORDERED, SHADER_READ);
        let written = l.read(&t);
        l.barrier(&t, SHADER_READ, DEPTH_WRITE);
        l.close();
        card.submit(&[&l]);
        l.done();
        assert!(t.twin.stencil.drawn());
        assert_same(&card.words(drawn), &want_drawn, "behind the draw");
        assert_same(&card.words(written), &t.expected(), "behind the shader");
        counted.took(&[(CopyFor::BarrierIn, 1), (CopyFor::BarrierOut, 1)]);
        t.check_images(card, "a drawn stencil");
    }
}

fn copied_by_the_title(card: &mut Card, format: Format) {
    card.case("a resource copy out of and into a texture whose stencil is in the twin", format);
    let (mut a, mut b) = (moved(card, format), moved(card, format));
    frame(card, &mut a, 9, SHADER_READ, &[]);
    let counted = Counted::now();
    let l = card.list();
    l.barrier(&a, SHADER_READ, COPY_FROM);
    l.barrier(&b, SHADER_READ, COPY_TO);
    l.copy(&mut b, &a);
    l.barrier(&a, COPY_FROM, SHADER_READ);
    l.barrier(&b, COPY_TO, SHADER_READ);
    let (got_a, got_b) = (l.read(&a), l.read(&b));
    l.close();
    card.submit(&[&l]);
    l.done();
    assert_same(&card.words(got_a), &a.expected(), "the source");
    assert_same(&card.words(got_b), &b.expected(), "the destination");
    counted.took(&[(CopyFor::Copy, 1), (CopyFor::BarrierRead, 1)]);
    a.check_images(card, "the source");
    b.check_images(card, "the destination");
}

fn across_lists(card: &mut Card, format: Format) {
    card.case("clears in two lists, the read in a later submission", format);
    let mut t = moved(card, format);
    let counted = Counted::now();
    let first = card.list();
    first.barrier(&t, SHADER_READ, DEPTH_WRITE);
    first.clear(&mut t, 2, 0.0, 0x2d, Some([1, 1, 77, 129]));
    first.close();
    let second = card.list();
    second.clear(&mut t, 2, 0.0, 0x4e, Some([60, 30, 249, 80]));
    second.close();
    card.submit(&[&first, &second]);
    counted.took(&[(CopyFor::Bridge, 1)]);
    assert_eq!(t.twin.stencil.rest(), IN_DEPTH);
    t.check_images(card, "two clearing lists");
    let reading = card.list();
    reading.barrier(&t, DEPTH_WRITE, SHADER_READ);
    let got = reading.read(&t);
    reading.close();
    card.submit(&[&reading]);
    assert_same(&card.words(got), &t.expected(), "the later submission");
    counted.took(&[(CopyFor::Bridge, 2)]);
    for l in [first, second, reading] {
        l.done();
    }

    card.case("a list submitted twice", format);
    let l = card.list();
    l.barrier(&t, SHADER_READ, DEPTH_WRITE);
    l.clear(&mut t, 2, 0.0, 0x99, Some([10, 10, 200, 20]));
    l.barrier(&t, DEPTH_WRITE, SHADER_READ);
    let got = l.read(&t);
    l.close();
    for time in 0..2 {
        card.submit(&[&l]);
        assert_same(&card.words(got), &t.expected(), &format!("submission {time}"));
    }
    t.check_images(card, "a repeated list");
    l.done();
}

/// Lists written and read by two threads at once, submitted in the title's order.
fn recorded_in_parallel(card: &mut Card, format: Format) {
    card.case("32 rounds of two lists recorded at once, across the move", format);
    for round in 0..4u32 {
        let mut t = Texture::new(card, format);
        for frame in 0..8u32 {
            let (writer, reader) = (card.list(), card.list());
            let start = std::sync::Barrier::new(2);
            let shared = Shared(&reader, &t);
            let (got, seed) = (std::sync::Mutex::new(None), 31 * round + frame);
            std::thread::scope(|threads| {
                let (start, got) = (&start, &got);
                threads.spawn(move || {
                    let shared = shared;
                    let Shared(reader, t) = shared;
                    start.wait();
                    *got.lock().unwrap() = Some(reader.read(t));
                    reader.close();
                });
                start.wait();
                writer.barrier(&t, if frame == 0 { DEPTH_WRITE } else { SHADER_READ }, UNORDERED);
                writer.write_shared(&t, seed);
                writer.barrier(&t, UNORDERED, SHADER_READ);
                writer.close();
            });
            t.wrote(seed);
            card.submit(&[&writer, &reader]);
            let got = got.lock().unwrap().take().expect("recorded");
            assert_same(&card.words(got), &t.expected(), &format!("round {round}, frame {frame}"));
            writer.done();
            reader.done();
        }
        assert!(t.twin.stencil.shows_twin());
        t.check_images(card, "parallel lists");
    }
}

#[derive(Clone, Copy)]
struct Shared<'a>(&'a Recording<'a>, &'a Texture);
// SAFETY: the title records different lists on different threads, and the texture is only read.
unsafe impl Send for Shared<'_> {}
