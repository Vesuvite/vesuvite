use egui::epaint::Mesh;
use egui::{Color32, Painter, Pos2, Rect, Shape, Stroke, Vec2, pos2, vec2};

use crate::theme::{color, size};

type Pts = &'static [(f32, f32)];

const PRISM_FACETS: [(Pts, Color32); 8] = [
    (
        &[(13.0, 2.0), (16.0, 7.0), (9.0, 12.0), (5.0, 10.0)],
        color::VES_300,
    ),
    (
        &[(19.0, 2.0), (27.0, 10.0), (23.0, 12.0), (16.0, 7.0)],
        color::VES_400,
    ),
    (&[(13.0, 2.0), (19.0, 2.0), (16.0, 7.0)], color::VES_300),
    (
        &[(5.0, 10.0), (9.0, 12.0), (9.0, 20.0), (5.0, 22.0)],
        color::VES_500,
    ),
    (
        &[(27.0, 10.0), (23.0, 12.0), (23.0, 20.0), (27.0, 22.0)],
        color::VES_600,
    ),
    (
        &[(5.0, 22.0), (9.0, 20.0), (16.0, 25.0), (13.0, 30.0)],
        color::VES_600,
    ),
    (
        &[(27.0, 22.0), (19.0, 30.0), (16.0, 25.0), (23.0, 20.0)],
        color::VES_900,
    ),
    (&[(13.0, 30.0), (19.0, 30.0), (16.0, 25.0)], color::VES_600),
];

const PRISM_CORE: Pts = &[
    (16.0, 7.0),
    (23.0, 12.0),
    (23.0, 20.0),
    (16.0, 25.0),
    (9.0, 20.0),
    (9.0, 12.0),
];

const PRISM_V: [Pts; 2] = [
    &[(11.5, 12.5), (16.0, 21.5), (16.0, 17.25), (13.75, 12.5)],
    &[(16.0, 21.5), (20.5, 12.5), (18.25, 12.5), (16.0, 17.25)],
];

const PRISM_OUTER: Pts = &[
    (13.0, 2.0),
    (19.0, 2.0),
    (27.0, 10.0),
    (27.0, 22.0),
    (19.0, 30.0),
    (13.0, 30.0),
    (5.0, 22.0),
    (5.0, 10.0),
];

const PRISM_INNER: Pts = &[
    (14.0, 5.0),
    (18.0, 5.0),
    (24.0, 11.0),
    (24.0, 21.0),
    (18.0, 27.0),
    (14.0, 27.0),
    (8.0, 21.0),
    (8.0, 11.0),
];

const BACK_RIDGE: Pts = &[
    (744.0, 372.0),
    (800.0, 350.0),
    (860.0, 386.0),
    (940.0, 356.0),
    (1010.0, 392.0),
    (1090.0, 372.0),
    (1160.0, 404.0),
    (1240.0, 368.0),
    (1310.0, 398.0),
    (1370.0, 364.0),
    (1416.0, 380.0),
];

const FRONT_RIDGE: Pts = &[
    (744.0, 404.0),
    (790.0, 392.0),
    (850.0, 420.0),
    (930.0, 398.0),
    (1000.0, 428.0),
    (1080.0, 410.0),
    (1160.0, 432.0),
    (1240.0, 408.0),
    (1330.0, 430.0),
    (1416.0, 402.0),
];

const RIDGE_HIGHLIGHTS: [Pts; 3] = [
    &[(860.0, 386.0), (940.0, 356.0), (900.0, 440.0)],
    &[
        (1090.0, 372.0),
        (1160.0, 404.0),
        (1120.0, 440.0),
        (1050.0, 440.0),
    ],
    &[
        (1240.0, 368.0),
        (1310.0, 398.0),
        (1290.0, 440.0),
        (1220.0, 440.0),
    ],
];

const SHARDS: [(f32, f32, f32, f32); 6] = [
    (1080.0, 132.0, 0.0, 1.6),
    (915.0, 235.0, -16.0, 1.0),
    (1240.0, 210.0, 12.0, 1.15),
    (1170.0, 300.0, -8.0, 0.8),
    (1350.0, 300.0, 24.0, 0.7),
    (850.0, 330.0, -30.0, 0.5),
];

const SVG_HERO_BOTTOM: f32 = 440.0;

fn mapped(center: Pos2, scale: f32, pts: &[(f32, f32)]) -> Vec<Pos2> {
    pts.iter()
        .map(|&(x, y)| pos2(center.x + (x - 16.0) * scale, center.y + (y - 16.0) * scale))
        .collect()
}

fn fill(p: &Painter, pts: Vec<Pos2>, color: Color32) {
    p.add(Shape::convex_polygon(pts, color, Stroke::NONE));
}

pub fn prism(p: &Painter, center: Pos2, size: f32) {
    let k = size / 32.0;
    for (pts, color) in PRISM_FACETS {
        fill(p, mapped(center, k, pts), color);
    }
    fill(p, mapped(center, k, PRISM_CORE), color::OBSIDIAN_900);
    for pts in PRISM_V {
        fill(p, mapped(center, k, pts), color::VES_300);
    }
    if size >= 32.0 {
        p.add(Shape::closed_line(
            mapped(center, k, PRISM_OUTER),
            Stroke::new(0.75_f32 * k, color::VES_300.gamma_multiply(0.35)),
        ));
    }
}

pub fn prism_mono(p: &Painter, center: Pos2, size: f32, color: Color32) {
    let k = size / 32.0;
    let outer = mapped(center, k, PRISM_OUTER);
    let inner = mapped(center, k, PRISM_INNER);
    for i in 0..outer.len() {
        let j = (i + 1) % outer.len();
        fill(p, vec![outer[i], outer[j], inner[j], inner[i]], color);
    }
    let v = [
        &[(11.5, 12.0), (16.0, 22.0), (16.0, 16.6), (14.1, 12.0)][..],
        &[(16.0, 22.0), (20.5, 12.0), (17.9, 12.0), (16.0, 16.6)][..],
    ];
    for pts in v {
        fill(p, mapped(center, k, pts), color);
    }
}

pub fn radial_glow(p: &Painter, center: Pos2, radius: f32, color: Color32, clip: Rect) {
    const SEGMENTS: u32 = 48;
    let p = p.with_clip_rect(clip);
    let mut mesh = Mesh::default();
    mesh.colored_vertex(center, color);
    let rim = color.gamma_multiply(0.0);
    for i in 0..SEGMENTS {
        let t = i as f32 / SEGMENTS as f32 * std::f32::consts::TAU;
        mesh.colored_vertex(center + vec2(t.cos(), t.sin()) * radius, rim);
    }
    for i in 0..SEGMENTS {
        mesh.add_triangle(0, 1 + i, 1 + (i + 1) % SEGMENTS);
    }
    p.add(Shape::mesh(mesh));
}

pub fn vertical_gradient(p: &Painter, poly: &[Pos2], top: Color32, bottom: Color32) {
    if poly.len() < 3 {
        return;
    }
    let (y0, y1) = poly.iter().fold((f32::MAX, f32::MIN), |(lo, hi), q| {
        (lo.min(q.y), hi.max(q.y))
    });
    let span = (y1 - y0).max(f32::EPSILON);
    let mut mesh = Mesh::default();
    for q in poly {
        mesh.colored_vertex(*q, top.lerp_to_gamma(bottom, (q.y - y0) / span));
    }
    for i in 1..(poly.len() as u32 - 1) {
        mesh.add_triangle(0, i, i + 1);
    }
    p.add(Shape::mesh(mesh));
}

fn horizontal_fade(p: &Painter, rect: Rect, left: Color32, right: Color32) {
    let mut mesh = Mesh::default();
    mesh.colored_vertex(rect.left_top(), left);
    mesh.colored_vertex(rect.right_top(), right);
    mesh.colored_vertex(rect.right_bottom(), right);
    mesh.colored_vertex(rect.left_bottom(), left);
    mesh.add_triangle(0, 1, 2);
    mesh.add_triangle(0, 2, 3);
    p.add(Shape::mesh(mesh));
}

fn ridge(
    p: &Painter,
    map: &impl Fn(f32, f32) -> Pos2,
    top: &[(f32, f32)],
    body: Color32,
    stroke: Color32,
    line_w: f32,
) {
    for pair in top.windows(2) {
        let ((x0, y0), (x1, y1)) = (pair[0], pair[1]);
        fill(
            p,
            vec![
                map(x0, y0),
                map(x1, y1),
                map(x1, SVG_HERO_BOTTOM),
                map(x0, SVG_HERO_BOTTOM),
            ],
            body,
        );
    }
    let line: Vec<Pos2> = top.iter().map(|&(x, y)| map(x, y)).collect();
    p.add(Shape::line(line, Stroke::new(line_w, stroke)));
}

fn shard(p: &Painter, place: &impl Fn(f32, f32) -> Pos2, hairline: f32) {
    let cap = Stroke::new(hairline, color::VES_300.gamma_multiply(0.35));
    let body = Stroke::new(hairline, color::VES_300.gamma_multiply(0.30));
    let facet = |pts: &[(f32, f32)], fill_color: Color32, stroke: Stroke| {
        let pts = pts.iter().map(|&(x, y)| place(x, y)).collect();
        p.add(Shape::convex_polygon(pts, fill_color, stroke));
    };
    facet(
        &[(0.0, 0.0), (-34.0, 64.0), (-12.0, 72.0)],
        color::VES_300,
        cap,
    );
    facet(
        &[(0.0, 0.0), (-12.0, 72.0), (14.0, 72.0)],
        color::VES_400,
        cap,
    );
    facet(
        &[(0.0, 0.0), (14.0, 72.0), (32.0, 62.0)],
        color::VES_500,
        cap,
    );
    facet(
        &[(-34.0, 64.0), (-12.0, 72.0), (-12.0, 300.0), (-34.0, 292.0)],
        color::VES_500,
        body,
    );
    let center: Vec<Pos2> = [(-12.0, 72.0), (14.0, 72.0), (14.0, 300.0), (-12.0, 300.0)]
        .iter()
        .map(|&(x, y)| place(x, y))
        .collect();
    vertical_gradient(p, &center, color::VES_400, color::VES_600);
    p.add(Shape::closed_line(center, body));
    facet(
        &[(14.0, 72.0), (32.0, 62.0), (32.0, 290.0), (14.0, 300.0)],
        color::VES_600,
        body,
    );
}

fn corner_mask(p: &Painter, corner: Pos2, sx: f32, sy: f32, r: f32) {
    const STEPS: u32 = 8;
    let arc_center = corner + vec2(sx * r, sy * r);
    let dir_a = vec2(-sx, 0.0);
    let dir_b = vec2(0.0, -sy);
    let arc: Vec<Pos2> = (0..=STEPS)
        .map(|i| {
            let t = i as f32 / STEPS as f32;
            let dir = (dir_a * (1.0 - t) + dir_b * t).normalized();
            arc_center + dir * r
        })
        .collect();
    for pair in arc.windows(2) {
        fill(p, vec![corner, pair[0], pair[1]], color::OBSIDIAN_900);
    }
}

pub fn hero_crystals(p: &Painter, hero: Rect) {
    let s = hero.height() / 360.0;
    let map = |x: f32, y: f32| pos2(hero.right() + (x - 1416.0) * s, hero.top() + (y - 80.0) * s);
    let p = p.with_clip_rect(hero);
    let hairline = (0.6_f32 * s).max(0.5);

    radial_glow(&p, map(1130.0, 250.0), 300.0 * s, color::VES_GLOW_18, hero);

    for (tx, ty, rot, scale) in SHARDS {
        let (sin, cos) = rot.to_radians().sin_cos();
        let place = |lx: f32, ly: f32| {
            let (x, y) = (lx * scale, ly * scale);
            map(tx + x * cos - y * sin, ty + x * sin + y * cos)
        };
        shard(&p, &place, hairline);
    }

    ridge(
        &p,
        &map,
        BACK_RIDGE,
        color::OBSIDIAN_800,
        color::OBSIDIAN_700,
        s.max(1.0),
    );
    for pts in RIDGE_HIGHLIGHTS {
        let poly = pts.iter().map(|&(x, y)| map(x, y)).collect();
        fill(&p, poly, color::OBSIDIAN_750.gamma_multiply(0.7));
    }
    ridge(
        &p,
        &map,
        FRONT_RIDGE,
        color::OBSIDIAN_950,
        color::OBSIDIAN_700,
        s.max(1.0),
    );

    let fade = Rect::from_min_max(map(736.0, 80.0), map(1000.0, 440.0));
    horizontal_fade(
        &p,
        fade,
        color::OBSIDIAN_850,
        color::OBSIDIAN_850.gamma_multiply(0.0),
    );

    let r = f32::from(size::R_HERO);
    corner_mask(&p, hero.right_top(), -1.0, 1.0, r);
    corner_mask(&p, hero.right_bottom(), -1.0, -1.0, r);
}

pub fn play_triangle(p: &Painter, left_center: Pos2, color: Color32) {
    p.add(Shape::convex_polygon(
        vec![
            left_center + vec2(0.0, -8.0),
            left_center + vec2(0.0, 8.0),
            left_center + vec2(14.0, 0.0),
        ],
        color,
        Stroke::NONE,
    ));
}

#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub enum RailIcon {
    Home,
    Shaders,
    Settings,
    Report,
    Setup,
}

fn slot_pts(slot: Rect, pts: &[(f32, f32)]) -> Vec<Pos2> {
    let k = slot.width() / 40.0;
    pts.iter()
        .map(|&(x, y)| slot.min + vec2(x * k, y * k))
        .collect()
}

pub fn rail_icon(p: &Painter, icon: RailIcon, slot: Rect, color: Color32) {
    let k = slot.width() / 40.0;
    let stroke = Stroke::new(1.5_f32 * k, color);
    let closed = |pts: &[(f32, f32)]| {
        p.add(Shape::closed_line(slot_pts(slot, pts), stroke));
    };
    let open = |pts: &[(f32, f32)]| {
        p.add(Shape::line(slot_pts(slot, pts), stroke));
    };
    match icon {
        RailIcon::Home => closed(&[
            (12.0, 19.0),
            (20.0, 12.0),
            (28.0, 19.0),
            (28.0, 27.0),
            (23.0, 27.0),
            (23.0, 22.0),
            (17.0, 22.0),
            (17.0, 27.0),
            (12.0, 27.0),
        ]),
        RailIcon::Shaders => {
            closed(&[(20.0, 12.0), (29.0, 16.5), (20.0, 21.0), (11.0, 16.5)]);
            open(&[(11.0, 21.0), (20.0, 25.5), (29.0, 21.0)]);
            open(&[(11.0, 25.0), (20.0, 29.5), (29.0, 25.0)]);
        }
        RailIcon::Settings => {
            for (y, knob_x) in [(14.0, 16.0), (20.0, 24.0), (26.0, 18.0)] {
                open(&[(11.0, y), (29.0, y)]);
                let c = slot.min + vec2(knob_x * k, y * k);
                p.circle_filled(c, 2.2 * k, color::OBSIDIAN_850);
                p.circle_stroke(c, 2.2 * k, stroke);
            }
        }
        RailIcon::Report => {
            open(&[(14.0, 34.0), (14.0, 14.0)]);
            open(&[
                (14.0, 15.0),
                (27.0, 15.0),
                (23.5, 20.0),
                (27.0, 25.0),
                (14.0, 25.0),
            ]);
        }
        RailIcon::Setup => {
            closed(&[
                (11.0, 14.5),
                (12.0, 13.0),
                (17.5, 13.0),
                (19.5, 15.5),
                (27.0, 15.5),
                (29.0, 16.5),
                (29.0, 25.0),
                (27.0, 27.0),
                (13.0, 27.0),
                (11.0, 25.0),
            ]);
            open(&[(16.5, 21.5), (19.0, 24.0), (24.0, 19.0)]);
        }
    }
}

pub fn check(p: &Painter, center: Pos2, size: f32, color: Color32) {
    let k = size / 12.0;
    let pts = [(-6.0, -0.25), (-1.5, 4.25), (6.0, -4.25)]
        .iter()
        .map(|&(x, y)| center + vec2(x * k, y * k))
        .collect();
    p.add(Shape::line(pts, Stroke::new(2.0_f32 * k.max(0.75), color)));
}

pub fn shield_check(p: &Painter, rect: Rect, color: Color32) {
    let k = rect.width().min(rect.height()) / 24.0;
    let origin = rect.center() - Vec2::splat(12.0 * k);
    let at = |pts: &[(f32, f32)]| -> Vec<Pos2> {
        pts.iter()
            .map(|&(x, y)| origin + vec2(x * k, y * k))
            .collect()
    };
    let stroke = Stroke::new(1.75_f32 * k, color);
    p.add(Shape::closed_line(
        at(&[
            (12.0, 2.0),
            (20.0, 5.0),
            (20.0, 11.0),
            (19.0, 14.5),
            (16.5, 18.5),
            (12.0, 22.0),
            (7.5, 18.5),
            (5.0, 14.5),
            (4.0, 11.0),
            (4.0, 5.0),
        ]),
        stroke,
    ));
    p.add(Shape::line(
        at(&[(8.5, 12.0), (11.0, 14.5), (15.5, 9.5)]),
        stroke,
    ));
}

pub fn folder(p: &Painter, rect: Rect, color: Color32) {
    let k = (rect.width() / 16.0).min(rect.height() / 14.0);
    let origin = rect.center() - vec2(8.0 * k, 7.0 * k);
    let pts = [
        (0.0, 1.6),
        (0.6, 0.3),
        (2.0, 0.0),
        (6.0, 0.0),
        (8.0, 2.5),
        (14.0, 2.5),
        (15.5, 3.2),
        (16.0, 4.5),
        (16.0, 12.0),
        (15.5, 13.4),
        (14.0, 14.0),
        (2.0, 14.0),
        (0.5, 13.4),
        (0.0, 12.0),
    ]
    .iter()
    .map(|&(x, y)| origin + vec2(x * k, y * k))
    .collect();
    p.add(Shape::closed_line(
        pts,
        Stroke::new(1.5_f32 * k.max(0.75), color),
    ));
}

pub fn gear(p: &Painter, center: Pos2, size: f32, color: Color32) {
    let k = size / 20.0;
    let stroke = Stroke::new(1.6_f32 * k.max(0.75), color);
    p.circle_stroke(center, 3.2 * k, stroke);
    p.circle_stroke(center, 6.4 * k, stroke);
    for i in 0..8 {
        let a = i as f32 / 8.0 * std::f32::consts::TAU;
        let dir = vec2(a.cos(), a.sin());
        p.line_segment([center + dir * 6.4 * k, center + dir * 9.0 * k], stroke);
    }
}

pub fn chevron_right(p: &Painter, center: Pos2, size: f32, color: Color32) {
    let k = size / 12.0;
    let pts = [(-2.5, -5.0), (2.5, 0.0), (-2.5, 5.0)]
        .iter()
        .map(|&(x, y)| center + vec2(x * k, y * k))
        .collect();
    p.add(Shape::line(pts, Stroke::new(1.8_f32 * k.max(0.75), color)));
}

pub fn warning(p: &Painter, rect: Rect, color: Color32) {
    let k = rect.width().min(rect.height()) / 24.0;
    let origin = rect.center() - Vec2::splat(12.0 * k);
    let at = |x: f32, y: f32| origin + vec2(x * k, y * k);
    let stroke = Stroke::new(1.75_f32 * k, color);
    p.add(Shape::closed_line(
        vec![at(12.0, 3.0), at(22.0, 20.0), at(2.0, 20.0)],
        stroke,
    ));
    p.line_segment([at(12.0, 9.0), at(12.0, 14.0)], stroke);
    p.circle_filled(at(12.0, 17.0), 1.1 * k, color);
}

#[cfg(test)]
mod tests {
    use egui::Context;

    use super::*;

    fn paint(f: impl Fn(&Painter, Rect)) -> usize {
        let ctx = Context::default();
        let rect = Rect::from_min_size(pos2(0.0, 0.0), vec2(1328.0, 360.0));
        let output = ctx.run(egui::RawInput::default(), |ctx| {
            let painter = ctx.layer_painter(egui::LayerId::background());
            f(&painter, rect);
        });
        output.shapes.len()
    }

    #[test]
    fn every_art_routine_emits_shapes() {
        let at = pos2(40.0, 40.0);
        let slot = Rect::from_min_size(pos2(12.0, 72.0), vec2(40.0, 40.0));
        assert!(paint(|p, _| prism(p, at, 40.0)) > 0);
        assert!(paint(|p, _| prism_mono(p, at, 16.0, color::CALCITE_50)) > 0);
        assert!(paint(hero_crystals) > 0);
        assert!(paint(|p, _| play_triangle(p, at, color::OBSIDIAN_950)) > 0);
        for icon in [
            RailIcon::Home,
            RailIcon::Shaders,
            RailIcon::Settings,
            RailIcon::Report,
            RailIcon::Setup,
        ] {
            assert!(paint(|p, _| rail_icon(p, icon, slot, color::CALCITE_300)) > 0);
        }
        assert!(paint(|p, _| check(p, at, 12.0, color::VES_400)) > 0);
        assert!(paint(|p, _| shield_check(p, slot, color::VES_400)) > 0);
        assert!(paint(|p, _| folder(p, slot, color::CALCITE_500)) > 0);
        assert!(paint(|p, _| gear(p, at, 20.0, color::CALCITE_300)) > 0);
        assert!(paint(|p, _| chevron_right(p, at, 12.0, color::CALCITE_300)) > 0);
        assert!(paint(|p, _| warning(p, slot, color::MAGMA_300)) > 0);
    }

    #[test]
    fn gradient_with_degenerate_polygon_is_ignored() {
        assert_eq!(
            paint(|p, _| vertical_gradient(
                p,
                &[pos2(0.0, 0.0), pos2(1.0, 1.0)],
                color::VES_400,
                color::VES_600
            )),
            0
        );
    }
}
