//! The cost of a glyph the first time it appears, and of loading a font family.
//!
//! No other benchmark rasterizes glyphs: `font-zoom` cycles ten sizes, so after its
//! warm-up every glyph is in the atlas, and `atlas_upload` uploads ready-made bytes.
//! These cases call the platform text system's `glyph_raster_bounds` and
//! `rasterize_glyph`, which is what `TextSystem` runs for every glyph the atlas misses,
//! and `font_id`, which loads a family the first time text in it is drawn.
//!
//! Every glyph batch is rasterized at a font size that no earlier batch used, so a
//! cache of sized fonts keyed by size cannot hit across batches, and each batch shares
//! its size among its glyphs as the glyphs of a text run do. Criterion's throughput is
//! in glyphs, so instructions per glyph can be read from the report.

use std::{borrow::Cow, hint::black_box, rc::Rc, time::Duration};

use bench_metrics::MetricReport;
use criterion::{BatchSize, BenchmarkId, Criterion, Throughput};
use gpui::{
    BenchMeasurement, FontId, FontRun, GlyphId, Platform, PlatformTextSystem, RenderGlyphParams,
    font, px,
};

const FONTS: [(&str, &[u8]); 4] = [
    (
        "IBM Plex Sans",
        include_bytes!("../../../assets/fonts/ibm-plex-sans/IBMPlexSans-Regular.ttf"),
    ),
    (
        "IBM Plex Sans",
        include_bytes!("../../../assets/fonts/ibm-plex-sans/IBMPlexSans-SemiBold.ttf"),
    ),
    (
        "Lilex",
        include_bytes!("../../../assets/fonts/lilex/Lilex-Regular.ttf"),
    ),
    (
        "Lilex",
        include_bytes!("../../../assets/fonts/lilex/Lilex-Bold.ttf"),
    ),
];

const GLYPHS_PER_BATCH: usize = 256;
const EMOJI_PER_BATCH: usize = 64;

struct Glyph {
    font_id: FontId,
    glyph_id: GlyphId,
}

fn text_system_with_bundled_fonts() -> std::sync::Arc<dyn PlatformTextSystem> {
    let text_system = gpui_platform::bench_text_system();
    text_system
        .add_fonts(
            FONTS
                .iter()
                .map(|(_, bytes)| Cow::Borrowed(*bytes))
                .collect(),
        )
        .expect("adding the bundled fonts");
    text_system
}

/// Distinct glyphs of the bundled fonts, alternating between the fonts, from the
/// printable characters of Latin-1 and Latin Extended-A.
fn bundled_glyphs(text_system: &dyn PlatformTextSystem) -> Vec<Glyph> {
    let font_ids: Vec<FontId> = [
        ("IBM Plex Sans", gpui::FontWeight::NORMAL),
        ("IBM Plex Sans", gpui::FontWeight::SEMIBOLD),
        ("Lilex", gpui::FontWeight::NORMAL),
        ("Lilex", gpui::FontWeight::BOLD),
    ]
    .into_iter()
    .map(|(family, weight)| {
        let mut font = font(family);
        font.weight = weight;
        text_system.font_id(&font).expect("resolving a font id")
    })
    .collect();
    let mut glyphs: Vec<Glyph> = Vec::new();
    let mut seen = std::collections::HashSet::new();
    for ch in ('!'..='~').chain('\u{a1}'..='\u{17f}') {
        for &font_id in &font_ids {
            let Some(glyph_id) = text_system.glyph_for_char(font_id, ch) else {
                continue;
            };
            if seen.insert((font_id.0, glyph_id.0)) {
                glyphs.push(Glyph { font_id, glyph_id });
            }
        }
    }
    // Interleave so that every batch mixes the fonts.
    glyphs.sort_by_key(|glyph| (glyph.glyph_id.0, glyph.font_id.0));
    assert!(glyphs.len() >= GLYPHS_PER_BATCH);
    glyphs.truncate(GLYPHS_PER_BATCH);
    glyphs
}

/// Emoji glyphs of the font CoreText falls back to, found by shaping them as `layout_line`
/// does, since the emoji font is not reachable by family name.
fn emoji_glyphs(text_system: &dyn PlatformTextSystem, base: FontId) -> Vec<Glyph> {
    let text: String = ('\u{1f300}'..='\u{1f64f}').collect();
    let layout = text_system.layout_line(
        &text,
        px(14.),
        &[FontRun {
            len: text.len(),
            font_id: base,
        }],
    );
    let mut glyphs = Vec::new();
    let mut seen = std::collections::HashSet::new();
    for run in &layout.runs {
        for glyph in run.glyphs.iter() {
            if seen.insert((run.font_id.0, glyph.id.0)) {
                glyphs.push(Glyph {
                    font_id: run.font_id,
                    glyph_id: glyph.id,
                });
            }
        }
    }
    assert!(glyphs.len() >= EMOJI_PER_BATCH);
    glyphs.truncate(EMOJI_PER_BATCH);
    glyphs
}

/// A size no earlier batch used, between 12 and 13 pixels.
fn next_size(batch: &mut u32) -> f32 {
    *batch += 1;
    12.0 + (*batch % 100_000) as f32 * 1e-5
}

fn rasterize_batch(
    text_system: &dyn PlatformTextSystem,
    glyphs: &[Glyph],
    font_size: f32,
    is_emoji: bool,
    subpixel_variants: bool,
    with_bounds: bool,
) -> usize {
    let mut bytes = 0;
    for (ix, glyph) in glyphs.iter().enumerate() {
        let params = RenderGlyphParams {
            font_id: glyph.font_id,
            glyph_id: glyph.glyph_id,
            font_size: px(font_size),
            subpixel_variant: gpui::point(if subpixel_variants { (ix % 4) as u8 } else { 0 }, 0),
            scale_factor: 2.0,
            is_emoji,
            subpixel_rendering: false,
            dilation: 0,
        };
        let Ok(bounds) = text_system.glyph_raster_bounds(black_box(&params)) else {
            continue;
        };
        if !with_bounds {
            continue;
        }
        if let Ok((_, pixels)) = text_system.rasterize_glyph(black_box(&params), bounds) {
            bytes += pixels.len();
        }
    }
    bytes
}

fn glyph_raster(criterion: &mut Criterion<BenchMeasurement>) {
    assert!(
        cfg!(target_os = "macos"),
        "this benchmark requires CoreText"
    );
    assert!(!cfg!(debug_assertions), "use --profile release-fast");
    let text_system = text_system_with_bundled_fonts();
    let bundled = bundled_glyphs(text_system.as_ref());
    let emoji = emoji_glyphs(text_system.as_ref(), bundled[0].font_id);

    let mut group = criterion.benchmark_group("glyph_raster");
    group.sample_size(30);
    group.warm_up_time(Duration::from_secs(1));
    group.measurement_time(Duration::from_secs(2));

    // (name, glyphs, is_emoji, subpixel variants, rasterize after the bounds)
    let cases: [(&str, &[Glyph], bool, bool, bool); 4] = [
        ("bounds_only", &bundled, false, false, false),
        ("monochrome", &bundled, false, false, true),
        ("monochrome_subpixel_variants", &bundled, false, true, true),
        ("emoji", &emoji, true, false, true),
    ];
    for (name, glyphs, is_emoji, subpixel_variants, with_bounds) in cases {
        group.throughput(Throughput::Elements(glyphs.len() as u64));
        let report = MetricReport::new();
        group.bench_function(BenchmarkId::from_parameter(name), |bencher| {
            let mut batch = 0;
            report.iter(bencher, || {
                let font_size = next_size(&mut batch);
                black_box(rasterize_batch(
                    text_system.as_ref(),
                    glyphs,
                    font_size,
                    is_emoji,
                    subpixel_variants,
                    with_bounds,
                ))
            })
        });
        eprintln!(
            "{name}: secondary metrics per batch of {} glyphs",
            glyphs.len()
        );
        report.print("  ");
    }
    group.finish();

    // Loading a family the first time text in it is drawn. Every iteration gets a fresh
    // platform and so a fresh text system; CoreText's own caches stay warm across them,
    // as they do for any family another process or an earlier load touched.
    let mut group = criterion.benchmark_group("font_load");
    group.sample_size(30);
    group.warm_up_time(Duration::from_secs(1));
    group.measurement_time(Duration::from_secs(2));
    for family in [
        ".SystemUIFont",
        "IBM Plex Sans",
        "Lilex",
        "Menlo",
        "Helvetica Neue",
    ] {
        let report = MetricReport::new();
        group.bench_function(BenchmarkId::from_parameter(family), |bencher| {
            let mut iterations = 0;
            report.discard_pending();
            bencher.iter_batched_ref(
                || {
                    iterations += 1;
                    let platform: Rc<dyn Platform> = gpui_platform::current_platform(true);
                    let text_system = platform.text_system();
                    text_system
                        .add_fonts(
                            FONTS
                                .iter()
                                .map(|(_, bytes)| Cow::Borrowed(*bytes))
                                .collect(),
                        )
                        .expect("adding the bundled fonts");
                    (platform, text_system)
                },
                |(_platform, text_system)| {
                    black_box(
                        text_system
                            .font_id(black_box(&font(family)))
                            .expect("loading the family"),
                    )
                },
                BatchSize::PerIteration,
            );
            report.record_sample(iterations);
        });
        eprintln!("{family}: secondary metrics per family load");
        report.print("  ");
    }
    group.finish();
}

gpui::bench_group! {
    name = benches;
    config = Criterion::default().without_plots();
    targets = glyph_raster
}
gpui::bench_main!(benches);
