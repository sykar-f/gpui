//! Memory a window holds, not frame cost: each case prints the process's memory at the points
//! of its scenario, once per run, then measures steady frames like the other benches. Run with
//! `--features bench-support` and read the `memory` lines on stderr; macOS only reports them.
//!
//! - `image-gallery`: thumbnails of 160 device pixels decoded from 512x512 PNGs and
//!   rasterized from 480x480 SVGs, as in the `image_gallery` example.
//! - `spike`: a table of 30 rows, then 3000 rows for a few frames, then 30 rows again, as when
//!   a large view is shown once. What the window keeps after the spike is what it does not
//!   give back. The rows past the window's height are laid out but not painted.
//! - `scene-spike`: the same with rows a quarter of a pixel high, so that all 3000 rows are
//!   painted and the spike is in the scene as well.

use std::{
    borrow::Cow,
    collections::HashSet,
    fmt,
    io::Cursor,
    sync::{Arc, Mutex},
    time::Duration,
};

use gpui::{
    App, BenchAppContext, Context, Entity, Image, ImageFormat, IntoElement, ParentElement as _,
    Render, SharedString, Styled as _, Window, div, img, px, rgb, size,
};

const WINDOW_WIDTH: f32 = 1100.;
const WINDOW_HEIGHT: f32 = 860.;
const THUMBNAILS: usize = 30;
const SMALL_TABLE: usize = 30;
const LARGE_TABLE: usize = 3_000;
const SPIKE_FRAMES: usize = 5;
const SETTLE_FRAMES: usize = 300;

static FONTS: &[&[u8]] = &[include_bytes!(
    "../../../assets/fonts/ibm-plex-sans/IBMPlexSans-Regular.ttf"
)];

#[derive(Clone, Copy)]
enum Scenario {
    ImageGallery,
    Spike,
    SceneSpike,
}

impl fmt::Display for Scenario {
    fn fmt(&self, formatter: &mut fmt::Formatter) -> fmt::Result {
        match self {
            Scenario::ImageGallery => write!(formatter, "image-gallery"),
            Scenario::Spike => write!(formatter, "spike"),
            Scenario::SceneSpike => write!(formatter, "scene-spike"),
        }
    }
}

struct Gallery {
    images: Vec<Arc<Image>>,
}

impl Render for Gallery {
    fn render(&mut self, _: &mut Window, _: &mut Context<Self>) -> impl IntoElement {
        div()
            .size_full()
            .flex()
            .flex_wrap()
            .gap_2()
            .p_4()
            .bg(rgb(0xe9e9e9))
            .children(self.images.iter().map(|image| img(image.clone()).size_20()))
    }
}

struct Table {
    rows: usize,
    row_height: f32,
    labels: Vec<SharedString>,
}

impl Render for Table {
    fn render(&mut self, _: &mut Window, _: &mut Context<Self>) -> impl IntoElement {
        div()
            .size_full()
            .flex()
            .flex_col()
            .bg(rgb(0xf8fafc))
            .font_family("IBM Plex Sans")
            .text_size(px(14.))
            .children(
                self.labels[..self.rows]
                    .iter()
                    .enumerate()
                    .map(|(index, label)| {
                        div()
                            .flex()
                            .flex_row()
                            .h(px(self.row_height))
                            .px(px(16.))
                            .border_b_1()
                            .border_color(rgb(0xeeeeee))
                            .child(div().w(px(120.)).child(format!("#{}", 10_000 + index)))
                            .child(div().w(px(260.)).child(label.clone()))
                            .child(
                                div()
                                    .w(px(160.))
                                    .h(px(6.))
                                    .rounded(px(3.))
                                    .bg(rgb(0xe5e7eb))
                                    .child(
                                        div()
                                            .h_full()
                                            .w(px((index % 160) as f32))
                                            .bg(rgb(0x6366f1)),
                                    ),
                            )
                            .child(div().flex_1().child(format!(
                                "${}.{:02}",
                                index * 7 % 900,
                                index % 100
                            )))
                    }),
            )
    }
}

/// Encodes a 512x512 PNG with a gradient, so it does not compress to nothing.
fn png_thumbnail(seed: u8) -> Vec<u8> {
    let image = image::RgbaImage::from_fn(512, 512, |x, y| {
        image::Rgba([(x / 2) as u8, (y / 2) as u8, seed, 255])
    });
    let mut bytes = Vec::new();
    image
        .write_to(&mut Cursor::new(&mut bytes), image::ImageFormat::Png)
        .expect("PNG should encode");
    bytes
}

fn svg_thumbnail(seed: u8) -> Vec<u8> {
    format!(
        r##"<svg xmlns="http://www.w3.org/2000/svg" width="480" height="480"><circle cx="240" cy="240" r="200" fill="#38BD{seed:02X}"/><rect x="140" y="140" width="200" height="200" fill="#222222"/></svg>"##
    )
    .into_bytes()
}

/// What the memory of this process is: its footprint after asking malloc to return the pages
/// it can, the bytes malloc has handed out, and the GPU memory it holds.
#[cfg(target_os = "macos")]
fn memory_line() -> String {
    #[repr(C)]
    #[derive(Default)]
    struct MallocStatistics {
        blocks_in_use: u32,
        size_in_use: usize,
        max_size_in_use: usize,
        size_allocated: usize,
    }
    unsafe extern "C" {
        fn malloc_zone_pressure_relief(zone: *mut std::ffi::c_void, goal: usize) -> usize;
        fn malloc_zone_statistics(zone: *mut std::ffi::c_void, stats: *mut MallocStatistics);
    }
    let mut stats = MallocStatistics::default();
    // SAFETY: a null zone means every zone, and `stats` outlives the call.
    unsafe {
        malloc_zone_pressure_relief(std::ptr::null_mut(), 0);
        malloc_zone_statistics(std::ptr::null_mut(), &mut stats);
    }
    // Blocking is what this setup step wants: the window is idle while `footprint` reads it.
    #[expect(
        clippy::disallowed_methods,
        reason = "measurement step outside the timed loop"
    )]
    let output = std::process::Command::new("/usr/bin/footprint")
        .args(["-f", "bytes", &std::process::id().to_string()])
        .output()
        .map(|output| String::from_utf8_lossy(&output.stdout).into_owned())
        .unwrap_or_default();
    let field = |category: &str| -> u64 {
        output
            .lines()
            .filter(|line| line.trim_end().ends_with(category))
            .filter_map(|line| line.split_whitespace().next()?.parse::<u64>().ok())
            .sum()
    };
    let footprint = output
        .split("Footprint: ")
        .nth(1)
        .and_then(|rest| rest.split_whitespace().next())
        .and_then(|bytes| bytes.parse::<u64>().ok())
        .unwrap_or(0);
    let mib = |bytes: u64| bytes as f64 / (1024. * 1024.);
    format!(
        "footprint {:.1} MiB, malloc in use {:.1} MiB, GPU {:.1} MiB",
        mib(footprint),
        mib(stats.size_in_use as u64),
        mib(field("IOAccelerator (graphics)") + field("IOAccelerator")),
    )
}

#[cfg(not(target_os = "macos"))]
fn memory_line() -> String {
    "not measured on this platform".into()
}

/// Prints the memory at `phase`, the first time this run reaches it.
fn report(scenario: Scenario, phase: &str) {
    static PRINTED: Mutex<Option<HashSet<String>>> = Mutex::new(None);
    let key = format!("{scenario} {phase}");
    let mut printed = PRINTED.lock().unwrap();
    if printed.get_or_insert_with(HashSet::new).insert(key.clone()) {
        eprintln!("memory {key}: {}", memory_line());
    }
}

fn draw_frames(window: &mut gpui::BenchWindowContext, cx: &BenchAppContext, frames: usize) {
    for _ in 0..frames {
        window.update(|window, _| window.refresh());
        cx.run_until_idle();
    }
}

#[gpui::bench(
    inputs = [Scenario::ImageGallery, Scenario::Spike, Scenario::SceneSpike],
    input_name = "scenario",
    group = "MemoryFootprint",
    fps = 60
)]
fn memory(scenario: &Scenario, cx: &mut BenchAppContext) {
    let scenario = *scenario;
    cx.update(|cx: &mut App| {
        cx.text_system()
            .add_fonts(FONTS.iter().map(|font| Cow::Borrowed(*font)).collect())
    })
    .expect("failed to load fonts");
    let mut window = cx.add_empty_window();
    window.simulate_resize(size(px(WINDOW_WIDTH), px(WINDOW_HEIGHT)));
    draw_frames(&mut window, cx, 1);
    report(scenario, "empty window");

    match scenario {
        Scenario::ImageGallery => {
            let images = (0..THUMBNAILS)
                .map(|index| {
                    let seed = index as u8;
                    Arc::new(if index % 2 == 0 {
                        Image::from_bytes(ImageFormat::Png, png_thumbnail(seed))
                    } else {
                        Image::from_bytes(ImageFormat::Svg, svg_thumbnail(seed))
                    })
                })
                .collect::<Vec<_>>();
            let gallery: Entity<Gallery> =
                window.update(|window, cx| window.replace_root(cx, |_, _| Gallery { images }));
            // The first frames start the loads; later ones paint what loaded.
            for _ in 0..10 {
                draw_frames(&mut window, cx, 1);
            }
            report(scenario, "thumbnails painted");
            draw_frames(&mut window, cx, SETTLE_FRAMES);
            report(scenario, "after 300 more frames");
            cx.bench_renderer(gallery, |_, window, _| window.refresh());
        }
        Scenario::Spike | Scenario::SceneSpike => {
            let labels = (0..LARGE_TABLE)
                .map(|index| SharedString::from(format!("Customer {index}")))
                .collect();
            let table: Entity<Table> = window.update(|window, cx| {
                window.replace_root(cx, |_, _| Table {
                    rows: SMALL_TABLE,
                    row_height: match scenario {
                        Scenario::SceneSpike => 0.25,
                        _ => 28.,
                    },
                    labels,
                })
            });
            draw_frames(&mut window, cx, SETTLE_FRAMES);
            report(scenario, "30 rows");
            window.update(|_, cx| table.update(cx, |table, _| table.rows = LARGE_TABLE));
            draw_frames(&mut window, cx, SPIKE_FRAMES);
            report(scenario, "3000 rows");
            window.update(|_, cx| table.update(cx, |table, _| table.rows = SMALL_TABLE));
            draw_frames(&mut window, cx, 1);
            report(scenario, "30 rows again, 1 frame");
            draw_frames(&mut window, cx, SETTLE_FRAMES);
            report(scenario, "30 rows again, 300 frames");
            cx.bench_renderer(table, |_, window, _| window.refresh());
        }
    }
}

gpui::bench_group! {
    name = benches;
    config = criterion::Criterion::default()
        .sample_size(10)
        .warm_up_time(Duration::from_millis(500))
        .measurement_time(Duration::from_secs(2))
        .without_plots();
    targets = memory
}
gpui::bench_main!(benches);
