//! Decoding images and rasterizing SVGs into the BGRA frames GPUI uploads.
//!
//! The measured operations are the public entry points an application's images go
//! through: `Image::to_image_data` for encoded images and `SvgRenderer::render_parsed`
//! for SVGs. A 32-bit BMP decodes with little more than a copy, so its case is dominated
//! by the conversion from the decoder's RGBA to BGRA; the PNG and SVG cases show the
//! conversion next to inflating and rasterizing. Criterion's throughput is in pixels.

use std::{hint::black_box, io::Cursor, sync::Arc};

use criterion::{BenchmarkId, Criterion, Throughput, criterion_group, criterion_main};
use gpui::{
    DevicePixels, Image, ImageFormat, MetricReport, SvgRenderer, SvgSize, size as gpui_size,
};

const SIDE: u32 = 1024;

/// One megapixel with opaque, transparent and translucent regions, so that every
/// conversion path is taken.
fn rgba_pixels() -> image::RgbaImage {
    image::RgbaImage::from_fn(SIDE, SIDE, |x, y| {
        let alpha = match (x / 64 + y / 64) % 3 {
            0 => 255,
            1 => 0,
            _ => ((x ^ y) & 0xff) as u8,
        };
        image::Rgba([
            (x & 0xff) as u8,
            (y & 0xff) as u8,
            ((x + y) & 0xff) as u8,
            alpha,
        ])
    })
}

fn encode(pixels: &image::RgbaImage, format: image::ImageFormat) -> Vec<u8> {
    let mut bytes = Cursor::new(Vec::new());
    pixels
        .write_to(&mut bytes, format)
        .expect("encoding the benchmark image");
    bytes.into_inner()
}

/// Overlapping translucent shapes with antialiased edges, so most rasterized pixels
/// have partial alpha and are un-premultiplied.
const SVG: &str = r##"<svg xmlns="http://www.w3.org/2000/svg" viewBox="0 0 64 64">
  <rect x="2" y="2" width="60" height="60" rx="12" fill="#3b82f6" fill-opacity="0.6"/>
  <circle cx="24" cy="26" r="18" fill="#f59e0b" fill-opacity="0.7"/>
  <circle cx="40" cy="38" r="20" fill="#10b981" fill-opacity="0.5"/>
  <path d="M8 56 L32 8 L56 56 Z" fill="none" stroke="#111827" stroke-width="3" stroke-opacity="0.8"/>
</svg>"##;

fn image_decode(criterion: &mut Criterion<gpui::BenchMeasurement>) {
    let svg_renderer = SvgRenderer::new(Arc::new(()));
    let pixels = rgba_pixels();
    let pixel_count = u64::from(SIDE * SIDE);

    let mut group = criterion.benchmark_group("ImageDecode");
    group.throughput(Throughput::Elements(pixel_count));

    for (name, format, image_format) in [
        ("bmp-rgba-1mp", ImageFormat::Bmp, image::ImageFormat::Bmp),
        ("png-rgba-1mp", ImageFormat::Png, image::ImageFormat::Png),
    ] {
        let image = Image::from_bytes(format, encode(&pixels, image_format));
        let report = MetricReport::new();
        group.bench_function(BenchmarkId::from_parameter(name), |bencher| {
            report.iter(bencher, || {
                black_box(
                    image
                        .to_image_data(svg_renderer.clone())
                        .expect("decoding the benchmark image"),
                )
            })
        });
        report.print("  ");
    }

    let svg = svg_renderer
        .parse_svg(SVG.as_bytes())
        .expect("parsing the benchmark SVG");
    let svg_size = SvgSize::ExactSize(gpui_size(
        DevicePixels(SIDE as i32),
        DevicePixels(SIDE as i32),
    ));
    let report = MetricReport::new();
    group.bench_function(BenchmarkId::from_parameter("svg-1mp"), |bencher| {
        report.iter(bencher, || {
            black_box(
                svg_renderer
                    .render_parsed(&svg, svg_size)
                    .expect("rasterizing the benchmark SVG"),
            )
        })
    });

    report.print("  ");
    group.finish();
}

criterion_group! {
    name = benches;
    config = Criterion::default()
        .with_measurement(gpui::BenchMeasurement::from_env_or_exit());
    targets = image_decode
}
criterion_main!(benches);
