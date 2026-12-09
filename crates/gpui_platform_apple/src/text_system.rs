use anyhow::anyhow;
use core_foundation::{
    array::{CFArray, CFArrayRef},
    attributed_string::CFMutableAttributedString,
    base::{CFRange, CFType, TCFType},
    number::CFNumber,
    string::CFString,
};
use core_graphics::{
    base::{CGFloat, CGGlyph, kCGImageAlphaPremultipliedLast},
    color_space::CGColorSpace,
    context::{CGContext, CGTextDrawingMode},
    geometry::{CGPoint, CGSize},
};
use core_text::{
    font::CTFont,
    font_collection::CTFontCollectionRef,
    font_descriptor::{
        CTFontDescriptor, kCTFontSlantTrait, kCTFontSymbolicTrait, kCTFontWeightTrait,
        kCTFontWidthTrait,
    },
    line::CTLine,
    run::{CTRun, CTRunRef},
    string_attributes::{kCTFontAttributeName, kCTParagraphStyleAttributeName},
};
use font_kit::{
    font::Font as FontKitFont,
    handle::Handle,
    hinting::HintingOptions,
    metrics::Metrics,
    properties::{Style as FontkitStyle, Weight as FontkitWeight},
    source::SystemSource,
    sources::mem::MemSource,
};
use gpui::{
    Bounds, DevicePixels, Font, FontFallbacks, FontFeatures, FontId, FontMetrics, FontRun,
    FontStyle, FontWeight, GlyphId, LineLayout, Pixels, PlatformTextSystem, RenderGlyphParams,
    Result, SUBPIXEL_VARIANTS_X, ShapedGlyph, ShapedGlyphs, ShapedRun, SharedString, Size,
    TextRenderingMode, point, px, size, swap_rgba_pa_to_bgra,
};
use gpui_util::collections::{FxHashMap, FxHashSet};
use objc2_core_text::{CTParagraphStyle, CTParagraphStyleSetting, CTParagraphStyleSpecifier};
use parking_lot::{RwLock, RwLockUpgradableReadGuard};
use pathfinder_geometry::{
    rect::{RectF, RectI},
    transform2d::Transform2F,
    vector::Vector2F,
};
use smallvec::SmallVec;
use std::{borrow::Cow, char, convert::TryFrom, ptr::NonNull, sync::Arc};

#[cfg(target_os = "macos")]
use {
    gpui::{Hsla, Rgba},
    std::sync::OnceLock,
};

use crate::open_type::apply_features_and_fallbacks;

#[allow(non_upper_case_globals)]
const kCGImageAlphaOnly: u32 = 7;

/// Apple text system using CoreText for font shaping.
pub struct AppleTextSystem(RwLock<AppleTextSystemState>);

#[derive(Clone, PartialEq, Eq, Hash)]
struct FontKey {
    font_family: SharedString,
    font_features: FontFeatures,
    font_fallbacks: Option<FontFallbacks>,
}

struct TabParagraphStyle(CFType);

// This contains only immutable CTParagraphStyle objects, which Core Text permits
// sharing across threads.
unsafe impl Send for TabParagraphStyle {}
unsafe impl Sync for TabParagraphStyle {}

struct AppleTextSystemState {
    memory_source: MemSource,
    system_source: SystemSource,
    fonts: Vec<FontKitFont>,
    font_selections: FxHashMap<Font, FontId>,
    font_ids_by_postscript_name: FxHashMap<String, FontId>,
    font_ids_by_font_key: FxHashMap<FontKey, SmallVec<[FontId; 4]>>,
    has_color_glyphs: Vec<bool>,
    tab_paragraph_styles: FxHashMap<(FontId, Pixels), TabParagraphStyle>,
    /// CoreText rebuilds its glyph advance cache for every new `CTFont`, so `layout_line`
    /// keeps the fonts it sets instead of making a fresh one for each run of each line.
    sized_fonts: FxHashMap<(FontId, u32), CTFont>,
    /// Shaped font runs keyed by `run_layout_key`. `layout_line` sets adjacent runs in
    /// different fonts, so CoreText shapes each run of a line as it would shape it alone.
    run_layouts: FxHashMap<Box<[u8]>, RunLayout>,
    /// The heap size of the keys and glyphs of `run_layouts`.
    run_layout_bytes: usize,
    run_layout_key: Vec<u8>,
    run_advances: Vec<CGSize>,
}

/// Font sizes can animate, so the cache is cleared rather than left to grow.
const MAX_SIZED_FONTS: usize = 256;

/// `run_layouts` is cleared rather than grown past this many entries, which keeps its table
/// at 4096 buckets, or past this many bytes of keys and glyphs.
const MAX_RUN_LAYOUTS: usize = 3584;
const MAX_RUN_LAYOUT_BYTES: usize = 768 << 10;

/// Longer lines are laid out whole, without consulting `run_layouts`.
const MAX_RUN_LAYOUT_LINE_LEN: usize = 512;

/// The CoreText runs that one font run of a line shapes into.
#[derive(Default)]
struct RunLayout {
    glyph_runs: SmallVec<[GlyphRunLayout; 1]>,
}

struct GlyphRunLayout {
    font_id: FontId,
    is_emoji: bool,
    /// The run's typographic width, which CoreText adds up for the width of the line.
    width: f64,
    glyphs: Box<[RunGlyph]>,
}

struct RunGlyph {
    /// CoreText positions a glyph at the sum of the advances before it in the line.
    advance: f64,
    id: GlyphId,
    /// Byte index relative to the start of the font run.
    index: u32,
    y: f32,
}

impl RunLayout {
    fn heap_size(&self, key_len: usize) -> usize {
        key_len
            + self
                .glyph_runs
                .iter()
                .map(|run| run.glyphs.len() * std::mem::size_of::<RunGlyph>())
                .sum::<usize>()
            + if self.glyph_runs.spilled() {
                self.glyph_runs.len() * std::mem::size_of::<GlyphRunLayout>()
            } else {
                0
            }
    }
}

unsafe extern "C" {
    fn CTRunGetAdvances(run: CTRunRef, range: CFRange, buffer: *mut CGSize);
}

impl AppleTextSystem {
    /// Create a new AppleTextSystem.
    pub fn new() -> Self {
        Self(RwLock::new(AppleTextSystemState {
            memory_source: MemSource::empty(),
            system_source: SystemSource::new(),
            fonts: Vec::new(),
            font_selections: FxHashMap::default(),
            font_ids_by_postscript_name: FxHashMap::default(),
            font_ids_by_font_key: FxHashMap::default(),
            has_color_glyphs: Vec::new(),
            tab_paragraph_styles: FxHashMap::default(),
            sized_fonts: FxHashMap::default(),
            run_layouts: FxHashMap::default(),
            run_layout_bytes: 0,
            run_layout_key: Vec::new(),
            run_advances: Vec::new(),
        }))
    }
}

impl Default for AppleTextSystem {
    fn default() -> Self {
        Self::new()
    }
}

impl PlatformTextSystem for AppleTextSystem {
    fn add_fonts(&self, fonts: Vec<Cow<'static, [u8]>>) -> Result<()> {
        self.0.write().add_fonts(fonts)
    }

    fn all_font_names(&self) -> Vec<String> {
        let mut names = Vec::new();
        let collection = core_text::font_collection::create_for_all_families();
        // NOTE: We intentionally avoid using `collection.get_descriptors()` here because
        // it has a memory leak bug in core-text v21.0.0. The upstream code uses
        // `wrap_under_get_rule` but `CTFontCollectionCreateMatchingFontDescriptors`
        // follows the Create Rule (caller owns the result), so it should use
        // `wrap_under_create_rule`. We call the function directly with correct memory management.
        unsafe extern "C" {
            fn CTFontCollectionCreateMatchingFontDescriptors(
                collection: CTFontCollectionRef,
            ) -> CFArrayRef;
        }
        let descriptors: Option<CFArray<CTFontDescriptor>> = unsafe {
            let array_ref =
                CTFontCollectionCreateMatchingFontDescriptors(collection.as_concrete_TypeRef());
            if array_ref.is_null() {
                None
            } else {
                Some(CFArray::wrap_under_create_rule(array_ref))
            }
        };
        let Some(descriptors) = descriptors else {
            return names;
        };
        for descriptor in descriptors.into_iter() {
            names.extend(lenient_font_attributes::family_name(&descriptor));
        }
        if let Ok(fonts_in_memory) = self.0.read().memory_source.all_families() {
            names.extend(fonts_in_memory);
        }
        names
    }

    fn font_id(&self, font: &Font) -> Result<FontId> {
        let lock = self.0.upgradable_read();
        if let Some(font_id) = lock.font_selections.get(font) {
            Ok(*font_id)
        } else {
            let mut lock = RwLockUpgradableReadGuard::upgrade(lock);
            let font_key = FontKey {
                font_family: font.family.clone(),
                font_features: font.features.clone(),
                font_fallbacks: font.fallbacks.clone(),
            };
            let candidates = if let Some(font_ids) = lock.font_ids_by_font_key.get(&font_key) {
                font_ids.as_slice()
            } else {
                let font_ids =
                    lock.load_family(&font.family, &font.features, font.fallbacks.as_ref())?;
                lock.font_ids_by_font_key.insert(font_key.clone(), font_ids);
                lock.font_ids_by_font_key[&font_key].as_ref()
            };

            let candidate_properties = candidates
                .iter()
                .map(|font_id| lock.fonts[font_id.0].properties())
                .collect::<SmallVec<[_; 4]>>();

            let ix = font_kit::matching::find_best_match(
                &candidate_properties,
                &font_kit::properties::Properties {
                    style: fontkit_style(font.style),
                    weight: fontkit_weight(font.weight),
                    stretch: Default::default(),
                },
            )?;

            let font_id = candidates[ix];
            lock.font_selections.insert(font.clone(), font_id);
            Ok(font_id)
        }
    }

    fn font_metrics(&self, font_id: FontId) -> FontMetrics {
        font_kit_metrics_to_metrics(self.0.read().fonts[font_id.0].metrics())
    }

    fn typographic_bounds(&self, font_id: FontId, glyph_id: GlyphId) -> Result<Bounds<f32>> {
        Ok(bounds_from_rect(
            self.0.read().fonts[font_id.0].typographic_bounds(glyph_id.0)?,
        ))
    }

    fn advance(&self, font_id: FontId, glyph_id: GlyphId) -> Result<Size<f32>> {
        self.0.read().advance(font_id, glyph_id)
    }

    fn glyph_for_char(&self, font_id: FontId, ch: char) -> Option<GlyphId> {
        self.0.read().glyph_for_char(font_id, ch)
    }

    fn glyph_raster_bounds(&self, params: &RenderGlyphParams) -> Result<Bounds<DevicePixels>> {
        self.0.read().raster_bounds(params)
    }

    fn rasterize_glyph(
        &self,
        glyph_id: &RenderGlyphParams,
        raster_bounds: Bounds<DevicePixels>,
    ) -> Result<(Size<DevicePixels>, Vec<u8>)> {
        self.0.read().rasterize_glyph(glyph_id, raster_bounds)
    }

    fn layout_line(&self, text: &str, font_size: Pixels, font_runs: &[FontRun]) -> LineLayout {
        self.0.write().layout_line(text, font_size, font_runs)
    }

    fn recommended_rendering_mode(
        &self,
        _font_id: FontId,
        _font_size: Pixels,
    ) -> TextRenderingMode {
        TextRenderingMode::Grayscale
    }

    #[cfg(target_os = "macos")]
    fn glyph_dilation_for_color(&self, color: Hsla) -> u8 {
        // When font smoothing is enabled, CoreGraphics thickens glyph strokes by an amount that
        // depends on the foreground color's luminance. We replicate the logic used by CoreGraphics
        // to select between the different levels of dilation.
        if !font_smoothing_allowed_by_user() {
            return 0;
        }
        let rgba: Rgba = color.into();
        let luminance = 0.2126 * rgba.r + 0.7152 * rgba.g + 0.0722 * rgba.b;
        let level = ((4.0 * luminance) + 0.5).floor() as i32;
        level.clamp(0, 4) as u8
    }
}

#[cfg(target_os = "macos")]
fn font_smoothing_allowed_by_user() -> bool {
    static ALLOWED: OnceLock<bool> = OnceLock::new();
    *ALLOWED.get_or_init(|| {
        use core_foundation_sys::preferences::{
            CFPreferencesCopyAppValue, kCFPreferencesCurrentApplication,
        };

        let key = CFString::new("AppleFontSmoothing");
        let value_ref = unsafe {
            CFPreferencesCopyAppValue(key.as_concrete_TypeRef(), kCFPreferencesCurrentApplication)
        };
        if value_ref.is_null() {
            return true;
        }
        let value = unsafe { CFType::wrap_under_create_rule(value_ref) };
        let Some(number) = value.downcast_into::<CFNumber>() else {
            return true;
        };
        // Only an explicit value of `0` means that font smoothing is disabled.
        number.to_i64() != Some(0)
    })
}

impl AppleTextSystemState {
    fn add_fonts(&mut self, fonts: Vec<Cow<'static, [u8]>>) -> Result<()> {
        let fonts = fonts
            .into_iter()
            .map(|bytes| match bytes {
                Cow::Borrowed(embedded_font) => {
                    let data_provider = unsafe {
                        core_graphics::data_provider::CGDataProvider::from_slice(embedded_font)
                    };
                    let font = core_graphics::font::CGFont::from_data_provider(data_provider)
                        .map_err(|()| anyhow!("Could not load an embedded font."))?;
                    let font = font_kit::loaders::core_text::Font::from_core_graphics_font(font);
                    Ok(Handle::from_native(&font))
                }
                Cow::Owned(bytes) => Ok(Handle::from_memory(Arc::new(bytes), 0)),
            })
            .collect::<Result<Vec<_>>>()?;
        self.memory_source.add_fonts(fonts.into_iter())?;
        Ok(())
    }

    fn load_family(
        &mut self,
        name: &str,
        features: &FontFeatures,
        fallbacks: Option<&FontFallbacks>,
    ) -> Result<SmallVec<[FontId; 4]>> {
        let name = gpui::font_name_with_fallbacks(name, ".AppleSystemUIFont");

        let mut font_ids = SmallVec::new();
        let mut postscript_names_seen = FxHashSet::default();
        let family = self
            .memory_source
            .select_family_by_name(name)
            .or_else(|_| self.system_source.select_family_by_name(name))?;
        for font in family.fonts() {
            let mut font = font.load()?;

            apply_features_and_fallbacks(&mut font, features, fallbacks)?;
            // This block contains a precautionary fix to guard against loading fonts
            // that might cause panics due to `.unwrap()`s up the chain.
            {
                // We use the 'm' character for text measurements in various spots
                // (e.g., the editor). However, at time of writing some of those usages
                // will panic if the font has no 'm' glyph.
                //
                // Therefore, we check up front that the font has the necessary glyph.
                let has_m_glyph = font.glyph_for_char('m').is_some();

                // HACK: The 'Segoe Fluent Icons' font does not have an 'm' glyph,
                // but we need to be able to load it for rendering Windows icons in
                // the Storybook (on macOS).
                let is_segoe_fluent_icons = font.full_name() == "Segoe Fluent Icons";

                if !has_m_glyph && !is_segoe_fluent_icons {
                    // I spent far too long trying to track down why a font missing the 'm'
                    // character wasn't loading. This log statement will hopefully save
                    // someone else from suffering the same fate.
                    log::warn!(
                        "font '{}' has no 'm' character and was not loaded",
                        font.full_name()
                    );
                    continue;
                }
            }

            // We've seen a number of panics in production caused by calling font.properties()
            // which unwraps a downcast to CFNumber. This is an attempt to avoid the panic,
            // and to try and identify the incalcitrant font.
            let traits = font.native_font().all_traits();
            if unsafe {
                !(traits
                    .get(kCTFontSymbolicTrait)
                    .downcast::<CFNumber>()
                    .is_some()
                    && traits
                        .get(kCTFontWidthTrait)
                        .downcast::<CFNumber>()
                        .is_some()
                    && traits
                        .get(kCTFontWeightTrait)
                        .downcast::<CFNumber>()
                        .is_some()
                    && traits
                        .get(kCTFontSlantTrait)
                        .downcast::<CFNumber>()
                        .is_some())
            } {
                log::error!(
                    "Failed to read traits for font {:?} (PostScript name {:?})",
                    font.full_name(),
                    font.postscript_name(),
                );
                continue;
            }

            let Some(postscript_name) = font.postscript_name() else {
                log::warn!(
                    "font {:?} in family {:?} has no PostScript name; skipping",
                    font.full_name(),
                    name,
                );
                continue;
            };
            // Dedup is scoped to this single `load_family` call (issue #55472).
            // The same family can be reloaded later under a different `FontKey`
            // (different features/fallbacks); a global check against
            // `font_ids_by_postscript_name` would skip every already-registered
            // font and leave the second call's `font_ids` empty.
            if !postscript_names_seen.insert(postscript_name.clone()) {
                log::warn!(
                    "skipping duplicate font {:?} with PostScript name {:?} \
                     in family {:?}",
                    font.full_name(),
                    postscript_name,
                    name,
                );
                continue;
            }
            let font_id = FontId(self.fonts.len());
            font_ids.push(font_id);
            self.font_ids_by_postscript_name
                .insert(postscript_name, font_id);
            self.has_color_glyphs.push(has_color_glyphs(&font));
            self.fonts.push(font);
        }
        Ok(font_ids)
    }

    fn advance(&self, font_id: FontId, glyph_id: GlyphId) -> Result<Size<f32>> {
        Ok(size_from_vector2f(
            self.fonts[font_id.0].advance(glyph_id.0)?,
        ))
    }

    fn glyph_for_char(&self, font_id: FontId, ch: char) -> Option<GlyphId> {
        self.fonts[font_id.0].glyph_for_char(ch).map(GlyphId)
    }

    fn id_for_native_font(&mut self, requested_font: CTFont) -> FontId {
        let postscript_name = requested_font.postscript_name();
        if let Some(font_id) = self.font_ids_by_postscript_name.get(&postscript_name) {
            *font_id
        } else {
            let font_id = FontId(self.fonts.len());
            self.font_ids_by_postscript_name
                .insert(postscript_name, font_id);
            let font =
                font_kit::font::Font::from_core_graphics_font(requested_font.copy_to_CGFont());
            self.has_color_glyphs.push(has_color_glyphs(&font));
            self.fonts.push(font);
            font_id
        }
    }

    fn is_emoji(&self, font_id: FontId) -> bool {
        self.has_color_glyphs
            .get(font_id.0)
            .copied()
            .unwrap_or(false)
    }

    fn raster_bounds(&self, params: &RenderGlyphParams) -> Result<Bounds<DevicePixels>> {
        let font = &self.fonts[params.font_id.0];
        let scale = Transform2F::from_scale(params.scale_factor);
        let bounds: Bounds<DevicePixels> = bounds_from_rect_i(font.raster_bounds(
            params.glyph_id.0,
            params.font_size.into(),
            scale,
            HintingOptions::None,
            font_kit::canvas::RasterizationOptions::GrayscaleAa,
        )?);

        // Expand the bounds by 1 pixel on each side to give CG room for anti-aliasing.
        Ok(bounds.dilate(DevicePixels(1)))
    }

    fn rasterize_glyph(
        &self,
        params: &RenderGlyphParams,
        glyph_bounds: Bounds<DevicePixels>,
    ) -> Result<(Size<DevicePixels>, Vec<u8>)> {
        if glyph_bounds.size.width.0 == 0 || glyph_bounds.size.height.0 == 0 {
            anyhow::bail!("glyph bounds are empty");
        } else {
            // Add an extra pixel when the subpixel variant isn't zero to make room for anti-aliasing.
            let mut bitmap_size = glyph_bounds.size;
            if params.subpixel_variant.x > 0 {
                bitmap_size.width += DevicePixels(1);
            }
            if params.subpixel_variant.y > 0 {
                bitmap_size.height += DevicePixels(1);
            }
            let bitmap_size = bitmap_size;

            let mut bytes;
            let cx;
            if params.is_emoji {
                bytes = vec![0; bitmap_size.width.0 as usize * 4 * bitmap_size.height.0 as usize];
                cx = CGContext::create_bitmap_context(
                    Some(bytes.as_mut_ptr() as *mut _),
                    bitmap_size.width.0 as usize,
                    bitmap_size.height.0 as usize,
                    8,
                    bitmap_size.width.0 as usize * 4,
                    &CGColorSpace::create_device_rgb(),
                    kCGImageAlphaPremultipliedLast,
                );
            } else {
                bytes = vec![0; bitmap_size.width.0 as usize * bitmap_size.height.0 as usize];
                cx = CGContext::create_bitmap_context(
                    Some(bytes.as_mut_ptr() as *mut _),
                    bitmap_size.width.0 as usize,
                    bitmap_size.height.0 as usize,
                    8,
                    bitmap_size.width.0 as usize,
                    &CGColorSpace::create_device_gray(),
                    kCGImageAlphaOnly,
                );
            }

            // Move the origin to bottom left and account for scaling, this
            // makes drawing text consistent with the font-kit's raster_bounds.
            cx.translate(
                -glyph_bounds.origin.x.0 as CGFloat,
                (glyph_bounds.origin.y.0 + glyph_bounds.size.height.0) as CGFloat,
            );
            cx.scale(
                params.scale_factor as CGFloat,
                params.scale_factor as CGFloat,
            );

            let subpixel_shift = params
                .subpixel_variant
                .map(|v| v as f32 / SUBPIXEL_VARIANTS_X as f32);
            cx.set_text_drawing_mode(CGTextDrawingMode::CGTextFill);
            cx.set_allows_antialiasing(true);
            cx.set_should_antialias(true);
            cx.set_allows_font_subpixel_positioning(true);
            cx.set_should_subpixel_position_fonts(true);
            cx.set_allows_font_subpixel_quantization(false);
            cx.set_should_subpixel_quantize_fonts(false);

            if cfg!(target_os = "macos") && params.dilation > 0 {
                let luminance = params.dilation as f64 * 0.25;
                cx.set_should_smooth_fonts(true);
                cx.set_gray_fill_color(luminance, 1.0);
            } else {
                cx.set_gray_fill_color(0.0, 1.0);
            }
            self.fonts[params.font_id.0]
                .native_font()
                .clone_with_font_size(f32::from(params.font_size) as CGFloat)
                .draw_glyphs(
                    &[params.glyph_id.0 as CGGlyph],
                    &[CGPoint::new(
                        (subpixel_shift.x / params.scale_factor) as CGFloat,
                        (subpixel_shift.y / params.scale_factor) as CGFloat,
                    )],
                    cx,
                );

            if params.is_emoji {
                // Convert from RGBA with premultiplied alpha to BGRA with straight alpha.
                for pixel in bytes.chunks_exact_mut(4) {
                    swap_rgba_pa_to_bgra(pixel);
                }
            }

            Ok((bitmap_size, bytes))
        }
    }

    fn sized_font(&mut self, font_id: FontId, size: Pixels) -> CTFont {
        let key = (font_id, f32::from(size).to_bits());
        if let Some(font) = self.sized_fonts.get(&key) {
            return font.clone();
        }
        if self.sized_fonts.len() >= MAX_SIZED_FONTS {
            self.sized_fonts.clear();
        }
        let font = self.fonts[font_id.0]
            .native_font()
            .clone_with_font_size(size.into());
        self.sized_fonts.insert(key, font.clone());
        font
    }

    fn layout_line(&mut self, text: &str, font_size: Pixels, font_runs: &[FontRun]) -> LineLayout {
        if run_layouts_compose(text, font_runs) {
            self.layout_line_from_runs(text, font_size, font_runs)
        } else {
            self.layout_whole_line(text, font_size, font_runs, false)
        }
    }

    /// Lays out a line that `run_layouts_compose` accepts from the layouts of its font runs,
    /// shaping only the runs that are not cached yet.
    fn layout_line_from_runs(
        &mut self,
        text: &str,
        font_size: Pixels,
        font_runs: &[FontRun],
    ) -> LineLayout {
        let mut missing = SmallVec::<[usize; 8]>::new();
        let mut run_start = 0;
        for (ix, run) in font_runs.iter().enumerate() {
            let run_text = &text[run_start..run_start + run.len];
            run_start += run.len;
            set_run_layout_key(
                &mut self.run_layout_key,
                run.font_id,
                run_font_size(font_size, ix),
                run_text,
            );
            if !self
                .run_layouts
                .contains_key(self.run_layout_key.as_slice())
            {
                missing.push(ix);
            }
        }
        // Shaping a run alone costs about as much as shaping it within its line.
        if missing.len() * 2 > font_runs.len() {
            return self.layout_whole_line(text, font_size, font_runs, true);
        }
        for ix in missing {
            let run_start = font_runs[..ix].iter().map(|run| run.len).sum::<usize>();
            let run = font_runs[ix];
            self.shape_run(
                &text[run_start..run_start + run.len],
                run_font_size(font_size, ix),
                run,
            );
        }

        let mut max_ascent = 0.0f32;
        let mut max_descent = 0.0f32;
        let mut layouts = SmallVec::<[(usize, &RunLayout); 16]>::with_capacity(font_runs.len());
        let mut run_start = 0;
        for (ix, run) in font_runs.iter().enumerate() {
            let font_metrics = self.fonts[run.font_id.0].metrics();
            let font_scale = f32::from(font_size) / font_metrics.units_per_em as f32;
            max_ascent = max_ascent.max(font_metrics.ascent * font_scale);
            max_descent = max_descent.max(-font_metrics.descent * font_scale);

            let run_text = &text[run_start..run_start + run.len];
            set_run_layout_key(
                &mut self.run_layout_key,
                run.font_id,
                run_font_size(font_size, ix),
                run_text,
            );
            let Some(layout) = self.run_layouts.get(self.run_layout_key.as_slice()) else {
                drop(layouts);
                return self.layout_whole_line(text, font_size, font_runs, false);
            };
            layouts.push((run_start, layout));
            run_start += run.len;
        }

        let glyph_runs = || {
            layouts.iter().flat_map(|&(run_start, layout)| {
                layout
                    .glyph_runs
                    .iter()
                    .map(move |glyph_run| (run_start, glyph_run))
            })
        };
        // Adjacent CoreText runs in the same font make one shaped run.
        let mut run_lens = SmallVec::<[(FontId, usize); 4]>::new();
        for (_, glyph_run) in glyph_runs() {
            match run_lens.last_mut() {
                Some((font_id, len)) if *font_id == glyph_run.font_id => {
                    *len += glyph_run.glyphs.len()
                }
                _ => run_lens.push((glyph_run.font_id, glyph_run.glyphs.len())),
            }
        }
        let mut runs = run_lens
            .iter()
            .map(|&(font_id, len)| ShapedRun {
                font_id,
                glyphs: ShapedGlyphs::with_capacity(len),
            })
            .collect::<Vec<_>>();
        let mut run_ix = 0;
        let mut x = 0.0f64;
        let mut width = 0.0f64;
        for (run_start, glyph_run) in glyph_runs() {
            if runs[run_ix].font_id != glyph_run.font_id {
                run_ix += 1;
            }
            let glyphs = &mut runs[run_ix].glyphs;
            for glyph in &glyph_run.glyphs {
                glyphs.push(ShapedGlyph {
                    id: glyph.id,
                    position: point(px(x as f32), px(glyph.y)),
                    index: run_start + glyph.index as usize,
                    is_emoji: glyph_run.is_emoji,
                });
                x += glyph.advance;
            }
            width += glyph_run.width;
        }
        LineLayout {
            runs,
            font_size,
            width: width.into(),
            ascent: max_ascent.into(),
            descent: max_descent.into(),
            len: text.len(),
        }
    }

    /// Shapes one font run on its own, as `layout_whole_line` sets it, and caches its layout.
    fn shape_run(&mut self, text: &str, font_size: Pixels, run: FontRun) {
        let mut string = CFMutableAttributedString::new();
        string.replace_str(&CFString::new(text), CFRange::init(0, 0));
        // SAFETY: the range covers the string, and a `CTFont` is the value type the font
        // attribute takes.
        unsafe {
            string.set_attribute(
                CFRange::init(0, string.char_len()),
                kCTFontAttributeName,
                &self.sized_font(run.font_id, font_size),
            );
        }
        let line = CTLine::new_with_attributed_string(string.as_concrete_TypeRef());
        let glyph_runs = line
            .glyph_runs()
            .iter()
            .map(|glyph_run| (self.font_id_for_run(&glyph_run), glyph_run.clone()))
            .collect::<SmallVec<[_; 2]>>();
        self.cache_run_layouts(text, font_size, &[run], &glyph_runs);
    }

    fn font_id_for_run(&mut self, run: &CTRun) -> FontId {
        let attributes = run.attributes().unwrap();
        // SAFETY: CoreText sets the font attribute of every run to a `CTFont`.
        let font = unsafe {
            attributes
                .get(kCTFontAttributeName)
                .downcast::<CTFont>()
                .unwrap()
        };
        self.id_for_native_font(font)
    }

    /// Caches the layout of each font run of a line accepted by `run_layouts_compose` from the
    /// CoreText runs of the line, which never span two font runs.
    fn cache_run_layouts(
        &mut self,
        text: &str,
        font_size: Pixels,
        font_runs: &[FontRun],
        glyph_runs: &[(FontId, CTRun)],
    ) {
        let mut run_starts = SmallVec::<[usize; 16]>::with_capacity(font_runs.len() + 1);
        run_starts.push(0);
        for run in font_runs {
            run_starts.push(run_starts.last().unwrap() + run.len);
        }
        let mut layouts = font_runs
            .iter()
            .map(|_| RunLayout::default())
            .collect::<SmallVec<[RunLayout; 8]>>();
        for (font_id, glyph_run) in glyph_runs {
            // ASCII text has equal UTF-16 and UTF-8 indices.
            let indices = glyph_run.string_indices();
            let Some(&first_index) = indices.first() else {
                return;
            };
            let run_ix = run_starts.partition_point(|&start| start as isize <= first_index) - 1;
            if run_ix >= font_runs.len() {
                return;
            }
            let (start, end) = (run_starts[run_ix], run_starts[run_ix + 1]);
            if indices
                .iter()
                .any(|&ix| ix < start as isize || ix >= end as isize)
            {
                return;
            }
            let advances = &mut self.run_advances;
            advances.clear();
            advances.resize(indices.len(), CGSize::new(0., 0.));
            // SAFETY: `advances` has room for every glyph of the run, which a range of
            // length zero asks for.
            unsafe {
                CTRunGetAdvances(
                    glyph_run.as_concrete_TypeRef(),
                    CFRange::init(0, 0),
                    advances.as_mut_ptr(),
                );
            }
            let glyphs = glyph_run
                .glyphs()
                .iter()
                .zip(glyph_run.positions().iter())
                .zip(indices.iter())
                .zip(advances.iter())
                .map(|(((&id, position), &index), advance)| RunGlyph {
                    advance: advance.width,
                    id: GlyphId(id as u32),
                    index: (index as usize - start) as u32,
                    y: position.y as f32,
                })
                .collect();
            layouts[run_ix].glyph_runs.push(GlyphRunLayout {
                font_id: *font_id,
                is_emoji: self.is_emoji(*font_id),
                width: glyph_run.get_typographic_bounds().width,
                glyphs,
            });
        }
        for (ix, (run, layout)) in font_runs.iter().zip(layouts).enumerate() {
            set_run_layout_key(
                &mut self.run_layout_key,
                run.font_id,
                run_font_size(font_size, ix),
                &text[run_starts[ix]..run_starts[ix + 1]],
            );
            if !self
                .run_layouts
                .contains_key(self.run_layout_key.as_slice())
            {
                let bytes = layout.heap_size(self.run_layout_key.len());
                if self.run_layouts.len() >= MAX_RUN_LAYOUTS
                    || self.run_layout_bytes + bytes > MAX_RUN_LAYOUT_BYTES
                {
                    self.run_layouts.clear();
                    self.run_layout_bytes = 0;
                }
                self.run_layout_bytes += bytes;
                self.run_layouts
                    .insert(self.run_layout_key.as_slice().into(), layout);
            }
        }
    }

    fn layout_whole_line(
        &mut self,
        text: &str,
        font_size: Pixels,
        font_runs: &[FontRun],
        cache_runs: bool,
    ) -> LineLayout {
        // Construct the attributed string, converting UTF8 ranges to UTF16 ranges.
        let mut string = CFMutableAttributedString::new();
        let mut max_ascent = 0.0f32;
        let mut max_descent = 0.0f32;

        {
            let mut text = text;
            // CoreText merges adjacent runs that end up in equal fonts, including runs of
            // different fonts that fall back to the same one, so every other run that inserts
            // text is set a hair larger to keep ligatures from forming across them. The first
            // run keeps its exact size: SF tracks by its exact point size, and a nudged size
            // draws wider or narrower than AppKit sets the same text.
            let mut break_ligature = false;
            for run in font_runs {
                let text_run;
                (text_run, text) = text.split_at(run.len);

                let utf16_start = string.char_len(); // insert at end of string
                // note: replace_str may silently ignore codepoints it dislikes (e.g., BOM at start of string)
                string.replace_str(&CFString::new(text_run), CFRange::init(utf16_start, 0));
                let utf16_end = string.char_len();

                let length = utf16_end - utf16_start;
                let cf_range = CFRange::init(utf16_start, length);
                let font = &self.fonts[run.font_id.0];

                let font_metrics = font.metrics();
                let font_scale = f32::from(font_size) / font_metrics.units_per_em as f32;
                max_ascent = max_ascent.max(font_metrics.ascent * font_scale);
                max_descent = max_descent.max(-font_metrics.descent * font_scale);

                let font_size = if break_ligature {
                    px(f32::from(font_size).next_up())
                } else {
                    font_size
                };
                unsafe {
                    string.set_attribute(
                        cf_range,
                        kCTFontAttributeName,
                        &self.sized_font(run.font_id, font_size),
                    );
                }
                if length > 0 {
                    break_ligature = !break_ligature;
                }
            }
        }
        if let Some(first_run) = font_runs.first() {
            let paragraph_style = self
                .tab_paragraph_styles
                .entry((first_run.font_id, font_size))
                .or_insert_with(|| {
                    let mut space = CFMutableAttributedString::new();
                    space.replace_str(&CFString::new(" "), CFRange::init(0, 0));
                    let font = &self.fonts[first_run.font_id.0];
                    unsafe {
                        space.set_attribute(
                            CFRange::init(0, 1),
                            kCTFontAttributeName,
                            &font.native_font().clone_with_font_size(font_size.into()),
                        );
                    }
                    let space = CTLine::new_with_attributed_string(space.as_concrete_TypeRef());
                    let interval = 4.0 * space.get_typographic_bounds().width;
                    let tab_stops = CFArray::<CFType>::from_CFTypes(&[]);
                    let tab_stops = tab_stops.as_concrete_TypeRef();
                    let settings = [
                        CTParagraphStyleSetting {
                            spec: CTParagraphStyleSpecifier::TabStops,
                            valueSize: std::mem::size_of_val(&tab_stops),
                            value: NonNull::from(&tab_stops).cast(),
                        },
                        CTParagraphStyleSetting {
                            spec: CTParagraphStyleSpecifier::DefaultTabInterval,
                            valueSize: std::mem::size_of_val(&interval),
                            value: NonNull::from(&interval).cast(),
                        },
                    ];
                    let paragraph_style =
                        unsafe { CTParagraphStyle::new(settings.as_ptr(), settings.len()) };
                    TabParagraphStyle(unsafe {
                        CFType::wrap_under_get_rule(
                            (&*paragraph_style as *const CTParagraphStyle).cast(),
                        )
                    })
                });
            unsafe {
                string.set_attribute(
                    CFRange::init(0, string.char_len()),
                    kCTParagraphStyleAttributeName,
                    &paragraph_style.0,
                );
            }
        }
        // Retrieve the glyphs from the shaped line, converting UTF16 offsets to UTF8 offsets.
        let line = CTLine::new_with_attributed_string(string.as_concrete_TypeRef());
        let glyph_runs = line.glyph_runs();
        let mut runs = <Vec<ShapedRun>>::with_capacity(glyph_runs.len() as usize);
        let mut ix_converter = StringIndexConverter::new(text);
        let mut cached_runs = SmallVec::<[(FontId, CTRun); 8]>::new();
        for run in glyph_runs.into_iter() {
            let font_id = self.font_id_for_run(&run);
            if cache_runs {
                cached_runs.push((font_id, run.clone()));
            }

            let glyphs = match runs.last_mut() {
                Some(run) if run.font_id == font_id => &mut run.glyphs,
                _ => {
                    runs.push(ShapedRun {
                        font_id,
                        glyphs: ShapedGlyphs::with_capacity(
                            run.glyph_count().try_into().unwrap_or(0),
                        ),
                    });
                    &mut runs.last_mut().unwrap().glyphs
                }
            };
            for ((&glyph_id, position), &glyph_utf16_ix) in run
                .glyphs()
                .iter()
                .zip(run.positions().iter())
                .zip(run.string_indices().iter())
            {
                let glyph_utf16_ix = usize::try_from(glyph_utf16_ix).unwrap();
                if ix_converter.utf16_ix > glyph_utf16_ix {
                    // We cannot reuse current index converter, as it can only seek forward. Restart the search.
                    ix_converter = StringIndexConverter::new(text);
                }
                ix_converter.advance_to_utf16_ix(glyph_utf16_ix);
                glyphs.push(ShapedGlyph {
                    id: GlyphId(glyph_id as u32),
                    position: point(position.x as f32, position.y as f32).map(px),
                    index: ix_converter.utf8_ix,
                    is_emoji: self.is_emoji(font_id),
                });
            }
        }
        if cache_runs {
            self.cache_run_layouts(text, font_size, font_runs, &cached_runs);
        }
        let typographic_bounds = line.get_typographic_bounds();
        LineLayout {
            runs,
            font_size,
            width: typographic_bounds.width.into(),
            ascent: max_ascent.into(),
            descent: max_descent.into(),
            len: text.len(),
        }
    }
}

/// Whether the layout of the line is the layouts of its font runs laid end to end. Tabs
/// advance to stops measured from the start of the line, and bidi reordering, script
/// itemization and characters that CoreText drops span runs, so only printable ASCII qualifies.
fn run_layouts_compose(text: &str, font_runs: &[FontRun]) -> bool {
    text.len() <= MAX_RUN_LAYOUT_LINE_LEN
        && !font_runs.is_empty()
        && font_runs.iter().all(|run| run.len > 0)
        && text.bytes().all(|byte| matches!(byte, b' '..=b'~'))
}

/// The size `layout_whole_line` sets a run at when no run of the line is empty.
fn run_font_size(font_size: Pixels, run_ix: usize) -> Pixels {
    if run_ix % 2 == 1 {
        px(f32::from(font_size).next_up())
    } else {
        font_size
    }
}

fn set_run_layout_key(key: &mut Vec<u8>, font_id: FontId, font_size: Pixels, text: &str) {
    key.clear();
    key.extend_from_slice(&(font_id.0 as u64).to_le_bytes());
    key.extend_from_slice(&f32::from(font_size).to_bits().to_le_bytes());
    key.extend_from_slice(text.as_bytes());
}

#[derive(Debug, Clone)]
struct StringIndexConverter<'a> {
    text: &'a str,
    /// Index in UTF-8 bytes
    utf8_ix: usize,
    /// Index in UTF-16 code units
    utf16_ix: usize,
}

impl<'a> StringIndexConverter<'a> {
    fn new(text: &'a str) -> Self {
        Self {
            text,
            utf8_ix: 0,
            utf16_ix: 0,
        }
    }

    fn advance_to_utf16_ix(&mut self, utf16_target: usize) {
        for (ix, c) in self.text[self.utf8_ix..].char_indices() {
            if self.utf16_ix >= utf16_target {
                self.utf8_ix += ix;
                return;
            }
            self.utf16_ix += c.len_utf16();
        }
        self.utf8_ix = self.text.len();
    }
}

fn has_color_glyphs(font: &FontKitFont) -> bool {
    const fn tag(bytes: &[u8; 4]) -> u32 {
        u32::from_be_bytes(*bytes)
    }

    let font = font.native_font();
    font.get_font_table(tag(b"COLR")).is_some()
        || font.get_font_table(tag(b"CBDT")).is_some()
        || font.get_font_table(tag(b"sbix")).is_some()
}

fn font_kit_metrics_to_metrics(metrics: Metrics) -> FontMetrics {
    FontMetrics {
        units_per_em: metrics.units_per_em,
        ascent: metrics.ascent,
        descent: metrics.descent,
        line_gap: metrics.line_gap,
        underline_position: metrics.underline_position,
        underline_thickness: metrics.underline_thickness,
        cap_height: metrics.cap_height,
        x_height: metrics.x_height,
        bounding_box: bounds_from_rect(metrics.bounding_box),
    }
}

fn bounds_from_rect(rect: RectF) -> Bounds<f32> {
    Bounds {
        origin: point(rect.origin_x(), rect.origin_y()),
        size: size(rect.width(), rect.height()),
    }
}

fn bounds_from_rect_i(rect: RectI) -> Bounds<DevicePixels> {
    Bounds {
        origin: point(DevicePixels(rect.origin_x()), DevicePixels(rect.origin_y())),
        size: size(DevicePixels(rect.width()), DevicePixels(rect.height())),
    }
}

// impl From<Vector2I> for Size<DevicePixels> {
//     fn from(value: Vector2I) -> Self {
//         size(value.x().into(), value.y().into())
//     }
// }

// impl From<RectI> for Bounds<i32> {
//     fn from(rect: RectI) -> Self {
//         Bounds {
//             origin: point(rect.origin_x(), rect.origin_y()),
//             size: size(rect.width(), rect.height()),
//         }
//     }
// }

// impl From<Point<u32>> for Vector2I {
//     fn from(size: Point<u32>) -> Self {
//         Vector2I::new(size.x as i32, size.y as i32)
//     }
// }

fn size_from_vector2f(vec: Vector2F) -> Size<f32> {
    size(vec.x(), vec.y())
}

fn fontkit_weight(value: FontWeight) -> FontkitWeight {
    FontkitWeight(value.0)
}

fn fontkit_style(style: FontStyle) -> FontkitStyle {
    match style {
        FontStyle::Normal => FontkitStyle::Normal,
        FontStyle::Italic => FontkitStyle::Italic,
        FontStyle::Oblique => FontkitStyle::Oblique,
    }
}

// Some fonts may have no attributes despite `core_text` requiring them (and panicking).
// This is the same version as `core_text` has without `expect` calls.
mod lenient_font_attributes {
    use core_foundation::{
        base::{CFRetain, CFType, TCFType},
        string::{CFString, CFStringRef},
    };
    use core_text::font_descriptor::{
        CTFontDescriptor, CTFontDescriptorCopyAttribute, kCTFontFamilyNameAttribute,
    };

    pub fn family_name(descriptor: &CTFontDescriptor) -> Option<String> {
        unsafe { get_string_attribute(descriptor, kCTFontFamilyNameAttribute) }
    }

    fn get_string_attribute(
        descriptor: &CTFontDescriptor,
        attribute: CFStringRef,
    ) -> Option<String> {
        unsafe {
            let value = CTFontDescriptorCopyAttribute(descriptor.as_concrete_TypeRef(), attribute);
            if value.is_null() {
                return None;
            }

            let value = CFType::wrap_under_create_rule(value);
            assert!(value.instance_of::<CFString>());
            let s = wrap_under_get_rule(value.as_CFTypeRef() as CFStringRef);
            Some(s.to_string())
        }
    }

    unsafe fn wrap_under_get_rule(reference: CFStringRef) -> CFString {
        unsafe {
            assert!(!reference.is_null(), "Attempted to create a NULL object.");
            let reference = CFRetain(reference as *const ::std::os::raw::c_void) as CFStringRef;
            TCFType::wrap_under_create_rule(reference)
        }
    }
}

#[cfg(test)]
mod tests {
    use super::{
        MAX_RUN_LAYOUT_BYTES, MAX_RUN_LAYOUT_LINE_LEN, MAX_RUN_LAYOUTS, MAX_SIZED_FONTS,
        run_font_size, run_layouts_compose, set_run_layout_key,
    };
    use crate::AppleTextSystem;
    use core_foundation::base::TCFType;
    use gpui::{
        FontFallbacks, FontFeatures, FontId, FontRun, GlyphId, LineLayout, Pixels,
        PlatformTextSystem, font, px,
    };
    use std::sync::Arc;

    #[test]
    fn color_glyph_support_is_detected_from_tables() {
        let fonts = AppleTextSystem::new();
        fonts
            .add_fonts(vec![
                std::borrow::Cow::Borrowed(include_bytes!(
                    "../../../assets/fonts/lilex/Lilex-Regular.ttf"
                )),
                std::borrow::Cow::Borrowed(include_bytes!(
                    "../../gpui/test_fonts/GpuiTestColor.ttf"
                )),
            ])
            .unwrap();

        let monochrome_id = fonts.font_id(&font("Lilex")).unwrap();
        let color_id = fonts.font_id(&font("GpuiTestColor")).unwrap();
        let state = fonts.0.read();
        assert!(!state.is_emoji(monochrome_id));
        assert!(state.is_emoji(color_id));
    }

    #[test]
    fn test_reload_family_with_features_and_fallbacks() {
        let fonts = AppleTextSystem::new();
        let mut font = font("Helvetica");
        let original_id = fonts.font_id(&font).unwrap();
        font.features = FontFeatures::disable_ligatures();
        font.fallbacks = Some(FontFallbacks(Arc::new(vec!["Times".into()])));
        let configured_id = fonts.font_id(&font).unwrap();
        assert_ne!(original_id, configured_id);
        assert_eq!(fonts.font_id(&font).unwrap(), configured_id);
        assert!(fonts.glyph_for_char(configured_id, 'm').is_some());
        let layout = fonts.layout_line(
            "office",
            px(16.),
            &[FontRun {
                font_id: configured_id,
                len: 6,
            }],
        );
        assert_eq!(layout.len, 6);
        assert!(!layout.runs.is_empty());
    }

    #[test]
    fn test_layout_line_sets_a_lone_run_at_its_exact_size() {
        use core_foundation::attributed_string::CFMutableAttributedString;
        use core_foundation::base::{CFRange, TCFType};
        use core_foundation::string::CFString;
        use core_text::line::CTLine;
        use core_text::string_attributes::kCTFontAttributeName;

        let fonts = AppleTextSystem::new();
        let font_id = fonts.font_id(&font(".SystemUIFont")).unwrap();
        let text = "Hamburgefonstiv 0123 Wafer";
        let bom = "\u{feff}";
        let with_bom = format!("{bom}{text}");
        for size in [11., 17., 22.] {
            let exact = fonts.0.read().fonts[font_id.0]
                .native_font()
                .clone_with_font_size(size as f64);
            let mut string = CFMutableAttributedString::new();
            string.replace_str(&CFString::new(text), CFRange::init(0, 0));
            let range = CFRange::init(0, string.char_len());
            unsafe { string.set_attribute(range, kCTFontAttributeName, &exact) };
            let line = CTLine::new_with_attributed_string(string.as_concrete_TypeRef());
            let width = line.get_typographic_bounds().width as f32;

            let layout = fonts.layout_line(
                text,
                px(size),
                &[FontRun {
                    font_id,
                    len: text.len(),
                }],
            );
            assert_eq!(f32::from(layout.width), width, "{size} px");

            // replace_str drops a leading BOM, so its run must not count as the previous run.
            let layout = fonts.layout_line(
                &with_bom,
                px(size),
                &[
                    FontRun {
                        font_id,
                        len: bom.len(),
                    },
                    FontRun {
                        font_id,
                        len: text.len(),
                    },
                ],
            );
            assert_eq!(f32::from(layout.width), width, "{size} px after a BOM run");
        }
    }

    #[test]
    fn test_tab_paragraph_styles_are_cached_by_font_and_size() {
        let fonts = AppleTextSystem::new();
        let font_ids = [
            fonts.font_id(&font("Helvetica")).unwrap(),
            fonts.font_id(&font("Times")).unwrap(),
        ];
        let mut entry_count = 0;
        for font_id in font_ids {
            for font_size in [px(12.), px(24.)] {
                fonts.layout_line("abc", font_size, &[FontRun { font_id, len: 3 }]);
                entry_count += 1;
                let style = {
                    let state = fonts.0.read();
                    assert_eq!(state.tab_paragraph_styles.len(), entry_count);
                    state
                        .tab_paragraph_styles
                        .get(&(font_id, font_size))
                        .map(|style| style.0.as_CFTypeRef())
                };
                assert!(style.is_some());
                for text in ["def", "\t", "a\tb"] {
                    fonts.layout_line(
                        text,
                        font_size,
                        &[FontRun {
                            font_id,
                            len: text.len(),
                        }],
                    );
                    let state = fonts.0.read();
                    assert_eq!(state.tab_paragraph_styles.len(), entry_count);
                    assert_eq!(
                        state
                            .tab_paragraph_styles
                            .get(&(font_id, font_size))
                            .map(|style| style.0.as_CFTypeRef()),
                        style
                    );
                }
            }
        }
    }

    #[test]
    fn test_layout_line_tabs_use_four_space_intervals_at_font_size() {
        let fonts = AppleTextSystem::new();
        let font_id = fonts.font_id(&font("Helvetica")).unwrap();
        for size in [12., 24.] {
            let space = fonts.layout_line(" ", px(size), &[FontRun { font_id, len: 1 }]);
            let interval = 4. * f32::from(space.width);
            let position_after_tabs = |text: &str| {
                let layout = fonts.layout_line(
                    text,
                    px(size),
                    &[FontRun {
                        font_id,
                        len: text.len(),
                    }],
                );
                let marker_index = text.find('X').unwrap();
                let marker = layout
                    .runs
                    .iter()
                    .flat_map(|run| &run.glyphs)
                    .find(|glyph| glyph.index == marker_index)
                    .unwrap();
                f32::from(marker.position.x)
            };
            assert!((position_after_tabs("\tX") - interval).abs() < 0.01);
            assert!((position_after_tabs("\t\tX") - 2. * interval).abs() < 0.01);
            assert!((position_after_tabs(" \tX") - interval).abs() < 0.01);

            let trailing = fonts.layout_line("\t\t", px(size), &[FontRun { font_id, len: 2 }]);
            assert!((f32::from(trailing.width) - 2. * interval).abs() < 0.01);
        }
    }

    #[test]
    fn test_layout_line_tabs_use_initial_font_across_runs() {
        let fonts = AppleTextSystem::new();
        let first = fonts.font_id(&font("Helvetica")).unwrap();
        let second = fonts.font_id(&font("Times")).unwrap();
        let size = px(18.);
        let first_space = fonts.layout_line(
            " ",
            size,
            &[FontRun {
                font_id: first,
                len: 1,
            }],
        );
        let second_space = fonts.layout_line(
            " ",
            size,
            &[FontRun {
                font_id: second,
                len: 1,
            }],
        );
        assert!((f32::from(first_space.width) - f32::from(second_space.width)).abs() > 0.01);

        let text = " \t\tX";
        let layout = fonts.layout_line(
            text,
            size,
            &[
                FontRun {
                    font_id: first,
                    len: 1,
                },
                FontRun {
                    font_id: second,
                    len: text.len() - 1,
                },
            ],
        );
        let marker = layout
            .runs
            .iter()
            .flat_map(|run| &run.glyphs)
            .find(|glyph| glyph.index == text.find('X').unwrap())
            .unwrap();
        assert!((f32::from(marker.position.x) - 8. * f32::from(first_space.width)).abs() < 0.01);
    }

    #[test]
    fn test_layout_line_breaks_ligatures_between_runs() {
        let fonts = AppleTextSystem::new();
        fonts
            .add_fonts(vec![
                include_bytes!("../../../assets/fonts/lilex/Lilex-Regular.ttf")
                    .as_slice()
                    .into(),
            ])
            .unwrap();
        let glyphs = |text: &str, runs: &[(FontId, usize)]| -> Vec<GlyphId> {
            let runs = runs
                .iter()
                .map(|&(font_id, len)| FontRun { font_id, len })
                .collect::<Vec<_>>();
            fonts
                .layout_line(text, px(16.), &runs)
                .runs
                .iter()
                .flat_map(|run| run.glyphs.iter().map(|glyph| glyph.id))
                .collect()
        };

        let lilex = fonts.font_id(&font("Lilex")).unwrap();
        let gt = glyphs(">", &[(lilex, 1)])[0];
        assert_ne!(glyphs(">>>", &[(lilex, 3)]), vec![gt; 3], ">>> as one run");
        assert_eq!(
            glyphs(">>>", &[(lilex, 1), (lilex, 1), (lilex, 1)]),
            vec![gt; 3]
        );
        let mut split = glyphs(">>", &[(lilex, 2)]);
        split.push(gt);
        assert_eq!(glyphs(">>>", &[(lilex, 2), (lilex, 1)]), split);
        let mut split = vec![gt];
        split.extend(glyphs(">>", &[(lilex, 2)]));
        assert_eq!(glyphs(">>>", &[(lilex, 1), (lilex, 2)]), split);

        // Distinct font ids that resolve to the same font.
        let zed_mono = fonts.font_id(&font(".ZedMono")).unwrap();
        let mut no_fallbacks = font("Lilex");
        no_fallbacks.fallbacks = Some(FontFallbacks(Arc::new(Vec::new())));
        let no_fallbacks = fonts.font_id(&no_fallbacks).unwrap();
        for other in [zed_mono, no_fallbacks] {
            assert_ne!(lilex, other);
            assert_eq!(
                glyphs(">>>", &[(lilex, 1), (other, 1), (lilex, 1)]),
                vec![gt; 3]
            );
        }

        // Empty runs between two runs of one font.
        let times = fonts.font_id(&font("Times")).unwrap();
        let helvetica = fonts.font_id(&font("Helvetica")).unwrap();
        let system = fonts.font_id(&font(".SystemUIFont")).unwrap();
        let mut split = glyphs("f", &[(times, 1)]);
        split.extend(glyphs("i", &[(times, 1)]));
        assert_ne!(glyphs("fi", &[(times, 2)]), split, "fi as one run");
        assert_eq!(
            glyphs("fi", &[(times, 1), (helvetica, 0), (system, 0), (times, 1)]),
            split
        );

        // Runs of different fonts that both fall back to Geeza Pro for Arabic.
        assert_eq!(glyphs("لا", &[(helvetica, 4)]).len(), 1, "لا as one run");
        assert_eq!(glyphs("لا", &[(helvetica, 2), (times, 2)]).len(), 2);
    }

    #[test]
    fn test_layout_line_reuses_sized_fonts() {
        let fonts = AppleTextSystem::new();
        let font_id = fonts.font_id(&font("Helvetica")).unwrap();
        let runs = [FontRun { font_id, len: 2 }, FontRun { font_id, len: 3 }];
        fonts.layout_line("fi fl", px(16.), &runs);
        let first = fonts.0.read().sized_fonts.clone();
        fonts.layout_line("fi fl", px(16.), &runs);
        let second = fonts.0.read().sized_fonts.clone();

        // The exact size and its `next_up()` neighbour for the second run.
        assert_eq!(first.len(), 2);
        for (key, font) in &first {
            // `CTFont`'s `==` is `CFEqual`, which holds for a rebuilt copy too.
            assert_eq!(
                font.as_concrete_TypeRef(),
                second[key].as_concrete_TypeRef()
            );
        }
    }

    #[test]
    fn test_layout_line_bounds_its_sized_fonts() {
        let fonts = AppleTextSystem::new();
        let font_id = fonts.font_id(&font("Helvetica")).unwrap();
        for step in 0..MAX_SIZED_FONTS + 10 {
            let size = px(10. + step as f32 / 64.);
            fonts.layout_line("a", size, &[FontRun { font_id, len: 1 }]);
        }
        assert!(fonts.0.read().sized_fonts.len() <= MAX_SIZED_FONTS);
    }

    #[test]
    fn test_layout_line_bom_char() {
        let fonts = AppleTextSystem::new();
        let font_id = fonts.font_id(&font("Helvetica")).unwrap();
        let line = "\u{feff}";
        let mut style = FontRun {
            font_id,
            len: line.len(),
        };

        let layout = fonts.layout_line(line, px(16.), &[style]);
        assert_eq!(layout.len, line.len());
        assert!(layout.runs.is_empty());

        let line = "a\u{feff}b";
        style.len = line.len();
        let layout = fonts.layout_line(line, px(16.), &[style]);
        assert_eq!(layout.len, line.len());
        assert_eq!(layout.runs.len(), 1);
        assert_eq!(layout.runs[0].glyphs.len(), 2);
        assert_eq!(layout.runs[0].glyphs[0].id, GlyphId(68u32)); // a
        // There's no glyph for \u{feff}
        assert_eq!(layout.runs[0].glyphs[1].id, GlyphId(69u32)); // b

        let line = "\u{feff}ab";
        let font_runs = &[
            FontRun {
                len: "\u{feff}".len(),
                font_id,
            },
            FontRun {
                len: "ab".len(),
                font_id,
            },
        ];
        let layout = fonts.layout_line(line, px(16.), font_runs);
        assert_eq!(layout.len, line.len());
        assert_eq!(layout.runs.len(), 1);
        assert_eq!(layout.runs[0].glyphs.len(), 2);
        // There's no glyph for \u{feff}
        assert_eq!(layout.runs[0].glyphs[0].id, GlyphId(68u32)); // a
        assert_eq!(layout.runs[0].glyphs[1].id, GlyphId(69u32)); // b
    }

    #[test]
    fn test_layout_line_zwnj_insertion() {
        let fonts = AppleTextSystem::new();
        let font_id = fonts.font_id(&font("Helvetica")).unwrap();

        let text = "hello world";
        let font_runs = &[
            FontRun { font_id, len: 5 }, // "hello"
            FontRun { font_id, len: 6 }, // " world"
        ];

        let layout = fonts.layout_line(text, px(16.), font_runs);
        assert_eq!(layout.len, text.len());

        for run in &layout.runs {
            for glyph in &run.glyphs {
                assert!(
                    glyph.index < text.len(),
                    "Glyph index {} is out of bounds for text length {}",
                    glyph.index,
                    text.len()
                );
            }
        }

        // Test with different font runs - should not insert ZWNJ
        let font_id2 = fonts.font_id(&font("Times")).unwrap_or(font_id);
        let font_runs_different = &[
            FontRun { font_id, len: 5 }, // "hello"
            // " world"
            FontRun {
                font_id: font_id2,
                len: 6,
            },
        ];

        let layout2 = fonts.layout_line(text, px(16.), font_runs_different);
        assert_eq!(layout2.len, text.len());

        for run in &layout2.runs {
            for glyph in &run.glyphs {
                assert!(
                    glyph.index < text.len(),
                    "Glyph index {} is out of bounds for text length {}",
                    glyph.index,
                    text.len()
                );
            }
        }
    }

    fn assert_layouts_equal(cached: &LineLayout, whole: &LineLayout, context: &dyn Fn() -> String) {
        let glyphs = |layout: &LineLayout| {
            layout
                .runs
                .iter()
                .map(|run| {
                    (
                        run.font_id,
                        run.glyphs
                            .iter()
                            .map(|glyph| {
                                (
                                    glyph.id,
                                    f32::from(glyph.position.x).to_bits(),
                                    f32::from(glyph.position.y).to_bits(),
                                    glyph.index,
                                    glyph.is_emoji,
                                )
                            })
                            .collect::<Vec<_>>(),
                    )
                })
                .collect::<Vec<_>>()
        };
        let metrics = |layout: &LineLayout| {
            (
                f32::from(layout.font_size).to_bits(),
                f32::from(layout.width).to_bits(),
                f32::from(layout.ascent).to_bits(),
                f32::from(layout.descent).to_bits(),
                layout.len,
            )
        };
        assert_eq!(glyphs(cached), glyphs(whole), "{}", context());
        assert_eq!(metrics(cached), metrics(whole), "{}", context());
    }

    struct XorShift(u64);

    impl XorShift {
        fn below(&mut self, n: usize) -> usize {
            self.0 ^= self.0 << 13;
            self.0 ^= self.0 >> 7;
            self.0 ^= self.0 << 17;
            (self.0 % n as u64) as usize
        }
    }

    #[test]
    fn test_layout_line_from_cached_runs_matches_whole_line() {
        let fonts = AppleTextSystem::new();
        fonts
            .add_fonts(vec![
                include_bytes!("../../../assets/fonts/lilex/Lilex-Regular.ttf")
                    .as_slice()
                    .into(),
                include_bytes!("../../../assets/fonts/ibm-plex-sans/IBMPlexSans-Regular.ttf")
                    .as_slice()
                    .into(),
            ])
            .unwrap();
        let font_ids = [
            "Lilex",
            "IBM Plex Sans",
            "Menlo",
            "Helvetica",
            ".SystemUIFont",
        ]
        .map(|name| fonts.font_id(&font(name)).unwrap());
        let code = [
            "let", "fn", "pub", "self", "(", ")", "{", "}", "[", "]", "<", ">", "->", "=>", "==",
            "!=", "===", "::", ".", ",", ";", ":", "&&", "||", "<=", ">=", "|>", "<|", ">>=", "//",
            "/*", "*/", "!", "?", "#[", "0x1F", "1_000", "0.5", "\"str\"", "'c'", "x", "foo_bar",
            "FooBar", "www", "<!--", "...", "..=", "++", "--", "**", "~", "@", "$", "%", "^", "`",
            "\\", " ", "  ", "    ",
        ];
        let prose = [
            "The",
            "quick",
            "brown",
            "fox",
            "jumps",
            "over",
            "lazy",
            "dog",
            "office",
            "affinity",
            "AV",
            "To",
            "Wa",
            "Yo",
            "fi",
            "fl",
            "ffi",
            "e.g.",
            "(see",
            "below),",
            "\"quoted\"",
            "it's",
            " ",
            " ",
            " ",
            " ",
            ", ",
            ". ",
        ];
        let others = [
            "\t",
            "a\tb",
            "😀",
            "e\u{301}",
            "漢字",
            "مرحبا",
            "\u{feff}",
            "\u{200d}",
            "é",
            "\u{7f}",
        ];
        let sizes = [11., 12., 13.5, 14., 15.3, 16., 17.25];

        // Counts lines with no runs, some runs and all runs cached, and lines laid out whole.
        let counts = std::cell::Cell::new([0usize; 4]);
        let check = |text: &str, runs: &[FontRun], font_size: Pixels, line_ix: usize| {
            let mut state = fonts.0.write();
            let mut tally = counts.get();
            if run_layouts_compose(text, runs) {
                let mut run_start = 0;
                let mut key = Vec::new();
                let cached = runs
                    .iter()
                    .enumerate()
                    .filter(|&(ix, run)| {
                        let run_text = &text[run_start..run_start + run.len];
                        run_start += run.len;
                        let size = run_font_size(font_size, ix);
                        set_run_layout_key(&mut key, run.font_id, size, run_text);
                        state.run_layouts.contains_key(key.as_slice())
                    })
                    .count();
                tally[match cached {
                    0 => 0,
                    n if n < runs.len() => 1,
                    _ => 2,
                }] += 1;
            } else {
                tally[3] += 1;
            }
            counts.set(tally);
            let cached = state.layout_line(text, font_size, runs);
            let whole = state.layout_whole_line(text, font_size, runs, false);
            assert_layouts_equal(&cached, &whole, &|| {
                format!("line {line_ix}: {text:?} at {font_size:?} in runs {runs:?}")
            });
        };

        let mut rng = XorShift(0x2545_f491_4f6c_dd1d);
        let mut lines = Vec::new();
        for line_ix in 0..2000 {
            let vocabulary: &[&str] = if rng.below(2) == 0 { &code } else { &prose };
            let mut tokens = (0..1 + rng.below(16))
                .map(|_| vocabulary[rng.below(vocabulary.len())])
                .collect::<Vec<_>>();
            if rng.below(10) == 0 {
                let at = rng.below(tokens.len() + 1);
                tokens.insert(at, others[rng.below(others.len())]);
            }
            let text = tokens.concat();

            // Split at token boundaries, or anywhere between characters.
            let mut boundaries = if rng.below(4) == 0 {
                text.char_indices()
                    .map(|(ix, _)| ix)
                    .filter(|_| rng.below(3) == 0)
                    .collect::<Vec<_>>()
            } else {
                let mut ix = 0;
                tokens
                    .iter()
                    .filter_map(|token| {
                        ix += token.len();
                        (rng.below(3) != 0).then_some(ix)
                    })
                    .collect()
            };
            boundaries.retain(|&ix| ix > 0 && ix < text.len());
            boundaries.dedup();
            boundaries.push(text.len());
            let mixed_fonts = rng.below(2) == 0;
            let line_font = font_ids[rng.below(font_ids.len())];
            let mut start = 0;
            let runs = boundaries
                .iter()
                .map(|&end| {
                    let len = end - start;
                    start = end;
                    FontRun {
                        font_id: if mixed_fonts {
                            font_ids[rng.below(font_ids.len())]
                        } else {
                            line_font
                        },
                        len,
                    }
                })
                .collect::<Vec<_>>();
            let font_size = px(sizes[rng.below(sizes.len())]);
            check(&text, &runs, font_size, line_ix);
            lines.push((text, runs, font_size));
            if lines.len() < 100 {
                continue;
            }
            // Lay the lines out again, all from cached runs, and with one new run each.
            for (text, mut runs, font_size) in lines.drain(..) {
                check(&text, &runs, font_size, line_ix);
                let new_run = format!(" z{line_ix}");
                runs.push(FontRun {
                    font_id: runs[0].font_id,
                    len: new_run.len(),
                });
                check(&(text + &new_run), &runs, font_size, line_ix);
            }
        }
        let [none_cached, some_cached, all_cached, whole_only] = counts.into_inner();
        assert!(
            all_cached > 2000,
            "{all_cached} lines laid out from cached runs"
        );
        assert!(
            some_cached > 1000,
            "{some_cached} lines with some runs cached"
        );
        assert!(none_cached > 500, "{none_cached} lines with no runs cached");
        assert!(
            whole_only > 300,
            "{whole_only} lines that runs do not compose"
        );
    }

    #[test]
    fn test_layout_line_composes_only_ascii_runs() {
        let runs = |lens: &[usize]| {
            lens.iter()
                .map(|&len| FontRun {
                    font_id: FontId(0),
                    len,
                })
                .collect::<Vec<_>>()
        };
        assert!(run_layouts_compose("let x = 1;", &runs(&[3, 7])));
        assert!(run_layouts_compose(" ~", &runs(&[2])));
        assert!(!run_layouts_compose("", &runs(&[])));
        assert!(!run_layouts_compose("ab", &runs(&[0, 2])));
        for text in [
            "a\tb",
            "a\u{7f}",
            "\u{feff}a",
            "é",
            "e\u{301}",
            "😀",
            "漢字",
            "مرحبا",
        ] {
            assert!(!run_layouts_compose(text, &runs(&[text.len()])), "{text:?}");
        }
        let long = "a".repeat(MAX_RUN_LAYOUT_LINE_LEN + 1);
        assert!(!run_layouts_compose(&long, &runs(&[long.len()])));
    }

    #[test]
    fn test_layout_line_bounds_its_run_layouts() {
        let fonts = AppleTextSystem::new();
        let font_id = fonts.font_id(&font("Helvetica")).unwrap();
        // Short runs reach the entry limit first, long runs the byte limit.
        for (lines, padding) in [(10_000, 0), (1_000, 200)] {
            let mut clears = 0;
            for step in 0..lines {
                let text = format!("{step:x} {step}{}", "x".repeat(padding));
                let runs = [
                    FontRun { font_id, len: 2 },
                    FontRun {
                        font_id,
                        len: text.len() - 2,
                    },
                ];
                let before = fonts.0.read().run_layouts.len();
                fonts.layout_line(&text, px(14.), &runs);
                let state = fonts.0.read();
                if state.run_layouts.len() < before {
                    clears += 1;
                }
                assert!(state.run_layouts.len() <= MAX_RUN_LAYOUTS);
                assert!(state.run_layouts.capacity() <= MAX_RUN_LAYOUTS);
                assert!(state.run_layout_bytes <= MAX_RUN_LAYOUT_BYTES);
            }
            assert!(
                clears > 1,
                "{clears} clears with {padding} bytes of padding"
            );
        }
    }

    #[test]
    fn test_layout_line_zwnj_edge_cases() {
        let fonts = AppleTextSystem::new();
        let font_id = fonts.font_id(&font("Helvetica")).unwrap();

        let text = "hello";
        let font_runs = &[FontRun { font_id, len: 5 }];
        let layout = fonts.layout_line(text, px(16.), font_runs);
        assert_eq!(layout.len, text.len());

        let text = "abc";
        let font_runs = &[
            FontRun { font_id, len: 1 }, // "a"
            FontRun { font_id, len: 1 }, // "b"
            FontRun { font_id, len: 1 }, // "c"
        ];
        let layout = fonts.layout_line(text, px(16.), font_runs);
        assert_eq!(layout.len, text.len());

        for run in &layout.runs {
            for glyph in &run.glyphs {
                assert!(
                    glyph.index < text.len(),
                    "Glyph index {} is out of bounds for text length {}",
                    glyph.index,
                    text.len()
                );
            }
        }

        // Test with empty text
        let text = "";
        let font_runs = &[];
        let layout = fonts.layout_line(text, px(16.), font_runs);
        assert_eq!(layout.len, 0);
        assert!(layout.runs.is_empty());
    }
}
