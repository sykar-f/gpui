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
    TextRenderingMode, point, px, size, swap_rgba_pa_to_bgra_pixels,
};
use gpui_util::collections::{FxBuildHasher, FxHashMap, FxHashSet};
use objc2_core_text::{CTParagraphStyle, CTParagraphStyleSetting, CTParagraphStyleSpecifier};
use parking_lot::{Mutex, RwLock, RwLockUpgradableReadGuard};
use pathfinder_geometry::{
    rect::{RectF, RectI},
    transform2d::Transform2F,
    vector::Vector2F,
};
use smallvec::SmallVec;
use std::{
    borrow::Cow,
    char,
    convert::TryFrom,
    hash::BuildHasher as _,
    ops::Index,
    ptr::NonNull,
    sync::{Arc, OnceLock as FaceOnce},
};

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

/// The faces of every family loaded, indexed by `FontId`.
///
/// Loading a family makes the face of each of its fonts that can be used, but applying the
/// family's features and fallbacks to a face, which makes a second `CTFont`, waits until
/// something first asks for the face. Most faces of a family are never used: the system
/// font has twenty-nine, and text uses one or two.
#[derive(Default)]
struct Faces(Vec<Face>);

struct Face {
    /// The face with the features and fallbacks of the family applied.
    prepared: FaceOnce<FontKitFont>,
    /// What `prepared` is made from, until it is made.
    pending: Mutex<Option<PendingFace>>,
    has_color_glyphs: FaceOnce<bool>,
}

struct PendingFace {
    font: FontKitFont,
    features: FontFeatures,
    fallbacks: Option<FontFallbacks>,
}

impl Face {
    fn font(&self) -> &FontKitFont {
        self.prepared.get_or_init(|| {
            let PendingFace {
                mut font,
                features,
                fallbacks,
            } = self
                .pending
                .lock()
                .take()
                .expect("a face that is not prepared has what it is prepared from");
            if let Err(error) =
                apply_features_and_fallbacks(&mut font, &features, fallbacks.as_ref())
            {
                log::error!(
                    "failed to apply features to font {:?}: {error}",
                    font.full_name()
                );
            }
            font
        })
    }

    /// Calls `f` with the face before its features are applied if they are not yet. Neither
    /// a face's properties nor its tables depend on its features.
    fn with_font<R>(&self, f: impl FnOnce(&FontKitFont) -> R) -> R {
        if let Some(font) = self.prepared.get() {
            return f(font);
        }
        let pending = self.pending.lock();
        match pending.as_ref() {
            Some(pending) => f(&pending.font),
            // Prepared by another thread while this one waited for the lock.
            None => {
                drop(pending);
                f(self.font())
            }
        }
    }
}

impl Faces {
    fn len(&self) -> usize {
        self.0.len()
    }

    /// Adds a face that needs no preparation.
    fn push(&mut self, font: FontKitFont) {
        let prepared = FaceOnce::new();
        let _ = prepared.set(font);
        self.0.push(Face {
            prepared,
            pending: Mutex::new(None),
            has_color_glyphs: FaceOnce::new(),
        });
    }

    /// Adds a face whose features and fallbacks are applied when it is first used.
    fn push_pending(
        &mut self,
        font: FontKitFont,
        features: &FontFeatures,
        fallbacks: Option<&FontFallbacks>,
    ) {
        self.0.push(Face {
            prepared: FaceOnce::new(),
            pending: Mutex::new(Some(PendingFace {
                font,
                features: features.clone(),
                fallbacks: fallbacks.cloned(),
            })),
            has_color_glyphs: FaceOnce::new(),
        });
    }

    fn properties(&self, ix: usize) -> font_kit::properties::Properties {
        self.0[ix].with_font(|font| font.properties())
    }

    fn has_color_glyphs(&self, ix: usize) -> bool {
        let face = &self.0[ix];
        *face
            .has_color_glyphs
            .get_or_init(|| face.with_font(has_color_glyphs))
    }
}

impl Index<usize> for Faces {
    type Output = FontKitFont;

    fn index(&self, ix: usize) -> &FontKitFont {
        self.0[ix].font()
    }
}

struct AppleTextSystemState {
    memory_source: MemSource,
    system_source: SystemSource,
    fonts: Faces,
    font_selections: FxHashMap<Font, FontId>,
    font_ids_by_postscript_name: FxHashMap<String, FontId>,
    font_ids_by_font_key: FxHashMap<FontKey, SmallVec<[FontId; 4]>>,
    tab_paragraph_styles: FxHashMap<(FontId, Pixels), TabParagraphStyle>,
    /// CoreText rebuilds its glyph advance cache for every new `CTFont`, so `layout_line`
    /// keeps the fonts it sets instead of making a fresh one for each run of each line.
    sized_fonts: FxHashMap<(FontId, u32), CTFont>,
    /// The sized fonts `rasterize_glyph` draws with, keyed like `sized_fonts`. Rasterizing
    /// runs under the read lock, so they have a lock of their own. A fresh `CTFont` makes
    /// CoreText rebuild its caches for the font, which costs more than drawing a glyph.
    raster_fonts: Mutex<FxHashMap<(FontId, u32), CTFont>>,
    /// Shaped font runs keyed by `run_layout_key`. `layout_line` sets adjacent runs in
    /// different fonts, so CoreText shapes each run of a line as it would shape it alone.
    run_layouts: FxHashMap<Box<[u8]>, RunLayout>,
    /// The heap size of the keys and glyphs of `run_layouts`.
    run_layout_bytes: usize,
    run_layout_key: Vec<u8>,
    run_advances: Vec<CGSize>,
    /// The characters before which a font run may be cut after a space, keyed like
    /// `sized_fonts`. See `probe_space_cuts`.
    space_cuts: FxHashMap<(FontId, u32), u128>,
    /// Hashes of the font, size and first and last `MIN_CUT_RUN_LEN` bytes of runs laid out
    /// uncut in a font and size not probed yet. See `run_cuts`.
    run_ends: FxHashSet<u64>,
    line_pieces: Vec<LinePiece>,
    #[cfg(test)]
    stats: LayoutStats,
    /// Makes `load_family` prepare every face as it did before faces were prepared lazily.
    #[cfg(test)]
    eager_faces: bool,
}

/// What `layout_line` did, for tests.
#[cfg(test)]
#[derive(Clone, Copy, Debug, Default)]
struct LayoutStats {
    /// Lines that CoreText shaped, whole lines and pieces alike, the probe's aside.
    core_text_lines: usize,
    /// Lines that CoreText shaped for `probe_space_cuts`.
    probe_lines: usize,
    /// Lines laid out from cached pieces of which at least one was cut from a run.
    composed_cut_lines: usize,
    /// Lines laid out whole because the rounding of their width was in doubt.
    width_fallbacks: usize,
    /// Times `run_layouts` was cleared to make room.
    run_layout_clears: usize,
    /// Fonts and sizes no longer cut since their pieces differed in two contexts.
    distrusted_cuts: usize,
}

/// Font sizes can animate, so the cache is cleared rather than left to grow.
const MAX_SIZED_FONTS: usize = 256;

/// `run_layouts` is cleared rather than grown past this many entries, which keeps its table
/// at 4096 buckets, or past this many bytes of keys and glyphs.
const MAX_RUN_LAYOUTS: usize = 3584;
const MAX_RUN_LAYOUT_BYTES: usize = 768 << 10;

/// Longer lines are laid out from `run_layouts` only if they cut into pieces no longer than
/// `MAX_LONG_LINE_PIECE_LEN`, as prose does. Others, such as minified code, would fill the
/// cache with long entries that no other line shares, so they are laid out whole.
const MAX_RUN_LAYOUT_LINE_LEN: usize = 512;
const MAX_LONG_LINE_PIECE_LEN: usize = 128;

/// Font runs at least this long are cut into pieces after spaces (see `probe_space_cuts`), so
/// that a paragraph that changes, or that wraps the same words differently, reuses the
/// pieces it shares with the text laid out before. Shorter runs, such as code tokens and
/// labels, are cached whole, and their fonts never probed.
const MIN_CUT_RUN_LEN: usize = 32;

/// `run_ends` is cleared rather than grown past this many entries.
const MAX_RUN_ENDS: usize = 1024;

/// Starts the text of the `run_layouts` key of a piece cut from a run after a space, which
/// is shaped after that space; printable ASCII, the only text cached, never contains it.
const AFTER_CUT_KEY_MARK: u8 = 0;

/// Every printable ASCII character but the space, as bits `1 << (byte - b' ')`.
const ALL_SPACE_CUTS: u128 = ((1 << 95) - 1) & !1;

/// Characters that fonts kern after a space more often than others (Helvetica, Arial, Times
/// and Palatino kern a space before some of these). `probe_space_cuts` sets them next to
/// each other, so that a cut it refuses before one of them takes few clean characters along.
const OFTEN_KERNED_AFTER_SPACE: &[u8] = b"ATVWYFJLP\"'";

/// Starts of words that fonts commonly join into a ligature or a contextual form, which
/// `probe_space_cuts` sets after a space along with every printable character doubled and
/// "Th", which it sets among the characters fonts often kern after a space.
const LIGATURE_STARTS: &[&str] = &[
    "fi", "fl", "ffi", "ffl", "fj", "ft", "fb", "fh", "fk", "th", "the", "st", "ct", "sp", "Qu",
    "->", "=>", "<=", ">=", "!=", "</", "/*", "*/", "www", "...", "<!--",
];

/// A word that `probe_space_cuts` sets.
type ProbeWord = SmallVec<[u8; 4]>;

/// The CoreText runs that one font run of a line shapes into.
#[derive(Default)]
struct RunLayout {
    glyph_runs: SmallVec<[GlyphRunLayout; 1]>,
}

struct GlyphRunLayout {
    font_id: FontId,
    is_emoji: bool,
    /// The run's typographic width, which CoreText adds up for the width of the line, or NaN
    /// if the glyphs are part of a CoreText run that was cut into pieces.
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

/// A glyph as `probe_space_cuts` compares them, with its advance and vertical offset as bits.
#[derive(Clone, Copy, Debug, PartialEq)]
struct ProbeGlyph {
    font_id: FontId,
    id: CGGlyph,
    /// UTF-16 index, which is the byte index in ASCII text.
    index: usize,
    advance: u64,
    y: u64,
}

/// A part of a line that `run_layouts` caches: a font run, or a piece cut from one after a
/// space.
#[derive(Clone, Copy)]
struct LinePiece {
    start: usize,
    end: usize,
    run_ix: usize,
    /// Whether the piece follows a cut, so is shaped after a space (see `probe_space_cuts`).
    after_cut: bool,
    cached: bool,
}

impl RunLayout {
    /// Whether both have the same glyphs, fonts, string indices, advances and offsets, which
    /// is all that `compose_line` sets lines from but a cut run's width.
    fn same_glyphs(&self, other: &RunLayout) -> bool {
        fn glyphs(
            layout: &RunLayout,
        ) -> impl Iterator<Item = (FontId, bool, GlyphId, u32, u64, u32)> + '_ {
            layout.glyph_runs.iter().flat_map(|run| {
                run.glyphs.iter().map(move |glyph| {
                    (
                        run.font_id,
                        run.is_emoji,
                        glyph.id,
                        glyph.index,
                        glyph.advance.to_bits(),
                        glyph.y.to_bits(),
                    )
                })
            })
        }
        glyphs(self).eq(glyphs(other))
    }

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
            fonts: Faces::default(),
            font_selections: FxHashMap::default(),
            font_ids_by_postscript_name: FxHashMap::default(),
            font_ids_by_font_key: FxHashMap::default(),
            tab_paragraph_styles: FxHashMap::default(),
            sized_fonts: FxHashMap::default(),
            raster_fonts: Mutex::new(FxHashMap::default()),
            run_layouts: FxHashMap::default(),
            run_layout_bytes: 0,
            run_layout_key: Vec::new(),
            run_advances: Vec::new(),
            space_cuts: FxHashMap::default(),
            run_ends: FxHashSet::default(),
            line_pieces: Vec::new(),
            #[cfg(test)]
            stats: LayoutStats::default(),
            #[cfg(test)]
            eager_faces: false,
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
                .map(|font_id| lock.fonts.properties(font_id.0))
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
        #[cfg(test)]
        if self.eager_faces {
            return self.load_family_eager(name, features, fallbacks);
        }
        let name = gpui::font_name_with_fallbacks(name, ".AppleSystemUIFont");

        let mut font_ids = SmallVec::new();
        let mut postscript_names_seen = FxHashSet::default();
        let family = self
            .memory_source
            .select_family_by_name(name)
            .or_else(|_| self.system_source.select_family_by_name(name))?;
        for font in family.fonts() {
            // The features and fallbacks are applied when the face is first used. Everything
            // checked here is the same before and after: the 'm' glyph, the traits and the
            // PostScript name.
            let font = font.load()?;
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
            self.fonts.push_pending(font, features, fallbacks);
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
            self.fonts.push(font);
            font_id
        }
    }

    fn is_emoji(&self, font_id: FontId) -> bool {
        font_id.0 < self.fonts.len() && self.fonts.has_color_glyphs(font_id.0)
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
            self.raster_font(params.font_id, params.font_size)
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
                swap_rgba_pa_to_bgra_pixels(&mut bytes);
            }

            Ok((bitmap_size, bytes))
        }
    }

    /// The font `rasterize_glyph` draws with, made once for each font and size.
    fn raster_font(&self, font_id: FontId, size: Pixels) -> CTFont {
        let key = (font_id, f32::from(size).to_bits());
        let mut fonts = self.raster_fonts.lock();
        if let Some(font) = fonts.get(&key) {
            return font.clone();
        }
        if fonts.len() >= MAX_SIZED_FONTS {
            fonts.clear();
        }
        let font = self.fonts[font_id.0]
            .native_font()
            .clone_with_font_size(f32::from(size) as CGFloat);
        fonts.insert(key, font.clone());
        font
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
            let mut pieces = std::mem::take(&mut self.line_pieces);
            pieces.clear();
            self.cut_line(text, font_size, font_runs, &mut pieces);
            let layout = if text.len() > MAX_RUN_LAYOUT_LINE_LEN
                && (pieces
                    .iter()
                    .any(|piece| piece.end - piece.start > MAX_LONG_LINE_PIECE_LEN)
                    || !fits_run_layouts(text, &pieces))
            {
                self.layout_whole_line(text, font_size, font_runs, None)
            } else {
                self.layout_line_from_pieces(text, font_size, font_runs, &mut pieces)
            };
            self.line_pieces = pieces;
            layout
        } else {
            self.layout_whole_line(text, font_size, font_runs, None)
        }
    }

    /// Cuts a line that `run_layouts_compose` accepts into the pieces that `run_layouts`
    /// caches: its font runs, with the long ones cut after spaces where their font allows.
    fn cut_line(
        &mut self,
        text: &str,
        font_size: Pixels,
        font_runs: &[FontRun],
        pieces: &mut Vec<LinePiece>,
    ) {
        let bytes = text.as_bytes();
        let mut run_start = 0;
        for (run_ix, run) in font_runs.iter().enumerate() {
            let run_end = run_start + run.len;
            let mut piece_start = run_start;
            if run.len >= MIN_CUT_RUN_LEN {
                let mut cuts = None;
                for ix in run_start + 1..run_end {
                    if bytes[ix - 1] != b' ' || bytes[ix] == b' ' {
                        continue;
                    }
                    let cuts = *cuts.get_or_insert_with(|| {
                        self.run_cuts(
                            &text[run_start..run_end],
                            run.font_id,
                            run_font_size(font_size, run_ix),
                        )
                    });
                    if cuts & (1 << (bytes[ix] - b' ')) != 0 {
                        pieces.push(LinePiece {
                            start: piece_start,
                            end: ix,
                            run_ix,
                            after_cut: piece_start > run_start,
                            cached: false,
                        });
                        piece_start = ix;
                    }
                }
            }
            pieces.push(LinePiece {
                start: piece_start,
                end: run_end,
                run_ix,
                after_cut: piece_start > run_start,
                cached: false,
            });
            run_start = run_end;
        }
    }

    /// Lays out a line from the layouts of its pieces, shaping only the pieces that are not
    /// cached yet.
    fn layout_line_from_pieces(
        &mut self,
        text: &str,
        font_size: Pixels,
        font_runs: &[FontRun],
        pieces: &mut [LinePiece],
    ) -> LineLayout {
        let mut missing = 0;
        for piece in pieces.iter_mut() {
            set_piece_key(&mut self.run_layout_key, text, font_size, font_runs, piece);
            piece.cached = self
                .run_layouts
                .contains_key(self.run_layout_key.as_slice());
            missing += usize::from(!piece.cached);
        }
        // Shaping a piece alone costs about as much as shaping it within its line.
        if missing * 2 > pieces.len() {
            return self.layout_whole_line(text, font_size, font_runs, Some(pieces));
        }
        // Shape the missing pieces of a run together: what holds for one piece holds for
        // several, and a streamed paragraph misses the few at its end.
        let mut ix = 0;
        while ix < pieces.len() {
            if pieces[ix].cached {
                ix += 1;
                continue;
            }
            let mut end = ix + 1;
            while end < pieces.len()
                && !pieces[end].cached
                && pieces[end].run_ix == pieces[ix].run_ix
            {
                end += 1;
            }
            let batch = &pieces[ix..end];
            let (run_ix, after_space) = (batch[0].run_ix, batch[0].after_cut);
            let (start, stop) = (batch[0].start, batch[batch.len() - 1].end);
            #[cfg(test)]
            {
                self.stats.core_text_lines += 1;
            }
            let line = self.line_alone(
                &text[start..stop],
                font_runs[run_ix].font_id,
                run_font_size(font_size, run_ix),
                after_space,
            );
            let glyph_runs = line
                .glyph_runs()
                .iter()
                .map(|glyph_run| (self.font_id_for_run(&glyph_run), glyph_run.clone()))
                .collect::<SmallVec<[_; 2]>>();
            self.cache_run_layouts(
                text,
                font_size,
                font_runs,
                batch,
                start,
                after_space,
                &glyph_runs,
            );
            ix = end;
        }
        match self.compose_line(text, font_size, font_runs, pieces) {
            Some(layout) => layout,
            None => self.layout_whole_line(text, font_size, font_runs, None),
        }
    }

    /// Lays out a line from the cached layouts of all its pieces, or returns `None` if one is
    /// missing or the width cannot be told exactly.
    fn compose_line(
        &mut self,
        text: &str,
        font_size: Pixels,
        font_runs: &[FontRun],
        pieces: &[LinePiece],
    ) -> Option<LineLayout> {
        let mut layouts = SmallVec::<[(usize, &RunLayout); 16]>::with_capacity(pieces.len());
        for piece in pieces {
            set_piece_key(&mut self.run_layout_key, text, font_size, font_runs, piece);
            layouts.push((
                piece.start,
                self.run_layouts.get(self.run_layout_key.as_slice())?,
            ));
        }
        let mut max_ascent = 0.0f32;
        let mut max_descent = 0.0f32;
        for run in font_runs {
            let font_metrics = self.fonts[run.font_id.0].metrics();
            let font_scale = f32::from(font_size) / font_metrics.units_per_em as f32;
            max_ascent = max_ascent.max(font_metrics.ascent * font_scale);
            max_descent = max_descent.max(-font_metrics.descent * font_scale);
        }

        let glyph_runs = || {
            layouts.iter().flat_map(|&(piece_start, layout)| {
                layout
                    .glyph_runs
                    .iter()
                    .map(move |glyph_run| (piece_start, glyph_run))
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
        let mut magnitude = 0.0f64;
        let mut lowest_bit = i32::MAX;
        for (piece_start, glyph_run) in glyph_runs() {
            if runs[run_ix].font_id != glyph_run.font_id {
                run_ix += 1;
            }
            let glyphs = &mut runs[run_ix].glyphs;
            for glyph in &glyph_run.glyphs {
                glyphs.push(ShapedGlyph {
                    id: glyph.id,
                    position: point(px(x as f32), px(glyph.y)),
                    index: piece_start + glyph.index as usize,
                    is_emoji: glyph_run.is_emoji,
                });
                x += glyph.advance;
                magnitude += glyph.advance.abs();
                lowest_bit = lowest_bit.min(lowest_bit_exponent(glyph.advance));
            }
            width += glyph_run.width;
        }
        if pieces.len() > font_runs.len() || width.is_nan() {
            // CoreText adds up the advances of a run in an order of its own, which can differ
            // from their running sum in the last bits, so the width of a run that was cut is
            // only known within the error of a sum of its advances (doubled, since both sums
            // err). The line takes the running sum where the error cannot round it to
            // another `f32`, and is laid out whole otherwise, about once in 10^4 lines. Sums
            // of advances that are all multiples of one power of two, as a font with 2048
            // units per em gives at a whole pixel size, are exact in any order; they need no
            // margin, and often sit halfway between two `f32`s, which a margin would refuse.
            let glyph_count = runs.iter().map(|run| run.glyphs.len()).sum::<usize>();
            let exact = lowest_bit == i32::MAX
                || lowest_bit >= -1000
                    && magnitude < 2f64.powi(lowest_bit + f64::MANTISSA_DIGITS as i32 - 1);
            let error = if exact {
                0.0
            } else {
                4.0 * (glyph_count + 1) as f64 * f64::EPSILON * magnitude
            };
            if (x - error) as f32 != (x + error) as f32 {
                #[cfg(test)]
                {
                    self.stats.width_fallbacks += 1;
                }
                return None;
            }
            width = x;
            #[cfg(test)]
            {
                self.stats.composed_cut_lines += usize::from(pieces.len() > font_runs.len());
            }
        }
        Some(LineLayout {
            runs,
            font_size,
            width: width.into(),
            ascent: max_ascent.into(),
            descent: max_descent.into(),
            len: text.len(),
        })
    }

    /// Shapes text in one font on its own, as `layout_whole_line` sets a run of it, or after
    /// a space, as it follows a cut within a run.
    fn line_alone(
        &mut self,
        text: &str,
        font_id: FontId,
        font_size: Pixels,
        after_space: bool,
    ) -> CTLine {
        let mut string = CFMutableAttributedString::new();
        if after_space {
            string.replace_str(&CFString::new(" "), CFRange::init(0, 0));
        }
        string.replace_str(&CFString::new(text), CFRange::init(string.char_len(), 0));
        // SAFETY: the range covers the string, and a `CTFont` is the value type the font
        // attribute takes.
        unsafe {
            string.set_attribute(
                CFRange::init(0, string.char_len()),
                kCTFontAttributeName,
                &self.sized_font(font_id, font_size),
            );
        }
        CTLine::new_with_attributed_string(string.as_concrete_TypeRef())
    }

    /// The characters before which `cut_line` cuts a run at least `MIN_CUT_RUN_LEN` long, in
    /// this font at this exact size, as bits `1 << (byte - b' ')`.
    ///
    /// Pieces only pay when a run shares them with a run laid out before at the same size,
    /// which a paragraph that grows or is edited does, and the probe of a size costs a few
    /// hundred small CoreText lines. A size that changes every frame, as an animated font
    /// size or a pinch zoom gives, lays out every paragraph once at each size: probing it
    /// and caching its pieces would cost far more than shaping the paragraphs whole. So in a
    /// font and size that weren't probed yet, a run is cut only if it misses the cache whole
    /// and starts or ends like a run laid out before in that font and size, as a paragraph
    /// that is streamed or edited does; until then it is laid out uncut, as before runs were
    /// cut. Counting sightings of a size instead would still probe every size that a zoom
    /// lays out several paragraphs at.
    fn run_cuts(&mut self, run_text: &str, font_id: FontId, font_size: Pixels) -> u128 {
        let size_key = (font_id, f32::from(font_size).to_bits());
        if let Some(&cuts) = self.space_cuts.get(&size_key) {
            return cuts;
        }
        set_run_layout_key(
            &mut self.run_layout_key,
            font_id,
            font_size,
            run_text,
            false,
        );
        if self
            .run_layouts
            .contains_key(self.run_layout_key.as_slice())
        {
            return 0;
        }
        let bytes = run_text.as_bytes();
        let start = FxBuildHasher.hash_one((size_key, false, &bytes[..MIN_CUT_RUN_LEN]));
        let end = FxBuildHasher.hash_one((size_key, true, &bytes[bytes.len() - MIN_CUT_RUN_LEN..]));
        if self.run_ends.contains(&start) || self.run_ends.contains(&end) {
            return self.space_cuts(font_id, font_size);
        }
        if self.run_ends.len() + 2 > MAX_RUN_ENDS {
            self.run_ends.clear();
        }
        self.run_ends.insert(start);
        self.run_ends.insert(end);
        0
    }

    /// Sets where runs in a font and size are cut, as a probe that misjudged it would.
    #[cfg(test)]
    fn set_space_cuts(&mut self, font_id: FontId, font_size: Pixels, cuts: u128) {
        self.space_cuts
            .insert((font_id, f32::from(font_size).to_bits()), cuts);
    }

    /// The characters before which a run of printable ASCII in this font at this exact size
    /// may be cut after a space, as bits `1 << (byte - b' ')`.
    fn space_cuts(&mut self, font_id: FontId, font_size: Pixels) -> u128 {
        let key = (font_id, f32::from(font_size).to_bits());
        if let Some(&cuts) = self.space_cuts.get(&key) {
            return cuts;
        }
        let cuts = self.probe_space_cuts(font_id, font_size);
        if self.space_cuts.len() >= MAX_SIZED_FONTS {
            self.space_cuts.clear();
        }
        self.space_cuts.insert(key, cuts);
        cuts
    }

    /// Finds where a run may be cut into pieces that CoreText shapes on their own exactly as
    /// it shapes them within the run: same fonts, glyphs, string indices, advances and
    /// vertical offsets, so that positions, the running sum of the advances, agree too.
    ///
    /// A cut goes between the spaces that end one piece and the character that starts the
    /// next. Within a run that character always follows a space, and fonts shape a word after
    /// a space differently from one at the start of a line (Zapfino joins "the" into one
    /// glyph only after a space), so every piece but the first of a run is shaped after a
    /// space whose glyph is then left out. That still leaves what follows a cut: a font can
    /// kern a space with the next character, as Helvetica and Times do before `A`, `T` and
    /// `Y`, which a piece ending in that space cannot know about. So the probe shapes words
    /// followed by spaces on their own, then lays them all end to end as one run, and allows
    /// a cut before a character only where every piece next to the cut came out of the run as
    /// it came out alone. A cut is refused on both sides of a piece that differs, since a
    /// piece can be changed by what follows it as well as by what precedes it.
    ///
    /// It does so three times: with every printable character as a word followed by one
    /// space, then in the reverse order followed by two, then with words of two or more
    /// characters, every character doubled and the starts of common ligatures, so that the
    /// space also comes before a ligature or a contextual form (`fi`, `Th`, `->`), in a third
    /// order. That is about 315 small CoreText lines, once per font and size. What it cannot
    /// see is a rule that reaches further past the space into the words on both sides of it,
    /// or that only applies after or before characters other than those it sets there. A
    /// font whose probed words come out of the run with other glyphs than alone, not only
    /// moved, has such rules (Commit Mono picks the glyphs of `--` by the words beyond the
    /// next space), so it isn't cut at all. None of the 40 macOS and bundled fonts in the
    /// tests is, over thousands of generated lines, and `cache_run_layouts` stops cutting a
    /// font and size whose pieces come out differently in two contexts.
    fn probe_space_cuts(&mut self, font_id: FontId, font_size: Pixels) -> u128 {
        let kerned = OFTEN_KERNED_AFTER_SPACE;
        let others = (b'!'..=b'~')
            .filter(|byte| !kerned.contains(byte))
            .collect::<SmallVec<[u8; 96]>>();
        let single = kerned
            .iter()
            .chain(&others)
            .map(|&byte| ProbeWord::from_slice(&[byte]))
            .collect::<Vec<_>>();
        let mut reversed = single.clone();
        reversed.reverse();
        // Ligature starts, then the other characters doubled in steps of 7, which is prime to
        // their count, so that each follows a third neighbour, then the often kerned ones,
        // with "Th" among them. A word refused before a kerned one takes its first character
        // along, so "~~" goes before them, as `~` goes before `A` in the first order.
        let doubled = |byte: u8| ProbeWord::from_slice(&[byte, byte]);
        let longer = LIGATURE_STARTS
            .iter()
            .map(|word| ProbeWord::from_slice(word.as_bytes()))
            .chain(
                (0..others.len())
                    .map(|ix| others[ix * 7 % others.len()])
                    .filter(|&byte| byte != b'~')
                    .map(doubled),
            )
            .chain([doubled(b'~')])
            .chain(kerned.iter().flat_map(|&byte| {
                let th = (byte == b'T').then(|| ProbeWord::from_slice(b"Th"));
                std::iter::once(doubled(byte)).chain(th)
            }))
            .collect::<Vec<_>>();
        let mut cuts = ALL_SPACE_CUTS;
        for (words, spaces) in [(single, " "), (reversed, "  "), (longer, " ")] {
            match self.probe_words(words, spaces, font_id, font_size) {
                Some(allowed) => cuts &= allowed,
                None => return 0,
            }
        }
        cuts
    }

    /// The cuts that one pass of `probe_space_cuts` allows, setting `words` each followed by
    /// `spaces`, or `None` if CoreText shaped one of them in a way no cut can follow.
    fn probe_words(
        &mut self,
        mut words: Vec<ProbeWord>,
        spaces: &str,
        font_id: FontId,
        font_size: Pixels,
    ) -> Option<u128> {
        // Set the last word first as well, so that the first is tested after a space.
        words.insert(0, words.last()?.clone());
        let mut piece = String::new();
        let mut text = String::new();
        let mut alone = Vec::with_capacity(words.len());
        for (ix, word) in words.iter().enumerate() {
            piece.clear();
            piece.extend(word.iter().map(|&byte| byte as char));
            piece.push_str(spaces);
            text.push_str(&piece);
            // Every word but the first follows a space.
            alone.push(self.probe_glyphs(&piece, font_id, font_size, ix > 0)?);
        }
        let glyphs = self.probe_glyphs(&text, font_id, font_size, false)?;
        let mut glyphs = glyphs.into_iter().peekable();
        let mut cuts = ALL_SPACE_CUTS;
        let mut start = 0;
        for (ix, (word, expected)) in words.iter().zip(&alone).enumerate() {
            let end = start + word.len() + spaces.len();
            let mut matches = true;
            let mut substituted = false;
            let mut count = 0;
            while let Some(glyph) = glyphs.next_if(|glyph| glyph.index < end) {
                let relative = ProbeGlyph {
                    index: glyph.index.wrapping_sub(start),
                    ..glyph
                };
                match expected.get(count) {
                    Some(alone) if glyph.index >= start && *alone == relative => {}
                    Some(alone)
                        if glyph.index >= start
                            && (alone.font_id, alone.id, alone.index)
                                == (relative.font_id, relative.id, relative.index) =>
                    {
                        matches = false;
                    }
                    _ => substituted = true,
                }
                count += 1;
            }
            // Kerning moves the glyphs next to a space. A font that sets other glyphs for a
            // word by what is on the other side of a space has contextual rules that reach
            // past it, which no set of probed words bounds, so it isn't cut at all.
            if substituted || count != expected.len() {
                return Some(0);
            }
            if !matches {
                cuts &= !(1 << (word[0] - b' '));
                if let Some(next) = words.get(ix + 1) {
                    cuts &= !(1 << (next[0] - b' '));
                }
            }
            start = end;
        }
        Some(cuts)
    }

    /// The glyphs of text in one font shaped on its own or after a space (whose glyph is
    /// left out), or `None` if CoreText did not position them at the running sum of their
    /// advances, did not keep them in string order, or joined the space to the text, which
    /// every cut assumes it does not.
    fn probe_glyphs(
        &mut self,
        text: &str,
        font_id: FontId,
        font_size: Pixels,
        after_space: bool,
    ) -> Option<SmallVec<[ProbeGlyph; 4]>> {
        #[cfg(test)]
        {
            self.stats.probe_lines += 1;
        }
        let line = self.line_alone(text, font_id, font_size, after_space);
        let mut glyphs = SmallVec::<[ProbeGlyph; 4]>::new();
        let mut x = 0.0f64;
        for glyph_run in line.glyph_runs().iter() {
            let font_id = self.font_id_for_run(&glyph_run);
            let indices = glyph_run.string_indices();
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
            for (((&id, position), &index), advance) in glyph_run
                .glyphs()
                .iter()
                .zip(glyph_run.positions().iter())
                .zip(indices.iter())
                .zip(advances.iter())
            {
                let index = usize::try_from(index).ok()?;
                if position.x.to_bits() != x.to_bits()
                    || glyphs
                        .last()
                        .is_some_and(|last: &ProbeGlyph| last.index > index)
                {
                    return None;
                }
                x += advance.width;
                glyphs.push(ProbeGlyph {
                    font_id,
                    id,
                    index,
                    advance: advance.width.to_bits(),
                    y: position.y.to_bits(),
                });
            }
        }
        if after_space {
            if glyphs.len() < 2 || glyphs[0].index != 0 || glyphs[1].index != 1 {
                return None;
            }
            glyphs.remove(0);
            for glyph in &mut glyphs {
                glyph.index -= 1;
            }
        }
        Some(glyphs)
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

    /// Caches the layout of each of `pieces` of a line accepted by `run_layouts_compose` from
    /// the CoreText runs that shaped them, which never span two font runs. The shaped text
    /// starts at `shaped_start` in the line, after a space if `after_space`.
    #[allow(clippy::too_many_arguments)]
    fn cache_run_layouts(
        &mut self,
        text: &str,
        font_size: Pixels,
        font_runs: &[FontRun],
        pieces: &[LinePiece],
        shaped_start: usize,
        after_space: bool,
        glyph_runs: &[(FontId, CTRun)],
    ) {
        let mut layouts = pieces
            .iter()
            .map(|_| RunLayout::default())
            .collect::<SmallVec<[RunLayout; 8]>>();
        let mut piece_ix = 0;
        let mut skipped_space = false;
        let mut part = Vec::new();
        for (font_id, glyph_run) in glyph_runs {
            let is_emoji = self.is_emoji(*font_id);
            let indices = glyph_run.string_indices();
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
            // The piece whose glyphs `part` holds, and how many pieces the run went to.
            let mut part_piece = None;
            let mut parts = 0;
            for (((&id, position), &index), advance) in glyph_run
                .glyphs()
                .iter()
                .zip(glyph_run.positions().iter())
                .zip(indices.iter())
                .zip(advances.iter())
            {
                // ASCII text has equal UTF-16 and UTF-8 indices.
                let Some(ix) =
                    (shaped_start + index as usize).checked_sub(usize::from(after_space))
                else {
                    return;
                };
                if ix < pieces[0].start {
                    // The space the text was shaped after.
                    if !after_space || skipped_space || part_piece.is_some() {
                        return;
                    }
                    skipped_space = true;
                    continue;
                }
                while piece_ix < pieces.len() && ix >= pieces[piece_ix].end {
                    piece_ix += 1;
                }
                let Some(piece) = pieces.get(piece_ix) else {
                    return;
                };
                if ix < piece.start {
                    return;
                }
                if part_piece != Some(piece_ix) {
                    if let Some(previous) = part_piece {
                        if pieces[previous].run_ix != piece.run_ix {
                            return;
                        }
                        layouts[previous].glyph_runs.push(GlyphRunLayout {
                            font_id: *font_id,
                            is_emoji,
                            width: f64::NAN,
                            glyphs: std::mem::take(&mut part).into(),
                        });
                    }
                    // A piece starts with the glyph of its first character, unless a ligature
                    // or a reordering joined it to the piece before, which a cut must not split.
                    if layouts[piece_ix].glyph_runs.is_empty() && ix != piece.start {
                        return;
                    }
                    part_piece = Some(piece_ix);
                    parts += 1;
                }
                part.push(RunGlyph {
                    advance: advance.width,
                    id: GlyphId(id as u32),
                    index: (ix - piece.start) as u32,
                    y: position.y as f32,
                });
            }
            if let Some(piece_ix) = part_piece {
                layouts[piece_ix].glyph_runs.push(GlyphRunLayout {
                    font_id: *font_id,
                    is_emoji,
                    width: if parts == 1 {
                        glyph_run.get_typographic_bounds().width
                    } else {
                        f64::NAN
                    },
                    glyphs: std::mem::take(&mut part).into(),
                });
            }
        }
        if skipped_space != after_space || layouts.iter().any(|layout| layout.glyph_runs.is_empty())
        {
            return;
        }
        for (piece_ix, (piece, layout)) in pieces.iter().zip(layouts).enumerate() {
            set_piece_key(&mut self.run_layout_key, text, font_size, font_runs, piece);
            if let Some(cached) = self.run_layouts.get(self.run_layout_key.as_slice()) {
                // A piece cut from a run, shaped where it was cached before and where it is
                // now, must come out the same, or a cut that the probe allowed changes how
                // CoreText shapes it, and composing lines from it would set it wrong.
                let cut = piece.after_cut
                    || pieces
                        .get(piece_ix + 1)
                        .is_some_and(|next| next.run_ix == piece.run_ix);
                if cut && !cached.same_glyphs(&layout) {
                    self.distrust_cuts(
                        font_runs[piece.run_ix].font_id,
                        run_font_size(font_size, piece.run_ix),
                    );
                    return;
                }
            } else {
                let bytes = layout.heap_size(self.run_layout_key.len());
                if self.run_layouts.len() >= MAX_RUN_LAYOUTS
                    || self.run_layout_bytes + bytes > MAX_RUN_LAYOUT_BYTES
                {
                    self.run_layouts.clear();
                    #[cfg(test)]
                    {
                        self.stats.run_layout_clears += 1;
                    }
                    self.run_layout_bytes = 0;
                }
                self.run_layout_bytes += bytes;
                self.run_layouts
                    .insert(self.run_layout_key.as_slice().into(), layout);
            }
        }
    }

    /// Stops cutting runs in a font and size whose pieces came out of CoreText differently
    /// in two contexts, and forgets every piece and run cached in it, any of which may have
    /// been shaped in a context that changed it.
    fn distrust_cuts(&mut self, font_id: FontId, font_size: Pixels) {
        #[cfg(test)]
        {
            self.stats.distrusted_cuts += 1;
        }
        let size_key = (font_id, f32::from(font_size).to_bits());
        if self.space_cuts.len() >= MAX_SIZED_FONTS && !self.space_cuts.contains_key(&size_key) {
            self.space_cuts.clear();
        }
        self.space_cuts.insert(size_key, 0);
        set_run_layout_key(&mut self.run_layout_key, font_id, font_size, "", false);
        let prefix = self.run_layout_key.as_slice();
        let mut removed = 0;
        self.run_layouts.retain(|key, layout| {
            let keep = !key.starts_with(prefix);
            if !keep {
                removed += layout.heap_size(key.len());
            }
            keep
        });
        self.run_layout_bytes -= removed;
    }

    fn layout_whole_line(
        &mut self,
        text: &str,
        font_size: Pixels,
        font_runs: &[FontRun],
        cache_pieces: Option<&[LinePiece]>,
    ) -> LineLayout {
        #[cfg(test)]
        {
            self.stats.core_text_lines += 1;
        }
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
            if cache_pieces.is_some() {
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
        if let Some(pieces) = cache_pieces {
            self.cache_run_layouts(text, font_size, font_runs, pieces, 0, false, &cached_runs);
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
    !font_runs.is_empty()
        && font_runs.iter().all(|run| run.len > 0)
        && text.bytes().all(|byte| matches!(byte, b' '..=b'~'))
}

/// Whether the pieces of a line fit in half of `run_layouts`. A line whose pieces would fill
/// it, a paragraph of several thousand words, would clear it each time it is laid out, and
/// every other line's runs with it, so it is laid out whole, as before runs were cut.
/// Half leaves room for the runs of the other lines on screen.
fn fits_run_layouts(text: &str, pieces: &[LinePiece]) -> bool {
    // A piece's key is its font, size, mark and text; ASCII shapes into a glyph per byte at
    // most, but for ligatures.
    let key_overhead = std::mem::size_of::<u64>() + std::mem::size_of::<u32>() + 1;
    let bytes = text.len() * (1 + std::mem::size_of::<RunGlyph>()) + pieces.len() * key_overhead;
    pieces.len() <= MAX_RUN_LAYOUTS / 2 && bytes <= MAX_RUN_LAYOUT_BYTES / 2
}

/// The size `layout_whole_line` sets a run at when no run of the line is empty.
/// The exponent of the lowest set bit of a finite number, `i32::MAX` for zero.
fn lowest_bit_exponent(value: f64) -> i32 {
    let bits = value.to_bits();
    let exponent = ((bits >> 52) & 0x7ff) as i32;
    let mantissa = bits & ((1 << 52) - 1);
    let (mantissa, exponent) = if exponent == 0 {
        (mantissa, -1074)
    } else {
        (mantissa | 1 << 52, exponent - 1075)
    };
    if mantissa == 0 {
        i32::MAX
    } else {
        exponent + mantissa.trailing_zeros() as i32
    }
}

fn run_font_size(font_size: Pixels, run_ix: usize) -> Pixels {
    if run_ix % 2 == 1 {
        px(f32::from(font_size).next_up())
    } else {
        font_size
    }
}

fn set_run_layout_key(
    key: &mut Vec<u8>,
    font_id: FontId,
    font_size: Pixels,
    text: &str,
    after_cut: bool,
) {
    key.clear();
    key.extend_from_slice(&(font_id.0 as u64).to_le_bytes());
    key.extend_from_slice(&f32::from(font_size).to_bits().to_le_bytes());
    if after_cut {
        key.push(AFTER_CUT_KEY_MARK);
    }
    key.extend_from_slice(text.as_bytes());
}

fn set_piece_key(
    key: &mut Vec<u8>,
    text: &str,
    font_size: Pixels,
    font_runs: &[FontRun],
    piece: &LinePiece,
) {
    set_run_layout_key(
        key,
        font_runs[piece.run_ix].font_id,
        run_font_size(font_size, piece.run_ix),
        &text[piece.start..piece.end],
        piece.after_cut,
    );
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
        ALL_SPACE_CUTS, AppleTextSystemState, Bounds, CGColorSpace, CGContext, CGFloat, CGGlyph,
        CGPoint, CGTextDrawingMode, DevicePixels, MAX_RUN_LAYOUT_BYTES, MAX_RUN_LAYOUT_LINE_LEN,
        MAX_RUN_LAYOUTS, MAX_SIZED_FONTS, RenderGlyphParams, Result, SUBPIXEL_VARIANTS_X, Size,
        kCGImageAlphaOnly, kCGImageAlphaPremultipliedLast, run_font_size, run_layouts_compose,
        set_run_layout_key,
    };
    use super::{
        FxHashSet, SmallVec, apply_features_and_fallbacks, kCTFontSlantTrait, kCTFontSymbolicTrait,
        kCTFontWeightTrait, kCTFontWidthTrait,
    };
    use crate::AppleTextSystem;
    use core_foundation::{base::TCFType, number::CFNumber};
    use gpui::{
        FontFallbacks, FontFeatures, FontId, FontRun, GlyphId, LineLayout, Pixels,
        PlatformTextSystem, font, px, swap_rgba_pa_to_bgra,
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
                        set_run_layout_key(&mut key, run.font_id, size, run_text, false);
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
            let whole = state.layout_whole_line(text, font_size, runs, None);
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

    /// System fonts that every macOS install has, with and without kerning after a space,
    /// with AAT and OpenType tables, and with contextual swashes (Zapfino, Snell Roundhand).
    const SYSTEM_FONTS: &[&str] = &[
        ".SystemUIFont",
        "Helvetica",
        "Helvetica Neue",
        "Times",
        "Menlo",
        "Monaco",
        "Courier",
        "Georgia",
        "Palatino",
        "Arial",
        "Avenir",
        "Zapfino",
        "Snell Roundhand",
        "Apple Chancery",
        "Savoye LET",
        "Hoefler Text",
        "Didot",
        "Baskerville",
        "Optima",
        "Noteworthy",
        "Chalkboard",
        "Marker Felt",
        "Papyrus",
        "Bradley Hand",
        "SignPainter",
        "Copperplate",
        "Futura",
        "Gill Sans",
        "Trebuchet MS",
        "Verdana",
        "Geneva",
        "Lucida Grande",
        "Andale Mono",
        "Courier New",
        "PT Sans",
        "Rockwell",
        "Skia",
    ];

    fn fonts_with_bundled() -> AppleTextSystem {
        let fonts = AppleTextSystem::new();
        fonts
            .add_fonts(vec![
                include_bytes!("../../../assets/fonts/lilex/Lilex-Regular.ttf")
                    .as_slice()
                    .into(),
                include_bytes!("../../../assets/fonts/ibm-plex-sans/IBMPlexSans-Regular.ttf")
                    .as_slice()
                    .into(),
                include_bytes!("../../../assets/fonts/ibm-plex-sans/IBMPlexSans-Italic.ttf")
                    .as_slice()
                    .into(),
            ])
            .unwrap();
        fonts
    }

    fn prose_font_ids(fonts: &AppleTextSystem) -> Vec<(&'static str, FontId)> {
        let mut ids = vec![
            ("Lilex", fonts.font_id(&font("Lilex")).unwrap()),
            (
                "IBM Plex Sans",
                fonts.font_id(&font("IBM Plex Sans")).unwrap(),
            ),
            ("IBM Plex Sans Italic", {
                let mut italic = font("IBM Plex Sans");
                italic.style = gpui::FontStyle::Italic;
                fonts.font_id(&italic).unwrap()
            }),
        ];
        ids.extend(
            SYSTEM_FONTS
                .iter()
                .filter_map(|&name| Some((name, fonts.font_id(&font(name)).ok()?))),
        );
        assert!(ids.len() >= 14, "{ids:?}");
        ids
    }

    /// A line of generated prose: words that kern or form ligatures, capitals that fonts kern
    /// after a space, punctuation, quotes, digits, code, and runs of one to three spaces,
    /// sometimes at the start or the end.
    fn prose_line(rng: &mut XorShift, words: usize) -> String {
        const WORDS: &[&str] = &[
            "the",
            "of",
            "and",
            "to",
            "in",
            "is",
            "that",
            "it",
            "for",
            "on",
            "with",
            "as",
            "office",
            "affinity",
            "flow",
            "waffle",
            "AVATAR",
            "To",
            "Today",
            "Yes",
            "You",
            "Very",
            "Water",
            "With",
            "LTV",
            "Pay",
            "Fly",
            "Just",
            "A",
            "T",
            "Y",
            "V",
            "W",
            "a",
            "(see",
            "below),",
            "e.g.",
            "i.e.,",
            "\"quoted\"",
            "'single'",
            "it's",
            "don't",
            "1,234.5",
            "42%",
            "$10",
            "#3",
            "x+y=z",
            "->",
            "=>",
            "<=",
            "!=",
            "::",
            "--",
            "...",
            "foo_bar()",
            "`code`",
            "[link](url)",
            "*em*",
            "~tilde~",
            "@user",
            "C++",
            "{x}",
            "a/b",
            "|pipe|",
            "^",
            "?",
            "!",
            ";",
            ":",
            "www",
            "fi",
            "ffl",
            "Th",
            "st",
            "ct",
        ];
        let mut line = String::new();
        if rng.below(8) == 0 {
            line.push_str(&" ".repeat(1 + rng.below(3)));
        }
        for ix in 0..words {
            line.push_str(WORDS[rng.below(WORDS.len())]);
            if ix + 1 < words || rng.below(4) == 0 {
                line.push_str(match rng.below(10) {
                    0 => "  ",
                    1 => "   ",
                    _ => " ",
                });
            }
        }
        line
    }

    /// Cut positions of a run of printable ASCII where `cuts` allows them.
    fn cut_positions(text: &str, cuts: u128) -> Vec<usize> {
        let bytes = text.as_bytes();
        (1..bytes.len())
            .filter(|&ix| {
                bytes[ix - 1] == b' ' && bytes[ix] != b' ' && cuts & (1 << (bytes[ix] - b' ')) != 0
            })
            .collect()
    }

    #[test]
    fn test_space_cuts_refuse_spaces_that_kern() {
        let fonts = fonts_with_bundled();
        let ids = prose_font_ids(&fonts);
        let bit = |byte: u8| 1u128 << (byte - b' ');
        let mut state = fonts.0.write();
        for size in [11., 14., 24.] {
            for &(name, font_id) in &ids {
                let cuts = state.space_cuts(font_id, px(size));
                assert_eq!(cuts & !ALL_SPACE_CUTS, 0, "{name} {size}");
                let refused = (b'!'..=b'~')
                    .filter(|&byte| cuts & bit(byte) == 0)
                    .map(char::from)
                    .collect::<String>();
                let must_refuse = match name {
                    "Helvetica" | "Arial" => "ATY",
                    "Times" => "ATVWY",
                    "Palatino" => "AY",
                    _ => "",
                };
                for byte in must_refuse.bytes() {
                    assert_eq!(cuts & bit(byte), 0, "{name} {size}: refuses {refused:?}");
                }
                match name {
                    "Lilex"
                    | "IBM Plex Sans"
                    | "IBM Plex Sans Italic"
                    | "Menlo"
                    | ".SystemUIFont"
                    | "Helvetica Neue"
                    | "Georgia" => {
                        assert_eq!(cuts, ALL_SPACE_CUTS, "{name} {size}: refuses {refused:?}")
                    }
                    // Kerned capitals take only their neighbors in the probe along.
                    "Helvetica" | "Arial" | "Times" | "Palatino" => {
                        assert!(refused.len() <= 8, "{name} {size}: refuses {refused:?}")
                    }
                    _ => {}
                }
            }
        }
        let probed = state.space_cuts.len();
        assert_eq!(probed, 3 * ids.len());
        state.space_cuts(ids[0].1, px(11.));
        assert_eq!(state.space_cuts.len(), probed);
        for step in probed..MAX_SIZED_FONTS {
            state
                .space_cuts
                .insert((FontId(usize::MAX), step as u32), 0);
        }
        state.space_cuts(ids[0].1, px(10.5));
        assert_eq!(state.space_cuts.len(), 1);

        // Three passes of about a hundred words, each word alone and all in one line.
        let lines = state.stats.probe_lines;
        state.space_cuts(ids[0].1, px(12.5));
        assert_eq!(state.stats.probe_lines - lines, 315);
    }

    #[test]
    fn test_space_cuts_split_runs_into_pieces_shaped_alone() {
        let fonts = fonts_with_bundled();
        let ids = prose_font_ids(&fonts);
        let mut state = fonts.0.write();
        let mut rng = XorShift(0x9e37_79b9_7f4a_7c15);
        let mut tested_cuts = 0;
        for &(name, font_id) in &ids {
            for size in [9., 11., 13.5, f32::next_up(14.), 16., 24., 32.] {
                let cuts = state.space_cuts(font_id, px(size));
                for _ in 0..12 {
                    let words = 1 + rng.below(40);
                    let text = prose_line(&mut rng, words);
                    let positions = cut_positions(&text, cuts);
                    tested_cuts += positions.len();
                    let composed =
                        compose_pieces(&mut state, &text, font_id, px(size), &positions, true);
                    let whole = state.probe_glyphs(&text, font_id, px(size), false).unwrap();
                    assert_eq!(
                        composed.as_slice(),
                        whole.as_slice(),
                        "{name} {size}: {text:?}"
                    );

                    // The run as `layout_line` lays it out whole, at the running sums.
                    let layout = state.layout_whole_line(
                        &text,
                        px(size),
                        &[FontRun {
                            font_id,
                            len: text.len(),
                        }],
                        None,
                    );
                    let mut x = 0.0f64;
                    let glyphs = layout
                        .runs
                        .iter()
                        .flat_map(|run| run.glyphs.iter().map(move |glyph| (run.font_id, glyph)));
                    assert_eq!(glyphs.clone().count(), composed.len());
                    for ((font_id, glyph), expected) in glyphs.zip(&composed) {
                        assert_eq!(
                            (font_id, glyph.id, glyph.index, f32::from(glyph.position.x)),
                            (
                                expected.font_id,
                                GlyphId(expected.id as u32),
                                expected.index,
                                x as f32
                            ),
                            "{name} {size}: {text:?}"
                        );
                        x += f64::from_bits(expected.advance);
                    }
                }
            }
        }
        assert!(tested_cuts > 20_000, "{tested_cuts} cuts tested");
    }

    /// The glyphs of a run of text in one font laid end to end from pieces cut at `cuts`,
    /// each shaped on its own, after a space if `after_space` and it is not the first.
    fn compose_pieces(
        state: &mut super::AppleTextSystemState,
        text: &str,
        font_id: FontId,
        font_size: Pixels,
        cuts: &[usize],
        after_space: bool,
    ) -> Vec<super::ProbeGlyph> {
        let mut glyphs = Vec::new();
        let mut start = 0;
        for &end in cuts.iter().chain([&text.len()]) {
            let piece = state
                .probe_glyphs(
                    &text[start..end],
                    font_id,
                    font_size,
                    after_space && start > 0,
                )
                .unwrap();
            glyphs.extend(piece.into_iter().map(|glyph| super::ProbeGlyph {
                index: glyph.index + start,
                ..glyph
            }));
            start = end;
        }
        glyphs
    }

    #[test]
    fn test_layout_line_from_cut_runs_matches_whole_line() {
        let fonts = fonts_with_bundled();
        let ids = prose_font_ids(&fonts);
        let mut state = fonts.0.write();
        let mut rng = XorShift(0x0123_4567_89ab_cdef);
        let mut max_width_error = 0.0f64;
        let mut check = |state: &mut super::AppleTextSystemState,
                         text: &str,
                         runs: &[FontRun],
                         font_size: Pixels,
                         name: &str| {
            let layout = state.layout_line(text, font_size, runs);
            let whole = state.layout_whole_line(text, font_size, runs, None);
            assert_layouts_equal(&layout, &whole, &|| {
                format!("{name} {font_size:?}: {text:?} in runs {runs:?}")
            });
            if let [run] = runs {
                max_width_error = max_width_error.max(width_error(state, text, run, font_size));
            }
        };
        for (font_ix, &(name, font_id)) in ids.iter().enumerate() {
            for size in [9., 11., 13.5, 14., 16., 24., 32.] {
                let font_size = px(size);
                // A paragraph that grows by a word or a few at a time, as it streams in.
                let mut text = String::new();
                for _ in 0..16 {
                    let words = 1 + rng.below(3);
                    let more = prose_line(&mut rng, words);
                    if text.len() + more.len() > MAX_RUN_LAYOUT_LINE_LEN {
                        text.clear();
                    }
                    text.push_str(&more);
                    let run = FontRun {
                        font_id,
                        len: text.len(),
                    };
                    check(&mut state, &text, &[run], font_size, name);
                }
                // Lines of words seen before, in one to four runs of this and other fonts.
                for _ in 0..8 {
                    let words = 4 + rng.below(60);
                    let mut text = prose_line(&mut rng, words);
                    text.truncate(MAX_RUN_LAYOUT_LINE_LEN);
                    let mut boundaries = (0..rng.below(4))
                        .map(|_| rng.below(text.len()))
                        .filter(|&ix| ix > 0)
                        .collect::<Vec<_>>();
                    boundaries.sort_unstable();
                    boundaries.dedup();
                    boundaries.push(text.len());
                    let mut start = 0;
                    let runs = boundaries
                        .iter()
                        .map(|&end| {
                            let len = end - start;
                            start = end;
                            let other = ids[(font_ix + 1 + rng.below(3)) % ids.len()].1;
                            FontRun {
                                font_id: if rng.below(2) == 0 { font_id } else { other },
                                len,
                            }
                        })
                        .collect::<Vec<_>>();
                    check(&mut state, &text, &runs, font_size, name);
                }
            }
        }
        let stats = state.stats;
        assert!(stats.composed_cut_lines > 3000, "{stats:?}");
        assert!(stats.width_fallbacks < 10, "{stats:?}");
        assert_eq!(stats.distrusted_cuts, 0, "{stats:?}");
        assert!(max_width_error < 0.25, "{max_width_error}");
    }

    #[test]
    fn test_layout_line_shapes_only_the_tail_of_streamed_prose() {
        let fonts = fonts_with_bundled();
        let words = [
            "the",
            "layout",
            "cache",
            "keeps",
            "each",
            "word",
            "it",
            "has",
            "shaped,",
            "so",
            "a",
            "paragraph",
            "that",
            "grows",
            "at",
            "its",
            "end",
            "shapes",
            "only",
            "what",
            "is",
            "new.",
            "Today",
            "You",
            "Are",
            "To",
            "(see",
            "below)",
            "\"quoted\"",
            "1,234",
            "AVATAR",
            "Yes,",
            "office",
            "affinity",
            "e.g.",
            "x+y=z",
            "->",
            "Water",
        ];
        for name in [
            "IBM Plex Sans",
            "Helvetica",
            "Times",
            ".SystemUIFont",
            "Lilex",
        ] {
            let font_id = fonts.font_id(&font(name)).unwrap();
            let mut state = fonts.0.write();
            let mut text = String::from("Streaming");
            for step in 0..400 {
                text.push(' ');
                text.push_str(words[(step * 7 + step / 5) % words.len()]);
                let runs = [FontRun {
                    font_id,
                    len: text.len(),
                }];
                let shapes = state.stats.core_text_lines;
                let layout = state.layout_line(&text, px(15.), &runs);
                let shapes = state.stats.core_text_lines - shapes;
                let whole = state.layout_whole_line(&text, px(15.), &runs, None);
                assert_layouts_equal(&layout, &whole, &|| format!("{name} step {step}: {text:?}"));
                if step > 0 {
                    assert!(shapes <= 1, "{name} step {step}: {shapes} lines shaped");
                }
            }
            assert!(text.len() > 4 * MAX_RUN_LAYOUT_LINE_LEN);
            assert!(
                state.stats.composed_cut_lines >= 390,
                "{name}: {:?}",
                state.stats
            );
            assert_eq!(state.stats.width_fallbacks, 0, "{name}: {:?}", state.stats);
            assert_eq!(state.stats.distrusted_cuts, 0, "{name}: {:?}", state.stats);
            state.stats = Default::default();
        }
    }

    /// An animated font size, or a pinch zoom, lays out every paragraph once at each size,
    /// which pieces can't pay for: probe included, that must shape no more CoreText lines
    /// than laying each paragraph out whole, as before runs were cut, and cache no pieces.
    #[test]
    fn test_layout_line_at_ever_new_sizes_shapes_no_more_than_whole_lines() {
        let fonts = fonts_with_bundled();
        let mut rng = XorShift(0x5eed_1234_5678_9abc);
        // Paragraphs under and over `MAX_RUN_LAYOUT_LINE_LEN`.
        let paragraphs = [12, 40, 70, 120, 200]
            .map(|words| prose_line(&mut rng, words))
            .to_vec();
        assert!(paragraphs[0].len() < MAX_RUN_LAYOUT_LINE_LEN);
        assert!(paragraphs[4].len() > 2 * MAX_RUN_LAYOUT_LINE_LEN);
        let sizes = (0..60)
            .map(|step| 12. + step as f32 * 0.25)
            .collect::<Vec<_>>();
        for name in ["IBM Plex Sans", "Helvetica", ".SystemUIFont"] {
            let font_id = fonts.font_id(&font(name)).unwrap();
            let mut state = fonts.0.write();
            let mut lines = 0;
            let mut calls = 0;
            for &size in &sizes {
                for paragraph in &paragraphs {
                    let runs = [FontRun {
                        font_id,
                        len: paragraph.len(),
                    }];
                    let before = state.stats.core_text_lines + state.stats.probe_lines;
                    let layout = state.layout_line(paragraph, px(size), &runs);
                    lines += state.stats.core_text_lines + state.stats.probe_lines - before;
                    calls += 1;
                    let whole = state.layout_whole_line(paragraph, px(size), &runs, None);
                    assert_layouts_equal(&layout, &whole, &|| format!("{name} {size}"));
                }
            }
            // Laid out whole, every paragraph is one CoreText line.
            assert!(
                lines <= calls,
                "{name}: {lines} lines for {calls} paragraphs"
            );
            assert!(
                state.run_layouts.len() <= calls,
                "{name}: {} cached pieces",
                state.run_layouts.len()
            );

            // A size visited again, as `font-zoom` cycles them, finds the paragraphs that fit
            // the cache cached whole.
            for &size in &sizes[sizes.len() - 1..] {
                for paragraph in &paragraphs[..3] {
                    let runs = [FontRun {
                        font_id,
                        len: paragraph.len(),
                    }];
                    let before = state.stats.core_text_lines + state.stats.probe_lines;
                    state.layout_line(paragraph, px(size), &runs);
                    let lines = state.stats.core_text_lines + state.stats.probe_lines - before;
                    assert_eq!(lines, 0, "{name} {size}: {paragraph:?}");
                }
            }

            // A paragraph edited at its start, as one typed into, is still cut into pieces
            // once it was seen before, so that it shapes only the piece that changed.
            let mut text = paragraphs[3].clone();
            let composed = state.stats.composed_cut_lines;
            for step in 0..20 {
                text.insert_str(0, ["To ", "the ", "a "][step % 3]);
                let runs = [FontRun {
                    font_id,
                    len: text.len(),
                }];
                state.layout_line(&text, px(15.), &runs);
            }
            assert!(
                state.stats.composed_cut_lines - composed >= 17,
                "{name}: {:?}",
                state.stats
            );
        }
    }

    #[test]
    fn test_lowest_bit_exponent() {
        use super::lowest_bit_exponent;
        assert_eq!(lowest_bit_exponent(0.0), i32::MAX);
        assert_eq!(lowest_bit_exponent(1.0), 0);
        assert_eq!(lowest_bit_exponent(-6.0), 1);
        assert_eq!(lowest_bit_exponent(15.0 * 1139.0 / 2048.0), -11);
        assert_eq!(lowest_bit_exponent(f64::MIN_POSITIVE), -1022);
        assert_eq!(lowest_bit_exponent(f64::from_bits(1)), -1074);
        assert!(lowest_bit_exponent(0.1) < -50);
    }

    #[test]
    fn test_layout_line_lays_out_long_lines_of_long_pieces_whole() {
        let fonts = AppleTextSystem::new();
        let font_id = fonts.font_id(&font("Menlo")).unwrap();
        let mut state = fonts.0.write();
        let minified = "a=[1,2,3].map(x=>x*2).filter(Boolean);".repeat(16);
        for text in [
            minified.clone(),
            format!("{minified} {minified}"),
            format!("short words then {minified}"),
        ] {
            let runs = [FontRun {
                font_id,
                len: text.len(),
            }];
            let cached = state.run_layouts.len();
            let layout = state.layout_line(&text, px(13.), &runs);
            assert_eq!(state.run_layouts.len(), cached, "{text}");
            let whole = state.layout_whole_line(&text, px(13.), &runs, None);
            assert_layouts_equal(&layout, &whole, &|| text.clone());
        }
        // The same line cut into short runs is laid out from them.
        let text = minified;
        let runs = text
            .as_bytes()
            .chunks(20)
            .map(|chunk| FontRun {
                font_id,
                len: chunk.len(),
            })
            .collect::<Vec<_>>();
        state.layout_line(&text, px(13.), &runs);
        assert!(state.run_layouts.len() > 10);
        let layout = state.layout_line(&text, px(13.), &runs);
        let whole = state.layout_whole_line(&text, px(13.), &runs, None);
        assert_layouts_equal(&layout, &whole, &|| text.clone());
    }

    /// How far CoreText's width of a run laid out alone is from the running sum of its
    /// advances, as a fraction of the error that `compose_line` allows for it.
    fn width_error(
        state: &mut super::AppleTextSystemState,
        text: &str,
        run: &FontRun,
        font_size: Pixels,
    ) -> f64 {
        let line = state.line_alone(text, run.font_id, font_size, false);
        let (mut sum, mut magnitude, mut count) = (0.0f64, 0.0f64, 0);
        for glyph_run in line.glyph_runs().iter() {
            let mut advances = vec![
                core_graphics::geometry::CGSize::new(0., 0.);
                glyph_run.glyph_count() as usize
            ];
            // SAFETY: `advances` has room for every glyph of the run.
            unsafe {
                super::CTRunGetAdvances(
                    glyph_run.as_concrete_TypeRef(),
                    core_foundation::base::CFRange::init(0, 0),
                    advances.as_mut_ptr(),
                );
            }
            for advance in advances {
                sum += advance.width;
                magnitude += advance.width.abs();
                count += 1;
            }
        }
        let error = 4.0 * (count + 1) as f64 * f64::EPSILON * magnitude;
        (line.get_typographic_bounds().width - sum).abs() / error
    }

    /// The two ways a piece cut from a run can differ from the run, which the probe and
    /// shaping pieces after a space are there for.
    #[test]
    fn test_space_cuts_guard_against_kerning_and_word_starts() {
        let fonts = AppleTextSystem::new();
        let mut state = fonts.0.write();
        drop(state);
        let helvetica = fonts.font_id(&font("Helvetica")).unwrap();
        let zapfino = fonts.font_id(&font("Zapfino")).unwrap();
        state = fonts.0.write();
        let mut compose = |text: &str, font_id, cuts: &[usize], after_space: bool| {
            compose_pieces(&mut state, text, font_id, px(16.), cuts, after_space)
        };

        // Helvetica kerns the space before `A`, so the first piece is narrower in the run.
        let whole = compose("Say A word", helvetica, &[], true);
        assert_ne!(compose("Say A word", helvetica, &[4], true), whole);
        assert_eq!(compose("Say A word", helvetica, &[6], true), whole);
        drop(compose);
        let cuts = state.space_cuts(helvetica, px(16.));
        assert_eq!(cut_positions("Say A word", cuts), [6]);
        let mut compose = |text: &str, font_id, cuts: &[usize], after_space: bool| {
            compose_pieces(&mut state, text, font_id, px(16.), cuts, after_space)
        };

        // Zapfino joins "the" into one glyph after a space, but not at the start of a line.
        let whole = compose("$10 the end", zapfino, &[], true);
        assert_ne!(compose("$10 the end", zapfino, &[4, 8], false), whole);
        assert_eq!(compose("$10 the end", zapfino, &[4, 8], true), whole);
        drop(compose);
        let cuts = state.space_cuts(zapfino, px(16.));
        assert_eq!(cut_positions("$10 the end", cuts), [4, 8]);
    }

    /// Commit Mono picks the glyphs of `->`, `--` and other pairs of punctuation by the
    /// words around them, past the spaces, which a probe of words of one character can't
    /// see: cutting where it allowed sets them wrong. Its probed words come out with other
    /// glyphs in the run than alone, so it isn't cut at all. Commit Mono isn't part of
    /// macOS, so this test only runs where it is installed.
    #[test]
    fn test_space_cuts_probe_words_of_several_characters() {
        let fonts = AppleTextSystem::new();
        let Ok(font_id) = fonts.font_id(&font("CommitMono")) else {
            eprintln!("Commit Mono isn't installed");
            return;
        };
        let mut state = fonts.0.write();
        for size in [11., 14., 24.] {
            // Cuts that words of one character allow, before the digits after `->` and `--`.
            let text = "1 -> 2 -- 3 ++ 4";
            let whole = state.probe_glyphs(text, font_id, px(size), false).unwrap();
            for cut in [5, 10] {
                let composed = compose_pieces(&mut state, text, font_id, px(size), &[cut], true);
                assert_ne!(
                    composed.as_slice(),
                    whole.as_slice(),
                    "{size}: cut at {cut}"
                );
            }
            assert_eq!(state.space_cuts(font_id, px(size)), 0, "{size}");
        }
    }

    /// A font and size that the probe misjudged, here Helvetica allowed a cut before the `A`
    /// it kerns after a space, show it as soon as a piece is cached from two contexts that
    /// shape it differently, and are no longer cut, rather than drawing wrong positions.
    #[test]
    fn test_layout_line_stops_cutting_runs_whose_pieces_differ_in_context() {
        let fonts = AppleTextSystem::new();
        let helvetica = fonts.font_id(&font("Helvetica")).unwrap();
        let mut state = fonts.0.write();
        let size = px(16.);
        state.set_space_cuts(helvetica, size, ALL_SPACE_CUTS);
        let lines = [
            // The piece "Say " is shaped before a kerned `A`, then before `h`, as the line is
            // shaped whole and its pieces cached.
            "I Say A word and I Say hello to you",
            // Composed from cached pieces, this would set "Say " as before `A`.
            "Then I Say hello to you and more",
            "I Say A word, Yes, To you, and I Say hello again",
        ];
        for text in lines {
            let runs = [FontRun {
                font_id: helvetica,
                len: text.len(),
            }];
            let layout = state.layout_line(text, size, &runs);
            let whole = state.layout_whole_line(text, size, &runs, None);
            assert_layouts_equal(&layout, &whole, &|| text.to_string());
        }
        assert_eq!(state.space_cuts[&(helvetica, 16f32.to_bits())], 0);
        assert_eq!(state.stats.distrusted_cuts, 1);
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
    }

    /// A paragraph with more pieces than `run_layouts` holds is laid out whole without
    /// caching its pieces, as before runs were cut, rather than clearing the cache, and so
    /// every other line's runs, each time it is laid out.
    #[test]
    fn test_layout_line_lays_out_paragraphs_too_long_for_the_cache_whole() {
        let fonts = fonts_with_bundled();
        let font_id = fonts.font_id(&font("IBM Plex Sans")).unwrap();
        let mut state = fonts.0.write();
        let label = "A label that other lines share";
        let label_runs = [FontRun {
            font_id,
            len: label.len(),
        }];
        state.layout_line(label, px(15.), &label_runs);

        // Some 3600 different words, and a few streamed after them.
        let mut text = (0..3600)
            .map(|ix| format!("word{ix}"))
            .collect::<Vec<_>>()
            .join(" ");
        for step in 0..6 {
            text.push_str([" more", " and", " then"][step % 3]);
            let runs = [FontRun {
                font_id,
                len: text.len(),
            }];
            let (lines, clears) = (state.stats.core_text_lines, state.stats.run_layout_clears);
            let layout = state.layout_line(&text, px(15.), &runs);
            assert_eq!(state.stats.core_text_lines - lines, 1, "step {step}");
            assert_eq!(state.stats.run_layout_clears, clears, "step {step}");
            if step == 5 {
                let whole = state.layout_whole_line(&text, px(15.), &runs, None);
                assert_layouts_equal(&layout, &whole, &|| format!("step {step}"));
            }
        }
        assert!(state.space_cuts.contains_key(&(font_id, 15f32.to_bits())));
        let lines = state.stats.core_text_lines;
        state.layout_line(label, px(15.), &label_runs);
        assert_eq!(state.stats.core_text_lines, lines, "the label was evicted");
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

    /// `rasterize_glyph` as it was before it reused sized fonts: a fresh `CTFont`, bitmap
    /// context and buffer for every glyph, and one pixel at a time through
    /// `swap_rgba_pa_to_bgra` for emoji.
    fn rasterize_glyph_reference(
        state: &AppleTextSystemState,
        params: &RenderGlyphParams,
        glyph_bounds: Bounds<DevicePixels>,
    ) -> Result<(Size<DevicePixels>, Vec<u8>)> {
        if glyph_bounds.size.width.0 == 0 || glyph_bounds.size.height.0 == 0 {
            anyhow::bail!("glyph bounds are empty");
        }
        let mut bitmap_size = glyph_bounds.size;
        if params.subpixel_variant.x > 0 {
            bitmap_size.width += DevicePixels(1);
        }
        if params.subpixel_variant.y > 0 {
            bitmap_size.height += DevicePixels(1);
        }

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
        if params.dilation > 0 {
            let luminance = params.dilation as f64 * 0.25;
            cx.set_should_smooth_fonts(true);
            cx.set_gray_fill_color(luminance, 1.0);
        } else {
            cx.set_gray_fill_color(0.0, 1.0);
        }
        state.fonts[params.font_id.0]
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
            for pixel in bytes.chunks_exact_mut(4) {
                swap_rgba_pa_to_bgra(pixel);
            }
        }
        Ok((bitmap_size, bytes))
    }

    /// Glyphs of the bundled fonts, a color font, and the emoji font CoreText falls back to,
    /// with whether each is an emoji.
    fn raster_test_glyphs(fonts: &AppleTextSystem) -> Vec<(FontId, GlyphId, bool)> {
        let mut glyphs = Vec::new();
        for family in ["Lilex", "IBM Plex Sans"] {
            let font_id = fonts.font_id(&font(family)).unwrap();
            for ch in "AaBgjmQ@%&|ÀéŁ{}".chars() {
                if let Some(glyph_id) = fonts.glyph_for_char(font_id, ch) {
                    glyphs.push((font_id, glyph_id, false));
                }
            }
        }
        let color_id = fonts.font_id(&font("GpuiTestColor")).unwrap();
        for ch in "ABC".chars() {
            if let Some(glyph_id) = fonts.glyph_for_char(color_id, ch) {
                glyphs.push((color_id, glyph_id, true));
            }
        }
        let base = fonts.font_id(&font("Lilex")).unwrap();
        let text = "😀🎉❤️🚀";
        let layout = fonts.layout_line(
            text,
            px(14.),
            &[FontRun {
                len: text.len(),
                font_id: base,
            }],
        );
        for run in &layout.runs {
            if run.font_id != base {
                for glyph in &run.glyphs {
                    glyphs.push((run.font_id, glyph.id, true));
                }
            }
        }
        glyphs
    }

    fn fonts_with_raster_fonts() -> AppleTextSystem {
        let fonts = fonts_with_bundled();
        fonts
            .add_fonts(vec![
                include_bytes!("../../gpui/test_fonts/GpuiTestColor.ttf")
                    .as_slice()
                    .into(),
            ])
            .unwrap();
        fonts
    }

    #[test]
    fn test_rasterize_glyph_matches_fresh_fonts_and_contexts() {
        let fonts = fonts_with_raster_fonts();
        let glyphs = raster_test_glyphs(&fonts);
        assert!(glyphs.iter().any(|glyph| glyph.2));
        let mut compared = 0;
        // Each size twice, so that glyphs are drawn with a font made for an earlier glyph.
        for font_size in [9.0f32, 13.5, 16.0, 13.5, 31.25, 9.0] {
            for scale_factor in [1.0f32, 2.0] {
                for &(font_id, glyph_id, is_emoji) in &glyphs {
                    for (x, dilation) in [(0u8, 0u8), (1, 0), (3, 2), (2, 4)] {
                        let params = RenderGlyphParams {
                            font_id,
                            glyph_id,
                            font_size: px(font_size),
                            subpixel_variant: gpui::point(x, if x == 3 { 1 } else { 0 }),
                            scale_factor,
                            is_emoji,
                            subpixel_rendering: false,
                            dilation,
                        };
                        let state = fonts.0.read();
                        let bounds = state.raster_bounds(&params);
                        let Ok(bounds) = bounds else { continue };
                        let expected = rasterize_glyph_reference(&state, &params, bounds);
                        let actual = state.rasterize_glyph(&params, bounds);
                        match (expected, actual) {
                            (Ok(expected), Ok(actual)) => {
                                assert_eq!(expected.0, actual.0, "{params:?}");
                                assert!(expected.1 == actual.1, "{params:?}");
                                compared += 1;
                            }
                            (Err(_), Err(_)) => {}
                            _ => panic!("only one of them failed for {params:?}"),
                        }
                    }
                }
            }
        }
        assert!(compared > 1000, "{compared}");
    }

    #[test]
    fn test_rasterize_glyph_bounds_its_fonts() {
        let fonts = fonts_with_raster_fonts();
        let font_id = fonts.font_id(&font("Lilex")).unwrap();
        let glyph_id = fonts.glyph_for_char(font_id, 'a').unwrap();
        let state = fonts.0.read();
        for step in 0..MAX_SIZED_FONTS * 2 + 10 {
            let params = RenderGlyphParams {
                font_id,
                glyph_id,
                font_size: px(10.0 + step as f32 * 0.01),
                subpixel_variant: gpui::point(0, 0),
                scale_factor: 2.0,
                is_emoji: false,
                subpixel_rendering: false,
                dilation: 0,
            };
            let bounds = state.raster_bounds(&params).unwrap();
            state.rasterize_glyph(&params, bounds).unwrap();
            assert!(state.raster_fonts.lock().len() <= MAX_SIZED_FONTS);
        }
    }

    impl AppleTextSystemState {
        /// `load_family` as it was before faces were prepared lazily: every face has its
        /// features applied before the checks that decide which faces are kept.
        pub(super) fn load_family_eager(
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
                self.fonts.push(font);
            }
            Ok(font_ids)
        }
    }

    fn prepared_faces(fonts: &AppleTextSystem) -> usize {
        fonts
            .0
            .read()
            .fonts
            .0
            .iter()
            .filter(|face| face.prepared.get().is_some())
            .count()
    }

    /// The resolved font's identity: PostScript name, metrics, properties and the
    /// descriptor with the features and fallbacks applied to it.
    fn describe_font(fonts: &AppleTextSystem, font_id: FontId) -> String {
        let state = fonts.0.read();
        let face = &state.fonts[font_id.0];
        let description = format!(
            "{font_id:?} {:?} {:?} {:?} {:?} {}",
            face.postscript_name(),
            fonts.font_metrics(font_id),
            face.properties(),
            face.native_font().copy_descriptor(),
            state.is_emoji(font_id),
        );
        // Drop the descriptor's address, which differs between two loads of the same font.
        let mut without_addresses = String::new();
        let mut rest = description.as_str();
        while let Some(start) = rest.find("0x") {
            without_addresses.push_str(&rest[..start]);
            rest = rest[start + 2..].trim_start_matches(|c: char| c.is_ascii_hexdigit());
        }
        without_addresses.push_str(rest);
        without_addresses
    }

    fn resolution_families(fonts: &AppleTextSystem) -> Vec<String> {
        let mut families: Vec<String> = [
            ".SystemUIFont",
            "Helvetica Neue",
            "Helvetica",
            "Menlo",
            "Courier New",
            "Times New Roman",
            "Avenir Next",
            "Apple Color Emoji",
            "Lilex",
            "IBM Plex Sans",
            "GpuiTestColor",
            "Not An Installed Family",
        ]
        .into_iter()
        .map(String::from)
        .collect();
        let mut installed = fonts.all_font_names();
        installed.sort();
        installed.dedup();
        let stride = (installed.len() / 40).max(1);
        families.extend(installed.into_iter().step_by(stride));
        families
    }

    #[test]
    fn test_lazy_faces_resolve_the_fonts_eager_faces_do() {
        let lazy = fonts_with_raster_fonts();
        let eager = fonts_with_raster_fonts();
        eager.0.write().eager_faces = true;
        let with_features = FontFeatures(Arc::new(vec![("ss01".into(), 1), ("calt".into(), 0)]));
        let feature_sets = [FontFeatures::default(), with_features];
        let fallback_sets = [
            None,
            Some(FontFallbacks::from_fonts(vec!["Menlo".to_string()])),
        ];
        let mut resolved = 0;
        for family in resolution_families(&lazy) {
            for features in &feature_sets {
                for fallbacks in &fallback_sets {
                    for weight in [100., 300., 400., 500., 600., 700., 900.] {
                        for style in [
                            gpui::FontStyle::Normal,
                            gpui::FontStyle::Italic,
                            gpui::FontStyle::Oblique,
                        ] {
                            let mut requested = font(family.clone());
                            requested.features = features.clone();
                            requested.fallbacks = fallbacks.clone();
                            requested.weight = gpui::FontWeight(weight);
                            requested.style = style;
                            match (lazy.font_id(&requested), eager.font_id(&requested)) {
                                (Ok(lazy_id), Ok(eager_id)) => {
                                    assert_eq!(
                                        describe_font(&lazy, lazy_id),
                                        describe_font(&eager, eager_id),
                                        "{requested:?}"
                                    );
                                    resolved += 1;
                                }
                                (Err(_), Err(_)) => {}
                                (lazy_result, eager_result) => panic!(
                                    "{requested:?}: lazy {lazy_result:?}, eager {eager_result:?}"
                                ),
                            }
                        }
                    }
                }
            }
        }
        assert!(resolved > 1000, "{resolved}");
        // The same faces were kept in the same order, whether or not they were prepared.
        let (lazy_state, eager_state) = (lazy.0.read(), eager.0.read());
        assert_eq!(lazy_state.fonts.len(), eager_state.fonts.len());
        for ix in 0..lazy_state.fonts.len() {
            assert_eq!(
                lazy_state.fonts[ix].postscript_name(),
                eager_state.fonts[ix].postscript_name()
            );
        }
        assert_eq!(
            lazy_state.font_ids_by_postscript_name.len(),
            eager_state.font_ids_by_postscript_name.len()
        );
    }

    #[test]
    fn test_loading_a_family_prepares_only_the_faces_used() {
        let fonts = fonts_with_raster_fonts();
        let mut requested = font("Helvetica Neue");
        requested.features = FontFeatures(Arc::new(vec![("ss01".into(), 1)]));
        let before = prepared_faces(&fonts);
        let regular = fonts.font_id(&requested).unwrap();
        let loaded = fonts.0.read().fonts.len();
        assert!(loaded > 4, "{loaded}");
        // Choosing the face prepares it; the rest of the family waits.
        let _ = fonts.font_metrics(regular);
        assert_eq!(prepared_faces(&fonts), before + 1);
        requested.weight = gpui::FontWeight::BOLD;
        let bold = fonts.font_id(&requested).unwrap();
        assert_ne!(regular, bold);
        let _ = fonts.font_metrics(bold);
        assert_eq!(prepared_faces(&fonts), before + 2);

        // A font found by shaping resolves to the face the family loaded, prepared or not.
        let postscript_name = {
            let state = fonts.0.read();
            let unused = (0..state.fonts.len())
                .find(|&ix| state.fonts.0[ix].prepared.get().is_none())
                .expect("a face that is not prepared");
            state.fonts.0[unused]
                .with_font(|font| font.postscript_name())
                .unwrap()
        };
        let unused_id = {
            let mut state = fonts.0.write();
            let ct_font = core_text::font::new_from_name(&postscript_name, 12.).unwrap();
            state.id_for_native_font(ct_font)
        };
        assert_eq!(
            fonts.0.read().fonts[unused_id.0].postscript_name().unwrap(),
            postscript_name
        );
        assert_eq!(fonts.0.read().fonts.len(), loaded);
    }
}
