use crate::{
    App, DevicePixels, EntityId, MAX_SVG_RASTER_SIZE, ParsedSvg, Pixels, Result,
    SMOOTH_SVG_SCALE_FACTOR, SharedString, Size, SvgSize, size,
};
use parking_lot::Mutex;
use smallvec::SmallVec;

use image::{Delay, Frame};
use std::{
    borrow::Cow,
    fmt,
    hash::Hash,
    sync::{
        Arc,
        atomic::{AtomicBool, AtomicUsize, Ordering::SeqCst},
    },
};

/// A source of assets for this app to use.
pub trait AssetSource: 'static + Send + Sync {
    /// Load the given asset from the source path.
    fn load(&self, path: &str) -> Result<Option<Cow<'static, [u8]>>>;

    /// List the assets at the given path.
    fn list(&self, path: &str) -> Result<Vec<SharedString>>;
}

impl AssetSource for () {
    fn load(&self, _path: &str) -> Result<Option<Cow<'static, [u8]>>> {
        Ok(None)
    }

    fn list(&self, _path: &str) -> Result<Vec<SharedString>> {
        Ok(vec![])
    }
}

/// A unique identifier for the image cache
#[derive(Copy, Clone, Debug, Eq, PartialEq, Ord, PartialOrd, Hash)]
pub struct ImageId(pub usize);

#[derive(PartialEq, Eq, Hash, Clone, Copy)]
#[expect(missing_docs)]
pub struct RenderImageParams {
    pub image_id: ImageId,
    pub frame_index: usize,
}

/// A cached and processed image, in BGRA format
pub struct RenderImage {
    /// The ID associated with this image
    pub id: ImageId,
    /// The scale factor of this image on render.
    pub(crate) scale_factor: f32,
    data: ImageData,
}

enum ImageData {
    /// Pixels the image was created with, kept for as long as the image lives.
    Frames(SmallVec<[Frame; 1]>),
    /// A still image that `img()` decoded, whose pixels are dropped once they are in an atlas
    /// and decoded again from what it was loaded from when an atlas needs them again.
    Decoded(DecodedImage),
    /// An SVG that `img()` loaded, kept parsed and rasterized at the size each paint needs, up
    /// to the window's pixels.
    Vector(VectorImage),
}

/// Decodes an image again: returns its frames, as it did when the image was loaded.
pub(crate) type DecodeFrames = Box<dyn Fn() -> Result<SmallVec<[Frame; 1]>> + Send + Sync>;

struct DecodedImage {
    size: Size<DevicePixels>,
    /// The pixels decoded on load, until the first upload to an atlas takes them.
    pixels: Mutex<Option<Vec<u8>>>,
    decode: DecodeFrames,
    /// Set when decoding again failed, so a paint that cannot get the pixels gives up quietly
    /// instead of decoding and logging in every frame.
    decode_failed: AtomicBool,
    /// While the pixels are decoded again in the background, the views to notify when they
    /// are back; `None` when no decode is under way.
    waiting_views: Mutex<Option<SmallVec<[EntityId; 2]>>>,
}

impl DecodedImage {
    /// Decodes the pixels again, checking that they are still the size the image was loaded at.
    fn decode_again(&self) -> Result<Vec<u8>> {
        let frame = (self.decode)()?
            .into_iter()
            .next()
            .ok_or_else(|| anyhow::anyhow!("decoding the image again produced no frame"))?;
        let (width, height) = frame.buffer().dimensions();
        anyhow::ensure!(
            size(DevicePixels::from(width), DevicePixels::from(height)) == self.size,
            "decoding the image again produced {width}x{height} pixels instead of {:?}",
            self.size
        );
        Ok(frame.into_buffer().into_raw())
    }
}

struct VectorImage {
    svg: ParsedSvg,
    /// What [`RenderImage::size`] reports: the size the SVG had when it was rasterized at
    /// [`SMOOTH_SVG_SCALE_FACTOR`] times its own size on load, before it was kept as a vector.
    size: Size<DevicePixels>,
}

/// Vector rasters are keyed by their scale, in steps of a fraction of an octave, so a paint at
/// a new size reuses a raster at most this fraction larger and a resize rasterizes again only
/// when it crosses a step.
const VECTOR_RASTER_STEPS_PER_OCTAVE: f32 = 8.;
const VECTOR_RASTER_MIN_STEP: i32 = -128;
const VECTOR_RASTER_MAX_STEP: i32 = 127;
/// Marks a [`RenderImageParams::frame_index`] that names a raster of a vector image at one
/// scale step rather than a frame. Vector images have one frame, so the two never collide.
const VECTOR_RASTER_KEY: usize = 1 << (usize::BITS - 1);

/// The atlas tile that paints one frame of an image at one size.
pub(crate) struct ImageRaster {
    pub params: RenderImageParams,
    pub size: Size<DevicePixels>,
    scale: f32,
}

impl PartialEq for RenderImage {
    fn eq(&self, other: &Self) -> bool {
        self.id == other.id
    }
}

impl Eq for RenderImage {}

static NEXT_IMAGE_ID: AtomicUsize = AtomicUsize::new(0);

impl RenderImage {
    /// Create a new image from the given data.
    pub fn new(data: impl Into<SmallVec<[Frame; 1]>>) -> Self {
        Self {
            id: ImageId(NEXT_IMAGE_ID.fetch_add(1, SeqCst)),
            scale_factor: 1.0,
            data: ImageData::Frames(data.into()),
        }
    }

    /// Decodes an image with `decode`. A still image keeps `decode` instead of its pixels once
    /// they are uploaded, and calls it again when an atlas needs them; an animation keeps its
    /// frames, which it needs while it plays.
    pub(crate) fn decode(decode: DecodeFrames) -> Result<Self> {
        let mut frames = decode()?;
        let data = if frames.len() == 1 {
            let frame = frames.pop().expect("one frame");
            let (width, height) = frame.buffer().dimensions();
            ImageData::Decoded(DecodedImage {
                size: size(width.into(), height.into()),
                pixels: Mutex::new(Some(frame.into_buffer().into_raw())),
                decode,
                decode_failed: AtomicBool::new(false),
                waiting_views: Mutex::new(None),
            })
        } else {
            ImageData::Frames(frames)
        };
        Ok(Self {
            id: ImageId(NEXT_IMAGE_ID.fetch_add(1, SeqCst)),
            scale_factor: 1.0,
            data,
        })
    }

    /// An image that keeps `svg` as a vector and rasterizes it at the size it is painted, up to
    /// the window's pixels.
    pub(crate) fn from_svg(svg: ParsedSvg) -> Self {
        let size = svg.raster_size(SvgSize::ScaleFactor(SMOOTH_SVG_SCALE_FACTOR));
        Self {
            id: ImageId(NEXT_IMAGE_ID.fetch_add(1, SeqCst)),
            scale_factor: SMOOTH_SVG_SCALE_FACTOR,
            data: ImageData::Vector(VectorImage { svg, size }),
        }
    }

    /// Convert this image into a byte slice.
    ///
    /// Returns `None` for an image that GPUI decoded, except an animation: one that `img()`
    /// loaded, or that [`crate::Image::use_render_image`] or
    /// [`crate::Image::get_render_image`] returned. GPUI keeps an SVG as a vector and
    /// rasterizes it at the size it is painted, and drops the pixels of a still image once
    /// they are uploaded, so it has no pixels to borrow.
    #[deprecated(
        note = "returns None for images that GPUI keeps without pixels; use `RenderImage::pixels`"
    )]
    pub fn as_bytes(&self, frame_index: usize) -> Option<&[u8]> {
        match &self.data {
            ImageData::Frames(frames) => frames
                .get(frame_index)
                .map(|frame| frame.buffer().as_raw().as_slice()),
            ImageData::Decoded(_) | ImageData::Vector(_) => None,
        }
    }

    /// The BGRA pixels of a frame, at [`Self::size`].
    ///
    /// Borrows the pixels the image was created with. An SVG that `img()` loaded is kept as
    /// a vector, so it is rasterized for this call, and a still image that `img()` loaded is
    /// decoded again if its pixels were dropped after they were uploaded.
    pub fn pixels(&self, frame_index: usize) -> Option<Cow<'_, [u8]>> {
        match &self.data {
            ImageData::Frames(frames) => frames
                .get(frame_index)
                .map(|frame| Cow::Borrowed(frame.buffer().as_raw().as_slice())),
            ImageData::Decoded(_) if frame_index != 0 => None,
            ImageData::Decoded(decoded) => {
                if let Some(pixels) = decoded.pixels.lock().as_ref() {
                    return Some(Cow::Owned(pixels.clone()));
                }
                decoded
                    .decode_again()
                    .map_err(|error| log::error!("failed to decode image again: {error}"))
                    .ok()
                    .map(Cow::Owned)
            }
            ImageData::Vector(vector) => {
                if frame_index != 0 {
                    return None;
                }
                vector
                    .svg
                    .rasterize_bgra(SvgSize::ExactSize(vector.size))
                    .map_err(|error| log::error!("failed to rasterize SVG image: {error}"))
                    .ok()
                    .map(|(_, bytes)| Cow::Owned(bytes))
            }
        }
    }

    /// Get the size of this image, in pixels.
    pub fn size(&self, frame_index: usize) -> Size<DevicePixels> {
        match &self.data {
            ImageData::Frames(frames) => frames
                .get(frame_index)
                .map(|frame| {
                    let (width, height) = frame.buffer().dimensions();
                    size(width.into(), height.into())
                })
                .unwrap_or_default(),
            ImageData::Decoded(decoded) if frame_index == 0 => decoded.size,
            ImageData::Vector(vector) if frame_index == 0 => vector.size,
            ImageData::Decoded(_) | ImageData::Vector(_) => Size::default(),
        }
    }

    /// Get the size of this image, in pixels for display, adjusted for the scale factor.
    pub(crate) fn render_size(&self, frame_index: usize) -> Size<Pixels> {
        self.size(frame_index)
            .map(|v| (v.0 as f32 / self.scale_factor).into())
    }

    /// Get the delay of this frame from the previous
    pub fn delay(&self, frame_index: usize) -> Delay {
        let missing_frame = Delay::from_numer_denom_ms(100, 1);
        match &self.data {
            ImageData::Frames(frames) => frames
                .get(frame_index)
                .map(|frame| frame.delay())
                .unwrap_or(missing_frame),
            ImageData::Decoded(_) | ImageData::Vector(_) if frame_index == 0 => {
                Delay::from_numer_denom_ms(0, 1)
            }
            ImageData::Decoded(_) | ImageData::Vector(_) => missing_frame,
        }
    }

    /// Get the number of frames for this image.
    pub fn frame_count(&self) -> usize {
        match &self.data {
            ImageData::Frames(frames) => frames.len(),
            ImageData::Decoded(_) | ImageData::Vector(_) => 1,
        }
    }

    /// The atlas tile to paint `frame_index` with when the image covers `painted_size` device
    /// pixels. A vector image gets a raster of its own for each scale step it is painted at;
    /// any other image has one tile per frame, whatever its painted size.
    ///
    /// A vector image's raster has at most `max_raster_pixels` pixels, or the pixels of a
    /// raster at [`SMOOTH_SVG_SCALE_FACTOR`] times its own size if that is more; the GPU
    /// scales it up when it is painted larger.
    pub(crate) fn raster(
        &self,
        frame_index: usize,
        painted_size: Size<f32>,
        max_raster_pixels: f32,
    ) -> ImageRaster {
        match &self.data {
            ImageData::Vector(vector) => {
                let intrinsic = vector.svg.intrinsic_size();
                let scale = (painted_size.width / intrinsic.width)
                    .max(painted_size.height / intrinsic.height);
                // The largest step whose raster has at most `max_raster_pixels`, but never
                // below the size the SVG was rasterized at when it was kept as pixels.
                let max_pixels_scale = (max_raster_pixels / (intrinsic.width * intrinsic.height))
                    .sqrt()
                    .max(SMOOTH_SVG_SCALE_FACTOR);
                let max_pixels_step =
                    (max_pixels_scale.log2() * VECTOR_RASTER_STEPS_PER_OCTAVE).floor();
                // The largest step whose raster is still within the rasterizer's size limit,
                // so steps past it don't make copies of the same capped raster.
                let max_step = ((MAX_SVG_RASTER_SIZE / intrinsic.width.max(intrinsic.height))
                    .log2()
                    * VECTOR_RASTER_STEPS_PER_OCTAVE)
                    .floor();
                // The smallest step whose raster is at least a pixel on each side.
                let min_step = ((1.001 / intrinsic.width.min(intrinsic.height)).log2()
                    * VECTOR_RASTER_STEPS_PER_OCTAVE)
                    .ceil();
                let step = if scale.is_finite() && scale > 0. {
                    // The epsilon keeps a scale that is exactly a step, such as 2.0, on it.
                    (scale.log2() * VECTOR_RASTER_STEPS_PER_OCTAVE - 1e-3).ceil()
                } else {
                    0.
                };
                let step = step.min(max_pixels_step).max(min_step).min(max_step);
                let step = (step as i32).clamp(VECTOR_RASTER_MIN_STEP, VECTOR_RASTER_MAX_STEP);
                let scale = (step as f32 / VECTOR_RASTER_STEPS_PER_OCTAVE).exp2();
                ImageRaster {
                    params: RenderImageParams {
                        image_id: self.id,
                        frame_index: VECTOR_RASTER_KEY | (step - VECTOR_RASTER_MIN_STEP) as usize,
                    },
                    size: vector.svg.raster_size(SvgSize::ScaleFactor(scale)),
                    scale,
                }
            }
            ImageData::Frames(_) | ImageData::Decoded(_) => ImageRaster {
                params: RenderImageParams {
                    image_id: self.id,
                    frame_index,
                },
                size: self.size(frame_index),
                scale: 1.,
            },
        }
    }

    /// The pixels to upload for `raster`, as [`Self::raster`] returned it, or `None` if there
    /// is nothing to paint now. A still image that `img()` decoded hands over the pixels it
    /// holds, keeping none; it has none after an earlier upload took them, until
    /// [`Self::decode_in_background`] brings them back.
    pub(crate) fn raster_bytes(&self, raster: &ImageRaster) -> Result<Option<Cow<'_, [u8]>>> {
        match &self.data {
            ImageData::Frames(frames) => {
                let frame = frames.get(raster.params.frame_index).ok_or_else(|| {
                    anyhow::anyhow!(
                        "image {:?} has no frame {}",
                        self.id,
                        raster.params.frame_index
                    )
                })?;
                Ok(Some(Cow::Borrowed(frame.buffer().as_raw().as_slice())))
            }
            ImageData::Decoded(_) if raster.params.frame_index != 0 => Err(anyhow::anyhow!(
                "image {:?} has no frame {}",
                self.id,
                raster.params.frame_index
            )),
            ImageData::Decoded(decoded) => {
                // Decoding is not done here: this runs on the foreground, and a large image
                // takes hundreds of milliseconds to decode.
                Ok(decoded.pixels.lock().take().map(Cow::Owned))
            }
            ImageData::Vector(vector) => {
                let (size, bytes) = vector
                    .svg
                    .rasterize_bgra(SvgSize::ScaleFactor(raster.scale))?;
                debug_assert_eq!(size, raster.size);
                Ok(Some(Cow::Owned(bytes)))
            }
        }
    }

    /// Whether painting the image needs its pixels decoded again, which an earlier upload
    /// took: [`Self::raster_bytes`] has none to give until [`Self::decode_in_background`]
    /// brings them back.
    pub(crate) fn needs_decode(&self) -> bool {
        match &self.data {
            ImageData::Decoded(decoded) => {
                !decoded.decode_failed.load(SeqCst) && decoded.pixels.lock().is_none()
            }
            ImageData::Frames(_) | ImageData::Vector(_) => false,
        }
    }

    /// Decodes the image's pixels again on the background executor, unless that is already
    /// under way, and notifies `view` once they are back so that it paints the image again.
    /// A decode that fails is logged once, and the image is then not painted.
    pub(crate) fn decode_in_background(self: &Arc<Self>, view: EntityId, cx: &mut App) {
        let ImageData::Decoded(decoded) = &self.data else {
            return;
        };
        {
            let mut waiting_views = decoded.waiting_views.lock();
            if let Some(views) = waiting_views.as_mut() {
                if !views.contains(&view) {
                    views.push(view);
                }
                return;
            }
            *waiting_views = Some(SmallVec::from_elem(view, 1));
        }
        let image = Arc::downgrade(self);
        let decode = cx.background_executor().spawn(async move {
            let image = image.upgrade()?;
            let ImageData::Decoded(decoded) = &image.data else {
                return None;
            };
            match decoded.decode_again() {
                Ok(pixels) => *decoded.pixels.lock() = Some(pixels),
                Err(error) => {
                    log::error!("failed to decode the image again: {error:#}");
                    decoded.decode_failed.store(true, SeqCst);
                }
            }
            decoded.waiting_views.lock().take()
        });
        cx.spawn(async move |cx| {
            if let Some(views) = decode.await {
                cx.update(|cx| {
                    for view in views {
                        cx.notify(view);
                    }
                });
            }
        })
        .detach();
    }

    /// Whether the image holds decoded pixels that it could drop and decode again.
    #[cfg(test)]
    pub(crate) fn holds_decoded_pixels(&self) -> bool {
        match &self.data {
            ImageData::Decoded(decoded) => decoded.pixels.lock().is_some(),
            ImageData::Frames(_) | ImageData::Vector(_) => false,
        }
    }

    /// Whether a frame index in an atlas key names a tile of frame `frame_index`: the frame
    /// itself, or a raster of a vector image, which has one frame.
    #[cfg(any(test, feature = "test-support"))]
    pub(crate) fn is_raster_of_frame(raster_frame_index: usize, frame_index: usize) -> bool {
        raster_frame_index == frame_index
            || (frame_index == 0 && raster_frame_index & VECTOR_RASTER_KEY != 0)
    }
}

impl fmt::Debug for RenderImage {
    fn fmt(&self, f: &mut fmt::Formatter<'_>) -> fmt::Result {
        let size = match &self.data {
            ImageData::Frames(frames) => frames.first().map(|f| f.buffer().dimensions()),
            ImageData::Decoded(decoded) => {
                Some((decoded.size.width.0 as u32, decoded.size.height.0 as u32))
            }
            ImageData::Vector(vector) => {
                Some((vector.size.width.0 as u32, vector.size.height.0 as u32))
            }
        };
        f.debug_struct("ImageData")
            .field("id", &self.id)
            .field("size", &size)
            .finish()
    }
}

#[cfg(test)]
mod tests {
    use super::*;
    use smallvec::SmallVec;

    #[test]
    fn empty_render_image_does_not_panic() {
        let image = RenderImage::new(SmallVec::new());
        assert_eq!(image.frame_count(), 0);
        assert_eq!(image.size(0), Size::default());
        assert_eq!(image.pixels(0), None);
        assert_eq!(image.render_size(0), Size::default());
        assert_eq!(image.delay(0), Delay::from_numer_denom_ms(100, 1));
        let _ = format!("{image:?}");
    }
}
