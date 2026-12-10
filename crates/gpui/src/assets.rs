use crate::{
    DevicePixels, MAX_SVG_RASTER_SIZE, ParsedSvg, Pixels, Result, SMOOTH_SVG_SCALE_FACTOR,
    SharedString, Size, SvgSize, size,
};
use smallvec::SmallVec;

use image::{Delay, Frame};
use std::{
    borrow::Cow,
    fmt,
    hash::Hash,
    sync::atomic::{AtomicUsize, Ordering::SeqCst},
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
    /// An SVG that `img()` loaded, kept parsed and rasterized at the size each paint needs.
    Vector(VectorImage),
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

    /// An image that keeps `svg` as a vector and rasterizes it at the size it is painted.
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
    /// Returns `None` for an SVG that `img()` loaded: GPUI keeps it as a vector and rasterizes
    /// it at the size it is painted, so it has no pixels to borrow.
    #[deprecated(
        note = "returns None for images that GPUI keeps without pixels; use `RenderImage::pixels`"
    )]
    pub fn as_bytes(&self, frame_index: usize) -> Option<&[u8]> {
        match &self.data {
            ImageData::Frames(frames) => frames
                .get(frame_index)
                .map(|frame| frame.buffer().as_raw().as_slice()),
            ImageData::Vector(_) => None,
        }
    }

    /// The BGRA pixels of a frame, at [`Self::size`].
    ///
    /// Borrows the pixels the image was created with. An SVG that `img()` loaded is kept as
    /// a vector, so it is rasterized for this call.
    pub fn pixels(&self, frame_index: usize) -> Option<Cow<'_, [u8]>> {
        match &self.data {
            ImageData::Frames(frames) => frames
                .get(frame_index)
                .map(|frame| Cow::Borrowed(frame.buffer().as_raw().as_slice())),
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
            ImageData::Vector(vector) if frame_index == 0 => vector.size,
            ImageData::Vector(_) => Size::default(),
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
            ImageData::Vector(_) if frame_index == 0 => Delay::from_numer_denom_ms(0, 1),
            ImageData::Vector(_) => missing_frame,
        }
    }

    /// Get the number of frames for this image.
    pub fn frame_count(&self) -> usize {
        match &self.data {
            ImageData::Frames(frames) => frames.len(),
            ImageData::Vector(_) => 1,
        }
    }

    /// The atlas tile to paint `frame_index` with when the image covers `painted_size` device
    /// pixels. A vector image gets a raster of its own for each scale step it is painted at;
    /// any other image has one tile per frame, whatever its painted size.
    pub(crate) fn raster(&self, frame_index: usize, painted_size: Size<f32>) -> ImageRaster {
        match &self.data {
            ImageData::Vector(vector) => {
                let intrinsic = vector.svg.intrinsic_size();
                let scale = (painted_size.width / intrinsic.width)
                    .max(painted_size.height / intrinsic.height);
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
                let step = step.max(min_step).min(max_step);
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
            ImageData::Frames(_) => ImageRaster {
                params: RenderImageParams {
                    image_id: self.id,
                    frame_index,
                },
                size: self.size(frame_index),
                scale: 1.,
            },
        }
    }

    /// The pixels to upload for `raster`, as [`Self::raster`] returned it.
    pub(crate) fn raster_bytes(&self, raster: &ImageRaster) -> Result<Option<Cow<'_, [u8]>>> {
        match &self.data {
            ImageData::Frames(frames) => Ok(frames
                .get(raster.params.frame_index)
                .map(|frame| Cow::Borrowed(frame.buffer().as_raw().as_slice()))),
            ImageData::Vector(vector) => {
                let (size, bytes) = vector
                    .svg
                    .rasterize_bgra(SvgSize::ScaleFactor(raster.scale))?;
                debug_assert_eq!(size, raster.size);
                Ok(Some(Cow::Owned(bytes)))
            }
        }
    }

    /// Whether a frame index in an atlas key belongs to this image's frame `frame_index`.
    #[cfg(any(test, feature = "test-support"))]
    pub(crate) fn is_raster_of_frame(&self, raster_frame_index: usize, frame_index: usize) -> bool {
        match &self.data {
            ImageData::Frames(_) => raster_frame_index == frame_index,
            ImageData::Vector(_) => frame_index == 0 && raster_frame_index & VECTOR_RASTER_KEY != 0,
        }
    }
}

impl fmt::Debug for RenderImage {
    fn fmt(&self, f: &mut fmt::Formatter<'_>) -> fmt::Result {
        let size = match &self.data {
            ImageData::Frames(frames) => frames.first().map(|f| f.buffer().dimensions()),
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
