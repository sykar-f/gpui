// todo("windows"): remove
#![cfg_attr(windows, allow(dead_code))]

use schemars::JsonSchema;
use serde::{Deserialize, Serialize};

use crate::shrink::{ShrinkPolicy, min_capacity};
use crate::{
    AtlasTextureId, AtlasTile, Background, Bounds, ContentMask, Corners, Edges, HitboxId, Hsla,
    NativeViewId, Path, PathTiles, Pixels, Point, Radians, ScaledPixels, Size, TimedTransformation,
    bounds_tree::BoundsTree,
};
use smallvec::SmallVec;
use std::{
    collections::VecDeque,
    fmt::Debug,
    iter::Peekable,
    num::NonZeroU64,
    ops::Range,
    rc::Rc,
    slice,
    sync::atomic::{AtomicU64, Ordering},
    time::Duration,
};

#[expect(missing_docs)]
pub type DrawOrder = u32;

/// A boolean stored as a `u32` so that GPU-facing structs contain no
/// compiler-inserted padding bytes, which would be undefined behavior to
/// reinterpret as `&[u8]` when writing instance buffers. Guaranteed to be
/// `0` or `1` by construction; shaders read it as a `u32`/`uint`.
#[derive(Copy, Clone, Debug, Default, PartialEq, Eq)]
#[repr(transparent)]
pub struct PaddedBool32(u32);

impl From<bool> for PaddedBool32 {
    fn from(value: bool) -> Self {
        PaddedBool32(value as u32)
    }
}

impl PaddedBool32 {
    /// The wrapped boolean.
    pub fn as_bool(self) -> bool {
        self.0 != 0
    }
}

struct Layer {
    primitives: SmallVec<[Range<usize>; 1]>,
    bounds: Bounds<ScaledPixels>,
    max_kind: PrimitiveKind,
    max_shared_kind: PrimitiveKind,
    /// Whether a native view was painted in the layer, which then can't be
    /// drawn as one: what was painted after the view has to cover it.
    has_native_view: bool,
    /// The index of the layer's [`PaintOperation::StartLayer`].
    start: usize,
    /// Whether another layer was opened inside this one.
    has_nested_layer: bool,
    /// Whether an animated sprite was painted in the layer. Its animation
    /// belongs to this scene, so the sprite can't be copied into another one.
    has_animation: bool,
}

/// A layer being painted with [`Scene::insert_layer_sprite`]; see
/// [`Scene::start_sprite_layer`].
pub(crate) struct SpriteLayer {
    /// The index of the layer's [`PaintOperation::StartLayer`].
    start: usize,
    /// Whether the layer is inserted as it is painted, rather than opened with
    /// [`Scene::push_layer`] inside another layer. Only then is the rest set.
    direct: bool,
    bounds: Bounds<ScaledPixels>,
    max_kind: PrimitiveKind,
    max_shared_kind: PrimitiveKind,
    /// Where the layer's sprites start in each list.
    monochrome_start: usize,
    subpixel_start: usize,
    polychrome_start: usize,
}

/// A sprite that [`Scene::insert_layer_sprite`] inserts.
pub(crate) trait LayerSprite: Copy + Into<Primitive> {
    const KIND: PrimitiveKind;
    fn bounds(&self) -> &Bounds<ScaledPixels>;
    fn content_mask(&self) -> &ContentMask<ScaledPixels>;
    fn transformation(&self) -> TransformationMatrix;
    fn painted(self) -> PaintedPrimitive;
    fn list(scene: &mut Scene) -> &mut Vec<Self>;
}

impl LayerSprite for MonochromeSprite {
    const KIND: PrimitiveKind = PrimitiveKind::MonochromeSprite;

    #[inline(always)]
    fn bounds(&self) -> &Bounds<ScaledPixels> {
        &self.bounds
    }

    #[inline(always)]
    fn content_mask(&self) -> &ContentMask<ScaledPixels> {
        &self.content_mask
    }

    #[inline(always)]
    fn transformation(&self) -> TransformationMatrix {
        self.transformation
    }

    #[inline(always)]
    fn painted(self) -> PaintedPrimitive {
        // An animation belongs to the scene, and its sprite can't be inserted
        // with the layer's.
        debug_assert_eq!(self.animation, SpriteAnimationId::NONE);
        PaintedPrimitive::MonochromeSprite(self)
    }

    #[inline(always)]
    fn list(scene: &mut Scene) -> &mut Vec<Self> {
        &mut scene.monochrome_sprites
    }
}

impl LayerSprite for SubpixelSprite {
    const KIND: PrimitiveKind = PrimitiveKind::SubpixelSprite;

    #[inline(always)]
    fn bounds(&self) -> &Bounds<ScaledPixels> {
        &self.bounds
    }

    #[inline(always)]
    fn content_mask(&self) -> &ContentMask<ScaledPixels> {
        &self.content_mask
    }

    #[inline(always)]
    fn transformation(&self) -> TransformationMatrix {
        self.transformation
    }

    #[inline(always)]
    fn painted(self) -> PaintedPrimitive {
        PaintedPrimitive::SubpixelSprite(self)
    }

    #[inline(always)]
    fn list(scene: &mut Scene) -> &mut Vec<Self> {
        &mut scene.subpixel_sprites
    }
}

impl LayerSprite for PolychromeSprite {
    const KIND: PrimitiveKind = PrimitiveKind::PolychromeSprite;

    #[inline(always)]
    fn bounds(&self) -> &Bounds<ScaledPixels> {
        &self.bounds
    }

    #[inline(always)]
    fn content_mask(&self) -> &ContentMask<ScaledPixels> {
        &self.content_mask
    }

    #[inline(always)]
    fn transformation(&self) -> TransformationMatrix {
        TransformationMatrix::unit()
    }

    #[inline(always)]
    fn painted(self) -> PaintedPrimitive {
        PaintedPrimitive::PolychromeSprite(self)
    }

    #[inline(always)]
    fn list(scene: &mut Scene) -> &mut Vec<Self> {
        &mut scene.polychrome_sprites
    }
}

/// What [`Scene::replay`] needs to insert a closed layer again without
/// visiting its primitives one by one: everything [`Scene::insert_layer`]
/// reads from a [`Layer`].
#[derive(Clone, Copy)]
pub(crate) struct LayerSummary {
    bounds: Bounds<ScaledPixels>,
    max_kind: PrimitiveKind,
    max_shared_kind: PrimitiveKind,
    /// How many operations lie between the layer's `StartLayer` and its
    /// `EndLayer`, all of them primitives, or [`Self::OPEN`].
    len: u32,
}

impl LayerSummary {
    /// The layer is still open, or can't be replayed as a unit: it holds
    /// another layer, a native view or an animated sprite.
    const OPEN: u32 = u32::MAX;

    fn open() -> Self {
        Self {
            bounds: Bounds::default(),
            max_kind: PrimitiveKind::Shadow,
            max_shared_kind: PrimitiveKind::NativeView,
            len: Self::OPEN,
        }
    }

    fn unit_len(&self) -> Option<usize> {
        (self.len != Self::OPEN).then_some(self.len as usize)
    }
}

#[derive(Default)]
#[expect(missing_docs)]
pub struct Scene {
    pub(crate) paint_operations: Vec<PaintOperation>,
    primitive_bounds: BoundsTree,
    layer_stack: Vec<usize>,
    layers: VecDeque<Layer>,
    pub shadows: Vec<Shadow>,
    pub quads: Vec<Quad>,
    pub paths: Vec<PaintedPath>,
    pub underlines: Vec<Underline>,
    pub monochrome_sprites: Vec<MonochromeSprite>,
    pub subpixel_sprites: Vec<SubpixelSprite>,
    pub polychrome_sprites: Vec<PolychromeSprite>,
    pub surfaces: Vec<PaintSurface>,
    pub native_views: Vec<PaintNativeView>,
    /// What the paths and surfaces of `paint_operations` own, which keeps
    /// the operations plain data.
    painted_paths: Vec<PaintedPath>,
    painted_surfaces: Vec<PaintSurface>,
    animations: Vec<SpriteAnimation>,
    sort_scratch: SortScratch,
    contents_id: Option<SceneContentsId>,
    /// The most layers `layers` queued at once since the scene was cleared: by then the queue
    /// is always empty, as closing the outermost layer drains it.
    layers_used: usize,
    shrink: [ShrinkPolicy; 15],
}

/// Identifies the primitives of a scene that a window finished drawing, so a
/// renderer asked to draw a scene with the same id again can reuse what it
/// uploaded for it instead of writing every primitive again.
///
/// Two scenes with the same id hold the same primitives, except for the
/// monochrome sprites listed by [`Scene::animated_sprites`]: the window moves
/// those before every present, which is the only change it makes to a finished
/// scene, so a renderer that reuses instances must take them from the scene each
/// time it draws it. A window gives each scene it finishes a new id.
#[derive(Copy, Clone, Debug, PartialEq, Eq, Hash)]
pub struct SceneContentsId(NonZeroU64);

impl SceneContentsId {
    fn next() -> Self {
        static NEXT: AtomicU64 = AtomicU64::new(1);
        let id = NEXT.fetch_add(1, Ordering::Relaxed);
        Self(NonZeroU64::new(id).expect("scene contents ids never wrap"))
    }
}

#[expect(missing_docs)]
impl Scene {
    /// The id of what the scene holds, if a window finished it. A scene built
    /// any other way has none, and renderers must upload it whenever they draw
    /// it: its public lists can change without the scene knowing.
    pub fn contents_id(&self) -> Option<SceneContentsId> {
        self.contents_id
    }

    /// Gives the finished scene a new [`SceneContentsId`]. Only a window calls
    /// this, after [`Self::finish`], on a scene nothing else can change.
    pub(crate) fn assign_contents_id(&mut self) {
        self.contents_id = Some(SceneContentsId::next());
    }

    /// Lets a renderer's tests and benchmarks give a scene they built a
    /// [`SceneContentsId`], as a window does when it finishes drawing one.
    #[cfg(any(test, feature = "test-support", feature = "bench-support"))]
    pub fn assign_contents_id_for_test(&mut self) {
        self.assign_contents_id();
    }

    /// Lets a renderer's tests insert a sprite that turns with `transformation` around
    /// `center`, as a window does for an SVG with a timed transformation.
    #[cfg(any(test, feature = "test-support", feature = "bench-support"))]
    pub fn insert_animated_sprite_for_test(
        &mut self,
        sprite: MonochromeSprite,
        transformation: TimedTransformation,
        center: Point<Pixels>,
        scale_factor: f32,
    ) {
        self.insert_animated_sprite(
            sprite,
            SpriteAnimation::new(transformation, center, scale_factor),
        );
    }

    /// Lets a renderer's tests move the animated sprites to their pose at `elapsed`, as a
    /// window does before each present.
    #[cfg(any(test, feature = "test-support", feature = "bench-support"))]
    pub fn advance_animations_for_test(&mut self, elapsed: Duration) {
        self.advance_animations(elapsed);
    }

    pub fn clear(&mut self) {
        self.contents_id = None;
        // Each buffer gives back what a spike made it grow, once the scenes after it have
        // stayed small for long enough.
        let [
            paint_operations,
            painted_paths,
            painted_surfaces,
            layers,
            paths,
            shadows,
            quads,
            underlines,
            monochrome_sprites,
            subpixel_sprites,
            polychrome_sprites,
            surfaces,
            native_views,
            animations,
            layer_stack,
        ] = &mut self.shrink;
        paint_operations.clear_vec(&mut self.paint_operations);
        painted_paths.clear_vec(&mut self.painted_paths);
        painted_surfaces.clear_vec(&mut self.painted_surfaces);
        self.primitive_bounds.clear();
        layer_stack.clear_vec(&mut self.layer_stack);
        let used_layers = std::mem::take(&mut self.layers_used).max(self.layers.len());
        self.layers.clear();
        if let Some(target) =
            layers.record(used_layers, self.layers.capacity(), min_capacity::<Layer>())
        {
            self.layers.shrink_to(target);
        }
        paths.clear_vec(&mut self.paths);
        shadows.clear_vec(&mut self.shadows);
        quads.clear_vec(&mut self.quads);
        underlines.clear_vec(&mut self.underlines);
        monochrome_sprites.clear_vec(&mut self.monochrome_sprites);
        subpixel_sprites.clear_vec(&mut self.subpixel_sprites);
        polychrome_sprites.clear_vec(&mut self.polychrome_sprites);
        surfaces.clear_vec(&mut self.surfaces);
        native_views.clear_vec(&mut self.native_views);
        animations.clear_vec(&mut self.animations);
    }

    /// Inserts a sprite that [`Self::advance_animations`] keeps moving. The
    /// sprite's color is taken as its color before the animation's alpha.
    pub(crate) fn insert_animated_sprite(
        &mut self,
        mut sprite: MonochromeSprite,
        mut animation: SpriteAnimation,
    ) {
        sprite.animation = SpriteAnimationId(self.animations.len() as u32);
        animation.base_color = sprite.color;
        if self.try_insert_primitive(sprite.into()) {
            self.animations.push(animation);
        }
    }

    /// How long the window may wait between presents of this scene while only
    /// its animations need a frame: `None` when nothing in it animates, and
    /// zero when an animation wants every frame.
    pub(crate) fn animation_frame_interval(&self) -> Option<Duration> {
        self.animations
            .iter()
            .map(|animation| {
                animation
                    .transformation
                    .min_frame_interval()
                    .unwrap_or_default()
            })
            .min()
    }

    /// Moves every animated sprite to its pose at `elapsed` time on the app's
    /// synced animation clock, without the scene being rebuilt.
    ///
    /// The scene keeps its [`SceneContentsId`]: renderers read the sprites listed
    /// by [`Self::animated_sprites`] again whenever they draw it.
    pub(crate) fn advance_animations(&mut self, elapsed: Duration) {
        for animation in &self.animations {
            let Some(sprite) = self.monochrome_sprites.get_mut(animation.sprite_index) else {
                continue;
            };
            let pose = animation.transformation.at(elapsed);
            sprite.transformation = pose.into_matrix(animation.center, animation.scale_factor);
            sprite.color = animation.base_color.opacity(pose.alpha_factor());
        }
    }

    /// The indices in [`Self::monochrome_sprites`] of the sprites the window
    /// moves before each present, in no particular order.
    pub fn animated_sprites(&self) -> impl Iterator<Item = usize> + '_ {
        let sprite_count = self.monochrome_sprites.len();
        self.animations
            .iter()
            .map(|animation| animation.sprite_index)
            .filter(move |index| *index < sprite_count)
    }

    /// The capacity of every buffer the scene reuses from frame to frame.
    #[cfg(test)]
    pub(crate) fn buffer_capacities(&self) -> Vec<(&'static str, usize)> {
        let mut capacities = vec![
            ("paint_operations", self.paint_operations.capacity()),
            ("painted_paths", self.painted_paths.capacity()),
            ("painted_surfaces", self.painted_surfaces.capacity()),
            ("layer_stack", self.layer_stack.capacity()),
            ("layers", self.layers.capacity()),
            ("paths", self.paths.capacity()),
            ("shadows", self.shadows.capacity()),
            ("quads", self.quads.capacity()),
            ("underlines", self.underlines.capacity()),
            ("monochrome_sprites", self.monochrome_sprites.capacity()),
            ("subpixel_sprites", self.subpixel_sprites.capacity()),
            ("polychrome_sprites", self.polychrome_sprites.capacity()),
            ("surfaces", self.surfaces.capacity()),
            ("native_views", self.native_views.capacity()),
            ("animations", self.animations.capacity()),
        ];
        capacities.extend(self.primitive_bounds.page_capacities());
        capacities
    }

    pub fn len(&self) -> usize {
        self.paint_operations.len()
    }

    pub fn push_layer(&mut self) {
        if let Some(&parent) = self.layer_stack.last()
            && let Some(parent) = self.layers.get_mut(parent)
        {
            parent.has_nested_layer = true;
        }
        self.layer_stack.push(self.layers.len());
        self.layers.push_back(Layer {
            primitives: SmallVec::new(),
            bounds: Bounds::default(),
            max_kind: PrimitiveKind::Shadow,
            max_shared_kind: PrimitiveKind::NativeView,
            has_native_view: false,
            start: self.paint_operations.len(),
            has_nested_layer: false,
            has_animation: false,
        });
        self.paint_operations
            .push(PaintOperation::StartLayer(LayerSummary::open()));
    }

    pub fn pop_layer(&mut self) {
        if let Some(layer) = self.layer_stack.pop()
            && let Some(layer) = self.layers.get(layer)
            && !layer.has_nested_layer
            && !layer.has_native_view
            && !layer.has_animation
            && let Ok(len) = u32::try_from(self.paint_operations.len() - layer.start - 1)
            && len != LayerSummary::OPEN
        {
            // Nothing more can be painted into a closed layer, so this is
            // what `insert_layer` will read from it.
            self.paint_operations[layer.start] = PaintOperation::StartLayer(LayerSummary {
                bounds: layer.bounds,
                max_kind: layer.max_kind,
                max_shared_kind: layer.max_shared_kind,
                len,
            });
        }
        if self.layer_stack.is_empty() {
            self.layers_used = self.layers_used.max(self.layers.len());
            while let Some(layer) = self.layers.pop_front() {
                self.insert_layer(layer);
            }
        }
        self.paint_operations.push(PaintOperation::EndLayer);
    }

    fn insert_layer(&mut self, layer: Layer) {
        if layer.primitives.is_empty() {
            return;
        }
        if layer.has_native_view {
            self.insert_layer_around_native_views(layer);
            return;
        }
        let order =
            self.primitive_bounds
                .insert(layer.bounds, layer.max_kind, layer.max_shared_kind);
        for index in layer.primitives.into_iter().flatten() {
            self.push_painted(index, order);
        }
    }

    /// Inserts a layer that a native view was painted in.
    ///
    /// A layer's primitives share one place in the drawing order, where they
    /// are drawn by kind and not in the order they were painted. A native
    /// view erases what is drawn before it, so the layer is inserted in parts:
    /// what was painted before each view, the view, and what was painted after.
    fn insert_layer_around_native_views(&mut self, layer: Layer) {
        let mut part = Vec::new();
        for index in layer.primitives.into_iter().flatten() {
            let PaintOperation::Primitive(primitive) = &self.paint_operations[index] else {
                continue;
            };
            let primitive = self.primitive(primitive);
            if primitive.kind() == PrimitiveKind::NativeView {
                self.insert_layer_part(std::mem::take(&mut part));
                self.insert_layer_part(vec![primitive]);
            } else {
                part.push(primitive);
            }
        }
        self.insert_layer_part(part);
    }

    fn insert_layer_part(&mut self, primitives: Vec<Primitive>) {
        let Some(first) = primitives.first() else {
            return;
        };
        let mut bounds = first.clipped_bounds();
        let mut max_kind = PrimitiveKind::Shadow;
        let mut max_shared_kind = PrimitiveKind::NativeView;
        for primitive in &primitives {
            let kind = primitive.kind();
            bounds = bounds.join_f32(&primitive.clipped_bounds());
            max_kind = max_kind.max(kind);
            max_shared_kind = max_shared_kind.min(kind.max_shared_kind());
        }
        let order = self
            .primitive_bounds
            .insert(bounds, max_kind, max_shared_kind);
        for primitive in primitives {
            self.push_primitive(primitive, order);
        }
    }

    pub fn insert_primitive(&mut self, primitive: impl Into<Primitive>) {
        self.try_insert_primitive(primitive.into());
    }

    /// Returns whether the primitive was kept, rather than clipped away.
    ///
    /// Inlined so that each caller that inserts one kind of primitive, as
    /// every `insert_primitive::<T>` but `T = Primitive` does, gets a copy in
    /// which the kind is known and the matches on it fold away.
    #[inline(always)]
    fn try_insert_primitive(&mut self, primitive: Primitive) -> bool {
        let clipped_bounds = primitive.clipped_bounds();
        if clipped_bounds.is_empty_f32() {
            return false;
        }

        let kind = primitive.kind();
        if let Some(&layer) = self.layer_stack.last()
            && let Some(layer) = self.layers.get_mut(layer)
        {
            layer.bounds = layer.bounds.join_f32(&clipped_bounds);
            layer.max_kind = layer.max_kind.max(kind);
            layer.max_shared_kind = layer.max_shared_kind.min(kind.max_shared_kind());
            layer.has_native_view |= kind == PrimitiveKind::NativeView;
            layer.has_animation |= matches!(
                &primitive,
                Primitive::MonochromeSprite(sprite) if sprite.animation != SpriteAnimationId::NONE
            );
            let index = self.paint_operations.len();
            match layer.primitives.last_mut() {
                Some(range) if range.end == index => range.end += 1,
                _ => layer.primitives.push(index..index + 1),
            }
        } else {
            let order = self
                .primitive_bounds
                .insert(clipped_bounds, kind, kind.max_shared_kind());
            self.push_primitive_ref(&primitive, order);
        }
        // What a path or a surface owns is kept aside, so that operations are
        // plain data.
        self.paint_operations
            .push(PaintOperation::Primitive(match primitive {
                Primitive::Shadow(shadow) => PaintedPrimitive::Shadow(shadow),
                Primitive::Quad(quad) => PaintedPrimitive::Quad(quad),
                Primitive::Path(path) => {
                    self.painted_paths.push(path);
                    PaintedPrimitive::Path(self.painted_paths.len() - 1)
                }
                Primitive::Underline(underline) => PaintedPrimitive::Underline(underline),
                Primitive::MonochromeSprite(sprite) => PaintedPrimitive::MonochromeSprite(sprite),
                Primitive::SubpixelSprite(sprite) => PaintedPrimitive::SubpixelSprite(sprite),
                Primitive::PolychromeSprite(sprite) => PaintedPrimitive::PolychromeSprite(sprite),
                Primitive::Surface(surface) => {
                    self.painted_surfaces.push(surface);
                    PaintedPrimitive::Surface(self.painted_surfaces.len() - 1)
                }
                Primitive::NativeView(native_view) => PaintedPrimitive::NativeView(native_view),
            }));
        true
    }

    /// Opens a layer for sprites painted with [`Self::insert_layer_sprite`], as
    /// [`Self::push_layer`] does, until [`Self::finish_sprite_layer`] closes it.
    ///
    /// Nothing else may be painted into the scene until then. That lets a layer
    /// opened outside any other be inserted as it is painted: each sprite goes
    /// to its list right away, the layer's summary is kept in locals, and the
    /// sprites get the layer's draw order once it is closed, which is what
    /// closing the layer would do, without visiting the sprites again.
    pub(crate) fn start_sprite_layer(&mut self) -> SpriteLayer {
        let start = self.paint_operations.len();
        // No layer is queued when none is open.
        let direct = self.layer_stack.is_empty();
        if direct {
            debug_assert!(self.layers.is_empty());
            self.paint_operations
                .push(PaintOperation::StartLayer(LayerSummary::open()));
        } else {
            self.push_layer();
        }
        SpriteLayer {
            start,
            direct,
            bounds: Bounds::default(),
            max_kind: PrimitiveKind::Shadow,
            max_shared_kind: PrimitiveKind::NativeView,
            monochrome_start: self.monochrome_sprites.len(),
            subpixel_start: self.subpixel_sprites.len(),
            polychrome_start: self.polychrome_sprites.len(),
        }
    }

    /// Inserts a sprite into a layer opened by [`Self::start_sprite_layer`], as
    /// [`Self::insert_primitive`] would. The sprite must not be animated.
    #[inline(always)]
    pub(crate) fn insert_layer_sprite<S: LayerSprite>(
        &mut self,
        layer: &mut SpriteLayer,
        sprite: S,
    ) {
        if !layer.direct {
            self.try_insert_primitive(sprite.into());
            return;
        }
        // As `try_insert_primitive` does it for a primitive in an open layer.
        let clipped_bounds = sprite
            .transformation()
            .transform_bounds(*sprite.bounds())
            .intersect_f32(&sprite.content_mask().bounds);
        if clipped_bounds.is_empty_f32() {
            return;
        }
        layer.bounds = layer.bounds.join_f32(&clipped_bounds);
        layer.max_kind = layer.max_kind.max(S::KIND);
        layer.max_shared_kind = layer.max_shared_kind.min(S::KIND.max_shared_kind());
        self.paint_operations
            .push(PaintOperation::Primitive(sprite.painted()));
        // Its draw order is set when the layer is closed.
        S::list(self).push(sprite);
    }

    /// Closes a layer opened by [`Self::start_sprite_layer`], as
    /// [`Self::pop_layer`] would.
    pub(crate) fn finish_sprite_layer(&mut self, layer: SpriteLayer) {
        if !layer.direct {
            self.pop_layer();
            return;
        }
        debug_assert!(self.layer_stack.is_empty());
        // Every operation since the layer's start is a sprite that was kept.
        let len = self.paint_operations.len() - layer.start - 1;
        if let Ok(len) = u32::try_from(len)
            && len != LayerSummary::OPEN
        {
            self.paint_operations[layer.start] = PaintOperation::StartLayer(LayerSummary {
                bounds: layer.bounds,
                max_kind: layer.max_kind,
                max_shared_kind: layer.max_shared_kind,
                len,
            });
        }
        if len > 0 {
            let order =
                self.primitive_bounds
                    .insert(layer.bounds, layer.max_kind, layer.max_shared_kind);
            for sprite in &mut self.monochrome_sprites[layer.monochrome_start..] {
                sprite.order = order;
            }
            for sprite in &mut self.subpixel_sprites[layer.subpixel_start..] {
                sprite.order = order;
            }
            for sprite in &mut self.polychrome_sprites[layer.polychrome_start..] {
                sprite.order = order;
            }
        }
        self.paint_operations.push(PaintOperation::EndLayer);
    }

    /// The paint operations as a later frame replays them: each primitive's kind, bounds and
    /// content mask, and each layer's summary.
    #[cfg(test)]
    pub(crate) fn describe_paint_operations(&self) -> Vec<String> {
        self.paint_operations
            .iter()
            .map(|operation| match operation {
                PaintOperation::Primitive(primitive) => {
                    let primitive = self.primitive(primitive);
                    format!(
                        "{:?} {:?} {:?}",
                        primitive.kind(),
                        primitive.bounds(),
                        primitive.content_mask()
                    )
                }
                PaintOperation::StartLayer(summary) => format!(
                    "start layer {:?} {:?} {:?} {:?}",
                    summary.bounds,
                    summary.max_kind,
                    summary.max_shared_kind,
                    summary.unit_len()
                ),
                PaintOperation::EndLayer => "end layer".to_string(),
            })
            .collect()
    }

    /// Clones a primitive of this scene's paint operations out of it.
    fn primitive(&self, primitive: &PaintedPrimitive) -> Primitive {
        match *primitive {
            PaintedPrimitive::Shadow(shadow) => Primitive::Shadow(shadow),
            PaintedPrimitive::Quad(quad) => Primitive::Quad(quad),
            PaintedPrimitive::Path(index) => Primitive::Path(self.painted_paths[index].clone()),
            PaintedPrimitive::Underline(underline) => Primitive::Underline(underline),
            PaintedPrimitive::MonochromeSprite(sprite) => Primitive::MonochromeSprite(sprite),
            PaintedPrimitive::SubpixelSprite(sprite) => Primitive::SubpixelSprite(sprite),
            PaintedPrimitive::PolychromeSprite(sprite) => Primitive::PolychromeSprite(sprite),
            PaintedPrimitive::Surface(index) => {
                Primitive::Surface(self.painted_surfaces[index].clone())
            }
            PaintedPrimitive::NativeView(native_view) => Primitive::NativeView(native_view),
        }
    }

    /// Gives a primitive of `prev_scene`'s paint operations the side storage
    /// of this scene.
    fn adopt(&mut self, primitive: &mut PaintedPrimitive, prev_scene: &Scene) {
        match primitive {
            PaintedPrimitive::Path(index) => {
                self.painted_paths
                    .push(prev_scene.painted_paths[*index].clone());
                *index = self.painted_paths.len() - 1;
            }
            PaintedPrimitive::Surface(index) => {
                self.painted_surfaces
                    .push(prev_scene.painted_surfaces[*index].clone());
                *index = self.painted_surfaces.len() - 1;
            }
            _ => {}
        }
    }

    fn push_primitive(&mut self, primitive: Primitive, order: DrawOrder) {
        match primitive {
            Primitive::Shadow(shadow) => self.shadows.push(Shadow { order, ..shadow }),
            Primitive::Quad(quad) => self.quads.push(Quad { order, ..quad }),
            Primitive::Path(mut path) => {
                path.order = order;
                self.paths.push(path);
            }
            Primitive::Underline(underline) => {
                self.underlines.push(Underline { order, ..underline })
            }
            Primitive::MonochromeSprite(sprite) => self
                .monochrome_sprites
                .push(MonochromeSprite { order, ..sprite }),
            Primitive::SubpixelSprite(sprite) => self
                .subpixel_sprites
                .push(SubpixelSprite { order, ..sprite }),
            Primitive::PolychromeSprite(sprite) => self
                .polychrome_sprites
                .push(PolychromeSprite { order, ..sprite }),
            Primitive::Surface(mut surface) => {
                surface.order = order;
                self.surfaces.push(surface);
            }
            Primitive::NativeView(native_view) => self.native_views.push(PaintNativeView {
                order,
                ..native_view
            }),
        }
    }

    /// Like [`Self::push_primitive`], copying the primitive straight from
    /// `paint_operations[index]`.
    #[inline(always)]
    fn push_painted(&mut self, index: usize, order: DrawOrder) {
        let PaintOperation::Primitive(primitive) = &self.paint_operations[index] else {
            return;
        };
        match primitive {
            PaintedPrimitive::Shadow(shadow) => self.shadows.push(Shadow { order, ..*shadow }),
            PaintedPrimitive::Quad(quad) => self.quads.push(Quad { order, ..*quad }),
            PaintedPrimitive::Path(index) => self.paths.push(PaintedPath {
                order,
                ..self.painted_paths[*index].clone()
            }),
            PaintedPrimitive::Underline(underline) => self.underlines.push(Underline {
                order,
                ..*underline
            }),
            PaintedPrimitive::MonochromeSprite(sprite) => self
                .monochrome_sprites
                .push(MonochromeSprite { order, ..*sprite }),
            PaintedPrimitive::SubpixelSprite(sprite) => self
                .subpixel_sprites
                .push(SubpixelSprite { order, ..*sprite }),
            PaintedPrimitive::PolychromeSprite(sprite) => self
                .polychrome_sprites
                .push(PolychromeSprite { order, ..*sprite }),
            PaintedPrimitive::Surface(index) => self.surfaces.push(PaintSurface {
                order,
                ..self.painted_surfaces[*index].clone()
            }),
            PaintedPrimitive::NativeView(native_view) => self.native_views.push(PaintNativeView {
                order,
                ..*native_view
            }),
        }
    }

    /// Like [`Self::push_primitive`], copying the primitive straight from where it is.
    ///
    /// Inlined, as is what [`Self::try_insert_primitive`] reads of the primitive,
    /// so that the primitive's kind stays known where that is inlined.
    #[inline(always)]
    fn push_primitive_ref(&mut self, primitive: &Primitive, order: DrawOrder) {
        match primitive {
            Primitive::Shadow(shadow) => self.shadows.push(Shadow { order, ..*shadow }),
            Primitive::Quad(quad) => self.quads.push(Quad { order, ..*quad }),
            Primitive::Path(path) => self.paths.push(PaintedPath {
                order,
                ..path.clone()
            }),
            Primitive::Underline(underline) => self.underlines.push(Underline {
                order,
                ..*underline
            }),
            Primitive::MonochromeSprite(sprite) => self
                .monochrome_sprites
                .push(MonochromeSprite { order, ..*sprite }),
            Primitive::SubpixelSprite(sprite) => self
                .subpixel_sprites
                .push(SubpixelSprite { order, ..*sprite }),
            Primitive::PolychromeSprite(sprite) => self
                .polychrome_sprites
                .push(PolychromeSprite { order, ..*sprite }),
            Primitive::Surface(surface) => self.surfaces.push(PaintSurface {
                order,
                ..surface.clone()
            }),
            Primitive::NativeView(native_view) => self.native_views.push(PaintNativeView {
                order,
                ..*native_view
            }),
        }
    }

    pub fn replay(&mut self, range: Range<usize>, prev_scene: &Scene) {
        let operations = &prev_scene.paint_operations[range];
        let mut index = 0;
        while let Some(operation) = operations.get(index) {
            index += 1;
            match operation {
                PaintOperation::Primitive(primitive) => {
                    // Animation ids index the scene they were inserted into.
                    if let PaintedPrimitive::MonochromeSprite(sprite) = primitive
                        && let Some(animation) =
                            prev_scene.animations.get(sprite.animation.0 as usize)
                    {
                        self.insert_animated_sprite(*sprite, *animation);
                    } else {
                        self.insert_primitive(prev_scene.primitive(primitive));
                    }
                }
                PaintOperation::StartLayer(summary) => {
                    // A layer nested in an open one is queued behind it, and
                    // takes its place in the drawing order only then.
                    if let Some(len) = summary.unit_len()
                        && self.layer_stack.is_empty()
                        && let Some(PaintOperation::EndLayer) = operations.get(index + len)
                    {
                        self.replay_layer(
                            summary,
                            &operations[index - 1..=index + len],
                            prev_scene,
                        );
                        index += len + 1;
                    } else {
                        self.push_layer();
                    }
                }
                PaintOperation::EndLayer => self.pop_layer(),
            }
        }
    }

    /// Inserts a closed layer of `prev_scene`, from its `StartLayer` to its
    /// `EndLayer`, as painting its primitives again in a layer would.
    ///
    /// Each primitive was kept when it was painted, so it would be kept again
    /// and the layer would end up with the same summary; inserting the layer
    /// is then all that is left to do.
    fn replay_layer(
        &mut self,
        summary: &LayerSummary,
        operations: &[PaintOperation],
        prev_scene: &Scene,
    ) {
        debug_assert!(self.layer_stack.is_empty() && self.layers.is_empty());
        let start = self.paint_operations.len();
        // Operations are plain data, so this is one copy.
        self.paint_operations.extend_from_slice(operations);
        let primitives = start + 1..self.paint_operations.len() - 1;
        if primitives.is_empty() {
            return;
        }
        let order =
            self.primitive_bounds
                .insert(summary.bounds, summary.max_kind, summary.max_shared_kind);
        for index in primitives {
            if let PaintOperation::Primitive(
                primitive @ (PaintedPrimitive::Path(_) | PaintedPrimitive::Surface(_)),
            ) = &self.paint_operations[index]
            {
                let mut primitive = *primitive;
                self.adopt(&mut primitive, prev_scene);
                self.paint_operations[index] = PaintOperation::Primitive(primitive);
            }
            self.push_painted(index, order);
        }
    }

    pub fn finish(&mut self) {
        debug_assert!(self.layer_stack.is_empty(), "unbalanced scene layers");
        self.contents_id = None;
        let scratch = &mut self.sort_scratch;
        sort_in_place(&mut self.shadows, scratch, |shadow| (shadow.order, 0));
        sort_in_place(&mut self.quads, scratch, |quad| (quad.order, 0));
        self.paths.sort_by_key(|path| path.order);
        sort_in_place(&mut self.underlines, scratch, |underline| {
            (underline.order, 0)
        });
        sort_in_place(&mut self.monochrome_sprites, scratch, |sprite| {
            (sprite.order, sprite.tile.texture_id.index)
        });
        sort_in_place(&mut self.subpixel_sprites, scratch, |sprite| {
            (sprite.order, sprite.tile.texture_id.index)
        });
        sort_in_place(&mut self.polychrome_sprites, scratch, |sprite| {
            (sprite.order, sprite.tile.texture_id.index)
        });
        self.surfaces.sort_by_key(|surface| surface.order);
        self.native_views
            .sort_by_key(|native_view| native_view.order);
        self.keep_first_painted_native_views();

        // Sorting moved the sprites, so animations learn where theirs ended up.
        if !self.animations.is_empty() {
            for (index, sprite) in self.monochrome_sprites.iter().enumerate() {
                if let Some(animation) = self.animations.get_mut(sprite.animation.0 as usize) {
                    animation.sprite_index = index;
                }
            }
        }
    }

    /// Drops every occurrence of a native view but the one painted first,
    /// because a platform view can only be in one place.
    ///
    /// That is the occurrence whose hitbox takes the view's mouse input. It
    /// isn't always the first in the drawing order, which depends on what each
    /// occurrence overlaps.
    fn keep_first_painted_native_views(&mut self) {
        let native_views = &self.native_views;
        let is_repeated = native_views.iter().enumerate().any(|(index, native_view)| {
            native_views[..index]
                .iter()
                .any(|earlier| earlier.id == native_view.id)
        });
        if !is_repeated {
            return;
        }
        let mut first_painted: Vec<(NativeViewId, HitboxId)> = Vec::new();
        for operation in &self.paint_operations {
            if let PaintOperation::Primitive(PaintedPrimitive::NativeView(native_view)) = operation
                && !first_painted.iter().any(|(id, _)| *id == native_view.id)
            {
                first_painted.push((native_view.id, native_view.hitbox_id));
            }
        }
        self.native_views
            .retain(|native_view| first_painted.contains(&(native_view.id, native_view.hitbox_id)));
    }

    #[cfg_attr(
        all(
            any(target_os = "linux", target_os = "freebsd"),
            not(any(feature = "x11", feature = "wayland"))
        ),
        allow(dead_code)
    )]
    pub fn batches(&self) -> impl Iterator<Item = PrimitiveBatch> + '_ {
        BatchIterator {
            shadows_start: 0,
            shadows_iter: self.shadows.iter().peekable(),
            quads_start: 0,
            quads_iter: self.quads.iter().peekable(),
            paths_start: 0,
            paths_iter: self.paths.iter().peekable(),
            underlines_start: 0,
            underlines_iter: self.underlines.iter().peekable(),
            monochrome_sprites_start: 0,
            monochrome_sprites: &self.monochrome_sprites,
            subpixel_sprites_start: 0,
            subpixel_sprites: &self.subpixel_sprites,
            polychrome_sprites_start: 0,
            polychrome_sprites: &self.polychrome_sprites,
            surfaces_start: 0,
            surfaces_iter: self.surfaces.iter().peekable(),
            native_views_start: 0,
            native_views_iter: self.native_views.iter().peekable(),
        }
    }
}

/// Reusable buffers for [`sort_in_place`].
#[derive(Default)]
struct SortScratch {
    /// `(key, index)` pairs, for a comparison sort.
    keys: Vec<(u64, u32)>,
    /// How many primitives have each order, then where each order's run starts.
    counts: Vec<u32>,
    /// The index each primitive moves from, by the index it moves to.
    sources: Vec<u32>,
}

/// Sorts primitives by `key`, keeping ties in insertion order as `sort_by_key` does.
///
/// It finds where each primitive goes, then moves each one into place once: primitives
/// are large, so a sort that shuffles them directly spends most of its time copying.
///
/// The key's major part is a draw order, which is one more than the greatest order of
/// what a primitive overlaps, so orders are few and small next to the number of
/// primitives. They are then counted rather than compared: a counting sort is stable,
/// and a run of one order only needs sorting again where its minor keys differ.
fn sort_in_place<T: Copy>(
    primitives: &mut [T],
    scratch: &mut SortScratch,
    key: impl Fn(&T) -> (u32, u32),
) {
    if primitives.is_sorted_by_key(&key) {
        return;
    }
    let mut max_order = 0;
    let mut minor_keys_differ = false;
    let first_minor = key(&primitives[0]).1;
    for primitive in primitives.iter() {
        let (order, minor) = key(primitive);
        max_order = max_order.max(order);
        minor_keys_differ |= minor != first_minor;
    }
    let sources = &mut scratch.sources;
    sources.clear();
    if (max_order as usize) <= primitives.len().saturating_mul(4) {
        let counts = &mut scratch.counts;
        counts.clear();
        counts.resize(max_order as usize + 1, 0);
        for primitive in primitives.iter() {
            counts[key(primitive).0 as usize] += 1;
        }
        let mut start = 0;
        for count in counts.iter_mut() {
            let len = *count;
            *count = start;
            start += len;
        }
        sources.resize(primitives.len(), 0);
        for (index, primitive) in primitives.iter().enumerate() {
            let target = &mut counts[key(primitive).0 as usize];
            sources[*target as usize] = index as u32;
            *target += 1;
        }
        if minor_keys_differ {
            // Each run now holds one order, by insertion order: sort it by minor key,
            // the index breaking ties.
            let mut run_start = 0;
            for &run_end in counts.iter() {
                let run = &mut sources[run_start..run_end as usize];
                if run.len() > 1 {
                    run.sort_unstable_by_key(|&index| (key(&primitives[index as usize]).1, index));
                }
                run_start = run_end as usize;
            }
        }
    } else {
        let keys = &mut scratch.keys;
        keys.clear();
        keys.extend(primitives.iter().enumerate().map(|(index, primitive)| {
            let (major, minor) = key(primitive);
            ((major as u64) << 32 | minor as u64, index as u32)
        }));
        keys.sort_unstable();
        sources.extend(keys.iter().map(|&(_, index)| index));
    }

    // `sources[target]` is the source index for `target`. Follow each cycle of that
    // permutation, marking visited slots by pointing them at themselves.
    for start in 0..primitives.len() {
        if sources[start] as usize == start {
            continue;
        }
        let displaced = primitives[start];
        let mut target = start;
        loop {
            let source = sources[target] as usize;
            sources[target] = target as u32;
            if source == start {
                primitives[target] = displaced;
                break;
            }
            primitives[target] = primitives[source];
            target = source;
        }
    }
}

/// The depth step between consecutive quads in a frame with `quad_count` quads.
pub fn quad_depth_scale(quad_count: usize) -> f32 {
    let denominator = (quad_count.min((1 << 24) - 1) + 1).next_power_of_two();
    1.0 / denominator as f32
}

/// Maps a quad's index in [`Scene::quads`] to depth, with greater values closer.
pub fn quad_depth(quad_id: u32, scale: f32) -> f32 {
    ((quad_id + 1) as f32 * scale).min(1.0)
}

#[derive(Clone, Copy, Debug, Eq, PartialEq, Ord, PartialOrd, Default)]
#[cfg_attr(
    all(
        any(target_os = "linux", target_os = "freebsd"),
        not(any(feature = "x11", feature = "wayland"))
    ),
    allow(dead_code)
)]
pub(crate) enum PrimitiveKind {
    Shadow,
    #[default]
    Quad,
    Path,
    Underline,
    MonochromeSprite,
    SubpixelSprite,
    PolychromeSprite,
    Surface,
    NativeView,
}

impl PrimitiveKind {
    /// We guarantee that overlapping primitives are drawn in paint order.
    /// But, to improve GPU draw batching, the renderer sorts primitives that
    /// share a draw order by kind, then by atlas texture, and only then in
    /// paint order. So, a primitive can only share the draw order of the
    /// topmost primitive it overlaps if that primitive's kind is at most the
    /// one returned here. Otherwise, it needs a new draw order.
    fn max_shared_kind(self) -> Self {
        match self {
            Self::MonochromeSprite => Self::Underline,
            Self::SubpixelSprite => Self::MonochromeSprite,
            Self::PolychromeSprite => Self::SubpixelSprite,
            kind => kind,
        }
    }
}

#[derive(Clone, Copy)]
pub(crate) enum PaintOperation {
    Primitive(PaintedPrimitive),
    StartLayer(LayerSummary),
    EndLayer,
}

/// A primitive as [`Scene::paint_operations`] holds it.
///
/// Paths and surfaces own resources, so the scene keeps them aside and they
/// are referred to by index. That keeps operations plain data: a later frame
/// that replays them copies them as bytes, and they are cleared without being
/// visited one by one.
#[derive(Clone, Copy)]
pub(crate) enum PaintedPrimitive {
    Shadow(Shadow),
    Quad(Quad),
    /// An index into [`Scene::painted_paths`].
    Path(usize),
    Underline(Underline),
    MonochromeSprite(MonochromeSprite),
    SubpixelSprite(SubpixelSprite),
    PolychromeSprite(PolychromeSprite),
    /// An index into [`Scene::painted_surfaces`].
    Surface(usize),
    NativeView(PaintNativeView),
}

#[derive(Clone)]
#[expect(missing_docs)]
pub enum Primitive {
    Shadow(Shadow),
    Quad(Quad),
    Path(PaintedPath),
    Underline(Underline),
    MonochromeSprite(MonochromeSprite),
    SubpixelSprite(SubpixelSprite),
    PolychromeSprite(PolychromeSprite),
    Surface(PaintSurface),
    NativeView(PaintNativeView),
}

#[expect(missing_docs)]
impl Primitive {
    #[inline(always)]
    pub(crate) fn kind(&self) -> PrimitiveKind {
        match self {
            Primitive::Shadow(_) => PrimitiveKind::Shadow,
            Primitive::Quad(_) => PrimitiveKind::Quad,
            Primitive::Path(_) => PrimitiveKind::Path,
            Primitive::Underline(_) => PrimitiveKind::Underline,
            Primitive::MonochromeSprite(_) => PrimitiveKind::MonochromeSprite,
            Primitive::SubpixelSprite(_) => PrimitiveKind::SubpixelSprite,
            Primitive::PolychromeSprite(_) => PrimitiveKind::PolychromeSprite,
            Primitive::Surface(_) => PrimitiveKind::Surface,
            Primitive::NativeView(_) => PrimitiveKind::NativeView,
        }
    }

    #[inline(always)]
    pub fn bounds(&self) -> &Bounds<ScaledPixels> {
        match self {
            Primitive::Shadow(shadow) => &shadow.bounds,
            Primitive::Quad(quad) => &quad.bounds,
            Primitive::Path(path) => &path.bounds,
            Primitive::Underline(underline) => &underline.bounds,
            Primitive::MonochromeSprite(sprite) => &sprite.bounds,
            Primitive::SubpixelSprite(sprite) => &sprite.bounds,
            Primitive::PolychromeSprite(sprite) => &sprite.bounds,
            Primitive::Surface(surface) => &surface.bounds,
            Primitive::NativeView(native_view) => &native_view.bounds,
        }
    }

    #[inline(always)]
    fn transformation(&self) -> TransformationMatrix {
        match self {
            Primitive::MonochromeSprite(sprite) => sprite.transformation,
            Primitive::SubpixelSprite(sprite) => sprite.transformation,
            _ => TransformationMatrix::unit(),
        }
    }

    #[inline(always)]
    fn clipped_bounds(&self) -> Bounds<ScaledPixels> {
        self.transformation()
            .transform_bounds(*self.bounds())
            .intersect_f32(&self.content_mask().bounds)
    }

    #[inline(always)]
    pub fn content_mask(&self) -> &ContentMask<ScaledPixels> {
        match self {
            Primitive::Shadow(shadow) => &shadow.content_mask,
            Primitive::Quad(quad) => &quad.content_mask,
            Primitive::Path(path) => &path.paint.content_mask,
            Primitive::Underline(underline) => &underline.content_mask,
            Primitive::MonochromeSprite(sprite) => &sprite.content_mask,
            Primitive::SubpixelSprite(sprite) => &sprite.content_mask,
            Primitive::PolychromeSprite(sprite) => &sprite.content_mask,
            Primitive::Surface(surface) => &surface.content_mask,
            Primitive::NativeView(native_view) => &native_view.content_mask,
        }
    }
}

#[cfg_attr(
    all(
        any(target_os = "linux", target_os = "freebsd"),
        not(any(feature = "x11", feature = "wayland"))
    ),
    allow(dead_code)
)]
struct BatchIterator<'a> {
    shadows_start: usize,
    shadows_iter: Peekable<slice::Iter<'a, Shadow>>,
    quads_start: usize,
    quads_iter: Peekable<slice::Iter<'a, Quad>>,
    paths_start: usize,
    paths_iter: Peekable<slice::Iter<'a, PaintedPath>>,
    underlines_start: usize,
    underlines_iter: Peekable<slice::Iter<'a, Underline>>,
    monochrome_sprites_start: usize,
    monochrome_sprites: &'a [MonochromeSprite],
    subpixel_sprites_start: usize,
    subpixel_sprites: &'a [SubpixelSprite],
    polychrome_sprites_start: usize,
    polychrome_sprites: &'a [PolychromeSprite],
    surfaces_start: usize,
    surfaces_iter: Peekable<slice::Iter<'a, PaintSurface>>,
    native_views_start: usize,
    native_views_iter: Peekable<slice::Iter<'a, PaintNativeView>>,
}

impl<'a> Iterator for BatchIterator<'a> {
    type Item = PrimitiveBatch;

    fn next(&mut self) -> Option<Self::Item> {
        let mut orders_and_kinds = [
            (
                self.shadows_iter.peek().map(|s| s.order),
                PrimitiveKind::Shadow,
            ),
            (self.quads_iter.peek().map(|q| q.order), PrimitiveKind::Quad),
            (
                self.paths_iter.peek().map(|path| path.order),
                PrimitiveKind::Path,
            ),
            (
                self.underlines_iter.peek().map(|u| u.order),
                PrimitiveKind::Underline,
            ),
            (
                self.monochrome_sprites
                    .get(self.monochrome_sprites_start)
                    .map(|s| s.order),
                PrimitiveKind::MonochromeSprite,
            ),
            (
                self.subpixel_sprites
                    .get(self.subpixel_sprites_start)
                    .map(|s| s.order),
                PrimitiveKind::SubpixelSprite,
            ),
            (
                self.polychrome_sprites
                    .get(self.polychrome_sprites_start)
                    .map(|s| s.order),
                PrimitiveKind::PolychromeSprite,
            ),
            (
                self.surfaces_iter.peek().map(|s| s.order),
                PrimitiveKind::Surface,
            ),
            (
                self.native_views_iter
                    .peek()
                    .map(|native_view| native_view.order),
                PrimitiveKind::NativeView,
            ),
        ];
        orders_and_kinds.sort_by_key(|(order, kind)| (order.unwrap_or(u32::MAX), *kind));

        let first = orders_and_kinds[0];
        let second = orders_and_kinds[1];
        let (batch_kind, max_order_and_kind) = if first.0.is_some() {
            (first.1, (second.0.unwrap_or(u32::MAX), second.1))
        } else {
            return None;
        };

        match batch_kind {
            PrimitiveKind::Shadow => {
                let shadows_start = self.shadows_start;
                let mut shadows_end = shadows_start + 1;
                self.shadows_iter.next();
                while self
                    .shadows_iter
                    .next_if(|shadow| (shadow.order, batch_kind) < max_order_and_kind)
                    .is_some()
                {
                    shadows_end += 1;
                }
                self.shadows_start = shadows_end;
                Some(PrimitiveBatch::Shadows(shadows_start..shadows_end))
            }
            PrimitiveKind::Quad => {
                let quads_start = self.quads_start;
                let mut quads_end = quads_start + 1;
                self.quads_iter.next();
                while self
                    .quads_iter
                    .next_if(|quad| (quad.order, batch_kind) < max_order_and_kind)
                    .is_some()
                {
                    quads_end += 1;
                }
                self.quads_start = quads_end;
                Some(PrimitiveBatch::Quads(quads_start..quads_end))
            }
            PrimitiveKind::Path => {
                let paths_start = self.paths_start;
                let mut paths_end = paths_start + 1;
                self.paths_iter.next();
                while self
                    .paths_iter
                    .next_if(|path| (path.order, batch_kind) < max_order_and_kind)
                    .is_some()
                {
                    paths_end += 1;
                }
                self.paths_start = paths_end;
                Some(PrimitiveBatch::Paths(paths_start..paths_end))
            }
            PrimitiveKind::Underline => {
                let underlines_start = self.underlines_start;
                let mut underlines_end = underlines_start + 1;
                self.underlines_iter.next();
                while self
                    .underlines_iter
                    .next_if(|underline| (underline.order, batch_kind) < max_order_and_kind)
                    .is_some()
                {
                    underlines_end += 1;
                }
                self.underlines_start = underlines_end;
                Some(PrimitiveBatch::Underlines(underlines_start..underlines_end))
            }
            PrimitiveKind::MonochromeSprite => {
                let sprites_start = self.monochrome_sprites_start;
                let texture_id = self.monochrome_sprites[sprites_start].tile.texture_id;
                let sprites_end = sprite_batch_end(
                    self.monochrome_sprites,
                    sprites_start,
                    |sprite| (sprite.order, sprite.tile.texture_id),
                    |order| (order, batch_kind) < max_order_and_kind,
                );
                self.monochrome_sprites_start = sprites_end;
                Some(PrimitiveBatch::MonochromeSprites {
                    texture_id,
                    range: sprites_start..sprites_end,
                })
            }
            PrimitiveKind::SubpixelSprite => {
                let sprites_start = self.subpixel_sprites_start;
                let texture_id = self.subpixel_sprites[sprites_start].tile.texture_id;
                let sprites_end = sprite_batch_end(
                    self.subpixel_sprites,
                    sprites_start,
                    |sprite| (sprite.order, sprite.tile.texture_id),
                    |order| (order, batch_kind) < max_order_and_kind,
                );
                self.subpixel_sprites_start = sprites_end;
                Some(PrimitiveBatch::SubpixelSprites {
                    texture_id,
                    range: sprites_start..sprites_end,
                })
            }
            PrimitiveKind::PolychromeSprite => {
                let sprites_start = self.polychrome_sprites_start;
                let texture_id = self.polychrome_sprites[sprites_start].tile.texture_id;
                let sprites_end = sprite_batch_end(
                    self.polychrome_sprites,
                    sprites_start,
                    |sprite| (sprite.order, sprite.tile.texture_id),
                    |order| (order, batch_kind) < max_order_and_kind,
                );
                self.polychrome_sprites_start = sprites_end;
                Some(PrimitiveBatch::PolychromeSprites {
                    texture_id,
                    range: sprites_start..sprites_end,
                })
            }
            PrimitiveKind::Surface => {
                let surfaces_start = self.surfaces_start;
                let mut surfaces_end = surfaces_start + 1;
                self.surfaces_iter.next();
                while self
                    .surfaces_iter
                    .next_if(|surface| (surface.order, batch_kind) < max_order_and_kind)
                    .is_some()
                {
                    surfaces_end += 1;
                }
                self.surfaces_start = surfaces_end;
                Some(PrimitiveBatch::Surfaces(surfaces_start..surfaces_end))
            }
            PrimitiveKind::NativeView => {
                let native_views_start = self.native_views_start;
                let mut native_views_end = native_views_start + 1;
                self.native_views_iter.next();
                while self
                    .native_views_iter
                    .next_if(|native_view| (native_view.order, batch_kind) < max_order_and_kind)
                    .is_some()
                {
                    native_views_end += 1;
                }
                self.native_views_start = native_views_end;
                Some(PrimitiveBatch::NativeViews(
                    native_views_start..native_views_end,
                ))
            }
        }
    }
}

/// Returns the end of the batch of sprites starting at `start`: the sprites
/// that follow it, share its texture and satisfy `is_in_batch` by their order.
///
/// `sprites` must be sorted by order and then by texture index, as
/// [`Scene::finish`] leaves them. Runs of sprites with the same order and
/// texture, which is how glyphs come, are then skipped by binary search.
#[cfg_attr(
    all(
        any(target_os = "linux", target_os = "freebsd"),
        not(any(feature = "x11", feature = "wayland"))
    ),
    allow(dead_code)
)]
fn sprite_batch_end<T>(
    sprites: &[T],
    start: usize,
    key: impl Fn(&T) -> (DrawOrder, AtlasTextureId),
    is_in_batch: impl Fn(DrawOrder) -> bool,
) -> usize {
    let (_, texture_id) = key(&sprites[start]);
    let mut end = start + 1;
    loop {
        let (last_order, last_texture_id) = key(&sprites[end - 1]);
        end += sprites[end..].partition_point(|sprite| {
            let (order, texture_id) = key(sprite);
            (order, texture_id.index) == (last_order, last_texture_id.index)
        });
        match sprites.get(end).map(&key) {
            Some((order, next_texture_id))
                if is_in_batch(order) && next_texture_id == texture_id =>
            {
                end += 1
            }
            _ => break,
        }
    }
    // One list only holds sprites of one kind of texture, so the sprites
    // skipped by index above have the batch's texture.
    debug_assert!(
        sprites[start..end]
            .iter()
            .all(|sprite| key(sprite).1 == texture_id)
    );
    end
}

#[derive(Debug)]
#[cfg_attr(
    all(
        any(target_os = "linux", target_os = "freebsd"),
        not(any(feature = "x11", feature = "wayland"))
    ),
    allow(dead_code)
)]
#[allow(missing_docs)]
pub enum PrimitiveBatch {
    Shadows(Range<usize>),
    Quads(Range<usize>),
    Paths(Range<usize>),
    Underlines(Range<usize>),
    MonochromeSprites {
        texture_id: AtlasTextureId,
        range: Range<usize>,
    },
    #[cfg_attr(target_os = "macos", allow(dead_code))]
    SubpixelSprites {
        texture_id: AtlasTextureId,
        range: Range<usize>,
    },
    PolychromeSprites {
        texture_id: AtlasTextureId,
        range: Range<usize>,
    },
    Surfaces(Range<usize>),
    NativeViews(Range<usize>),
}

impl PrimitiveBatch {
    #[expect(missing_docs)]
    pub fn label(&self) -> String {
        match self {
            Self::Shadows(range) => format!("shadows ({})", range.len()),
            Self::Quads(range) => format!("quads ({})", range.len()),
            Self::Paths(range) => format!("paths ({})", range.len()),
            Self::Underlines(range) => format!("underlines ({})", range.len()),
            Self::MonochromeSprites { texture_id, range } => {
                format!(
                    "monochrome sprites ({}) on atlas {}",
                    range.len(),
                    texture_id.index
                )
            }
            Self::SubpixelSprites { texture_id, range } => {
                format!(
                    "subpixel sprites ({}) on atlas {}",
                    range.len(),
                    texture_id.index
                )
            }
            Self::PolychromeSprites { texture_id, range } => {
                format!(
                    "polychrome sprites ({}) on atlas {}",
                    range.len(),
                    texture_id.index
                )
            }
            Self::Surfaces(range) => format!("surfaces ({})", range.len()),
            Self::NativeViews(range) => format!("native views ({})", range.len()),
        }
    }
}

#[derive(Default, Debug, Copy, Clone)]
#[repr(C)]
#[expect(missing_docs)]
pub struct Quad {
    pub order: DrawOrder,
    pub border_style: BorderStyle,
    pub bounds: Bounds<ScaledPixels>,
    pub content_mask: ContentMask<ScaledPixels>,
    pub background: Background,
    pub border_color: Hsla,
    pub corner_radii: Corners<ScaledPixels>,
    pub border_widths: Edges<ScaledPixels>,
}

impl From<Quad> for Primitive {
    fn from(quad: Quad) -> Self {
        Primitive::Quad(quad)
    }
}

#[derive(Debug, Copy, Clone)]
#[repr(C)]
#[expect(missing_docs)]
pub struct Underline {
    pub order: DrawOrder,
    pub pad: u32, // align to 8 bytes
    pub bounds: Bounds<ScaledPixels>,
    pub content_mask: ContentMask<ScaledPixels>,
    pub color: Hsla,
    pub thickness: ScaledPixels,
    pub wavy: PaddedBool32,
}

impl From<Underline> for Primitive {
    fn from(underline: Underline) -> Self {
        Primitive::Underline(underline)
    }
}

#[derive(Debug, Copy, Clone)]
#[repr(C)]
#[expect(missing_docs)]
pub struct Shadow {
    pub order: DrawOrder,
    pub blur_radius: ScaledPixels,
    pub bounds: Bounds<ScaledPixels>,
    pub corner_radii: Corners<ScaledPixels>,
    pub content_mask: ContentMask<ScaledPixels>,
    pub color: Hsla,
    pub shape_bounds: Bounds<ScaledPixels>,
    pub shape_corner_radii: Corners<ScaledPixels>,
    pub inset: PaddedBool32,
    pub pad: u32, // align to 8 bytes
}

impl From<Shadow> for Primitive {
    fn from(shadow: Shadow) -> Self {
        Primitive::Shadow(shadow)
    }
}

/// The style of a border.
#[derive(Default, Debug, Clone, Copy, PartialEq, Eq, Hash, Serialize, Deserialize, JsonSchema)]
#[repr(C)]
pub enum BorderStyle {
    /// A solid border.
    #[default]
    Solid = 0,
    /// A dashed border.
    Dashed = 1,
}

/// A data type representing a 2 dimensional transformation that can be applied to an element.
#[derive(Debug, Clone, Copy, PartialEq)]
#[repr(C)]
pub struct TransformationMatrix {
    /// 2x2 matrix containing rotation and scale,
    /// stored row-major
    pub rotation_scale: [[f32; 2]; 2],
    /// translation vector
    pub translation: [f32; 2],
}

impl Eq for TransformationMatrix {}

impl TransformationMatrix {
    /// The unit matrix, has no effect.
    #[inline]
    pub fn unit() -> Self {
        Self {
            rotation_scale: [[1.0, 0.0], [0.0, 1.0]],
            translation: [0.0, 0.0],
        }
    }

    /// Move the origin by a given point
    pub fn translate(self, point: Point<ScaledPixels>) -> Self {
        self.compose(Self {
            rotation_scale: [[1.0, 0.0], [0.0, 1.0]],
            translation: [point.x.0, point.y.0],
        })
    }

    /// Clockwise rotation in radians around the origin
    pub fn rotate(self, angle: Radians) -> Self {
        self.compose(Self {
            rotation_scale: [
                [angle.0.cos(), -angle.0.sin()],
                [angle.0.sin(), angle.0.cos()],
            ],
            translation: [0.0, 0.0],
        })
    }

    /// Scale around the origin
    pub fn scale(self, size: Size<f32>) -> Self {
        self.compose(Self {
            rotation_scale: [[size.width, 0.0], [0.0, size.height]],
            translation: [0.0, 0.0],
        })
    }

    /// Perform matrix multiplication with another transformation
    /// to produce a new transformation that is the result of
    /// applying both transformations: first, `other`, then `self`.
    #[inline]
    pub fn compose(self, other: TransformationMatrix) -> TransformationMatrix {
        if other == Self::unit() {
            return self;
        }
        // Perform matrix multiplication
        TransformationMatrix {
            rotation_scale: [
                [
                    self.rotation_scale[0][0] * other.rotation_scale[0][0]
                        + self.rotation_scale[0][1] * other.rotation_scale[1][0],
                    self.rotation_scale[0][0] * other.rotation_scale[0][1]
                        + self.rotation_scale[0][1] * other.rotation_scale[1][1],
                ],
                [
                    self.rotation_scale[1][0] * other.rotation_scale[0][0]
                        + self.rotation_scale[1][1] * other.rotation_scale[1][0],
                    self.rotation_scale[1][0] * other.rotation_scale[0][1]
                        + self.rotation_scale[1][1] * other.rotation_scale[1][1],
                ],
            ],
            translation: [
                self.translation[0]
                    + self.rotation_scale[0][0] * other.translation[0]
                    + self.rotation_scale[0][1] * other.translation[1],
                self.translation[1]
                    + self.rotation_scale[1][0] * other.translation[0]
                    + self.rotation_scale[1][1] * other.translation[1],
            ],
        }
    }

    /// The smallest bounds that contain `bounds` once it is transformed.
    ///
    /// Inlined, so that the test for the unit matrix, which is what nearly every primitive has,
    /// folds away where the matrix is known, as for glyphs and quads.
    #[inline(always)]
    pub(crate) fn transform_bounds(&self, bounds: Bounds<ScaledPixels>) -> Bounds<ScaledPixels> {
        if *self == Self::unit() {
            return bounds;
        }
        self.transform_bounds_slow(bounds)
    }

    fn transform_bounds_slow(&self, bounds: Bounds<ScaledPixels>) -> Bounds<ScaledPixels> {
        let [[xx, xy], [yx, yy]] = self.rotation_scale;
        let [translate_x, translate_y] = self.translation;
        let corners = [
            bounds.origin,
            bounds.top_right(),
            bounds.bottom_left(),
            bounds.bottom_right(),
        ]
        .map(|corner| {
            Point::new(
                ScaledPixels(xx * corner.x.0 + xy * corner.y.0 + translate_x),
                ScaledPixels(yx * corner.x.0 + yy * corner.y.0 + translate_y),
            )
        });
        let [first, rest @ ..] = corners;
        let top_left = rest.iter().fold(first, |min, corner| min.min(corner));
        let bottom_right = rest.iter().fold(first, |max, corner| max.max(corner));
        Bounds::from_corners(top_left, bottom_right)
    }

    /// Apply transformation to a point, mainly useful for debugging
    pub fn apply(&self, point: Point<Pixels>) -> Point<Pixels> {
        let input = [point.x.0, point.y.0];
        let mut output = self.translation;
        for (i, output_cell) in output.iter_mut().enumerate() {
            for (k, input_cell) in input.iter().enumerate() {
                *output_cell += self.rotation_scale[i][k] * *input_cell;
            }
        }
        Point::new(output[0].into(), output[1].into())
    }
}

impl Default for TransformationMatrix {
    fn default() -> Self {
        Self::unit()
    }
}

#[derive(Copy, Clone, Debug)]
#[repr(C)]
#[expect(missing_docs)]
pub struct MonochromeSprite {
    pub order: DrawOrder,
    pub animation: SpriteAnimationId,
    pub tile: AtlasTile,
    pub bounds: Bounds<ScaledPixels>,
    pub content_mask: ContentMask<ScaledPixels>,
    pub color: Hsla,
    pub transformation: TransformationMatrix,
}

/// Refers to an animation of the scene a sprite is inserted into.
///
/// A single `u32` so it fits the sprite's existing padding and leaves the
/// instance layout unchanged on every backend; renderers ignore it.
#[derive(Copy, Clone, Debug, PartialEq, Eq)]
#[repr(transparent)]
pub struct SpriteAnimationId(u32);

impl SpriteAnimationId {
    /// No animation.
    pub const NONE: Self = Self(u32::MAX);
}

impl Default for SpriteAnimationId {
    fn default() -> Self {
        Self::NONE
    }
}

/// A [`TimedTransformation`] the window applies to a sprite right before
/// every present, so the scene can be presented again without being redrawn.
#[derive(Copy, Clone, Debug)]
pub(crate) struct SpriteAnimation {
    transformation: TimedTransformation,
    center: Point<Pixels>,
    scale_factor: f32,
    base_color: Hsla,
    sprite_index: usize,
}

impl SpriteAnimation {
    pub(crate) fn new(
        transformation: TimedTransformation,
        center: Point<Pixels>,
        scale_factor: f32,
    ) -> Self {
        Self {
            transformation,
            center,
            scale_factor,
            base_color: Hsla::default(),
            sprite_index: usize::MAX,
        }
    }
}

impl From<MonochromeSprite> for Primitive {
    fn from(sprite: MonochromeSprite) -> Self {
        Primitive::MonochromeSprite(sprite)
    }
}

#[derive(Copy, Clone, Debug)]
#[repr(C)]
#[expect(missing_docs)]
pub struct SubpixelSprite {
    pub order: DrawOrder,
    pub pad: u32, // align to 8 bytes
    pub tile: AtlasTile,
    pub bounds: Bounds<ScaledPixels>,
    pub content_mask: ContentMask<ScaledPixels>,
    pub color: Hsla,
    pub transformation: TransformationMatrix,
}

impl From<SubpixelSprite> for Primitive {
    fn from(sprite: SubpixelSprite) -> Self {
        Primitive::SubpixelSprite(sprite)
    }
}

#[derive(Copy, Clone, Debug)]
#[repr(C)]
#[expect(missing_docs)]
pub struct PolychromeSprite {
    pub order: DrawOrder,
    pub pad: u32,
    pub tile: AtlasTile,
    pub grayscale: PaddedBool32,
    pub opacity: f32,
    pub bounds: Bounds<ScaledPixels>,
    pub content_mask: ContentMask<ScaledPixels>,
    pub corner_radii: Corners<ScaledPixels>,
}

impl From<PolychromeSprite> for Primitive {
    fn from(sprite: PolychromeSprite) -> Self {
        Primitive::PolychromeSprite(sprite)
    }
}

#[derive(Clone, Debug)]
#[allow(missing_docs)]
pub struct PaintSurface {
    pub order: DrawOrder,
    pub bounds: Bounds<ScaledPixels>,
    pub content_mask: ContentMask<ScaledPixels>,
    #[cfg(any(target_os = "macos", target_os = "ios"))]
    pub image_buffer: objc2_core_foundation::CFRetained<objc2_core_video::CVPixelBuffer>,
}

impl From<PaintSurface> for Primitive {
    fn from(surface: PaintSurface) -> Self {
        Primitive::Surface(surface)
    }
}

/// Where a platform view shows through the scene.
///
/// The view sits beneath the window's rendered content, so the renderer
/// erases everything painted earlier within these bounds, and everything
/// painted later covers the view. The view is therefore treated as opaque.
#[derive(Clone, Copy, Debug)]
pub struct PaintNativeView {
    /// The view's position among the scene's other primitives.
    pub order: DrawOrder,
    /// The view these bounds belong to.
    pub id: NativeViewId,
    /// The hitbox that decides whether a mouse position reaches the view.
    pub hitbox_id: HitboxId,
    /// Where the view is laid out, before clipping.
    pub bounds: Bounds<ScaledPixels>,
    /// The clip applied to the view.
    pub content_mask: ContentMask<ScaledPixels>,
    /// The color to show where the view has not caught up with these bounds,
    /// or a transparent color for none.
    pub background: Hsla,
}

impl From<PaintNativeView> for Primitive {
    fn from(native_view: PaintNativeView) -> Self {
        Primitive::NativeView(native_view)
    }
}

#[derive(Clone, Copy, Debug, PartialEq)]
#[repr(C)]
#[expect(missing_docs)]
pub struct PathCurve {
    pub p0: Point<f32>,
    pub p1: Point<f32>,
    pub a: Point<f32>,
    pub b: Point<f32>,
    pub sign: f32,
    pub pad: u32, // align to 8 bytes
}

#[derive(Clone, Copy, Debug)]
#[repr(C)]
#[expect(missing_docs)]
pub struct PathPaint {
    /// The path's bounds, in device pixels.
    pub bounds: Bounds<ScaledPixels>,
    pub content_mask: ContentMask<ScaledPixels>,
    pub color: Background,
    pub even_odd: PaddedBool32,
    pub pad: u32, // align to 8 bytes
}

#[derive(Clone, Copy, Debug, PartialEq)]
#[repr(C)]
#[expect(missing_docs)]
pub struct PathTile {
    pub paint: u32,
    pub curve_start: u32,
    pub curve_count: u32,
    pub backdrop: i32,
    pub top_left: Point<f32>,
    pub bottom_right: Point<f32>,
    pub reference: Point<f32>,
    pub curves_top_left: Point<f32>,
    pub curves_bottom_right: Point<f32>,
}

#[derive(Clone, Debug)]
#[expect(missing_docs)]
pub struct PaintedPath {
    order: DrawOrder,
    bounds: Bounds<ScaledPixels>,
    tiles: Rc<PathTiles>,
    paint: PathPaint,
}

#[expect(missing_docs)]
impl PaintedPath {
    /// Bins `path` into tiles, to be filled with `color` within `content_mask`.
    pub fn new(
        path: Path,
        scale_factor: f32,
        content_mask: ContentMask<Pixels>,
        color: Background,
    ) -> Self {
        let content_mask = content_mask.scale(scale_factor);
        let tiles = path.bin_visible(scale_factor, content_mask.bounds);
        Self::from_tiles(Rc::new(tiles), path.even_odd(), content_mask, color)
    }

    /// Paints tiles binned for `content_mask`, which is in device pixels.
    pub(crate) fn from_tiles(
        tiles: Rc<PathTiles>,
        even_odd: bool,
        content_mask: ContentMask<ScaledPixels>,
        color: Background,
    ) -> Self {
        let paint = PathPaint {
            bounds: tiles.bounds(),
            content_mask,
            color,
            even_odd: even_odd.into(),
            pad: 0,
        };
        Self {
            order: 0,
            bounds: tiles.painted_bounds(),
            tiles,
            paint,
        }
    }

    pub fn tile_count(&self) -> usize {
        self.tiles.tiles().len()
    }

    pub fn append_to(
        &self,
        paints: &mut Vec<PathPaint>,
        curves: &mut Vec<PathCurve>,
        tiles: &mut Vec<PathTile>,
    ) {
        let paint_index = paints.len() as u32;
        let curve_start = curves.len() as u32;
        paints.push(self.paint);
        curves.extend_from_slice(self.tiles.curves());
        tiles.extend(self.tiles.tiles().iter().map(|tile| PathTile {
            paint: paint_index,
            curve_start: curve_start + tile.curve_start,
            ..*tile
        }));
    }
}

impl From<PaintedPath> for Primitive {
    fn from(path: PaintedPath) -> Self {
        Primitive::Path(path)
    }
}

#[cfg(test)]
mod tests {
    use super::*;
    use crate::{AtlasTextureKind, TileId, point, size};
    use rand::{Rng, SeedableRng, rngs::StdRng};

    fn square(x: f32) -> Bounds<ScaledPixels> {
        Bounds {
            origin: point(ScaledPixels(x), ScaledPixels(0.)),
            size: size(ScaledPixels(10.), ScaledPixels(10.)),
        }
    }

    fn quad(x: f32) -> Quad {
        Quad {
            bounds: square(x),
            content_mask: ContentMask { bounds: square(x) },
            ..Default::default()
        }
    }

    fn underline(x: f32) -> Underline {
        Underline {
            order: 0,
            pad: 0,
            bounds: square(x),
            content_mask: ContentMask { bounds: square(x) },
            color: Hsla::default(),
            thickness: ScaledPixels(1.),
            wavy: false.into(),
        }
    }

    fn batch_labels(scene: &mut Scene) -> Vec<String> {
        scene.finish();
        scene.batches().map(|batch| batch.label()).collect()
    }

    fn texture(index: u32, kind: AtlasTextureKind) -> AtlasTile {
        AtlasTile {
            texture_id: AtlasTextureId { index, kind },
            tile_id: TileId(0),
            padding: 0,
            bounds: Bounds::default(),
        }
    }

    fn monochrome_sprite(x: f32, texture_index: u32) -> MonochromeSprite {
        MonochromeSprite {
            order: 0,
            animation: SpriteAnimationId::NONE,
            tile: texture(texture_index, AtlasTextureKind::Monochrome),
            bounds: square(x),
            content_mask: ContentMask { bounds: square(x) },
            color: Hsla::default(),
            transformation: TransformationMatrix::unit(),
        }
    }

    fn polychrome_sprite(x: f32, texture_index: u32) -> PolychromeSprite {
        PolychromeSprite {
            order: 0,
            pad: 0,
            tile: texture(texture_index, AtlasTextureKind::Polychrome),
            grayscale: false.into(),
            opacity: 1.,
            bounds: square(x),
            content_mask: ContentMask { bounds: square(x) },
            corner_radii: Corners::default(),
        }
    }

    /// A triangle as wide as [`square`], filled on its own tiles.
    fn path(x: f32) -> PaintedPath {
        let mut builder = crate::PathBuilder::fill();
        builder.move_to(crate::point(crate::px(x), crate::px(0.)));
        builder.line_to(crate::point(crate::px(x + 10.), crate::px(0.)));
        builder.line_to(crate::point(crate::px(x + 10.), crate::px(10.)));
        builder.close();
        let content_mask = ContentMask {
            bounds: Bounds {
                origin: crate::point(crate::px(0.), crate::px(0.)),
                size: crate::size(crate::px(100.), crate::px(100.)),
            },
        };
        PaintedPath::new(
            builder.build().unwrap(),
            1.,
            content_mask,
            Hsla::default().into(),
        )
    }

    fn native_view(x: f32) -> PaintNativeView {
        PaintNativeView {
            order: 0,
            id: NativeViewId::for_test(1),
            hitbox_id: HitboxId::placeholder(),
            bounds: square(x),
            content_mask: ContentMask { bounds: square(x) },
            background: Hsla::default(),
        }
    }

    /// Paints a random mix of overlapping primitives and layers: nested and
    /// empty layers, clipped primitives, animated sprites and native views.
    fn paint_randomly(scene: &mut Scene, rng: &mut StdRng, steps: usize) {
        let mut depth = 0;
        for _ in 0..steps {
            let x = rng.random_range(0..12) as f32 * 4.;
            match rng.random_range(0..26) {
                0..4 if depth < 3 => {
                    scene.push_layer();
                    depth += 1;
                }
                4..9 if depth > 0 => {
                    scene.pop_layer();
                    depth -= 1;
                }
                9..12 => scene.insert_primitive(underline(x)),
                12..18 => scene.insert_primitive(monochrome_sprite(x, rng.random_range(0..2))),
                18..20 => scene.insert_primitive(polychrome_sprite(x, rng.random_range(0..2))),
                20 => scene.insert_animated_sprite(
                    monochrome_sprite(x, 0),
                    SpriteAnimation::new(
                        TimedTransformation::new(Duration::from_secs(1)),
                        Point::default(),
                        1.,
                    ),
                ),
                21 => scene.insert_primitive(native_view(x)),
                23 => scene.insert_primitive(path(x)),
                // Clipped away, so it leaves no trace in the scene.
                22 => scene.insert_primitive(Quad {
                    content_mask: ContentMask {
                        bounds: square(x + 100.),
                    },
                    ..quad(x)
                }),
                _ => scene.insert_primitive(quad(x)),
            }
        }
        for _ in 0..depth {
            scene.pop_layer();
        }
    }

    /// Everything of a scene that a renderer or the replay of a later frame reads.
    fn contents(scene: &Scene) -> Vec<String> {
        let operations = scene.describe_paint_operations().into_iter();
        operations
            .chain(scene.shadows.iter().map(|shadow| format!("{shadow:?}")))
            .chain(scene.quads.iter().map(|quad| format!("{quad:?}")))
            .chain(scene.paths.iter().map(|path| {
                format!(
                    "path {:?} {:?} {:?} {:?}",
                    path.order,
                    path.bounds,
                    path.paint,
                    path.tiles.tiles()
                )
            }))
            .chain(scene.underlines.iter().map(|line| format!("{line:?}")))
            .chain(
                scene
                    .monochrome_sprites
                    .iter()
                    .map(|sprite| format!("{sprite:?}")),
            )
            .chain(
                scene
                    .subpixel_sprites
                    .iter()
                    .map(|sprite| format!("{sprite:?}")),
            )
            .chain(
                scene
                    .polychrome_sprites
                    .iter()
                    .map(|sprite| format!("{sprite:?}")),
            )
            .chain(scene.native_views.iter().map(|view| format!("{view:?}")))
            .chain(scene.animations.iter().map(|animation| {
                format!("{:?} {:?}", animation.base_color, animation.sprite_index)
            }))
            .collect()
    }

    /// Replays a range as painting its operations one after the other would.
    fn paint_operations_again(scene: &mut Scene, range: Range<usize>, prev_scene: &Scene) {
        for operation in &prev_scene.paint_operations[range] {
            match operation {
                PaintOperation::Primitive(PaintedPrimitive::MonochromeSprite(sprite))
                    if sprite.animation != SpriteAnimationId::NONE =>
                {
                    let animation = prev_scene.animations[sprite.animation.0 as usize];
                    scene.insert_animated_sprite(*sprite, animation);
                }
                PaintOperation::Primitive(primitive) => {
                    scene.insert_primitive(prev_scene.primitive(primitive))
                }
                PaintOperation::StartLayer(_) => scene.push_layer(),
                PaintOperation::EndLayer => scene.pop_layer(),
            }
        }
    }

    #[test]
    fn replaying_a_range_matches_painting_its_operations_again() {
        let mut replayed_layers_as_units = 0;
        for seed in 0..500 {
            let mut rng = StdRng::seed_from_u64(seed);
            let mut previous = Scene::default();
            paint_randomly(&mut previous, &mut rng, 80);
            previous.finish();

            // What a cached view painted: a range that closes the layers it opens.
            let mut depth = 0;
            let mut boundaries = vec![0];
            for (index, operation) in previous.paint_operations.iter().enumerate() {
                match operation {
                    PaintOperation::StartLayer(_) => depth += 1,
                    PaintOperation::EndLayer => depth -= 1,
                    PaintOperation::Primitive(_) => {}
                }
                if depth == 0 {
                    boundaries.push(index + 1);
                }
            }
            let start = boundaries[rng.random_range(0..boundaries.len())];
            let end = boundaries[rng.random_range(0..boundaries.len())];
            let range = start.min(end)..start.max(end);
            let replays_in_layer = rng.random_bool(0.2);
            if !replays_in_layer {
                replayed_layers_as_units += previous.paint_operations[range.clone()]
                    .iter()
                    .filter(|operation| {
                        matches!(operation, PaintOperation::StartLayer(summary)
                            if summary.unit_len().is_some())
                    })
                    .count();
            }

            let paint = |replay: fn(&mut Scene, Range<usize>, &Scene)| {
                let mut rng = StdRng::seed_from_u64(!seed);
                let mut scene = Scene::default();
                paint_randomly(&mut scene, &mut rng, 12);
                if replays_in_layer {
                    scene.push_layer();
                }
                replay(&mut scene, range.clone(), &previous);
                if replays_in_layer {
                    scene.pop_layer();
                }
                paint_randomly(&mut scene, &mut rng, 12);
                scene
            };
            let mut replayed = paint(Scene::replay);
            let mut expected = paint(paint_operations_again);
            assert_eq!(contents(&replayed), contents(&expected), "seed {seed}");

            // The next frame replays what this one replayed.
            replayed.finish();
            expected.finish();
            assert_eq!(contents(&replayed), contents(&expected), "seed {seed}");
            let mut replayed_again = Scene::default();
            replayed_again.replay(0..replayed.len(), &replayed);
            let mut expected_again = Scene::default();
            paint_operations_again(&mut expected_again, 0..expected.len(), &expected);
            assert_eq!(
                contents(&replayed_again),
                contents(&expected_again),
                "seed {seed}"
            );
        }
        assert!(replayed_layers_as_units > 500);
    }

    fn subpixel_sprite(x: f32, texture_index: u32) -> SubpixelSprite {
        SubpixelSprite {
            order: 0,
            pad: 0,
            tile: texture(texture_index, AtlasTextureKind::Subpixel),
            bounds: square(x),
            content_mask: ContentMask { bounds: square(x) },
            color: Hsla::default(),
            transformation: TransformationMatrix::unit(),
        }
    }

    /// Paints a layer of random sprites, some of them clipped away, either with
    /// [`Scene::insert_layer_sprite`] or one by one in a plain layer.
    fn paint_sprite_layer(scene: &mut Scene, rng: &mut StdRng, batched: bool) {
        let mut layer = batched.then(|| scene.start_sprite_layer());
        if !batched {
            scene.push_layer();
        }
        for _ in 0..rng.random_range(0..8) {
            let x = rng.random_range(0..12) as f32 * 4.;
            let clip = |mut mask: ContentMask<ScaledPixels>, rng: &mut StdRng| {
                match rng.random_range(0..6) {
                    // Clipped away.
                    0 => mask.bounds.origin.x += ScaledPixels(100.),
                    // Partly clipped.
                    1 => mask.bounds.size.width = ScaledPixels(3.),
                    _ => {}
                }
                mask
            };
            macro_rules! insert {
                ($sprite:expr) => {{
                    let mut sprite = $sprite;
                    sprite.content_mask = clip(sprite.content_mask, rng);
                    match &mut layer {
                        Some(layer) => scene.insert_layer_sprite(layer, sprite),
                        None => scene.insert_primitive(sprite),
                    }
                }};
            }
            match rng.random_range(0..3) {
                0 => insert!(monochrome_sprite(x, rng.random_range(0..2))),
                1 => insert!(subpixel_sprite(x, rng.random_range(0..2))),
                _ => insert!(polychrome_sprite(x, rng.random_range(0..2))),
            }
        }
        match layer {
            Some(layer) => scene.finish_sprite_layer(layer),
            None => scene.pop_layer(),
        }
    }

    #[test]
    fn a_sprite_layer_matches_inserting_its_sprites_one_by_one() {
        let mut nested_layers = 0;
        for seed in 0..500 {
            let mut paint = |batched: bool| {
                let mut rng = StdRng::seed_from_u64(seed);
                let mut scene = Scene::default();
                let mut depth = 0;
                for _ in 0..30 {
                    match rng.random_range(0..8) {
                        0 if depth < 2 => {
                            scene.push_layer();
                            depth += 1;
                        }
                        1 if depth > 0 => {
                            scene.pop_layer();
                            depth -= 1;
                        }
                        2..5 => {
                            nested_layers += (batched && depth > 0) as usize;
                            paint_sprite_layer(&mut scene, &mut rng, batched);
                        }
                        _ => paint_randomly(&mut scene, &mut rng, 1),
                    }
                }
                for _ in 0..depth {
                    scene.pop_layer();
                }
                scene
            };
            let mut batched = paint(true);
            let mut expected = paint(false);
            assert_eq!(contents(&batched), contents(&expected), "seed {seed}");
            batched.finish();
            expected.finish();
            assert_eq!(contents(&batched), contents(&expected), "seed {seed}");

            // A later frame replays it the same.
            let mut replayed = Scene::default();
            replayed.replay(0..batched.len(), &batched);
            let mut expected_replay = Scene::default();
            paint_operations_again(&mut expected_replay, 0..expected.len(), &expected);
            assert_eq!(
                contents(&replayed),
                contents(&expected_replay),
                "seed {seed}"
            );
        }
        assert!(nested_layers > 100);
    }

    #[test]
    fn transformed_bounds_contain_the_transformed_corners() {
        let bounds = Bounds {
            origin: point(ScaledPixels(10.), ScaledPixels(20.)),
            size: size(ScaledPixels(30.), ScaledPixels(40.)),
        };
        assert_eq!(
            TransformationMatrix::unit().transform_bounds(bounds),
            bounds
        );
        let moved =
            TransformationMatrix::unit().translate(point(ScaledPixels(5.), ScaledPixels(-5.)));
        assert_eq!(
            moved.transform_bounds(bounds),
            Bounds {
                origin: point(ScaledPixels(15.), ScaledPixels(15.)),
                ..bounds
            }
        );
        // A quarter turn clockwise maps (x, y) to (-y, x).
        let turned = TransformationMatrix::unit().rotate(Radians(std::f32::consts::FRAC_PI_2));
        let turned_bounds = turned.transform_bounds(bounds);
        let expected = [-60., 10., 40., 30.];
        let actual = [
            turned_bounds.origin.x.0,
            turned_bounds.origin.y.0,
            turned_bounds.size.width.0,
            turned_bounds.size.height.0,
        ];
        for (actual, expected) in actual.into_iter().zip(expected) {
            assert!((actual - expected).abs() < 1e-3, "{actual} != {expected}");
        }
    }

    #[test]
    fn sorting_in_place_matches_a_stable_sort() {
        let mut scratch = SortScratch::default();
        for seed in 0..2000 {
            let mut rng = StdRng::seed_from_u64(seed);
            let len = rng.random_range(0..200);
            // Few small orders are counted; many large ones are compared.
            let max_order = match rng.random_range(0..4) {
                0 => 1,
                1 => 8,
                2 => len as u32 * 4,
                _ => u32::MAX,
            };
            let textures = rng.random_range(1..4);
            let mut primitives = (0..len)
                .map(|index| {
                    let order = rng.random_range(0..=max_order);
                    (order, rng.random_range(0..textures), index)
                })
                .collect::<Vec<_>>();
            if rng.random_bool(0.1) {
                primitives.sort();
            }
            let mut expected = primitives.clone();
            expected.sort_by_key(|&(order, texture, _)| (order, texture));
            sort_in_place(&mut primitives, &mut scratch, |&(order, texture, _)| {
                (order, texture)
            });
            assert_eq!(primitives, expected, "seed {seed}");
        }
    }

    #[test]
    fn batches_are_the_runs_of_one_kind_and_texture_in_drawing_order() {
        for seed in 0..500 {
            let mut rng = StdRng::seed_from_u64(seed);
            let mut scene = Scene::default();
            let steps = rng.random_range(0..160);
            paint_randomly(&mut scene, &mut rng, steps);
            scene.finish();

            // Primitives are drawn by order, then kind, then as their list has them.
            let mut primitives = Vec::new();
            macro_rules! list {
                ($list:ident, $kind:ident, $texture:expr) => {
                    primitives.extend(scene.$list.iter().enumerate().map(|(index, primitive)| {
                        let texture: fn(&_) -> Option<AtlasTextureId> = $texture;
                        (
                            primitive.order,
                            PrimitiveKind::$kind,
                            texture(primitive),
                            index,
                        )
                    }))
                };
            }
            list!(shadows, Shadow, |_: &Shadow| None);
            list!(quads, Quad, |_: &Quad| None);
            list!(paths, Path, |_: &PaintedPath| None);
            list!(underlines, Underline, |_: &Underline| None);
            list!(
                monochrome_sprites,
                MonochromeSprite,
                |sprite: &MonochromeSprite| { Some(sprite.tile.texture_id) }
            );
            list!(
                polychrome_sprites,
                PolychromeSprite,
                |sprite: &PolychromeSprite| { Some(sprite.tile.texture_id) }
            );
            list!(native_views, NativeView, |_: &PaintNativeView| None);
            primitives.sort_by_key(|&(order, kind, _, index)| (order, kind, index));

            let mut expected = Vec::new();
            let mut start = 0;
            while let Some(&(_, kind, texture_id, first)) = primitives.get(start) {
                let len = primitives[start..]
                    .iter()
                    .take_while(|primitive| (primitive.1, primitive.2) == (kind, texture_id))
                    .count();
                let range = first..first + len;
                expected.push(format!(
                    "{:?}",
                    match (kind, texture_id) {
                        (PrimitiveKind::Shadow, _) => PrimitiveBatch::Shadows(range),
                        (PrimitiveKind::Quad, _) => PrimitiveBatch::Quads(range),
                        (PrimitiveKind::Path, _) => PrimitiveBatch::Paths(range),
                        (PrimitiveKind::Underline, _) => PrimitiveBatch::Underlines(range),
                        (PrimitiveKind::MonochromeSprite, Some(texture_id)) => {
                            PrimitiveBatch::MonochromeSprites { texture_id, range }
                        }
                        (PrimitiveKind::PolychromeSprite, Some(texture_id)) => {
                            PrimitiveBatch::PolychromeSprites { texture_id, range }
                        }
                        (PrimitiveKind::NativeView, _) => PrimitiveBatch::NativeViews(range),
                        _ => unreachable!(),
                    }
                ));
                start += len;
            }

            let batches = scene
                .batches()
                .map(|batch| format!("{batch:?}"))
                .collect::<Vec<_>>();
            assert_eq!(batches, expected, "seed {seed}");
        }
    }

    #[test]
    fn a_native_view_in_a_layer_is_covered_by_what_the_layer_paints_after_it() {
        let mut scene = Scene::default();
        scene.push_layer();
        scene.insert_primitive(quad(0.));
        scene.insert_primitive(PaintNativeView {
            order: 0,
            id: NativeViewId::for_test(1),
            hitbox_id: HitboxId::placeholder(),
            bounds: square(0.),
            content_mask: ContentMask { bounds: square(0.) },
            background: Hsla::default(),
        });
        scene.insert_primitive(quad(0.));
        // A quad beside the view shares nothing with it, so it isn't held back.
        scene.insert_primitive(quad(20.));
        scene.pop_layer();
        assert_eq!(
            batch_labels(&mut scene),
            ["quads (1)", "native views (1)", "quads (2)"]
        );
    }

    #[test]
    fn a_native_view_painted_twice_is_kept_where_it_was_painted_first() {
        let native_view = |hitbox_id: HitboxId, x: f32| PaintNativeView {
            order: 0,
            id: NativeViewId::for_test(1),
            hitbox_id,
            bounds: square(x),
            content_mask: ContentMask { bounds: square(x) },
            background: Hsla::default(),
        };
        let first_hitbox = HitboxId::placeholder();
        let second_hitbox = first_hitbox.next();
        let mut scene = Scene::default();
        // The quad can't be drawn with the underline it covers, so the first
        // occurrence, painted over both, is drawn after the second, which
        // overlaps nothing.
        scene.insert_primitive(underline(0.));
        scene.insert_primitive(quad(0.));
        scene.insert_primitive(native_view(first_hitbox, 0.));
        scene.insert_primitive(native_view(second_hitbox, 20.));
        scene.finish();

        let shown = scene
            .native_views
            .iter()
            .map(|native_view| native_view.bounds)
            .collect::<Vec<_>>();
        assert_eq!(shown, [square(0.)]);
    }

    #[test]
    fn layers_are_drawn_in_paint_order() {
        // A quad painted after a layer goes above it.
        let mut scene = Scene::default();
        scene.insert_primitive(quad(0.));
        scene.push_layer();
        scene.insert_primitive(underline(0.));
        scene.insert_primitive(underline(5.));
        scene.pop_layer();
        scene.insert_primitive(quad(5.));
        assert_eq!(
            batch_labels(&mut scene),
            ["quads (1)", "underlines (2)", "quads (1)"]
        );

        // A layer goes above the layer painted before it.
        let mut scene = Scene::default();
        scene.push_layer();
        scene.insert_primitive(underline(0.));
        scene.pop_layer();
        scene.push_layer();
        scene.insert_primitive(quad(5.));
        scene.pop_layer();
        assert_eq!(batch_labels(&mut scene), ["underlines (1)", "quads (1)"]);
    }

    #[test]
    fn nested_layers_are_drawn_above_their_parents() {
        // A layer has one draw order, so what it paints after a nested layer
        // still goes below that layer.
        let mut scene = Scene::default();
        scene.push_layer();
        scene.insert_primitive(underline(0.));
        scene.push_layer();
        scene.insert_primitive(quad(5.));
        scene.pop_layer();
        scene.insert_primitive(underline(5.));
        scene.pop_layer();
        assert_eq!(batch_labels(&mut scene), ["underlines (2)", "quads (1)"]);

        // The same holds when the nested layer shares its parent's order.
        let mut scene = Scene::default();
        scene.push_layer();
        scene.insert_primitive(quad(0.));
        scene.push_layer();
        scene.insert_primitive(quad(5.));
        scene.pop_layer();
        scene.insert_primitive(quad(8.));
        scene.pop_layer();
        assert_eq!(batch_labels(&mut scene), ["quads (3)"]);
        assert_eq!(
            scene
                .quads
                .iter()
                .map(|quad| quad.bounds)
                .collect::<Vec<_>>(),
            [square(0.), square(8.), square(5.)]
        );

        // A layer goes above the layers nested in the layer before it.
        let mut scene = Scene::default();
        scene.push_layer();
        scene.push_layer();
        scene.insert_primitive(underline(0.));
        scene.pop_layer();
        scene.pop_layer();
        scene.push_layer();
        scene.insert_primitive(quad(5.));
        scene.pop_layer();
        assert_eq!(batch_labels(&mut scene), ["underlines (1)", "quads (1)"]);
    }
}
