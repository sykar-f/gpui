use crate::shrink::ShrinkPolicy;
use crate::{
    AbsoluteLength, App, Bounds, DefiniteLength, Edges, GridTemplate, Length, PathHash, Pixels,
    Point, Size, Style, StyleRefinement, Window, size,
    util::{
        ceil_to_device_pixel, round_half_toward_zero, round_stroke_to_device_pixel,
        round_to_device_pixel,
    },
};
use gpui_util::collections::FxHashMap;
use slotmap::{DefaultKey, KeyData, SecondaryMap};
use smallvec::SmallVec;
use std::{any::Any, fmt::Debug, ops::Range, sync::LazyLock};
use taffy::{
    TaffyTree, TraversePartialTree as _,
    geometry::{Point as TaffyPoint, Rect as TaffyRect, Size as TaffySize},
    prelude::{max_content, min_content},
    style::AvailableSpace as TaffyAvailableSpace,
    tree::NodeId,
};

#[cfg(feature = "stacker")]
type StackSafe<T> = stacksafe::StackSafe<T>;
#[cfg(not(feature = "stacker"))]
type StackSafe<T> = T;

type NodeContext = StackSafe<Box<dyn Measure>>;

/// Lets a node hold any [`KeyedMeasure`] in a single allocation.
trait Measure: Any {
    /// `final_layout` is false when Taffy is only probing the node's size.
    fn measure(
        &mut self,
        known_dimensions: Size<Option<Pixels>>,
        available_space: Size<AvailableSpace>,
        final_layout: bool,
        window: &mut Window,
        cx: &mut App,
    ) -> Size<Pixels>;
}

/// Replaces `previous` in place when it already holds a `KeyedMeasure<K, F>`, returning
/// whether `reuse` said its cached sizes still apply. Returns `Err((key, measure))` when
/// the node held a measure of a different type and needs a fresh allocation.
///
/// Unlike the rest of a layout request, this reads the node's context, which with the
/// `stacker` feature may only be done from a stack-safe function.
#[cfg_attr(feature = "stacker", stacksafe::stacksafe)]
fn replace_measure_in_place<K, F>(
    previous: &mut NodeContext,
    mut key: K,
    reuse: fn(&mut K, &mut K) -> bool,
    measure: F,
) -> Result<bool, (K, F)>
where
    K: 'static,
    F: FnMut(
            &K,
            Size<Option<Pixels>>,
            Size<AvailableSpace>,
            bool,
            &mut Window,
            &mut App,
        ) -> Size<Pixels>
        + 'static,
{
    let previous: &mut Box<dyn Measure> = previous;
    let Some(previous) = (&mut **previous as &mut dyn Any).downcast_mut::<KeyedMeasure<K, F>>()
    else {
        return Err((key, measure));
    };
    let reused = reuse(&mut key, &mut previous.key);
    previous.key = key;
    previous.measure = measure;
    Ok(reused)
}

fn box_measure<K, F>(key: K, measure: F) -> NodeContext
where
    K: 'static,
    F: FnMut(
            &K,
            Size<Option<Pixels>>,
            Size<AvailableSpace>,
            bool,
            &mut Window,
            &mut App,
        ) -> Size<Pixels>
        + 'static,
{
    let measure: Box<dyn Measure> = Box::new(KeyedMeasure { key, measure });
    #[cfg(feature = "stacker")]
    let measure = StackSafe::new(measure);
    measure
}

/// A measure function and the key describing what its measured size depends on.
struct KeyedMeasure<K, F> {
    key: K,
    measure: F,
}

impl<K, F> Measure for KeyedMeasure<K, F>
where
    K: 'static,
    F: FnMut(
            &K,
            Size<Option<Pixels>>,
            Size<AvailableSpace>,
            bool,
            &mut Window,
            &mut App,
        ) -> Size<Pixels>
        + 'static,
{
    fn measure(
        &mut self,
        known_dimensions: Size<Option<Pixels>>,
        available_space: Size<AvailableSpace>,
        final_layout: bool,
        window: &mut Window,
        cx: &mut App,
    ) -> Size<Pixels> {
        (self.measure)(
            &self.key,
            known_dimensions,
            available_space,
            final_layout,
            window,
            cx,
        )
    }
}

pub struct TaffyLayoutEngine {
    taffy: TaffyTree,
    /// Kept outside of Taffy, whose context map hashes every access and marks a node dirty
    /// whenever its context is replaced.
    contexts: SecondaryMap<DefaultKey, NodeContext>,
    /// Keeps layout nodes alive from one frame to the next, so Taffy's layout cache can
    /// skip subtrees whose styles and children didn't change.
    cache: LayoutCache,
    /// This frame's absolute bounds and layout roots, indexed by node slot.
    frame_nodes: Vec<FrameNode>,
    /// Marks the parts of `frame_nodes` computed this frame. Changed at the end of each
    /// frame, which makes every entry stale, and whenever nodes are removed, so a slot's
    /// entry always describes the node that holds the slot now.
    frame_stamp: u64,
    layout_bounds_scratch_space: Vec<LayoutId>,
    /// The most nodes the tree has held since it was last built, which its storage keeps
    /// room for.
    node_high_water: usize,
    /// Builds the tree again, with storage for what the UI uses, after a spike grew it.
    shrink: ShrinkPolicy,
    /// How many nodes were requested this frame.
    requested_nodes: usize,
    /// How many times a node's Taffy style was set, which marks it and its ancestors dirty.
    #[cfg(test)]
    style_sets: usize,
}

/// What [`TaffyLayoutEngine`] computed for one node this frame.
#[derive(Clone, Copy)]
struct FrameNode {
    /// The node holding the slot when this entry was written.
    id: NodeId,
    /// The frame stamp `bounds` and `outer_origin` were computed at.
    bounds_stamp: u64,
    /// The frame stamp the node was last laid out as a root at.
    root_stamp: u64,
    bounds: Bounds<Pixels>,
    /// Unrounded absolute border-box top-left coordinate in device pixels.
    outer_origin: Point<f32>,
}

impl FrameNode {
    /// An entry with nothing computed, for a slot no node has used yet.
    const VACANT: Self = Self {
        // Slot map keys have a nonzero version, so no node has this id.
        id: NodeId::new(0),
        bounds_stamp: 0,
        root_stamp: 0,
        bounds: Bounds {
            origin: Point {
                x: Pixels(0.),
                y: Pixels(0.),
            },
            size: Size {
                width: Pixels(0.),
                height: Pixels(0.),
            },
        },
        outer_origin: Point { x: 0., y: 0. },
    };
}

/// The index of a node's slot in the Taffy tree's slot map, which reuses the slots of
/// removed nodes.
fn slot_index(id: NodeId) -> usize {
    // A slot map key's FFI form holds its index in the low 32 bits.
    u64::from(id) as u32 as usize
}

/// How many of a scope's later nodes a request looks through for its position, which
/// bounds the cost of a frame whose elements all moved to new positions.
const POSITION_LOOKAHEAD: usize = 64;

/// Layout nodes requested by elements under one element ID path, in request order, with
/// the position of the element below that path (see [`crate::LayoutPosition`]).
///
/// A request reuses the node at its ordinal when that node was requested at the same
/// position last frame. Otherwise it looks for its position among the next nodes,
/// so that an element appearing or disappearing doesn't shift the nodes of every later
/// element, and takes a new node if it finds none. Which node a request reuses only
/// affects how much of Taffy's cache survives: a reused node's style, children and
/// measure function are always brought up to date.
#[derive(Default)]
struct LayoutScope {
    /// How many of `nodes` were requested this frame.
    requested: usize,
    nodes: SmallVec<[(u64, NodeId); 4]>,
}

struct CachedNode {
    /// What the node's Taffy style was converted from, compared before converting again.
    source: LayoutSource,
    /// The last frame the node was requested in.
    frame: u64,
    /// The device-pixel lengths `stretch_auto_size_to_fill` gave the node's `auto` width
    /// and height (`None` for a dimension it left alone), if it changed the Taffy style
    /// since the style was converted.
    stretched: Option<Size<Option<f32>>>,
    /// The last frame `stretch_auto_size_to_fill` was applied to the node in.
    stretched_frame: u64,
}

/// `Style::default()`, which requests pass with [`default_refinement`] to say that their
/// style is the default one.
pub(crate) fn default_style() -> &'static Style {
    static DEFAULT_STYLE: LazyLock<Style> = LazyLock::new(Style::default);
    &DEFAULT_STYLE
}

/// The refinement that refines nothing. A request that passes this very instance, which
/// can't change, has the default style, which a node that had it too can tell without
/// comparing any field.
pub(crate) fn default_refinement() -> &'static StyleRefinement {
    static DEFAULT_REFINEMENT: LazyLock<StyleRefinement> = LazyLock::new(StyleRefinement::default);
    &DEFAULT_REFINEMENT
}

fn is_default_refinement(refinement: &StyleRefinement) -> bool {
    std::ptr::eq(refinement, default_refinement())
}

/// What a node's Taffy style was converted from.
enum LayoutSource {
    /// The style's layout fields.
    Resolved(LayoutStyle),
    /// The layout fields of the refinement that `Style::default()` was refined with to
    /// give the style. Comparing these is cheaper: most of them are `None`.
    Refined(LayoutRefinement),
    /// `Style::default()`, requested with [`default_refinement`].
    Default { rem_size: Pixels, scale_factor: f32 },
}

impl LayoutSource {
    fn new(
        style: LayoutStyle,
        refinement: Option<&StyleRefinement>,
        rem_size: Pixels,
        scale_factor: f32,
    ) -> Self {
        match refinement {
            Some(refinement) => Self::refined(refinement, rem_size, scale_factor),
            None => Self::Resolved(style),
        }
    }

    fn refined(refinement: &StyleRefinement, rem_size: Pixels, scale_factor: f32) -> Self {
        if is_default_refinement(refinement) {
            Self::Default {
                rem_size,
                scale_factor,
            }
        } else {
            Self::Refined(LayoutRefinement::new(refinement, rem_size, scale_factor))
        }
    }

    /// Whether a style converts to the same Taffy style as the source did. With a
    /// refinement, `style` must be `Style::default()` refined with it.
    #[inline]
    fn matches(
        &self,
        style: &Style,
        refinement: Option<&StyleRefinement>,
        rem_size: Pixels,
        scale_factor: f32,
    ) -> bool {
        match (self, refinement) {
            (Self::Refined(source), Some(refinement)) => {
                source.matches(refinement, rem_size, scale_factor)
            }
            (Self::Resolved(source), _) => source.matches(style, rem_size, scale_factor),
            (
                Self::Default {
                    rem_size: source_rem_size,
                    scale_factor: source_scale_factor,
                },
                Some(refinement),
            ) => {
                is_default_refinement(refinement)
                    && *source_rem_size == rem_size
                    && *source_scale_factor == scale_factor
            }
            (Self::Refined(_) | Self::Default { .. }, None) => false,
        }
    }
}

#[derive(Default)]
struct LayoutCache {
    scopes: FxHashMap<PathHash, LayoutScope>,
    nodes: SecondaryMap<DefaultKey, CachedNode>,
    /// Nodes no element requested last frame, detached from the tree. A request that
    /// misses reuses one before allocating, and those still unused at the end of this
    /// frame are removed.
    free_nodes: Vec<NodeId>,
    /// Requested nodes that kept the style a root's stretch gave them in an earlier
    /// frame. Unless stretched again this frame, they get their own style back before
    /// anything is laid out.
    stretched_nodes: Vec<NodeId>,
    frame: u64,
    /// Scale factor Taffy's cached device-pixel styles and measurements were computed at.
    scale_factor: Option<f32>,
}

fn node_key(id: NodeId) -> DefaultKey {
    KeyData::from_ffi(id.into()).into()
}

/// The tree is not rebuilt to give back storage below this many nodes, about 1.5 MB.
const MIN_RETAINED_LAYOUT_NODES: usize = 1024;

const EXPECT_MESSAGE: &str = "we should avoid taffy layout errors by construction if possible";

impl TaffyLayoutEngine {
    pub fn new() -> Self {
        let mut taffy = TaffyTree::new();
        taffy.disable_rounding();
        TaffyLayoutEngine {
            taffy,
            contexts: SecondaryMap::new(),
            cache: LayoutCache::default(),
            frame_nodes: Vec::new(),
            frame_stamp: 1,
            layout_bounds_scratch_space: Vec::new(),
            node_high_water: 0,
            shrink: ShrinkPolicy::default(),
            requested_nodes: 0,
            #[cfg(test)]
            style_sets: 0,
        }
    }

    /// Drops every layout node kept from earlier frames, so the next frame builds its
    /// tree from scratch.
    pub(crate) fn clear_layout_cache(&mut self) {
        self.taffy.clear();
        self.contexts.clear();
        self.cache = LayoutCache::default();
        self.frame_stamp += 1;
    }

    /// Clears the layout cache when the window's scale factor changes. Taffy stores styles
    /// and measured leaf sizes in device pixels, so none of the cached layouts apply at a
    /// different scale factor.
    pub(crate) fn clear_if_scale_factor_changed(&mut self, scale_factor: f32) {
        if self
            .cache
            .scale_factor
            .is_some_and(|previous| previous != scale_factor)
        {
            self.clear_layout_cache();
        }
        self.cache.scale_factor = Some(scale_factor);
    }

    pub(crate) fn child_count(&self, id: LayoutId) -> usize {
        self.taffy.child_count(id.0)
    }

    pub(crate) fn child_at_index(&self, id: LayoutId, index: usize) -> LayoutId {
        self.taffy
            .child_at_index(id.0, index)
            .expect(EXPECT_MESSAGE)
            .into()
    }

    #[cfg(test)]
    pub(crate) fn style_sets(&self) -> usize {
        self.style_sets
    }

    /// Ends the frame: nodes that weren't requested during it are evicted.
    ///
    /// `needed_nodes` is how many nodes drawing the whole window would request, which is more
    /// than this frame requested when cached views were reused: the tree keeps room for them.
    pub fn clear(&mut self, needed_nodes: usize) {
        self.node_high_water = self.node_high_water.max(self.taffy.total_node_count());
        self.restore_stale_stretches();
        self.cache
            .evict_unrequested(&mut self.taffy, &mut self.contexts);
        self.frame_stamp += 1;
        self.requested_nodes = 0;
        if self
            .shrink
            .record(
                self.taffy.total_node_count().max(needed_nodes),
                self.node_high_water,
                MIN_RETAINED_LAYOUT_NODES,
            )
            .is_some()
        {
            self.release_storage();
        }
    }

    /// How many nodes were requested so far this frame.
    pub(crate) fn requested_nodes(&self) -> usize {
        self.requested_nodes
    }

    /// The nodes the tree holds: those requested last frame, and those kept for reuse.
    pub(crate) fn node_count(&self) -> usize {
        self.taffy.total_node_count()
    }

    #[cfg(test)]
    pub(crate) fn node_high_water(&self) -> usize {
        self.node_high_water
    }

    /// Drops every node and the storage of the tree and the maps beside it, which keep the
    /// size of the largest tree they held: the next frame builds its tree from scratch, in
    /// storage sized for it.
    fn release_storage(&mut self) {
        let mut taffy = TaffyTree::new();
        taffy.disable_rounding();
        self.taffy = taffy;
        self.contexts = SecondaryMap::new();
        self.cache = LayoutCache {
            scale_factor: self.cache.scale_factor,
            ..LayoutCache::default()
        };
        self.frame_nodes = Vec::new();
        self.layout_bounds_scratch_space = Vec::new();
        self.frame_stamp += 1;
        self.node_high_water = 0;
    }

    /// The node's entry in `frame_nodes`, emptied if it described an earlier holder of
    /// the node's slot.
    fn frame_node(&mut self, id: NodeId) -> &mut FrameNode {
        let slot = slot_index(id);
        if slot >= self.frame_nodes.len() {
            self.frame_nodes.resize(slot + 1, FrameNode::VACANT);
        }
        let node = &mut self.frame_nodes[slot];
        if node.id != id {
            *node = FrameNode {
                id,
                ..FrameNode::VACANT
            };
        }
        node
    }

    /// Requests a node for `style`. If `refinement` is given, `style` must be
    /// `Style::default()` refined with it.
    pub fn request_layout(
        &mut self,
        (scope, position): (PathHash, u64),
        style: &Style,
        refinement: Option<&StyleRefinement>,
        rem_size: Pixels,
        scale_factor: f32,
        children: &[LayoutId],
    ) -> LayoutId {
        let id = self.acquire_node(
            (scope, position),
            style,
            refinement,
            rem_size,
            scale_factor,
            children,
        );
        if self.contexts.remove(node_key(id)).is_some() {
            self.taffy.mark_dirty(id).expect(EXPECT_MESSAGE);
        }
        id.into()
    }

    /// See [`Window::request_keyed_measure`].
    pub(crate) fn request_keyed_measure<K, F>(
        &mut self,
        (scope, position): (PathHash, u64),
        style: &Style,
        refinement: Option<&StyleRefinement>,
        rem_size: Pixels,
        scale_factor: f32,
        key: K,
        reuse: fn(&mut K, &mut K) -> bool,
        measure: F,
    ) -> LayoutId
    where
        K: 'static,
        F: FnMut(
                &K,
                Size<Option<Pixels>>,
                Size<AvailableSpace>,
                bool,
                &mut Window,
                &mut App,
            ) -> Size<Pixels>
            + 'static,
    {
        let id = self.acquire_node(
            (scope, position),
            style,
            refinement,
            rem_size,
            scale_factor,
            &[],
        );
        let key_id = node_key(id);
        // A measure that measures the same as the node's previous one keeps the sizes
        // Taffy cached from it; any other must invalidate them. Updating a same-type
        // context in place avoids allocating and freeing a Box on steady-state frames.
        let reused = if let Some(previous) = self.contexts.get_mut(key_id) {
            match replace_measure_in_place(previous, key, reuse, measure) {
                Ok(reused) => reused,
                Err((key, measure)) => {
                    *previous = box_measure(key, measure);
                    false
                }
            }
        } else {
            self.contexts.insert(key_id, box_measure(key, measure));
            false
        };
        if !reused {
            self.taffy.mark_dirty(id).expect(EXPECT_MESSAGE);
        }
        id.into()
    }

    fn acquire_node(
        &mut self,
        (scope, position): (PathHash, u64),
        style: &Style,
        refinement: Option<&StyleRefinement>,
        rem_size: Pixels,
        scale_factor: f32,
        children: &[LayoutId],
    ) -> NodeId {
        // This is safe because LayoutId is repr(transparent) to taffy::tree::NodeId.
        let children = LayoutId::to_taffy_slice(children);
        let taffy = &mut self.taffy;
        let cache = &mut self.cache;

        self.requested_nodes += 1;
        let frame = cache.frame;
        let scope = cache.scopes.entry(scope).or_default();
        let ordinal = scope.requested;
        scope.requested += 1;
        let retained = match scope.nodes.get(ordinal) {
            Some(&(retained_position, id)) if retained_position == position => Some(id),
            Some(_) => {
                let later = scope.nodes[ordinal + 1..]
                    .iter()
                    .take(POSITION_LOOKAHEAD)
                    .position(|&(retained_position, _)| retained_position == position);
                later.map(|offset| {
                    scope.nodes.swap(ordinal, ordinal + 1 + offset);
                    scope.nodes[ordinal].1
                })
            }
            None => None,
        };
        let id = if let Some(id) = retained {
            let node = &mut cache.nodes[node_key(id)];
            debug_assert_ne!(
                node.frame, frame,
                "layout node requested twice in one frame"
            );
            if !node
                .source
                .matches(style, refinement, rem_size, scale_factor)
            {
                let layout_style = LayoutStyle::new(style, rem_size, scale_factor);
                let taffy_style = layout_style.to_taffy();
                node.source = LayoutSource::new(layout_style, refinement, rem_size, scale_factor);
                node.stretched = None;
                if taffy.style(id).expect(EXPECT_MESSAGE) != &taffy_style {
                    taffy.set_style(id, taffy_style).expect(EXPECT_MESSAGE);
                    #[cfg(test)]
                    {
                        self.style_sets += 1;
                    }
                }
            } else {
                #[cfg(any(test, all(debug_assertions, feature = "test-support")))]
                assert_eq!(
                    taffy.style(id).expect(EXPECT_MESSAGE),
                    &stretch_taffy_style(
                        LayoutStyle::new(style, rem_size, scale_factor).to_taffy(),
                        node.stretched
                    ),
                    "a layout node's style was kept although its element's style converts \
                     to a different one"
                );
                if let (LayoutSource::Resolved(_), Some(refinement)) = (&node.source, refinement) {
                    // Compares the refinement next time, which is cheaper.
                    node.source = LayoutSource::refined(refinement, rem_size, scale_factor);
                }
                if node.stretched.is_some() {
                    // Stretching it again to the same size, as a root, leaves it untouched.
                    cache.stretched_nodes.push(id);
                }
            }
            if !taffy.child_ids(id).eq(children.iter().copied()) {
                taffy.set_children(id, children).expect(EXPECT_MESSAGE);
            }
            id
        } else {
            let layout_style = LayoutStyle::new(style, rem_size, scale_factor);
            let taffy_style = layout_style.to_taffy();
            let source = LayoutSource::new(layout_style, refinement, rem_size, scale_factor);
            let id = if let Some(id) = cache.free_nodes.pop() {
                taffy.set_style(id, taffy_style).expect(EXPECT_MESSAGE);
                #[cfg(test)]
                {
                    self.style_sets += 1;
                }
                let node = &mut cache.nodes[node_key(id)];
                node.source = source;
                node.stretched = None;
                id
            } else {
                let id = taffy.new_leaf(taffy_style).expect(EXPECT_MESSAGE);
                let node = CachedNode {
                    source,
                    frame,
                    stretched: None,
                    stretched_frame: 0,
                };
                cache.nodes.insert(node_key(id), node);
                id
            };
            if !children.is_empty() {
                // Unlike `new_with_children`, this detaches children from their previous parents.
                taffy.set_children(id, children).expect(EXPECT_MESSAGE);
            }
            scope.nodes.insert(ordinal, (position, id));
            id
        };

        cache.nodes[node_key(id)].frame = frame;
        id
    }

    /// Treats any `auto` dimension of the given node's style as filling `size`.
    ///
    /// This is applied to window roots before layout so they behave like the
    /// root element on the web, which stretches to fill the initial containing
    /// block (the viewport) unless given an explicit size. Explicitly styled
    /// dimensions are preserved.
    pub fn stretch_auto_size_to_fill(
        &mut self,
        id: LayoutId,
        size: Size<Pixels>,
        scale_factor: f32,
    ) {
        let width = round_to_device_pixel(size.width.0, scale_factor);
        let height = round_to_device_pixel(size.height.0, scale_factor);
        let frame = self.cache.frame;
        let node = self.cache.nodes.get_mut(node_key(id.0));
        let stretched = if let Some(node) = node
            && let Some(kept) = node.stretched
        {
            // The node kept last frame's stretch: its style is unchanged, so the same
            // dimensions are `auto`.
            node.stretched_frame = frame;
            let stretched = Size {
                width: kept.width.map(|_| width),
                height: kept.height.map(|_| height),
            };
            if stretched == kept {
                return;
            }
            node.stretched = Some(stretched);
            stretched
        } else {
            let style = self.taffy.style(id.0).expect(EXPECT_MESSAGE);
            let stretched = Size {
                width: style.size.width.is_auto().then_some(width),
                height: style.size.height.is_auto().then_some(height),
            };
            if stretched.width.is_none() && stretched.height.is_none() {
                return;
            }
            // The node's style must be restored before it is laid out in a frame that
            // doesn't stretch it again; it may not be a root by then.
            if let Some(node) = self.cache.nodes.get_mut(node_key(id.0)) {
                node.stretched = Some(stretched);
                node.stretched_frame = frame;
            }
            stretched
        };
        let style = self.taffy.style(id.0).expect(EXPECT_MESSAGE).clone();
        self.set_taffy_style(id.0, stretch_taffy_style(style, Some(stretched)));
    }

    /// Gives back their own style to the nodes that kept a stretch from an earlier frame
    /// and were not stretched again in this one.
    fn restore_stale_stretches(&mut self) {
        if self.cache.stretched_nodes.is_empty() {
            return;
        }
        let frame = self.cache.frame;
        for id in std::mem::take(&mut self.cache.stretched_nodes) {
            let Some(node) = self.cache.nodes.get_mut(node_key(id)) else {
                continue;
            };
            if node.stretched_frame == frame {
                continue;
            }
            let Some(stretched) = node.stretched.take() else {
                continue;
            };
            let mut style = self.taffy.style(id).expect(EXPECT_MESSAGE).clone();
            if stretched.width.is_some() {
                style.size.width = taffy::style::Dimension::auto();
            }
            if stretched.height.is_some() {
                style.size.height = taffy::style::Dimension::auto();
            }
            self.set_taffy_style(id, style);
        }
    }

    fn set_taffy_style(&mut self, id: NodeId, style: taffy::style::Style) {
        self.taffy.set_style(id, style).expect(EXPECT_MESSAGE);
        #[cfg(test)]
        {
            self.style_sets += 1;
        }
    }

    // Used to understand performance
    #[allow(dead_code)]
    fn count_all_children(&self, parent: LayoutId) -> anyhow::Result<u32> {
        let mut count = 0;

        for child in self.taffy.children(parent.0)? {
            // Count this child.
            count += 1;

            // Count all of this child's children.
            count += self.count_all_children(LayoutId(child))?
        }

        Ok(count)
    }

    // Used to understand performance
    #[allow(dead_code)]
    fn max_depth(&self, depth: u32, parent: LayoutId) -> anyhow::Result<u32> {
        println!(
            "{parent:?} at depth {depth} has {} children",
            self.taffy.child_count(parent.0)
        );

        let mut max_child_depth = 0;

        for child in self.taffy.children(parent.0)? {
            max_child_depth = std::cmp::max(max_child_depth, self.max_depth(0, LayoutId(child))?);
        }

        Ok(depth + 1 + max_child_depth)
    }

    // Used to understand performance
    #[allow(dead_code)]
    fn get_edges(&self, parent: LayoutId) -> anyhow::Result<Vec<(LayoutId, LayoutId)>> {
        let mut edges = Vec::new();

        for child in self.taffy.children(parent.0)? {
            edges.push((parent, LayoutId(child)));

            edges.extend(self.get_edges(LayoutId(child))?);
        }

        Ok(edges)
    }

    #[cfg_attr(feature = "stacker", stacksafe::stacksafe)]
    pub fn compute_layout(
        &mut self,
        id: LayoutId,
        available_space: Size<AvailableSpace>,
        window: &mut Window,
        cx: &mut App,
    ) {
        // Leaving this here until we have a better instrumentation approach.
        // println!("Laying out {} children", self.count_all_children(id)?);
        // println!("Max layout depth: {}", self.max_depth(0, id)?);

        // Output the edges (branches) of the tree in Mermaid format for visualization.
        // println!("Edges:");
        // for (a, b) in self.get_edges(id)? {
        //     println!("N{} --> N{}", u64::from(a), u64::from(b));
        // }
        //

        self.restore_stale_stretches();

        // A node computed as a root may still be attached to a parent from an earlier
        // frame that no element requested in this one. Its layout must not be relative to
        // that parent.
        let cache = &self.cache;
        if let Some(parent) = self.taffy.parent(id.0)
            && cache
                .nodes
                .get(node_key(parent))
                .is_none_or(|node| node.frame != cache.frame)
        {
            self.taffy.remove_child(parent, id.0).expect(EXPECT_MESSAGE);
        }

        let stamp = self.frame_stamp;
        let root = self.frame_node(id.0);
        if root.root_stamp != stamp {
            root.root_stamp = stamp;
        } else {
            let stack = &mut self.layout_bounds_scratch_space;
            stack.push(id);
            while let Some(id) = stack.pop() {
                if let Some(node) = self.frame_nodes.get_mut(slot_index(id.0))
                    && node.id == id.0
                {
                    node.bounds_stamp = 0;
                }
                stack.extend(self.taffy.child_ids(id.into()).map(LayoutId::from));
            }
        }

        let scale_factor = window.scale_factor();

        let transform = |v: AvailableSpace| match v {
            AvailableSpace::Definite(pixels) => {
                AvailableSpace::Definite(Pixels(pixels.0 * scale_factor))
            }
            AvailableSpace::MinContent => AvailableSpace::MinContent,
            AvailableSpace::MaxContent => AvailableSpace::MaxContent,
        };
        let available_space = size(
            transform(available_space.width),
            transform(available_space.height),
        );

        let contexts = &mut self.contexts;
        self.taffy
            .compute_layout_with_measure(
                id.into(),
                available_space.into(),
                |input, id, _, style| {
                    let node_context = contexts.get_mut(node_key(id));
                    taffy::compute_leaf_layout(
                        input,
                        style,
                        |_, _| 0.0,
                        |known_dimensions, available_space| {
                            let Some(node_context) = node_context else {
                                return taffy::geometry::Size::default();
                            };

                            let known_dimensions = Size {
                                width: known_dimensions.width.map(|e| Pixels(e / scale_factor)),
                                height: known_dimensions.height.map(|e| Pixels(e / scale_factor)),
                            };

                            let available_space: Size<AvailableSpace> = available_space.into();
                            let untransform = |ev: AvailableSpace| match ev {
                                AvailableSpace::Definite(pixels) => {
                                    AvailableSpace::Definite(Pixels(pixels.0 / scale_factor))
                                }
                                AvailableSpace::MinContent => AvailableSpace::MinContent,
                                AvailableSpace::MaxContent => AvailableSpace::MaxContent,
                            };
                            let available_space = size(
                                untransform(available_space.width),
                                untransform(available_space.height),
                            );

                            let final_layout = input.run_mode == taffy::RunMode::PerformLayout;
                            let measured_size = node_context.measure(
                                known_dimensions,
                                available_space,
                                final_layout,
                                window,
                                cx,
                            );
                            snap_measured_size_to_device_pixels(measured_size, scale_factor).into()
                        },
                    )
                },
            )
            .expect(EXPECT_MESSAGE);
    }

    // Pixel snapping
    //
    // Painting primitives at non-integer pixel coordinates produces blurry
    // output. Pixel snapping converts layout coordinates into integer
    // device-pixel coordinates so painted edges land exactly on physical
    // pixel boundaries.
    //
    // Non-integer coordinates can arise for several reasons, including:
    //   - flex distribution, percentages, centering, and text measurement
    //     can produce fractional element sizes and positions;
    //   - at fractional scale factors (for example 125% or 150%), integer
    //     logical-pixel values can map to non-integer device-pixel values.
    //
    // We pixel-snap by rounding in device-pixel space, after multiplying
    // by `scale_factor`, so that snapping targets physical pixels. Bounds
    // are divided by `scale_factor` before being returned to GPUI.
    //
    // Midpoints are rounded toward zero. This is a stylistic choice: a
    // 1-logical-pixel line at 150% scale should render as 1 dp rather than
    // 2 dp.
    //
    // Pixel snapping is done in two phases:
    //
    //  1. Pre-layout metric snapping. Before Taffy computes layout, all
    //     authored absolute lengths are rounded in `to_taffy`. This
    //     includes borders, padding, gaps, and explicit sizes.
    //     Custom-measured leaf nodes have their measured sizes rounded up
    //     to integer device-pixel lengths.
    //
    //  2. Post-layout edge snapping. After Taffy resolves the tree, layout
    //     relationships such as flex shares, grid tracks, percentages, and
    //     centering can produce new fractional edge positions. Boxes now
    //     have edges in absolute coordinates, and snapping must decide
    //     where those edges land on the device-pixel grid.
    //
    // Ideally, post-layout snapping would satisfy:
    //
    //  - Edge closure. Two raw layout edges at the same absolute position
    //    should snap to the same pixel column.
    //  - Translation stability. A component's internal geometry should not
    //    change when it moves to a new absolute position.
    //
    // These goals are in tension because rounding is not associative.
    // The simple local schemes make different tradeoffs:
    //
    //  - Absolute edge rounding gives each window coordinate one answer,
    //    so coincident edges always close globally. But a span's snapped
    //    length is `round(far) - round(near)`, which may change by 1 dp
    //    as its absolute origin moves.
    //
    //  - Parent-relative edge rounding rounds each child inside its
    //    parent's coordinate space. This guarantees translation stability,
    //    but a shared edge reached through different parents can
    //    accumulate different rounding, causing non-closure between
    //    cousins.
    //
    //  - Length rounding rounds each width, height, and thickness
    //    independently and then places boxes from those rounded lengths.
    //    Sizes stay stable under translation, but neighboring boxes derive
    //    their shared boundary from different sources, so closure is not
    //    guaranteed.
    //
    // We apply absolute edge rounding for each element's outer box in
    // post-layout rounding to preserve closure. Border and padding widths
    // are not touched by post-layout rounding; they keep their pre-layout
    // rounded value so that they remain stable under translation.
    //
    // This gives both closure and translation stability in the case that
    // all local metrics are integer device-pixel lengths. Pre-layout
    // rounding covers that in most cases. The exception is metrics
    // resolved by layout relationships, such as percentages. Outer box
    // edges will still close globally, and painted border widths are still
    // snapped independently, but the raw content-box origin can carry a
    // 1dp residual into descendants.

    pub fn layout_bounds(&mut self, id: LayoutId, scale_factor: f32) -> Bounds<Pixels> {
        let stamp = self.frame_stamp;
        if let Some(node) = self.frame_nodes.get(slot_index(id.0))
            && node.id == id.0
            && node.bounds_stamp == stamp
        {
            return node.bounds;
        }

        let layout = self.taffy.layout(id.into()).expect(EXPECT_MESSAGE);
        let layout_location = layout.location;
        let layout_size = layout.size;
        let parent = self.taffy.parent(id.0);

        let absolute_outer_origin = match parent {
            Some(parent_id) => {
                self.layout_bounds(parent_id.into(), scale_factor);
                let parent = &self.frame_nodes[slot_index(parent_id)];
                debug_assert!(
                    parent.id == parent_id && parent.bounds_stamp == stamp,
                    "parent absolute outer origin should be cached"
                );
                parent.outer_origin + Point::from(layout_location)
            }
            None => Point::from(layout_location),
        };

        let absolute_far = absolute_outer_origin + Point::from(Size::from(layout_size));
        let snapped_bounds = Bounds::from_corners(
            absolute_outer_origin.map(round_half_toward_zero),
            absolute_far.map(round_half_toward_zero),
        );

        let bounds = (snapped_bounds / scale_factor).map(Pixels);
        let node = self.frame_node(id.0);
        node.bounds_stamp = stamp;
        node.bounds = bounds;
        node.outer_origin = absolute_outer_origin;
        bounds
    }
}

impl LayoutCache {
    fn evict_unrequested(
        &mut self,
        taffy: &mut TaffyTree,
        contexts: &mut SecondaryMap<DefaultKey, NodeContext>,
    ) {
        for id in self.free_nodes.drain(..) {
            self.nodes.remove(node_key(id));
            taffy.remove(id).expect(EXPECT_MESSAGE);
        }

        let free_nodes = &mut self.free_nodes;
        self.scopes.retain(|_, scope| {
            let requested = std::mem::take(&mut scope.requested);
            free_nodes.extend(scope.nodes.drain(requested..).map(|(_, id)| id));
            requested > 0
        });

        // Every node an element requested this frame had its children set to nodes also
        // requested this frame, so an unrequested node's parent is unrequested too (or it
        // has none). Clearing their children therefore detaches all of them without
        // touching the live tree. Measure functions can hold on to anything, so they're
        // dropped now rather than when the node is reused or removed.
        for &id in &self.free_nodes {
            contexts.remove(node_key(id));
            if taffy.child_count(id) > 0 {
                taffy.set_children(id, &[]).expect(EXPECT_MESSAGE);
            }
        }
        debug_assert!(self.free_nodes.iter().all(|&id| taffy.parent(id).is_none()));
        self.frame += 1;
    }
}

/// A unique identifier for a layout node, generated when requesting a layout from Taffy
#[derive(Copy, Clone, Eq, PartialEq, Debug)]
#[repr(transparent)]
pub struct LayoutId(NodeId);

impl LayoutId {
    fn to_taffy_slice(node_ids: &[Self]) -> &[taffy::NodeId] {
        // SAFETY: LayoutId is repr(transparent) to taffy::tree::NodeId.
        unsafe { std::mem::transmute::<&[LayoutId], &[taffy::NodeId]>(node_ids) }
    }
}

impl std::hash::Hash for LayoutId {
    fn hash<H: std::hash::Hasher>(&self, state: &mut H) {
        u64::from(self.0).hash(state);
    }
}

impl From<NodeId> for LayoutId {
    fn from(node_id: NodeId) -> Self {
        Self(node_id)
    }
}

impl From<LayoutId> for NodeId {
    fn from(layout_id: LayoutId) -> NodeId {
        layout_id.0
    }
}

/// `style` with the dimensions `stretched` names set to its lengths.
fn stretch_taffy_style(
    mut style: taffy::style::Style,
    stretched: Option<Size<Option<f32>>>,
) -> taffy::style::Style {
    if let Some(stretched) = stretched {
        if let Some(width) = stretched.width {
            style.size.width = taffy::style::Dimension::length(width);
        }
        if let Some(height) = stretched.height {
            style.size.height = taffy::style::Dimension::length(height);
        }
    }
    style
}

fn snap_measured_size_to_device_pixels(size: Size<Pixels>, scale_factor: f32) -> Size<f32> {
    size.map(|d| ceil_to_device_pixel(d.0.max(0.0), scale_factor))
}

fn border_widths_to_taffy(
    widths: &Edges<AbsoluteLength>,
    rem_size: Pixels,
    scale_factor: f32,
) -> TaffyRect<taffy::style::LengthPercentage> {
    let snap = |w: &AbsoluteLength| {
        taffy::style::LengthPercentage::length(round_stroke_to_device_pixel(
            w.to_pixels(rem_size).0,
            scale_factor,
        ))
    };
    TaffyRect {
        top: snap(&widths.top),
        right: snap(&widths.right),
        bottom: snap(&widths.bottom),
        left: snap(&widths.left),
    }
}

trait ToTaffy<Output> {
    fn to_taffy(&self, rem_size: Pixels, scale_factor: f32) -> Output;
}

// Conversion reads the copied fields, not `Style`, so a field can't affect layout
// without also being compared to decide whether to convert again. The same list gives
// the fields of a `StyleRefinement` those fields are refined from, so a field can't
// affect layout without also being compared when a request names its refinement.
macro_rules! layout_style {
    ($($field:ident: $field_type:ty => $refinement_type:ty),* $(,)?) => {
        /// The fields of a [`Style`] that affect layout, and what their lengths are
        /// resolved against.
        #[derive(Clone, Debug)]
        struct LayoutStyle {
            rem_size: Pixels,
            scale_factor: f32,
            $($field: $field_type,)*
        }

        impl LayoutStyle {
            fn new(style: &Style, rem_size: Pixels, scale_factor: f32) -> Self {
                Self {
                    rem_size,
                    scale_factor,
                    $($field: Clone::clone(&style.$field),)*
                }
            }

            fn matches(&self, style: &Style, rem_size: Pixels, scale_factor: f32) -> bool {
                self.rem_size == rem_size
                    && self.scale_factor == scale_factor
                    $(&& self.$field == style.$field)*
            }
        }

        /// The fields of a [`StyleRefinement`] that refine the fields of a [`Style`]
        /// that affect layout, and what their lengths are resolved against. Refining
        /// `Style::default()` with two refinements whose fields here are equal gives two
        /// styles whose fields in [`LayoutStyle`] are equal.
        #[derive(Clone, Debug)]
        struct LayoutRefinement {
            rem_size: Pixels,
            scale_factor: f32,
            $($field: $refinement_type,)*
        }

        impl LayoutRefinement {
            fn new(refinement: &StyleRefinement, rem_size: Pixels, scale_factor: f32) -> Self {
                Self {
                    rem_size,
                    scale_factor,
                    $($field: Clone::clone(&refinement.$field),)*
                }
            }

            fn matches(
                &self,
                refinement: &StyleRefinement,
                rem_size: Pixels,
                scale_factor: f32,
            ) -> bool {
                self.rem_size == rem_size
                    && self.scale_factor == scale_factor
                    $(&& self.$field == refinement.$field)*
            }
        }
    };
}

layout_style! {
    display: crate::Display => Option<crate::Display>,
    overflow: Point<crate::Overflow> => crate::PointRefinement<crate::Overflow>,
    scrollbar_width: AbsoluteLength => Option<AbsoluteLength>,
    position: crate::Position => Option<crate::Position>,
    inset: Edges<Length> => crate::EdgesRefinement<Length>,
    size: Size<Length> => crate::SizeRefinement<Length>,
    min_size: Size<Length> => crate::SizeRefinement<Length>,
    max_size: Size<Length> => crate::SizeRefinement<Length>,
    aspect_ratio: Option<f32> => Option<f32>,
    margin: Edges<Length> => crate::EdgesRefinement<Length>,
    padding: Edges<DefiniteLength> => crate::EdgesRefinement<DefiniteLength>,
    border_widths: Edges<AbsoluteLength> => crate::EdgesRefinement<AbsoluteLength>,
    align_items: Option<crate::AlignItems> => Option<crate::AlignItems>,
    align_self: Option<crate::AlignSelf> => Option<crate::AlignSelf>,
    align_content: Option<crate::AlignContent> => Option<crate::AlignContent>,
    justify_content: Option<crate::JustifyContent> => Option<crate::JustifyContent>,
    gap: Size<DefiniteLength> => crate::SizeRefinement<DefiniteLength>,
    flex_direction: crate::FlexDirection => Option<crate::FlexDirection>,
    flex_wrap: crate::FlexWrap => Option<crate::FlexWrap>,
    flex_basis: Length => Option<Length>,
    flex_grow: f32 => Option<f32>,
    flex_shrink: f32 => Option<f32>,
    grid_rows: Option<GridTemplate> => Option<GridTemplate>,
    grid_cols: Option<GridTemplate> => Option<GridTemplate>,
    grid_location: Option<crate::GridLocation> => Option<crate::GridLocation>,
}

impl LayoutStyle {
    fn to_taffy(&self) -> taffy::style::Style {
        use taffy::style_helpers::{fr, length, minmax, repeat};

        let rem_size = self.rem_size;
        let scale_factor = self.scale_factor;

        fn to_grid_line(
            placement: &Range<crate::GridPlacement>,
        ) -> taffy::Line<taffy::GridPlacement> {
            taffy::Line {
                start: placement.start.into(),
                end: placement.end.into(),
            }
        }

        fn to_grid_repeat<T: taffy::style::CheapCloneStr>(
            unit: &Option<GridTemplate>,
        ) -> Vec<taffy::GridTemplateComponent<T>> {
            unit.map(|template| {
                match template.min_size {
                    // grid-template-*: repeat(<number>, minmax(0, 1fr));
                    crate::GridTemplateMinSize::Zero => {
                        vec![repeat(
                            template.repeat,
                            vec![minmax(length(0.0_f32), fr(1.0_f32))],
                        )]
                    }
                    // grid-template-*: repeat(<number>, minmax(min-content, 1fr));
                    crate::GridTemplateMinSize::MinContent => {
                        vec![repeat(
                            template.repeat,
                            vec![minmax(min_content(), fr(1.0_f32))],
                        )]
                    }
                    // grid-template-*: repeat(<number>, minmax(0, max-content))
                    crate::GridTemplateMinSize::MaxContent => {
                        vec![repeat(
                            template.repeat,
                            vec![minmax(length(0.0_f32), max_content())],
                        )]
                    }
                }
            })
            .unwrap_or_default()
        }

        taffy::style::Style {
            display: self.display.into(),
            overflow: self.overflow.into(),
            scrollbar_width: self.scrollbar_width.to_taffy(rem_size, scale_factor),
            position: self.position.into(),
            inset: self.inset.to_taffy(rem_size, scale_factor),
            size: self.size.to_taffy(rem_size, scale_factor),
            min_size: self.min_size.to_taffy(rem_size, scale_factor),
            max_size: self.max_size.to_taffy(rem_size, scale_factor),
            aspect_ratio: self.aspect_ratio,
            margin: self.margin.to_taffy(rem_size, scale_factor),
            padding: self.padding.to_taffy(rem_size, scale_factor),
            border: border_widths_to_taffy(&self.border_widths, rem_size, scale_factor),
            align_items: self.align_items.map(Into::into).unwrap_or_default(),
            align_self: self.align_self.map(|x| x.into()),
            align_content: self.align_content.map(Into::into).unwrap_or_default(),
            justify_content: self.justify_content.map(Into::into).unwrap_or_default(),
            gap: self.gap.to_taffy(rem_size, scale_factor),
            flex_direction: self.flex_direction.into(),
            flex_wrap: self.flex_wrap.into(),
            flex_basis: self.flex_basis.to_taffy(rem_size, scale_factor),
            flex_grow: self.flex_grow,
            flex_shrink: self.flex_shrink,
            grid_template_rows: to_grid_repeat(&self.grid_rows),
            grid_template_columns: to_grid_repeat(&self.grid_cols),
            grid_row: self
                .grid_location
                .as_ref()
                .map(|location| to_grid_line(&location.row))
                .unwrap_or_default(),
            grid_column: self
                .grid_location
                .as_ref()
                .map(|location| to_grid_line(&location.column))
                .unwrap_or_default(),
            ..Default::default()
        }
    }
}

impl ToTaffy<f32> for AbsoluteLength {
    fn to_taffy(&self, rem_size: Pixels, scale_factor: f32) -> f32 {
        round_to_device_pixel(self.to_pixels(rem_size).0, scale_factor)
    }
}

impl ToTaffy<taffy::style::LengthPercentageAuto> for Length {
    fn to_taffy(
        &self,
        rem_size: Pixels,
        scale_factor: f32,
    ) -> taffy::prelude::LengthPercentageAuto {
        match self {
            Length::Definite(length) => length.to_taffy(rem_size, scale_factor),
            Length::Auto => taffy::prelude::LengthPercentageAuto::auto(),
        }
    }
}

impl ToTaffy<taffy::style::Dimension> for Length {
    fn to_taffy(&self, rem_size: Pixels, scale_factor: f32) -> taffy::prelude::Dimension {
        match self {
            Length::Definite(length) => length.to_taffy(rem_size, scale_factor),
            Length::Auto => taffy::prelude::Dimension::auto(),
        }
    }
}

impl ToTaffy<taffy::style::LengthPercentage> for DefiniteLength {
    fn to_taffy(&self, rem_size: Pixels, scale_factor: f32) -> taffy::style::LengthPercentage {
        match self {
            DefiniteLength::Absolute(length) => length.to_taffy(rem_size, scale_factor),
            DefiniteLength::Fraction(fraction) => {
                taffy::style::LengthPercentage::percent(*fraction)
            }
        }
    }
}

impl ToTaffy<taffy::style::LengthPercentageAuto> for DefiniteLength {
    fn to_taffy(&self, rem_size: Pixels, scale_factor: f32) -> taffy::style::LengthPercentageAuto {
        match self {
            DefiniteLength::Absolute(length) => length.to_taffy(rem_size, scale_factor),
            DefiniteLength::Fraction(fraction) => {
                taffy::style::LengthPercentageAuto::percent(*fraction)
            }
        }
    }
}

impl ToTaffy<taffy::style::Dimension> for DefiniteLength {
    fn to_taffy(&self, rem_size: Pixels, scale_factor: f32) -> taffy::style::Dimension {
        match self {
            DefiniteLength::Absolute(length) => length.to_taffy(rem_size, scale_factor),
            DefiniteLength::Fraction(fraction) => taffy::style::Dimension::percent(*fraction),
        }
    }
}

impl ToTaffy<taffy::style::LengthPercentage> for AbsoluteLength {
    fn to_taffy(&self, rem_size: Pixels, scale_factor: f32) -> taffy::style::LengthPercentage {
        taffy::style::LengthPercentage::length(self.to_taffy(rem_size, scale_factor))
    }
}

impl ToTaffy<taffy::style::LengthPercentageAuto> for AbsoluteLength {
    fn to_taffy(&self, rem_size: Pixels, scale_factor: f32) -> taffy::style::LengthPercentageAuto {
        taffy::style::LengthPercentageAuto::length(self.to_taffy(rem_size, scale_factor))
    }
}

impl ToTaffy<taffy::style::Dimension> for AbsoluteLength {
    fn to_taffy(&self, rem_size: Pixels, scale_factor: f32) -> taffy::style::Dimension {
        taffy::style::Dimension::length(self.to_taffy(rem_size, scale_factor))
    }
}

impl<T, T2> From<TaffyPoint<T>> for Point<T2>
where
    T: Into<T2>,
    T2: Clone + Debug + Default + PartialEq,
{
    fn from(point: TaffyPoint<T>) -> Point<T2> {
        Point {
            x: point.x.into(),
            y: point.y.into(),
        }
    }
}

impl<T, T2> From<Point<T>> for TaffyPoint<T2>
where
    T: Into<T2> + Clone + Debug + Default + PartialEq,
{
    fn from(val: Point<T>) -> Self {
        TaffyPoint {
            x: val.x.into(),
            y: val.y.into(),
        }
    }
}

impl<T, U> ToTaffy<TaffySize<U>> for Size<T>
where
    T: ToTaffy<U> + Clone + Debug + Default + PartialEq,
{
    fn to_taffy(&self, rem_size: Pixels, scale_factor: f32) -> TaffySize<U> {
        TaffySize {
            width: self.width.to_taffy(rem_size, scale_factor),
            height: self.height.to_taffy(rem_size, scale_factor),
        }
    }
}

impl<T, U> ToTaffy<TaffyRect<U>> for Edges<T>
where
    T: ToTaffy<U> + Clone + Debug + Default + PartialEq,
{
    fn to_taffy(&self, rem_size: Pixels, scale_factor: f32) -> TaffyRect<U> {
        TaffyRect {
            top: self.top.to_taffy(rem_size, scale_factor),
            right: self.right.to_taffy(rem_size, scale_factor),
            bottom: self.bottom.to_taffy(rem_size, scale_factor),
            left: self.left.to_taffy(rem_size, scale_factor),
        }
    }
}

impl<T, U> From<TaffySize<T>> for Size<U>
where
    T: Into<U>,
    U: Clone + Debug + Default + PartialEq,
{
    fn from(taffy_size: TaffySize<T>) -> Self {
        Size {
            width: taffy_size.width.into(),
            height: taffy_size.height.into(),
        }
    }
}

impl<T, U> From<Size<T>> for TaffySize<U>
where
    T: Into<U> + Clone + Debug + Default + PartialEq,
{
    fn from(size: Size<T>) -> Self {
        TaffySize {
            width: size.width.into(),
            height: size.height.into(),
        }
    }
}

/// The space available for an element to be laid out in
#[derive(Copy, Clone, Default, Debug, Eq, PartialEq)]
pub enum AvailableSpace {
    /// The amount of space available is the specified number of pixels
    Definite(Pixels),
    /// The amount of space available is indefinite and the node should be laid out under a min-content constraint
    #[default]
    MinContent,
    /// The amount of space available is indefinite and the node should be laid out under a max-content constraint
    MaxContent,
}

impl AvailableSpace {
    /// Returns a `Size` with both width and height set to `AvailableSpace::MinContent`.
    ///
    /// This function is useful when you want to create a `Size` with the minimum content constraints
    /// for both dimensions.
    ///
    /// # Examples
    ///
    /// ```
    /// use gpui::AvailableSpace;
    /// let min_content_size = AvailableSpace::min_size();
    /// assert_eq!(min_content_size.width, AvailableSpace::MinContent);
    /// assert_eq!(min_content_size.height, AvailableSpace::MinContent);
    /// ```
    pub const fn min_size() -> Size<Self> {
        Size {
            width: Self::MinContent,
            height: Self::MinContent,
        }
    }
}

impl From<AvailableSpace> for TaffyAvailableSpace {
    fn from(space: AvailableSpace) -> TaffyAvailableSpace {
        match space {
            AvailableSpace::Definite(Pixels(value)) => TaffyAvailableSpace::Definite(value),
            AvailableSpace::MinContent => TaffyAvailableSpace::MinContent,
            AvailableSpace::MaxContent => TaffyAvailableSpace::MaxContent,
        }
    }
}

impl From<TaffyAvailableSpace> for AvailableSpace {
    fn from(space: TaffyAvailableSpace) -> AvailableSpace {
        match space {
            TaffyAvailableSpace::Definite(value) => AvailableSpace::Definite(Pixels(value)),
            TaffyAvailableSpace::MinContent => AvailableSpace::MinContent,
            TaffyAvailableSpace::MaxContent => AvailableSpace::MaxContent,
        }
    }
}

impl From<Pixels> for AvailableSpace {
    fn from(pixels: Pixels) -> Self {
        AvailableSpace::Definite(pixels)
    }
}

impl From<Size<Pixels>> for Size<AvailableSpace> {
    fn from(size: Size<Pixels>) -> Self {
        Size {
            width: AvailableSpace::Definite(size.width),
            height: AvailableSpace::Definite(size.height),
        }
    }
}

#[cfg(test)]
mod tests {
    use super::*;
    use crate::{
        AnyElement, AnyWindowHandle, AppContext as _, Context, Element, ElementId, GlobalElementId,
        InspectorElementId, InteractiveElement as _, IntoElement, ListAlignment, ListOffset,
        ListState, ParentElement as _, Render, Styled as _, TestAppContext,
        UniformListScrollHandle, canvas, div, list, point, px,
        randomized_element_tree::{RandomizedElementTree, RandomizedElementTreeConfig},
        relative, rems, uniform_list,
    };
    use std::{
        cell::{Cell, RefCell},
        rc::Rc,
    };

    type Frame = Box<dyn Fn(&mut Window) -> AnyElement>;

    struct FrameView {
        frame: Rc<Cell<usize>>,
        frames: Rc<Vec<Frame>>,
    }

    impl Render for FrameView {
        fn render(&mut self, window: &mut Window, _: &mut Context<Self>) -> impl IntoElement {
            (self.frames[self.frame.get()])(window)
        }
    }

    /// Draws each frame in a window that keeps its layout nodes and in one that rebuilds
    /// them, checking that every element with a debug selector has the same bounds in
    /// both.
    fn assert_frames_match_uncached(cx: &mut TestAppContext, frames: Vec<Frame>) {
        assert_frames_match_uncached_with(cx, frames, |_| {}, |_| ());
    }

    /// Like [`assert_frames_match_uncached`], running `before_cached` before and
    /// `after_cached` after each cached frame draw and returning the observations.
    fn assert_frames_match_uncached_with<T>(
        cx: &mut TestAppContext,
        frames: Vec<Frame>,
        mut before_cached: impl FnMut(&Window),
        mut after_cached: impl FnMut(&Window) -> T,
    ) -> Vec<T> {
        let frames = Rc::new(frames);
        let frame = Rc::new(Cell::new(0));
        let windows = [false, true].map(|rebuild| {
            let frames = frames.clone();
            let frame = frame.clone();
            let window = cx.open_window(size(px(800.), px(600.)), move |_, _| FrameView {
                frame,
                frames,
            });
            (AnyWindowHandle::from(window), rebuild)
        });
        let mut observations = Vec::new();
        for index in 0..frames.len() {
            frame.set(index);
            let [cached, uncached] = windows.map(|(window, rebuild)| {
                cx.update_window(window, |_, window, cx| {
                    if rebuild {
                        window.clear_layout_cache();
                    } else {
                        before_cached(window);
                    }
                    window.refresh();
                    window.draw(cx).clear(cx);
                    let observation = (!rebuild).then(|| after_cached(window));
                    let mut bounds = window
                        .rendered_frame
                        .debug_bounds
                        .iter()
                        .map(|(selector, bounds)| (selector.clone(), *bounds))
                        .collect::<Vec<_>>();
                    bounds.sort_by(|a, b| a.0.cmp(&b.0));
                    (bounds, observation)
                })
                .expect("window should remain open")
            });
            assert!(
                !uncached.0.is_empty(),
                "frame {index} has no debug selectors"
            );
            assert_eq!(cached.0, uncached.0, "frame {index}");
            observations.push(cached.1.expect("cached window observation"));
        }
        observations
    }

    fn frame(render: impl Fn(&mut Window) -> AnyElement + 'static) -> Frame {
        Box::new(render)
    }

    /// A leaf whose size comes from its measure function, which captures it and is keyed
    /// by it.
    struct MeasuredLeaf {
        size: Size<Pixels>,
        measurements: Option<Rc<Cell<usize>>>,
    }

    impl MeasuredLeaf {
        fn new(size: Size<Pixels>) -> Self {
            Self {
                size,
                measurements: None,
            }
        }

        fn with_counter(size: Size<Pixels>, measurements: Rc<Cell<usize>>) -> Self {
            Self {
                size,
                measurements: Some(measurements),
            }
        }
    }

    impl Element for MeasuredLeaf {
        type RequestLayoutState = ();
        type PrepaintState = ();

        fn id(&self) -> Option<ElementId> {
            None
        }

        fn source_location(&self) -> Option<&'static std::panic::Location<'static>> {
            None
        }

        fn request_layout(
            &mut self,
            _: Option<&GlobalElementId>,
            _: Option<&InspectorElementId>,
            window: &mut Window,
            _: &mut App,
        ) -> (LayoutId, ()) {
            let measured = self.size;
            let measurements = self.measurements.clone();
            let layout_id = window.request_keyed_measured_layout(
                Style::default(),
                measured,
                move |_, _, _, _| {
                    if let Some(measurements) = &measurements {
                        measurements.set(measurements.get() + 1);
                    }
                    measured
                },
            );
            (layout_id, ())
        }

        fn prepaint(
            &mut self,
            _: Option<&GlobalElementId>,
            _: Option<&InspectorElementId>,
            _: Bounds<Pixels>,
            _: &mut (),
            _: &mut Window,
            _: &mut App,
        ) {
        }

        fn paint(
            &mut self,
            _: Option<&GlobalElementId>,
            _: Option<&InspectorElementId>,
            _: Bounds<Pixels>,
            _: &mut (),
            _: &mut (),
            _: &mut Window,
            _: &mut App,
        ) {
        }
    }

    #[crate::test]
    fn stretched_root_style_is_restored_when_its_node_is_reused(cx: &mut TestAppContext) {
        // The second frame's child has the first frame's root's ID path and position, so it
        // reuses the root's node, whose style is unchanged but was stretched.
        assert_frames_match_uncached(
            cx,
            vec![
                frame(|_| {
                    div()
                        .id("reused")
                        .debug_selector(|| "root".into())
                        .into_any_element()
                }),
                frame(|_| {
                    div()
                        .size(px(100.))
                        .child(div().id("reused").debug_selector(|| "child".into()))
                        .into_any_element()
                }),
            ],
        );
    }

    #[crate::test]
    fn root_is_detached_from_a_parent_no_longer_requested(cx: &mut TestAppContext) {
        // The second frame's root reuses the first frame's innermost node, whose parent
        // sat inside padding.
        assert_frames_match_uncached(
            cx,
            vec![
                frame(|_| {
                    div()
                        .p(px(10.))
                        .child(
                            div().p(px(7.)).child(
                                div()
                                    .id("reused")
                                    .size(px(5.))
                                    .debug_selector(|| "leaf".into()),
                            ),
                        )
                        .into_any_element()
                }),
                frame(|_| {
                    div()
                        .id("reused")
                        .size(px(50.))
                        .debug_selector(|| "root".into())
                        .into_any_element()
                }),
            ],
        );
    }

    /// Rows without IDs, each with a measured leaf, the first of which has an extra
    /// child before or after its leaf when `extra` says so.
    fn rows_with_extra_child(extra: Option<bool>, measurements: Rc<Vec<Rc<Cell<usize>>>>) -> Frame {
        use crate::prelude::FluentBuilder as _;
        frame(move |_| {
            div()
                .flex()
                .flex_col()
                .children(measurements.iter().enumerate().map(|(ix, counter)| {
                    let leaf = MeasuredLeaf::with_counter(
                        size(px(40. + ix as f32), px(10.)),
                        counter.clone(),
                    );
                    let extra_child = || div().size(px(3.)).debug_selector(|| "extra".into());
                    div()
                        .flex()
                        .debug_selector(move || format!("row-{ix}"))
                        .when(ix == 0 && extra == Some(true), |row| {
                            row.child(extra_child())
                        })
                        .child(leaf)
                        .when(ix == 0 && extra == Some(false), |row| {
                            row.child(extra_child())
                        })
                }))
                .into_any_element()
        })
    }

    #[crate::test]
    fn element_appearing_keeps_the_layout_nodes_of_later_elements(cx: &mut TestAppContext) {
        let measurements = row_counters(6);
        let frames = [None, Some(false), None, Some(true), None, None, Some(true)]
            .map(|extra| rows_with_extra_child(extra, measurements.clone()));
        let measured = assert_frames_match_uncached_with(
            cx,
            frames.into(),
            |_| measurements.iter().for_each(|counter| counter.set(0)),
            |_| measured_rows(&measurements),
        );
        // Showing or hiding the first row's extra child changes no other row's nodes. An
        // extra child after the leaf leaves the leaf's node alone too; one before it moves
        // the leaf to another position, so its node is new and measures again.
        assert_eq!(
            measured,
            [vec![], vec![], vec![], vec![0], vec![0], vec![], vec![0]],
            "rows measured per frame"
        );
    }

    #[crate::test]
    fn hidden_element_is_laid_out_again_when_shown(cx: &mut TestAppContext) {
        let with_child_shown = |shown: bool| {
            frame(move |_| {
                let mut child = div().size(px(20.)).debug_selector(|| "child".into());
                if !shown {
                    child.style().display = Some(crate::Display::None);
                }
                div()
                    .flex()
                    .child(div().debug_selector(|| "wrapper".into()).child(child))
                    .into_any_element()
            })
        };
        assert_frames_match_uncached(
            cx,
            vec![
                with_child_shown(false),
                with_child_shown(false),
                with_child_shown(true),
                with_child_shown(false),
                with_child_shown(true),
            ],
        );
    }

    #[crate::test]
    fn measured_leaf_is_measured_again_only_when_its_key_changes(cx: &mut TestAppContext) {
        let counter = Rc::new(Cell::new(0));
        let measured = |width: f32, height: f32| {
            let counter = counter.clone();
            frame(move |_| {
                div()
                    .flex()
                    .child(div().debug_selector(|| "wrapper".into()).child(
                        MeasuredLeaf::with_counter(size(px(width), px(height)), counter.clone()),
                    ))
                    .into_any_element()
            })
        };
        let measurements = assert_frames_match_uncached_with(
            cx,
            vec![
                measured(10., 10.),
                measured(10., 10.),
                measured(30., 20.),
                measured(30., 20.),
                measured(5., 40.),
            ],
            |_| counter.set(0),
            |_| counter.get(),
        );
        // Opening the window draws the first frame, so drawing it again measures nothing.
        let measured = measurements
            .iter()
            .map(|count| *count > 0)
            .collect::<Vec<_>>();
        assert_eq!(
            measured,
            [false, false, true, false, true],
            "measurements per frame: {measurements:?}"
        );
    }

    #[crate::test]
    fn rem_size_changes_resolve_lengths_again(cx: &mut TestAppContext) {
        let with_rem_size = |rem_size: f32| {
            frame(move |window| {
                window.set_rem_size(px(rem_size));
                div()
                    .flex()
                    .child(
                        div()
                            .w(rems(2.5))
                            .h(rems(1.25))
                            .debug_selector(|| "sized".into()),
                    )
                    .into_any_element()
            })
        };
        assert_frames_match_uncached(
            cx,
            vec![with_rem_size(16.), with_rem_size(13.), with_rem_size(13.)],
        );
    }

    #[crate::test]
    fn element_ids_reused_by_different_elements(cx: &mut TestAppContext) {
        // One ID names a measured leaf, then nothing, then a container whose children
        // have no IDs, then a measured leaf again.
        let leaf = || {
            frame(|_| {
                div()
                    .flex()
                    .child(
                        div()
                            .id("reused")
                            .debug_selector(|| "reused".into())
                            .child(MeasuredLeaf::new(size(px(12.), px(9.)))),
                    )
                    .into_any_element()
            })
        };
        assert_frames_match_uncached(
            cx,
            vec![
                leaf(),
                frame(|_| {
                    div()
                        .flex()
                        .child(div().size(px(3.)).debug_selector(|| "other".into()))
                        .into_any_element()
                }),
                frame(|_| {
                    div()
                        .flex()
                        .child(
                            div()
                                .id("reused")
                                .flex_col()
                                .p(px(4.))
                                .debug_selector(|| "reused".into())
                                .child(div().size(px(20.)))
                                .child(div().size(px(8.)).debug_selector(|| "inner".into())),
                        )
                        .into_any_element()
                }),
                leaf(),
            ],
        );
    }

    #[crate::test]
    fn text_is_measured_again_only_when_it_changes(cx: &mut TestAppContext) {
        let text = |width: f32, text: &'static str, font_size: f32| {
            frame(move |_| {
                div()
                    .flex()
                    .child(
                        div()
                            .w(px(width))
                            .text_size(px(font_size))
                            .debug_selector(|| "wrapper".into())
                            .child(text),
                    )
                    .child(div().size(px(10.)).debug_selector(|| "sibling".into()))
                    .into_any_element()
            })
        };
        let short = "Some text";
        let same_length = "Same text";
        let long = "Some longer text that wraps in narrow parents";
        // Opening the window draws the first frame, so drawing it again measures nothing.
        let frames = [
            (text(200., short, 14.), false),
            (text(200., short, 14.), false),
            (text(200., same_length, 14.), true),
            (text(200., long, 14.), true),
            (text(200., long, 14.), false),
            (text(60., long, 14.), true),
            (text(60., long, 18.), true),
            (text(60., long, 18.), false),
            (text(200., long, 14.), true),
        ];
        let expected = frames
            .iter()
            .map(|(_, measured)| *measured)
            .collect::<Vec<_>>();
        let measurements = assert_frames_match_uncached_with(
            cx,
            frames.into_iter().map(|(frame, _)| frame).collect(),
            |_| {},
            |window| window.text_system().last_frame_wrapped_line_count(),
        );
        let measured = measurements
            .iter()
            .map(|count| *count > 0)
            .collect::<Vec<_>>();
        assert_eq!(
            measured, expected,
            "text measurements per frame: {measurements:?}"
        );
    }

    #[crate::test]
    fn measured_leaf_updates_when_scale_factor_changes(cx: &mut TestAppContext) {
        let at_scale = |scale_factor: f32| {
            frame(move |window| {
                window.set_scale_factor(scale_factor);
                div()
                    .flex()
                    .child(
                        div()
                            .debug_selector(|| "wrapper".into())
                            .child(MeasuredLeaf::new(size(px(100.), px(40.)))),
                    )
                    .into_any_element()
            })
        };
        assert_frames_match_uncached(cx, vec![at_scale(1.0), at_scale(2.0), at_scale(1.0)]);
    }

    #[crate::test]
    fn text_is_measured_again_when_fonts_are_added(cx: &mut TestAppContext) {
        let with_text = || {
            frame(|_| {
                div()
                    .flex()
                    .child(
                        div()
                            .w(px(200.))
                            .debug_selector(|| "wrapper".into())
                            .child("Some text"),
                    )
                    .into_any_element()
            })
        };
        let mut frame_index = 0;
        let measurements = assert_frames_match_uncached_with(
            cx,
            vec![with_text(), with_text(), with_text()],
            |window| {
                if frame_index == 1 {
                    window
                        .text_system()
                        .add_fonts(Vec::new())
                        .expect("noop text system accepts empty font list");
                }
                frame_index += 1;
            },
            |window| window.text_system().last_frame_wrapped_line_count(),
        );
        let measured = measurements
            .iter()
            .map(|count| *count > 0)
            .collect::<Vec<_>>();
        assert_eq!(
            measured,
            [false, true, false],
            "text measurements per frame: {measurements:?}"
        );
    }

    #[crate::test]
    fn evicted_nodes_do_not_accumulate_when_ids_change_every_frame(cx: &mut TestAppContext) {
        let window = cx.open_window(size(px(800.), px(600.)), |_, cx| {
            RandomizedElementTree::new_with_config(RandomizedElementTreeConfig::new(3, 64), cx)
        });
        let root = window.root(cx).expect("window should have a root");
        let mut node_counts = Vec::new();
        for _ in 0..20 {
            root.update(cx, |tree, cx| tree.churn_element_ids(cx));
            let node_count = cx
                .update_window(window.into(), |_, window, cx| {
                    window.draw(cx).clear(cx);
                    window.layout_node_count()
                })
                .expect("window should remain open");
            node_counts.push(node_count);
        }
        // Each frame's evicted nodes are kept for the next frame to reuse, and every node
        // a frame doesn't reuse is removed, so the tree stays the size of one frame.
        assert!(
            node_counts.windows(2).all(|pair| pair[0] == pair[1]),
            "{node_counts:?}"
        );
    }

    /// A row whose layout differs by index: a text and a measured leaf whose sizes
    /// depend on it, each counting its measurements in `measurements[ix]`.
    fn list_row(ix: usize, measurements: &[Rc<Cell<usize>>]) -> AnyElement {
        div()
            .flex()
            .h(px(20.))
            .debug_selector(move || format!("row-{ix}"))
            .child(
                div()
                    .w(px(10. + (ix % 7) as f32 * 3.))
                    .debug_selector(move || format!("label-{ix}"))
                    .child(format!("{ix}")),
            )
            .child(div().debug_selector(move || format!("leaf-{ix}")).child(
                MeasuredLeaf::with_counter(
                    size(px(5. + (ix % 5) as f32), px(8. + (ix % 3) as f32)),
                    measurements[ix].clone(),
                ),
            ))
            .into_any_element()
    }

    fn row_counters(count: usize) -> Rc<Vec<Rc<Cell<usize>>>> {
        Rc::new((0..count).map(|_| Rc::new(Cell::new(0))).collect())
    }

    /// The indices of the rows measured since the counters were last reset.
    fn measured_rows(measurements: &[Rc<Cell<usize>>]) -> Vec<usize> {
        let measured = measurements
            .iter()
            .enumerate()
            .filter(|(_, count)| count.get() > 0)
            .map(|(ix, _)| ix)
            .collect();
        for count in measurements {
            count.set(0);
        }
        measured
    }

    fn uniform_list_scrolled_to(scroll_top: f32, measurements: Rc<Vec<Rc<Cell<usize>>>>) -> Frame {
        frame(move |_| {
            let handle = UniformListScrollHandle::new();
            handle
                .0
                .borrow()
                .base_handle
                .set_offset(point(px(0.), px(-scroll_top)));
            let measurements = measurements.clone();
            div()
                .flex()
                .flex_col()
                .debug_selector(|| "root".into())
                .child(
                    uniform_list("rows", measurements.len(), move |range, _, _| {
                        range.map(|ix| list_row(ix, &measurements)).collect()
                    })
                    .track_scroll(&handle)
                    .h(px(200.)),
                )
                .into_any_element()
        })
    }

    #[crate::test]
    fn scrolled_uniform_list_matches_uncached(cx: &mut TestAppContext) {
        let measurements = row_counters(100);
        let frames = [0., 12., 24., 20., 220., 232., 8., 0., 1600., 1612.]
            .into_iter()
            .map(|scroll_top| uniform_list_scrolled_to(scroll_top, measurements.clone()))
            .collect();
        assert_frames_match_uncached(cx, frames);
    }

    #[crate::test]
    fn scrolled_uniform_list_items_keep_their_layout_nodes(cx: &mut TestAppContext) {
        let measurements = row_counters(100);
        let frames = [0., 0., 20., 40., 40., 20.]
            .into_iter()
            .map(|scroll_top| uniform_list_scrolled_to(scroll_top, measurements.clone()))
            .collect();
        let measured = assert_frames_match_uncached_with(
            cx,
            frames,
            |_| {
                measured_rows(&measurements);
            },
            |_| measured_rows(&measurements),
        );
        // Each 20px step scrolls one row into the 200px viewport; it is the only row
        // laid out from scratch. Row 1 scrolled out two frames before it comes back, so
        // its nodes were evicted. Row 0 keeps its nodes for sizing the list.
        let expected: [&[usize]; 6] = [&[], &[], &[10], &[11], &[], &[1]];
        assert_eq!(measured, expected);
    }

    #[crate::test]
    fn scrolled_uniform_list_does_not_accumulate_layout_nodes(cx: &mut TestAppContext) {
        let measurements = row_counters(1000);
        let scroll_top = Rc::new(Cell::new(0.));
        let window = cx.open_window(size(px(800.), px(600.)), {
            let scroll_top = scroll_top.clone();
            move |_, _| FrameView {
                frame: Rc::new(Cell::new(0)),
                frames: Rc::new(vec![frame(move |window| {
                    (uniform_list_scrolled_to(scroll_top.get(), measurements.clone()))(window)
                })]),
            }
        });
        let mut node_counts = Vec::new();
        for step in 0..30 {
            scroll_top.set(step as f32 * 20.);
            let node_count = cx
                .update_window(window.into(), |_, window, cx| {
                    window.refresh();
                    window.draw(cx).clear(cx);
                    window.layout_node_count()
                })
                .expect("window should remain open");
            node_counts.push(node_count);
        }
        // Rows scrolled out are evicted, so the tree stays the size of one frame
        // plus the nodes kept for reuse.
        assert!(
            node_counts[2..].windows(2).all(|pair| pair[0] == pair[1]),
            "{node_counts:?}"
        );
    }

    fn list_scrolled_to(
        item_ix: usize,
        offset_in_item: f32,
        states: Rc<RefCell<FxHashMap<AnyWindowHandle, ListState>>>,
        measurements: Rc<Vec<Rc<Cell<usize>>>>,
    ) -> Frame {
        frame(move |window| {
            let state = states
                .borrow_mut()
                .entry(window.window_handle())
                .or_insert_with(|| ListState::new(measurements.len(), ListAlignment::Top, px(30.)))
                .clone();
            state.scroll_to(ListOffset {
                item_ix,
                offset_in_item: px(offset_in_item),
            });
            let measurements = measurements.clone();
            div()
                .flex()
                .flex_col()
                .debug_selector(|| "root".into())
                .child(
                    list(state, move |ix, _, _| list_row(ix, &measurements))
                        .w(px(300.))
                        .h(px(200.)),
                )
                .into_any_element()
        })
    }

    #[crate::test]
    fn scrolled_list_matches_uncached(cx: &mut TestAppContext) {
        let measurements = row_counters(100);
        let states = Rc::new(RefCell::new(FxHashMap::default()));
        let frames = [
            (0, 0.),
            (0, 12.),
            (1, 4.),
            (1, 0.),
            (11, 0.),
            (11, 12.),
            (0, 8.),
            (80, 0.),
            (80, 12.),
        ]
        .into_iter()
        .map(|(item_ix, offset)| {
            list_scrolled_to(item_ix, offset, states.clone(), measurements.clone())
        })
        .collect();
        assert_frames_match_uncached(cx, frames);
    }

    #[crate::test]
    fn scrolled_list_items_keep_their_layout_nodes(cx: &mut TestAppContext) {
        let measurements = row_counters(100);
        let states = Rc::new(RefCell::new(FxHashMap::default()));
        let frames = [(0, 0.), (0, 0.), (1, 0.), (2, 0.), (2, 0.)]
            .into_iter()
            .map(|(item_ix, offset)| {
                list_scrolled_to(item_ix, offset, states.clone(), measurements.clone())
            })
            .collect();
        let measured = assert_frames_match_uncached_with(
            cx,
            frames,
            |_| {
                measured_rows(&measurements);
            },
            |_| measured_rows(&measurements),
        );
        // The list lays out the rows in its 200px viewport every frame, and rows in the
        // 30px of overdraw below it only until their size is known. Each 20px step lays
        // out one row that entered the viewport after leaving the overdraw unrendered,
        // and one row that entered the overdraw.
        let expected: [&[usize]; 5] = [&[], &[], &[10, 12], &[11, 13], &[]];
        assert_eq!(measured, expected);
    }

    #[crate::test]
    fn root_laid_out_twice_in_a_frame_reports_its_second_layout(cx: &mut TestAppContext) {
        let sizes = Rc::new(RefCell::new(Vec::new()));
        let frames = vec![frame({
            let sizes = sizes.clone();
            move |_| {
                let sizes = sizes.clone();
                canvas(
                    move |bounds, window, cx| {
                        let mut element = div()
                            .w(relative(0.5))
                            .child(
                                div()
                                    .w(relative(0.5))
                                    .h(px(10.))
                                    .debug_selector(|| "quarter".into()),
                            )
                            .into_any_element();
                        let mut sizes = sizes.borrow_mut();
                        sizes.clear();
                        for width in [100., 300.] {
                            let available_space = size(
                                AvailableSpace::Definite(px(width)),
                                AvailableSpace::MinContent,
                            );
                            sizes.push(element.layout_as_root(available_space, window, cx));
                        }
                        element.prepaint_at(bounds.origin, window, cx);
                        element
                    },
                    |_, mut element, window, cx| element.paint(window, cx),
                )
                .size_full()
                .into_any_element()
            }
        })];
        let quarter = assert_frames_match_uncached_with(
            cx,
            frames,
            |_| {},
            |window| window.rendered_frame.debug_bounds["quarter"],
        );
        assert_eq!(
            *sizes.borrow(),
            [size(px(50.), px(10.)), size(px(150.), px(10.))]
        );
        assert_eq!(quarter[0].size, size(px(75.), px(10.)));
    }

    #[crate::test]
    fn node_switches_between_refined_and_state_styled_elements(cx: &mut TestAppContext) {
        // A div without state styles is compared through its refinement, one with a hover
        // style through its resolved style. The same node serves both in turn.
        let sized = |width: f32, hover: bool| {
            frame(move |_| {
                use crate::prelude::FluentBuilder as _;
                div()
                    .flex()
                    .child(
                        div()
                            .w(px(width))
                            .h(px(10.))
                            .when(hover, |div| div.hover(|style| style.h(px(30.))))
                            .debug_selector(|| "sized".into()),
                    )
                    .into_any_element()
            })
        };
        assert_frames_match_uncached(
            cx,
            vec![
                sized(40., false),
                sized(40., false),
                sized(50., true),
                sized(50., true),
                sized(50., false),
                sized(50., false),
                sized(60., false),
                sized(60., true),
                sized(40., false),
            ],
        );
    }

    #[crate::test]
    fn node_switches_between_text_and_divs(cx: &mut TestAppContext) {
        // Text requests the default style by marker, a div by its refinement, a measured
        // leaf by its resolved style. The same node serves each in turn.
        let child = |kind: usize| {
            frame(move |_| {
                let child = match kind {
                    0 => "Some text".into_any_element(),
                    1 => div().size(px(20.)).into_any_element(),
                    2 => div().into_any_element(),
                    _ => MeasuredLeaf::new(size(px(30.), px(5.))).into_any_element(),
                };
                div()
                    .flex()
                    .child(
                        div()
                            .flex()
                            .debug_selector(|| "wrapper".into())
                            .child(child),
                    )
                    .into_any_element()
            })
        };
        assert_frames_match_uncached(
            cx,
            [0, 0, 1, 0, 2, 2, 0, 3, 0, 3, 1]
                .into_iter()
                .map(child)
                .collect(),
        );
    }

    #[crate::test]
    fn refinements_that_resolve_alike_keep_the_layout(cx: &mut TestAppContext) {
        // Each frame refines the child differently into the same style, or a different one.
        let child = |refine: fn(crate::Div) -> crate::Div| {
            frame(move |_| {
                div()
                    .flex()
                    .child(refine(div().debug_selector(|| "child".into())))
                    .into_any_element()
            })
        };
        assert_frames_match_uncached(
            cx,
            vec![
                child(|div| div.size(px(20.))),
                child(|div| div.w(px(20.)).h(px(20.))),
                child(|div| div.size(px(20.)).flex_row()),
                child(|div| div.size(px(20.)).flex_col()),
                child(|div| div.size(px(20.)).p(px(0.))),
                child(|div| div.size(px(20.)).p(px(2.))),
                child(|div| div.size(px(20.)).p(px(2.)).w_auto()),
                child(|div| div.size(px(20.))),
            ],
        );
    }

    fn debug_bounds(
        cx: &mut TestAppContext,
        window: AnyWindowHandle,
        selector: &str,
    ) -> Bounds<Pixels> {
        cx.update_window(window, |_, window, _| {
            window.rendered_frame.debug_bounds[selector]
        })
        .unwrap()
    }

    fn draw(cx: &mut TestAppContext, window: AnyWindowHandle) {
        cx.run_until_parked();
        cx.update_window(window, |_, window, cx| {
            window.refresh();
            window.draw(cx).clear(cx);
        })
        .unwrap();
    }

    #[crate::test]
    fn focus_style_that_changes_layout_applies_when_focus_changes(cx: &mut TestAppContext) {
        let handle = cx.update(|cx| cx.focus_handle());
        let frames: Rc<Vec<Frame>> = Rc::new(vec![frame({
            let handle = handle.clone();
            move |_| {
                div()
                    .flex()
                    .child(
                        div()
                            .id("focusable")
                            .track_focus(&handle)
                            .w(px(40.))
                            .h(px(10.))
                            .focus(|style| style.w(px(80.)))
                            .debug_selector(|| "focusable".into()),
                    )
                    .into_any_element()
            }
        })]);
        let window: AnyWindowHandle = cx
            .open_window(size(px(800.), px(600.)), move |_, _| FrameView {
                frame: Rc::new(Cell::new(0)),
                frames,
            })
            .into();
        let mut widths = Vec::new();
        for focused in [false, true, true, false, false] {
            cx.update_window(window, |_, window, cx| {
                if focused {
                    window.focus(&handle, cx);
                } else {
                    window.blur(cx);
                }
            })
            .unwrap();
            draw(cx, window);
            widths.push(debug_bounds(cx, window, "focusable").size.width);
        }
        assert_eq!(widths, [px(40.), px(80.), px(80.), px(40.), px(40.)]);
    }

    #[crate::test]
    fn hover_style_that_changes_layout_applies_when_hover_changes(cx: &mut TestAppContext) {
        let frames: Rc<Vec<Frame>> = Rc::new(vec![frame(|_| {
            div()
                .flex()
                .child(
                    div()
                        .id("hoverable")
                        .w(px(40.))
                        .h(px(10.))
                        .hover(|style| style.h(px(30.)))
                        .debug_selector(|| "hoverable".into()),
                )
                .into_any_element()
        })]);
        let window: AnyWindowHandle = cx
            .open_window(size(px(800.), px(600.)), move |_, _| FrameView {
                frame: Rc::new(Cell::new(0)),
                frames,
            })
            .into();
        let mut heights = Vec::new();
        for position in [(5., 5.), (6., 5.), (300., 300.), (301., 300.), (5., 5.)] {
            cx.update_window(window, |_, window, cx| {
                window.simulate_mouse_move(point(px(position.0), px(position.1)), cx);
            })
            .unwrap();
            draw(cx, window);
            heights.push(debug_bounds(cx, window, "hoverable").size.height);
        }
        assert_eq!(heights, [px(30.), px(30.), px(10.), px(10.), px(30.)]);
    }

    #[crate::test]
    fn unchanged_root_fills_the_window_after_each_resize(cx: &mut TestAppContext) {
        let frames: Rc<Vec<Frame>> = Rc::new(vec![frame(|_| {
            div()
                .flex()
                .child(div().size_full().debug_selector(|| "child".into()))
                .into_any_element()
        })]);
        let window: AnyWindowHandle = cx
            .open_window(size(px(800.), px(600.)), move |_, _| FrameView {
                frame: Rc::new(Cell::new(0)),
                frames,
            })
            .into();
        let mut sizes = Vec::new();
        for window_size in [
            size(px(800.), px(600.)),
            size(px(500.), px(400.)),
            size(px(500.), px(400.)),
            size(px(900.), px(400.)),
        ] {
            cx.simulate_window_resize(window, window_size);
            draw(cx, window);
            sizes.push(debug_bounds(cx, window, "child").size);
        }
        assert_eq!(
            sizes,
            [
                size(px(800.), px(600.)),
                size(px(500.), px(400.)),
                size(px(500.), px(400.)),
                size(px(900.), px(400.)),
            ]
        );
    }

    #[crate::test]
    fn unchanged_root_keeps_its_stretched_style(cx: &mut TestAppContext) {
        let frames: Rc<Vec<Frame>> = Rc::new(vec![frame(|_| {
            div()
                .flex()
                .flex_wrap()
                .children((0..3).map(|ix| div().size(px(10. + ix as f32))))
                .into_any_element()
        })]);
        let window: AnyWindowHandle = cx
            .open_window(size(px(800.), px(600.)), move |_, _| FrameView {
                frame: Rc::new(Cell::new(0)),
                frames,
            })
            .into();
        let style_sets = |cx: &mut TestAppContext| {
            cx.update_window(window, |_, window, _| window.layout_style_sets())
                .unwrap()
        };
        draw(cx, window);
        let before = style_sets(cx);
        draw(cx, window);
        draw(cx, window);
        // Setting a node's style marks the node and its ancestors dirty, so the root
        // would be laid out again over all its children.
        assert_eq!(style_sets(cx) - before, 0);
    }

    #[test]
    fn border_widths_to_taffy_use_stroke_snapping() {
        let border_widths = Edges {
            top: Pixels(0.0).into(),
            right: Pixels(0.4).into(),
            bottom: Pixels(0.5).into(),
            left: Pixels(1.6).into(),
        };
        let taffy_border = border_widths_to_taffy(&border_widths, Pixels(16.0), 1.0);

        assert_eq!(
            taffy_border.top,
            taffy::style::LengthPercentage::length(0.0)
        );
        assert_eq!(
            taffy_border.right,
            taffy::style::LengthPercentage::length(1.0)
        );
        assert_eq!(
            taffy_border.bottom,
            taffy::style::LengthPercentage::length(1.0)
        );
        assert_eq!(
            taffy_border.left,
            taffy::style::LengthPercentage::length(2.0)
        );
    }
}
