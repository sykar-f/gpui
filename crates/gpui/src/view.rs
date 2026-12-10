use crate::{
    AnyElement, AnyEntity, AnyWeakEntity, App, AvailableSpace, Bounds, ContentMask, Context,
    Element, ElementId, Entity, EntityId, GlobalElementId, InspectorElementId, IntoElement,
    LayoutId, PaintIndex, Pixels, PrepaintStateIndex, Render, RenderOnce, Size, Style,
    StyleRefinement, TextStyle, WeakEntity,
};
use crate::{Empty, GroupHitboxes, HitboxId, Window, window::FrameDemand};
use anyhow::Result;
use gpui_util::collections::{FxHashMap, FxHashSet};
use refineable::Refineable;
use smallvec::SmallVec;
use std::{
    any::{Any, TypeId, type_name},
    cell::RefCell,
    fmt,
    ops::Range,
    rc::Rc,
};

/// A dynamically-typed view handle that can be downcast to a specific `Entity<V>`.
///
/// This is the type-erased counterpart to [`ViewElement`]: it holds an entity plus
/// a function pointer to its render, and is itself a [`View`], so embedding it as an
/// element goes through the same [`ViewElement`] machinery as any other view.
#[derive(Clone, Debug)]
pub struct AnyView {
    entity: AnyEntity,
    render: fn(&AnyView, &mut Window, &mut App) -> AnyElement,
    view_type_name: &'static str,
}

impl<V: Render> From<Entity<V>> for AnyView {
    fn from(value: Entity<V>) -> Self {
        AnyView {
            entity: value.into_any(),
            render: any_view::render::<V>,
            view_type_name: type_name::<V>(),
        }
    }
}

impl AnyView {
    /// Embed this view as a cached [`ViewElement`] laid out at `style`.
    ///
    /// The rendered subtree is recycled from the previous frame unless
    /// [Context::notify] was called since it was rendered on the backing entity,
    /// on a view drawn inside it, or on an entity it read while it was drawn, or
    /// unless what it inherits from where it is drawn changed (bounds, content
    /// mask, text style, opacity, rem size, image cache). [Window::refresh] ignores
    /// caching.
    /// A cached view inside another one is recycled when the outer one is drawn
    /// again, if it didn't change.
    pub fn cached(self, style: StyleRefinement) -> ViewElement<AnyView> {
        self.into_element().cached(style)
    }

    /// Convert this to a weak handle.
    pub fn downgrade(&self) -> AnyWeakView {
        AnyWeakView {
            entity: self.entity.downgrade(),
            render: self.render,
            view_type_name: self.view_type_name,
        }
    }

    /// Convert this to a [Entity] of a specific type.
    /// If this handle does not contain a view of the specified type, returns itself in an `Err` variant.
    pub fn downcast<T: 'static>(self) -> Result<Entity<T>, Self> {
        match self.entity.downcast() {
            Ok(entity) => Ok(entity),
            Err(entity) => Err(Self {
                entity,
                render: self.render,
                view_type_name: self.view_type_name,
            }),
        }
    }

    /// Gets the [TypeId] of the underlying view.
    pub fn entity_type(&self) -> TypeId {
        self.entity.entity_type
    }

    /// The [`EntityId`] of this view.
    pub fn entity_id(&self) -> EntityId {
        self.entity.entity_id()
    }
}

impl PartialEq for AnyView {
    fn eq(&self, other: &Self) -> bool {
        self.entity == other.entity
    }
}

impl Eq for AnyView {}

/// `AnyView` is the type-erased [`View`]: its `render` is a function pointer rather
/// than a concrete type, but it participates in the reactive graph exactly like any
/// other view via [`ViewElement`].
impl View for AnyView {
    fn entity_id(&self) -> Option<EntityId> {
        Some(self.entity.entity_id())
    }

    #[cfg(not(gpui_hot_reload))]
    fn render(self, window: &mut Window, cx: &mut App) -> impl IntoElement {
        (self.render)(&self, window, cx)
    }

    // The stored function pointer was captured from the original binary, so it must be looked up
    // in the jump table to reach the patched render.
    #[cfg(gpui_hot_reload)]
    fn render(self, window: &mut Window, cx: &mut App) -> impl IntoElement {
        subsecond::HotFn::current(self.render).call((&self, window, cx))
    }
}

impl<V: 'static + Render> IntoElement for Entity<V> {
    type Element = ViewElement<Entity<V>>;

    fn into_element(self) -> Self::Element {
        ViewElement::with_type_name(self, type_name::<V>())
    }

    #[inline(never)]
    fn into_any_element(self) -> AnyElement {
        self.into_element().into_any()
    }
}

impl IntoElement for AnyView {
    type Element = ViewElement<AnyView>;

    fn into_element(self) -> Self::Element {
        let view_type_name = self.view_type_name;
        ViewElement::with_type_name(self, view_type_name)
    }
}

/// A weak, dynamically-typed view handle.
pub struct AnyWeakView {
    entity: AnyWeakEntity,
    render: fn(&AnyView, &mut Window, &mut App) -> AnyElement,
    view_type_name: &'static str,
}

impl AnyWeakView {
    /// Upgrade to a strong `AnyView` handle, if the view is still alive.
    pub fn upgrade(&self) -> Option<AnyView> {
        let entity = self.entity.upgrade()?;
        Some(AnyView {
            entity,
            render: self.render,
            view_type_name: self.view_type_name,
        })
    }
}

impl<V: 'static + Render> From<WeakEntity<V>> for AnyWeakView {
    fn from(view: WeakEntity<V>) -> Self {
        AnyWeakView {
            entity: view.into(),
            render: any_view::render::<V>,
            view_type_name: type_name::<V>(),
        }
    }
}

impl PartialEq for AnyWeakView {
    fn eq(&self, other: &Self) -> bool {
        self.entity == other.entity
    }
}

impl std::fmt::Debug for AnyWeakView {
    fn fmt(&self, f: &mut fmt::Formatter<'_>) -> fmt::Result {
        f.debug_struct("AnyWeakView")
            .field("entity_id", &self.entity.entity_id)
            .finish_non_exhaustive()
    }
}

mod any_view {
    use crate::{AnyElement, AnyView, App, IntoElement, Render, Window};

    pub(crate) fn render<V: 'static + Render>(
        view: &AnyView,
        window: &mut Window,
        cx: &mut App,
    ) -> AnyElement {
        let view = view.clone().downcast::<V>().unwrap();
        // Record the view's Render type name so the accessibility debug dump can
        // attribute nodes to the view that produced them.
        #[cfg(debug_assertions)]
        window
            .a11y
            .view_type_names
            .insert(view.entity_id(), std::any::type_name::<V>());
        view.update(cx, |view, cx| view.render(window, cx).into_any_element())
    }
}

/// A renderable that participates in GPUI's reactive graph — the unifying model
/// behind [`Render`] and [`RenderOnce`].
///
/// When `entity_id()` returns `Some`, that id becomes the view's identity: it gets
/// a unique element-id space (so internal `use_state` / `.id(..)` never collide
/// across siblings) and `cx.notify()` on that entity re-renders only this view's
/// subtree. `None` behaves like a stateless component.
///
/// You rarely implement `View` directly. `Entity<T: Render>` and any `T: RenderOnce`
/// get a blanket impl below; implement it by hand only when a component needs both
/// parent-supplied props *and* a backing entity for identity.
pub trait View: 'static + Sized {
    /// This view's identity, if it has one. A view typically holds the backing
    /// entity as a field and returns its [`EntityId`] here.
    ///
    /// The id becomes this view's [`ElementId`], so two views keyed on the same
    /// entity must not be rendered at the same position in the element tree
    /// (e.g. as siblings under the same parent): their internal element state
    /// (`use_state`, scroll offsets, etc.) would silently collide. Nesting is
    /// fine — the id is scoped by the parent path.
    fn entity_id(&self) -> Option<EntityId>;

    /// Render this view into an element tree, consuming `self`.
    fn render(self, window: &mut Window, cx: &mut App) -> impl IntoElement;
}

/// A stateless component (`RenderOnce`) is a `View` with no identity.
impl<T: RenderOnce> View for T {
    fn entity_id(&self) -> Option<EntityId> {
        None
    }

    #[inline]
    fn render(self, window: &mut Window, cx: &mut App) -> impl IntoElement {
        RenderOnce::render(self, window, cx)
    }
}

/// An entity that renders itself (`Render`) is a `View` keyed on its own id.
impl<T: Render> View for Entity<T> {
    fn entity_id(&self) -> Option<EntityId> {
        Some(Entity::entity_id(self))
    }

    #[inline]
    fn render(self, window: &mut Window, cx: &mut App) -> impl IntoElement {
        self.update(cx, |this, cx| {
            Render::render(this, window, cx).into_any_element()
        })
    }
}

impl<T: Render> Entity<T> {
    /// Embed this entity as a cached [`ViewElement`] laid out at `style`.
    ///
    /// The rendered subtree is reused until the entity, a view drawn inside it, or
    /// an entity it read while it was drawn is notified, or what it inherits from
    /// where it is drawn changes (bounds, content mask, text style, opacity, rem
    /// size, image cache). A cached view inside another one is reused when the outer one is
    /// drawn again, if it didn't change. Caching requires a definite size:
    /// a cached view is laid out from `style` and is *not* measured from its
    /// contents. Use [`ViewElement::new`] (or `.child(entity)`) for the
    /// uncached case.
    #[track_caller]
    pub fn cached(self, style: StyleRefinement) -> ViewElement<Entity<T>> {
        ViewElement::with_type_name(self, type_name::<T>()).cached(style)
    }
}

/// The element type for [`View`] implementations. Wraps a `View` and hooks it
/// into layout, prepaint, and paint. Constructed via [`ViewElement::new`].
#[doc(hidden)]
pub struct ViewElement<V: View> {
    view: Option<V>,
    entity_id: Option<EntityId>,
    cached_style: Option<StyleRefinement>,
    #[cfg(feature = "profiler")]
    view_type_name: &'static str,
    #[cfg(debug_assertions)]
    source: &'static core::panic::Location<'static>,
}

impl<V: View> ViewElement<V> {
    /// Wrap a [`View`] as an element.
    #[track_caller]
    pub fn new(view: V) -> Self {
        Self::with_type_name(view, type_name::<V>())
    }

    /// Wraps a view whose draw time profiling attributes to `view_type_name`,
    /// such as an entity's type rather than [`Entity`]'s.
    #[track_caller]
    #[cfg_attr(not(feature = "profiler"), expect(unused_variables))]
    pub(crate) fn with_type_name(view: V, view_type_name: &'static str) -> Self {
        let entity_id = view.entity_id();
        ViewElement {
            entity_id,
            cached_style: None,
            #[cfg(feature = "profiler")]
            view_type_name,
            view: Some(view),
            #[cfg(debug_assertions)]
            source: core::panic::Location::caller(),
        }
    }

    /// Enable caching of this view's rendered subtree, laid out at `style`.
    /// The composer supplies the layout style because caching skips rendering
    /// the contents to measure them.
    ///
    /// Crate-private on purpose: caching is only sound for entity-backed views,
    /// where [`Context::notify`] is the contract that busts the cache. A stateless
    /// view has no such contract, so a frozen subtree could never be invalidated.
    /// Reach this through [`Entity::cached`] or [`AnyView::cached`], which are
    /// entity-backed by construction.
    pub(crate) fn cached(mut self, style: StyleRefinement) -> Self {
        self.cached_style = Some(style);
        self
    }
}

struct ViewElementState {
    /// What the view's last draw needed of the storage that shrink policies manage, which a
    /// frame that reuses the view counts as its own.
    demand: FrameDemand,
    prepaint_range: Range<PrepaintStateIndex>,
    paint_range: Range<PaintIndex>,
    /// The frames whose buffers `prepaint_range` and `paint_range` index. The ranges can
    /// only be replayed from the frame drawn last. When an ancestor's ranges are replayed
    /// without visiting the view, they are moved along with the copy (see
    /// `rebase_replayed_prepaint`); a range that couldn't be is marked `STALE_FRAME`.
    prepaint_frame: u64,
    paint_frame: u64,
    /// Where the states of the cached views drawn inside this one are among the element
    /// states its prepaint and paint accessed, so that replaying it rebases them without
    /// looking for them.
    nested_in_prepaint: SmallVec<[u32; 2]>,
    nested_in_paint: SmallVec<[u32; 2]>,
    cache_key: ViewElementCacheKey,
    /// The entities the view accessed while it was last drawn, in any phase,
    /// restored when its prepaint is reused so the window stays subscribed.
    /// Each is registered in `entity_readers` for as long as this state lives.
    accessed_entities: FxHashSet<EntityId>,
    view_id: EntityId,
    entity_readers: Rc<RefCell<EntityReaders>>,
    /// The first hitbox inserted by the view's last draw.
    first_hitbox_id: HitboxId,
    /// Whether the view's last draw styled itself by the hitbox of a group outside it.
    /// That group belongs to an ancestor, which is always drawn again when the view is
    /// visited, so the hitbox id the view's listeners and styles captured would be stale.
    reads_ancestor_group: bool,
}

const STALE_FRAME: u64 = u64::MAX;

pub(crate) fn view_element_state_type_id() -> TypeId {
    TypeId::of::<ViewElementState>()
}

/// Moves the prepaint range of a cached view inside a range `reuse_prepaint` replayed
/// from the rendered frame to where the copy put it.
pub(crate) fn rebase_replayed_prepaint(
    state: &mut dyn Any,
    rendered_frame: u64,
    replayed: &Range<PrepaintStateIndex>,
    new_start: &PrepaintStateIndex,
) {
    let Some(Some(state)) = state.downcast_mut::<Option<ViewElementState>>() else {
        return;
    };
    // Only ranges into the rendered frame were copied; one already moved this frame,
    // such as a view replayed twice, must not move again.
    if state.prepaint_frame != rendered_frame {
        return;
    }
    match (
        state.prepaint_range.start.rebased(replayed, new_start),
        state.prepaint_range.end.rebased(replayed, new_start),
    ) {
        (Some(start), Some(end)) => {
            state.prepaint_range = start..end;
            state.prepaint_frame = rendered_frame + 1;
        }
        _ => state.prepaint_frame = STALE_FRAME,
    }
}

/// Moves the paint range of a cached view inside a range `reuse_paint` replayed from the
/// rendered frame to where the copy put it.
pub(crate) fn rebase_replayed_paint(
    state: &mut dyn Any,
    rendered_frame: u64,
    replayed: &Range<PaintIndex>,
    new_start: &PaintIndex,
) {
    let Some(Some(state)) = state.downcast_mut::<Option<ViewElementState>>() else {
        return;
    };
    if state.paint_frame != rendered_frame {
        return;
    }
    match (
        state.paint_range.start.rebased(replayed, new_start),
        state.paint_range.end.rebased(replayed, new_start),
    ) {
        (Some(start), Some(end)) => {
            state.paint_range = start..end;
            state.paint_frame = rendered_frame + 1;
        }
        _ => state.paint_frame = STALE_FRAME,
    }
}

impl ViewElementState {
    /// Records what the view accessed in a new draw of it, registering it as a reader of
    /// the entities it accessed for the first time and no longer of those it stopped
    /// accessing.
    fn replace_accessed_entities(&mut self, accessed_entities: FxHashSet<EntityId>) {
        let mut readers = self.entity_readers.borrow_mut();
        for entity in &self.accessed_entities {
            if !accessed_entities.contains(entity) {
                readers.remove(*entity, self.view_id);
            }
        }
        for entity in &accessed_entities {
            if !self.accessed_entities.contains(entity) {
                readers.add(*entity, self.view_id);
            }
        }
        self.accessed_entities = accessed_entities;
    }

    /// Adds what the view accessed in a later phase of the same draw.
    fn extend_accessed_entities(&mut self, accessed_entities: FxHashSet<EntityId>) {
        let mut readers = self.entity_readers.borrow_mut();
        for entity in accessed_entities {
            if self.accessed_entities.insert(entity) {
                readers.add(entity, self.view_id);
            }
        }
    }
}

impl Drop for ViewElementState {
    fn drop(&mut self) {
        // A state is dropped when the view stops being drawn there, or by a frame
        // being cleared; neither happens while the readers are borrowed, but don't
        // panic in a destructor if that ever changes: a stale reader only costs a
        // redundant invalidation.
        if let Ok(mut readers) = self.entity_readers.try_borrow_mut() {
            for entity in &self.accessed_entities {
                readers.remove(*entity, self.view_id);
            }
        }
    }
}

/// For each entity, the cached views that read it during their last draw, so that
/// notifying the entity draws them again even if they don't observe it.
///
/// A cached view is otherwise only drawn again when it or a view inside it is notified,
/// so a view that reads a model without observing it would keep showing the model as it
/// was. A view drawn by several cached elements is counted once per element.
#[derive(Default)]
pub(crate) struct EntityReaders {
    readers: FxHashMap<EntityId, SmallVec<[(EntityId, u32); 2]>>,
}

impl EntityReaders {
    fn add(&mut self, entity: EntityId, view: EntityId) {
        if entity == view {
            // Notifying the view itself already draws it again.
            return;
        }
        let readers = self.readers.entry(entity).or_default();
        if let Some((_, count)) = readers.iter_mut().find(|(reader, _)| *reader == view) {
            *count += 1;
        } else {
            readers.push((view, 1));
        }
    }

    fn remove(&mut self, entity: EntityId, view: EntityId) {
        if entity == view {
            return;
        }
        let Some(readers) = self.readers.get_mut(&entity) else {
            return;
        };
        if let Some(index) = readers.iter().position(|(reader, _)| *reader == view) {
            readers[index].1 -= 1;
            if readers[index].1 == 0 {
                readers.swap_remove(index);
                if readers.is_empty() {
                    self.readers.remove(&entity);
                }
            }
        }
    }

    /// The cached views that read `entity` during their last draw.
    pub(crate) fn readers_of(&self, entity: EntityId) -> impl Iterator<Item = EntityId> + '_ {
        self.readers
            .get(&entity)
            .into_iter()
            .flatten()
            .map(|(reader, _)| *reader)
    }

    #[cfg(test)]
    pub(crate) fn len(&self) -> usize {
        self.readers.len()
    }
}

struct ViewElementCacheKey {
    bounds: Bounds<Pixels>,
    content_mask: ContentMask<Pixels>,
    text_style: TextStyle,
    opacity: f32,
    /// Rems inside the view are resolved against it when the view is laid out.
    rem_size: Pixels,
    /// The image cache images inside the view are loaded through, if not the global one:
    /// another cache can load them differently.
    image_cache: Option<EntityId>,
}

#[cfg(not(gpui_hot_reload))]
#[inline]
fn render_view<V: View>(view: V, window: &mut Window, cx: &mut App) -> AnyElement {
    view.render(window, cx).into_any_element()
}

/// Every view and component render passes through this hot-patchable boundary, so the
/// patched code for that render and everything it calls runs on the next frame.
#[cfg(gpui_hot_reload)]
fn render_view<V: View>(view: V, window: &mut Window, cx: &mut App) -> AnyElement {
    #[inline(never)]
    fn render_view_impl<V: View>(view: V, window: &mut Window, cx: &mut App) -> AnyElement {
        view.render(window, cx).into_any_element()
    }

    subsecond::HotFn::current(render_view_impl::<V>).call((view, window, cx))
}

impl<V: View> Element for ViewElement<V> {
    type RequestLayoutState = Option<AnyElement>;
    type PrepaintState = Option<AnyElement>;

    fn id(&self) -> Option<ElementId> {
        self.entity_id.map(ElementId::View)
    }

    fn source_location(&self) -> Option<&'static core::panic::Location<'static>> {
        #[cfg(debug_assertions)]
        return Some(self.source);

        #[cfg(not(debug_assertions))]
        return None;
    }

    fn request_layout(
        &mut self,
        _id: Option<&GlobalElementId>,
        _inspector_id: Option<&InspectorElementId>,
        window: &mut Window,
        cx: &mut App,
    ) -> (LayoutId, Self::RequestLayoutState) {
        if let Some(entity_id) = self.entity_id {
            // Stateful path: create a reactive boundary.
            #[cfg(feature = "profiler")]
            let start = window.window_profiler.begin_view();
            let view = &mut self.view;
            let layout = request_layout_view(
                entity_id,
                self.cached_style.as_ref(),
                window,
                cx,
                &mut |window, cx| render_view(view.take().unwrap(), window, cx),
            );
            #[cfg(feature = "profiler")]
            window.window_profiler.end_view(
                start,
                self.view_type_name,
                crate::profiler::ViewPhase::RequestLayout,
            );
            layout
        } else {
            // Stateless path: isolate subtree via type name (no entity identity).
            request_layout_component(type_name::<V>(), window, cx, &mut |window, cx| {
                render_view(self.view.take().unwrap(), window, cx)
            })
        }
    }

    fn prepaint(
        &mut self,
        global_id: Option<&GlobalElementId>,
        _inspector_id: Option<&InspectorElementId>,
        bounds: Bounds<Pixels>,
        element: &mut Self::RequestLayoutState,
        window: &mut Window,
        cx: &mut App,
    ) -> Option<AnyElement> {
        if let Some(entity_id) = self.entity_id {
            // Stateful path.
            #[cfg(feature = "profiler")]
            let start = window.window_profiler.begin_view();
            let prepainted = prepaint_view(
                entity_id,
                global_id,
                bounds,
                element,
                window,
                cx,
                &mut |window, cx| render_view(self.view.take().unwrap(), window, cx),
            );
            #[cfg(feature = "profiler")]
            window.window_profiler.end_view(
                start,
                self.view_type_name,
                crate::profiler::ViewPhase::Prepaint,
            );
            prepainted
        } else {
            // Stateless path: just prepaint the element.
            prepaint_component(type_name::<V>(), element, window, cx)
        }
    }

    fn paint(
        &mut self,
        global_id: Option<&GlobalElementId>,
        _inspector_id: Option<&InspectorElementId>,
        _bounds: Bounds<Pixels>,
        _request_layout: &mut Self::RequestLayoutState,
        element: &mut Self::PrepaintState,
        window: &mut Window,
        cx: &mut App,
    ) {
        if let Some(entity_id) = self.entity_id {
            // Stateful path.
            #[cfg(feature = "profiler")]
            let start = window.window_profiler.begin_view();
            paint_view(
                entity_id,
                self.cached_style.is_some(),
                global_id,
                element,
                window,
                cx,
            );
            #[cfg(feature = "profiler")]
            window.window_profiler.end_view(
                start,
                self.view_type_name,
                crate::profiler::ViewPhase::Paint,
            );
        } else {
            // Stateless path: just paint the element.
            paint_component(std::any::type_name::<V>(), element, window, cx);
        }
    }
}

/// A view that renders nothing
pub struct EmptyView;

impl Render for EmptyView {
    fn render(&mut self, _window: &mut Window, _cx: &mut Context<Self>) -> impl IntoElement {
        Empty
    }
}

#[inline(never)]
fn request_layout_view(
    entity_id: EntityId,
    cached_style: Option<&StyleRefinement>,
    window: &mut Window,
    cx: &mut App,
    render: &mut dyn FnMut(&mut Window, &mut App) -> AnyElement,
) -> (LayoutId, Option<AnyElement>) {
    window.with_rendered_view(entity_id, |window| {
        let caching_disabled = window.is_inspector_picking(cx);
        match cached_style {
            Some(style) if !caching_disabled => {
                let mut root_style = Style::default();
                root_style.refine(style);
                let layout_id = window.request_layout(root_style, None, cx);
                (layout_id, None)
            }
            _ => {
                let mut element = render(window, cx);
                let layout_id = element.request_layout(window, cx);
                (layout_id, Some(element))
            }
        }
    })
}

#[inline(never)]
fn request_layout_component(
    name: &'static str,
    window: &mut Window,
    cx: &mut App,
    render: &mut dyn FnMut(&mut Window, &mut App) -> AnyElement,
) -> (LayoutId, Option<AnyElement>) {
    window.with_id(ElementId::from(name), |window| {
        let mut element = render(window, cx);
        let layout_id = element.request_layout(window, cx);
        (layout_id, Some(element))
    })
}

#[inline(never)]
fn prepaint_view(
    entity_id: EntityId,
    global_id: Option<&GlobalElementId>,
    bounds: Bounds<Pixels>,
    element: &mut Option<AnyElement>,
    window: &mut Window,
    cx: &mut App,
    render: &mut dyn FnMut(&mut Window, &mut App) -> AnyElement,
) -> Option<AnyElement> {
    window.set_view_id(entity_id);
    window.with_rendered_view(entity_id, |window| {
        if let Some(mut element) = element.take() {
            element.prepaint(window, cx);
            return Some(element);
        }

        window.with_element_state::<ViewElementState, _>(
            global_id.unwrap(),
            |element_state, window| {
                let content_mask = window.content_mask();
                let text_style = window.text_style();
                let opacity = window.element_opacity();
                let rem_size = window.rem_size();
                let image_cache = window
                    .image_cache_stack
                    .last()
                    .map(crate::AnyImageCache::entity_id);

                // Opacity is compared by bits so that a NaN opacity still matches itself
                // and the view keeps using its cache.
                let reusable = element_state.as_ref().is_some_and(|element_state| {
                    element_state.cache_key.bounds == bounds
                        && element_state.cache_key.content_mask == content_mask
                        && element_state.cache_key.text_style == text_style
                        && element_state.cache_key.opacity.to_bits() == opacity.to_bits()
                        && element_state.cache_key.rem_size == rem_size
                        && element_state.cache_key.image_cache == image_cache
                        && !element_state.reads_ancestor_group
                        && element_state.prepaint_frame == window.rendered_frame_index
                        && element_state.paint_frame == window.rendered_frame_index
                }) && !window.dirty_views.contains(&entity_id)
                    && !window.refreshing;
                if reusable && let Some(mut element_state) = element_state {
                    window.reused_demand.add(element_state.demand);
                    let prepaint_start = window.prepaint_index();
                    window.reuse_prepaint(
                        element_state.prepaint_range.clone(),
                        Some(&element_state.nested_in_prepaint),
                    );
                    cx.entities
                        .extend_accessed(element_state.accessed_entities.iter().copied());
                    let prepaint_end = window.prepaint_index();
                    element_state.prepaint_range = prepaint_start..prepaint_end;
                    element_state.prepaint_frame = window.rendered_frame_index + 1;

                    return (None, element_state);
                }

                let prepaint_start = window.prepaint_index();
                let first_hitbox_id = window.next_hitbox_id();
                let demand_start = window.demand_so_far();
                let ((element, accessed_entities), group_read) =
                    GroupHitboxes::track_reads(cx, |cx| {
                        cx.detect_accessed_entities(|cx| {
                            let mut element = render(window, cx);
                            element.layout_as_root(
                                Size::<AvailableSpace>::from(bounds.size),
                                window,
                                cx,
                            );
                            element.prepaint_at(bounds.origin, window, cx);
                            element
                        })
                    });
                let demand = window.demand_so_far().since(demand_start);
                let reads_ancestor_group =
                    group_read.is_some_and(|hitbox_id| hitbox_id.precedes(first_hitbox_id));

                let prepaint_end = window.prepaint_index();
                let nested_in_prepaint = window.view_states_since_prepaint(&prepaint_start);

                let cache_key = ViewElementCacheKey {
                    bounds,
                    content_mask,
                    text_style,
                    opacity,
                    rem_size,
                    image_cache,
                };
                let element_state = match element_state {
                    Some(mut element_state) => {
                        element_state.demand = demand;
                        element_state.replace_accessed_entities(accessed_entities);
                        element_state.prepaint_range = prepaint_start..prepaint_end;
                        element_state.prepaint_frame = window.rendered_frame_index + 1;
                        element_state.paint_range = PaintIndex::default()..PaintIndex::default();
                        element_state.cache_key = cache_key;
                        element_state.first_hitbox_id = first_hitbox_id;
                        element_state.reads_ancestor_group = reads_ancestor_group;
                        element_state.nested_in_prepaint = nested_in_prepaint;
                        element_state
                    }
                    None => {
                        let mut element_state = ViewElementState {
                            demand,
                            accessed_entities: FxHashSet::default(),
                            view_id: entity_id,
                            entity_readers: window.entity_readers.clone(),
                            prepaint_range: prepaint_start..prepaint_end,
                            paint_range: PaintIndex::default()..PaintIndex::default(),
                            prepaint_frame: window.rendered_frame_index + 1,
                            paint_frame: STALE_FRAME,
                            cache_key,
                            first_hitbox_id,
                            reads_ancestor_group,
                            nested_in_prepaint,
                            nested_in_paint: SmallVec::new(),
                        };
                        element_state.replace_accessed_entities(accessed_entities);
                        element_state
                    }
                };
                (Some(element), element_state)
            },
        )
    })
}

#[inline(never)]
fn prepaint_component(
    name: &'static str,
    element: &mut Option<AnyElement>,
    window: &mut Window,
    cx: &mut App,
) -> Option<AnyElement> {
    window.with_id(ElementId::from(name), |window| {
        element.as_mut().unwrap().prepaint(window, cx);
    });
    Some(element.take().unwrap())
}

#[inline(never)]
fn paint_view(
    entity_id: EntityId,
    cached: bool,
    global_id: Option<&GlobalElementId>,
    element: &mut Option<AnyElement>,
    window: &mut Window,
    cx: &mut App,
) {
    window.with_rendered_view(entity_id, |window| {
        let caching_disabled = window.is_inspector_picking(cx);
        if cached && !caching_disabled {
            window.with_element_state::<ViewElementState, _>(
                global_id.unwrap(),
                |element_state, window| {
                    let mut element_state = element_state.unwrap();

                    let paint_start = window.paint_index();
                    let opacity = window.element_opacity();

                    // Prepaint can only predict the opacity paint applies: an ancestor's
                    // hover or drag-over style depends on this frame's hit test, which
                    // isn't known until prepaint finishes. The key records what was
                    // actually painted, and output replayed under a different opacity is
                    // redrawn on the next frame.
                    if let Some(element) = element {
                        let (((), accessed_entities), group_read) =
                            GroupHitboxes::track_reads(cx, |cx| {
                                cx.detect_accessed_entities(|cx| element.paint(window, cx))
                            });
                        element_state.extend_accessed_entities(accessed_entities);
                        element_state.reads_ancestor_group |= group_read.is_some_and(|hitbox_id| {
                            hitbox_id.precedes(element_state.first_hitbox_id)
                        });
                        element_state.cache_key.opacity = opacity;
                        element_state.nested_in_paint =
                            window.view_states_since_paint(&paint_start);
                    } else {
                        window.reuse_paint(
                            element_state.paint_range.clone(),
                            Some(&element_state.nested_in_paint),
                        );
                        if element_state.cache_key.opacity.to_bits() != opacity.to_bits() {
                            window.request_animation_frame();
                        }
                    }

                    let paint_end = window.paint_index();
                    element_state.paint_range = paint_start..paint_end;
                    element_state.paint_frame = window.rendered_frame_index + 1;

                    ((), element_state)
                },
            )
        } else {
            element.as_mut().unwrap().paint(window, cx);
        }
    });
}

#[inline(never)]
fn paint_component(
    name: &'static str,
    element: &mut Option<AnyElement>,
    window: &mut Window,
    cx: &mut App,
) {
    window.with_id(ElementId::Name(name.into()), |window| {
        element.as_mut().unwrap().paint(window, cx);
    });
}

#[cfg(test)]
mod tests {
    use crate::{
        AnyView, AnyWindowHandle, AppContext as _, Context, Entity, Hsla, InteractiveElement as _,
        IntoElement, ParentElement as _, Render, StatefulInteractiveElement as _, StyleRefinement,
        Styled as _, TestAppContext, Window, div, px, rgb,
    };
    use std::{cell::Cell, rc::Rc};

    /// A plain model, read by views that don't observe it.
    struct Model {
        color: u32,
    }

    /// Paints the model's color, reading the model without observing it.
    struct Reader {
        model: Entity<Model>,
        renders: Rc<Cell<usize>>,
    }

    impl Render for Reader {
        fn render(&mut self, _: &mut Window, cx: &mut Context<Self>) -> impl IntoElement {
            self.renders.set(self.renders.get() + 1);
            div().size_full().bg(rgb(self.model.read(cx).color))
        }
    }

    /// A cached view around another cached view, and nothing else.
    struct Outer {
        inner: Entity<Reader>,
        renders: Rc<Cell<usize>>,
    }

    impl Render for Outer {
        fn render(&mut self, _: &mut Window, _: &mut Context<Self>) -> impl IntoElement {
            self.renders.set(self.renders.get() + 1);
            div().size_full().child(
                self.inner
                    .clone()
                    .cached(StyleRefinement::default().size(px(50.))),
            )
        }
    }

    /// An uncached root around one cached view, `Outer` or `Reader`.
    struct Root {
        child: Option<AnyView>,
    }

    impl Render for Root {
        fn render(&mut self, _: &mut Window, _: &mut Context<Self>) -> impl IntoElement {
            div().size_full().children(
                self.child
                    .clone()
                    .map(|child| child.cached(StyleRefinement::default().size(px(100.)))),
            )
        }
    }

    fn draw(window: AnyWindowHandle, cx: &mut TestAppContext) {
        cx.update_window(window, |_, window, cx| window.draw(cx).clear(cx))
            .expect("window should be open");
    }

    fn painted_colors(window: AnyWindowHandle, cx: &mut TestAppContext) -> Vec<Hsla> {
        cx.update_window(window, |_, window, _| {
            window
                .rendered_frame
                .scene
                .quads
                .iter()
                .map(|quad| quad.background.solid)
                .collect()
        })
        .expect("window should be open")
    }

    /// A cached view that reads a model it doesn't observe is drawn again when the
    /// model is notified, also when it is nested in another cached view.
    #[gpui::test]
    fn cached_view_rerenders_when_an_entity_it_reads_is_notified(cx: &mut TestAppContext) {
        for nested in [false, true] {
            let model = cx.new(|_| Model { color: 0xff0000 });
            let reader_renders = Rc::new(Cell::new(0));
            let reader = cx.new(|_| Reader {
                model: model.clone(),
                renders: reader_renders.clone(),
            });
            let child: AnyView = if nested {
                cx.new(|_| Outer {
                    inner: reader.clone(),
                    renders: Rc::new(Cell::new(0)),
                })
                .into()
            } else {
                reader.clone().into()
            };
            let window: AnyWindowHandle = cx.add_window(|_, _| Root { child: Some(child) }).into();
            draw(window, cx);
            assert_eq!(reader_renders.get(), 1);
            assert_eq!(painted_colors(window, cx), [Hsla::from(rgb(0xff0000))]);

            model.update(cx, |model, cx| {
                model.color = 0x00ff00;
                cx.notify();
            });
            draw(window, cx);
            assert_eq!(reader_renders.get(), 2, "nested: {nested}");
            assert_eq!(
                painted_colors(window, cx),
                [Hsla::from(rgb(0x00ff00))],
                "nested: {nested}"
            );

            // Notifying a model the view doesn't read leaves it cached.
            let unread = cx.new(|_| Model { color: 0 });
            unread.update(cx, |_, cx| cx.notify());
            draw(window, cx);
            assert_eq!(reader_renders.get(), 2, "nested: {nested}");
        }
    }

    /// A cached view whose deferred element reads a model while it is drawn is drawn
    /// again when the model is notified: the deferred element is drawn after the view,
    /// outside of what the view's own draw read.
    #[gpui::test]
    fn cached_view_rerenders_when_its_deferred_element_reads_a_notified_entity(
        cx: &mut TestAppContext,
    ) {
        struct Deferring {
            model: Entity<Model>,
            renders: Rc<Cell<usize>>,
        }

        impl Render for Deferring {
            fn render(&mut self, _: &mut Window, _: &mut Context<Self>) -> impl IntoElement {
                self.renders.set(self.renders.get() + 1);
                let model = self.model.clone();
                div().size_full().child(crate::deferred(
                    crate::canvas(
                        move |_, _, cx| model.read(cx).color,
                        |bounds, color, window, _| {
                            window.paint_quad(crate::fill(bounds, rgb(color)));
                        },
                    )
                    .size(px(20.)),
                ))
            }
        }

        let model = cx.new(|_| Model { color: 0xff0000 });
        let renders = Rc::new(Cell::new(0));
        let deferring = cx.new(|_| Deferring {
            model: model.clone(),
            renders: renders.clone(),
        });
        let window: AnyWindowHandle = cx
            .add_window(|_, _| Root {
                child: Some(deferring.into()),
            })
            .into();
        draw(window, cx);
        assert_eq!(renders.get(), 1);
        assert_eq!(painted_colors(window, cx), [Hsla::from(rgb(0xff0000))]);

        model.update(cx, |model, cx| {
            model.color = 0x00ff00;
            cx.notify();
        });
        draw(window, cx);
        assert_eq!(renders.get(), 2);
        assert_eq!(painted_colors(window, cx), [Hsla::from(rgb(0x00ff00))]);
    }

    /// A cached view stops being a reader of what it read once it is no longer drawn,
    /// so the readers don't grow with every view an application ever drew.
    #[gpui::test]
    fn cached_view_stops_reading_entities_when_no_longer_drawn(cx: &mut TestAppContext) {
        let model = cx.new(|_| Model { color: 0xff0000 });
        let reader = cx.new(|_| Reader {
            model: model.clone(),
            renders: Rc::new(Cell::new(0)),
        });
        let outer = cx.new(|_| Outer {
            inner: reader,
            renders: Rc::new(Cell::new(0)),
        });
        let window = cx.add_window(|_, _| Root {
            child: Some(outer.into()),
        });
        draw(window.into(), cx);
        let readers = |cx: &mut TestAppContext| {
            cx.update_window(window.into(), |_, window, _| {
                window.entity_readers.borrow().len()
            })
            .expect("window should be open")
        };
        assert!(readers(cx) > 0);

        window
            .update(cx, |root, _, cx| {
                root.child = None;
                cx.notify();
            })
            .expect("window should be open");
        draw(window.into(), cx);
        assert_eq!(readers(cx), 0);
    }

    /// A cached view around any other cached view.
    struct Wrapper {
        inner: AnyView,
        renders: Rc<Cell<usize>>,
    }

    impl Render for Wrapper {
        fn render(&mut self, _: &mut Window, _: &mut Context<Self>) -> impl IntoElement {
            self.renders.set(self.renders.get() + 1);
            div().size_full().child(
                self.inner
                    .clone()
                    .cached(StyleRefinement::default().size(px(50.))),
            )
        }
    }

    /// Opens a window whose root caches `inner`, directly or inside a `Wrapper`.
    fn open_window(
        inner: AnyView,
        nested: bool,
        cx: &mut TestAppContext,
    ) -> crate::WindowHandle<Root> {
        let child = if nested {
            cx.new(|_| Wrapper {
                inner,
                renders: Rc::new(Cell::new(0)),
            })
            .into()
        } else {
            inner
        };
        cx.add_window(|_, _| Root { child: Some(child) })
    }

    /// The painted quads' widths in logical pixels.
    fn painted_widths(window: AnyWindowHandle, cx: &mut TestAppContext) -> Vec<f32> {
        cx.update_window(window, |_, window, _| {
            let scale_factor = window.scale_factor();
            window
                .rendered_frame
                .scene
                .quads
                .iter()
                .map(|quad| quad.bounds.size.width.0 / scale_factor)
                .collect()
        })
        .expect("window should be open")
    }

    /// A cached view is drawn again when the rem size it would be drawn at changes.
    #[gpui::test]
    fn cached_view_follows_the_rem_size(cx: &mut TestAppContext) {
        struct RemSized;

        impl Render for RemSized {
            fn render(&mut self, _: &mut Window, _: &mut Context<Self>) -> impl IntoElement {
                div().w(crate::rems(2.)).h(px(10.)).bg(rgb(0xff0000))
            }
        }

        for nested in [false, true] {
            let window = open_window(cx.new(|_| RemSized).into(), nested, cx);
            window
                .update(cx, |_, window, _| window.set_rem_size(px(10.)))
                .expect("window should be open");
            draw(window.into(), cx);
            assert_eq!(painted_widths(window.into(), cx), [20.], "nested: {nested}");

            window
                .update(cx, |_, window, cx| {
                    window.set_rem_size(px(20.));
                    cx.notify();
                })
                .expect("window should be open");
            draw(window.into(), cx);
            assert_eq!(painted_widths(window.into(), cx), [40.], "nested: {nested}");
        }
    }

    /// A cached view styled by an ancestor's group hover follows the group's hover state
    /// after the ancestor is drawn again and gives the group a new hitbox.
    #[gpui::test]
    fn cached_view_follows_the_hover_of_an_ancestor_group(cx: &mut TestAppContext) {
        struct GroupHovered;

        impl Render for GroupHovered {
            fn render(&mut self, _: &mut Window, _: &mut Context<Self>) -> impl IntoElement {
                div()
                    .size_full()
                    .bg(rgb(0xff0000))
                    .group_hover("group", |style| style.bg(rgb(0x0000ff)))
            }
        }

        /// Draws `child` cached inside a hover group; cached itself or as the root.
        struct Grouping {
            child: AnyView,
        }

        impl Render for Grouping {
            fn render(&mut self, _: &mut Window, _: &mut Context<Self>) -> impl IntoElement {
                div().size(px(100.)).group("group").child(
                    self.child
                        .clone()
                        .cached(StyleRefinement::default().size(px(50.))),
                )
            }
        }

        fn move_mouse(window: AnyWindowHandle, x: f32, cx: &mut TestAppContext) {
            cx.update_window(window, |_, window, cx| {
                window.dispatch_event(
                    crate::PlatformInput::MouseMove(crate::MouseMoveEvent {
                        position: crate::point(px(x), px(x)),
                        pressed_button: None,
                        modifiers: crate::Modifiers::default(),
                    }),
                    cx,
                );
            })
            .expect("window should be open");
        }

        for nested in [false, true] {
            let child: AnyView = cx.new(|_| GroupHovered).into();
            let (window, grouping): (AnyWindowHandle, Entity<Grouping>) = if nested {
                let grouping = cx.new(|_| Grouping { child });
                let root_child = grouping.clone().into();
                let window = cx.add_window(|_, _| Root {
                    child: Some(root_child),
                });
                (window.into(), grouping)
            } else {
                let window = cx.add_window(|_, _| Grouping { child });
                let grouping = window.root(cx).expect("window should have a root");
                (window.into(), grouping)
            };
            move_mouse(window, 150., cx);
            draw(window, cx);
            assert_eq!(painted_colors(window, cx), [Hsla::from(rgb(0xff0000))]);

            grouping.update(cx, |_, cx| cx.notify());
            draw(window, cx);
            move_mouse(window, 10., cx);
            draw(window, cx);
            assert_eq!(
                painted_colors(window, cx),
                [Hsla::from(rgb(0x0000ff))],
                "nested: {nested}"
            );
        }
    }

    /// Opens a window whose root caches a `Reader`, and returns how often it rendered.
    fn open_reader_window(cx: &mut TestAppContext) -> (AnyWindowHandle, Rc<Cell<usize>>) {
        let model = cx.new(|_| Model { color: 0xff0000 });
        let renders = Rc::new(Cell::new(0));
        let reader = cx.new(|_| Reader {
            model,
            renders: renders.clone(),
        });
        let window = open_window(reader.into(), false, cx);
        (window.into(), renders)
    }

    /// Cached views are drawn again when the text rendering mode changes, which changes
    /// how the glyphs they painted are rasterized.
    #[gpui::test]
    fn cached_views_are_drawn_again_when_the_text_rendering_mode_changes(cx: &mut TestAppContext) {
        let (window, renders) = open_reader_window(cx);
        draw(window, cx);
        let drawn = renders.get();

        cx.update(|cx| cx.set_text_rendering_mode(crate::TextRenderingMode::Grayscale));
        draw(window, cx);
        assert_eq!(renders.get(), drawn + 1);

        // Setting the same mode again changes nothing.
        cx.update(|cx| cx.set_text_rendering_mode(crate::TextRenderingMode::Grayscale));
        draw(window, cx);
        assert_eq!(renders.get(), drawn + 1);
    }

    /// Cached views are drawn again when the window's appearance changes, since they
    /// may read it while drawing.
    #[gpui::test]
    fn cached_views_are_drawn_again_when_the_window_appearance_changes(cx: &mut TestAppContext) {
        let (window, renders) = open_reader_window(cx);
        draw(window, cx);
        let drawn = renders.get();

        let test_window = cx.test_window(window);
        cx.update(|_| test_window.simulate_appearance_change(crate::WindowAppearance::Dark));
        cx.run_until_parked();
        draw(window, cx);
        assert!(renders.get() > drawn);
    }

    /// Notifying a cached view draws the cached views inside it again only if they
    /// changed, and refreshing the window still draws every one of them again.
    #[gpui::test]
    fn notifying_a_cached_view_reuses_the_clean_cached_views_inside_it(cx: &mut TestAppContext) {
        let model = cx.new(|_| Model { color: 0xff0000 });
        let reader_renders = Rc::new(Cell::new(0));
        let outer_renders = Rc::new(Cell::new(0));
        let reader = cx.new(|_| Reader {
            model: model.clone(),
            renders: reader_renders.clone(),
        });
        let outer = cx.new(|_| Outer {
            inner: reader.clone(),
            renders: outer_renders.clone(),
        });
        let window: AnyWindowHandle = cx
            .add_window(|_, _| Root {
                child: Some(outer.clone().into()),
            })
            .into();
        draw(window, cx);
        let renders = || (outer_renders.get(), reader_renders.get());
        assert_eq!(renders(), (1, 1));

        outer.update(cx, |_, cx| cx.notify());
        draw(window, cx);
        assert_eq!(renders(), (2, 1));
        assert_eq!(painted_colors(window, cx), [Hsla::from(rgb(0xff0000))]);

        // The inner view's ancestors are drawn again with it.
        reader.update(cx, |_, cx| cx.notify());
        draw(window, cx);
        assert_eq!(renders(), (3, 2));

        model.update(cx, |model, cx| {
            model.color = 0x00ff00;
            cx.notify();
        });
        draw(window, cx);
        assert_eq!(renders(), (4, 3));
        assert_eq!(painted_colors(window, cx), [Hsla::from(rgb(0x00ff00))]);

        cx.update(|cx| cx.refresh_windows());
        draw(window, cx);
        assert_eq!(renders(), (5, 4));
    }

    /// Paints `count` small quads, each with a hitbox and a mouse listener.
    struct Varying {
        count: usize,
    }

    impl Render for Varying {
        fn render(&mut self, _: &mut Window, _: &mut Context<Self>) -> impl IntoElement {
            div().size_full().children((0..self.count).map(|index| {
                div()
                    .id(index)
                    .size(px(5.))
                    .bg(rgb(0x00ff00))
                    .on_mouse_down(crate::MouseButton::Left, |_, _, _| {})
            }))
        }
    }

    /// Counts the mouse downs on it.
    struct Clickable {
        clicks: Rc<Cell<usize>>,
        renders: Rc<Cell<usize>>,
    }

    impl Render for Clickable {
        fn render(&mut self, _: &mut Window, _: &mut Context<Self>) -> impl IntoElement {
            self.renders.set(self.renders.get() + 1);
            let clicks = self.clicks.clone();
            div()
                .id("clickable")
                .size_full()
                .bg(rgb(0xff0000))
                .on_mouse_down(crate::MouseButton::Left, move |_, _, _| {
                    clicks.set(clicks.get() + 1)
                })
        }
    }

    /// An uncached root that stacks cached views.
    struct Column {
        children: Vec<AnyView>,
    }

    impl Render for Column {
        fn render(&mut self, _: &mut Window, _: &mut Context<Self>) -> impl IntoElement {
            div()
                .size_full()
                .children(self.children.iter().map(|child| {
                    child
                        .clone()
                        .cached(StyleRefinement::default().size(px(100.)))
                }))
        }
    }

    fn painted_quads(
        window: AnyWindowHandle,
        cx: &mut TestAppContext,
    ) -> Vec<(Hsla, crate::Bounds<crate::ScaledPixels>)> {
        cx.update_window(window, |_, window, _| {
            window
                .rendered_frame
                .scene
                .quads
                .iter()
                .map(|quad| (quad.background.solid, quad.bounds))
                .collect()
        })
        .expect("window should be open")
    }

    /// A cached view nested in a cached view that was reused in the previous frame is
    /// reused from where that frame replayed it, not from where it was last drawn: here
    /// a sibling drawn before them changes how much it draws in between.
    #[gpui::test]
    fn nested_cached_view_is_reused_from_where_its_ancestor_was_replayed(cx: &mut TestAppContext) {
        let varying = cx.new(|_| Varying { count: 1 });
        let clicks = Rc::new(Cell::new(0));
        let clickable_renders = Rc::new(Cell::new(0));
        let clickable = cx.new(|_| Clickable {
            clicks: clicks.clone(),
            renders: clickable_renders.clone(),
        });
        let wrapper = cx.new(|_| Wrapper {
            inner: clickable.into(),
            renders: Rc::new(Cell::new(0)),
        });
        let children = vec![varying.clone().into(), wrapper.clone().into()];
        let window: AnyWindowHandle = cx.add_window(|_, _| Column { children }).into();
        draw(window, cx);

        for (step, count) in [4, 2, 7, 3].into_iter().enumerate() {
            let drawn = clickable_renders.get();
            // The wrapper is reused while the sibling before it draws more or less.
            varying.update(cx, |varying, cx| {
                varying.count = count;
                cx.notify();
            });
            draw(window, cx);
            // The wrapper is drawn again and reuses the view inside it.
            wrapper.update(cx, |_, cx| cx.notify());
            draw(window, cx);
            assert_eq!(clickable_renders.get(), drawn, "step {step}");

            let reference: AnyWindowHandle = cx
                .add_window(|_, cx| {
                    let inner = cx
                        .new(|_| Clickable {
                            clicks: Rc::new(Cell::new(0)),
                            renders: Rc::new(Cell::new(0)),
                        })
                        .into();
                    Column {
                        children: vec![
                            cx.new(|_| Varying { count }).into(),
                            cx.new(|_| Wrapper {
                                inner,
                                renders: Rc::new(Cell::new(0)),
                            })
                            .into(),
                        ],
                    }
                })
                .into();
            draw(reference, cx);
            assert_eq!(
                painted_quads(window, cx),
                painted_quads(reference, cx),
                "step {step}"
            );

            cx.update_window(window, |_, window, cx| {
                window.dispatch_event(
                    crate::PlatformInput::MouseDown(crate::MouseDownEvent {
                        button: crate::MouseButton::Left,
                        position: crate::point(px(10.), px(110.)),
                        modifiers: crate::Modifiers::default(),
                        click_count: 1,
                        first_mouse: false,
                    }),
                    cx,
                );
            })
            .expect("window should be open");
            assert_eq!(clicks.get(), step + 1, "step {step}");
            // Pressing refreshes the window, which draws every view again.
            draw(window, cx);
        }
    }

    fn dispatch(window: AnyWindowHandle, event: crate::PlatformInput, cx: &mut TestAppContext) {
        cx.update_window(window, |_, window, cx| {
            window.dispatch_event(event, cx);
        })
        .expect("window should be open");
    }

    fn mouse_move(
        x: f32,
        y: f32,
        pressed_button: Option<crate::MouseButton>,
    ) -> crate::PlatformInput {
        crate::PlatformInput::MouseMove(crate::MouseMoveEvent {
            position: crate::point(px(x), px(y)),
            pressed_button,
            modifiers: crate::Modifiers::default(),
        })
    }

    /// How many frames the window drew, and whether it will draw another.
    fn frames(window: AnyWindowHandle, cx: &mut TestAppContext) -> (u64, bool) {
        cx.update_window(window, |_, window, _| {
            (window.rendered_frame_index, window.invalidator.is_dirty())
        })
        .expect("window should be open")
    }

    /// Whether the window drew a frame since `before`, or will draw one.
    fn has_new_frame(
        window: AnyWindowHandle,
        before: (u64, bool),
        cx: &mut TestAppContext,
    ) -> bool {
        let (drawn, dirty) = frames(window, cx);
        dirty || drawn > before.0
    }

    /// Opens a window stacking `views` as cached views next to a cached `Reader`, and
    /// returns how often the reader rendered.
    fn open_window_with_reader(
        mut views: Vec<AnyView>,
        cx: &mut TestAppContext,
    ) -> (AnyWindowHandle, Rc<Cell<usize>>) {
        let model = cx.new(|_| Model { color: 0xff0000 });
        let renders = Rc::new(Cell::new(0));
        let reader = cx.new(|_| Reader {
            model,
            renders: renders.clone(),
        });
        views.insert(1, reader.into());
        let window = cx.add_window(|_, _| Column { children: views });
        (window.into(), renders)
    }

    /// Moving an active drag redraws the window without drawing cached views again,
    /// except when the drag starts or ends, or moves onto other hitboxes, where hover
    /// and drag-over styles change.
    #[gpui::test]
    fn dragging_reuses_cached_views_until_the_pointer_moves_onto_other_hitboxes(
        cx: &mut TestAppContext,
    ) {
        struct Dragged;

        struct DragPreview;

        impl Render for DragPreview {
            fn render(&mut self, _: &mut Window, _: &mut Context<Self>) -> impl IntoElement {
                div().size(px(10.)).bg(rgb(0x00ffff))
            }
        }

        struct Draggable;

        impl Render for Draggable {
            fn render(&mut self, _: &mut Window, _: &mut Context<Self>) -> impl IntoElement {
                div()
                    .id("draggable")
                    .size_full()
                    .bg(rgb(0x808080))
                    .on_drag(Dragged, |_, _, _, cx| cx.new(|_| DragPreview))
            }
        }

        struct DropTarget;

        impl Render for DropTarget {
            fn render(&mut self, _: &mut Window, _: &mut Context<Self>) -> impl IntoElement {
                div()
                    .id("drop-target")
                    .size_full()
                    .bg(rgb(0x404040))
                    .drag_over::<Dragged>(|style, _, _, _| style.bg(rgb(0xffff00)))
            }
        }

        let draggable: AnyView = cx.new(|_| Draggable).into();
        let drop_target: AnyView = cx.new(|_| DropTarget).into();
        let (window, reader_renders) = open_window_with_reader(vec![draggable, drop_target], cx);
        draw(window, cx);
        let drawn = reader_renders.get();
        let preview_origin = |cx: &mut TestAppContext| {
            painted_quads(window, cx)
                .into_iter()
                .find(|(color, _)| *color == Hsla::from(rgb(0x00ffff)))
                .map(|(_, bounds)| bounds.origin)
        };
        let painted = |color: u32, cx: &mut TestAppContext| {
            painted_colors(window, cx).contains(&Hsla::from(rgb(color)))
        };

        dispatch(window, mouse_move(10., 10., None), cx);
        dispatch(
            window,
            crate::PlatformInput::MouseDown(crate::MouseDownEvent {
                button: crate::MouseButton::Left,
                position: crate::point(px(10.), px(10.)),
                modifiers: crate::Modifiers::default(),
                click_count: 1,
                first_mouse: false,
            }),
            cx,
        );
        draw(window, cx);
        let drawn = drawn.max(reader_renders.get());
        // Starting the drag draws every view again.
        dispatch(
            window,
            mouse_move(20., 20., Some(crate::MouseButton::Left)),
            cx,
        );
        assert!(cx.update(|cx| cx.has_active_drag()));
        draw(window, cx);
        assert_eq!(reader_renders.get(), drawn + 1);
        let first_origin = preview_origin(cx).expect("the drag preview is drawn");

        // Moving within the same hitboxes moves the preview and reuses the views.
        for step in 0..3 {
            let before = frames(window, cx);
            dispatch(
                window,
                mouse_move(30. + step as f32, 30., Some(crate::MouseButton::Left)),
                cx,
            );
            assert!(has_new_frame(window, before, cx), "step {step}");
            draw(window, cx);
            assert_eq!(reader_renders.get(), drawn + 1, "step {step}");
        }
        assert_ne!(preview_origin(cx), Some(first_origin));

        // Moving onto the drop target draws its drag-over style.
        dispatch(
            window,
            mouse_move(30., 250., Some(crate::MouseButton::Left)),
            cx,
        );
        draw(window, cx);
        assert!(painted(0xffff00, cx));
        let drawn = reader_renders.get();
        dispatch(
            window,
            mouse_move(35., 260., Some(crate::MouseButton::Left)),
            cx,
        );
        draw(window, cx);
        assert_eq!(reader_renders.get(), drawn);
        assert!(painted(0xffff00, cx));

        // Moving off it again clears the style.
        dispatch(
            window,
            mouse_move(30., 150., Some(crate::MouseButton::Left)),
            cx,
        );
        draw(window, cx);
        assert!(!painted(0xffff00, cx));

        // Dropping ends the drag and draws every view again.
        let drawn = reader_renders.get();
        dispatch(
            window,
            crate::PlatformInput::MouseUp(crate::MouseUpEvent {
                button: crate::MouseButton::Left,
                position: crate::point(px(30.), px(150.)),
                modifiers: crate::Modifiers::default(),
                click_count: 1,
            }),
            cx,
        );
        assert!(!cx.update(|cx| cx.has_active_drag()));
        draw(window, cx);
        assert_eq!(reader_renders.get(), drawn + 1);
        assert_eq!(preview_origin(cx), None);
    }

    /// Answers every load with its one image, as a cache that decodes images its own
    /// way would.
    struct FixedImageCache(std::sync::Arc<crate::RenderImage>);

    impl crate::ImageCache for FixedImageCache {
        fn load(
            &mut self,
            _: &crate::Resource,
            _: &mut Window,
            _: &mut crate::App,
        ) -> Option<Result<std::sync::Arc<crate::RenderImage>, crate::ImageCacheError>> {
            Some(Ok(self.0.clone()))
        }
    }

    fn fixed_image_cache(width: u32, cx: &mut TestAppContext) -> Entity<FixedImageCache> {
        let frame = image::Frame::new(image::ImageBuffer::from_pixel(
            width,
            4,
            image::Rgba([0, 0, 0, 255]),
        ));
        cx.new(|_| {
            FixedImageCache(std::sync::Arc::new(crate::RenderImage::new(
                smallvec::SmallVec::from_elem(frame, 1),
            )))
        })
    }

    /// An image, at its own size unless `sized`.
    struct Picture {
        sized: bool,
    }

    impl Render for Picture {
        fn render(&mut self, _: &mut Window, _: &mut Context<Self>) -> impl IntoElement {
            let picture = crate::img("picture.png");
            if self.sized {
                picture.size(px(10.))
            } else {
                picture
            }
        }
    }

    /// Caches `child` inside an image cache element.
    struct Gallery {
        image_cache: Entity<FixedImageCache>,
        child: AnyView,
    }

    impl Render for Gallery {
        fn render(&mut self, _: &mut Window, _: &mut Context<Self>) -> impl IntoElement {
            crate::image_cache(self.image_cache.clone())
                .size_full()
                .child(
                    self.child
                        .clone()
                        .cached(StyleRefinement::default().size(px(50.))),
                )
        }
    }

    /// The ids of the images the window painted last.
    fn painted_images(window: AnyWindowHandle, cx: &mut TestAppContext) -> Vec<crate::ImageId> {
        cx.update_window(window, |_, window, _| {
            window
                .rendered_frame
                .painted_images
                .iter()
                .map(|params| params.image_id)
                .collect()
        })
        .expect("window should be open")
    }

    /// An image in a cached view is laid out with the image cache around the view, which
    /// gives it its size, as when the view isn't cached.
    #[gpui::test]
    fn cached_view_lays_out_images_with_the_enclosing_image_cache(cx: &mut TestAppContext) {
        let image_cache = fixed_image_cache(8, cx);
        let child = cx.new(|_| Picture { sized: false }).into();
        let window: AnyWindowHandle = cx.add_window(|_, _| Gallery { image_cache, child }).into();
        draw(window, cx);
        let sprite_widths = cx
            .update_window(window, |_, window, _| {
                let scale_factor = window.scale_factor();
                window
                    .rendered_frame
                    .scene
                    .polychrome_sprites
                    .iter()
                    .map(|sprite| sprite.bounds.size.width.0 / scale_factor)
                    .collect::<Vec<_>>()
            })
            .expect("window should be open");
        assert_eq!(sprite_widths, [8.]);
    }

    /// A cached view inside an image cache element is drawn again when the element is
    /// given another cache, which may load its images differently.
    #[gpui::test]
    fn cached_view_is_drawn_again_when_its_image_cache_changes(cx: &mut TestAppContext) {
        let first = fixed_image_cache(8, cx);
        let second = fixed_image_cache(6, cx);
        let first_image = first.read_with(cx, |cache, _| cache.0.id);
        let second_image = second.read_with(cx, |cache, _| cache.0.id);
        let child = cx.new(|_| Picture { sized: true }).into();
        let window = cx.add_window(|_, _| Gallery {
            image_cache: first,
            child,
        });
        draw(window.into(), cx);
        assert_eq!(painted_images(window.into(), cx), [first_image]);

        window
            .update(cx, |gallery, _, cx| {
                gallery.image_cache = second;
                cx.notify();
            })
            .expect("window should be open");
        draw(window.into(), cx);
        assert_eq!(painted_images(window.into(), cx), [second_image]);
    }

    /// A title bar in a cached view keeps its window control areas in the frames that
    /// reuse the view, replayed by itself or inside a cached view around it.
    #[gpui::test]
    fn reused_cached_view_keeps_its_window_control_areas(cx: &mut TestAppContext) {
        struct TitleBar;

        impl Render for TitleBar {
            fn render(&mut self, _: &mut Window, _: &mut Context<Self>) -> impl IntoElement {
                div()
                    .size_full()
                    .flex()
                    .flex_col()
                    .child(
                        div()
                            .id("drag")
                            .size(px(20.))
                            .window_control_area(crate::WindowControlArea::Drag),
                    )
                    .child(
                        div()
                            .id("close")
                            .size(px(20.))
                            .window_control_area(crate::WindowControlArea::Close),
                    )
            }
        }

        /// What the platform is told is under the pointer, as `on_hit_test_window_control`
        /// answers it.
        fn control_area(
            window: AnyWindowHandle,
            cx: &mut TestAppContext,
        ) -> Option<crate::WindowControlArea> {
            cx.update_window(window, |_, window, _| {
                window
                    .rendered_frame
                    .window_control_hitboxes
                    .iter()
                    .find(|(_, hitbox)| hitbox.is_hovered(window))
                    .map(|(area, _)| *area)
            })
            .expect("window should be open")
        }

        for nested in [false, true] {
            let title_bar: AnyView = cx.new(|_| TitleBar).into();
            let wrapper = cx.new(|_| Wrapper {
                inner: title_bar.clone(),
                renders: Rc::new(Cell::new(0)),
            });
            let child = if nested {
                wrapper.clone().into()
            } else {
                title_bar
            };
            let window = cx.add_window(|_, _| Root { child: Some(child) });
            let handle: AnyWindowHandle = window.into();
            draw(handle, cx);
            dispatch(handle, mouse_move(5., 25., None), cx);
            draw(handle, cx);
            assert_eq!(
                control_area(handle, cx),
                Some(crate::WindowControlArea::Close),
                "nested: {nested}"
            );

            // The root is drawn again and replays the cached view.
            window
                .update(cx, |_, _, cx| cx.notify())
                .expect("window should be open");
            draw(handle, cx);
            assert_eq!(
                control_area(handle, cx),
                Some(crate::WindowControlArea::Close),
                "nested: {nested}"
            );

            // The wrapper is drawn again and reuses the title bar from that replay.
            wrapper.update(cx, |_, cx| cx.notify());
            draw(handle, cx);
            dispatch(handle, mouse_move(5., 5., None), cx);
            assert_eq!(
                control_area(handle, cx),
                Some(crate::WindowControlArea::Drag),
                "nested: {nested}"
            );
        }
    }

    /// Files dragged into the window start a drag there, so cached drop targets draw their
    /// drag-over style, even when the pointer enters where the previous drag left it.
    #[gpui::test]
    fn file_drag_entering_the_window_draws_drag_over_styles(cx: &mut TestAppContext) {
        struct DropTarget;

        impl Render for DropTarget {
            fn render(&mut self, _: &mut Window, _: &mut Context<Self>) -> impl IntoElement {
                div()
                    .id("drop-target")
                    .size_full()
                    .bg(rgb(0x404040))
                    .drag_over::<crate::ExternalPaths>(|style, _, _, _| style.bg(rgb(0xffff00)))
            }
        }

        let drop_target: AnyView = cx.new(|_| DropTarget).into();
        let (window, _) = open_window_with_reader(vec![drop_target], cx);
        draw(window, cx);
        let drag_over_shown = |cx: &mut TestAppContext| {
            painted_colors(window, cx).contains(&Hsla::from(rgb(0xffff00)))
        };
        let position = crate::point(px(10.), px(10.));

        for (round, drop) in [false, true, false, true].into_iter().enumerate() {
            dispatch(
                window,
                crate::PlatformInput::FileDrop(crate::FileDropEvent::Entered {
                    position,
                    paths: crate::ExternalPaths(["/tmp/file.txt".into()].into_iter().collect()),
                }),
                cx,
            );
            draw(window, cx);
            assert!(drag_over_shown(cx), "round {round}");

            dispatch(
                window,
                crate::PlatformInput::FileDrop(crate::FileDropEvent::Pending { position }),
                cx,
            );
            draw(window, cx);
            assert!(drag_over_shown(cx), "round {round}");

            let end = if drop {
                crate::FileDropEvent::Submit { position }
            } else {
                crate::FileDropEvent::Exited
            };
            dispatch(window, crate::PlatformInput::FileDrop(end), cx);
            assert!(!cx.update(|cx| cx.has_active_drag()), "round {round}");
            draw(window, cx);
            assert!(!drag_over_shown(cx), "round {round}");
        }
    }

    /// A drag started in one window and moved into another draws the drag-over styles of
    /// the cached drop targets there, also when the previous drag ended in the first
    /// window with the pointer over the same hitboxes of the second.
    #[gpui::test]
    fn drag_moving_in_from_another_window_draws_drag_over_styles(cx: &mut TestAppContext) {
        struct Dragged;

        struct DragPreview;

        impl Render for DragPreview {
            fn render(&mut self, _: &mut Window, _: &mut Context<Self>) -> impl IntoElement {
                div().size(px(10.)).bg(rgb(0x00ffff))
            }
        }

        struct Draggable;

        impl Render for Draggable {
            fn render(&mut self, _: &mut Window, _: &mut Context<Self>) -> impl IntoElement {
                div()
                    .id("draggable")
                    .size_full()
                    .bg(rgb(0x808080))
                    .on_drag(Dragged, |_, _, _, cx| cx.new(|_| DragPreview))
            }
        }

        struct DropTarget;

        impl Render for DropTarget {
            fn render(&mut self, _: &mut Window, _: &mut Context<Self>) -> impl IntoElement {
                div()
                    .id("drop-target")
                    .size_full()
                    .bg(rgb(0x404040))
                    .drag_over::<Dragged>(|style, _, _, _| style.bg(rgb(0xffff00)))
            }
        }

        let source: AnyWindowHandle = cx
            .add_window(|_, cx| Column {
                children: vec![cx.new(|_| Draggable).into()],
            })
            .into();
        let target: AnyWindowHandle = cx
            .add_window(|_, cx| Column {
                children: vec![cx.new(|_| DropTarget).into()],
            })
            .into();
        draw(source, cx);
        draw(target, cx);
        let drag_over_shown = |cx: &mut TestAppContext| {
            painted_colors(target, cx).contains(&Hsla::from(rgb(0xffff00)))
        };
        let left_button = Some(crate::MouseButton::Left);

        for round in 0..2 {
            dispatch(source, mouse_move(10., 10., None), cx);
            dispatch(
                source,
                crate::PlatformInput::MouseDown(crate::MouseDownEvent {
                    button: crate::MouseButton::Left,
                    position: crate::point(px(10.), px(10.)),
                    modifiers: crate::Modifiers::default(),
                    click_count: 1,
                    first_mouse: false,
                }),
                cx,
            );
            dispatch(source, mouse_move(30., 30., left_button), cx);
            assert!(cx.update(|cx| cx.has_active_drag()), "round {round}");
            draw(source, cx);

            dispatch(target, mouse_move(20., 20., left_button), cx);
            draw(target, cx);
            assert!(drag_over_shown(cx), "round {round}");

            // The drag goes back to its window and is dropped there.
            dispatch(source, mouse_move(30., 30., left_button), cx);
            dispatch(
                source,
                crate::PlatformInput::MouseUp(crate::MouseUpEvent {
                    button: crate::MouseButton::Left,
                    position: crate::point(px(30.), px(30.)),
                    modifiers: crate::Modifiers::default(),
                    click_count: 1,
                }),
                cx,
            );
            assert!(!cx.update(|cx| cx.has_active_drag()), "round {round}");
            draw(source, cx);
            cx.update_window(target, |_, window, _| window.refresh())
                .expect("window should be open");
            draw(target, cx);
            assert!(!drag_over_shown(cx), "round {round}");
        }
    }

    /// Showing or hiding a tooltip draws the view that owns it again, and no other.
    #[gpui::test]
    fn tooltips_show_and_hide_without_drawing_other_cached_views(cx: &mut TestAppContext) {
        struct TooltipView;

        impl Render for TooltipView {
            fn render(&mut self, _: &mut Window, _: &mut Context<Self>) -> impl IntoElement {
                div().size(px(20.)).bg(rgb(0x00ffff))
            }
        }

        struct Owner {
            renders: Rc<Cell<usize>>,
        }

        impl Render for Owner {
            fn render(&mut self, _: &mut Window, _: &mut Context<Self>) -> impl IntoElement {
                self.renders.set(self.renders.get() + 1);
                div()
                    .id("owner")
                    .size_full()
                    .bg(rgb(0x808080))
                    .tooltip(|_, cx| cx.new(|_| TooltipView).into())
            }
        }

        let owner_renders = Rc::new(Cell::new(0));
        let owner: AnyView = cx
            .new(|_| Owner {
                renders: owner_renders.clone(),
            })
            .into();
        let (window, reader_renders) = open_window_with_reader(vec![owner], cx);
        draw(window, cx);
        let tooltip_shown = |cx: &mut TestAppContext| {
            painted_colors(window, cx).contains(&Hsla::from(rgb(0x00ffff)))
        };

        dispatch(window, mouse_move(10., 10., None), cx);
        draw(window, cx);
        let (reader_drawn, owner_drawn) = (reader_renders.get(), owner_renders.get());
        let before = frames(window, cx);
        cx.executor()
            .advance_clock(std::time::Duration::from_secs(1));
        cx.run_until_parked();
        assert!(has_new_frame(window, before, cx));
        draw(window, cx);
        assert!(tooltip_shown(cx));
        assert_eq!(owner_renders.get(), owner_drawn + 1);
        assert_eq!(reader_renders.get(), reader_drawn);

        let before = frames(window, cx);
        dispatch(window, mouse_move(10., 150., None), cx);
        cx.run_until_parked();
        assert!(has_new_frame(window, before, cx));
        draw(window, cx);
        assert!(!tooltip_shown(cx));
        assert_eq!(reader_renders.get(), reader_drawn);
    }

    /// A cached view keeps the tooltip request it made while its tooltip was shown. Once
    /// the tooltip is hidden, however that happens, a frame that reuses the view must not
    /// show it again: coming back onto the element waits for the delay again.
    #[gpui::test]
    fn hidden_tooltip_is_not_shown_again_by_a_reused_cached_view(cx: &mut TestAppContext) {
        struct TooltipView;

        impl Render for TooltipView {
            fn render(&mut self, _: &mut Window, _: &mut Context<Self>) -> impl IntoElement {
                div().size(px(20.)).bg(rgb(0x00ffff))
            }
        }

        struct Owner {
            hoverable: bool,
        }

        impl Render for Owner {
            fn render(&mut self, _: &mut Window, _: &mut Context<Self>) -> impl IntoElement {
                let build = |_: &mut Window, cx: &mut crate::App| cx.new(|_| TooltipView).into();
                let owner = div().id("owner").size_full().bg(rgb(0x808080));
                if self.hoverable {
                    owner.hoverable_tooltip(build)
                } else {
                    owner.tooltip(build)
                }
            }
        }

        #[derive(Debug, Clone, Copy)]
        enum Hide {
            MoveOff,
            MouseDown,
            Scroll,
            /// A hoverable tooltip hides after a delay once the pointer moves off.
            DelayedHide,
            /// A tooltip shown by a long press, which it keeps showing whatever the
            /// pointer does until the press ends, hidden by scrolling.
            ScrollAfterLongPress,
        }

        let delay = std::time::Duration::from_secs(1);
        for hide in [
            Hide::MoveOff,
            Hide::MouseDown,
            Hide::Scroll,
            Hide::DelayedHide,
            Hide::ScrollAfterLongPress,
        ] {
            let hoverable = matches!(hide, Hide::DelayedHide);
            let owner: AnyView = cx.new(|_| Owner { hoverable }).into();
            let (window, _) = open_window_with_reader(vec![owner], cx);
            draw(window, cx);
            let tooltip_shown = |cx: &mut TestAppContext| {
                painted_colors(window, cx).contains(&Hsla::from(rgb(0x00ffff)))
            };

            if let Hide::ScrollAfterLongPress = hide {
                dispatch(
                    window,
                    crate::PlatformInput::LongPress(crate::LongPressEvent {
                        phase: crate::TouchPhase::Started,
                        start_position: crate::point(px(10.), px(10.)),
                        position: crate::point(px(10.), px(10.)),
                    }),
                    cx,
                );
            } else {
                dispatch(window, mouse_move(10., 10., None), cx);
                draw(window, cx);
                cx.executor().advance_clock(delay);
                cx.run_until_parked();
            }
            draw(window, cx);
            assert!(tooltip_shown(cx), "{hide:?}");

            match hide {
                Hide::MoveOff | Hide::DelayedHide => {
                    dispatch(window, mouse_move(10., 150., None), cx);
                }
                Hide::MouseDown => dispatch(
                    window,
                    crate::PlatformInput::MouseDown(crate::MouseDownEvent {
                        button: crate::MouseButton::Left,
                        position: crate::point(px(10.), px(10.)),
                        modifiers: crate::Modifiers::default(),
                        click_count: 1,
                        first_mouse: false,
                    }),
                    cx,
                ),
                Hide::Scroll | Hide::ScrollAfterLongPress => dispatch(
                    window,
                    crate::PlatformInput::Scroll(crate::ScrollEvent {
                        position: crate::point(px(10.), px(10.)),
                        delta: crate::ScrollDelta::Pixels(crate::point(px(0.), px(5.))),
                        ..Default::default()
                    }),
                    cx,
                ),
            }
            cx.run_until_parked();
            draw(window, cx);
            cx.executor().advance_clock(delay);
            cx.run_until_parked();
            draw(window, cx);
            assert!(!tooltip_shown(cx), "{hide:?}");

            // Back on the element, the tooltip waits for its delay, whatever frame comes.
            dispatch(window, mouse_move(10., 12., None), cx);
            draw(window, cx);
            assert!(!tooltip_shown(cx), "{hide:?}");
            // Leaving before the delay leaves nothing behind.
            dispatch(window, mouse_move(10., 150., None), cx);
            draw(window, cx);
            assert!(!tooltip_shown(cx), "{hide:?}");

            // And after the delay it shows again.
            dispatch(window, mouse_move(10., 12., None), cx);
            draw(window, cx);
            cx.executor().advance_clock(delay);
            cx.run_until_parked();
            draw(window, cx);
            assert!(tooltip_shown(cx), "{hide:?}");
        }
    }
}
