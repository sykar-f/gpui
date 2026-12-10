use refineable::Refineable as _;

use crate::{
    App, Bounds, Element, ElementId, GlobalElementId, InspectorElementId, Pixels, Style,
    StyleRefinement, Styled, Window,
};

/// Construct a canvas element with the given paint callback.
/// Useful for adding short term custom drawing to a view.
pub fn canvas<T>(
    prepaint: impl 'static + FnOnce(Bounds<Pixels>, &mut Window, &mut App) -> T,
    paint: impl 'static + FnOnce(Bounds<Pixels>, T, &mut Window, &mut App),
) -> Canvas<T> {
    Canvas {
        prepaint: Some(Box::new(prepaint)),
        paint: Some(Box::new(paint)),
        style: Some(crate::elements::div::pooled_style_refinement()),
    }
}

/// A canvas element, meant for accessing the low level paint API without defining a whole
/// custom element
pub struct Canvas<T> {
    prepaint: Option<Box<dyn FnOnce(Bounds<Pixels>, &mut Window, &mut App) -> T>>,
    paint: Option<Box<dyn FnOnce(Bounds<Pixels>, T, &mut Window, &mut App)>>,
    /// Out of line, so that moving the canvas doesn't copy it; taken from and returned to
    /// the pool the divs use. Only `None` while the canvas is dropped.
    style: Option<Box<StyleRefinement>>,
}

impl<T> Drop for Canvas<T> {
    fn drop(&mut self) {
        if let Some(style) = self.style.take() {
            crate::elements::div::recycle_style_refinement(style);
        }
    }
}

impl<T> Canvas<T> {
    /// The style of the canvas. Computed again in each phase that needs it rather than kept
    /// as the layout state, which every phase of the canvas would move.
    fn refinement(&self) -> &StyleRefinement {
        self.style
            .as_deref()
            .expect("a canvas's style is only taken when dropped")
    }

    fn computed_style(&self) -> Style {
        let mut style = Style::default();
        style.refine(self.refinement());
        style
    }

    /// Whether painting the canvas's style would only call the paint callback, as it does
    /// for a style with no background, border color or shadow.
    fn style_paints_nothing(&self, cx: &App) -> bool {
        let style = self.refinement();
        #[cfg(debug_assertions)]
        if style.debug.is_some()
            || style.debug_below.is_some()
            || cx.has_global::<crate::DebugBelow>()
        {
            return false;
        }
        #[cfg(not(debug_assertions))]
        let _ = cx;
        style.background.is_none() && style.border_color.is_none() && style.box_shadow.is_none()
    }
}

impl<T: 'static> Element for Canvas<T> {
    type RequestLayoutState = ();
    type PrepaintState = Option<T>;

    fn id(&self) -> Option<ElementId> {
        None
    }

    fn source_location(&self) -> Option<&'static core::panic::Location<'static>> {
        None
    }

    fn request_layout(
        &mut self,
        _id: Option<&GlobalElementId>,
        _inspector_id: Option<&InspectorElementId>,
        window: &mut Window,
        cx: &mut App,
    ) -> (crate::LayoutId, Self::RequestLayoutState) {
        let style = self.computed_style();
        let layout_id = window.request_layout_by_ref(&style, [], cx);
        (layout_id, ())
    }

    fn prepaint(
        &mut self,
        _id: Option<&GlobalElementId>,
        _inspector_id: Option<&InspectorElementId>,
        bounds: Bounds<Pixels>,
        _request_layout: &mut (),
        window: &mut Window,
        cx: &mut App,
    ) -> Option<T> {
        Some(self.prepaint.take().unwrap()(bounds, window, cx))
    }

    fn paint(
        &mut self,
        _id: Option<&GlobalElementId>,
        _inspector_id: Option<&InspectorElementId>,
        bounds: Bounds<Pixels>,
        _request_layout: &mut (),
        prepaint: &mut Self::PrepaintState,
        window: &mut Window,
        cx: &mut App,
    ) {
        let prepaint = prepaint.take().unwrap();
        let paint = self.paint.take().unwrap();
        if self.style_paints_nothing(cx) {
            paint(bounds, prepaint, window, cx);
        } else {
            self.computed_style()
                .paint(bounds, window, cx, |window, cx| {
                    paint(bounds, prepaint, window, cx)
                });
        }
    }
}

impl<T> Styled for Canvas<T> {
    fn style(&mut self) -> &mut crate::StyleRefinement {
        self.style
            .as_deref_mut()
            .expect("a canvas's style is only taken when dropped")
    }
}

#[cfg(test)]
mod tests {
    use refineable::Refineable as _;

    use crate::{
        App, AppContext as _, Bounds, BoxShadow, Context, Div, Element, ElementId, GlobalElementId,
        InspectorElementId, IntoElement, LayoutId, ParentElement as _, Pixels, Render, Style,
        StyleRefinement, Styled, TestAppContext, Window, blue, canvas, div, green, hsla, point, px,
        red,
    };

    /// The canvas as it was before it stopped keeping its style as its layout state: the
    /// reference that [`super::Canvas`] must paint like.
    struct StyleKeepingCanvas {
        style: StyleRefinement,
    }

    impl Element for StyleKeepingCanvas {
        type RequestLayoutState = Style;
        type PrepaintState = ();

        fn id(&self) -> Option<ElementId> {
            None
        }

        fn source_location(&self) -> Option<&'static core::panic::Location<'static>> {
            None
        }

        fn request_layout(
            &mut self,
            _: Option<&GlobalElementId>,
            _: Option<&InspectorElementId>,
            window: &mut Window,
            cx: &mut App,
        ) -> (LayoutId, Style) {
            let mut style = Style::default();
            style.refine(&self.style);
            (window.request_layout(style.clone(), [], cx), style)
        }

        fn prepaint(
            &mut self,
            _: Option<&GlobalElementId>,
            _: Option<&InspectorElementId>,
            _: Bounds<Pixels>,
            _: &mut Style,
            _: &mut Window,
            _: &mut App,
        ) {
        }

        fn paint(
            &mut self,
            _: Option<&GlobalElementId>,
            _: Option<&InspectorElementId>,
            bounds: Bounds<Pixels>,
            style: &mut Style,
            _: &mut (),
            window: &mut Window,
            cx: &mut App,
        ) {
            style.paint(bounds, window, cx, |window, _| paint_canvas(bounds, window));
        }
    }

    fn paint_canvas(bounds: Bounds<Pixels>, window: &mut Window) {
        window.paint_quad(crate::fill(bounds, green()));
    }

    /// A canvas styled with `style`, or the reference canvas with the same style.
    struct StyledCanvasView {
        reference: bool,
        style: fn(Div) -> Div,
    }

    impl Render for StyledCanvasView {
        fn render(&mut self, _window: &mut Window, _cx: &mut Context<Self>) -> impl IntoElement {
            let style = (self.style)(div()).style().clone();
            let content = if self.reference {
                StyleKeepingCanvas { style }.into_any_element()
            } else {
                let mut canvas = canvas(
                    |_, _, _| (),
                    |bounds, (), window, _| paint_canvas(bounds, window),
                );
                *canvas.style() = style;
                canvas.into_any_element()
            };
            div().p(px(10.)).child(content)
        }
    }

    /// What the view paints, as text.
    fn painted(cx: &mut TestAppContext, reference: bool, style: fn(Div) -> Div) -> String {
        let window = cx.add_window(move |_, _| StyledCanvasView { reference, style });
        cx.update_window(window.into(), |_, window, cx| {
            window.draw(cx).clear(cx);
            let scene = &window.rendered_frame.scene;
            let quads = scene
                .quads
                .iter()
                .map(|quad| {
                    (
                        quad.bounds,
                        quad.background,
                        quad.border_color,
                        quad.corner_radii,
                        quad.border_widths,
                    )
                })
                .collect::<Vec<_>>();
            let shadows = scene
                .shadows
                .iter()
                .map(|shadow| (shadow.bounds, shadow.blur_radius, shadow.color))
                .collect::<Vec<_>>();
            format!("{quads:?} {shadows:?}")
        })
        .unwrap()
    }

    #[crate::test]
    fn canvas_paints_its_style_as_when_it_kept_it_from_layout(cx: &mut TestAppContext) {
        let styles: [fn(Div) -> Div; 5] = [
            |div| div.size(px(40.)),
            |div| div.size(px(40.)).bg(red()).rounded(px(4.)),
            |div| div.size(px(40.)).border_2().border_color(blue()),
            |div| {
                div.size(px(40.)).shadow(vec![BoxShadow {
                    color: hsla(0., 0., 0., 0.5),
                    offset: point(px(1.), px(2.)),
                    blur_radius: px(3.),
                    spread_radius: px(0.),
                    inset: false,
                }])
            },
            |div| div.size(px(40.)).shadow_none(),
        ];
        for style in styles {
            assert_eq!(painted(cx, false, style), painted(cx, true, style));
        }
        // Unstyled, the canvas paints only its own quad.
        let unstyled = painted(cx, false, styles[0]);
        assert_eq!(unstyled.matches("Solid(").count(), 1, "{unstyled}");
    }

    #[test]
    fn dropped_canvases_return_their_style_to_the_pool() {
        use crate::elements::div::pooled_style_refinement;

        let mut canvas = canvas(|_, _, _| (), |_, (), _, _| {})
            .size(px(77.))
            .bg(red());
        let style: *const StyleRefinement = canvas.style();
        drop(canvas);
        let reused = pooled_style_refinement();
        assert_eq!(&*reused as *const StyleRefinement, style);
        assert_eq!(*reused, StyleRefinement::default());
    }
}
