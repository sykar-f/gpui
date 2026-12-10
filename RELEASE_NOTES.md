# Release Notes

This file records changes that affect applications using GPUI's published
crates. Each release's notes are copied from here into the
[GitHub release](https://github.com/zed-industries/gpui/releases).

## Adding an entry

Add an entry under **Unreleased** in the same pull request as any change that
an application using GPUI could notice:

- Public API additions, removals, and signature changes.
- Behavior changes, including on a single platform or display backend.
- Bug fixes that applications could observe.
- New platform support, or changes to system requirements or dependencies.

Changes to CI, tests, examples, internal refactoring, and documentation don't
need an entry.

Write one line per change, prefixed with the main crate, in the section that
fits:

- **Breaking changes**: anything that can stop existing code from compiling or
  change its behavior. Say how to migrate.
- **Added**: new APIs and features.
- **Changed**: other changes to existing behavior.
- **Fixed**: bug fixes.

```markdown
- gpui_platform_windows: Apply mouse wheel setting changes without restarting the app. ([#123](https://github.com/zed-industries/gpui/pull/123))
```

Link the pull request once it's open. When a release is cut, the maintainer
renames **Unreleased** to the version and date, and starts a new empty
**Unreleased** section above it.

## Unreleased

### Breaking changes

- gpui_platform: Rename the platform backend and renderer crates: `gpui_macos`, `gpui_windows`, `gpui_linux`, `gpui_ios`, `gpui_web` and `gpui_apple` are now `gpui_platform_macos`, `gpui_platform_windows`, `gpui_platform_linux`, `gpui_platform_ios`, `gpui_platform_web` and `gpui_platform_apple`; `gpui_wgpu` and `gpui_d3d11` are now `gpui_renderer_wgpu` and `gpui_renderer_d3d11`; and `scheduler` is now `gpui_scheduler`. Update dependencies and `use` paths that name these crates directly. ([#284](https://github.com/zed-industries/gpui/pull/284))
- gpui: `RenderImage::as_bytes` is deprecated and returns `None` for an SVG that GPUI loaded, through `img()`, `Image::use_render_image` or `Image::get_render_image`, which it now keeps without pixels. Use `RenderImage::pixels`, which borrows the pixels of other images and rasterizes such an SVG.
- gpui: `RenderImage::as_bytes` also returns `None` for a still image that GPUI decoded the same ways, whose pixels it now drops once they are uploaded; `RenderImage::pixels` decodes them again. Images an application creates with `RenderImage::new` or `Image::to_image_data` keep their pixels.

### Added

- gpui: `swap_rgba_pa_to_bgra_pixels` converts a whole buffer of premultiplied RGBA pixels to straight-alpha BGRA with the results of `swap_rgba_pa_to_bgra`; it works a whole pixel at a time, which compilers vectorize, where a loop over `swap_rgba_pa_to_bgra` works byte by byte.
- gpui_platform: `current_headless_renderer` returns a Direct3D 11 renderer on Windows, so headless screenshot tests and GPU benchmarks run there with the same pipelines that draw windows. ([#282](https://github.com/zed-industries/gpui/pull/282))
- gpui: `BenchWindowContext::simulate_presentation_request` asks a benchmark window to present its last frame again, as the platform does when the window is exposed, so benchmarks can measure frames that present without drawing.
- gpui: `Scene::contents_id` identifies the primitives of a scene a window finished drawing, so a renderer asked to draw the same scene again can reuse what it uploaded for it. Scenes built outside a window have none. The id doesn't cover the sprites listed by `Scene::animated_sprites`, which the window moves before each present.
- gpui: `RenderImage::pixels` returns the BGRA pixels of a frame for every kind of image.

### Changed

- gpui: `Keymap` looks bindings up by the first keystroke of their sequence instead of visiting every binding on each key press, so resolving a key no longer costs time proportional to the size of the keymap (about 3000 bindings: a key matching nothing takes 0.4% of the instructions, one with bindings about a tenth). Results and their order are unchanged.
- gpui: Cloning a `KeyContext` no longer copies its entries: clones share them until one is changed, which makes resolving a key press (it clones the contexts on the path to the focused element, and again for keystroke observers) 17 to 34% cheaper once the lookup itself is fast.
- gpui_platform_apple: Loading a font family, as when text is first drawn in the system font, applies its OpenType features and fallbacks to a face only when the face is first used instead of to all of its faces (twenty-nine for the system font), about half the instructions. Which face a request resolves to is unchanged.
- gpui_platform_apple: Rasterizing an emoji that is not in the atlas yet converts its pixels to BGRA a word at a time instead of one at a time.
- gpui_platform_apple: Rasterizing a glyph that is not in the atlas yet takes about a third fewer instructions: the sized `CTFont` it draws with is kept for the next glyph of the same font and size instead of being made again.
- gpui_renderer_wgpu: A window that presents its last frame again without drawing, as on an expose or for a second after fast input, no longer writes the frame's instances again or creates their bind groups; scenes with animated SVGs are still written on every present.
- gpui_platform_apple: A window that presents its last frame again without drawing, as on an expose, for a second after fast input, or while an SVG turns with a timed transformation, no longer writes the frame's primitives into a GPU buffer again: the Metal renderer keeps the instance buffer of the last scene each window drew, one buffer per window (and the smaller ones a frame filled before it outgrew them, about as much again), until the window draws a different scene.
- gpui_platform_linux: No longer depends on `smol`, and `gpui`'s `hot-reload` feature uses `async-io` directly instead of `smol`. The Linux sleep and wake listener now runs on GPUI's background executor instead of smol's global executor. ([#297](https://github.com/zed-industries/gpui/pull/297))
- gpui: Replaying a cached view copies its text a layer at a time instead of a glyph at a time, so frames that reuse views cost less CPU.
- gpui: Vector paths outside the content mask are no longer binned, and the tiles of binned paths are reused for two frames.
- gpui: Items of `uniform_list` and `list` keep their layout nodes while the list scrolls instead of being laid out again.
- gpui_platform_apple: Lines of printable ASCII are laid out from text runs already shaped at the same font and size instead of being shaped by CoreText again. The cache holds up to about 1.3 MB.
- gpui_platform_apple: Long runs of printable ASCII, such as paragraphs of prose, are cached word by word once a run that starts or ends the same was laid out before at the same font and size, so a paragraph that grows or changes is shaped only where it changed; this also applies to lines over 512 bytes whose words are at most 128 bytes long, and paragraphs with too many words for the cache are shaped whole. Lines composed from cached words are laid out as CoreText lays out the whole line for fonts whose only interaction across a space is between the space and the glyph after it. A probe checks that for each font and size before its runs are cut, using about 315 small CoreText lines; fonts whose glyphs change by what is on the other side of a space are not cut, and a font and size whose cached words come out differently in two contexts stops being cut.
- gpui: Text lines outside the content mask are skipped instead of being walked glyph by glyph, and text that did not change no longer allocates every frame.
- gpui: A `div` no longer allocates its style every frame. Each thread keeps up to 8192 style boxes, about 5.2 MB, for reuse.
- gpui: Painting a line of text reads the scale factor, opacity, content mask, text rendering mode and glyph dilation once per line instead of once per glyph.
- gpui: A frame's primitives are put in draw order by counting their draw orders instead of comparing them, when the orders are small next to the number of primitives.
- gpui: A scene keeps its recorded paint operations as plain data: clearing them no longer visits each one, and a cached view's text layers are replayed with one copy.
- gpui: The bounds tree that assigns draw orders scans a leaf without branches, splits pages by sorting indices instead of entries, and searches each tier from its root page directly.
- gpui: Wrapping a line finds its wrap boundaries without hashing every glyph.
- gpui: A long line of text that grew at its end since the last frame, such as a streamed paragraph, is searched for line break opportunities only from its last word on, and wrapped again only from its last rows.
- gpui: The text system keeps the raster bounds of at most 14,336 glyphs, about 800 KB, instead of those of every glyph painted at every size, scale, subpixel position and color dilation since the app started.
- gpui: A window's line glyph cache keeps each line in an allocation of its own, so the free buckets of its table take 40 bytes each instead of 552: about 120-250 KB less per window in the RealisticUi benchmarks.
- gpui: Clipping glyphs and primitives to the content mask and intersecting content masks compare coordinates as floats instead of through the total order of `Pixels` and `ScaledPixels`. `ContentMask::<Pixels>::intersect` gives the same result for coordinates that are not NaN; with a NaN coordinate, it no longer orders NaN above or below every other value.
- gpui: Decoded images and rasterized SVGs are converted to BGRA, and SVGs un-premultiplied, a whole pixel at a time in vectorizable loops, with the same results: rasterizing an SVG takes about a quarter fewer instructions.
- gpui: Flushing effects no longer takes two write locks before each effect to look for dropped entities and focus handles when none were dropped.
- gpui: `BackgroundExecutor::timer` no longer dispatches a wrapping task to the background threads twice per timer: awaiting 100 short timers takes about 40% fewer instructions. Under a test dispatcher, timers are spawned as before.
- gpui: A frame request to a window with nothing to draw, present or release no longer updates the App: an idle display-link or frame-timer tick costs about half as many instructions.
- gpui: A line wrapped at more than one width runs the Unicode line breaker once: its break opportunities are kept with the cached line from its second wrap on.
- gpui: `StyledText` with highlights builds its text runs only when the text is measured, so highlighted text that did not change no longer rebuilds and compares them every frame.
- gpui: A `div` without hover, active, focus or group styles computes its style once per frame instead of once in each of its three phases.
- gpui: Dropping a frame's `div`s skips their listener lists that never allocated.
- gpui: A line of text painted two frames in a row keeps its placed glyphs and their atlas tiles, 128 bytes per glyph and 520 per line for the lines of the last two frames, and is repainted from them, also after scrolling vertically. Lines with underlines or strikethroughs are painted as before.
- gpui: A cached line's glyph sprites are inserted into the scene as one layer in one pass instead of one by one.
- gpui: The line glyph cache keeps a line's entry in place between frames instead of moving it between two maps.
- gpui: Clipping a primitive tests for the unit transformation inline instead of through a call for every primitive.
- gpui: A `div` whose style is computed once per frame pushes its text style by index in prepaint and paint instead of cloning it in every phase.
- gpui: `canvas` no longer carries its `Style` through its draw phases: `<Canvas<T> as Element>::RequestLayoutState` is now `()`.
- gpui: `svg` keeps its `Interactivity` in the element arena, with its style box from the per-thread pool, as `div` does.
- gpui: `canvas` keeps its style refinement in a box from the per-thread style pool.
- gpui: The window's text system finds the last two fonts it resolved without hashing them.
- gpui: Layout nodes are matched to elements by their position below the nearest ancestor with an ID, not only by request order, so elements without an ID keep their layout when an element before them appears or disappears. Frames that change nothing pay a few tenths of a percent for the bookkeeping.
- gpui: Elements that set no key context, focus handle or view and register no keyboard or action listeners, such as plain `div`s, `svg`, `img` and text, no longer add a node to the dispatch tree each frame; they share their nearest ancestor's. Custom elements keep their own node unless they override the hidden `Element::needs_dispatch_node` method to return `false`, and debug builds panic if such an element then writes to the dispatch tree.
- gpui: A mouse event calls only the mouse listeners registered for its event type, instead of calling every listener of the window twice for each to check the type.
- gpui: A hitbox is clipped to its content mask once, when it is inserted, instead of on every mouse event.
- gpui: A `div` without hover, active, focus or group styles tells whether its layout node's style changed by comparing the layout fields of its style refinement, mostly unset, instead of those of its resolved style.
- gpui: Text leaves tell their layout node that their style is the default one, which the node matches without comparing any field.
- gpui: A `div` reads its children's layout ids back from its layout node in prepaint instead of keeping a list of them, which allocated every frame for divs with more than two children.
- gpui: A `div` with more than two children takes its children vector from a per-thread pool instead of allocating one every frame. Each thread keeps up to 1024 vectors of up to 256 children.
- gpui: An element's state access is recorded once per frame instead of once in each phase that reads the state.
- gpui_platform_macos: Opening a window no longer makes AppKit build its tab bar controller until window tabbing is in use (a window with a tabbing identifier, a tab command, or restored window state), which saves about 15 ms of main-thread time before the first frame.
- gpui_platform_apple: All windows and headless renderers of a process share one Metal device, shader library and set of render pipelines, built once instead of once per window. On macOS they are built on a background queue while the application launches, which takes about 10 ms of main-thread time off the first frame.
- gpui_platform_apple: Metal instance buffers start at 64 KiB instead of 2 MiB, and are halved after 120 frames in a row that used at most a quarter of them, so a spike no longer keeps their memory for the life of the application.
- gpui_platform_apple: A sprite atlas page's texture starts at 128x128 and grows with the tiles placed in it, up to 1024x1024, instead of taking 1 MiB (monochrome) or 4 MiB (color) from its first tile. Filling a new page costs a few texture copies.
- gpui: A cached view nested in another cached view is reused when the outer view is drawn again, instead of always being drawn with it, so a notification redraws only the notified view, its ancestors and the cached views that read what was notified. A nested cached view that shows state it is never notified about, such as a global or data shared through an `Rc<RefCell<_>>` with its parent, now keeps showing it as it was when its parent is drawn again: notify its entity, or call `Window::refresh`, which still draws every view.
- gpui: Moving an active drag redraws the window reusing cached views, instead of drawing every view again on each pointer move. The window is still refreshed when a drag starts or ends and when the pointer moves onto other hitboxes, where drag-over styles change; a cached view whose drawing depends on the pointer position within one hitbox during a drag must be notified, for example from `on_drag_move`.
- gpui: Showing a tooltip draws again only the view that owns the tooltip's element, and hiding one only redraws the window, instead of refreshing the window and drawing every view again.
- gpui: An SVG shown with `img()` is kept parsed and rasterized at the size it is painted, rounded up by at most 9%, instead of being kept as a bitmap at twice its own size and scaled on the GPU. Each size it is painted at has its own atlas tile, and rasterizing happens on the foreground when it is first painted at that size rather than in the background when it loads. An SVG painted larger than its window, as when zooming into it, is rasterized with no more pixels than the window has (or at twice its own size, if that is larger) and scaled up on the GPU, so it is sharp only up to the window's size. A gallery of 30 thumbnails of 160 pixels, half of them SVGs of 480x480, goes from 220 MB to 107 MB of footprint, and its SVG thumbnails are no longer aliased.
- gpui: A still image that `img()` decoded keeps the bytes it was loaded from instead of its decoded pixels once they are in a window's atlas. If the atlas evicts it (an image larger than 64 MiB decoded, about 4096x4096, is evicted the first frame it is not painted) or another window paints it, it is decoded again on the background executor and painted once its pixels are back, a frame or more later; nothing is painted for it meanwhile. Animated GIF and WebP images keep their frames.
- gpui: Storage that a window reuses from frame to frame gives back what a spike made it grow, such as a large view shown once: the element arena's chunks, the layout tree's node storage, and each thread's pools of `div` style boxes and children vectors are cut to twice what the UI uses after 120 frames in a row that each used at most a quarter of them. The layout tree is then built again from scratch in the next frame. A window that showed 3000 table rows and then 30 goes from 110 MiB to 17 MiB of allocated memory; a UI that keeps the same size never reallocates. A frame that reuses cached views counts what those views needed when they were last drawn, and the arena and pools, which the windows share, keep room for what any window's last draw needed, so a window with cached views, or next to a small animated window, keeps the storage its next full draw needs.
- gpui: A window's frame and scene buffers (paint operations and primitives, hitboxes, listeners, element states, and the bounds and dispatch trees) give back what a spike made them grow by the same rule. A window that painted 3000 table rows for five frames and then 30 keeps 20 MiB of allocations instead of 40 MiB (13 MiB before the spike).
- gpui: A window's atlas no longer keeps the glyph and SVG tiles of every font and icon size it ever drew while the scale factor stays the same: once a window has added 32 MiB of them beyond those of what it showed when it last removed them, it removes them all at its next full refresh and rasterizes again those it still paints. A window whose visible glyphs and SVGs alone take more than 32 MiB, such as a full-window `svg()` on a large display, does not remove them again in every frame.

### Fixed

- gpui: A cached view that reads an entity during its draw without observing it, or whose deferred elements read it, is drawn again when that entity is notified, instead of showing it as it was until the view itself or a view inside it is notified. `App::is_read_without_view` now returns `true` only while a window that read the entity is being updated, since notifying it redraws its readers otherwise.
- gpui: A cached view is drawn again when the rem size changes (`Window::set_rem_size` or `Window::with_rem_size`), instead of keeping sizes resolved at the old rem size until it is notified.
- gpui: A cached view styled by the hover of a group outside it (`group_hover`, `group_active`, group drag-over styles) is drawn again whenever it is visited, instead of keeping the group hitbox of the frame it was drawn in and missing the group's hover once the group's owner had been drawn again.
- gpui: Changing the text rendering mode with `App::set_text_rendering_mode`, or the window's appearance, refreshes the windows, so cached views no longer keep glyphs rasterized in the old mode or what they drew for the old appearance until they are next notified.
- gpui: Cached views no longer replay recorded output from a frame it doesn't belong to, which could panic in `reuse_prepaint` after an ancestor of a cached view was hidden and shown again.
- gpui_platform_apple: A frame whose instances outgrew its buffer while other frames' completions shrank the shared instance buffer pool is no longer dropped with a misleading error about the 256 MiB maximum, which left the window showing a stale frame.
- gpui: A tooltip hidden while its element is in a cached view no longer shows again at once, at its old position, when the pointer comes back onto the element and any frame reuses the view: it waits for its delay again. Nor does a tooltip shown by a long press stay after scrolling or a mouse down hides it.
- gpui: Files dragged into a window, a drag coming back into its window from the platform, and a drag moving in from another window draw the drag-over styles of cached drop targets under the pointer at once, instead of only once the pointer crosses another hitbox when it entered over the same hitboxes as the previous drag.
- gpui: Window control areas (`window_control_area`: the drag, close, minimize and maximize areas of a custom title bar) inside a cached view keep working in frames that reuse the view, instead of being lost until the view is drawn again.
- gpui: Images laid out during prepaint below an `image_cache` element, such as in a cached view or a list item, are laid out with the image that cache loads, instead of with one loaded a second time through the global asset cache, which laid out an image without an explicit size at zero size until that load finished, or for good if it failed.
- gpui: A cached view below an `image_cache` element is drawn again when the element is given another image cache, instead of keeping the images the previous cache loaded until the view is notified.
- gpui: In debug builds, hovering the label of a `.debug()` div with the secondary modifier held no longer panics when the div is drawn without a view around it, as with `VisualTestContext::draw` in tests.
- gpui_platform_linux: Wayland layer-shell windows keep explicitly requested dimensions and use compositor suggestions only for dimensions requested as zero.
- gpui: `#[gpui::bench]`, `bench_group!`, and `bench_main!` reach Criterion through gpui, so a benchmark crate no longer needs its own `criterion` dependency to use them. ([#286](https://github.com/zed-industries/gpui/pull/286))
- gpui: `actions!` and the code generated by gpui's derive and attribute macros name gpui by absolute path, so a local item called `gpui` no longer breaks them. ([#286](https://github.com/zed-industries/gpui/pull/286))
- gpui_util: `debug_panic!` no longer requires the calling crate to depend on `log`. ([#286](https://github.com/zed-industries/gpui/pull/286))
- gpui_platform_linux: On X11, `window_min_size` is converted to device pixels, so a window with a scale factor above 1 can no longer be resized smaller than its minimum size. ([#302](https://github.com/zed-industries/gpui/pull/302))
- gpui_platform_windows: Windows open at their requested position instead of a few pixels off (frameless windows 4 px too high, windows with a system title bar 12 px too low at 100% scale), because the window frame is no longer assumed to be split evenly on each side. ([#318](https://github.com/zed-industries/gpui/pull/318))
- gpui_platform_windows: Fonts with no family name in the user's locale or in English are listed under their first name instead of being left out with an error. ([#327](https://github.com/zed-industries/gpui/pull/327))
- gpui: A window root with an `auto` width or height is no longer marked for layout again in every frame, which laid it out over all its children even when nothing changed.
