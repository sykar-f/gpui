//! A desktop-app-shaped GPUI workload, to predict what a framework change does to
//! real frames rather than to a synthetic tree.
//!
//! The window is laid out like a code editor's workspace: a title bar, a file tree
//! in a left dock, two split panes with tab bars, breadcrumbs and syntax-highlighted
//! editors, a chat panel with wrapped prose and code blocks in a right dock, and a
//! status bar. Docks and panes are `.cached()` views, as in Zed. Text uses the fonts
//! Zed ships and icons are Zed's SVGs loaded by path through an asset source.
//!
//! Expected failure in the standalone repository: the Zed icon fixtures are not
//! distributed here. Keep this target buildable, but do not measure iconless
//! frames. Restore it to `script/gpui-bench-compare` once fixtures are available.
//!
//! Shape targets, from Zed frames: most divs are plain layout wrappers, roughly one
//! in six is interactive, most primitives are glyphs, icons are monochrome sprites,
//! vector paths are rare, and overlays are a popover with a shadow.
//!
//! Each benchmark measures one kind of frame that dominates real use: a full
//! refresh, a cursor blink, typing with a completion menu open, scrolling an editor,
//! moving the selection in the file tree, streaming a chat reply (also into one
//! long paragraph, whose cost grows with the paragraph), hovering,
//! drag-resizing the window, and zooming the font size. The `-nested` variants of the
//! cursor blink and typing frames also cache the tab bar and the editor inside the
//! cached pane, to show what nested cached views save; `pane-replay-nested` alternates
//! a frame that replays the panes with one that draws a pane again, so the cached views
//! inside it are reused from where the replay put them. Two more measure frames that
//! present without drawing: the platform asking for the last frame again
//! (`present-only`), and a spinning icon in the status bar, which the window moves in
//! the scene it already has (`spinner`).
//! Set `GPUI_BENCH_SCENE_STATS=1` to print the scene's primitive counts.
//!
//! Text needs the platform's real text system: `--features bench-support` enables
//! CoreText (`font-kit`) on macOS and `CosmicTextSystem` on Linux automatically.
//! Setup asserts the frame is text-heavy, so a build without one fails instead of
//! measuring an empty frame.
//!
//! The randomized element tree benchmarks remain the place for adversarial shapes;
//! this one trades coverage for fidelity.

use std::{borrow::Cow, fmt, ops::Range, path::Path, sync::LazyLock, time::Duration};

use anyhow::Result;
use gpui::{
    AnyElement, AnyView, App, AppContext as _, AssetSource, BenchAppContext, Context, Entity,
    FontStyle, FontWeight, HighlightStyle, Hsla, InteractiveElement as _, IntoElement,
    ListAlignment, ListState, Modifiers, MouseMoveEvent, ParentElement as _, PlatformInput, Render,
    ScrollStrategy, SharedString, SpriteAnimationId, StatefulInteractiveElement as _,
    StyleRefinement, Styled as _, StyledText, TimedTransformation, Transformation,
    UniformListScrollHandle, Window, anchored, deferred, div, list, point,
    prelude::FluentBuilder as _, px, radians, rgb, size, svg, uniform_list,
};

const WINDOW_WIDTH: f32 = 1728.;
const WINDOW_HEIGHT: f32 = 1080.;
const UI_FONT: &str = "IBM Plex Sans";
const BUFFER_FONT: &str = "Lilex";
const BUFFER_FONT_SIZE: f32 = 15.;
const BUFFER_LINE_HEIGHT: f32 = 24.;
const LEFT_DOCK_WIDTH: f32 = 280.;
const RIGHT_DOCK_WIDTH: f32 = 420.;
const PROJECT_ROW_HEIGHT: f32 = 26.;
const FILE_LINE_COUNT: usize = 2_000;
const PROJECT_ENTRY_COUNT: usize = 600;
const CHAT_MESSAGE_COUNT: usize = 24;
/// Words in the paragraph that `agent-streaming-long` streams into: a reply that is
/// one long wall of prose, which is re-laid out whole for every token.
const LONG_PARAGRAPH_WORDS: usize = 1_000;
/// Words streamed into the long paragraph before it starts over from its first
/// `LONG_PARAGRAPH_WORDS`, so its length, and the cost of a frame, stay about the same
/// however many frames are measured.
const LONG_STREAM_WORDS: usize = 64;
const TABS_PER_PANE: usize = 7;

const ICON_NAMES: &[&str] = &[
    "file_rust",
    "file_code",
    "folder",
    "chevron_right",
    "chevron_down",
    "close",
    "git_branch",
    "magnifying_glass",
    "settings",
    "bell",
    "ai_zed",
    "sparkle",
    "warning",
    "arrow_up",
    "split",
    "ellipsis",
    "plus",
    "copy",
    "tool_terminal",
    "check",
    "terminal",
    "debug",
];

static ICONS: LazyLock<Vec<(String, Vec<u8>)>> = LazyLock::new(|| {
    let assets = Path::new(env!("CARGO_MANIFEST_DIR")).join("../../assets");
    ICON_NAMES
        .iter()
        .map(|name| {
            let path = format!("icons/{name}.svg");
            let bytes = std::fs::read(assets.join(&path)).unwrap_or_else(|error| {
                panic!("realistic_ui requires Zed's icon fixtures ({path}: {error})")
            });
            (path, bytes)
        })
        .collect()
});

struct Assets;

impl AssetSource for Assets {
    fn load(&self, path: &str) -> Result<Option<Cow<'static, [u8]>>> {
        Ok(ICONS
            .iter()
            .find(|(icon_path, _)| icon_path == path)
            .map(|(_, bytes)| Cow::Borrowed(bytes.as_slice())))
    }

    fn list(&self, path: &str) -> Result<Vec<SharedString>> {
        Ok(ICONS
            .iter()
            .filter(|(icon_path, _)| icon_path.starts_with(path))
            .map(|(icon_path, _)| SharedString::from(icon_path.as_str()))
            .collect())
    }
}

static FONTS: &[&[u8]] = &[
    include_bytes!("../../../assets/fonts/ibm-plex-sans/IBMPlexSans-Regular.ttf"),
    include_bytes!("../../../assets/fonts/ibm-plex-sans/IBMPlexSans-SemiBold.ttf"),
    include_bytes!("../../../assets/fonts/ibm-plex-sans/IBMPlexSans-Italic.ttf"),
    include_bytes!("../../../assets/fonts/lilex/Lilex-Regular.ttf"),
    include_bytes!("../../../assets/fonts/lilex/Lilex-Bold.ttf"),
    include_bytes!("../../../assets/fonts/lilex/Lilex-Italic.ttf"),
];

struct Theme;

impl Theme {
    fn background() -> Hsla {
        rgb(0x1e2227).into()
    }
    fn surface() -> Hsla {
        rgb(0x23272e).into()
    }
    fn elevated() -> Hsla {
        rgb(0x2c313a).into()
    }
    fn editor() -> Hsla {
        rgb(0x282c34).into()
    }
    fn border() -> Hsla {
        rgb(0x181a1f).into()
    }
    fn border_variant() -> Hsla {
        rgb(0x3a3f4b).into()
    }
    fn hover() -> Hsla {
        rgb(0x2f343e).into()
    }
    fn active() -> Hsla {
        rgb(0x353b45).into()
    }
    fn selected() -> Hsla {
        rgb(0x2c3a52).into()
    }
    fn text() -> Hsla {
        rgb(0xdce0e5).into()
    }
    fn text_muted() -> Hsla {
        rgb(0xa9afbc).into()
    }
    fn text_placeholder() -> Hsla {
        rgb(0x6b717d).into()
    }
    fn icon() -> Hsla {
        rgb(0xa9afbc).into()
    }
    fn accent() -> Hsla {
        rgb(0x74ade8).into()
    }
    fn cursor() -> Hsla {
        rgb(0x74ade8).into()
    }
    fn selection() -> Hsla {
        rgb(0x3e4451).into()
    }
    fn indent_guide() -> Hsla {
        rgb(0x353a44).into()
    }
    fn created() -> Hsla {
        rgb(0xa1c181).into()
    }
    fn modified() -> Hsla {
        rgb(0xd0a666).into()
    }
    fn error() -> Hsla {
        rgb(0xd07277).into()
    }
}

/// Deterministic xorshift, so every run lays out the same workspace.
struct Rng(u64);

impl Rng {
    fn next(&mut self) -> u64 {
        self.0 ^= self.0 << 13;
        self.0 ^= self.0 >> 7;
        self.0 ^= self.0 << 17;
        self.0
    }

    fn below(&mut self, bound: usize) -> usize {
        (self.next() % bound as u64) as usize
    }

    fn chance(&mut self, numerator: usize, denominator: usize) -> bool {
        self.below(denominator) < numerator
    }

    fn pick<'a, T>(&mut self, items: &'a [T]) -> &'a T {
        &items[self.below(items.len())]
    }
}

#[derive(Clone, Copy)]
enum Token {
    Keyword,
    Function,
    Type,
    String,
    Number,
    Comment,
    Punctuation,
    Variable,
    Property,
}

impl Token {
    fn style(self) -> Option<HighlightStyle> {
        let color = match self {
            Token::Keyword => 0xb477cf,
            Token::Function => 0x73ade9,
            Token::Type => 0x6eb4bf,
            Token::String => 0xa1c181,
            Token::Number => 0xbf956a,
            Token::Comment => 0x5d636f,
            Token::Punctuation => 0xacb2be,
            Token::Property => 0xd07277,
            Token::Variable => return None,
        };
        Some(HighlightStyle {
            color: Some(rgb(color).into()),
            font_style: matches!(self, Token::Comment).then_some(FontStyle::Italic),
            font_weight: matches!(self, Token::Keyword).then_some(FontWeight::SEMIBOLD),
            ..HighlightStyle::default()
        })
    }
}

const IDENTIFIERS: &[&str] = &[
    "buffer",
    "snapshot",
    "selection",
    "range",
    "cursor",
    "position",
    "row",
    "column",
    "display_map",
    "highlights",
    "theme",
    "window",
    "cx",
    "editor",
    "anchor",
    "offset",
    "text_layout",
    "workspace",
    "project",
    "entry",
];
const FUNCTIONS: &[&str] = &[
    "update",
    "read",
    "notify",
    "clip_point",
    "to_display_point",
    "layout_line",
    "spawn",
    "insert",
    "summary_for_anchor",
    "max_point",
    "clone",
    "into",
];
const TYPES: &[&str] = &[
    "Editor",
    "Window",
    "Context",
    "Point",
    "Anchor",
    "Option",
    "Vec",
    "Range",
    "SharedString",
    "DisplayPoint",
    "Task",
];
const WORDS: &[&str] = &[
    "the", "layout", "cache", "frame", "view", "render", "element", "measure", "text", "this",
    "should", "because", "when", "pane", "changes", "every", "line", "shaped", "so", "we", "only",
    "need", "to", "update", "a", "and", "of", "that", "is", "with", "state", "draw", "scene",
];

#[derive(Clone)]
struct HighlightedLine {
    text: SharedString,
    highlights: Vec<(Range<usize>, HighlightStyle)>,
    indent: usize,
}

struct LineBuilder {
    text: String,
    highlights: Vec<(Range<usize>, HighlightStyle)>,
}

impl LineBuilder {
    fn new(indent: usize) -> Self {
        Self {
            text: " ".repeat(indent * 4),
            highlights: Vec::new(),
        }
    }

    fn push(&mut self, token: Token, text: &str) {
        let start = self.text.len();
        self.text.push_str(text);
        if let Some(style) = token.style() {
            self.highlights.push((start..self.text.len(), style));
        }
    }

    fn space(&mut self) {
        self.text.push(' ');
    }

    fn finish(self, indent: usize) -> HighlightedLine {
        HighlightedLine {
            text: self.text.into(),
            highlights: self.highlights,
            indent,
        }
    }
}

fn generate_code_line(rng: &mut Rng, indent: usize) -> HighlightedLine {
    let mut line = LineBuilder::new(indent);
    match rng.below(10) {
        0 => {
            line.push(Token::Comment, "// ");
            let mut comment = String::new();
            for _ in 0..4 + rng.below(9) {
                comment.push_str(rng.pick(WORDS));
                comment.push(' ');
            }
            line.push(Token::Comment, comment.trim_end());
        }
        1 => {
            line.push(Token::Keyword, "pub");
            line.space();
            line.push(Token::Keyword, "fn");
            line.space();
            line.push(Token::Function, rng.pick(FUNCTIONS));
            line.push(Token::Punctuation, "(&");
            line.push(Token::Keyword, "self");
            line.push(Token::Punctuation, ", ");
            line.push(Token::Variable, rng.pick(IDENTIFIERS));
            line.push(Token::Punctuation, ": ");
            line.push(Token::Type, rng.pick(TYPES));
            line.push(Token::Punctuation, ") -> ");
            line.push(Token::Type, rng.pick(TYPES));
            line.push(Token::Punctuation, "<");
            line.push(Token::Type, rng.pick(TYPES));
            line.push(Token::Punctuation, "> {");
        }
        2 => line.push(Token::Punctuation, "}"),
        _ => {
            line.push(Token::Keyword, "let");
            line.space();
            line.push(Token::Variable, rng.pick(IDENTIFIERS));
            line.push(Token::Punctuation, " = ");
            for call in 0..1 + rng.below(4) {
                if call > 0 {
                    line.push(Token::Punctuation, ".");
                }
                if call == 0 && rng.chance(1, 2) {
                    line.push(Token::Keyword, "self");
                    line.push(Token::Punctuation, ".");
                    line.push(Token::Property, rng.pick(IDENTIFIERS));
                    line.push(Token::Punctuation, ".");
                }
                line.push(Token::Function, rng.pick(FUNCTIONS));
                line.push(Token::Punctuation, "(");
                match rng.below(4) {
                    0 => line.push(Token::Number, &rng.below(4096).to_string()),
                    1 => line.push(Token::String, "\"editor::Cancel\""),
                    2 => {
                        line.push(Token::Punctuation, "&");
                        line.push(Token::Variable, rng.pick(IDENTIFIERS));
                    }
                    _ => line.push(Token::Variable, rng.pick(IDENTIFIERS)),
                }
                line.push(Token::Punctuation, ")");
            }
            line.push(Token::Punctuation, ";");
        }
    }
    line.finish(indent)
}

fn generate_file(seed: u64) -> Vec<HighlightedLine> {
    let mut rng = Rng(seed);
    let mut indent: usize = 0;
    (0..FILE_LINE_COUNT)
        .map(|_| {
            let line = generate_code_line(&mut rng, indent);
            if line.text.trim_end().ends_with('{') {
                indent = (indent + 1).min(5);
            } else if line.text.trim() == "}" {
                indent = indent.saturating_sub(1);
            } else if rng.chance(1, 8) {
                indent = (indent + 1).min(5);
            } else if rng.chance(1, 6) {
                indent = indent.saturating_sub(1);
            }
            line
        })
        .collect()
}

fn icon(path: &'static str) -> gpui::Svg {
    svg()
        .path(path)
        .size(px(14.))
        .flex_none()
        .text_color(Theme::icon())
}

struct Tooltip(SharedString);

impl Render for Tooltip {
    fn render(&mut self, _window: &mut Window, _cx: &mut Context<Self>) -> impl IntoElement {
        div()
            .px_2()
            .py_1()
            .rounded(px(6.))
            .bg(Theme::elevated())
            .border_1()
            .border_color(Theme::border_variant())
            .shadow_md()
            .text_sm()
            .child(self.0.clone())
    }
}

/// How many tooltips were built, to check that the `tooltip` scenario shows them.
static TOOLTIPS_BUILT: std::sync::atomic::AtomicUsize = std::sync::atomic::AtomicUsize::new(0);

fn tooltip(label: &'static str) -> impl Fn(&mut Window, &mut App) -> AnyView + 'static {
    move |_, cx| {
        TOOLTIPS_BUILT.fetch_add(1, std::sync::atomic::Ordering::Relaxed);
        cx.new(|_| Tooltip(label.into())).into()
    }
}

/// Shaped like Zed's `IconButton`: an interactive div with hover, active, click and
/// tooltip state around one icon.
fn icon_button(
    id: impl Into<gpui::ElementId>,
    path: &'static str,
    label: &'static str,
) -> AnyElement {
    div()
        .id(id)
        .flex()
        .flex_none()
        .items_center()
        .justify_center()
        .size(px(24.))
        .rounded(px(4.))
        .cursor_pointer()
        .hover(|style| style.bg(Theme::hover()))
        .active(|style| style.bg(Theme::active()))
        .on_click(|_, _, _| {})
        .tooltip(tooltip(label))
        .child(icon(path))
        .into_any_element()
}

/// Shaped like Zed's `Button`: an optional icon followed by a label.
fn text_button(
    id: impl Into<gpui::ElementId>,
    icon_path: Option<&'static str>,
    label: impl Into<SharedString>,
) -> AnyElement {
    div()
        .id(id)
        .flex()
        .flex_none()
        .items_center()
        .gap_1()
        .h(px(24.))
        .px_1p5()
        .rounded(px(4.))
        .cursor_pointer()
        .hover(|style| style.bg(Theme::hover()))
        .active(|style| style.bg(Theme::active()))
        .on_click(|_, _, _| {})
        .when_some(icon_path, |this, path| this.child(icon(path)))
        .child(div().text_sm().child(label.into()))
        .into_any_element()
}

struct ProjectEntry {
    name: SharedString,
    depth: usize,
    is_dir: bool,
    git_status: Option<Hsla>,
    has_error: bool,
}

fn generate_project(seed: u64) -> Vec<ProjectEntry> {
    let mut rng = Rng(seed);
    let mut depth = 0;
    (0..PROJECT_ENTRY_COUNT)
        .map(|index| {
            let is_dir = index == 0 || rng.chance(1, 5);
            let name = if is_dir {
                format!("{}_{}", rng.pick(IDENTIFIERS), index % 13)
            } else {
                format!("{}_{}.rs", rng.pick(IDENTIFIERS), rng.pick(FUNCTIONS))
            };
            let entry = ProjectEntry {
                name: name.into(),
                depth,
                is_dir,
                git_status: match rng.below(12) {
                    0 => Some(Theme::created()),
                    1 | 2 => Some(Theme::modified()),
                    _ => None,
                },
                has_error: rng.chance(1, 40),
            };
            if is_dir {
                depth = (depth + 1).min(6);
            } else if rng.chance(1, 5) {
                depth = depth.saturating_sub(1 + rng.below(2));
            }
            entry
        })
        .collect()
}

struct ProjectPanel {
    entries: Vec<ProjectEntry>,
    selected: usize,
    navigations: usize,
    scroll_handle: UniformListScrollHandle,
}

impl ProjectPanel {
    fn select_next(&mut self) {
        self.selected = (self.selected + 1) % self.entries.len();
        self.navigations += 1;
        self.scroll_handle
            .scroll_to_item(self.selected, ScrollStrategy::Center);
    }

    fn render_entry(&self, index: usize) -> AnyElement {
        let entry = &self.entries[index];
        let is_selected = index == self.selected;
        div()
            .id(("project-entry", index))
            .group("project-entry")
            .flex()
            .items_center()
            .gap_1()
            .h(px(PROJECT_ROW_HEIGHT))
            .w_full()
            .pl(px(8. + entry.depth as f32 * 16.))
            .pr_2()
            .cursor_pointer()
            .border_1()
            .border_color(gpui::transparent_black())
            .hover(|style| style.bg(Theme::hover()))
            .when(is_selected, |this| {
                this.bg(Theme::selected()).border_color(Theme::accent())
            })
            .on_click(|_, _, _| {})
            .on_mouse_down(gpui::MouseButton::Right, |_, _, _| {})
            .child(if entry.is_dir {
                icon("icons/chevron_down.svg").into_any_element()
            } else {
                div().w(px(14.)).flex_none().into_any_element()
            })
            .child(icon(if entry.is_dir {
                "icons/folder.svg"
            } else {
                "icons/file_rust.svg"
            }))
            .child(
                div()
                    .flex_1()
                    .min_w_0()
                    .overflow_hidden()
                    .whitespace_nowrap()
                    .text_sm()
                    .when_some(entry.git_status, |this, color| this.text_color(color))
                    .child(entry.name.clone()),
            )
            .when(entry.has_error, |this| {
                this.child(icon("icons/warning.svg").text_color(Theme::error()))
            })
            .into_any_element()
    }
}

impl Render for ProjectPanel {
    fn render(&mut self, _window: &mut Window, cx: &mut Context<Self>) -> impl IntoElement {
        div()
            .id("project-panel")
            .flex()
            .flex_col()
            .size_full()
            .bg(Theme::surface())
            .key_context("ProjectPanel")
            .on_action(|_: &gpui::NoAction, _, _| {})
            .child(
                uniform_list(
                    "project-entries",
                    self.entries.len(),
                    cx.processor(|this, range: Range<usize>, _window, _cx| {
                        range.map(|index| this.render_entry(index)).collect()
                    }),
                )
                .size_full()
                .track_scroll(&self.scroll_handle),
            )
    }
}

struct StatusBar {
    cursor: (usize, usize),
    errors: usize,
    warnings: usize,
    /// Whether a spinner turns next to the agent button, as while an agent works.
    spinner: bool,
}

impl Render for StatusBar {
    fn render(&mut self, _window: &mut Window, _cx: &mut Context<Self>) -> impl IntoElement {
        div()
            .flex()
            .flex_none()
            .items_center()
            .justify_between()
            .h(px(30.))
            .px_1()
            .bg(Theme::surface())
            .border_t_1()
            .border_color(Theme::border())
            .text_sm()
            .text_color(Theme::text_muted())
            .child(
                div()
                    .flex()
                    .items_center()
                    .gap_1()
                    .child(icon_button(
                        "status-project",
                        "icons/folder.svg",
                        "Project Panel",
                    ))
                    .child(icon_button(
                        "status-git",
                        "icons/git_branch.svg",
                        "Git Panel",
                    ))
                    .child(icon_button(
                        "status-search",
                        "icons/magnifying_glass.svg",
                        "Search",
                    ))
                    .child(icon_button(
                        "status-terminal",
                        "icons/terminal.svg",
                        "Terminal",
                    ))
                    .child(icon_button("status-debug", "icons/debug.svg", "Debugger"))
                    .child(
                        div()
                            .id("diagnostics")
                            .flex()
                            .items_center()
                            .gap_1()
                            .px_1()
                            .rounded(px(4.))
                            .hover(|style| style.bg(Theme::hover()))
                            .on_click(|_, _, _| {})
                            .child(icon("icons/close.svg").text_color(Theme::error()))
                            .child(self.errors.to_string())
                            .child(icon("icons/warning.svg").text_color(Theme::modified()))
                            .child(self.warnings.to_string()),
                    ),
            )
            .child(
                div()
                    .flex()
                    .items_center()
                    .gap_1()
                    .child(text_button(
                        "cursor-position",
                        None,
                        format!("{}:{}", self.cursor.0 + 1, self.cursor.1 + 1),
                    ))
                    .child(text_button("language", None, "Rust"))
                    .child(text_button("line-ending", None, "LF"))
                    .when(self.spinner, |this| {
                        this.child(icon("icons/arrow_up.svg").with_timed_transformation(
                            TimedTransformation::rotation(
                                Duration::from_secs(1),
                                Transformation::rotate(radians(0.)),
                            ),
                        ))
                    })
                    .child(icon_button(
                        "status-agent",
                        "icons/ai_zed.svg",
                        "Agent Panel",
                    ))
                    .child(icon_button(
                        "status-bell",
                        "icons/bell.svg",
                        "Notifications",
                    )),
            )
    }
}

struct Editor {
    lines: Vec<HighlightedLine>,
    scroll_top: usize,
    cursor: (usize, usize),
    cursor_visible: bool,
    show_completions: bool,
    completion_query: String,
    /// The line being typed into, as it was before typing started.
    untyped_line: Option<(usize, HighlightedLine)>,
    edits: usize,
    scrolls: usize,
    font_size: f32,
    status_bar: Entity<StatusBar>,
    /// Drawn as a cached view inside its pane, which then supplies its size.
    cached: bool,
}

const COMPLETIONS: &[(&str, &str)] = &[
    ("selection", "Selection<Anchor>"),
    ("selections", "SelectionsCollection"),
    ("selected_text", "fn(&self, cx: &App) -> String"),
    ("select_all", "fn(&mut self, window: &mut Window)"),
    ("select_next", "fn(&mut self, action: &SelectNext)"),
    ("selection_head", "fn(&self) -> DisplayPoint"),
    ("set_selections", "fn(&mut self, ranges: Vec<Range>)"),
    ("scroll_position", "fn(&self) -> Point<f32>"),
];

impl Editor {
    fn new(seed: u64, status_bar: Entity<StatusBar>) -> Self {
        Self {
            lines: generate_file(seed),
            scroll_top: 120,
            cursor: (140, 16),
            cursor_visible: true,
            show_completions: false,
            completion_query: String::new(),
            untyped_line: None,
            edits: 0,
            scrolls: 0,
            font_size: BUFFER_FONT_SIZE,
            status_bar,
            cached: false,
        }
    }

    fn line_height(&self) -> f32 {
        self.font_size * (BUFFER_LINE_HEIGHT / BUFFER_FONT_SIZE)
    }

    fn visible_line_count(&self, window: &Window) -> usize {
        (window.viewport_size().height / px(self.line_height())).ceil() as usize
    }

    /// Undoes the current burst of typing and starts the next one on `row`, so
    /// repeated iterations measure the same frame instead of ever-longer lines.
    fn start_typing_burst(&mut self, row: usize) {
        if let Some((untyped_row, line)) = self.untyped_line.take() {
            self.lines[untyped_row] = line;
        }
        self.cursor = (row, 16);
        self.completion_query.clear();
    }

    fn scroll_down(&mut self, window: &Window) {
        let visible = self.visible_line_count(window);
        self.scroll_top = (self.scroll_top + 3) % (self.lines.len() - visible);
        self.scrolls += 1;
    }

    fn type_character(&mut self, character: char, cx: &mut Context<Self>) {
        let (row, column) = self.cursor;
        if self.untyped_line.is_none() {
            self.untyped_line = Some((row, self.lines[row].clone()));
        }
        self.edits += 1;
        let line = &mut self.lines[row];
        let offset = column.min(line.text.len());
        let mut text = line.text.to_string();
        text.insert(offset, character);
        line.text = text.into();
        for (range, _) in &mut line.highlights {
            if range.start >= offset {
                range.start += 1;
                range.end += 1;
            } else if range.end >= offset {
                range.end += 1;
            }
        }
        self.cursor.1 += 1;
        self.completion_query.push(character);
        if self.completion_query.len() > 6 {
            self.completion_query.clear();
        }
        self.show_completions = true;
        self.cursor_visible = true;
        let cursor = self.cursor;
        self.status_bar.update(cx, |status_bar, cx| {
            status_bar.cursor = cursor;
            cx.notify();
        });
    }

    fn render_completions(&self) -> AnyElement {
        let query_len = self.completion_query.len();
        div()
            .id("completions")
            .w(px(420.))
            .py_1()
            .rounded(px(6.))
            .bg(Theme::elevated())
            .border_1()
            .border_color(Theme::border_variant())
            .shadow_lg()
            .font_family(BUFFER_FONT)
            .text_size(px(14.))
            .on_mouse_down_out(|_, _, _| {})
            .children(
                COMPLETIONS
                    .iter()
                    .enumerate()
                    .map(|(index, (label, detail))| {
                        let matched = query_len.min(label.len());
                        div()
                            .id(("completion", index))
                            .flex()
                            .items_center()
                            .justify_between()
                            .gap_2()
                            .h(px(24.))
                            .px_2()
                            .mx_1()
                            .rounded(px(4.))
                            .cursor_pointer()
                            .hover(|style| style.bg(Theme::hover()))
                            .when(index == 0, |this| this.bg(Theme::selected()))
                            .on_click(|_, _, _| {})
                            .child(StyledText::new(*label).with_highlights([(
                                0..matched,
                                HighlightStyle {
                                    color: Some(Theme::accent()),
                                    font_weight: Some(FontWeight::BOLD),
                                    ..HighlightStyle::default()
                                },
                            )]))
                            .child(
                                div()
                                    .overflow_hidden()
                                    .whitespace_nowrap()
                                    .text_color(Theme::text_placeholder())
                                    .child(*detail),
                            )
                    }),
            )
            .into_any_element()
    }
}

impl Render for Editor {
    fn render(&mut self, window: &mut Window, _cx: &mut Context<Self>) -> impl IntoElement {
        let line_height = self.line_height();
        let visible = self.scroll_top
            ..(self.scroll_top + self.visible_line_count(window)).min(self.lines.len());
        let cursor = self.cursor;
        let selection_rows = cursor.0.saturating_sub(2)..cursor.0;
        let scroll_fraction = self.scroll_top as f32 / self.lines.len() as f32;

        div()
            .id("editor")
            .key_context("Editor")
            .relative()
            .flex()
            .flex_1()
            .min_h_0()
            .when(self.cached, |this| this.size_full())
            .overflow_hidden()
            .bg(Theme::editor())
            .font_family(BUFFER_FONT)
            .text_size(px(self.font_size))
            .line_height(px(line_height))
            .cursor(gpui::CursorStyle::IBeam)
            .on_mouse_down(gpui::MouseButton::Left, |_, _, _| {})
            .on_mouse_move(|_, _, _| {})
            .on_scroll(|_, _, _| {})
            .on_action(|_: &gpui::NoAction, _, _| {})
            .child(
                div()
                    .flex()
                    .flex_col()
                    .flex_none()
                    .w(px(64.))
                    .pr_3()
                    .text_color(Theme::text_placeholder())
                    .children(visible.clone().map(|row| {
                        div()
                            .relative()
                            .h(px(line_height))
                            .flex()
                            .justify_end()
                            .when(row == cursor.0, |this| this.text_color(Theme::text()))
                            .when(row % 17 == 3, |this| {
                                this.child(
                                    div()
                                        .absolute()
                                        .left_0()
                                        .top_0()
                                        .w(px(3.))
                                        .h_full()
                                        .bg(Theme::modified()),
                                )
                            })
                            .child((row + 1).to_string())
                    })),
            )
            .child(
                div()
                    .relative()
                    .flex()
                    .flex_col()
                    .flex_1()
                    .min_w_0()
                    .overflow_hidden()
                    .children(visible.map(|row| {
                        let line = &self.lines[row];
                        div()
                            .relative()
                            .h(px(line_height))
                            .flex_none()
                            .whitespace_nowrap()
                            .when(row == cursor.0, |this| this.bg(Theme::surface()))
                            .when(selection_rows.contains(&row), |this| {
                                this.child(
                                    div()
                                        .absolute()
                                        .top_0()
                                        .left(px(32.))
                                        .w(px(260.))
                                        .h_full()
                                        .rounded(px(2.))
                                        .bg(Theme::selection()),
                                )
                            })
                            .children((0..line.indent).map(|level| {
                                div()
                                    .absolute()
                                    .top_0()
                                    .left(px(level as f32 * 36. + 2.))
                                    .w(px(1.))
                                    .h_full()
                                    .bg(Theme::indent_guide())
                            }))
                            .child(
                                StyledText::new(line.text.clone())
                                    .with_highlights(line.highlights.iter().cloned()),
                            )
                            .when(row == cursor.0 && self.cursor_visible, |this| {
                                this.child(
                                    div()
                                        .absolute()
                                        .top_0()
                                        .left(px(cursor.1 as f32 * 9.))
                                        .w(px(2.))
                                        .h_full()
                                        .bg(Theme::cursor()),
                                )
                            })
                            .when(row == cursor.0 && self.show_completions, |this| {
                                this.child(
                                    deferred(
                                        anchored()
                                            .position(point(
                                                px(cursor.1 as f32 * 9.),
                                                px(line_height),
                                            ))
                                            .snap_to_window_with_margin(px(8.))
                                            .child(self.render_completions()),
                                    )
                                    .with_priority(1),
                                )
                            })
                    })),
            )
            .child(
                div()
                    .id("editor-scrollbar")
                    .absolute()
                    .top_0()
                    .right_0()
                    .w(px(14.))
                    .h_full()
                    .on_mouse_down(gpui::MouseButton::Left, |_, _, _| {})
                    .children((0..24).map(|marker| {
                        div()
                            .absolute()
                            .right(px(2.))
                            .top(gpui::relative(marker as f32 / 24.))
                            .w(px(4.))
                            .h(px(2.))
                            .bg(if marker % 5 == 0 {
                                Theme::error()
                            } else {
                                Theme::modified()
                            })
                    }))
                    .child(
                        div()
                            .absolute()
                            .right(px(3.))
                            .top(gpui::relative(scroll_fraction))
                            .w(px(8.))
                            .h(px(48.))
                            .rounded(px(4.))
                            .bg(Theme::border_variant()),
                    ),
            )
    }
}

struct Pane {
    index: usize,
    tabs: Vec<SharedString>,
    active_tab: usize,
    editor: Entity<Editor>,
    /// Set in the `-nested` scenarios, where the tab bar and the editor are cached
    /// views inside the cached pane.
    tab_bar: Option<Entity<TabBar>>,
    tab_options: TabOptions,
}

impl Render for Pane {
    fn render(&mut self, _window: &mut Window, _cx: &mut Context<Self>) -> impl IntoElement {
        let pane_index = self.index;
        let active_tab = self.active_tab;
        let breadcrumbs = ["crates", "editor", "src", "element.rs"];

        div()
            .id(("pane", pane_index))
            .key_context("Pane")
            .flex()
            .flex_col()
            .size_full()
            .on_action(|_: &gpui::NoAction, _, _| {})
            .child(match &self.tab_bar {
                Some(tab_bar) => cached_with(
                    tab_bar.clone(),
                    StyleRefinement::default().flex_none().w_full().h(px(32.)),
                ),
                None => render_tab_bar(pane_index, &self.tabs, active_tab, self.tab_options)
                    .into_any_element(),
            })
            .child(
                div()
                    .flex()
                    .flex_none()
                    .items_center()
                    .justify_between()
                    .h(px(32.))
                    .px_2()
                    .bg(Theme::editor())
                    .text_sm()
                    .child(
                        div()
                            .flex()
                            .items_center()
                            .gap_1()
                            .text_color(Theme::text_muted())
                            .children(breadcrumbs.iter().enumerate().flat_map(|(index, part)| {
                                [
                                    (index > 0).then(|| div().child("›").into_any_element()),
                                    Some(div().child(*part).into_any_element()),
                                ]
                                .into_iter()
                                .flatten()
                            }))
                            .child(div().child("›"))
                            .child(
                                StyledText::new("impl Element for EditorElement").with_highlights(
                                    [
                                        (0..4, Token::Keyword.style().unwrap_or_default()),
                                        (5..12, Token::Type.style().unwrap_or_default()),
                                        (17..30, Token::Type.style().unwrap_or_default()),
                                    ],
                                ),
                            ),
                    )
                    .child(
                        div()
                            .flex()
                            .items_center()
                            .gap_1()
                            .child(icon_button(
                                "inlay-hints",
                                "icons/sparkle.svg",
                                "Inlay Hints",
                            ))
                            .child(icon_button(
                                "buffer-search",
                                "icons/magnifying_glass.svg",
                                "Search",
                            ))
                            .child(icon_button(
                                "code-actions",
                                "icons/settings.svg",
                                "Code Actions",
                            )),
                    ),
            )
            .child(if self.tab_bar.is_some() {
                cached_with(
                    self.editor.clone(),
                    StyleRefinement::default().flex_1().min_h_0().w_full(),
                )
            } else {
                self.editor.clone().into_any_element()
            })
    }
}

/// Tab behaviour that only some scenarios turn on, so that the others keep their
/// element tree.
#[derive(Clone, Copy, Default)]
struct TabOptions {
    /// Tabs can be dragged, as Zed's can be dragged between panes.
    draggable: bool,
    /// Tab tooltips show without a delay, so a benchmark can show them without waiting.
    instant_tooltips: bool,
}

/// What a dragged tab looks like under the pointer.
#[derive(Clone)]
struct DraggedTab(SharedString);

impl Render for DraggedTab {
    fn render(&mut self, _window: &mut Window, _cx: &mut Context<Self>) -> impl IntoElement {
        div()
            .px_2()
            .py_1()
            .rounded(px(4.))
            .bg(Theme::elevated())
            .border_1()
            .border_color(Theme::border_variant())
            .text_sm()
            .child(self.0.clone())
    }
}

/// A pane's tab bar as its own view, cached inside the pane in the `-nested` scenarios.
struct TabBar {
    index: usize,
    tabs: Vec<SharedString>,
    active_tab: usize,
}

impl Render for TabBar {
    fn render(&mut self, _window: &mut Window, _cx: &mut Context<Self>) -> impl IntoElement {
        render_tab_bar(
            self.index,
            &self.tabs,
            self.active_tab,
            TabOptions::default(),
        )
        .size_full()
    }
}

/// A pane's tab bar, drawn by the pane itself or, in the `-nested` scenarios, by a
/// cached `TabBar` view inside it.
fn render_tab_bar(
    pane_index: usize,
    tabs: &[SharedString],
    active_tab: usize,
    options: TabOptions,
) -> gpui::Div {
    div()
        .flex()
        .flex_none()
        .h(px(32.))
        .bg(Theme::surface())
        .border_b_1()
        .border_color(Theme::border())
        .child(
            div()
                .id(("tabs", pane_index))
                .flex()
                .flex_1()
                .min_w_0()
                .overflow_x_scroll()
                .children(tabs.iter().enumerate().map(|(index, label)| {
                    let is_active = index == active_tab;
                    div()
                        .id(("tab", index))
                        .group("tab")
                        .flex()
                        .flex_none()
                        .items_center()
                        .gap_1()
                        .h_full()
                        .px_2()
                        .border_r_1()
                        .border_color(Theme::border())
                        .cursor_pointer()
                        .text_sm()
                        .text_color(if is_active {
                            Theme::text()
                        } else {
                            Theme::text_muted()
                        })
                        .when(is_active, |this| this.bg(Theme::editor()))
                        .hover(|style| style.bg(Theme::hover()))
                        .on_click(|_, _, _| {})
                        .on_mouse_down(gpui::MouseButton::Middle, |_, _, _| {})
                        .tooltip(tooltip("crates/editor/src/element.rs"))
                        .when(options.instant_tooltips, |this| {
                            this.tooltip_show_delay(Duration::ZERO)
                        })
                        .when(options.draggable, |this| {
                            this.on_drag(DraggedTab(label.clone()), |tab, _, _, cx| {
                                cx.new(|_| tab.clone())
                            })
                        })
                        .child(icon(if index % 3 == 0 {
                            "icons/file_code.svg"
                        } else {
                            "icons/file_rust.svg"
                        }))
                        .child(label.clone())
                        .child(
                            div()
                                .id("close")
                                .flex()
                                .items_center()
                                .justify_center()
                                .size(px(16.))
                                .rounded(px(4.))
                                .hover(|style| style.bg(Theme::active()))
                                .on_click(|_, _, _| {})
                                .child(icon("icons/close.svg").size(px(12.))),
                        )
                })),
        )
        .child(
            div()
                .flex()
                .flex_none()
                .items_center()
                .gap_1()
                .px_1()
                .border_l_1()
                .border_color(Theme::border())
                .child(icon_button("new-tab", "icons/plus.svg", "New File"))
                .child(icon_button("split", "icons/split.svg", "Split Pane"))
                .child(icon_button("pane-menu", "icons/ellipsis.svg", "More")),
        )
}

struct ChatMessage {
    is_user: bool,
    paragraphs: Vec<SharedString>,
    code: Option<Vec<HighlightedLine>>,
    tool_call: Option<SharedString>,
}

fn generate_paragraph(rng: &mut Rng, word_count: usize) -> String {
    let mut text = String::new();
    for index in 0..word_count {
        if index > 0 {
            text.push(' ');
        }
        text.push_str(rng.pick(WORDS));
        if rng.chance(1, 12) {
            text.push(',');
        }
    }
    text.push('.');
    text
}

fn generate_chat(seed: u64) -> Vec<ChatMessage> {
    let mut rng = Rng(seed);
    (0..CHAT_MESSAGE_COUNT)
        .map(|index| {
            let is_user = index % 2 == 0;
            ChatMessage {
                is_user,
                paragraphs: (0..if is_user { 1 } else { 1 + rng.below(3) })
                    .map(|_| {
                        let word_count = 12 + rng.below(50);
                        generate_paragraph(&mut rng, word_count).into()
                    })
                    .collect(),
                code: (!is_user && rng.chance(1, 2)).then(|| {
                    (0..4 + rng.below(8))
                        .map(|line| generate_code_line(&mut rng, line % 3))
                        .collect()
                }),
                tool_call: (!is_user && rng.chance(1, 2)).then(|| {
                    format!(
                        "Read crates/{}/src/{}.rs",
                        rng.pick(IDENTIFIERS),
                        rng.pick(FUNCTIONS)
                    )
                    .into()
                }),
            }
        })
        .collect()
}

fn render_chat_message(index: usize, message: &ChatMessage) -> AnyElement {
    div()
        .id(("message", index))
        .flex()
        .flex_col()
        .gap_2()
        .px_3()
        .py_2()
        .child(
            div()
                .flex()
                .flex_col()
                .gap_2()
                .when(message.is_user, |this| {
                    this.p_2()
                        .rounded(px(6.))
                        .bg(Theme::elevated())
                        .border_1()
                        .border_color(Theme::border_variant())
                })
                .children(
                    message
                        .paragraphs
                        .iter()
                        .map(|paragraph| div().text_sm().child(paragraph.clone())),
                ),
        )
        .when_some(message.tool_call.as_ref(), |this, label| {
            this.child(
                div()
                    .id("tool-call")
                    .flex()
                    .items_center()
                    .justify_between()
                    .h(px(30.))
                    .px_2()
                    .rounded(px(6.))
                    .border_1()
                    .border_color(Theme::border_variant())
                    .cursor_pointer()
                    .hover(|style| style.bg(Theme::hover()))
                    .on_click(|_, _, _| {})
                    .child(
                        div()
                            .flex()
                            .items_center()
                            .gap_1p5()
                            .text_sm()
                            .text_color(Theme::text_muted())
                            .child(icon("icons/tool_terminal.svg"))
                            .child(label.clone()),
                    )
                    .child(
                        div()
                            .flex()
                            .items_center()
                            .gap_1()
                            .child(icon("icons/check.svg").text_color(Theme::created()))
                            .child(icon("icons/chevron_right.svg")),
                    ),
            )
        })
        .when_some(message.code.as_ref(), |this, code| {
            this.child(
                div()
                    .flex()
                    .flex_col()
                    .rounded(px(6.))
                    .border_1()
                    .border_color(Theme::border_variant())
                    .bg(Theme::editor())
                    .overflow_hidden()
                    .child(
                        div()
                            .flex()
                            .items_center()
                            .justify_between()
                            .h(px(28.))
                            .px_2()
                            .bg(Theme::surface())
                            .border_b_1()
                            .border_color(Theme::border_variant())
                            .text_xs()
                            .text_color(Theme::text_muted())
                            .child("rust")
                            .child(icon_button("copy-code", "icons/copy.svg", "Copy Code")),
                    )
                    .child(
                        div()
                            .flex()
                            .flex_col()
                            .p_2()
                            .font_family(BUFFER_FONT)
                            .text_size(px(13.))
                            .line_height(px(20.))
                            .whitespace_nowrap()
                            .overflow_hidden()
                            .children(code.iter().map(|line| {
                                StyledText::new(line.text.clone())
                                    .with_highlights(line.highlights.iter().cloned())
                            })),
                    ),
            )
        })
        .into_any_element()
}

struct AgentPanel {
    messages: std::rc::Rc<std::cell::RefCell<Vec<ChatMessage>>>,
    list_state: ListState,
    streamed_words: usize,
    /// The long paragraph streaming starts over from, in `agent-streaming-long`.
    long_paragraph: Option<SharedString>,
}

impl AgentPanel {
    fn new(seed: u64) -> Self {
        let messages = generate_chat(seed);
        let list_state = ListState::new(messages.len(), ListAlignment::Bottom, px(512.));
        Self {
            messages: std::rc::Rc::new(std::cell::RefCell::new(messages)),
            list_state,
            streamed_words: 0,
            long_paragraph: None,
        }
    }

    /// Replaces the paragraph streamed into with a long one.
    fn start_long_paragraph(&mut self) {
        let paragraph: SharedString =
            generate_paragraph(&mut Rng(0x5851_f42d), LONG_PARAGRAPH_WORDS).into();
        let mut messages = self.messages.borrow_mut();
        let last = messages.len() - 1;
        messages[last].paragraphs.push(paragraph.clone());
        self.long_paragraph = Some(paragraph);
        self.list_state.splice(last..last + 1, 1);
    }

    fn stream_word(&mut self) {
        let mut messages = self.messages.borrow_mut();
        let last = messages.len() - 1;
        let Some(paragraph) = messages[last].paragraphs.last_mut() else {
            return;
        };
        if let Some(long_paragraph) = &self.long_paragraph
            && self.streamed_words.is_multiple_of(LONG_STREAM_WORDS)
        {
            *paragraph = long_paragraph.clone();
        }
        let word = WORDS[self.streamed_words % WORDS.len()];
        *paragraph = format!("{paragraph} {word}").into();
        self.streamed_words += 1;
        self.list_state.splice(last..last + 1, 1);
    }
}

impl Render for AgentPanel {
    fn render(&mut self, _window: &mut Window, _cx: &mut Context<Self>) -> impl IntoElement {
        let messages = self.messages.clone();
        div()
            .id("agent-panel")
            .key_context("AgentPanel")
            .flex()
            .flex_col()
            .size_full()
            .bg(Theme::surface())
            .on_action(|_: &gpui::NoAction, _, _| {})
            .child(
                div()
                    .flex()
                    .flex_none()
                    .items_center()
                    .justify_between()
                    .h(px(40.))
                    .px_2()
                    .border_b_1()
                    .border_color(Theme::border())
                    .child(div().text_sm().child("Refactor layout cache invalidation"))
                    .child(
                        div()
                            .flex()
                            .items_center()
                            .gap_1()
                            .child(icon_button("new-thread", "icons/plus.svg", "New Thread"))
                            .child(icon_button("history", "icons/ellipsis.svg", "History"))
                            .child(icon_button(
                                "agent-settings",
                                "icons/settings.svg",
                                "Settings",
                            )),
                    ),
            )
            .child(
                list(self.list_state.clone(), move |index, _window, _cx| {
                    render_chat_message(index, &messages.borrow()[index])
                })
                .flex_1()
                .min_h_0(),
            )
            .child(
                div()
                    .flex()
                    .flex_col()
                    .flex_none()
                    .gap_2()
                    .m_2()
                    .p_2()
                    .rounded(px(6.))
                    .border_1()
                    .border_color(Theme::border_variant())
                    .bg(Theme::editor())
                    .child(
                        div()
                            .h(px(48.))
                            .text_sm()
                            .text_color(Theme::text_placeholder())
                            .child("Message the agent — @ to include context"),
                    )
                    .child(
                        div()
                            .flex()
                            .items_center()
                            .justify_between()
                            .child(text_button(
                                "model",
                                Some("icons/ai_zed.svg"),
                                "Claude Opus",
                            ))
                            .child(icon_button("send", "icons/arrow_up.svg", "Send")),
                    ),
            )
    }
}

struct Workspace {
    project_panel: Entity<ProjectPanel>,
    panes: Vec<Entity<Pane>>,
    agent_panel: Entity<AgentPanel>,
    status_bar: Entity<StatusBar>,
    ui_font_size: f32,
    zooms: usize,
    renders: usize,
}

impl Workspace {
    fn new(cx: &mut Context<Self>) -> Self {
        let status_bar = cx.new(|_| StatusBar {
            cursor: (140, 16),
            errors: 3,
            warnings: 12,
            spinner: false,
        });
        let panes = (0..2)
            .map(|index| {
                let editor =
                    cx.new(|_| Editor::new(0x9e37_79b9 + index as u64, status_bar.clone()));
                cx.new(|_| Pane {
                    index,
                    tabs: (0..TABS_PER_PANE)
                        .map(|tab| {
                            SharedString::from(format!(
                                "{}.rs",
                                IDENTIFIERS[(tab * 7 + index * 3) % IDENTIFIERS.len()]
                            ))
                        })
                        .collect(),
                    active_tab: 2,
                    editor,
                    tab_bar: None,
                    tab_options: TabOptions::default(),
                })
            })
            .collect();
        Self {
            project_panel: cx.new(|_| ProjectPanel {
                entries: generate_project(0x51ed_270b),
                selected: 40,
                navigations: 0,
                scroll_handle: UniformListScrollHandle::new(),
            }),
            panes,
            agent_panel: cx.new(|_| AgentPanel::new(0x2545_f491)),
            status_bar,
            ui_font_size: 15.,
            zooms: 0,
            renders: 0,
        }
    }

    fn editor(&self, cx: &App) -> Entity<Editor> {
        self.panes[0].read(cx).editor.clone()
    }

    fn set_tab_options(&mut self, options: TabOptions, cx: &mut Context<Self>) {
        for pane in &self.panes {
            pane.update(cx, |pane, cx| {
                pane.tab_options = options;
                cx.notify();
            });
        }
    }

    /// Makes each pane's tab bar and editor cached views inside the cached pane, as
    /// an application that caches at finer grain than its panes would.
    fn nest_cached_views(&mut self, cx: &mut Context<Self>) {
        for pane in &self.panes {
            pane.update(cx, |pane, cx| {
                pane.tab_bar = Some(cx.new(|_| TabBar {
                    index: pane.index,
                    tabs: pane.tabs.clone(),
                    active_tab: pane.active_tab,
                }));
                pane.editor.update(cx, |editor, _| editor.cached = true);
            });
        }
        cx.notify();
    }

    fn set_font_size(&mut self, font_size: f32, window: &mut Window, cx: &mut Context<Self>) {
        self.ui_font_size = font_size;
        self.zooms += 1;
        for pane in &self.panes {
            let editor = pane.read(cx).editor.clone();
            editor.update(cx, |editor, cx| {
                editor.font_size = font_size;
                cx.notify();
            });
        }
        window.refresh();
        cx.notify();
    }
}

fn cached(view: impl Into<AnyView>) -> AnyElement {
    cached_with(
        view,
        StyleRefinement::default().flex().flex_col().size_full(),
    )
}

fn cached_with(view: impl Into<AnyView>, style: StyleRefinement) -> AnyElement {
    view.into().cached(style).into_any_element()
}

impl Render for Workspace {
    fn render(&mut self, window: &mut Window, _cx: &mut Context<Self>) -> impl IntoElement {
        self.renders += 1;
        let right_dock_width = ((f32::from(window.viewport_size().width) - WINDOW_WIDTH) * 0.25
            + RIGHT_DOCK_WIDTH)
            .clamp(280., RIGHT_DOCK_WIDTH);
        div()
            .id("workspace")
            .key_context("Workspace")
            .flex()
            .flex_col()
            .size_full()
            .bg(Theme::background())
            .font_family(UI_FONT)
            .text_size(px(self.ui_font_size))
            .text_color(Theme::text())
            .on_action(|_: &gpui::NoAction, _, _| {})
            .on_mouse_move(|_, _, _| {})
            .child(
                div()
                    .id("title-bar")
                    .flex()
                    .flex_none()
                    .items_center()
                    .justify_between()
                    .h(px(34.))
                    .pl(px(80.))
                    .pr_2()
                    .bg(Theme::surface())
                    .border_b_1()
                    .border_color(Theme::border())
                    .on_click(|_, _, _| {})
                    .child(
                        div()
                            .flex()
                            .items_center()
                            .gap_1()
                            .child(text_button("project-name", None, "zed"))
                            .child(text_button(
                                "branch",
                                Some("icons/git_branch.svg"),
                                "gpui-realistic-ui-bench",
                            )),
                    )
                    .child(
                        div()
                            .flex()
                            .items_center()
                            .gap_1()
                            .child(icon_button(
                                "title-search",
                                "icons/magnifying_glass.svg",
                                "Search",
                            ))
                            .child(icon_button(
                                "title-sparkle",
                                "icons/sparkle.svg",
                                "Edit Predictions",
                            ))
                            .child(icon_button(
                                "title-settings",
                                "icons/settings.svg",
                                "Settings",
                            ))
                            .child(
                                div()
                                    .flex()
                                    .items_center()
                                    .justify_center()
                                    .size(px(22.))
                                    .rounded_full()
                                    .bg(Theme::accent())
                                    .text_xs()
                                    .text_color(Theme::background())
                                    .child("AE"),
                            ),
                    ),
            )
            .child(
                div()
                    .flex()
                    .flex_1()
                    .min_h_0()
                    .child(
                        div()
                            .flex_none()
                            .w(px(LEFT_DOCK_WIDTH))
                            .h_full()
                            .border_r_1()
                            .border_color(Theme::border())
                            .child(cached(self.project_panel.clone())),
                    )
                    .child(div().flex().flex_1().min_w_0().h_full().children(
                        self.panes.iter().enumerate().map(|(index, pane)| {
                            div()
                                .flex_1()
                                .min_w_0()
                                .h_full()
                                .when(index > 0, |this| {
                                    this.border_l_1().border_color(Theme::border())
                                })
                                .child(cached(pane.clone()))
                        }),
                    ))
                    .child(
                        div()
                            .flex_none()
                            .w(px(right_dock_width))
                            .h_full()
                            .border_l_1()
                            .border_color(Theme::border())
                            .child(cached(self.agent_panel.clone())),
                    ),
            )
            .child(self.status_bar.clone())
    }
}

#[derive(Clone, Copy)]
enum Scenario {
    FullRefresh,
    CursorBlink,
    Typing,
    /// `CursorBlink` with the tab bar and the editor cached inside the cached pane.
    CursorBlinkNested,
    /// `Typing` with the tab bar and the editor cached inside the cached pane.
    TypingNested,
    /// With the tab bar and the editor cached inside the cached panes, a frame that
    /// draws the workspace again and replays the panes, then one that draws the first
    /// pane again, which reuses its clean tab bar and editor from where the replay put
    /// them.
    PaneReplayNested,
    EditorScroll,
    ProjectPanelNavigation,
    AgentStreaming,
    AgentStreamingLong,
    Hover,
    /// Dragging a tab across the panes.
    TabDrag,
    /// Moving onto a tab, which shows its tooltip, and off it, which hides it.
    Tooltip,
    WindowResize,
    FontZoom,
    PresentOnly,
    Spinner,
}

impl fmt::Display for Scenario {
    fn fmt(&self, formatter: &mut fmt::Formatter<'_>) -> fmt::Result {
        formatter.write_str(match self {
            Scenario::FullRefresh => "full-refresh",
            Scenario::CursorBlink => "cursor-blink",
            Scenario::Typing => "typing",
            Scenario::CursorBlinkNested => "cursor-blink-nested",
            Scenario::TypingNested => "typing-nested",
            Scenario::PaneReplayNested => "pane-replay-nested",
            Scenario::EditorScroll => "editor-scroll",
            Scenario::ProjectPanelNavigation => "project-panel-navigation",
            Scenario::AgentStreaming => "agent-streaming",
            Scenario::AgentStreamingLong => "agent-streaming-long",
            Scenario::Hover => "hover",
            Scenario::TabDrag => "tab-drag",
            Scenario::Tooltip => "tooltip",
            Scenario::WindowResize => "window-resize",
            Scenario::FontZoom => "font-zoom",
            Scenario::PresentOnly => "present-only",
            Scenario::Spinner => "spinner",
        })
    }
}

fn scenarios() -> Vec<Scenario> {
    vec![
        Scenario::FullRefresh,
        Scenario::CursorBlink,
        Scenario::Typing,
        Scenario::CursorBlinkNested,
        Scenario::TypingNested,
        Scenario::PaneReplayNested,
        Scenario::EditorScroll,
        Scenario::ProjectPanelNavigation,
        Scenario::AgentStreaming,
        Scenario::AgentStreamingLong,
        Scenario::Hover,
        Scenario::TabDrag,
        Scenario::Tooltip,
        Scenario::WindowResize,
        Scenario::FontZoom,
        Scenario::PresentOnly,
        Scenario::Spinner,
    ]
}

fn resize_viewport(step: usize) -> gpui::Size<gpui::Pixels> {
    let phase = step % 32;
    let delta = if phase < 16 { phase } else { 32 - phase } as f32;
    size(
        px(WINDOW_WIDTH - delta * 24.),
        px(WINDOW_HEIGHT - delta * 12.),
    )
}

fn zoom_font_size(step: usize) -> f32 {
    let phase = step % 18;
    let delta = if phase < 9 { phase } else { 18 - phase } as f32;
    11. + delta
}

/// Mouse positions that sweep over project panel rows and tabs, as a pointer
/// crossing the window does.
fn hover_position(step: usize) -> gpui::Point<gpui::Pixels> {
    let row = step % 24;
    if step % 48 < 24 {
        point(px(120.), px(34. + PROJECT_ROW_HEIGHT * (row as f32 + 0.5)))
    } else {
        point(px(LEFT_DOCK_WIDTH + 60. + row as f32 * 40.), px(50.))
    }
}

/// Where the pointer is on each step of `tab-drag`: a sweep over the panes.
fn drag_position(step: usize) -> gpui::Point<gpui::Pixels> {
    let phase = step % 48;
    let delta = if phase < 24 { phase } else { 48 - phase } as f32;
    point(
        px(LEFT_DOCK_WIDTH + 40. + delta * 40.),
        px(120. + delta * 30.),
    )
}

/// Where the pointer is on each step of `tooltip`: on a tab on odd steps, over the
/// editor, where nothing has a tooltip, on even ones.
fn tooltip_position(step: usize) -> gpui::Point<gpui::Pixels> {
    if step % 2 == 1 {
        point(
            px(LEFT_DOCK_WIDTH + 60. + (step / 2 % 8) as f32 * 40.),
            px(50.),
        )
    } else {
        point(px(LEFT_DOCK_WIDTH + 300.), px(500.))
    }
}

fn mouse_move(
    position: gpui::Point<gpui::Pixels>,
    pressed_button: Option<gpui::MouseButton>,
) -> PlatformInput {
    PlatformInput::MouseMove(MouseMoveEvent {
        position,
        pressed_button,
        modifiers: Modifiers::default(),
    })
}

/// With `GPUI_BENCH_SCENE_DIGEST=N`, prints one hash of everything the first `N` frames of
/// a benchmark sent to the renderer, so that two revisions can be checked to draw the same
/// thing in every frame, not only to draw it faster. Call it first in each step, with the
/// step's number from 1: it hashes the frame the previous step left.
fn digest_scene(benchmark: impl fmt::Display, step: usize, window: &Window) {
    use std::{
        cell::{Cell, RefCell},
        hash::Hasher as _,
    };
    thread_local! {
        static LIMIT: usize = std::env::var("GPUI_BENCH_SCENE_DIGEST")
            .ok()
            .and_then(|limit| limit.parse().ok())
            .unwrap_or(0);
        static DIGEST: Cell<u64> = const { Cell::new(0) };
        static PRINTED: RefCell<Vec<String>> = const { RefCell::new(Vec::new()) };
    }
    let limit = LIMIT.with(|limit| *limit);
    if step > limit {
        return;
    }
    let scene = window.rendered_scene();
    let mut hasher = std::hash::DefaultHasher::new();
    // Every call of a benchmark's routine starts over from a fresh window.
    hasher.write_u64(if step == 1 { 0 } else { DIGEST.get() });
    let mut write = |primitive: String| hasher.write(primitive.as_bytes());
    for shadow in &scene.shadows {
        write(format!("{shadow:?}"));
    }
    for quad in &scene.quads {
        write(format!("{quad:?}"));
    }
    for path in &scene.paths {
        write(format!("{path:?}"));
    }
    for underline in &scene.underlines {
        write(format!("{underline:?}"));
    }
    for sprite in &scene.monochrome_sprites {
        write(format!("{sprite:?}"));
    }
    for sprite in &scene.subpixel_sprites {
        write(format!("{sprite:?}"));
    }
    for sprite in &scene.polychrome_sprites {
        write(format!("{sprite:?}"));
    }
    DIGEST.set(hasher.finish());
    if step == limit {
        let benchmark = benchmark.to_string();
        PRINTED.with_borrow_mut(|printed| {
            if !printed.contains(&benchmark) {
                eprintln!(
                    "scene digest {benchmark}: {:016x} over {limit} frames",
                    DIGEST.get()
                );
                printed.push(benchmark);
            }
        });
    }
}

#[gpui::bench(inputs = scenarios(), input_name = "frame", group = "RealisticUi", fps = 120)]
fn workspace(scenario: &Scenario, cx: &mut BenchAppContext) {
    LazyLock::force(&ICONS);
    assert!(
        !cfg!(debug_assertions),
        "run this benchmark with cargo bench"
    );
    let scenario = *scenario;

    cx.set_asset_source(Assets);
    cx.update(|cx| {
        cx.text_system()
            .add_fonts(FONTS.iter().map(|font| Cow::Borrowed(*font)).collect())
    })
    .expect("failed to load benchmark fonts");

    let mut window = cx.add_empty_window();
    window.simulate_resize(size(px(WINDOW_WIDTH), px(WINDOW_HEIGHT)));
    let workspace = window.update(|window, cx| window.replace_root(cx, |_, cx| Workspace::new(cx)));
    if matches!(
        scenario,
        Scenario::CursorBlinkNested | Scenario::TypingNested | Scenario::PaneReplayNested
    ) {
        window.update(|_, cx| workspace.update(cx, Workspace::nest_cached_views));
    }
    cx.run_until_idle();
    window.update(|window, _| window.refresh());
    cx.run_until_idle();

    let (editor, project_panel, agent_panel) = window.update(|_, cx| {
        let workspace = workspace.read(cx);
        (
            workspace.editor(cx),
            workspace.project_panel.clone(),
            workspace.agent_panel.clone(),
        )
    });
    if matches!(scenario, Scenario::Typing | Scenario::TypingNested) {
        window.update(|_, cx| {
            editor.update(cx, |editor, cx| {
                editor.show_completions = true;
                cx.notify();
            })
        });
        cx.run_until_idle();
    }
    if let Scenario::TabDrag | Scenario::Tooltip = scenario {
        let options = TabOptions {
            draggable: matches!(scenario, Scenario::TabDrag),
            instant_tooltips: matches!(scenario, Scenario::Tooltip),
        };
        window.update(|_, cx| {
            workspace.update(cx, |workspace, cx| workspace.set_tab_options(options, cx))
        });
        cx.run_until_idle();
    }
    if matches!(scenario, Scenario::TabDrag) {
        // Press on the second tab of the first pane and move past the drag threshold.
        let tab = point(px(LEFT_DOCK_WIDTH + 100.), px(50.));
        window.update(|window, cx| {
            window.dispatch_event(mouse_move(tab, None), cx);
            window.dispatch_event(
                PlatformInput::MouseDown(gpui::MouseDownEvent {
                    button: gpui::MouseButton::Left,
                    position: tab,
                    modifiers: Modifiers::default(),
                    click_count: 1,
                    first_mouse: false,
                }),
                cx,
            );
            window.dispatch_event(
                mouse_move(drag_position(0), Some(gpui::MouseButton::Left)),
                cx,
            );
        });
        cx.run_until_idle();
        assert!(
            window.update(|_, cx| cx.has_active_drag()),
            "pressing on a tab and moving should drag it"
        );
    }
    if matches!(scenario, Scenario::AgentStreamingLong) {
        window.update(|_, cx| {
            agent_panel.update(cx, |agent_panel, cx| {
                agent_panel.start_long_paragraph();
                cx.notify();
            })
        });
        cx.run_until_idle();
    }
    if matches!(scenario, Scenario::Spinner) {
        window.update(|_, cx| {
            let status_bar = workspace.read(cx).status_bar.clone();
            status_bar.update(cx, |status_bar, cx| {
                status_bar.spinner = true;
                cx.notify();
            })
        });
        cx.run_until_idle();
    }

    let (glyphs, quads, shadows, paths, viewport) = window.update(|window, _| {
        let scene = window.rendered_scene();
        (
            scene.monochrome_sprites.len() + scene.subpixel_sprites.len(),
            scene.quads.len(),
            scene.shadows.len(),
            scene.paths.len(),
            window.viewport_size(),
        )
    });
    // Setup checks: a missing font, asset or layout would otherwise silently
    // measure a much smaller frame than the one this benchmark describes.
    assert_eq!(viewport, size(px(WINDOW_WIDTH), px(WINDOW_HEIGHT)));
    assert!(
        glyphs > 4_000,
        "expected a text-heavy frame, got {glyphs} sprites"
    );
    assert!(quads > 150, "expected a decorated frame, got {quads} quads");
    assert!(paths < 10, "vector paths should be rare, got {paths}");
    if matches!(scenario, Scenario::Typing | Scenario::TypingNested) {
        assert!(shadows > 0, "the completion menu should cast a shadow");
    }
    if std::env::var("GPUI_BENCH_SCENE_STATS").as_deref() == Ok("1") {
        eprintln!(
            "scene stats realistic-ui/{scenario}: sprites={glyphs} quads={quads} shadows={shadows} paths={paths}"
        );
    }

    let renders_before = window.update(|_, cx| workspace.read(cx).renders);
    let mut step = 0usize;
    match scenario {
        Scenario::FullRefresh => cx.bench_renderer(workspace.clone(), |_, window, cx| {
            step += 1;
            digest_scene(scenario, step, window);
            window.refresh();
            cx.notify();
        }),
        Scenario::CursorBlink | Scenario::CursorBlinkNested => {
            cx.bench_renderer(editor.clone(), |editor, window, cx| {
                step += 1;
                digest_scene(scenario, step, window);
                editor.cursor_visible = !editor.cursor_visible;
                cx.notify();
            })
        }
        Scenario::Typing | Scenario::TypingNested => {
            cx.bench_renderer(editor.clone(), |editor, window, cx| {
                step += 1;
                digest_scene(scenario, step, window);
                if step.is_multiple_of(32) {
                    editor.start_typing_burst(140 + (step / 32) % 8);
                }
                editor.type_character(char::from(b'a' + (step % 26) as u8), cx);
                cx.notify();
            })
        }
        Scenario::PaneReplayNested => {
            cx.bench_renderer(workspace.clone(), |workspace, window, cx| {
                step += 1;
                digest_scene(scenario, step, window);
                if step.is_multiple_of(2) {
                    workspace.panes[0].update(cx, |_, cx| cx.notify());
                } else {
                    cx.notify();
                }
            })
        }
        Scenario::EditorScroll => cx.bench_renderer(editor.clone(), |editor, window, cx| {
            step += 1;
            digest_scene(scenario, step, window);
            editor.scroll_down(window);
            cx.notify();
        }),
        Scenario::ProjectPanelNavigation => {
            cx.bench_renderer(project_panel.clone(), |project_panel, window, cx| {
                step += 1;
                digest_scene(scenario, step, window);
                project_panel.select_next();
                cx.notify();
            })
        }
        Scenario::AgentStreaming | Scenario::AgentStreamingLong => {
            cx.bench_renderer(agent_panel.clone(), |agent_panel, window, cx| {
                step += 1;
                digest_scene(scenario, step, window);
                agent_panel.stream_word();
                cx.notify();
            })
        }
        Scenario::Hover => cx.bench_renderer(workspace.clone(), |_, window, cx| {
            step += 1;
            digest_scene(scenario, step, window);
            window.dispatch_event(
                PlatformInput::MouseMove(MouseMoveEvent {
                    position: hover_position(step),
                    pressed_button: None,
                    modifiers: Modifiers::default(),
                }),
                cx,
            );
        }),
        Scenario::TabDrag => cx.bench_renderer(workspace.clone(), |_, window, cx| {
            step += 1;
            digest_scene(scenario, step, window);
            window.dispatch_event(
                mouse_move(drag_position(step), Some(gpui::MouseButton::Left)),
                cx,
            );
        }),
        Scenario::Tooltip => cx.bench_renderer(workspace.clone(), |_, window, cx| {
            step += 1;
            digest_scene(scenario, step, window);
            window.dispatch_event(mouse_move(tooltip_position(step), None), cx);
        }),
        Scenario::WindowResize => window.bench_window(|window| {
            step += 1;
            window.update(|window, _| digest_scene(scenario, step, window));
            window.simulate_resize(resize_viewport(step));
        }),
        Scenario::FontZoom => cx.bench_renderer(workspace.clone(), |workspace, window, cx| {
            step += 1;
            digest_scene(scenario, step, window);
            workspace.set_font_size(zoom_font_size(step), window, cx);
        }),
        Scenario::PresentOnly => window.bench_window(|window| {
            step += 1;
            window.update(|window, _| digest_scene(scenario, step, window));
            window.simulate_presentation_request();
        }),
        // Each present schedules the next frame while the spinner turns, so the
        // frame delivered after every step presents the spinner's next pose.
        Scenario::Spinner => window.bench_window(|window| {
            step += 1;
            window.update(|window, _| digest_scene(scenario, step, window));
        }),
    }

    // Every measured iteration must have done its scenario's work exactly once.
    assert!(step > 0, "no iterations were measured");
    window.update(|window, cx| {
        let completed = match scenario {
            Scenario::Typing | Scenario::TypingNested => editor.read(cx).edits,
            Scenario::EditorScroll => editor.read(cx).scrolls,
            Scenario::ProjectPanelNavigation => project_panel.read(cx).navigations,
            Scenario::AgentStreaming | Scenario::AgentStreamingLong => {
                agent_panel.read(cx).streamed_words
            }
            Scenario::FontZoom => workspace.read(cx).zooms,
            Scenario::WindowResize => {
                assert_eq!(window.viewport_size(), resize_viewport(step));
                step
            }
            Scenario::TabDrag => {
                assert!(cx.has_active_drag(), "the tab drag ended early");
                step
            }
            Scenario::Tooltip => {
                // Each visit to a tab shows its tooltip, on the next frame.
                let built = TOOLTIPS_BUILT.load(std::sync::atomic::Ordering::Relaxed);
                assert!(
                    built >= step / 2,
                    "{built} tooltips shown for {} visits to a tab",
                    step / 2
                );
                step
            }
            Scenario::FullRefresh
            | Scenario::CursorBlink
            | Scenario::CursorBlinkNested
            | Scenario::PaneReplayNested
            | Scenario::Hover => step,
            Scenario::PresentOnly | Scenario::Spinner => {
                // These frames must present the scene they have, not draw a new one.
                let renders = workspace.read(cx).renders;
                assert_eq!(renders, renders_before, "{scenario} drew a frame");
                assert_eq!(
                    window
                        .rendered_scene()
                        .monochrome_sprites
                        .iter()
                        .any(|sprite| sprite.animation != SpriteAnimationId::NONE),
                    matches!(scenario, Scenario::Spinner),
                    "{scenario} should present a scene with an animation only with the spinner"
                );
                step
            }
        };
        assert_eq!(completed, step, "{scenario} skipped or repeated work");
    });
}

gpui::bench_group! {
    name = benches;
    config = criterion::Criterion::default()
        .sample_size(20)
        .warm_up_time(Duration::from_secs(1))
        .measurement_time(Duration::from_secs(4))
        .without_plots();
    targets = workspace
}
gpui::bench_main!(benches);
