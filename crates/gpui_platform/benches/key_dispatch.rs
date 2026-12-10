//! The cost of a key press in an application with a large keymap.
//!
//! An editor ships thousands of bindings spread over dozens of key contexts, and every
//! key press, including every character typed into a text field, is resolved against
//! them. `keymap_lookup` measures the lookup alone, with a context stack several levels
//! deep. `window_dispatch` drives the same keymap through `Window::dispatch_keystroke`
//! with a focused element nested in key contexts, which adds building the context stack
//! from the dispatch path and running the action.
//!
//! Each case presses its keys `KEYS` times per iteration:
//! - `match`: a key that has bindings in several contexts of the stack.
//! - `no_match`: a key that no binding mentions, like most typing in a text field.
//! - `sequence_first`: the first key of a two-keystroke sequence, so the lookup reports
//!   pending input (the window case follows it with a key that cancels the sequence).
//! - `sequence_complete` (window only): both keys of a sequence that runs an action.

use std::{cell::Cell, rc::Rc, time::Duration};

use gpui::{
    Action as _, App, BenchAppContext, Context, FocusHandle, InteractiveElement as _, IntoElement,
    KeyBinding, KeyBindingContextPredicate, KeyContext, Keymap, Keystroke, ParentElement as _,
    Render, Styled as _, Window, actions, div,
};

const KEYS: usize = 100;
const BINDINGS: usize = 3_000;

actions!(
    key_dispatch_bench,
    [
        Save, Open, Close, Undo, Redo, Copy, Paste, Find, Run, Toggle, Probe
    ]
);

const KEY_NAMES: &[&str] = &[
    "a",
    "b",
    "c",
    "d",
    "e",
    "f",
    "g",
    "h",
    "i",
    "j",
    "k",
    "l",
    "m",
    "n",
    "o",
    "p",
    "q",
    "r",
    "s",
    "t",
    "u",
    "v",
    "w",
    "x",
    "y",
    "z",
    "0",
    "1",
    "2",
    "3",
    "4",
    "5",
    "6",
    "7",
    "8",
    "9",
    "f1",
    "f2",
    "f3",
    "f4",
    "f5",
    "f6",
    "f7",
    "f8",
    "f9",
    "f10",
    "f11",
    "f12",
    "enter",
    "tab",
    "escape",
    "left",
    "right",
    "up",
    "down",
    "space",
    "backspace",
];

const MODIFIERS: &[&str] = &[
    "",
    "ctrl-",
    "alt-",
    "shift-",
    "cmd-",
    "ctrl-alt-",
    "ctrl-shift-",
    "ctrl-cmd-",
    "alt-shift-",
    "alt-cmd-",
    "shift-cmd-",
    "ctrl-alt-shift-",
    "ctrl-alt-cmd-",
    "ctrl-shift-cmd-",
    "alt-shift-cmd-",
    "ctrl-alt-shift-cmd-",
];

const SEQUENCE_PREFIXES: &[&str] = &["ctrl-k", "cmd-k", "ctrl-x"];

/// The stack the focused element sits in, outermost first.
const STACK: &[&str] = &[
    "Workspace",
    "Pane",
    "Editor mode=full",
    "Editor mode=full completions",
    "Panel7",
];

struct Lcg(u64);

impl Lcg {
    fn next(&mut self, bound: usize) -> usize {
        self.0 = self
            .0
            .wrapping_mul(6364136223846793005)
            .wrapping_add(1442695040888963407);
        ((self.0 >> 33) as usize) % bound
    }
}

fn context_predicates() -> Vec<Option<String>> {
    let mut contexts = vec![
        None,
        Some("Workspace".to_string()),
        Some("Pane".to_string()),
        Some("Editor".to_string()),
        Some("Editor && mode == full".to_string()),
        Some("Editor && mode == single_line".to_string()),
        Some("Editor && completions".to_string()),
        Some("Dock || Pane".to_string()),
        Some("!Editor && Workspace".to_string()),
        Some("Workspace > Pane > Editor".to_string()),
        Some("Terminal".to_string()),
        Some("ProjectPanel".to_string()),
    ];
    for panel in 0..30 {
        contexts.push(Some(format!("Panel{panel}")));
    }
    contexts
}

fn make_binding(
    keys: &str,
    action: Box<dyn gpui::Action>,
    context: Option<&str>,
    cx: &App,
) -> KeyBinding {
    let predicate = context
        .map(|context| Rc::new(KeyBindingContextPredicate::parse(context).expect("predicate")));
    KeyBinding::load(keys, action, predicate, false, None, cx).expect("keystrokes")
}

fn build_bindings(cx: &App) -> Vec<KeyBinding> {
    let contexts = context_predicates();
    let actions: Vec<Box<dyn gpui::Action>> = vec![
        Save.boxed_clone(),
        Open.boxed_clone(),
        Close.boxed_clone(),
        Undo.boxed_clone(),
        Redo.boxed_clone(),
        Copy.boxed_clone(),
        Paste.boxed_clone(),
        Find.boxed_clone(),
        Run.boxed_clone(),
        Toggle.boxed_clone(),
    ];
    let mut rng = Lcg(0x5eed);
    let mut bindings = Vec::with_capacity(BINDINGS + 8);
    while bindings.len() < BINDINGS {
        let key = KEY_NAMES[rng.next(KEY_NAMES.len())];
        let modifiers = MODIFIERS[rng.next(MODIFIERS.len())];
        let context = contexts[rng.next(contexts.len())].as_deref();
        let action = actions[rng.next(actions.len())].boxed_clone();
        let keys = if rng.next(10) == 0 {
            let prefix = SEQUENCE_PREFIXES[rng.next(SEQUENCE_PREFIXES.len())];
            format!("{prefix} {modifiers}{key}")
        } else {
            format!("{modifiers}{key}")
        };
        bindings.push(make_binding(&keys, action, context, cx));
    }
    // Keys the cases press, with bindings at several depths of the stack.
    for context in [
        Some("Workspace"),
        Some("Pane"),
        Some("Editor && mode == full"),
        None,
    ] {
        bindings.push(make_binding("ctrl-alt-q", Probe.boxed_clone(), context, cx));
    }
    bindings.push(make_binding(
        "ctrl-alt-w e",
        Probe.boxed_clone(),
        Some("Editor"),
        cx,
    ));
    bindings
}

fn context_stack() -> Vec<KeyContext> {
    STACK
        .iter()
        .map(|context| KeyContext::parse(context).expect("context"))
        .collect()
}

fn press(source: &'static str) -> Keystroke {
    Keystroke::parse(source).expect("keystroke")
}

#[gpui::bench(
    inputs = ["match", "no_match", "sequence_first"],
    input_name = "case",
    group = "KeyDispatch/keymap_lookup",
    fps = 120
)]
fn keymap_lookup(case: &&str, cx: &mut BenchAppContext) {
    let keymap = Keymap::new(cx.read(build_bindings));
    let stack = context_stack();
    let (input, has_bindings, expect_pending) = match *case {
        "match" => ("ctrl-alt-q", true, false),
        "no_match" => ("f13", false, false),
        _ => ("ctrl-alt-w", false, true),
    };
    let input = [press(input)];
    let (found, pending) = keymap.bindings_for_input(&input, &stack);
    assert_eq!(!found.is_empty(), has_bindings);
    assert_eq!(pending, expect_pending);
    cx.bench_iter(|_| {
        for _ in 0..KEYS {
            std::hint::black_box(
                keymap
                    .bindings_for_input(std::hint::black_box(&input), std::hint::black_box(&stack)),
            );
        }
    });
}

struct Focused {
    focus_handle: FocusHandle,
    probes: Rc<Cell<usize>>,
}

impl Render for Focused {
    fn render(&mut self, _: &mut Window, _: &mut Context<Self>) -> impl IntoElement {
        let probes = self.probes.clone();
        let mut element = div()
            .track_focus(&self.focus_handle)
            .key_context(STACK[STACK.len() - 1])
            .on_action(move |_: &Probe, _, _| probes.set(probes.get() + 1))
            .size_full();
        for context in STACK[..STACK.len() - 1].iter().rev() {
            element = div().key_context(*context).size_full().child(element);
        }
        element
    }
}

#[gpui::bench(
    inputs = ["match", "no_match", "sequence_first", "sequence_complete"],
    input_name = "case",
    group = "KeyDispatch/window",
    fps = 120
)]
fn window_dispatch(case: &&str, cx: &mut BenchAppContext) {
    cx.update(|cx| {
        let bindings = build_bindings(cx);
        cx.bind_keys(bindings)
    });
    let probes = Rc::new(Cell::new(0));
    let mut window = cx.add_empty_window();
    window.update(|window, cx| {
        let view = window.replace_root(cx, |_, cx| Focused {
            focus_handle: cx.focus_handle(),
            probes: probes.clone(),
        });
        let focus_handle = view.read(cx).focus_handle.clone();
        window.focus(&focus_handle, cx);
    });
    window.run_until_idle();
    let (keys, probes_per_key): (&[&'static str], usize) = match *case {
        "match" => (&["ctrl-alt-q"], 1),
        "no_match" => (&["f13"], 0),
        // The second key matches nothing, so the sequence is cancelled and replayed.
        "sequence_first" => (&["ctrl-alt-w", "f13"], 0),
        _ => (&["ctrl-alt-w", "e"], 1),
    };
    let keys = keys.iter().map(|key| press(key)).collect::<Vec<_>>();
    let before = probes.get();
    cx.bench_iter(|_| {
        for _ in 0..KEYS {
            for key in &keys {
                window.update(|window, cx| window.dispatch_keystroke(key.clone(), cx));
            }
        }
    });
    let presses = probes.get() - before;
    assert_eq!(presses % KEYS, 0);
    assert_eq!(presses == 0, probes_per_key == 0);
}

gpui::bench_group! {
    name = benches;
    config = criterion::Criterion::default()
        .sample_size(20)
        .warm_up_time(Duration::from_secs(1))
        .measurement_time(Duration::from_secs(3))
        .without_plots();
    targets = keymap_lookup, window_dispatch
}
gpui::bench_main!(benches);
