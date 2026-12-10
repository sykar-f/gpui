//! A frame request to a window with nothing to draw.
//!
//! Display links and frame timers keep ticking while a window is idle on several
//! backends (X11, Windows, iOS, macOS before 14), and on the others a window gets at
//! least one tick after its last frame. Each case delivers frame requests to a window
//! that is not dirty, so it measures the per-tick cost of finding that out.

use std::time::Duration;

use gpui::{
    BenchAppContext, Context, IntoElement, ParentElement as _, Render, Styled as _, Window, div, px,
};

const TICKS: usize = 100;

struct Rows;

impl Render for Rows {
    fn render(&mut self, _: &mut Window, _: &mut Context<Self>) -> impl IntoElement {
        div()
            .size_full()
            .children((0..50).map(|row| div().h(px(20.)).child(format!("row {row}"))))
    }
}

#[gpui::bench(
    inputs = [TICKS],
    input_name = "ticks",
    group = "IdleFrame/clean_window",
    fps = 120
)]
fn clean_window(ticks: &usize, cx: &mut BenchAppContext) {
    let mut window = cx.add_empty_window();
    window.update(|window, cx| window.replace_root(cx, |_, _| Rows));
    window.run_until_idle();
    window.bench_window(|window| {
        for _ in 0..*ticks {
            window.simulate_frame_request();
        }
    });
}

gpui::bench_group! {
    name = benches;
    config = criterion::Criterion::default()
        .sample_size(20)
        .warm_up_time(Duration::from_secs(1))
        .measurement_time(Duration::from_secs(3))
        .without_plots();
    targets = clean_window
}
gpui::bench_main!(benches);
