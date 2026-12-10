//! Awaiting `BackgroundExecutor::timer` from foreground and background tasks.
//!
//! Animations capped to a frame rate, cursor blinks, tooltip and hover delays all await
//! a timer on the foreground. Each case awaits `TIMERS` short timers one after another,
//! so the cost per timer is the case's cost divided by `TIMERS`. The timers are 1 µs, so
//! the work of arming and waking them, not the wait, dominates; run with
//! `BENCH_MEASUREMENT=instructions` to count the background threads that fire and
//! forward the timers, which foreground instructions don't see.

use std::time::Duration;

use gpui::BenchAppContext;

const TIMERS: usize = 100;
const TIMER: Duration = Duration::from_micros(1);

#[gpui::bench(
    inputs = ["foreground", "background"],
    input_name = "awaited_on",
    group = "ExecutorTimers/100_sequential_timers",
    fps = 120
)]
fn sequential_timers(awaited_on: &&str, cx: &mut BenchAppContext) {
    let on_foreground = *awaited_on == "foreground";
    cx.bench_task(|cx| {
        let executor = cx.background_executor().clone();
        let timers = async move {
            for _ in 0..TIMERS {
                executor.timer(TIMER).await;
            }
        };
        if on_foreground {
            cx.foreground_executor().spawn(timers)
        } else {
            cx.background_executor().spawn(timers)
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
    targets = sequential_timers
}
gpui::bench_main!(benches);
