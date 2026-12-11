//! Inspect a single MAC core across a few clock ticks.

use ldlt_npu::{ControlSignal, Int8, MacCore};

fn main() {
    let mut core = MacCore::<Int8>::new();
    core.weight = 3;

    for (tick, west_act) in [1i8, 2, 3, 4].into_iter().enumerate() {
        let north_psum = core.psum;
        core.tick(ControlSignal::Compute, west_act, north_psum, 0);
        println!(
            "tick {tick}: west_act={west_act:>2} psum={:>3} weight={}",
            core.psum, core.weight
        );
    }

    assert_eq!(core.psum, 3 * (1 + 2 + 3 + 4));
}
