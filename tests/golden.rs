//! Golden regression checks for the public simulator surface.
//!
//! These are intentionally small, fixed cases. The exhaustive bit-exact,
//! scaling, streaming, shadow, and mesh suites live in the other test files.

use ldlt_npu::{conv3x3, gemm_i8, Int8, VirtualNpu};

#[test]
fn identity_gemm_matches_input_and_counters() {
    let mut npu = VirtualNpu::<16, Int8>::new();

    let mut a = [0i8; 16 * 16];
    let mut b = [0i8; 16 * 16];
    let mut c = [0i32; 16 * 16];

    for index in 0..16 * 16 {
        a[index] = ((index % 16) as i8) - 8;
        if index % 16 == index / 16 {
            b[index] = 1;
        }
    }

    gemm_i8(&mut npu, &a, &b, &mut c, 16, 16, 16);

    for index in 0..16 * 16 {
        assert_eq!(c[index], i32::from(a[index]), "cell {index}");
    }

    let counters = npu.counters();
    assert_eq!(counters.load_cycles, 16);
    assert_eq!(counters.compute_cycles, 47);
    assert_eq!(counters.total_cycles, 63);
    assert_eq!(counters.useful_macs, 4096);
    assert_eq!(counters.raw_macs, 63 * 256);
}

#[test]
fn conv3x3_identity_kernel_is_a_golden_sum() {
    let mut npu = VirtualNpu::<16, Int8>::new();
    let image = [1i8, 2, 3, 4, 5, 6, 7, 8, 9];
    let kernel = [1i8, 0, 0, 0, 1, 0, 0, 0, 1];
    let mut out = [0i32; 1];

    conv3x3(&mut npu, &image, &kernel, &mut out, 3, 3);

    assert_eq!(out, [15]);
    let counters = npu.counters();
    assert_eq!(counters.useful_macs, 9);
    assert_eq!(counters.total_cycles, 63);
}

#[test]
fn repeated_identity_gemm_is_identical() {
    fn run() -> ([i32; 16 * 16], u64) {
        let mut npu = VirtualNpu::<16, Int8>::new();
        let a = [2i8; 16 * 16];
        let mut b = [0i8; 16 * 16];
        for (index, cell) in b.iter_mut().enumerate() {
            if index % 16 == index / 16 {
                *cell = 1;
            }
        }
        let mut c = [0i32; 16 * 16];
        gemm_i8(&mut npu, &a, &b, &mut c, 16, 16, 16);
        (c, npu.counters().useful_macs)
    }

    let first = run();
    let second = run();
    assert_eq!(first, second);
}
