//! Small end-to-end GEMM using only the public API.

use ldlt_npu::{gemm_i8, Int8, VirtualNpu};

fn main() {
    let mut npu = VirtualNpu::<16, Int8>::new();

    // 16x16 identity matrix B, so C = A.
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
        assert_eq!(c[index], i32::from(a[index]));
    }

    let counters = npu.counters();
    println!("identity gemm: {}x{}x{}", 16, 16, 16);
    println!("  total cycles:   {}", counters.total_cycles);
    println!("  load cycles:    {}", counters.load_cycles);
    println!("  compute cycles: {}", counters.compute_cycles);
    println!("  useful MACs:    {}", counters.useful_macs);
    println!("  raw MACs:       {}", counters.raw_macs);
    println!("  utilization:    {} ppm", npu.utilization_ppm());
}
