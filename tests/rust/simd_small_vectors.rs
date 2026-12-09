// Portable SIMD vectors smaller than 8 bytes (`u8x1`, `u8x2`, `u8x4`,
// `i16x2`, `f32x1`, ...) passed to and returned from functions, kept in
// structs and arrays, and through arithmetic, compares, selects, shuffles,
// casts and reductions. The output must match LLVM's.
#![feature(portable_simd)]
use std::hint::black_box as bb;
use std::simd::prelude::*;

#[derive(Clone, Copy, Debug)]
struct Pixel {
    rgba: u8x4,
    uv: i16x2,
}

#[inline(never)]
fn blend(a: Pixel, b: Pixel) -> Pixel {
    let half = u8x4::splat(1);
    Pixel { rgba: (a.rgba >> half) + (b.rgba >> half), uv: a.uv.saturating_add(b.uv) }
}

#[inline(never)]
fn arith(a: u8x4, b: u8x4) -> [u8x4; 6] {
    [a + b, a - b, a * b, a ^ b, a.saturating_sub(b), a.simd_max(b)]
}

#[inline(never)]
fn compare(a: i16x2, b: i16x2) -> (i16x2, u32, bool) {
    let m = a.simd_lt(b);
    (m.select(a, b), m.to_bitmask() as u32, m.any())
}

#[inline(never)]
fn shuffle(a: u8x4, b: u8x2) -> (u8x4, u8x2, u8x4, u8x1) {
    (a.reverse(), b.reverse(), a.rotate_elements_left::<1>(), u8x1::splat(b[1]))
}

#[inline(never)]
fn casts(a: u8x4, f: f32x1, h: i8x2) -> (u16x4, i32x1, f32x2, u8x2) {
    (a.cast(), f.cast(), h.cast(), h.cast())
}

#[inline(never)]
fn reduce(a: u8x4, b: i16x2, f: f32x1) -> (u8, i16, u8, f32) {
    (a.reduce_sum(), b.reduce_max(), a.reduce_or(), f.reduce_sum())
}

#[inline(never)]
fn floats(a: f32x1, b: f32x1) -> [f32x1; 4] {
    [a + b, a * b, a.simd_min(b), (a / b).abs()]
}

#[inline(never)]
extern "C" fn by_c_abi(a: u8x4, b: i16x2) -> u8x4 {
    a + b.cast::<u8>().resize::<4>(1)
}

fn main() {
    let mut s = 0x9e37_79b9u32;
    let mut next = move || {
        s ^= s << 13;
        s ^= s >> 17;
        s ^= s << 5;
        s
    };
    let mut lines = Vec::new();
    for _ in 0..32 {
        let a = bb(u8x4::from_array(next().to_le_bytes()));
        let b = bb(u8x4::from_array(next().to_le_bytes()));
        let w = next();
        let c = bb(i16x2::from_array([w as i16, (w >> 16) as i16]));
        let d = bb(i16x2::from_array([next() as i16, (next() >> 3) as i16]));
        let e = bb(u8x2::from_array([a[0], b[3]]));
        let f = bb(f32x1::splat(next() as f32 / 1000.0 - 2000.0));
        let g = bb(f32x1::splat(next() as f32 / 7.0 + 1.0));
        let h = bb(i8x2::from_array([b[1] as i8, a[2] as i8]));
        let px = [Pixel { rgba: a, uv: c }, Pixel { rgba: b, uv: d }];
        lines.push(format!(
            "{:?} {:?} {:?} {:?} {:?} {:?} {:?} {:?}",
            arith(a, b),
            compare(c, d),
            shuffle(a, e),
            casts(a, f, h),
            reduce(a, c, f),
            floats(f, g),
            blend(px[0], bb(px)[1]),
            by_c_abi(a, c),
        ));
    }
    for l in &lines {
        println!("{l}");
    }
}
