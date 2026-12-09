// `core::arch::wasm32` SIMD128 intrinsics that are `llvm.wasm.*` calls
// (bitmask, any/all true, swizzle, bitselect, rounding averages, pairwise
// extending adds, q15 multiply, dot product) on random vectors, and a
// memchr-style byte search built the way memchr's simd128 path is (splat,
// compare, or, bitmask). Built with `-Ctarget-feature=+simd128`; the output
// must match LLVM's (tests/run_wasm_simd128_intrinsics.sh).
use std::arch::wasm32::*;
use std::hint::black_box as bb;

fn v(x: [u64; 2]) -> v128 {
    u64x2(x[0], x[1])
}

fn bits(x: v128) -> [u64; 2] {
    [u64x2_extract_lane::<0>(x), u64x2_extract_lane::<1>(x)]
}

#[inline(never)]
fn masks(a: v128) -> [u32; 12] {
    [
        u8x16_bitmask(a) as u32,
        u16x8_bitmask(a) as u32,
        u32x4_bitmask(a) as u32,
        u64x2_bitmask(a) as u32,
        i8x16_bitmask(a) as u32,
        i64x2_bitmask(a) as u32,
        v128_any_true(a) as u32,
        u8x16_all_true(a) as u32,
        u16x8_all_true(a) as u32,
        u32x4_all_true(a) as u32,
        u64x2_all_true(a) as u32,
        i8x16_all_true(a) as u32,
    ]
}

#[inline(never)]
fn binary(a: v128, b: v128, c: v128) -> [[u64; 2]; 10] {
    [
        bits(i8x16_swizzle(a, b)),
        bits(i8x16_swizzle(a, u8x16_min(b, u8x16_splat(17)))),
        bits(v128_bitselect(a, b, c)),
        bits(u8x16_avgr(a, b)),
        bits(u16x8_avgr(a, b)),
        bits(i16x8_extadd_pairwise_i8x16(a)),
        bits(i16x8_extadd_pairwise_u8x16(a)),
        bits(i32x4_extadd_pairwise_i16x8(a)),
        bits(i32x4_extadd_pairwise_u16x8(a)),
        bits(i16x8_q15mulr_sat(a, b)),
    ]
}

#[inline(never)]
fn dot(a: v128, b: v128) -> [u64; 2] {
    bits(i32x4_dot_i16x8(a, b))
}

/// The first `needle` or `other` in `hay`, 16 bytes at a time (memchr2).
#[inline(never)]
fn memchr2(needle: u8, other: u8, hay: &[u8]) -> Option<usize> {
    let (n1, n2) = (u8x16_splat(needle), u8x16_splat(other));
    let mut i = 0;
    while i + 16 <= hay.len() {
        let chunk = unsafe { v128_load(hay.as_ptr().add(i).cast()) };
        let eq = v128_or(u8x16_eq(chunk, n1), u8x16_eq(chunk, n2));
        if v128_any_true(eq) {
            return Some(i + u8x16_bitmask(eq).trailing_zeros() as usize);
        }
        i += 16;
    }
    hay[i..].iter().position(|&b| b == needle || b == other).map(|p| i + p)
}

fn main() {
    let mut s = 0x9e37_79b9_7f4a_7c15u64;
    let mut next = move || {
        s ^= s << 13;
        s ^= s >> 7;
        s ^= s << 17;
        s
    };
    let mut h = 0u64;
    let mut mix = |x: u64| h = h.rotate_left(7) ^ x;
    for round in 0..500 {
        let mut w = [next(), next()];
        // Some zero bytes, so that any/all true see both answers.
        if round % 3 == 0 {
            let m = next();
            w = w.map(|x| x & m & 0xff00_ffff_ff00_ff00);
        }
        if round % 7 == 0 {
            w = [0, 0];
        }
        if round % 11 == 0 {
            w = [!0, !0];
        }
        let (a, b, c) = (bb(v(w)), bb(v([next(), next()])), bb(v([next(), next()])));
        masks(a).into_iter().for_each(|m| mix(m.into()));
        binary(a, b, c).into_iter().flatten().for_each(&mut mix);
        dot(a, b).into_iter().for_each(&mut mix);
        // -32768 * -32768 saturates in q15mulr and wraps in dot.
        let min = bb(i16x8_splat(i16::MIN));
        binary(min, min, min).into_iter().flatten().chain(dot(min, min)).for_each(&mut mix);
    }
    println!("intrinsics {h:016x}");
    let mut hay = vec![0u8; 4096];
    hay.iter_mut().for_each(|b| *b = (next() % 200) as u8 + 30);
    let hay = bb(hay);
    let mut found = 0u64;
    for k in 0..300 {
        let start = (next() % 4000) as usize;
        let (n1, n2) = if k % 4 == 0 { (1, 2) } else { ((next() % 226) as u8 + 30, (next() % 255) as u8) };
        let r = memchr2(n1, n2, &hay[start..]);
        assert_eq!(r, hay[start..].iter().position(|&b| b == n1 || b == n2));
        found = found.wrapping_mul(31).wrapping_add(r.map_or(u64::MAX, |p| p as u64));
    }
    println!("memchr2 {found:016x}");
}
