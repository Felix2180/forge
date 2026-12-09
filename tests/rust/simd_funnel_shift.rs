// `simd_funnel_shl` / `simd_funnel_shr` on every integer lane width, with
// every shift amount including zero, and the AVX-512 rotates and
// concatenated shifts built on them (`_mm*_rolv_*`, `_mm*_rorv_*`,
// `_mm512_shldv_*`, `_mm512_shrdv_*`). The portable output must match
// LLVM's; the AVX-512 forms are checked against a scalar model, when the CPU
// has the features or always with `--emulated` (Forge's lowering doesn't
// need them).
#![feature(core_intrinsics, portable_simd)]
#![allow(internal_features)]
use std::hint::black_box as bb;
use std::intrinsics::simd::{simd_funnel_shl, simd_funnel_shr};
use std::simd::Simd;

macro_rules! lanes {
    ($h:ident, $t:ty, $n:literal, $next:ident) => {{
        let bits = <$t>::BITS as u64;
        for round in 0..64u64 {
            let a: Simd<$t, $n> = bb(Simd::from_array(std::array::from_fn(|_| $next() as $t)));
            let b: Simd<$t, $n> = bb(Simd::from_array(std::array::from_fn(|_| $next() as $t)));
            let s: Simd<$t, $n> = bb(Simd::from_array(std::array::from_fn(|i| ((round + i as u64) % bits) as $t)));
            let (l, r) = unsafe { (simd_funnel_shl(a, b, s), simd_funnel_shr(a, b, s)) };
            for v in l.to_array().into_iter().chain(r.to_array()) {
                $h = $h.rotate_left(7) ^ v as u64;
            }
        }
    }};
}

#[cfg(target_arch = "x86_64")]
#[target_feature(enable = "avx512f,avx512vl,avx512vbmi2")]
unsafe fn x86(a: [u64; 8], b: [u64; 8], c: [u64; 8]) -> [[u64; 8]; 8] {
    use std::arch::x86_64::*;
    use std::mem::transmute;
    let (a, b, c): (__m512i, __m512i, __m512i) = (transmute(a), transmute(b), transmute(c));
    [
        transmute(_mm512_rolv_epi32(a, c)),
        transmute(_mm512_rolv_epi64(a, c)),
        transmute(_mm512_rorv_epi32(a, c)),
        transmute(_mm512_rorv_epi64(a, c)),
        transmute(_mm512_shldv_epi16(a, b, c)),
        transmute(_mm512_shldv_epi32(a, b, c)),
        transmute(_mm512_shrdv_epi64(a, b, c)),
        transmute(_mm512_rol_epi32::<5>(a)),
    ]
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
    lanes!(h, u8, 16, next);
    lanes!(h, i8, 8, next);
    lanes!(h, u16, 8, next);
    lanes!(h, i16, 16, next);
    lanes!(h, u32, 4, next);
    lanes!(h, i32, 16, next);
    lanes!(h, u64, 2, next);
    lanes!(h, i64, 8, next);
    println!("portable {h:016x}");
    #[cfg(target_arch = "x86_64")]
    if std::env::args().any(|a| a == "--emulated")
        || (is_x86_feature_detected!("avx512f") && is_x86_feature_detected!("avx512vl") && is_x86_feature_detected!("avx512vbmi2"))
    {
        for _ in 0..64 {
            let (a, b, c): ([u64; 8], [u64; 8], [u64; 8]) =
                bb((std::array::from_fn(|_| next()), std::array::from_fn(|_| next()), std::array::from_fn(|_| next())));
            assert_eq!(unsafe { x86(a, b, c) }, model(a, b, c), "{a:x?} {b:x?} {c:x?}");
        }
    }
}

/// `x86` lane by lane: the shift counts are taken modulo the lane width.
#[cfg(target_arch = "x86_64")]
fn model(a: [u64; 8], b: [u64; 8], c: [u64; 8]) -> [[u64; 8]; 8] {
    fn split<const N: usize, T: Copy>(v: [u64; 8]) -> [T; N] {
        unsafe { std::mem::transmute_copy(&v) }
    }
    fn join<const N: usize, T: Copy>(v: [T; N]) -> [u64; 8] {
        unsafe { std::mem::transmute_copy(&v) }
    }
    let (a32, b32, c32): ([u32; 16], [u32; 16], [u32; 16]) = (split(a), split(b), split(c));
    let (a16, b16, c16): ([u16; 32], [u16; 32], [u16; 32]) = (split(a), split(b), split(c));
    let shl32 = |x: u32, y: u32, s: u32| ((u64::from(x) << 32 | u64::from(y)) << (s % 32) >> 32) as u32;
    let shl16 = |x: u16, y: u16, s: u16| ((u32::from(x) << 16 | u32::from(y)) << (s % 16) >> 16) as u16;
    let shr64 = |x: u64, y: u64, s: u64| ((u128::from(x) << 64 | u128::from(y)) >> (s % 64)) as u64;
    [
        join(std::array::from_fn::<_, 16, _>(|i| a32[i].rotate_left(c32[i] % 32))),
        std::array::from_fn(|i| a[i].rotate_left((c[i] % 64) as u32)),
        join(std::array::from_fn::<_, 16, _>(|i| a32[i].rotate_right(c32[i] % 32))),
        std::array::from_fn(|i| a[i].rotate_right((c[i] % 64) as u32)),
        join(std::array::from_fn::<_, 32, _>(|i| shl16(a16[i], b16[i], c16[i]))),
        join(std::array::from_fn::<_, 16, _>(|i| shl32(a32[i], b32[i], c32[i]))),
        // `vpshrdvq` shifts `b:a` right and keeps the low half.
        std::array::from_fn(|i| shr64(b[i], a[i], c[i])),
        join(std::array::from_fn::<_, 16, _>(|i| a32[i].rotate_left(5))),
    ]
}
