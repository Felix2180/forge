// AVX-512 per-lane variable shifts (`_mm512_{sllv,srlv,srav}_epi{16,32,64}`
// and the 128/256-bit `epi16` and `srav_epi64` forms AVX2 lacks) against a
// scalar model, with counts in and beyond the lane width. Forge emulates
// them, so `--emulated` runs them whatever the CPU; otherwise each group
// only runs when the CPU has its features.
#[cfg(target_arch = "x86_64")]
mod x86 {
    use std::{arch::x86_64::*, hint::black_box, mem::transmute};

    type V = [u64; 8];

    macro_rules! model {
        ($name:ident, $u:ty, $i:ty, $n:literal) => {
            /// `[sllv, srlv, srav]` over the low `bytes` bytes.
            fn $name(a: V, c: V, bytes: usize) -> [V; 3] {
                let (a, c): ([$u; $n], [$u; $n]) = unsafe { (transmute(a), transmute(c)) };
                let bits = <$u>::BITS as u64;
                let lanes = bytes / size_of::<$u>();
                let f = |op: u8| -> V {
                    let r: [$u; $n] = std::array::from_fn(|i| {
                        let (x, n) = (a[i], c[i] as u64);
                        if i >= lanes {
                            0
                        } else if op == 2 {
                            ((x as $i) >> n.min(bits - 1)) as $u
                        } else if n >= bits {
                            0
                        } else if op == 0 {
                            x << n
                        } else {
                            x >> n
                        }
                    });
                    unsafe { transmute(r) }
                };
                [f(0), f(1), f(2)]
            }
        };
    }
    model!(model16, u16, i16, 32);
    model!(model32, u32, i32, 16);
    model!(model64, u64, i64, 8);

    #[target_feature(enable = "avx512f")]
    unsafe fn f512(a: V, c: V) -> [[V; 3]; 2] {
        let (a, c): (__m512i, __m512i) = (transmute(a), transmute(c));
        [
            [transmute(_mm512_sllv_epi32(a, c)), transmute(_mm512_srlv_epi32(a, c)), transmute(_mm512_srav_epi32(a, c))],
            [transmute(_mm512_sllv_epi64(a, c)), transmute(_mm512_srlv_epi64(a, c)), transmute(_mm512_srav_epi64(a, c))],
        ]
    }

    #[target_feature(enable = "avx512bw,avx512vl")]
    unsafe fn bw(a: V, c: V) -> [[V; 3]; 3] {
        let (a5, c5): (__m512i, __m512i) = (transmute(a), transmute(c));
        let (a2, c2): (__m256i, __m256i) = (transmute([a[0], a[1], a[2], a[3]]), transmute([c[0], c[1], c[2], c[3]]));
        let (a1, c1): (__m128i, __m128i) = (transmute([a[0], a[1]]), transmute([c[0], c[1]]));
        let wide = |v: __m256i| -> V {
            let v: [u64; 4] = transmute(v);
            [v[0], v[1], v[2], v[3], 0, 0, 0, 0]
        };
        let narrow = |v: __m128i| -> V {
            let v: [u64; 2] = transmute(v);
            [v[0], v[1], 0, 0, 0, 0, 0, 0]
        };
        [
            [transmute(_mm512_sllv_epi16(a5, c5)), transmute(_mm512_srlv_epi16(a5, c5)), transmute(_mm512_srav_epi16(a5, c5))],
            [wide(_mm256_sllv_epi16(a2, c2)), wide(_mm256_srlv_epi16(a2, c2)), wide(_mm256_srav_epi16(a2, c2))],
            [narrow(_mm_sllv_epi16(a1, c1)), narrow(_mm_srlv_epi16(a1, c1)), narrow(_mm_srav_epi16(a1, c1))],
        ]
    }

    #[target_feature(enable = "avx512f,avx512vl")]
    unsafe fn vl(a: V, c: V) -> (V, V) {
        let (a2, c2): (__m256i, __m256i) = (transmute([a[0], a[1], a[2], a[3]]), transmute([c[0], c[1], c[2], c[3]]));
        let (a1, c1): (__m128i, __m128i) = (transmute([a[0], a[1]]), transmute([c[0], c[1]]));
        let (w, n): ([u64; 4], [u64; 2]) = (transmute(_mm256_srav_epi64(a2, c2)), transmute(_mm_srav_epi64(a1, c1)));
        ([w[0], w[1], w[2], w[3], 0, 0, 0, 0], [n[0], n[1], 0, 0, 0, 0, 0, 0])
    }

    pub fn run() {
        let emulated = std::env::args().any(|a| a == "--emulated");
        let has_f = emulated || is_x86_feature_detected!("avx512f");
        let has_vl = emulated || (is_x86_feature_detected!("avx512f") && is_x86_feature_detected!("avx512vl"));
        let has_bw = emulated || (is_x86_feature_detected!("avx512bw") && is_x86_feature_detected!("avx512vl"));
        if !(has_f || has_vl || has_bw) {
            println!("avx512 variable shifts: skipped");
            return;
        }
        let mut s = 0x9e37_79b9_7f4a_7c15u64;
        let mut next = move || {
            s ^= s << 13;
            s ^= s >> 7;
            s ^= s << 17;
            s
        };
        let mut checked = 0;
        for round in 0..300 {
            let a: V = black_box(std::array::from_fn(|_| next()));
            // Counts mostly below 80 in every byte, so each lane width sees
            // counts inside and past its width; sometimes huge counts.
            let c: V = black_box(std::array::from_fn(|_| {
                if round % 5 == 0 { next() } else { next() & 0x3f3f_3f3f_3f3f_3f3f | 0x0010_0000_0040_0000 & next() }
            }));
            if has_f {
                let got = unsafe { f512(a, c) };
                assert_eq!(got, [model32(a, c, 64), model64(a, c, 64)], "512 a={a:x?} c={c:x?}");
                checked += 6;
            }
            if has_bw {
                let got = unsafe { bw(a, c) };
                assert_eq!(got, [model16(a, c, 64), model16(a, c, 32), model16(a, c, 16)], "epi16 a={a:x?} c={c:x?}");
                checked += 9;
            }
            if has_vl {
                let got = unsafe { vl(a, c) };
                assert_eq!(got, (model64(a, c, 32)[2], model64(a, c, 16)[2]), "srav_epi64 a={a:x?} c={c:x?}");
                checked += 2;
            }
        }
        println!("avx512 variable shifts: {checked} cases ok");
    }
}

fn main() {
    #[cfg(target_arch = "x86_64")]
    x86::run();
}
