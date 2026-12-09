// AVX-512 two-table permutes (`_mm*_permutex2var_epi{8,16,32,64}`, `_ps`,
// `_pd` and their mask, mask2 and maskz forms) against a scalar model, with
// random indices that have their high bits set too. Forge emulates the
// instructions, so `--emulated` runs them whatever the CPU; otherwise each
// group only runs when the CPU has its features.
#[cfg(target_arch = "x86_64")]
mod x86 {
    use std::{arch::x86_64::*, hint::black_box, mem::transmute};

    type V = [u64; 8];

    /// `permutex2var` on lanes of `T`, over the low `bytes` bytes of the operands.
    fn model<T: Copy + Default + Into<u64>, const N: usize>(a: V, idx: V, b: V, bytes: usize) -> V {
        let (a, i, b): ([T; N], [T; N], [T; N]) =
            unsafe { (transmute_copy(&a), transmute_copy(&idx), transmute_copy(&b)) };
        let n = bytes / size_of::<T>();
        let mut out = [T::default(); N];
        for (k, o) in out.iter_mut().enumerate().take(n) {
            let j = (i[k].into() as usize) % (2 * n);
            *o = if j < n { a[j] } else { b[j - n] };
        }
        unsafe { transmute_copy(&out) }
    }

    unsafe fn transmute_copy<A, B>(a: &A) -> B {
        unsafe { std::mem::transmute_copy(a) }
    }

    macro_rules! forms {
        ($name:ident, $feat:literal, $m512:ident, $m256:ident, $m128:ident, $p512:ident, $p256:ident, $p128:ident, $mask:ident, $mask2:ident, $maskz:ident, $k:ty) => {
            #[target_feature(enable = $feat)]
            unsafe fn $name(a: V, idx: V, b: V, k: u64) -> [V; 6] {
                let (a5, i5, b5): ($m512, __m512i, $m512) = (transmute(a), transmute(idx), transmute(b));
                let half = |v: V| [v[0], v[1], v[2], v[3]];
                let quarter = |v: V| [v[0], v[1]];
                let (a2, i2, b2): ($m256, __m256i, $m256) = (transmute(half(a)), transmute(half(idx)), transmute(half(b)));
                let (a1, i1, b1): ($m128, __m128i, $m128) =
                    (transmute(quarter(a)), transmute(quarter(idx)), transmute(quarter(b)));
                let wide = |v: [u64; 4]| [v[0], v[1], v[2], v[3], 0, 0, 0, 0];
                let narrow = |v: [u64; 2]| [v[0], v[1], 0, 0, 0, 0, 0, 0];
                [
                    transmute($p512(a5, i5, b5)),
                    wide(transmute($p256(a2, i2, b2))),
                    narrow(transmute($p128(a1, i1, b1))),
                    transmute($mask(a5, k as $k, i5, b5)),
                    transmute($mask2(a5, i5, k as $k, b5)),
                    transmute($maskz(k as $k, a5, i5, b5)),
                ]
            }
        };
    }

    forms!(b8, "avx512vbmi,avx512vl", __m512i, __m256i, __m128i, _mm512_permutex2var_epi8, _mm256_permutex2var_epi8,
        _mm_permutex2var_epi8, _mm512_mask_permutex2var_epi8, _mm512_mask2_permutex2var_epi8, _mm512_maskz_permutex2var_epi8, u64);
    forms!(w16, "avx512bw,avx512vl", __m512i, __m256i, __m128i, _mm512_permutex2var_epi16, _mm256_permutex2var_epi16,
        _mm_permutex2var_epi16, _mm512_mask_permutex2var_epi16, _mm512_mask2_permutex2var_epi16, _mm512_maskz_permutex2var_epi16, u32);
    forms!(d32, "avx512f,avx512vl", __m512i, __m256i, __m128i, _mm512_permutex2var_epi32, _mm256_permutex2var_epi32,
        _mm_permutex2var_epi32, _mm512_mask_permutex2var_epi32, _mm512_mask2_permutex2var_epi32, _mm512_maskz_permutex2var_epi32, u16);
    forms!(q64, "avx512f,avx512vl", __m512i, __m256i, __m128i, _mm512_permutex2var_epi64, _mm256_permutex2var_epi64,
        _mm_permutex2var_epi64, _mm512_mask_permutex2var_epi64, _mm512_mask2_permutex2var_epi64, _mm512_maskz_permutex2var_epi64, u8);
    forms!(ps, "avx512f,avx512vl", __m512, __m256, __m128, _mm512_permutex2var_ps, _mm256_permutex2var_ps,
        _mm_permutex2var_ps, _mm512_mask_permutex2var_ps, _mm512_mask2_permutex2var_ps, _mm512_maskz_permutex2var_ps, u16);
    forms!(pd, "avx512f,avx512vl", __m512d, __m256d, __m128d, _mm512_permutex2var_pd, _mm256_permutex2var_pd,
        _mm_permutex2var_pd, _mm512_mask_permutex2var_pd, _mm512_mask2_permutex2var_pd, _mm512_maskz_permutex2var_pd, u8);

    /// The masked forms: lane `j` of width `w` bytes from `r` when bit `j`
    /// of `k` is set, from `other` otherwise.
    fn select(r: V, other: V, k: u64, w: usize) -> V {
        let (r, other): ([u8; 64], [u8; 64]) = unsafe { (transmute(r), transmute(other)) };
        unsafe { transmute::<[u8; 64], V>(std::array::from_fn(|i| if k >> (i / w) & 1 == 1 { r[i] } else { other[i] })) }
    }

    pub fn run() {
        let emulated = std::env::args().any(|a| a == "--emulated");
        let detect = |f: &str| {
            emulated
                || match f {
                    "vbmi" => is_x86_feature_detected!("avx512vbmi") && is_x86_feature_detected!("avx512vl"),
                    "bw" => is_x86_feature_detected!("avx512bw") && is_x86_feature_detected!("avx512vl"),
                    _ => is_x86_feature_detected!("avx512f") && is_x86_feature_detected!("avx512vl"),
                }
        };
        let groups: [(&str, usize, unsafe fn(V, V, V, u64) -> [V; 6], fn(V, V, V, usize) -> V); 6] = [
            ("vbmi", 1, b8, model::<u8, 64>),
            ("bw", 2, w16, model::<u16, 32>),
            ("f", 4, d32, model::<u32, 16>),
            ("f", 8, q64, model::<u64, 8>),
            ("f", 4, ps, model::<u32, 16>),
            ("f", 8, pd, model::<u64, 8>),
        ];
        let mut s = 0x9e37_79b9_7f4a_7c15u64;
        let mut next = move || {
            s ^= s << 13;
            s ^= s >> 7;
            s ^= s << 17;
            s
        };
        let mut checked = 0;
        for (feat, w, f, m) in groups {
            if !detect(feat) {
                continue;
            }
            for _ in 0..200 {
                // Finite floats: the float forms are compared as bits anyway.
                let a: V = black_box(std::array::from_fn(|_| next() & 0x3fff_ffff_3fff_ffff));
                let b: V = black_box(std::array::from_fn(|_| next() & 0x3fff_ffff_3fff_ffff));
                let idx: V = black_box(std::array::from_fn(|_| next()));
                let k = black_box(next());
                let [p512, p256, p128, mask, mask2, maskz] = unsafe { f(a, idx, b, k) };
                let want = m(a, idx, b, 64);
                assert_eq!(p512, want, "{feat}/{w} 512 idx={idx:x?}");
                assert_eq!(p256, m(a, idx, b, 32), "{feat}/{w} 256 idx={idx:x?}");
                assert_eq!(p128, m(a, idx, b, 16), "{feat}/{w} 128 idx={idx:x?}");
                assert_eq!(mask, select(want, a, k, w), "{feat}/{w} mask");
                assert_eq!(mask2, select(want, idx, k, w), "{feat}/{w} mask2");
                assert_eq!(maskz, select(want, [0; 8], k, w), "{feat}/{w} maskz");
                checked += 6;
            }
        }
        if checked == 0 {
            println!("permutex2var: skipped");
        } else {
            println!("permutex2var: {checked} cases ok");
        }
    }
}

fn main() {
    #[cfg(target_arch = "x86_64")]
    x86::run();
}
