//! Poseidon parameter generation for the Groth16 wrapper hash, generic over the field.
//!
//! The wrapper's Poseidon (`poseidon_bn128.rs`, and `BN254Chip` on the Go side) is iden3's
//! *optimized* Poseidon: it consumes four precomputed tables (`C`, `S`, `M`, `P`) rather than
//! the textbook round constants and MDS matrix. This module:
//!
//! 1. generates the textbook parameters exactly like the reference implementation
//!    (`generate_parameters_grain.sage` from the Poseidon authors: Grain LFSR, rejection-sampled
//!    round constants, Cauchy MDS matrix),
//! 2. picks round numbers like the reference `calc_round_numbers.py`,
//! 3. derives the optimized `C`/`S`/`M`/`P` tables in the layout `permution` consumes.
//!
//! The pipeline is validated on BN254, where it must reproduce the existing iden3 constants
//! bit for bit, before being trusted on BLS12-381. To (re)generate the BLS12-381 tables:
//!
//! ```sh
//! POSEIDON_PARAMS_OUT_DIR=/abs/dir cargo test -p plonky2x --lib poseidon_params -- --nocapture
//! ```
//!
//! Not covered here: the reference's MDS security checks (`algorithm_1/2/3`, which detect
//! invariant subspace trails). The generated matrix must be checked with the Sage script.

use std::collections::VecDeque;
use std::fmt::Write as _;

use ff::{Field, PrimeField};
use num::{BigUint, One, ToPrimitive, Zero};

use crate::backend::wrapper::bls12_381::fr::Fr as FrBls;
use crate::backend::wrapper::poseidon_bn128::permution as bn254_permutation;
use crate::backend::wrapper::poseidon_bn128_constants::{
    C_CONSTANTS, M_MATRIX, P_MATRIX, S_CONSTANTS,
};
use crate::backend::wrapper::utils::Fr as FrBn;

const WIDTH: usize = 4;
const ALPHA: u64 = 5;
const SECURITY_BITS: f64 = 128.0;

// ---------------------------------------------------------------------------------------------
// Field helpers
// ---------------------------------------------------------------------------------------------

fn modulus<F: PrimeField>() -> BigUint {
    BigUint::parse_bytes(F::MODULUS.trim_start_matches("0x").as_bytes(), 16).unwrap()
}

/// Both fields used here have little-endian representations (checked in `field_roundtrip`).
fn to_big<F: PrimeField>(x: &F) -> BigUint {
    BigUint::from_bytes_le(x.to_repr().as_ref())
}

fn from_big<F: PrimeField>(x: &BigUint) -> F {
    F::from_str_vartime(&x.to_str_radix(10)).expect("value must be reduced")
}

fn pow5<F: Field>(x: F) -> F {
    x.square().square() * x
}

// ---------------------------------------------------------------------------------------------
// Linear algebra over F (t x t, t = 4: naive is fine)
// ---------------------------------------------------------------------------------------------

type Matrix<F> = Vec<Vec<F>>;

fn mat_vec<F: Field>(a: &Matrix<F>, x: &[F]) -> Vec<F> {
    a.iter()
        .map(|row| row.iter().zip(x).fold(F::ZERO, |acc, (m, v)| acc + *m * v))
        .collect()
}

fn mat_mul<F: Field>(a: &Matrix<F>, b: &Matrix<F>) -> Matrix<F> {
    let n = a.len();
    (0..n)
        .map(|i| {
            (0..n)
                .map(|j| (0..n).fold(F::ZERO, |acc, k| acc + a[i][k] * b[k][j]))
                .collect()
        })
        .collect()
}

fn transpose<F: Field>(a: &Matrix<F>) -> Matrix<F> {
    (0..a.len())
        .map(|j| a.iter().map(|row| row[j]).collect())
        .collect()
}

/// Gauss-Jordan inversion; panics on a singular matrix.
fn inverse<F: Field>(a: &Matrix<F>) -> Matrix<F> {
    let n = a.len();
    let mut m: Matrix<F> = a
        .iter()
        .enumerate()
        .map(|(i, row)| {
            let mut r = row.clone();
            r.extend((0..n).map(|j| if i == j { F::ONE } else { F::ZERO }));
            r
        })
        .collect();
    for col in 0..n {
        let pivot = (col..n)
            .find(|&r| !bool::from(m[r][col].is_zero()))
            .expect("matrix is singular");
        m.swap(col, pivot);
        let inv = m[col][col].invert().unwrap();
        for v in m[col].iter_mut() {
            *v *= inv;
        }
        for r in 0..n {
            if r != col && !bool::from(m[r][col].is_zero()) {
                let factor = m[r][col];
                for c in 0..2 * n {
                    let sub = factor * m[col][c];
                    m[r][c] -= sub;
                }
            }
        }
    }
    m.into_iter().map(|row| row[n..].to_vec()).collect()
}

// ---------------------------------------------------------------------------------------------
// Reference parameter generation (generate_parameters_grain.sage)
// ---------------------------------------------------------------------------------------------

/// The Grain LFSR used by the Poseidon reference to derive parameters.
struct Grain {
    state: VecDeque<bool>,
}

impl Grain {
    /// `field`: 1 = prime field; `sbox`: 0 = x^alpha.
    fn new(field: u64, sbox: u64, n: u64, t: u64, r_f: u64, r_p: u64) -> Self {
        let mut bits = Vec::with_capacity(80);
        for (value, width) in [
            (field, 2),
            (sbox, 4),
            (n, 12),
            (t, 12),
            (r_f, 10),
            (r_p, 10),
        ] {
            bits.extend((0..width).rev().map(|i| (value >> i) & 1 == 1));
        }
        bits.extend([true; 30]);
        let mut grain = Self { state: bits.into() };
        for _ in 0..160 {
            grain.raw_bit();
        }
        grain
    }

    fn raw_bit(&mut self) -> bool {
        let s = &self.state;
        let bit = s[62] ^ s[51] ^ s[38] ^ s[23] ^ s[13] ^ s[0];
        self.state.pop_front();
        self.state.push_back(bit);
        bit
    }

    /// Bits come in pairs: if the first is 1 output the second, else discard both.
    fn bit(&mut self) -> bool {
        while !self.raw_bit() {
            self.raw_bit();
        }
        self.raw_bit()
    }

    /// `n` bits, most significant first.
    fn bits(&mut self, n: usize) -> BigUint {
        (0..n).fold(BigUint::zero(), |acc, _| {
            (acc << 1u32)
                + if self.bit() {
                    BigUint::one()
                } else {
                    BigUint::zero()
                }
        })
    }
}

/// Textbook Poseidon parameters: per-round constants and the MDS matrix (`state <- M * state`).
struct Params<F> {
    r_f: usize,
    r_p: usize,
    round_constants: Vec<Vec<F>>,
    mds: Matrix<F>,
}

fn generate_params<F: PrimeField>(r_f: usize, r_p: usize) -> Params<F> {
    let p = modulus::<F>();
    let n = p.bits() as usize;
    let t = WIDTH;
    let mut grain = Grain::new(1, 0, n as u64, t as u64, r_f as u64, r_p as u64);

    // Round constants: n-bit samples, rejected if >= p.
    let flat: Vec<F> = (0..(r_f + r_p) * t)
        .map(|_| loop {
            let x = grain.bits(n);
            if x < p {
                break from_big(&x);
            }
        })
        .collect();
    let round_constants = flat.chunks(t).map(|c| c.to_vec()).collect();

    // Cauchy MDS: M[i][j] = 1 / (x_i + y_j) with 2t distinct samples reduced mod p.
    let mds = loop {
        let samples = loop {
            let s: Vec<BigUint> = (0..2 * t).map(|_| grain.bits(n) % &p).collect();
            let mut sorted = s.clone();
            sorted.sort();
            sorted.dedup();
            if sorted.len() == s.len() {
                break s;
            }
        };
        let (xs, ys) = samples.split_at(t);
        let sums: Vec<Vec<BigUint>> = xs
            .iter()
            .map(|x| ys.iter().map(|y| (x + y) % &p).collect())
            .collect();
        if sums.iter().flatten().any(|s| s.is_zero()) {
            continue;
        }
        break sums
            .iter()
            .map(|row| {
                row.iter()
                    .map(|s| from_big::<F>(s).invert().unwrap())
                    .collect()
            })
            .collect::<Matrix<F>>();
    };

    Params {
        r_f,
        r_p,
        round_constants,
        mds,
    }
}

/// The textbook permutation: every round adds constants, applies the S-box (full rounds: all
/// cells, partial rounds: cell 0), then multiplies by the MDS matrix.
fn reference_permutation<F: Field>(params: &Params<F>, state: &mut [F]) {
    let half = params.r_f / 2;
    for (r, constants) in params.round_constants.iter().enumerate() {
        for (s, c) in state.iter_mut().zip(constants) {
            *s += c;
        }
        if r < half || r >= half + params.r_p {
            state.iter_mut().for_each(|s| *s = pow5(*s));
        } else {
            state[0] = pow5(state[0]);
        }
        let mixed = mat_vec(&params.mds, state);
        state.copy_from_slice(&mixed);
    }
}

// ---------------------------------------------------------------------------------------------
// Round numbers (calc_round_numbers.py, including the eprint 2023/537 Groebner bound)
// ---------------------------------------------------------------------------------------------

fn log2_binomial(n: u64, k: u64) -> f64 {
    let k = k.min(n - k);
    (1..=k)
        .map(|i| ((n - k + i) as f64 / i as f64).log2())
        .sum()
}

fn round_numbers_secure(log2_p: f64, n: u64, t: u64, r_f: u64, r_p: u64) -> bool {
    let (t_f, r_f_f, r_p_f, alpha, m) = (
        t as f64,
        r_f as f64,
        r_p as f64,
        ALPHA as f64,
        SECURITY_BITS,
    );
    let log_alpha = |x: f64| x.ln() / alpha.ln();

    let r_f_1 = if m <= (log2_p - (alpha - 1.0) / 2.0).floor() * (t_f + 1.0) {
        6.0
    } else {
        10.0
    };
    let r_f_2 = 1.0 + (log_alpha(2.0) * m.min(n as f64)).ceil() + log_alpha(t_f).ceil() - r_p_f;
    let r_f_3 = log_alpha(2.0) * m.min(log2_p) - r_p_f;
    let r_f_4 = t_f - 1.0 + log_alpha(2.0) * (m / (t_f + 1.0)).min(log2_p / 2.0) - r_p_f;
    let r_f_5 = (t_f - 2.0 + m / (2.0 * alpha.log2()) - r_p_f) / (t_f - 1.0);
    let r_f_max = [r_f_1, r_f_2, r_f_3, r_f_4, r_f_5]
        .iter()
        .map(|x| x.ceil())
        .fold(f64::MIN, f64::max);

    // https://eprint.iacr.org/2023/537
    let r_temp = t / 3;
    let over = (r_f - 1) * t + r_p + r_temp + r_temp * (r_f / 2) + r_p + ALPHA;
    let under = r_temp * (r_f / 2) + r_p + ALPHA;
    let cost_gb4 = (2.0 * log2_binomial(over, under)).ceil();

    r_f_f >= r_f_max && cost_gb4 >= m
}

/// Mirrors `find_FD_round_numbers` with the security margin (+2 R_F, +7.5% R_P), including its
/// quirk of keeping the margin-adjusted R_P for the rest of the inner loop.
fn round_numbers<F: PrimeField>() -> (u64, u64) {
    let p = modulus::<F>();
    let log2_p = p.to_f64().unwrap().log2();
    let n = p.bits();
    let t = WIDTH as u64;
    let (mut best_rf, mut best_rp, mut min_cost, mut max_cost_rf) = (0, 0, u64::MAX, 0);
    for r_p_start in 1..500u64 {
        let mut r_p = r_p_start;
        for r_f_start in (4..100u64).filter(|x| x % 2 == 0) {
            let mut r_f = r_f_start;
            if round_numbers_secure(log2_p, n, t, r_f, r_p) {
                r_f += 2;
                r_p = (r_p as f64 * 1.075).ceil() as u64;
                let cost = t * r_f + r_p;
                if cost < min_cost || (cost == min_cost && r_f < max_cost_rf) {
                    (best_rf, best_rp, min_cost, max_cost_rf) = (r_f, r_p, cost, r_f);
                }
            }
        }
    }
    (best_rf, best_rp)
}

// ---------------------------------------------------------------------------------------------
// Optimized constants (the layout consumed by `permution` / `BN254Chip`)
// ---------------------------------------------------------------------------------------------

/// iden3's optimized Poseidon tables, exactly as `permution` consumes them:
/// - `c`: initial constants, folded full-round constants, one scalar per partial round;
/// - `s`: per partial round, the sparse matrix as `[a00, a01.., w_hat..]` (2t - 1 entries);
/// - `m`, `p`: stored transposed (`mix` computes `result[i] = sum_j m[j][i] * state[j]`).
struct Optimized<F> {
    c: Vec<F>,
    s: Vec<F>,
    m: Matrix<F>,
    p: Matrix<F>,
}

/// Derivation, writing each round as `x <- S(x); x += k_r; x <- M x` with
/// `k_r = M^-1 c_(r+1)` (and the very first constants added up front):
/// 1. Partial rounds only touch cell 0, so the cell-1.. parts of their constants are pushed back
///    through `M^-1` into the previous round, leaving one scalar per partial round.
/// 2. Each partial round's matrix `A` is split as `A = M'' M'` (`M'` applied first) with
///    `M' = diag(1, A_hat)` and `M''` sparse. `M'` commutes with the partial S-box and the
///    scalar constant, so it merges into the previous round's matrix; the last one into `P`.
fn optimize<F: Field>(params: &Params<F>) -> Optimized<F> {
    let t = WIDTH;
    let (half, r_p) = (params.r_f / 2, params.r_p);
    let rounds = params.r_f + r_p;
    let rc = &params.round_constants;
    let m_inv = inverse(&params.mds);

    let mut k: Vec<Vec<F>> = (0..rounds)
        .map(|r| {
            if r + 1 < rounds {
                mat_vec(&m_inv, &rc[r + 1])
            } else {
                vec![F::ZERO; t]
            }
        })
        .collect();
    for r in (half..half + r_p).rev() {
        let mut tail = k[r].clone();
        tail[0] = F::ZERO;
        let moved = mat_vec(&m_inv, &tail);
        for (dst, v) in k[r - 1].iter_mut().zip(moved) {
            *dst += v;
        }
        k[r][1..].iter_mut().for_each(|v| *v = F::ZERO);
    }

    let mut sparse = vec![Vec::new(); r_p];
    let mut a = params.mds.clone();
    for r in (half..half + r_p).rev() {
        // A = M'' M' (M' applied first): M'' = [[a00, a01^T A_hat^-1], [a10, I]].
        let a_hat: Matrix<F> = a[1..].iter().map(|row| row[1..].to_vec()).collect();
        let a10: Vec<F> = a[1..].iter().map(|row| row[0]).collect();
        let row_tail = mat_vec(&inverse(&transpose(&a_hat)), &a[0][1..]);
        sparse[r - half] = std::iter::once(a[0][0])
            .chain(row_tail)
            .chain(a10)
            .collect();

        let m_prime: Matrix<F> = (0..t)
            .map(|i| {
                (0..t)
                    .map(|j| match (i, j) {
                        (0, 0) => F::ONE,
                        (0, _) | (_, 0) => F::ZERO,
                        _ => a_hat[i - 1][j - 1],
                    })
                    .collect()
            })
            .collect();
        a = mat_mul(&m_prime, &params.mds);
    }

    let mut c = rc[0].clone();
    c.extend(k[..half].iter().flatten());
    c.extend((half..half + r_p).map(|r| k[r][0]));
    c.extend(k[half + r_p..rounds - 1].iter().flatten());

    Optimized {
        c,
        s: sparse.into_iter().flatten().collect(),
        m: transpose(&params.mds),
        p: transpose(&a),
    }
}

/// Generic port of `permution` (poseidon_bn128.rs), driven by explicit tables.
fn optimized_permutation<F: Field>(o: &Optimized<F>, r_f: usize, r_p: usize, state: &mut [F]) {
    let t = WIDTH;
    let half = r_f / 2;
    let ark = |state: &mut [F], at: usize| {
        for (i, s) in state.iter_mut().enumerate() {
            *s += o.c[at + i];
        }
    };
    let mix = |state: &mut [F], m: &Matrix<F>| {
        let out: Vec<F> = (0..t)
            .map(|i| (0..t).fold(F::ZERO, |acc, j| acc + m[j][i] * state[j]))
            .collect();
        state.copy_from_slice(&out);
    };
    let sbox_all = |state: &mut [F]| state.iter_mut().for_each(|s| *s = pow5(*s));

    ark(state, 0);
    for i in 0..half - 1 {
        sbox_all(state);
        ark(state, (i + 1) * t);
        mix(state, &o.m);
    }
    sbox_all(state);
    ark(state, half * t);
    mix(state, &o.p);

    for i in 0..r_p {
        state[0] = pow5(state[0]) + o.c[(half + 1) * t + i];
        let row = &o.s[(2 * t - 1) * i..(2 * t - 1) * (i + 1)];
        let new0 = (0..t).fold(F::ZERO, |acc, j| acc + row[j] * state[j]);
        for k in 1..t {
            let add = state[0] * row[t + k - 1];
            state[k] += add;
        }
        state[0] = new0;
    }

    for i in 0..half - 1 {
        sbox_all(state);
        ark(state, (half + 1) * t + r_p + i * t);
        mix(state, &o.m);
    }
    sbox_all(state);
    mix(state, &o.m);
}

// ---------------------------------------------------------------------------------------------
// Emitters (same shape as the existing BN254 constants files)
// ---------------------------------------------------------------------------------------------

fn emit_rust<F: PrimeField>(o: &Optimized<F>, field_path: &str, header: &str) -> String {
    let mut out = String::new();
    writeln!(out, "{header}").unwrap();
    writeln!(
        out,
        "use ff::{{Field, PrimeField}};\nuse lazy_static::lazy_static;\n"
    )
    .unwrap();
    writeln!(out, "use {field_path};\n").unwrap();
    writeln!(out, "lazy_static! {{").unwrap();
    writeln!(
        out,
        "    pub static ref C_CONSTANTS: Vec<Fr> = load_c_constants();"
    )
    .unwrap();
    writeln!(
        out,
        "    pub static ref S_CONSTANTS: Vec<Fr> = load_s_constants();"
    )
    .unwrap();
    writeln!(
        out,
        "    pub static ref M_MATRIX: Vec<Vec<Fr>> = load_m_matrix();"
    )
    .unwrap();
    writeln!(
        out,
        "    pub static ref P_MATRIX: Vec<Vec<Fr>> = load_p_matrix();"
    )
    .unwrap();
    writeln!(out, "}}\n").unwrap();
    for (name, values) in [("c", &o.c), ("s", &o.s)] {
        writeln!(out, "fn load_{name}_constants() -> Vec<Fr> {{").unwrap();
        writeln!(out, "    let mut v = vec![Fr::ZERO; {}];", values.len()).unwrap();
        for (i, x) in values.iter().enumerate() {
            writeln!(
                out,
                "    v[{i}] = Fr::from_str_vartime(\"{}\").unwrap();",
                to_big(x)
            )
            .unwrap();
        }
        writeln!(out, "    v\n}}\n").unwrap();
    }
    for (name, matrix) in [("m", &o.m), ("p", &o.p)] {
        writeln!(out, "fn load_{name}_matrix() -> Vec<Vec<Fr>> {{").unwrap();
        writeln!(
            out,
            "    let mut v = vec![vec![Fr::ZERO; {WIDTH}]; {WIDTH}];"
        )
        .unwrap();
        for (i, row) in matrix.iter().enumerate() {
            for (j, x) in row.iter().enumerate() {
                writeln!(
                    out,
                    "    v[{i}][{j}] = Fr::from_str_vartime(\"{}\").unwrap();",
                    to_big(x)
                )
                .unwrap();
            }
        }
        writeln!(out, "    v\n}}\n").unwrap();
    }
    out.truncate(out.trim_end().len());
    out.push('\n');
    out
}

fn emit_go<F: PrimeField>(o: &Optimized<F>, prefix: &str, header: &str) -> String {
    let mut out = String::new();
    writeln!(out, "{header}\npackage poseidon\n\nimport \"math/big\"\n").unwrap();
    writeln!(out, "var {prefix}CConstants []*big.Int").unwrap();
    writeln!(out, "var {prefix}SConstants []*big.Int").unwrap();
    writeln!(out, "var {prefix}MMatrix [][]*big.Int").unwrap();
    writeln!(out, "var {prefix}PMatrix [][]*big.Int\n").unwrap();
    writeln!(out, "func init() {{").unwrap();
    writeln!(
        out,
        "\t{prefix}CConstants = make([]*big.Int, {})",
        o.c.len()
    )
    .unwrap();
    writeln!(
        out,
        "\t{prefix}SConstants = make([]*big.Int, {})",
        o.s.len()
    )
    .unwrap();
    writeln!(out, "\t{prefix}MMatrix = make([][]*big.Int, {WIDTH})").unwrap();
    writeln!(out, "\t{prefix}PMatrix = make([][]*big.Int, {WIDTH})").unwrap();
    writeln!(out, "\tfor i := 0; i < {WIDTH}; i++ {{").unwrap();
    writeln!(out, "\t\t{prefix}MMatrix[i] = make([]*big.Int, {WIDTH})").unwrap();
    writeln!(
        out,
        "\t\t{prefix}PMatrix[i] = make([]*big.Int, {WIDTH})\n\t}}\n"
    )
    .unwrap();
    for (name, values) in [("CConstants", &o.c), ("SConstants", &o.s)] {
        for (i, x) in values.iter().enumerate() {
            writeln!(
                out,
                "\t{prefix}{name}[{i}], _ = new(big.Int).SetString(\"{}\", 10)",
                to_big(x)
            )
            .unwrap();
        }
        out.push('\n');
    }
    for (name, matrix) in [("MMatrix", &o.m), ("PMatrix", &o.p)] {
        for (i, row) in matrix.iter().enumerate() {
            for (j, x) in row.iter().enumerate() {
                writeln!(
                    out,
                    "\t{prefix}{name}[{i}][{j}], _ = new(big.Int).SetString(\"{}\", 10)",
                    to_big(x)
                )
                .unwrap();
            }
        }
        out.push('\n');
    }
    out.truncate(out.trim_end().len());
    out.push_str("\n}\n");
    out
}

// ---------------------------------------------------------------------------------------------
// Tests
// ---------------------------------------------------------------------------------------------

struct SplitMix64(u64);

impl SplitMix64 {
    fn next(&mut self) -> u64 {
        self.0 = self.0.wrapping_add(0x9E37_79B9_7F4A_7C15);
        let mut z = self.0;
        z = (z ^ (z >> 30)).wrapping_mul(0xBF58_476D_1CE4_E5B9);
        z = (z ^ (z >> 27)).wrapping_mul(0x94D0_49BB_1331_11EB);
        z ^ (z >> 31)
    }

    fn field<F: PrimeField>(&mut self) -> F {
        let bytes: Vec<u8> = (0..8).flat_map(|_| self.next().to_le_bytes()).collect();
        from_big(&(BigUint::from_bytes_le(&bytes) % modulus::<F>()))
    }
}

/// Inputs mixing edge values with pseudo-random states.
fn test_states<F: PrimeField>() -> Vec<[F; WIDTH]> {
    let mut rng = SplitMix64(0xB15_12_381);
    let minus_one = F::ZERO - F::ONE;
    let mut states = vec![
        [F::ZERO; WIDTH],
        [F::ZERO, F::ONE, F::from(2), F::from(3)],
        [minus_one; WIDTH],
    ];
    states.extend((0..32).map(|_| std::array::from_fn(|_| rng.field::<F>())));
    states
}

fn assert_optimized_matches_reference<F: PrimeField>(params: &Params<F>, o: &Optimized<F>) {
    for input in test_states::<F>() {
        let mut expected = input;
        reference_permutation(params, &mut expected);
        let mut actual = input;
        optimized_permutation(o, params.r_f, params.r_p, &mut actual);
        assert_eq!(
            expected,
            actual,
            "optimized != reference for input {:?}",
            input.map(|x| to_big(&x))
        );
    }
}

#[test]
fn field_roundtrip() {
    fn check<F: PrimeField>() {
        let mut rng = SplitMix64(1);
        for _ in 0..16 {
            let x: F = rng.field();
            assert_eq!(from_big::<F>(&to_big(&x)), x);
        }
        assert_eq!(to_big(&(F::ZERO - F::ONE)), modulus::<F>() - 1u32);
    }
    check::<FrBn>();
    check::<FrBls>();
}

#[test]
fn alpha_is_a_permutation() {
    // x^5 is a bijection on F_p iff gcd(5, p - 1) = 1, i.e. p != 1 (mod 5).
    for p in [modulus::<FrBn>(), modulus::<FrBls>()] {
        assert_ne!(p % ALPHA, BigUint::one());
    }
}

/// The generator must reproduce the BN254 tables shipped in poseidon_bn128_constants.rs (which
/// come from iden3). This validates the Grain LFSR, the MDS sampling and the optimization
/// against an independent implementation, not just against itself.
#[test]
fn bn254_reproduces_existing_constants() {
    let params = generate_params::<FrBn>(8, 56);
    let o = optimize(&params);

    assert_optimized_matches_reference(&params, &o);
    for input in test_states::<FrBn>() {
        let mut expected = input;
        bn254_permutation(&mut expected);
        let mut actual = input;
        reference_permutation(&params, &mut actual);
        assert_eq!(
            expected, actual,
            "reference Poseidon != shipped BN254 permutation"
        );
    }

    assert_eq!(o.c, *C_CONSTANTS, "C table differs");
    assert_eq!(o.s, *S_CONSTANTS, "S table differs");
    assert_eq!(o.m, *M_MATRIX, "M matrix differs");
    assert_eq!(o.p, *P_MATRIX, "P matrix differs");
}

#[test]
fn round_numbers_bn254() {
    assert_eq!(round_numbers::<FrBn>(), (8, 56));
}

/// The BLS12-381 instance: round numbers from the reference formulas, tables from the same
/// pipeline that reproduces BN254, checked against the textbook permutation.
#[test]
fn bls12_381_params() {
    let (r_f, r_p) = round_numbers::<FrBls>();
    println!("BLS12-381, t = {WIDTH}, alpha = {ALPHA}: R_F = {r_f}, R_P = {r_p}");

    let params = generate_params::<FrBls>(r_f as usize, r_p as usize);
    let o = optimize(&params);
    assert_eq!(o.c.len(), WIDTH * r_f as usize + r_p as usize);
    assert_eq!(o.s.len(), (2 * WIDTH - 1) * r_p as usize);
    assert_optimized_matches_reference(&params, &o);

    if let Ok(dir) = std::env::var("POSEIDON_PARAMS_OUT_DIR") {
        let header = format!(
            "// Code generated by plonky2x backend/wrapper/poseidon_params.rs. DO NOT EDIT.\n\
             // Poseidon over the BLS12-381 scalar field: t = {WIDTH}, alpha = {ALPHA}, \
             R_F = {r_f}, R_P = {r_p}, Grain LFSR + Cauchy MDS (reference parameters),\n\
             // in iden3's optimized layout."
        );
        let dir = std::path::Path::new(&dir);
        std::fs::write(
            dir.join("poseidon_constants.rs"),
            emit_rust(&o, "crate::backend::wrapper::bls12_381::fr::Fr", &header),
        )
        .unwrap();
        std::fs::write(
            dir.join("bls12381_constants.go"),
            emit_go(&o, "bls12381", &header),
        )
        .unwrap();
        println!("wrote BLS12-381 Poseidon tables to {}", dir.display());
    }
}

/// The committed `bls12_381/poseidon_constants.rs` must be exactly what this generator emits,
/// and the production permutation built on it must equal the textbook Poseidon.
#[test]
fn bls12_381_shipped_tables_match_generator() {
    use crate::backend::wrapper::bls12_381::poseidon::{permutation, FULL_ROUNDS, PARTIAL_ROUNDS};
    use crate::backend::wrapper::bls12_381::poseidon_constants as shipped;

    assert_eq!(
        round_numbers::<FrBls>(),
        (FULL_ROUNDS as u64, PARTIAL_ROUNDS as u64)
    );
    let params = generate_params::<FrBls>(FULL_ROUNDS, PARTIAL_ROUNDS);
    let o = optimize(&params);
    assert_eq!(
        o.c,
        *shipped::C_CONSTANTS,
        "C table differs; regenerate the constants"
    );
    assert_eq!(
        o.s,
        *shipped::S_CONSTANTS,
        "S table differs; regenerate the constants"
    );
    assert_eq!(
        o.m,
        *shipped::M_MATRIX,
        "M matrix differs; regenerate the constants"
    );
    assert_eq!(
        o.p,
        *shipped::P_MATRIX,
        "P matrix differs; regenerate the constants"
    );

    for input in test_states::<FrBls>() {
        let mut expected = input;
        reference_permutation(&params, &mut expected);
        let mut actual = input;
        permutation(&mut actual);
        assert_eq!(expected, actual);
    }
}

/// Raw (textbook) parameters as the reference `generate_params_poseidon.sage` prints them:
/// round constants in generation order and the MDS matrix, as hex. Used to cross-check this
/// generator against the reference script, which also runs the MDS security checks
/// (algorithm_1/2/3) and redraws the matrix until they pass: if its final matrix equals
/// ours, the first candidate (the one used here) passed them.
fn raw_params_json<F: PrimeField>(params: &Params<F>) -> serde_json::Value {
    let hex = |x: &F| format!("{:#x}", to_big(x));
    serde_json::json!({
        "modulus": format!("{:#x}", modulus::<F>()),
        "r_f": params.r_f,
        "r_p": params.r_p,
        "round_constants": params.round_constants.iter().flatten().map(hex).collect::<Vec<_>>(),
        "mds": params.mds.iter().map(|row| row.iter().map(hex).collect::<Vec<_>>()).collect::<Vec<_>>(),
    })
}

/// With POSEIDON_RAW_PARAMS_OUT_DIR set, writes poseidon_raw_{bn254,bls12_381}.json.
#[test]
fn export_raw_params() {
    let bn254 = raw_params_json(&generate_params::<FrBn>(8, 56));
    let (r_f, r_p) = round_numbers::<FrBls>();
    let bls = raw_params_json(&generate_params::<FrBls>(r_f as usize, r_p as usize));
    assert_eq!(
        bn254["round_constants"].as_array().unwrap().len(),
        64 * WIDTH
    );
    assert_eq!(
        bls["round_constants"].as_array().unwrap().len(),
        (r_f + r_p) as usize * WIDTH
    );

    if let Ok(dir) = std::env::var("POSEIDON_RAW_PARAMS_OUT_DIR") {
        for (name, value) in [("bn254", bn254), ("bls12_381", bls)] {
            let path = std::path::Path::new(&dir).join(format!("poseidon_raw_{name}.json"));
            std::fs::write(&path, serde_json::to_string_pretty(&value).unwrap()).unwrap();
            println!("wrote {}", path.display());
        }
    }
}
