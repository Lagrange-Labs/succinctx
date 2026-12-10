//! Cross-language test vectors for the Poseidon hash used by the Groth16 wrapper layer.
//!
//! The wrapper circuit's Merkle caps, Merkle paths and circuit digest are hashed with
//! [`PoseidonWrapperHash`] on the Rust side and recomputed in-circuit by
//! `gnark-plonky2-verifier/poseidon` on the Go side. The two implementations must agree bit for
//! bit, or every wrapped proof fails to verify.
//!
//! This module exports deterministic vectors for every supported field (BN254, BLS12-381),
//! covering every hasher entry point the wrapper relies on, so the Go side can check its chips:
//!
//! ```sh
//! POSEIDON_VECTORS_OUT_DIR=/abs/dir \
//!     cargo test -p plonky2x --lib poseidon_crosscheck -- --nocapture
//! ```
//!
//! writes `poseidon_crosscheck_bn254.json` and `poseidon_crosscheck_bls12381.json`.

use ff::{Field as _, PrimeField};
use num::BigUint;
use plonky2::field::goldilocks_field::GoldilocksField;
use plonky2::field::types::{Field, Field64, PrimeField64};
use plonky2::plonk::config::{GenericHashOut, Hasher};
use serde::Serialize;

use crate::backend::wrapper::plonky2_config::{
    Bls12381, Bn254, PoseidonWrapperHash, PoseidonWrapperHashOut, WrapperField,
};
use crate::backend::wrapper::poseidon_optimized::WIDTH;

type F = GoldilocksField;

/// Bumped whenever the vector layout changes, so a stale fixture is rejected loudly.
const FORMAT_VERSION: u32 = 1;

#[derive(Serialize)]
struct Vectors {
    format_version: u32,
    /// Decimal modulus of the field the vectors were generated over.
    field_modulus: String,
    permutation: Vec<PermutationCase>,
    hash_no_pad: Vec<HashCase>,
    hash_or_noop: Vec<HashCase>,
    two_to_one: Vec<TwoToOneCase>,
    to_vec: Vec<ToVecCase>,
}

#[derive(Serialize)]
struct PermutationCase {
    input: Vec<String>,
    output: Vec<String>,
}

#[derive(Serialize)]
struct HashCase {
    input: Vec<u64>,
    output: String,
}

#[derive(Serialize)]
struct TwoToOneCase {
    left: String,
    right: String,
    output: String,
}

#[derive(Serialize)]
struct ToVecCase {
    input: String,
    output: Vec<u64>,
}

/// SplitMix64: tiny, dependency-free and stable, so regenerating the vectors is
/// reproducible regardless of `rand` version.
struct SplitMix64(u64);

impl SplitMix64 {
    fn next(&mut self) -> u64 {
        self.0 = self.0.wrapping_add(0x9E37_79B9_7F4A_7C15);
        let mut z = self.0;
        z = (z ^ (z >> 30)).wrapping_mul(0xBF58_476D_1CE4_E5B9);
        z = (z ^ (z >> 27)).wrapping_mul(0x94D0_49BB_1331_11EB);
        z ^ (z >> 31)
    }

    /// A canonical Goldilocks element.
    fn goldilocks(&mut self) -> u64 {
        self.next() % F::ORDER
    }

    /// A uniformly-ish distributed field element.
    fn fr<Fr: PrimeField>(&mut self) -> Fr {
        let mut bytes = [0u8; 64];
        for chunk in bytes.chunks_mut(8) {
            chunk.copy_from_slice(&self.next().to_le_bytes());
        }
        big_to_fr(&(BigUint::from_bytes_le(&bytes) % modulus::<Fr>()))
    }
}

fn modulus<Fr: PrimeField>() -> BigUint {
    let hex = Fr::MODULUS.trim_start_matches("0x");
    BigUint::parse_bytes(hex.as_bytes(), 16).expect("MODULUS is valid hex")
}

fn fr_to_dec<Fr: PrimeField>(x: &Fr) -> String {
    BigUint::from_bytes_le(x.to_repr().as_ref()).to_str_radix(10)
}

fn big_to_fr<Fr: PrimeField>(x: &BigUint) -> Fr {
    Fr::from_str_vartime(&x.to_str_radix(10)).expect("value is reduced mod r")
}

fn goldilocks_vec(raw: &[u64]) -> Vec<F> {
    raw.iter().map(|&x| F::from_canonical_u64(x)).collect()
}

/// Field elements that stress carries and reductions, plus pseudo-random ones.
fn interesting_frs<Fr: PrimeField>(rng: &mut SplitMix64) -> Vec<Fr> {
    let minus_one = Fr::ZERO - Fr::ONE;
    let two_pow_64 = big_to_fr(&(BigUint::from(1u8) << 64));
    let two_pow_192 = big_to_fr(&(BigUint::from(1u8) << 192));
    let mut v = vec![
        Fr::ZERO,
        Fr::ONE,
        minus_one,
        minus_one - Fr::ONE,
        two_pow_64,
        two_pow_192,
    ];
    v.extend((0..6).map(|_| rng.fr::<Fr>()));
    v
}

/// Goldilocks inputs: edge values (0, 1, p-1, 2^63) first, then pseudo-random fill.
fn goldilocks_inputs(rng: &mut SplitMix64, len: usize) -> Vec<u64> {
    const EDGES: [u64; 4] = [0, 1, F::ORDER - 1, 1 << 63];
    (0..len)
        .map(|i| EDGES.get(i).copied().unwrap_or_else(|| rng.goldilocks()))
        .collect()
}

fn generate<W: WrapperField>() -> Vectors {
    type H<W> = PoseidonWrapperHash<W>;
    let hash_out = |value: W::Fr| PoseidonWrapperHashOut::<F, W>::new(value);

    let mut rng = SplitMix64(0x5EED_B254_0000_0001);
    let frs = interesting_frs::<W::Fr>(&mut rng);

    // Raw permutation: zero, small, all-(r-1), and pseudo-random states.
    let zero = W::Fr::ZERO;
    let mut perm_inputs: Vec<[W::Fr; WIDTH]> = vec![
        [zero; WIDTH],
        [zero, W::Fr::ONE, W::Fr::from(2), W::Fr::from(3)],
        [zero - W::Fr::ONE; WIDTH],
    ];
    perm_inputs.extend((0..5).map(|_| std::array::from_fn(|_| rng.fr::<W::Fr>())));
    let permutation = perm_inputs
        .into_iter()
        .map(|input| {
            let mut state = input;
            W::permute(&mut state);
            PermutationCase {
                input: input.iter().map(fr_to_dec).collect(),
                output: state.iter().map(fr_to_dec).collect(),
            }
        })
        .collect();

    // hash_no_pad absorbs RATE * 3 = 9 Goldilocks elements per permutation and only
    // overwrites the state slots it has input for. Lengths around the 3- and
    // 9-element boundaries exercise partial packing and partial absorption.
    let no_pad_lens = [
        0, 1, 2, 3, 4, 5, 8, 9, 10, 11, 12, 17, 18, 19, 26, 27, 28, 64,
    ];
    let hash_no_pad = no_pad_lens
        .iter()
        .map(|&len| {
            let input = goldilocks_inputs(&mut rng, len);
            HashCase {
                output: fr_to_dec(&H::<W>::hash_no_pad(&goldilocks_vec(&input)).value),
                input,
            }
        })
        .collect();

    // hash_or_noop packs inputs of <= 3 elements directly and hashes longer ones.
    let or_noop_lens = [0, 1, 2, 3, 4, 9, 10];
    let hash_or_noop = or_noop_lens
        .iter()
        .map(|&len| {
            let input = goldilocks_inputs(&mut rng, len);
            HashCase {
                output: fr_to_dec(&H::<W>::hash_or_noop(&goldilocks_vec(&input)).value),
                input,
            }
        })
        .collect();

    // two_to_one is the Merkle-path compression step.
    let two_to_one = frs
        .iter()
        .zip(frs.iter().rev())
        .map(|(l, r)| TwoToOneCase {
            left: fr_to_dec(l),
            right: fr_to_dec(r),
            output: fr_to_dec(&H::<W>::two_to_one(hash_out(*l), hash_out(*r)).value),
        })
        .collect();

    // to_vec is how the Fiat-Shamir challenger absorbs a hash (caps, circuit digest).
    // Rust splits 32 LE bytes into 7-byte chunks; Go splits the field's bits into
    // 56-bit chunks. They agree only while the element count and values line up.
    let to_vec = frs
        .iter()
        .map(|x| ToVecCase {
            input: fr_to_dec(x),
            output: GenericHashOut::<F>::to_vec(&hash_out(*x))
                .iter()
                .map(|e| e.to_canonical_u64())
                .collect(),
        })
        .collect();

    Vectors {
        format_version: FORMAT_VERSION,
        field_modulus: modulus::<W::Fr>().to_str_radix(10),
        permutation,
        hash_no_pad,
        hash_or_noop,
        two_to_one,
        to_vec,
    }
}

fn export(name: &str, vectors: &Vectors) {
    match std::env::var("POSEIDON_VECTORS_OUT_DIR") {
        Ok(dir) => {
            let path = std::path::Path::new(&dir).join(format!("poseidon_crosscheck_{name}.json"));
            let json = serde_json::to_string_pretty(vectors).unwrap();
            std::fs::write(&path, json + "\n").unwrap();
            println!(
                "wrote {name} Poseidon cross-check vectors to {}",
                path.display()
            );
        }
        Err(_) => {
            println!("POSEIDON_VECTORS_OUT_DIR not set; {name} vectors generated but not written")
        }
    }
}

#[test]
fn export_poseidon_vectors_bn254() {
    let vectors = generate::<Bn254>();

    // Anchor against the known answers already checked in gnark-plonky2-verifier's
    // `TestPoseidonBN254`, so a broken generator can't silently emit garbage.
    assert_eq!(
        vectors.permutation[0].output[0],
        "5317387130258456662214331362918410991734007599705406860481038345552731150762"
    );
    assert_eq!(
        vectors.permutation[1].output[0],
        "6542985608222806190361240322586112750744169038454362455181422643027100751666"
    );
    export("bn254", &vectors);
}

/// No external known answers exist for this instance; its permutation is checked against the
/// textbook Poseidon in `poseidon_params::bls12_381_params`.
#[test]
fn export_poseidon_vectors_bls12381() {
    let vectors = generate::<Bls12381>();
    assert_eq!(
        vectors.field_modulus,
        "52435875175126190479447740508185965837690552500527637822603658699938581184513"
    );
    export("bls12381", &vectors);
}
