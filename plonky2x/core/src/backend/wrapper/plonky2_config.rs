//! Plonky2 configs whose outer hasher is Poseidon over a pairing-friendly curve's scalar field,
//! so the Groth16 wrapper circuit can recompute Merkle caps and the circuit digest natively.
//!
//! The hasher is generic over [`WrapperField`]; `PoseidonBN128*` and `PoseidonBLS12381*` are
//! the two instances. Both pack 3 Goldilocks elements per field element and absorb a hash into
//! the Fiat-Shamir transcript as 7-byte chunks, matching gnark-plonky2-verifier's chips.

use core::fmt;
use std::error::Error;
use std::fmt::Debug;
use std::marker::PhantomData;

use ff::{Field as ff_Field, PrimeField};
use num::BigUint;
use plonky2::field::extension::quadratic::QuadraticExtension;
use plonky2::field::goldilocks_field::GoldilocksField;
use plonky2::field::types::Field;
use plonky2::hash::hash_types::RichField;
use plonky2::hash::poseidon::{PoseidonHash, PoseidonPermutation};
use plonky2::plonk::config::{GenericConfig, GenericHashOut, Hasher};
use serde::de::Visitor;
use serde::{Deserialize, Deserializer, Serialize, Serializer};

use crate::backend::wrapper::bls12_381;
use crate::backend::wrapper::poseidon_bn128::{permution, GOLDILOCKS_ELEMENTS, RATE};
use crate::backend::wrapper::poseidon_optimized::WIDTH;
use crate::backend::wrapper::utils::Fr;

/// A scalar field the Groth16 wrapper can be compiled over, with its Poseidon permutation.
///
/// `Fr` must have a 32-byte little-endian representation: hashes are serialized, packed and
/// split into transcript chunks byte-wise, exactly like the Go side does.
pub trait WrapperField:
    Debug + Copy + Clone + Eq + PartialEq + Send + Sync + Serialize + 'static
{
    type Fr: PrimeField;
    /// Used in (de)serialization error messages.
    const NAME: &'static str;
    fn permute(state: &mut [Self::Fr; WIDTH]);
}

/// The BN254 scalar field (a.k.a. BN128).
#[derive(Debug, Copy, Clone, Eq, PartialEq, Serialize)]
pub struct Bn254;

impl WrapperField for Bn254 {
    type Fr = Fr;
    const NAME: &'static str = "BN128";
    fn permute(state: &mut [Fr; WIDTH]) {
        permution(state);
    }
}

/// The BLS12-381 scalar field.
#[derive(Debug, Copy, Clone, Eq, PartialEq, Serialize)]
pub struct Bls12381;

impl WrapperField for Bls12381 {
    type Fr = bls12_381::fr::Fr;
    const NAME: &'static str = "BLS12-381";
    fn permute(state: &mut [bls12_381::fr::Fr; WIDTH]) {
        bls12_381::poseidon::permutation(state);
    }
}

/// Configuration using Poseidon BN128 over the Goldilocks field.
#[derive(Debug, Copy, Clone, Eq, PartialEq, Serialize)]
pub struct PoseidonBN128GoldilocksConfig;
impl GenericConfig<2> for PoseidonBN128GoldilocksConfig {
    type F = GoldilocksField;
    type FE = QuadraticExtension<Self::F>;
    type Hasher = PoseidonBN128Hash;
    type InnerHasher = PoseidonHash;
}

/// Configuration using Poseidon over the BLS12-381 scalar field, over the Goldilocks field.
#[derive(Debug, Copy, Clone, Eq, PartialEq, Serialize)]
pub struct PoseidonBLS12381GoldilocksConfig;
impl GenericConfig<2> for PoseidonBLS12381GoldilocksConfig {
    type F = GoldilocksField;
    type FE = QuadraticExtension<Self::F>;
    type Hasher = PoseidonBLS12381Hash;
    type InnerHasher = PoseidonHash;
}

pub type PoseidonBN128HashOut<F> = PoseidonWrapperHashOut<F, Bn254>;
pub type PoseidonBN128Hash = PoseidonWrapperHash<Bn254>;
pub type PoseidonBLS12381HashOut<F> = PoseidonWrapperHashOut<F, Bls12381>;
pub type PoseidonBLS12381Hash = PoseidonWrapperHash<Bls12381>;

#[derive(Copy, Clone, Debug, Eq, PartialEq)]
pub struct PoseidonWrapperHashOut<F: Field, W: WrapperField> {
    pub value: W::Fr,
    _phantom: PhantomData<(F, W)>,
}

impl<F: Field, W: WrapperField> PoseidonWrapperHashOut<F, W> {
    pub fn new(value: W::Fr) -> Self {
        Self {
            value,
            _phantom: PhantomData,
        }
    }
}

/// `W::Fr` from up to 32 little-endian bytes. Panics if the value is not canonical.
fn fr_from_le_bytes<W: WrapperField>(bytes: &[u8]) -> W::Fr {
    let mut repr = <W::Fr as PrimeField>::Repr::default();
    repr.as_mut()[..bytes.len()].copy_from_slice(bytes);
    Option::from(W::Fr::from_repr(repr)).expect("bytes are not a canonical field element")
}

fn hash_out_to_bytes<F: Field, W: WrapperField>(hash: PoseidonWrapperHashOut<F, W>) -> Vec<u8> {
    hash.value.to_repr().as_ref().to_vec()
}

impl<F: RichField, W: WrapperField> GenericHashOut<F> for PoseidonWrapperHashOut<F, W> {
    fn to_bytes(&self) -> Vec<u8> {
        hash_out_to_bytes(*self)
    }

    fn from_bytes(bytes: &[u8]) -> Self {
        assert_eq!(bytes.len(), 32);
        Self::new(fr_from_le_bytes::<W>(bytes))
    }

    fn to_vec(&self) -> Vec<F> {
        let bytes = hash_out_to_bytes(*self);
        bytes
            // Chunks of 7 bytes since 8 bytes would allow collisions.
            .chunks(7)
            .map(|bytes| {
                let mut arr = [0; 8];
                arr[..bytes.len()].copy_from_slice(bytes);
                F::from_canonical_u64(u64::from_le_bytes(arr))
            })
            .collect()
    }
}

impl<F: RichField, W: WrapperField> Serialize for PoseidonWrapperHashOut<F, W> {
    fn serialize<S>(&self, serializer: S) -> Result<S::Ok, S::Error>
    where
        S: Serializer,
    {
        // Output the hash as a bigint string.
        let big_int = BigUint::from_bytes_le(self.value.to_repr().as_ref());
        serializer.serialize_str(big_int.to_str_radix(10).as_str())
    }
}

impl<'de, F: RichField, W: WrapperField> Deserialize<'de> for PoseidonWrapperHashOut<F, W> {
    fn deserialize<D>(deserializer: D) -> Result<Self, D::Error>
    where
        D: Deserializer<'de>,
    {
        struct HashOutVisitor(&'static str);

        impl<'a> Visitor<'a> for HashOutVisitor {
            type Value = String;

            fn expecting(&self, formatter: &mut fmt::Formatter) -> fmt::Result {
                write!(
                    formatter,
                    "a string with integer value within {} scalar field",
                    self.0
                )
            }

            fn visit_str<E>(self, v: &str) -> Result<Self::Value, E>
            where
                E: Error,
            {
                Ok(v.to_string())
            }
        }

        let deserialized_str = deserializer
            .deserialize_str(HashOutVisitor(W::NAME))
            .unwrap();
        let big_int = BigUint::parse_bytes(deserialized_str.as_bytes(), 10).unwrap();
        Ok(Self::new(fr_from_le_bytes::<W>(&big_int.to_bytes_le())))
    }
}

#[derive(Copy, Clone, Debug, Eq, PartialEq)]
pub struct PoseidonWrapperHash<W: WrapperField>(PhantomData<W>);

impl<F: RichField, W: WrapperField> Hasher<F> for PoseidonWrapperHash<W> {
    const HASH_SIZE: usize = 32; // Hash output is 4 limbs of u64
    type Hash = PoseidonWrapperHashOut<F, W>;
    type Permutation = PoseidonPermutation<F>;

    fn hash_no_pad(input: &[F]) -> Self::Hash {
        let mut state = [W::Fr::ZERO; WIDTH];

        for rate_chunk in input.chunks(RATE * 3) {
            for (j, chunk) in rate_chunk.chunks(3).enumerate() {
                let bytes: Vec<u8> = chunk
                    .iter()
                    .flat_map(|e| e.to_canonical_u64().to_le_bytes())
                    .collect();
                state[j + 1] = fr_from_le_bytes::<W>(&bytes);
            }
            W::permute(&mut state);
        }

        Self::Hash::new(state[0])
    }

    fn hash_pad(input: &[F]) -> Self::Hash {
        let mut padded_input = input.to_vec();
        padded_input.push(F::ONE);
        while (padded_input.len() + 1) % (RATE * GOLDILOCKS_ELEMENTS) != 0 {
            padded_input.push(F::ZERO);
        }
        padded_input.push(F::ONE);
        Self::hash_no_pad(&padded_input)
    }

    fn hash_or_noop(inputs: &[F]) -> Self::Hash {
        if inputs.len() * 8 <= GOLDILOCKS_ELEMENTS * 8 {
            let mut inputs_bytes = vec![0u8; 32];
            for i in 0..inputs.len() {
                inputs_bytes[i * 8..(i + 1) * 8]
                    .copy_from_slice(&inputs[i].to_canonical_u64().to_le_bytes());
            }
            Self::Hash::from_bytes(&inputs_bytes)
        } else {
            Self::hash_no_pad(inputs)
        }
    }

    fn two_to_one(left: Self::Hash, right: Self::Hash) -> Self::Hash {
        let mut state = [W::Fr::ZERO, W::Fr::ZERO, left.value, right.value];
        W::permute(&mut state);
        Self::Hash::new(state[0])
    }
}

#[cfg(test)]
pub mod tests {
    use super::*;

    #[test]
    fn test_byte_methods() {
        type F = GoldilocksField;

        let fr = Fr::from_str_vartime(
            "11575173631114898451293296430061690731976535592475236587664058405912382527658",
        )
        .unwrap();
        let hash = PoseidonBN128HashOut::<F> {
            value: fr,
            _phantom: PhantomData,
        };

        let bytes = hash.to_bytes();

        let hash_from_bytes = PoseidonBN128HashOut::<F>::from_bytes(&bytes);
        assert_eq!(hash, hash_from_bytes);
    }

    #[test]
    fn test_serialization() {
        let fr = Fr::from_str_vartime(
            "11575173631114898451293296430061690731976535592475236587664058405912382527658",
        )
        .unwrap();
        let hash = PoseidonBN128HashOut::<GoldilocksField> {
            value: fr,
            _phantom: PhantomData,
        };

        let serialized = serde_json::to_string(&hash).unwrap();
        let deserialized: PoseidonBN128HashOut<GoldilocksField> =
            serde_json::from_str(&serialized).unwrap();
        assert_eq!(hash, deserialized);
    }
}
