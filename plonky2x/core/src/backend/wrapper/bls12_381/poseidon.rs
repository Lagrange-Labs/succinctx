//! Poseidon over the BLS12-381 scalar field: same instance shape as the BN254 one
//! (t = 4, x^5, R_F = 8, R_P = 56), with constants from `poseidon_params.rs`.

use super::fr::Fr;
use super::poseidon_constants::{C_CONSTANTS, M_MATRIX, P_MATRIX, S_CONSTANTS};
use crate::backend::wrapper::poseidon_optimized::{permute, PoseidonTables, WIDTH};

pub const FULL_ROUNDS: usize = 8;
pub const PARTIAL_ROUNDS: usize = 56;

pub type PoseidonState = [Fr; WIDTH];

pub fn permutation(state: &mut PoseidonState) {
    let tables = PoseidonTables {
        full_rounds: FULL_ROUNDS,
        partial_rounds: PARTIAL_ROUNDS,
        c: &C_CONSTANTS,
        s: &S_CONSTANTS,
        m: &M_MATRIX,
        p: &P_MATRIX,
    };
    permute(&tables, state);
}

#[cfg(test)]
mod tests {
    use anyhow::Result;
    use plonky2::field::types::{Field, Sample};
    use plonky2::hash::merkle_proofs::verify_merkle_proof_to_cap;
    use plonky2::hash::merkle_tree::MerkleTree;
    use plonky2::iop::witness::{PartialWitness, WitnessWrite};
    use plonky2::plonk::circuit_builder::CircuitBuilder;
    use plonky2::plonk::circuit_data::CircuitConfig;
    use plonky2::plonk::config::GenericConfig;

    use crate::backend::wrapper::plonky2_config::PoseidonBLS12381GoldilocksConfig;

    const D: usize = 2;
    type C = PoseidonBLS12381GoldilocksConfig;
    type F = <C as GenericConfig<D>>::F;
    type H = <C as GenericConfig<D>>::Hasher;

    fn verify_all_leaves(log_n: usize, cap_height: usize) -> Result<()> {
        let leaves: Vec<Vec<F>> = (0..1 << log_n).map(|_| F::rand_vec(7)).collect();
        let tree = MerkleTree::<F, H>::new(leaves.clone(), cap_height);
        for (i, leaf) in leaves.into_iter().enumerate() {
            verify_merkle_proof_to_cap(leaf, i, &tree.cap, &tree.prove(i))?;
        }
        Ok(())
    }

    #[test]
    fn merkle_trees() -> Result<()> {
        verify_all_leaves(8, 1)?;
        verify_all_leaves(8, 8)
    }

    #[test]
    #[should_panic]
    fn merkle_cap_height_too_big() {
        let leaves: Vec<Vec<F>> = (0..1 << 4).map(|_| F::rand_vec(7)).collect();
        let _ = MerkleTree::<F, H>::new(leaves, 5);
    }

    /// End to end: a Plonky2 proof whose outer hash (FRI Merkle caps, transcript) is Poseidon
    /// over BLS12-381 proves and verifies.
    #[test]
    fn prove_and_verify_with_bls12_381_config() -> Result<()> {
        let mut builder = CircuitBuilder::<F, D>::new(CircuitConfig::standard_recursion_config());
        let x = builder.add_virtual_target();
        let mut acc = x;
        for _ in 0..64 {
            acc = builder.mul_add(acc, x, x);
        }
        builder.register_public_input(x);
        builder.register_public_input(acc);
        let data = builder.build::<C>();

        let mut pw = PartialWitness::new();
        let _ = pw.set_target(x, F::from_canonical_u64(3));
        let proof = data.prove(pw)?;
        data.verify(proof)
    }
}
