//! Groth16 wrapper support over the BLS12-381 scalar field, alongside the BN254 version in
//! the parent module. Only the field and its Poseidon instance live here; the hasher and
//! Plonky2 config are shared with BN254 (see `plonky2_config.rs`).

pub mod fr;
pub mod poseidon;
pub mod poseidon_constants;
