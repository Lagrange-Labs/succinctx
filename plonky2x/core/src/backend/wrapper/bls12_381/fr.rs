use ff::PrimeField;

/// The BLS12-381 scalar field, i.e. the field the Groth16 wrapper circuit is compiled over
/// when proving on BLS12-381.
#[derive(PrimeField)]
#[PrimeFieldModulus = "52435875175126190479447740508185965837690552500527637822603658699938581184513"]
#[PrimeFieldGenerator = "7"]
#[PrimeFieldReprEndianness = "little"]
pub struct Fr([u64; 4]);
