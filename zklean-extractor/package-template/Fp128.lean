import MathLib

/-!
  # The Fp128 (`Prime128Offset6A23801F`) scalar prime field
-/

namespace Fp128

@[reducible]
def scalarFieldSize : Nat :=
  340282366920938463463374607429987500001

abbrev ScalarField := ZMod scalarFieldSize

theorem ScalarField_is_prime : Nat.Prime scalarFieldSize := by sorry

instance : Fact (Nat.Prime scalarFieldSize) := ⟨ScalarField_is_prime⟩

instance : Field ScalarField := ZMod.instField scalarFieldSize

end Fp128
