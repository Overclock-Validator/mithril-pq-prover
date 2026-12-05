import PohWotsPQ.GrostlSbox
import PohWotsPQ.PohAntiReuse
import PohWotsPQ.StarkVerifierSpec

-- Exhaustive `#print axioms` audit across all mechanized theorems in PohWotsPQ
#print axioms PohWotsPQ.StarkVerifierSpec.gruen_q1_recovery
#print axioms PohWotsPQ.StarkVerifierSpec.char2_eq_sq_sum_one
#print axioms PohWotsPQ.StarkVerifierSpec.char2_sbox_linear_expansion_2
#print axioms PohWotsPQ.StarkVerifierSpec.sbox_algebraic_iff_inv
#print axioms PohWotsPQ.StarkVerifierSpec.wots_rlc_completeness
#print axioms PohWotsPQ.StarkVerifierSpec.linear_batch_two_point_sound
#print axioms PohWotsPQ.StarkVerifierSpec.votor_otpk_index_injective
#print axioms PohWotsPQ.StarkVerifierSpec.no_consensus_key_reuse
#print axioms PohWotsPQ.StarkVerifierSpec.fullAdder_iff_arith
#print axioms PohWotsPQ.StarkVerifierSpec.rippleCarry_zero_overflow_sound
#print axioms PohWotsPQ.PohAntiReuse.subslot_lane_injective
#print axioms PohWotsPQ.PohAntiReuse.no_leaf_reuse
#print axioms PohWotsPQ.GrostlSbox.sbox_constraint_iff_inv
#print axioms PohWotsPQ.GrostlSbox.grostlSbox_injective
