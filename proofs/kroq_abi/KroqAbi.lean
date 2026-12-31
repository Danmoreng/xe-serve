-- SPDX-License-Identifier: Apache-2.0
-- Copyright 2026 xe-serve contributors
--
-- Machine-checked Lean 4 proofs for KroQ KRQ1 / KRZ1 / variable_bucket_slab /
-- xefitq_v4 wire-format, bit-packing, alignment, and partition invariants.
-- Zero Mathlib dependency; zero `sorry`; zero custom axioms.

namespace KroqAbi

/-! ## 1. Bresenham 1/16 Fractional Schedule (`n16 ∈ [12..96]`) -/

def minN16 : Nat := 12
def maxN16 : Nat := 96
def inlineMinN16 : Nat := 24
def inlineMaxN16 : Nat := 87
def sentinelN16 : Nat := 0xFF
def pairMaxN16 : Nat := 36
def b18MinN16 : Nat := 48
def tileLen : Nat := 256

def bresenhamExtra (p j : Nat) : Nat :=
  ((j + 1) * p) / 16 - (j * p) / 16

def bresenhamMask16 (p : Nat) : Nat :=
  let q := p % 16
  (List.range 16).foldl (fun acc j =>
    if bresenhamExtra q j ≠ 0 then acc ||| (1 <<< j) else acc) 0

def stepBits (n16 t : Nat) : Nat :=
  n16 / 16 + bresenhamExtra (n16 % 16) (t % 16)

def endBitAt (n16 t : Nat) : Nat :=
  let ka := n16 / 16
  let p := n16 % 16
  (t + 1) * ka + (t / 16) * p + (((t % 16) + 1) * p) / 16

def startBitAt (n16 t : Nat) : Nat :=
  if t == 0 then 0 else endBitAt n16 (t - 1)

def prefixSum (n16 : Nat) : Nat → Nat
  | 0 => stepBits n16 0
  | t + 1 => prefixSum n16 t + stepBits n16 (t + 1)

theorem bresenhamExtra_le_one (p j : Nat) (hp : p < 16) : bresenhamExtra p j ≤ 1 := by
  unfold bresenhamExtra
  have hmul : (j + 1) * p = j * p + p := Nat.succ_mul j p
  have hle : (j * p + p) / 16 ≤ (j * p + 16) / 16 :=
    Nat.div_le_div_right (by omega)
  have hadd : (j * p + 16) / 16 = j * p / 16 + 1 :=
    Nat.add_div_right (j * p) (by omega)
  omega

theorem bresenhamExtra_zero (p : Nat) (hp : p < 16) : bresenhamExtra p 0 = 0 := by
  unfold bresenhamExtra
  simp [Nat.div_eq_of_lt hp]

theorem bresenhamExtra_sum16 (p : Nat) (hp : p < 16) :
    ((List.range 16).map (bresenhamExtra p)).sum = p := by
  have h : ∀ p : Fin 16, ((List.range 16).map (bresenhamExtra p.val)).sum = p.val := by
    decide
  exact h ⟨p, hp⟩

/-- Bit 0 of `bresenhamMask16 p` is always 0 for all `p < 16`. -/
theorem bresenhamMask16_even (p : Nat) (hp : p < 16) : bresenhamMask16 p % 2 = 0 := by
  have h : ∀ q : Fin 16, bresenhamMask16 q.val % 2 = 0 := by decide
  exact h ⟨p, hp⟩

/-- Valid v4.1 masks never collide with the legacy v4.0 `frac == 1` sentinel. -/
theorem bresenhamMask16_ne_one (p : Nat) (hp : p < 16) : bresenhamMask16 p ≠ 1 := by
  have h := bresenhamMask16_even p hp
  omega

/-- Canonical `p = 6` mask is `0xA4A4`, explicitly ruling out typo `0xA92A`. -/
theorem bresenhamMask16_p6_eq : bresenhamMask16 6 = 0xA4A4 := by decide
theorem bresenhamMask16_p6_ne_typo : bresenhamMask16 6 ≠ 0xA92A := by decide

/-- Exhaustive check of all 16 Bresenham masks matching C++ `xefitq_v4_bresenham_mask16`. -/
theorem bresenhamMask16_table :
    (List.range 16).map bresenhamMask16 =
      [0x0000, 0x8000, 0x8080, 0x8420, 0x8888, 0x9248, 0xA4A4, 0xAA54,
       0xAAAA, 0xD5AA, 0xDADA, 0xEDB6, 0xEEEE, 0xFBDE, 0xFEFE, 0xFFFE] := by
  decide

private theorem endBitAt_succ_eq (n16 t : Nat) :
    endBitAt n16 (t + 1) = endBitAt n16 t + stepBits n16 (t + 1) := by
  unfold endBitAt stepBits bresenhamExtra
  dsimp only
  have hp : n16 % 16 < 16 := Nat.mod_lt n16 (by omega)
  have h_le : (((t + 1) % 16) * (n16 % 16)) / 16 ≤ (((t + 1) % 16 + 1) * (n16 % 16)) / 16 :=
    Nat.div_le_div_right (Nat.mul_le_mul_right (n16 % 16) (Nat.le_succ _))
  have hka : (t + 1 + 1) * (n16 / 16) = (t + 1) * (n16 / 16) + n16 / 16 :=
    Nat.succ_mul (t + 1) (n16 / 16)
  by_cases hwrap : t % 16 = 15
  · have ht1_mod : (t + 1) % 16 = 0 := by omega
    have ht1_div : (t + 1) / 16 = t / 16 + 1 := by omega
    have ht_step : ((t % 16 + 1) * (n16 % 16)) / 16 = n16 % 16 := by
      rw [hwrap]
      exact Nat.mul_div_cancel_left (n16 % 16) (by omega : 0 < 16)
    have hdiv_succ : (t / 16 + 1) * (n16 % 16) = (t / 16) * (n16 % 16) + n16 % 16 :=
      Nat.succ_mul (t / 16) (n16 % 16)
    have hp0 : (1 * (n16 % 16)) / 16 = 0 := by simp [Nat.div_eq_of_lt hp]
    rw [ht1_mod, ht1_div, ht_step, hdiv_succ, hka]
    simp
    omega
  · have ht1_mod : (t + 1) % 16 = t % 16 + 1 := by omega
    have ht1_div : (t + 1) / 16 = t / 16 := by omega
    rw [ht1_mod] at h_le
    rw [ht1_mod, ht1_div, hka]
    omega

/-- Exact identity between closed-form `endBitAt` and cumulative sum of `stepBits`. -/
theorem endBitAt_eq_prefixSum (n16 t : Nat) :
    prefixSum n16 t = endBitAt n16 t := by
  induction t with
  | zero =>
    unfold prefixSum stepBits endBitAt bresenhamExtra
    simp
  | succ t ih =>
    unfold prefixSum
    rw [ih, endBitAt_succ_eq]

/-- Total packed bits across a 256-step tile equals `16 * n16` (`n16` uint16 words). -/
theorem tile_total_bits (n16 : Nat) : endBitAt n16 255 = 16 * n16 := by
  unfold endBitAt
  dsimp only
  have h1 : (255 : Nat) / 16 = 15 := by decide
  have h2 : (255 : Nat) % 16 = 15 := by decide
  rw [h1, h2]
  have hdiv : 16 * (n16 % 16) / 16 = n16 % 16 := Nat.mul_div_cancel_left _ (by omega)
  have hdm : 16 * (n16 / 16) + n16 % 16 = n16 := Nat.div_add_mod n16 16
  omega

/-- Every 16-step Bresenham cycle sums to exactly `n16` bits. -/
theorem cycle_bits_eq_n16 (n16 : Nat) :
    ((List.range 16).map (stepBits n16)).sum = n16 := by
  have hsplit : ∀ xs : List Nat,
      (xs.map (fun j => n16 / 16 + bresenhamExtra (n16 % 16) (j % 16))).sum =
      xs.length * (n16 / 16) + (xs.map (fun j => bresenhamExtra (n16 % 16) (j % 16))).sum := by
    intro xs
    induction xs with
    | nil => simp
    | cons x xs ih =>
      simp only [List.map_cons, List.sum_cons, List.length_cons, ih, Nat.succ_mul]
      omega
  have hmap : (List.range 16).map (fun j => bresenhamExtra (n16 % 16) (j % 16)) =
              (List.range 16).map (bresenhamExtra (n16 % 16)) := by
    apply List.map_congr_left
    intro j hj
    rw [Nat.mod_eq_of_lt (List.mem_range.mp hj)]
  unfold stepBits
  rw [hsplit, hmap]
  have hlen : (List.range 16).length = 16 := by decide
  rw [hlen, bresenhamExtra_sum16 (n16 % 16) (Nat.mod_lt n16 (by omega))]
  exact Nat.div_add_mod n16 16

/-- Consecutive step intervals `[startBitAt t, endBitAt t)` are contiguous and non-overlapping. -/
theorem step_intervals_contiguous (n16 t : Nat) :
    endBitAt n16 t = startBitAt n16 (t + 1) := by
  unfold startBitAt
  simp

theorem step_intervals_ordered (n16 t : Nat) :
    startBitAt n16 t ≤ endBitAt n16 t := by
  cases t with
  | zero =>
    unfold startBitAt
    exact Nat.zero_le _
  | succ t =>
    rw [← step_intervals_contiguous, endBitAt_succ_eq]
    exact Nat.le_add_right _ _

/-- For `n16 ≥ 16`, every single trellis step emits strictly positive bits (`≥ 1`). -/
theorem step_bits_pos_ge16 (n16 t : Nat) (h : 16 ≤ n16) : 1 ≤ stepBits n16 t := by
  unfold stepBits
  omega

/-! ## 2. 1-Byte KRQ1 Wire Descriptor Bijection & `0xFF` Sentinel Disjointness -/

def validInlinePair (cb n16 : Nat) : Bool :=
  cb ≤ 3 && inlineMinN16 ≤ n16 && n16 ≤ inlineMaxN16 && !(cb == 3 && n16 > pairMaxN16)

def encodeXftqByte (cb n16 : Nat) : Option Nat :=
  if validInlinePair cb n16 then
    some ((cb &&& 0x3) ||| ((n16 - inlineMinN16) <<< 2))
  else
    none

def decodeXftqByte (b : Nat) : Option (Nat × Nat) :=
  if b ≥ 256 then none
  else
    let cid := b &&& 0x3
    let n16 := inlineMinN16 + (b >>> 2)
    if cid == 3 && n16 > pairMaxN16 then none
    else some (cid, n16)

private theorem validInlinePair_bounds (cb n16 : Nat) (hvalid : validInlinePair cb n16 = true) :
    cb < 4 ∧ n16 < 97 := by
  unfold validInlinePair inlineMaxN16 at hvalid
  simp only [Bool.and_eq_true, decide_eq_true_eq] at hvalid
  omega

theorem encodeXftqByte_decode_roundtrip (cb n16 : Nat) (hvalid : validInlinePair cb n16 = true) :
    (encodeXftqByte cb n16).bind decodeXftqByte = some (cb, n16) := by
  have hcheck : ∀ c : Fin 4, ∀ n : Fin 97,
      validInlinePair c.val n.val = true →
      (encodeXftqByte c.val n.val).bind decodeXftqByte = some (c.val, n.val) := by
    decide
  obtain ⟨hcb, hn⟩ := validInlinePair_bounds cb n16 hvalid
  exact hcheck ⟨cb, hcb⟩ ⟨n16, hn⟩ hvalid

def decodeEncodeOk (b : Nat) : Bool :=
  match decodeXftqByte b with
  | some (cb, n16) => encodeXftqByte cb n16 == some b
  | none => true

theorem decodeXftqByte_encode_roundtrip (b : Nat) (hb : b < 256) :
    match decodeXftqByte b with
    | some (cb, n16) => encodeXftqByte cb n16 = some b
    | none => True := by
  unfold decodeXftqByte
  have hge : ¬ (b ≥ 256) := by omega
  simp only [hge, ↓reduceIte]
  have hcid_eq : b &&& 0x3 = b % 4 := by
    have : (0x3 : Nat) = 2 ^ 2 - 1 := by decide
    rw [this, Nat.and_two_pow_sub_one_eq_mod]
  have hsh_eq : b >>> 2 = b / 4 := Nat.shiftRight_eq_div_pow b 2
  rw [hcid_eq, hsh_eq]
  by_cases hforb : (b % 4 == 3 && inlineMinN16 + b / 4 > pairMaxN16) = true
  · simp [hforb]
  · simp only [hforb, Bool.false_eq_true, ↓reduceIte]
    unfold encodeXftqByte validInlinePair
    have hnot : (b % 4 == 3 && inlineMinN16 + b / 4 > pairMaxN16) = false :=
      Bool.eq_false_iff.mpr hforb
    have hle3 : b % 4 ≤ 3 := by omega
    have hmin : inlineMinN16 ≤ inlineMinN16 + b / 4 := Nat.le_add_right _ _
    have hmax : inlineMinN16 + b / 4 ≤ inlineMaxN16 := by
      unfold inlineMinN16 inlineMaxN16; omega
    have hval : (decide (b % 4 ≤ 3) && decide (inlineMinN16 ≤ inlineMinN16 + b / 4) &&
        decide (inlineMinN16 + b / 4 ≤ inlineMaxN16) &&
        !(b % 4 == 3 && inlineMinN16 + b / 4 > pairMaxN16)) = true := by
      simp [hle3, hmin, hmax, hnot]
    simp only [hval, ↓reduceIte, Option.some.injEq]
    have hsub : inlineMinN16 + b / 4 - inlineMinN16 = b / 4 := Nat.add_sub_cancel_left _ _
    have hcid_idem : (b % 4) &&& 0x3 = b &&& 0x3 := by
      have h3 : (0x3 : Nat) = 2 ^ 2 - 1 := by decide
      rw [h3, Nat.and_two_pow_sub_one_eq_mod, Nat.and_two_pow_sub_one_eq_mod, Nat.mod_mod]
    rw [hsub, hcid_idem]
    apply Nat.eq_of_testBit_eq
    intro i
    simp only [Nat.testBit_or, Nat.testBit_shiftLeft]
    have h3m : (0x3 : Nat).testBit i = decide (i < 2) := by
      by_cases hi : i < 2
      · have : ∀ k : Fin 2, (0x3 : Nat).testBit k.val = true := by decide
        simp [hi, this ⟨i, hi⟩]
      · have hf : (0x3 : Nat).testBit i = false := by
          apply Nat.testBit_lt_two_pow
          calc (0x3 : Nat) < 2 ^ 2 := by decide
            _ ≤ 2 ^ i := Nat.pow_le_pow_right (by omega) (by omega)
        simp [hi, hf]
    rw [Nat.testBit_and]
    by_cases hi : i < 2
    · have hnot2 : ¬ (2 ≤ i) := by omega
      simp [h3m, hi, hnot2]
    · have hsh : (b / 4).testBit (i - 2) = b.testBit i := by
        rw [← Nat.shiftRight_eq_div_pow b 2, Nat.testBit_shiftRight]
        congr 1; omega
      have hge2 : 2 ≤ i := by omega
      simp [h3m, hi, hge2, hsh]

/-- Crucial wire-format theorem: because `(XePairV4, n16 > 36)` is forbidden,
    `0xFF` sentinel NEVER collides with any valid inline descriptor byte. -/
theorem sentinel_0xFF_disjoint (cb n16 : Nat) (hvalid : validInlinePair cb n16 = true) :
    encodeXftqByte cb n16 ≠ some sentinelN16 := by
  have hcheck : ∀ c : Fin 4, ∀ n : Fin 97,
      validInlinePair c.val n.val = true →
      encodeXftqByte c.val n.val ≠ some sentinelN16 := by
    decide
  obtain ⟨hcb, hn⟩ := validInlinePair_bounds cb n16 hvalid
  exact hcheck ⟨cb, hcb⟩ ⟨n16, hn⟩ hvalid

theorem sentinel_0xFF_decodes_none : decodeXftqByte sentinelN16 = none := by decide

/-- `[12..23]`, `[24..87]`, `[88..96]` partition `[12..96]` with zero overlap and zero gaps. -/
theorem n16_domain_partition (n16 : Nat) :
    (minN16 ≤ n16 ∧ n16 ≤ maxN16) ↔
      ((12 ≤ n16 ∧ n16 ≤ 23) ∨ (24 ≤ n16 ∧ n16 ≤ 87) ∨ (88 ≤ n16 ∧ n16 ≤ 96)) := by
  unfold minN16 maxN16
  omega

private theorem testBit_0xFFFF_ge16 (k : Nat) (hk : 16 ≤ k) : (0xFFFF : Nat).testBit k = false := by
  apply Nat.testBit_lt_two_pow
  calc (0xFFFF : Nat) < 2 ^ 16 := by decide
    _ ≤ 2 ^ k := Nat.pow_le_pow_right (by omega) hk

theorem krq1_flags_pack_roundtrip (low desc : Nat) (hdesc : desc < 256) :
    let packed := (low &&& 0xFFFF) ||| (desc <<< 16)
    (packed &&& 0xFFFF) = (low &&& 0xFFFF) ∧ ((packed >>> 16) &&& 0xFF) = desc := by
  dsimp only
  constructor
  · apply Nat.eq_of_testBit_eq
    intro i
    simp only [Nat.testBit_and, Nat.testBit_or, Nat.testBit_shiftLeft]
    by_cases hi : i < 16
    · have hnot : ¬ (16 ≤ i) := by omega
      simp [hnot]
    · have hf := testBit_0xFFFF_ge16 i (by omega)
      simp [hf]
  · apply Nat.eq_of_testBit_eq
    intro i
    simp only [Nat.testBit_and, Nat.testBit_shiftRight, Nat.testBit_or, Nat.testBit_shiftLeft]
    by_cases hi : i < 8
    · have h0xFF : (0xFF : Nat).testBit i = true := by
        have : ∀ k : Fin 8, (0xFF : Nat).testBit k.val = true := by decide
        exact this ⟨i, hi⟩
      have hf := testBit_0xFFFF_ge16 (16 + i) (by omega)
      have hsub : 16 + i - 16 = i := by omega
      simp [h0xFF, hf, hsub]
    · have h0xFF : (0xFF : Nat).testBit i = false := by
        apply Nat.testBit_lt_two_pow
        calc (0xFF : Nat) < 2 ^ 8 := by decide
          _ ≤ 2 ^ i := Nat.pow_le_pow_right (by omega) (by omega)
      have hd : desc.testBit i = false := by
        apply Nat.testBit_lt_two_pow
        calc desc < 2 ^ 8 := hdesc
          _ ≤ 2 ^ i := Nat.pow_le_pow_right (by omega) (by omega)
      simp [h0xFF, hd]

/-! ## 3. `variable_bucket_slab` 4 KiB `O_DIRECT` Alignment & Disjointness -/

def moeIoAlign : Nat := 4096

def alignUp4096 (x : Nat) : Nat :=
  ((x + (moeIoAlign - 1)) / moeIoAlign) * moeIoAlign

theorem alignUp4096_dvd (x : Nat) : moeIoAlign ∣ alignUp4096 x := by
  unfold alignUp4096
  exact Nat.dvd_mul_left moeIoAlign _

theorem alignUp4096_ge (x : Nat) : x ≤ alignUp4096 x := by
  unfold alignUp4096 moeIoAlign
  omega

theorem alignUp4096_tight (x : Nat) : alignUp4096 x < x + moeIoAlign := by
  unfold alignUp4096 moeIoAlign
  omega

theorem alignUp4096_idemp (x : Nat) : alignUp4096 (alignUp4096 x) = alignUp4096 x := by
  unfold alignUp4096 moeIoAlign
  omega

theorem alignUp4096_pos (x : Nat) (hx : 0 < x) : 0 < alignUp4096 x := by
  have := alignUp4096_ge x
  omega

/-- Pure specification of `build_variable_odirect_slab` slot placement. -/
def buildVarSlab : List Nat → Nat → List (Nat × Nat)
  | [], _ => []
  | r :: rs, cursor =>
      let s := alignUp4096 r
      (cursor, s) :: buildVarSlab rs (cursor + s)

/-- Total byte extent after placing all raw expert payloads. -/
def varSlabTotal (raws : List Nat) (cursor : Nat) : Nat :=
  match raws with
  | [] => cursor
  | r :: rs => varSlabTotal rs (cursor + alignUp4096 r)

theorem varSlab_length (raws : List Nat) (cursor : Nat) :
    (buildVarSlab raws cursor).length = raws.length := by
  induction raws generalizing cursor with
  | nil => rfl
  | cons r rs ih => simp [buildVarSlab, ih]

theorem varSlab_aligned (raws : List Nat) (cursor : Nat)
    (hcur : moeIoAlign ∣ cursor) :
    ∀ p ∈ buildVarSlab raws cursor, moeIoAlign ∣ p.1 ∧ moeIoAlign ∣ p.2 := by
  induction raws generalizing cursor with
  | nil => simp [buildVarSlab]
  | cons r rs ih =>
    intro p hp
    simp only [buildVarSlab, List.mem_cons] at hp
    cases hp with
    | inl h =>
      subst h
      exact ⟨hcur, alignUp4096_dvd r⟩
    | inr h =>
      exact ih (cursor + alignUp4096 r) (Nat.dvd_add hcur (alignUp4096_dvd r)) p h

theorem varSlab_offsets_ge_cursor (raws : List Nat) (cursor : Nat) :
    ∀ p ∈ buildVarSlab raws cursor, cursor ≤ p.1 := by
  induction raws generalizing cursor with
  | nil => simp [buildVarSlab]
  | cons r rs ih =>
    intro p hp
    simp only [buildVarSlab, List.mem_cons] at hp
    cases hp with
    | inl h => subst h; exact Nat.le_refl _
    | inr h =>
      have := ih (cursor + alignUp4096 r) p h
      omega

theorem varSlab_end_le_total (raws : List Nat) (cursor : Nat) :
    ∀ p ∈ buildVarSlab raws cursor, p.1 + p.2 ≤ varSlabTotal raws cursor := by
  induction raws generalizing cursor with
  | nil => simp [buildVarSlab]
  | cons r rs ih =>
    intro p hp
    simp only [buildVarSlab, List.mem_cons] at hp
    cases hp with
    | inl h =>
      subst h
      have hmono : ∀ (xs : List Nat) (c : Nat), c ≤ varSlabTotal xs c := by
        intro xs
        induction xs with
        | nil => intro c; exact Nat.le_refl _
        | cons x xs ihx =>
          intro c
          simp only [varSlabTotal]
          exact Nat.le_trans (Nat.le_add_right _ _) (ihx _)
      exact hmono rs (cursor + alignUp4096 r)
    | inr h =>
      exact ih (cursor + alignUp4096 r) p h

/-- Pairwise disjointness: for every `i < j`, slot `i` ends at or before slot `j` begins. -/
theorem varSlab_disjoint_pairwise (raws : List Nat) (cursor : Nat) :
    (buildVarSlab raws cursor).Pairwise (fun a b => a.1 + a.2 ≤ b.1) := by
  induction raws generalizing cursor with
  | nil => simp [buildVarSlab]
  | cons r rs ih =>
    simp only [buildVarSlab, List.pairwise_cons]
    constructor
    · intro b hb
      exact varSlab_offsets_ge_cursor rs (cursor + alignUp4096 r) b hb
    · exact ih (cursor + alignUp4096 r)

theorem varSlab_total_eq_sum (raws : List Nat) (cursor : Nat) :
    varSlabTotal raws cursor = cursor + (raws.map alignUp4096).sum := by
  induction raws generalizing cursor with
  | nil => simp [varSlabTotal]
  | cons r rs ih =>
    simp only [varSlabTotal, List.map_cons, List.sum_cons, ih]
    omega

/-! ## 4. `KRZ1` Zipf `lm_head` Block-Prefix & Partition Completeness -/

def numBlocks (vocabSize blockSize : Nat) : Nat :=
  if blockSize == 0 then 0
  else if vocabSize == 0 then 0
  else 1 + (vocabSize - 1) / blockSize

theorem numBlocks_covers (V B : Nat) (hB : 0 < B) : V ≤ numBlocks V B * B := by
  unfold numBlocks
  by_cases hV : V = 0
  · subst hV; simp
  · have hBz : (B == 0) = false := by simp; omega
    have hVz : (V == 0) = false := by simp [hV]
    simp only [hBz, hVz, Bool.false_eq_true, ↓reduceIte]
    have hmul : (1 + (V - 1) / B) * B = B + B * ((V - 1) / B) := by
      rw [Nat.add_mul, Nat.one_mul, Nat.mul_comm ((V - 1) / B) B]
    rw [hmul]
    have hdm : B * ((V - 1) / B) + (V - 1) % B = V - 1 := Nat.div_add_mod (V - 1) B
    have hlt : (V - 1) % B < B := Nat.mod_lt (V - 1) hB
    omega

theorem numBlocks_minimal (V B : Nat) (hV : 0 < V) (hB : 0 < B) :
    (numBlocks V B - 1) * B < V := by
  unfold numBlocks
  have hBz : (B == 0) = false := beq_eq_false_iff_ne.mpr (by omega)
  have hVz : (V == 0) = false := beq_eq_false_iff_ne.mpr (by omega)
  simp only [hBz, hVz, Bool.false_eq_true, ↓reduceIte]
  have hsub : 1 + (V - 1) / B - 1 = (V - 1) / B := Nat.add_sub_cancel_left 1 _
  rw [hsub, Nat.mul_comm]
  have hdm : B * ((V - 1) / B) + (V - 1) % B = V - 1 := Nat.div_add_mod (V - 1) B
  omega

def nibbleBytes (V : Nat) : Nat := (V + 1) / 2

theorem nibbleBytes_covers (V : Nat) : V ≤ 2 * nibbleBytes V ∧ 2 * nibbleBytes V ≤ V + 1 := by
  unfold nibbleBytes
  omega

def countTier (tiers : List Nat) (t : Nat) : Nat :=
  tiers.count t

def sumCounts (T : Nat) (tiers : List Nat) : Nat :=
  ((List.range T).map (countTier tiers)).sum

private theorem sum_map_add {α : Type} (ys : List α) (f g : α → Nat) :
    (ys.map (fun a => f a + g a)).sum = (ys.map f).sum + (ys.map g).sum := by
  induction ys with
  | nil => simp
  | cons y ys ih =>
    simp only [List.map_cons, List.sum_cons, ih]
    omega

private theorem count_sum_range_cons (T x : Nat) (xs : List Nat) (hx : x < T) :
    ((List.range T).map (fun t => (x :: xs).count t)).sum =
    1 + ((List.range T).map (fun t => xs.count t)).sum := by
  have hfn : (fun t => (x :: xs).count t) =
             (fun t => (if x = t then 1 else 0) + xs.count t) := by
    funext t
    rw [List.count_cons]
    by_cases h : x = t
    · subst h; simp; omega
    · have hb : (x == t) = false := by simp [h]
      simp [h, hb]
  rw [hfn, sum_map_add]
  have hind : ∀ n : Nat,
      ((List.range n).map (fun t => if x = t then 1 else 0)).sum =
      if x < n then 1 else 0 := by
    intro n
    induction n with
    | zero => simp
    | succ n ih =>
      rw [List.range_succ, List.map_append, List.sum_append, ih]
      simp only [List.map_singleton, List.sum_singleton]
      by_cases h1 : x < n
      · have h2 : x ≠ n := by omega
        have h3 : x < n + 1 := by omega
        simp [h1, h2, h3]
      · by_cases h2 : x = n
        · subst h2; simp
        · have h3 : ¬ (x < n + 1) := by omega
          simp [h1, h2, h3]
  rw [hind T]
  simp [hx]

/-- Partition completeness: summing per-tier row counts over `[0, T)` equals `vocab_size`. -/
theorem sumCounts_eq_length (T : Nat) (tiers : List Nat)
    (hvalid : ∀ t ∈ tiers, t < T) :
    sumCounts T tiers = tiers.length := by
  induction tiers with
  | nil =>
    unfold sumCounts countTier
    have hzero : ∀ ys : List Nat, (ys.map (fun _ => 0)).sum = 0 := by
      intro ys
      induction ys with
      | nil => rfl
      | cons _ _ ih => simp [ih]
    simpa using hzero (List.range T)
  | cons x xs ih =>
    unfold sumCounts countTier
    have hx : x < T := hvalid x (List.mem_cons_self ..)
    have hxs : ∀ t ∈ xs, t < T := fun t ht => hvalid t (List.mem_cons_of_mem x ht)
    rw [count_sum_range_cons T x xs hx]
    have := ih hxs
    unfold sumCounts countTier at this
    simp [List.length_cons, this]
    omega

/-- Prefix + intra-block count equals exact global count before `tok`, proving
    O(1) `lookup_row(tok)` matches full linear scan for every `block_size > 0`. -/
private theorem take_add_eq {α : Type} (xs : List α) (m n : Nat) :
    xs.take (m + n) = xs.take m ++ (xs.drop m).take n := by
  induction m generalizing xs with
  | zero => simp
  | succ m ih =>
    cases xs with
    | nil => simp
    | cons x xs =>
      have hsucc : m + 1 + n = (m + n) + 1 := by omega
      rw [hsucc]
      simp [ih]

theorem prefix_plus_local_eq_global (tiers : List Nat) (tok B t : Nat) (_hB : 0 < B) :
    let blkStart := (tok / B) * B
    (tiers.take blkStart).count t + ((tiers.drop blkStart).take (tok - blkStart)).count t =
      (tiers.take tok).count t := by
  simp only
  have hle : (tok / B) * B ≤ tok := Nat.div_mul_le_self tok B
  have hdecomp : tiers.take tok =
      tiers.take ((tok / B) * B) ++ (tiers.drop ((tok / B) * B)).take (tok - (tok / B) * B) := by
    have hsum : (tok / B) * B + (tok - (tok / B) * B) = tok := Nat.add_sub_of_le hle
    have htake := take_add_eq tiers ((tok / B) * B) (tok - (tok / B) * B)
    rwa [hsum] at htake
  rw [hdecomp, List.count_append]

/-! ## 5. `bsum` Masking Equivalence & FP16 Bias Bounds -/

def mul1Mult : Nat := 0x83DCD12D

def bsum (state stateBits : Nat) : Nat :=
  let masked := state % (1 <<< stateBits)
  let p := (masked * mul1Mult) % (1 <<< 32)
  (p &&& 0xFF) + ((p >>> 8) &&& 0xFF) + ((p >>> 16) &&& 0xFF) + ((p >>> 24) &&& 0xFF)

theorem bsum16_mask_equiv (s : Nat) : bsum (s % 65536) 16 = bsum s 16 := by
  unfold bsum
  have hpow : 1 <<< 16 = 65536 := by decide
  rw [hpow, Nat.mod_mod]

theorem bsum18_mask_equiv (s : Nat) : bsum (s % 262144) 18 = bsum s 18 := by
  unfold bsum
  have hpow : 1 <<< 18 = 262144 := by decide
  rw [hpow, Nat.mod_mod]

private theorem and_0xFF_le (x : Nat) : x &&& 0xFF ≤ 255 := by
  rw [Nat.and_comm]
  exact Nat.and_le_left

theorem bsum_le_1020 (state stateBits : Nat) : bsum state stateBits ≤ 1020 := by
  unfold bsum
  dsimp only
  have h0 := and_0xFF_le ((state % (1 <<< stateBits) * mul1Mult) % (1 <<< 32))
  have h1 := and_0xFF_le (((state % (1 <<< stateBits) * mul1Mult) % (1 <<< 32)) >>> 8)
  have h2 := and_0xFF_le (((state % (1 <<< stateBits) * mul1Mult) % (1 <<< 32)) >>> 16)
  have h3 := and_0xFF_le (((state % (1 <<< stateBits) * mul1Mult) % (1 <<< 32)) >>> 24)
  omega

/-- Biased `0x6400 + bsum` lies strictly in `[0x6400, 0x67FC]` (normal FP16 `[1024, 2044]`). -/
theorem bsum_bias_6400_bounds (state stateBits : Nat) :
    0x6400 ≤ 0x6400 + bsum state stateBits ∧ 0x6400 + bsum state stateBits ≤ 0x67FC := by
  have h := bsum_le_1020 state stateBits
  omega

/-! ## 6. 16×16 Tensor-Core Permutation `perm_a` Bijection (algebraic inverse proof) -/

def permA (idx : Nat) : Nat :=
  let t := idx / 8
  let j := idx % 8
  let r0 := (t &&& 3) * 2
  let c0 := t >>> 2
  let r := r0 + (if j % 4 < 2 then 0 else 8) + (j % 2)
  let c := if j < 4 then c0 else c0 + 8
  r * 16 + c

def permAInv (pos : Nat) : Nat :=
  let r := pos / 16
  let c := pos % 16
  let r0 := (r % 8) / 2
  let c0 := c % 8
  let t := c0 * 4 + r0
  let j := (if c < 8 then 0 else 4) + (if r < 8 then 0 else 2) + (r % 2)
  t * 8 + j

theorem permA_range (idx : Nat) (h : idx < 256) : permA idx < 256 := by
  unfold permA
  dsimp only
  have hand : (idx / 8) &&& 3 = (idx / 8) % 4 := by
    have : (3 : Nat) = 2 ^ 2 - 1 := by decide
    rw [this, Nat.and_two_pow_sub_one_eq_mod]
  have hshr : (idx / 8) >>> 2 = (idx / 8) / 4 := Nat.shiftRight_eq_div_pow _ _
  rw [hand, hshr]
  split <;> split <;> omega

theorem permAInv_range (pos : Nat) (_h : pos < 256) : permAInv pos < 256 := by
  unfold permAInv
  dsimp only
  split <;> split <;> omega

private theorem nat_and_3 (x : Nat) : x &&& 3 = x % 4 := by
  have : (3 : Nat) = 2 ^ 2 - 1 := by decide
  rw [this, Nat.and_two_pow_sub_one_eq_mod]

private theorem permA_coords (idx : Nat) (h : idx < 256) :
    let t := idx / 8
    let j := idx % 8
    let r := (t % 4) * 2 + (if j % 4 < 2 then 0 else 8) + (j % 2)
    let c := (if j < 4 then 0 else 8) + (t / 4)
    permA idx = r * 16 + c ∧ r < 16 ∧ c < 16 := by
  unfold permA
  dsimp only
  rw [nat_and_3, Nat.shiftRight_eq_div_pow]
  have ht : idx / 8 < 32 := by omega
  have hj : idx % 8 < 8 := by omega
  refine ⟨?_, ?_, ?_⟩
  · split <;> split <;> omega
  · split <;> omega
  · split <;> omega

private theorem permA_left_inv_aux (t j : Nat) (ht : t < 32) (hj : j < 8) :
    let r := (t % 4) * 2 + (if j % 4 < 2 then 0 else 8) + j % 2
    let c := (if j < 4 then 0 else 8) + t / 4
    permAInv (r * 16 + c) = t * 8 + j := by
  intro r c
  unfold permAInv
  dsimp only
  have hr_lt : r < 16 := by
    by_cases h2 : j % 4 < 2 <;> simp only [r, h2, ↓reduceIte] <;> omega
  have hc_lt : c < 16 := by
    by_cases h4 : j < 4 <;> simp only [c, h4, ↓reduceIte] <;> omega
  have hdiv16 : (r * 16 + c) / 16 = r := by omega
  have hmod16 : (r * 16 + c) % 16 = c := by omega
  rw [hdiv16, hmod16]
  have hr0 : (r % 8) / 2 = t % 4 := by
    by_cases h2 : j % 4 < 2 <;> simp only [r, h2, ↓reduceIte] <;> omega
  have hc0 : c % 8 = t / 4 := by
    by_cases h4 : j < 4 <;> simp only [c, h4, ↓reduceIte] <;> omega
  have hclt8 : (if c < 8 then 0 else 4) = (if j < 4 then 0 else 4) := by
    by_cases h4 : j < 4 <;> simp only [c, h4, ↓reduceIte] <;> split <;> omega
  have hrlt8 : (if r < 8 then 0 else 2) = (if j % 4 < 2 then 0 else 2) := by
    by_cases h2 : j % 4 < 2 <;> simp only [r, h2, ↓reduceIte] <;> split <;> omega
  have hrp : r % 2 = j % 2 := by
    by_cases h2 : j % 4 < 2 <;> simp only [r, h2, ↓reduceIte] <;> omega
  rw [hr0, hc0, hclt8, hrlt8, hrp]
  by_cases h4 : j < 4 <;> by_cases h2 : j % 4 < 2 <;> simp only [h4, h2, ↓reduceIte] <;> omega

theorem permA_left_inv (idx : Nat) (h : idx < 256) : permAInv (permA idx) = idx := by
  obtain ⟨hperm, _, _⟩ := permA_coords idx h
  rw [hperm, permA_left_inv_aux (idx / 8) (idx % 8) (by omega) (by omega)]
  omega

private theorem permA_right_inv_aux (r c : Nat) (hr : r < 16) (hc : c < 16) :
    let t := (c % 8) * 4 + (r % 8) / 2
    let j := (if c < 8 then 0 else 4) + (if r < 8 then 0 else 2) + r % 2
    permA (t * 8 + j) = r * 16 + c := by
  intro t j
  have hj_lt : j < 8 := by
    by_cases h1 : c < 8 <;> by_cases h2 : r < 8 <;> simp only [j, h1, h2, ↓reduceIte] <;> omega
  have ht_lt : t < 32 := by omega
  obtain ⟨hperm, _, _⟩ := permA_coords (t * 8 + j) (by omega)
  rw [hperm]
  have hdiv8 : (t * 8 + j) / 8 = t := by omega
  have hmod8 : (t * 8 + j) % 8 = j := by omega
  rw [hdiv8, hmod8]
  have ht_mod4 : t % 4 = (r % 8) / 2 := by omega
  have ht_div4 : t / 4 = c % 8 := by omega
  have hj_p : j % 2 = r % 2 := by
    by_cases h1 : c < 8 <;> by_cases h2 : r < 8 <;> simp only [j, h1, h2, ↓reduceIte] <;> omega
  have hj_r : (if j % 4 < 2 then 0 else 8) = (if r < 8 then 0 else 8) := by
    by_cases h1 : c < 8 <;> by_cases h2 : r < 8 <;> simp only [j, h1, h2, ↓reduceIte] <;> split <;> omega
  have hj_c : (if j < 4 then 0 else 8) = (if c < 8 then 0 else 8) := by
    by_cases h1 : c < 8 <;> by_cases h2 : r < 8 <;> simp only [j, h1, h2, ↓reduceIte] <;> split <;> omega
  rw [ht_mod4, ht_div4, hj_p, hj_r, hj_c]
  by_cases h1 : c < 8 <;> by_cases h2 : r < 8 <;> simp only [h1, h2, ↓reduceIte] <;> omega

theorem permA_right_inv (pos : Nat) (h : pos < 256) : permA (permAInv pos) = pos := by
  unfold permAInv
  dsimp only
  rw [permA_right_inv_aux (pos / 16) (pos % 16) (by omega) (by omega)]
  omega

end KroqAbi

#print axioms KroqAbi.bresenhamMask16_even
#print axioms KroqAbi.bresenhamMask16_p6_eq
#print axioms KroqAbi.bresenhamMask16_p6_ne_typo
#print axioms KroqAbi.endBitAt_eq_prefixSum
#print axioms KroqAbi.tile_total_bits
#print axioms KroqAbi.cycle_bits_eq_n16
#print axioms KroqAbi.step_intervals_contiguous
#print axioms KroqAbi.step_intervals_ordered
#print axioms KroqAbi.encodeXftqByte_decode_roundtrip
#print axioms KroqAbi.decodeXftqByte_encode_roundtrip
#print axioms KroqAbi.sentinel_0xFF_disjoint
#print axioms KroqAbi.krq1_flags_pack_roundtrip
#print axioms KroqAbi.varSlab_aligned
#print axioms KroqAbi.varSlab_disjoint_pairwise
#print axioms KroqAbi.varSlab_total_eq_sum
#print axioms KroqAbi.numBlocks_covers
#print axioms KroqAbi.numBlocks_minimal
#print axioms KroqAbi.sumCounts_eq_length
#print axioms KroqAbi.prefix_plus_local_eq_global
#print axioms KroqAbi.bsum16_mask_equiv
#print axioms KroqAbi.bsum18_mask_equiv
#print axioms KroqAbi.bsum_bias_6400_bounds
#print axioms KroqAbi.permA_range
#print axioms KroqAbi.permA_left_inv
#print axioms KroqAbi.permA_right_inv
