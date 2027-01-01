# Dory

> **Deprecated:** Dory (over both BN254 and BLS12-381) is deprecated and scheduled for removal in [a16z/jolt#2675](https://github.com/a16z/jolt/issues/2675). The December 30, 2026 USG Follow-Up Joint Statement on Post-Quantum Cryptography (ODNI, ONCD, NSA, CISA, and NIST) advises immediate mitigation of pairing-based cryptography and deprecation of elliptic curves below 384 bits, alongside NIST's accelerated transition schedule ("Accelerating Cryptographic Algorithm Transition Timelines"). Jolt is migrating to prove exclusively with the post-quantum [Akita](./akita.md) lattice PCS and Whiteout zero knowledge. This chapter documents the legacy pairing-based backend for existing callers.

Dory is Jolt's default elliptic curve [polynomial commitment backend](./appendix/pcs.md). It uses pairings over BN254 and its scalar field, or over BLS12-381 with the `bls12-381` Cargo feature. It is based on the scheme described in [Lee21](https://eprint.iacr.org/2020/1274) and implemented in the [`a16z/dory`](https://github.com/a16z/dory/) repository. Jolt also supports the lattice-based [Akita](./akita.md) backend.

Dory supports both ordinary proofs and zero-knowledge proofs via [BlindFold](./blindfold.md), selected with the `zk` Cargo feature. The matrix layout, group operations, and homomorphic batching described in this chapter apply to Dory.

## Background: AFGHO commitments

Dory uses a pairing-inner-product commitment to vectors of group elements, based on the structure-preserving commitment scheme of [Abe-Fuchsbauer-Groth-Haralambiev-Ohkubo, 2010](https://doi.org/10.1007/978-3-642-14623-7_12) (AFGHO).

Work over bilinear groups $(G_1, G_2, G_T, e)$, and write the group operations additively. Given a vector of source-group elements $\mathbf{x} = (x_1, \dots, x_n) \in G_1^n$ and public generators $\Gamma_2 = (g_2^{(1)}, \dots, g_2^{(n)}) \in G_2^n$, the core commitment is the pairing inner product:

$$
C = \langle \mathbf{x}, \Gamma_2 \rangle
  = \sum_{i=1}^{n} e\!\left(x_i,\; g_2^{(i)}\right) \in G_T
$$

The construction is symmetric: vectors in $G_2^n$ can be committed with generators in $G_1^n$. A hiding version additionally adds a random multiple of a fixed target-group element, for example $r \cdot e(H_1, H_2)$.

The important property for Dory is **additive homomorphism**. Since pairing is bilinear, commitments to source-group vectors can be linearly combined in $G_T$:

$$
\langle a\mathbf{x} + b\mathbf{y}, \Gamma_2 \rangle
  = a \cdot \langle \mathbf{x}, \Gamma_2 \rangle
  + b \cdot \langle \mathbf{y}, \Gamma_2 \rangle
$$

For scalar polynomial coefficients, Dory first commits each row of coefficients into a $G_1$ element. Those row commitments then form the source-group vector that is committed with the AFGHO pairing-inner-product commitment. This is the two-tier structure that gives Dory both small commitments and efficient [batched openings](./optimizations/batched-openings.md).

## How Dory works

### Matrix layout

Dory views a multilinear polynomial with $N = 2^n$ coefficients as a $2^\nu \times 2^\sigma$ matrix, where $\nu + \sigma = n$. Concretely, the coefficient vector is arranged into rows of length $2^\sigma$, and the commitment proceeds in two tiers:

1. **Tier 1 (row commitments):** For each row $i$, compute a $G_1$ element:

$$
C_1^{(i)} = \sum_{j=1}^{2^\sigma} v_{i,j} \cdot g_1^{(j)}
$$

2. **Tier 2 (final commitment):** Combine the row commitments with $G_2$ generators via pairing:

$$
C = \sum_{i=1}^{2^\nu} e\!\left(C_1^{(i)},\; g_2^{(i)}\right) \in G_T
$$

The final commitment is a single $G_T$ element. The tier-1 row commitments are retained as a *hint* for the opening proof.

### Opening proofs

To prove that a committed polynomial evaluates to a claimed value $y$ at a point $\mathbf{r} \in \mathbb{F}^n$, Dory runs a reduction protocol. The point $\mathbf{r}$ is split into "row" and "column" components according to the matrix layout, and an inner-product argument (derived from the AFGHO structure) is used to prove the claimed evaluation. The proof has $O(\log n)$ group elements and can be verified with a constant number of pairings.

### Setup

Dory requires a universal reference string (URS) consisting of generators in $G_1$ and $G_2$. This URS is **transparent**: it is generated deterministically from a seed (using a hash-based PRG) with no trusted setup ceremony. Crucially, the URS has **sublinear size** in the polynomial length. Specifically, for a polynomial of length $N = 2^n$, the URS contains $O(2^{n/2}) = O(\sqrt{N})$ generators rather than $O(N)$, because the two-tier structure only needs generators for rows and columns independently.

## Why Dory?

Jolt's [Twist and Shout](./twist-shout.md) protocol requires the prover to commit to **one-hot polynomials**: vectors over $\{0, 1\}^{K^{1/c} \cdot T}$ with at most one nonzero entry per block of $K^{1/c}$ consecutive entries. These arise from representing memory-access addresses in one-hot form (see [Twist and Shout: one-hot polynomials](./twist-shout.md#one-hot-polynomials)).

These polynomials have two special properties that a PCS should exploit:

1. **Boolean coefficients.** Every coefficient is either 0 or 1. A PCS that charges "per field element" wastes work: each full-width field multiplication (254 bits over BN254, 255 over BLS12-381) is doing the job of a single bit.
2. **Extreme sparsity.** Out of $K \cdot T$ coefficients, at most $T$ are nonzero.

Dory is well-suited to Jolt because of three properties:

### Sublinear key size

For a polynomial of length $N$, Dory's URS contains $O(\sqrt{N})$ group elements, compared to $O(N)$ for schemes like HyperKZG. This matters in Jolt because the one-hot polynomials can be very long ($K^{1/c} \cdot T$ coefficients, where $K$ is the address-space size and $T$ is the number of execution cycles).

### Pay-per-bit commitment costs

In the tier-1 step, each row commitment is computed via a multi-scalar multiplication (MSM). Dory (as implemented in Jolt) uses a `SmallScalar` trait that dispatches to specialized MSM routines for small coefficient types (booleans, `u8`, `u16`, etc.). When the coefficients are Boolean, the MSM reduces to a **subset sum** of generators &mdash; no scalar multiplications are needed at all. For small integer coefficients (e.g. `u8`), the MSM uses windowed methods with windows as small as 1--8 bits, rather than the full-width windows needed for arbitrary field elements.

The result is that committing to a polynomial whose coefficients are $b$-bit integers costs roughly $b/254$ times as much (over BN254) as committing to the same-length polynomial with arbitrary field-element coefficients. We call this **pay-per-bit** commitment cost.

### Efficient one-hot commitment

For one-hot polynomials specifically, Jolt further exploits the sparsity structure. Rather than running a full MSM over each row (most of whose entries are zero), the prover groups the nonzero indices by address and uses **batch $G_1$ additions**. Since each execution cycle contributes exactly one nonzero entry across all $K$ addresses, the cost of committing to a one-hot polynomial of length $K^{1/c} \cdot T$ is proportional to $T$ group additions rather than $K^{1/c} \cdot T$ MSM operations.

### Additive homomorphism

Because Dory commitments live in $G_T$ and are additively homomorphic, Jolt can batch-open many committed polynomials at a common point by taking a random linear combination (RLC) of the commitments. The verifier combines commitments (which are cheap $G_T$ operations), and the prover combines the underlying polynomials and produces a single opening proof. This is used throughout Jolt's [batched opening proof](./architecture/opening-proof.md) to amortize the cost of opening dozens of committed polynomials.

## Streaming commitment

In Jolt, witness polynomials can be committed in a **streaming** fashion: rather than materializing the entire polynomial in memory and then committing, the prover generates coefficients one row at a time during witness generation and immediately computes the tier-1 row commitment for that row. After all rows have been processed, a single tier-2 aggregation step produces the final $G_T$ commitment. This keeps memory usage proportional to $O(2^\sigma) = O(\sqrt{K^{1/c} \cdot T})$ (a single row) rather than $O(N)$ (the entire polynomial/matrix).

## Implementation

The Jolt adapter lives in `crates/jolt-dory/` and wraps the [`a16z/dory`](https://github.com/a16z/dory/) library. `scheme.rs` implements commitments and openings, `streaming.rs` implements trace streaming and the one-hot fast path, and `routines.rs` contains Jolt's low-level group operations. The generic PCS interface lives in `crates/jolt-openings/`; the Jolt prover assembles the final batch in `crates/jolt-prover/src/dory/stages/stage8.rs`.
