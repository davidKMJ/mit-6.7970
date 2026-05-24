"""Steerable convolution building blocks for 2D equivariant CNNs.

=== Guided Tour ===

This module implements steerable convolution from scratch, connecting
the representation-theory machinery from the course (irreps, CG
coefficients, change of basis) to a working PyTorch conv layer.

The key idea: an equivariant convolution kernel K(x) at each pixel x
must satisfy  ρ_out(g) K(x) = K(g·x) ρ_in(g)  for all group elements g.
Rather than parameterizing all of K freely (which would break equivariance),
we write K as a linear combination of *basis kernels* that satisfy this
constraint by construction:

    K(x) = Σ_w  w_i · B_i(x)

where each B_i is a precomputed equivariant basis element and w_i is a
learnable scalar weight. The basis elements are built by contracting
Clebsch-Gordan coefficients (which handle the irrep coupling) with
spatial basis functions (which handle the pixel geometry).

Architecture at a glance:
    1. spatial_basis_functions  — find pixel patterns transforming as each irrep
    2. steerable_kernel_basis   — contract CG × spatial → equivariant kernel basis
       (or steerable_kernel_basis_dense — same result via one reduce_tensor_product call)
    3. SteerableConv2d          — nn.Module: learns scalar weights on the basis
    4. norm_activation          — equivariant nonlinearity (ReLU for scalars,
                                  sigmoid-on-norm for non-scalars)

For the theory, see the steerable convolution notes:
    https://symm4ml.mit.edu/notes/steerable-convolution

Two companion notebooks walk through the construction:
    - steerable_tetris_paths.ipynb  — enumerates each CG path explicitly
    - steerable_tetris_dense.ipynb  — uses one reduce_tensor_product call
"""

import numpy as np
import torch
import torch.nn.functional as F

try:  # symm4ml is not installed on the server
    from symm4ml import groups, rep, linalg
except ImportError:
    pass


# =====================================================================
# 1. Spatial basis functions
# =====================================================================
#
# Before we can build equivariant kernels, we need to know how the
# *pixels of the kernel grid* transform under the group. For a 3×3
# kernel under C4 (90° rotations), the 9 pixels get permuted — and
# certain linear combinations of pixels transform as specific irreps.
#
# This is exactly the same "infer_change_of_basis" computation we use
# for decomposing any representation into irreps. Here the
# representation is the pixel permutation rep, and we're finding the
# basis functions (linear combinations of pixels) that transform as
# each irrep.
#
# The output is organized by irrep: for each irrep Γ_i of dimension d_i,
# we get n_copies basis functions, each of which is a d_i × n_pixels
# matrix. The n_copies count is the multiplicity of Γ_i in the pixel
# permutation representation.

def spatial_basis_functions(perm_rep, irreps, tol=1e-8):
    """Find pixel patterns that transform as each irrep under the group.

    This solves  Γ_i(g) · B = B · π(g)  for each irrep Γ_i, where
    π(g) is the pixel permutation representation. Each solution B
    is a spatial basis function: a d_i × n_pixels matrix where d_i
    is the irrep dimension.

    Input:
        perm_rep: np.ndarray [|G|, pixels, pixels] — pixel permutation rep
        irreps: list of np.ndarray [|G|, d_i, d_i] — the group's irreps
    Returns:
        list of np.ndarray [n_copies_i, d_i, pixels] per irrep
    """
    basis = []
    for ir in irreps:
        d = ir.shape[1]
        S = linalg.infer_change_of_basis(ir, perm_rep, tol=tol)
        if S.shape[0] == 0:
            basis.append(np.zeros((0, d, perm_rep.shape[1])))
        else:
            basis.append(S.real)
    return basis


# =====================================================================
# 2. Irrep content specification
# =====================================================================
#
# A "feature" in steerable convolution is not a single scalar — it's a
# vector that transforms as a specific irrep (or a direct sum of irreps).
# For example, under D4 a feature might carry:
#     2 copies of A1 (scalar) + 1 copy of E (2D rotation)
# giving a feature vector of dimension 2·1 + 1·2 = 4.
#
# We specify this as a list of (irrep_index, multiplicity) pairs.
# The functions below convert this spec into slices that tell us
# where each irrep block lives in the concatenated feature vector.

def irrep_content(spec, irreps):
    """Parse an irrep content specification into dimension and slices.

    Input:
        spec: list of (irrep_index, multiplicity) pairs
              e.g. [(0, 2), (4, 1)] = "2 copies of irrep 0 + 1 copy of irrep 4"
        irreps: list of np.ndarray [|G|, d_i, d_i]
    Returns:
        total_dim: int — total feature vector dimension
        slices: list of (start, end, irrep_idx, mul_idx, dim)
                One entry per irrep *copy* (not per irrep type).
    """
    slices = []
    pos = 0
    for irrep_idx, multiplicity in spec:
        d = irreps[irrep_idx].shape[1]
        for m in range(multiplicity):
            slices.append((pos, pos + d, irrep_idx, m, d))
            pos += d
    return pos, slices


def content_norm_slices(spec, irreps):
    """Extract (start, end, dim) slices for use with norm_activation."""
    _, slices = irrep_content(spec, irreps)
    return [(s, e, d) for s, e, _, _, d in slices]


# =====================================================================
# 3. Steerable kernel basis — piecewise path enumeration
# =====================================================================
#
# This is the "paths" approach (see steerable_tetris_paths.ipynb).
# We enumerate every valid coupling:
#     input_irrep ⊗ spatial_irrep → output_irrep
# and for each, contract the CG coefficients with the spatial basis
# function to get one pixel-space kernel basis element.
#
# The "selection rule" is enforced by reduce_tensor_product: if the
# coupling is forbidden (CG is zero), we skip it. Each allowed
# coupling gives one learnable scalar weight.
#
# Why this approach? It's pedagogically clear — you can see each
# individual CG path and understand what it couples. The downside
# is that it requires nested loops over all (in, spatial, out) triples.
# The dense approach (below) avoids this by working in the full
# block-diagonal basis.

def steerable_kernel_basis(irreps, spatial_basis, input_content, output_content):
    """Build equivariant kernel basis by enumerating CG paths.

    For each (input_irrep_copy, spatial_irrep_copy, output_irrep_copy)
    triple, computes the CG coefficient tensor and contracts it with
    the spatial basis function to get one kernel basis element
    B_w[d_out, d_in, pixels].

    Each basis element gets one learnable scalar weight in the conv layer.

    Input:
        irreps: list of np.ndarray [|G|, d_i, d_i] — the group's irreps
        spatial_basis: per-irrep spatial basis from spatial_basis_functions()
        input_content: list of (irrep_idx, multiplicity)
        output_content: list of (irrep_idx, multiplicity)
    Returns:
        basis_elements: list of torch.Tensor [d_out, d_in, pixels]
        path_info: list of dicts with coupling metadata
        n_weights: int — number of learnable scalar weights (= len(basis_elements))
        in_dim: int
        out_dim: int
    """
    in_dim, in_slices = irrep_content(input_content, irreps)
    out_dim, out_slices = irrep_content(output_content, irreps)

    n_pixels = None
    for sb in spatial_basis:
        if sb.shape[0] > 0:
            n_pixels = sb.shape[2]
            break

    basis_elements = []
    path_info = []

    # Triple loop: over all (output_block, input_block, spatial_irrep)
    for out_start, out_end, out_ir_idx, out_mul, out_dim_ir in out_slices:
        for in_start, in_end, in_ir_idx, in_mul, in_dim_ir in in_slices:
            for sp_ir_idx, sp_basis in enumerate(spatial_basis):
                if sp_basis.shape[0] == 0:
                    continue

                # CG: does in_irrep ⊗ spatial_irrep contain out_irrep?
                # reduce_tensor_product returns [n_paths, d_in, d_s, d_out]
                cg = rep.reduce_tensor_product(
                    irreps[in_ir_idx], irreps[sp_ir_idx], irreps[out_ir_idx])
                if cg.shape[0] == 0:
                    continue  # selection rule forbids this coupling

                for path_idx in range(cg.shape[0]):
                    # cg_mat: [d_out, d_in, d_spatial]
                    cg_mat = cg[path_idx].real.transpose(2, 0, 1)
                    for sp_copy in range(sp_basis.shape[0]):
                        sp_func = sp_basis[sp_copy]  # [d_spatial, pixels]

                        # Contract CG with spatial basis → one kernel basis element
                        # 'ois,sp->oip' : (d_out, d_in, d_spatial) × (d_spatial, pixels)
                        #               → (d_out, d_in, pixels)
                        basis_kernel = np.einsum('ois,sp->oip', cg_mat, sp_func)

                        # Place into the full (d_out_total, d_in_total, pixels) shape
                        full_kernel = np.zeros((out_dim, in_dim, n_pixels))
                        full_kernel[out_start:out_end, in_start:in_end, :] = basis_kernel

                        basis_elements.append(
                            torch.tensor(full_kernel, dtype=torch.float32)
                        )
                        path_info.append({
                            'in_irrep': in_ir_idx,
                            'out_irrep': out_ir_idx,
                            'spatial_irrep': sp_ir_idx,
                            'in_mul': in_mul,
                            'out_mul': out_mul,
                            'spatial_copy': sp_copy,
                            'cg_path': path_idx,
                        })

    return basis_elements, path_info, len(basis_elements), in_dim, out_dim


# =====================================================================
# 4. Steerable kernel basis — dense approach
# =====================================================================
#
# This is the "dense" approach (see steerable_tetris_dense.ipynb).
# Instead of looping over individual CG paths, we:
#   1. Build block-diagonal reps for input, output, and spatial content
#   2. Call reduce_tensor_product ONCE on the full block-diagonal reps
#   3. Contract the spatial dimension with the spatial basis functions
#      to get pixel-space kernels
#
# This is mathematically equivalent to the piecewise approach but
# conceptually cleaner: one function call finds ALL equivariant
# solutions at once. The result is an [n_sol, d_out, d_in, pixels]
# array where n_sol is the total number of learnable scalar weights.
#
# Why "dense"? Because reduce_tensor_product works on the full
# (d_in × d_spatial × d_out) tensor product space at once, rather
# than one irrep triple at a time.

def steerable_kernel_basis_dense(irreps, spatial_basis, input_content, output_content):
    """Build equivariant kernel basis via one reduce_tensor_product call.

    Input:
        irreps: list of np.ndarray [|G|, d_i, d_i]
        spatial_basis: list of np.ndarray [n_copies_i, d_i, pixels] per irrep
        input_content: list of (irrep_idx, multiplicity)
        output_content: list of (irrep_idx, multiplicity)
    Returns:
        basis: np.ndarray [n_sol, d_out, d_in, pixels]
        in_dim: int
        out_dim: int
    """
    in_dim, in_slices = irrep_content(input_content, irreps)
    out_dim, out_slices = irrep_content(output_content, irreps)
    n_g = irreps[0].shape[0]

    # Step 1: Build block-diagonal representations
    # Each block corresponds to one copy of one irrep in the content spec.
    rho_in = np.zeros((n_g, in_dim, in_dim))
    for s, e, ir_idx, _, d in in_slices:
        rho_in[:, s:e, s:e] = irreps[ir_idx]

    rho_out = np.zeros((n_g, out_dim, out_dim))
    for s, e, ir_idx, _, d in out_slices:
        rho_out[:, s:e, s:e] = irreps[ir_idx]

    # The spatial rep is built from the spatial basis decomposition:
    # each (irrep, copy) pair contributes one block.
    sp_dim = sum(sb.shape[0] * sb.shape[1] for sb in spatial_basis)
    rho_sp = np.zeros((n_g, sp_dim, sp_dim))
    # S maps from the irrep basis to pixel space: [sp_dim, pixels]
    n_pixels = next(sb.shape[2] for sb in spatial_basis if sb.shape[0] > 0)
    S = np.zeros((sp_dim, n_pixels))
    pos = 0
    for ir_idx, sb in enumerate(spatial_basis):
        d = irreps[ir_idx].shape[1]
        for copy in range(sb.shape[0]):
            rho_sp[:, pos:pos+d, pos:pos+d] = irreps[ir_idx]
            S[pos:pos+d, :] = sb[copy]  # [d, pixels]
            pos += d

    # Step 2: Find ALL equivariant solutions in one call.
    # reduce_tensor_product solves: (rho_in ⊗ rho_sp) Q = Q rho_out
    # Q shape: [n_sol, d_in, sp_dim, d_out]
    Q = rep.reduce_tensor_product(rho_in, rho_sp, rho_out)

    # Step 3: Contract the spatial dimension (irrep basis) with S
    # to convert from irrep-space to pixel-space.
    # Q: [n_sol, d_in, sp_dim, d_out] × S: [sp_dim, pixels]
    # → basis: [n_sol, d_out, d_in, pixels]
    basis = np.einsum('wiso,sp->woip', Q.real, S)

    return basis, in_dim, out_dim


# =====================================================================
# 5. SteerableConv2d — the PyTorch layer
# =====================================================================
#
# This is a standard 2D convolution, but with a twist: instead of
# learning an arbitrary (c_out × c_in × kH × kW) filter, we learn
# scalar weights on the precomputed equivariant basis:
#
#     filter = Σ_w  weight[c_out, c_in, w] · basis[w, d_out, d_in, pixel]
#
# The basis is SHARED across all (c_out, c_in) channel pairs — this
# works because all channels carry the same irrep content. The channel
# dimension is fully connected (every output channel sees every input
# channel), just like a standard conv layer.
#
# The einsum 'abw,wcdp->acbdp' contracts the weight index w with the
# basis, then reshapes (c_out, d_out, c_in, d_in, pixel) into a
# standard (c_out*d_out, c_in*d_in, kH, kW) filter for F.conv2d.

class SteerableConv2d(torch.nn.Module):
    """Steerable 2D convolution layer.

    Stores precomputed equivariant basis as a buffer (not learned).
    Learns one scalar weight per basis element per (c_out, c_in) pair.

    Input:  [batch, c_in,  d_in,  H, W]
    Output: [batch, c_out, d_out, H, W]

    Note: for fixed grids (images), the basis is precomputed once.
    For variable geometry (graphs), this precomputation is not possible
    and one must recompute per forward pass.
    """

    def __init__(self, c_in, c_out, basis_elements, kernel_size, padding=1, init_scale=0.1):
        super().__init__()
        n_basis = len(basis_elements)
        stacked = torch.stack([
            b if isinstance(b, torch.Tensor) else torch.tensor(b, dtype=torch.float32)
            for b in basis_elements
        ])
        self.register_buffer('basis', stacked)
        self.weight = torch.nn.Parameter(torch.randn(c_out, c_in, n_basis) * init_scale)
        self.kernel_size = kernel_size
        self.padding = padding
        self.d_out = int(stacked.shape[1])
        self.d_in = int(stacked.shape[2])

    def forward(self, x):
        batch, c_in, d_in, H, W = x.shape
        kh, kw = self.kernel_size
        c_out = self.weight.shape[0]

        # Contract weights with basis:
        #   weight:  [c_out, c_in, n_basis]
        #   basis:   [n_basis, d_out, d_in, pixels]
        #   result:  [c_out, d_out, c_in, d_in, pixels]
        # The index order 'abw,wcdp->acbdp' interleaves channels and
        # irrep dimensions so that reshape gives the correct layout
        # for F.conv2d: (c_out*d_out, c_in*d_in, kH, kW).
        filters = torch.einsum('abw,wcdp->acbdp', self.weight, self.basis)
        filters = filters.reshape(c_out * self.d_out, c_in * d_in, kh, kw)

        x_flat = x.reshape(batch, c_in * d_in, H, W)
        out = F.conv2d(x_flat, filters, padding=self.padding)
        return out.reshape(batch, c_out, self.d_out, out.shape[2], out.shape[3])


# =====================================================================
# 6. EquivariantLinear — Schur's lemma as a layer
# =====================================================================
#
# Schur's lemma tells us that equivariant linear maps between irrep
# spaces can only mix copies of the *same* irrep. So an equivariant
# "linear layer" on features with irrep content [2×A1 + 1×E] has:
#   - A (mul_out × mul_in) weight matrix for each irrep type
#   - No mixing between A1 and E components
#
# The weight matrix acts on the *multiplicity* index, while the irrep
# dimension index passes through unchanged (identity). This is why
# equivariant linear layers have far fewer parameters than ordinary
# linear layers.

class EquivariantLinear(torch.nn.Module):
    """Equivariant linear layer (Schur's lemma).

    Mixes multiplicities within each irrep type but acts as identity on
    irrep dimensions.

    Input:  [batch, ..., d_in]
    Output: [batch, ..., d_out]
    """

    def __init__(self, irreps, content_in, content_out):
        """
        Args:
            irreps: list of np.ndarray [|G|, d_i, d_i]
            content_in: list of (irrep_idx, multiplicity)
            content_out: list of (irrep_idx, multiplicity)
        """
        super().__init__()
        _, in_slices = irrep_content(content_in, irreps)
        _, out_slices = irrep_content(content_out, irreps)
        self.in_slices = in_slices
        self.out_slices = out_slices
        self.d_in = sum(d for _, _, _, _, d in in_slices)
        self.d_out = sum(d for _, _, _, _, d in out_slices)

        # Group slices by irrep type and create one weight per type
        in_by_irrep = {}
        for s, e, ir_idx, mul_idx, d in in_slices:
            in_by_irrep.setdefault(ir_idx, []).append((s, e, mul_idx, d))
        out_by_irrep = {}
        for s, e, ir_idx, mul_idx, d in out_slices:
            out_by_irrep.setdefault(ir_idx, []).append((s, e, mul_idx, d))

        self.weights = torch.nn.ParameterDict()
        self.coupling = []
        for ir_idx in out_by_irrep:
            if ir_idx not in in_by_irrep:
                continue
            mul_in = len(in_by_irrep[ir_idx])
            mul_out = len(out_by_irrep[ir_idx])
            d = irreps[ir_idx].shape[1]
            key = str(ir_idx)
            self.weights[key] = torch.nn.Parameter(
                torch.randn(mul_out, mul_in) * (mul_in ** -0.5)
            )
            self.coupling.append((
                key,
                [s for s, e, _, _ in out_by_irrep[ir_idx]],
                [s for s, e, _, _ in in_by_irrep[ir_idx]],
                d,
            ))

    def forward(self, x):
        out_shape = list(x.shape)
        out_shape[-1] = self.d_out
        out = torch.zeros(out_shape, device=x.device, dtype=x.dtype)
        for key, out_starts, in_starts, d in self.coupling:
            w = self.weights[key]  # [mul_out, mul_in]
            in_blocks = torch.stack([x[..., s:s+d] for s in in_starts], dim=-2)
            out_blocks = torch.einsum('oi,...id->...od', w, in_blocks)
            for m, s in enumerate(out_starts):
                out[..., s:s+d] = out_blocks[..., m, :]
        return out


# =====================================================================
# 7. Equivariant activation — norm-based nonlinearity
# =====================================================================
#
# The fundamental constraint: any pointwise nonlinearity σ(x) is only
# equivariant if σ commutes with D(g) for all g. For scalar (trivial)
# irreps, D(g) = +1, so ANY pointwise function works (including ReLU).
# For non-scalar irreps, D(g) is a nontrivial matrix, so pointwise
# operations break equivariance.
#
# The solution: operate on the NORM ||x|| (which is invariant — a
# scalar under any rotation/reflection), then rescale the original
# vector. Specifically:
#     out = x · σ(||x|| + bias) / ||x||
# This preserves the direction of x (equivariant) while allowing a
# learned nonlinear gate on the magnitude.
#
# The bias is added to the norm (an invariant scalar), NOT to the
# feature vector itself. Adding a bias directly to a non-scalar
# feature vector x + b would break equivariance because b would
# not transform correctly under the group.

def norm_activation(x, irrep_slices, bias=None):
    """Norm-based equivariant activation.

    - Scalar (trivial) irreps: ReLU(x + bias)
    - Non-scalar irreps: x · sigmoid(||x|| + bias) / ||x||

    Input:
        x: torch.Tensor [batch, channels, d_irrep, H, W]
        irrep_slices: list of (start, end, dim) from content_norm_slices()
        bias: optional torch.Tensor [n_blocks] — one learned bias per irrep block
    """
    out = x.clone()
    for i, (start, end, dim) in enumerate(irrep_slices):
        block = x[:, :, start:end, :, :]
        if dim == 1 and start == 0:
            # Scalar (A1): ReLU with optional bias on the raw value
            if bias is not None:
                out[:, :, start:end, :, :] = torch.relu(block + bias[i])
            else:
                out[:, :, start:end, :, :] = torch.relu(block)
        else:
            # Non-scalar: sigmoid gate on the norm, preserving direction
            norms = block.norm(dim=2, keepdim=True)
            shifted = norms + bias[i] if bias is not None else norms
            scale = torch.sigmoid(shifted) / (norms + 1e-8)
            out[:, :, start:end, :, :] = block * scale
    return out
