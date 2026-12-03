"""
Helper functions for postprocessing, given trained models
"""

import jax
import jax.numpy as jnp
import jax.random as jxr
from jaxtyping import Float, Array
from typing import Dict, Iterable, Optional, Tuple
from functools import partial
from scipy.stats import binned_statistic_2d
from tqdm import tqdm
from tqdm.auto import trange

from .models import ParamsCLDS, CLDS, WeightSpaceGaussianProcess
from .utils import lgssm_posterior_sample


def identifiability_transform(params):
    """
    Given parameters of the model, return the linear transformation H
    that makes Q = I, and its inverse Hinv.
    """
    U, S, _ = jnp.linalg.svd(params.dynamics_cov)
    H = U @ jnp.linalg.pinv(jnp.diag(jnp.sqrt(S))) @ U.T
    Hinv = U @ jnp.diag(jnp.sqrt(S)) @ U.T
    return H, Hinv


# %%
def get_fixed_points(
    model: CLDS,
    params: ParamsCLDS,
    conditions_range: Float[Array, "T M"],
    ROTATE: bool = True,
) -> Float[Array, "T state_dim"]:
    """
    Compute fixed points of the system, given parameters evaluated over condition range.
    Args:
        params: ParamsCLDS, the parameters of the model
        conditions_range: Float[Array, "T M"], the range of conditions to evaluate the fixed points
        ROTATE: bool, whether to rotate the latent space (chosen so that Q becomes identity)
    """
    As_conditions, _, bs_conditions, _, _ = model.params_to_coefficients(
        params, conditions_range
    )

    # Rotate
    if ROTATE:
        H, Hinv = identifiability_transform(params)
        As_conditions = jnp.einsum("ij,tjk,kl->til", H, As_conditions, Hinv)
        bs_conditions = jnp.einsum("ij,tj->ti", H, bs_conditions)

    # Compute fixed points
    fixed_points = jax.vmap(
        lambda t: jax.scipy.linalg.solve(
            jnp.eye(model.state_dim) - As_conditions[t], bs_conditions[t]
        )
    )(jnp.arange(len(conditions_range)))

    return fixed_points

def expected_latent_given_u(
        model, params, emissions, conditions, basis = None, mask = None,
    ) -> Tuple[WeightSpaceGaussianProcess, jnp.ndarray]:
    '''
    Return E[x | u] as a function of u, fit with GP prior
    Samples {(u^i, x^i)} are obtained from posterior smoothing over batches,
        xs correspond to posterior means at that condition.
    mask: Float[Array, "B T"], optional, valid (padded) time steps are True (False)
    '''
    if basis is None:
        if "A" in model.gp_priors:
            basis = model.priors["A"].basis
        elif "b" in model.gp_priors:
            basis = model.priors["b"].basis
        else:
            raise ValueError

    E_x_given_u = WeightSpaceGaussianProcess(
                    basis=basis,
                    output_dim=model.state_dim,
                    )

    if mask is None:
        mask = jnp.ones(emissions.shape[:2], dtype=bool)
    else:
        # front load valid data, as in CLDS2.fit
        mask = mask.astype(bool)
        shift = jnp.argmax(mask, axis=1)
        roll = jax.vmap(partial(jnp.roll, axis=0))
        emissions, conditions, mask = (
            roll(emissions, -shift), 
            roll(conditions, -shift), 
            roll(mask, -shift)
        )

    # Compute stats for E[x|u] fit, padded steps contribute zero
    def smooth_and_basis(Y, U, valid):
        _, _, (m, _, _) = model.smoother(params, emissions=Y, inputs=U, mask=valid)
        PhiU = jnp.where(valid[:, None], E_x_given_u.evaluate_basis(U), 0.0)
        return PhiU, m

    Z, M = jax.vmap(smooth_and_basis)(emissions, conditions, mask) # (B, T, d), (B, T, k)
    ZTZ = jnp.einsum('bti,btj->ij', Z, Z)
    ZTY = jnp.einsum('bti,btk->ik', Z, M)

    # Fit E[x|u] weights
    weights = jax.scipy.linalg.solve(
        ZTZ + jnp.eye(ZTZ.shape[0]),
        ZTY,
        assume_a="pos",
        )
    weights = weights[:, :, None] # n_basis_funcs output_dim input_dim

    return E_x_given_u, weights

def get_regularized_fixed_points(
        model: CLDS,
        params: ParamsCLDS,
        emissions: Float[Array, "B T emission_dim"],
        conditions: Float[Array, "B T M"],
        conditions_range: Float[Array, "N M"],
        ROTATE=True, 
        tau=0.1, 
        mask=None,
    ) -> tuple:
    """
    Compute fixed points of the system regularized (Tikhonov, Ridge) by their distances to anchors E[x|u],
        x^*(u) = argmin_x [ ||x - A(u)x - b(u)||^2 + tau^2 * ||x - E[x|u]||^2 ]

    given parameters evaluated over condition range.
    Args:
        params: ParamsCLDS2, the parameters of the model
        conditions_range: Float[Array, "T M"], the range of conditions to evaluate the fixed points
        ROTATE: bool, whether to rotate the latent space (chosen so that Q becomes identity)
        mask: Float[Array, "B T"], optional, mask of valid time steps for the E[x|u] fit
    """
    def regularized_point(A, b, anchor):
        """A: (D,D), b and anchor: (D,)."""
        M = jnp.eye(A.shape[-1], dtype=A.dtype) - A
        U, s, Vh = jnp.linalg.svd(M, full_matrices=False)

        rhs = b - M @ anchor
        gains = s / (s**2 + tau**2)
        x = anchor + Vh.T @ (gains * (U.T @ rhs))

        drift = A @ x + b - x
        return x, jnp.linalg.norm(drift), s.min()

    assert "A" in model.gp_priors or "b" in model.gp_priors, "Fixed points are not a function of 'u'"
    As, _, bs, _, _ = model.params_to_coefficients(
        params, conditions_range
    )
    if ROTATE:
        H, Hinv = identifiability_transform(params)
        As = jnp.einsum("ij,tjk,kl->til", H, As, Hinv)
        bs = jnp.einsum("ij,tj->ti", H, bs)

    # Fit and compute E[x|u] over range
    E_x_given_u, weights = expected_latent_given_u(
        model, params, emissions, conditions, mask=mask,
    )
    anchors = E_x_given_u(weights, conditions_range)[..., 0]
    if ROTATE:
        anchors = anchors @ H.T

    # Compute regularized fixed points
    regularized_points, _, _ = jax.vmap(regularized_point)(As, bs, anchors)

    return regularized_points, anchors


# %%
def compute_composite_dynamics(
    model: CLDS,
    params: ParamsCLDS,
    emissions: Float[Array, "B T emission_dim"],
    conditions: Float[Array, "B T M"],
    conditions_range: Float[Array, "N M"],
    ROTATE=True,
    n_bins=20,
    pad=1.0,
    x_lims=None,
    y_lims=None
):
    assert model.state_dim == 2, "Only 2D latent space is supported"

    H, Hinv = identifiability_transform(params)

    # Create grid around fixed points if lims are not provided
    if x_lims is None or y_lims is None:
        fixed_points = get_fixed_points(model, params, conditions_range, ROTATE=ROTATE)

    if x_lims is None:
        x_lims = (jnp.amin(fixed_points[:, 0]) - pad, jnp.amax(fixed_points[:, 0]) + pad)
    if y_lims is None:
        y_lims = (jnp.amin(fixed_points[:, 1]) - pad, jnp.amax(fixed_points[:, 1]) + pad)

    x_bin_edges = jnp.linspace(*x_lims, n_bins)
    y_bin_edges = jnp.linspace(*y_lims, n_bins)

    # Helper statistic functions
    def get_statistic_per_bin(values, xs, statistic="sum"):
        statistics, _, _, _ = binned_statistic_2d(
            xs[:, 0],
            xs[:, 1],
            values,
            bins=[x_bin_edges, y_bin_edges],
            statistic=statistic,
        )
        return statistics

    def get_values_per_bin(parameters, xs):
        D1, D2 = parameters.shape[1], parameters.shape[2]
        parameters_sum_per_bin = get_statistic_per_bin(
            jnp.array(
                [[parameters[:, i, j] for i in range(D1)] for j in range(D2)]
            ).reshape(-1, len(xs)),
            xs,
        )
        parameters_sum_per_bin = parameters_sum_per_bin.reshape(
            D1, D2, len(x_bin_edges) - 1, len(y_bin_edges) - 1
        )
        return parameters_sum_per_bin

    # Compute statistics, per bin, averaged over all batches

    As_bin_sums, bs_bin_sums, thetas_bin_sums, bin_counts = [], [], [], []
    for batch_id in tqdm(range(len(emissions))):
        # Compute posterior x
        x_smooth = model.smoother(params, emissions[batch_id], conditions[batch_id])[2][
            0
        ]
        x_smooth_rot = jnp.einsum("ij,tj->ti", H, x_smooth) if ROTATE else x_smooth

        # MAP estimates of As and bs
        batch_As, _, batch_bs, _, _ = model.params_to_coefficients(
            params, conditions[batch_id]
        )
        batch_bs = batch_bs[..., None]
        batch_As_rot = (
            jnp.einsum("ij,tjk,kl->til", H, batch_As, Hinv) if ROTATE else batch_As
        )

        batch_bs_rot = jnp.einsum("ij,tjk->tik", H, batch_bs) if ROTATE else batch_bs

        # Estimate parameters and statistics per bin
        As_sums = get_values_per_bin(batch_As_rot, x_smooth_rot)
        bs_sums = get_values_per_bin(batch_bs_rot, x_smooth_rot).squeeze()
        thetas_sums = get_statistic_per_bin(
            conditions[batch_id], x_smooth_rot, statistic="sum"
        )
        counts = get_statistic_per_bin(
            conditions[batch_id], x_smooth_rot, statistic="count"
        )

        # Append
        As_bin_sums.append(As_sums)
        bs_bin_sums.append(bs_sums)
        thetas_bin_sums.append(thetas_sums)
        bin_counts.append(counts)

    # Compute the mean over all batches, per bin
    bin_counts = jnp.nansum(jnp.array(bin_counts), axis=0)
    A_per_bin = jnp.nansum(jnp.array(As_bin_sums), axis=0) / bin_counts[None, None, ...]
    b_per_bin = jnp.nansum(jnp.array(bs_bin_sums), axis=0) / bin_counts[None, ...]
    U_per_bin = jnp.nansum(jnp.array(thetas_bin_sums), axis=0) / bin_counts[None, ...]

    # Finally, compute composite dynamics per bin
    composite_F = jnp.zeros(
        (len(x_bin_edges) - 1, len(y_bin_edges) - 1, model.state_dim)
    )
    for x_id, _x in enumerate(x_bin_edges[:-1]):
        for y_id, _y in enumerate(y_bin_edges[:-1]):
            bin_x = jnp.array([_x, _y])
            Fx = (
                A_per_bin[:, :, x_id, y_id] - jnp.eye(model.state_dim)
            ) @ bin_x + b_per_bin[:, x_id, y_id]
            composite_F = composite_F.at[x_id, y_id].set(Fx)

    return x_bin_edges[:-1], y_bin_edges[:-1], composite_F.T, U_per_bin, bin_counts

# %% Posterior sampling

def posterior_coefficients(
    model: CLDS,
    params: ParamsCLDS,
    samples: Dict[str, Array],
    conditions_range: Float[Array, "T M"],
) -> Tuple[Array, Array, Array, Array, Array]:
    """
    Evaluate the coefficients (As, Cs, bs, ds, m0) at `conditions_range` 
    for each posterior sample; unsampled parameters are taken from `params`.
    Each output has a leading `num_samples dimension`, followed by those of
    `CLDS.params_to_coefficients`, e.g. As: (num_samples, T, D, D).
    """

    def evaluate(weights):
        p = params._replace(**{model.COEFFICIENTS[c]: w for c, w in weights.items()})
        return model.params_to_coefficients(p, conditions_range)

    return jax.vmap(evaluate)(samples)

def gibbs_sample_weights(
    model: CLDS,
    params: ParamsCLDS,
    emissions: Float[Array, "B T emission_dim"],
    conditions: Float[Array, "B T M"],
    key: jxr.PRNGKey,
    blocks: Iterable[str] = ("initial", "dynamics", "emissions"),
    num_burnin: int = 100,
    num_samples: int = 1000,
) -> Tuple[Dict[str, Array], Dict[str, Array]]:
    r"""
    Sample the posterior of the coefficients {A, b, C, d, m} by Gibbs sampling, alternating
        1. x ~ p(x | y, w): a latent trajectory per trial, by forward filtering, backward
           sampling (`utils.lgssm_posterior_sample`),
        2. w ~ p(w | x, y): the coefficients of each regression block, from their Gaussian
           conditional posterior given x (`CLDS.sufficient_stats` of the sampled x, then
           `CLDS.m_step` with a key, i.e. `utils.solve_regression_sample_posterior`).
    Each sweep costs about one EM iteration. GP weights have their N(0, I) prior, static
    coefficients a flat prior (the Lambda part).

    Only the coefficients of `blocks` (among "initial": m, "dynamics": A, b, "emissions": C, d)
    are sampled; the covariances S0, Q, R and the coefficients of the other blocks are held
    fixed at their value in `params`, e.g. the EM estimate, which is also the starting point.

    Notes:
        - With Q = I, the likelihood is invariant to latent rotations x -> O x
          (A -> O A O^T, C -> C O^T, ...) up to the fixed S0, so sampling both the "dynamics"
          and "emissions" blocks can drift along rotations; blocks=("dynamics",) keeps C fixed.
        - Masks are not supported yet.

    Args:
        blocks: regression blocks whose coefficients are sampled.
        num_burnin: number of initial sweeps discarded.
        num_samples: number of posterior samples, one per sweep after burn-in.

    Returns:
        samples: dict {c: Float[Array, "num_samples *weights.shape"]} of the sampled coefficients
            (weights for GP coefficients, values for static ones).
        info: dict with "marginal_log_lik", of shape (num_burnin + num_samples,), the marginal
            log-likelihood of the parameters at the start of each sweep.
    """
    unknown = set(blocks) - model.BLOCKS.keys()
    if unknown:
        raise ValueError(f"Unknown blocks {sorted(unknown)}, expected a subset of {list(model.BLOCKS)}.")
    sampled = [c for b in blocks for c in model.BLOCKS[b] if c is not None and model._has(c)]
    fields = [model.COEFFICIENTS[c] for c in sampled]

    def trial_stats(key, y, u, p):
        """Sample the latents of one trial, and return the regression statistics given them."""
        As, Cs, bs, ds, m0 = model.params_to_coefficients(p, u)
        ll, x = lgssm_posterior_sample(
            key, m0, p.initial_cov, As, p.dynamics_cov, bs, Cs, p.emissions_cov, y, ds
        )
        stats = model.sufficient_stats(
            Ex=x,
            ExxT=jnp.einsum("ti,tj->tij", x, x),
            Expxn=jnp.einsum("ti,tj->tij", x[:-1], x[1:]),
            emissions=y,
            inputs=u,
        )
        return stats, ll

    @jax.jit
    def gibbs_step(p, key):
        x_key, w_key = jxr.split(key)
        x_keys = jxr.split(x_key, emissions.shape[0])
        batch_stats, lls = jax.vmap(trial_stats, in_axes=(0, 0, 0, None))(
            x_keys, emissions, conditions, p
        )
        sampled_params = model.m_step(p, batch_stats, key=w_key)
        # only update the sampled coefficients
        p = p._replace(**{f: getattr(sampled_params, f) for f in fields})
        return p, lls.sum()

    num_steps = num_burnin + num_samples
    samples, marginal_log_liks = [], []

    pbar = trange(num_steps)
    pbar.set_description("jit compiling ...")
    for i, step_key in zip(pbar, jxr.split(key, num_steps)):
        params, marginal_log_lik = gibbs_step(params, step_key)
        marginal_log_liks.append(marginal_log_lik)
        if i >= num_burnin:
            samples.append({c: getattr(params, model.COEFFICIENTS[c]) for c in sampled})

        pbar.set_description(
            f"{'Burn-in' if i < num_burnin else 'Sampling'} {i+1}/{num_steps}, "
            f"marginal log-lik = {marginal_log_lik:.2f}"
        )

    # stack over samples: leading axis num_samples
    samples = jax.tree_util.tree_map(lambda *x: jnp.stack(x), *samples)
    return samples, {"marginal_log_lik": jnp.stack(marginal_log_liks)}
