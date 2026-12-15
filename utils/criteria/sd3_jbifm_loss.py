# Importing Libraries
import torch
from .jbifm_loss import JBiFM_Loss
from .sd3_meanflow_loss import SD3MeanFlow_Loss


# Joint BiFM fine-tuning of SD3, with SD3MeanFlow_Loss as the MeanFlow sub-loss
class SD3JBiFM_Loss(JBiFM_Loss):
	def __init__(
		self,
		path_type: str = "linear",
		weighting: str = "uniform",
		time_sampler: str = "logit_normal",
		time_mu: float = -0.4,
		time_sigma: float = 1.0,
		time_mu_r: float = None,
		time_sigma_r: float = None,
		time_shift: float = 1.0,
		ratio_r_not_equal_t: float = 0.75,
		adaptive_p: float = 1.0,
		w_bifm_term: float = 1.0,
		w_hobifm_term: float = 1.0,
		jbifm_norm_p: float = 1.0,
		jbifm_norm_eps: float = 0.01,
		jbifm_warmup_steps: int = 10000,
		hobifm_warmup_steps: int = None,
		text_dropout_prob: float = 0.1,
		cfg_target: str = "self",
		cfg_omega_prime_range: list = None,
		cfg_kappa: float = 0.0,
	):
		"""
		Compute Joint BiFM loss for SD3.

		- Consistency terms, robust norm, warmup, and off-diagonal masking are
		  inherited from JBiFM_Loss unchanged.
		- Only the MeanFlow sub-loss differs. It is SD3MeanFlow_Loss, which also draws
		  omega' and the dropped prompts, so every term of a sample uses them too.

		Args:
			path_type (str): Interpolation path type, "linear" or "cosine"
			weighting (str): Loss weighting strategy, "uniform" or "adaptive"
			time_sampler (str): Time sampling strategy, "uniform" or "logit_normal"
			time_mu (float): Mean for logit_normal time sampling
			time_sigma (float): Std for logit_normal time sampling
			time_mu_r (float): Mean of the r distribution, used by "logit_normal_t_and_r". Falls back to time_mu
			time_sigma_r (float): Std of the r distribution, used by "logit_normal_t_and_r". Falls back to time_sigma
			time_shift (float): SD3's timestep shift applied to the drawn times. One
				leaves them unchanged
			ratio_r_not_equal_t (float): Ratio of samples where r≠t
			adaptive_p (float): Power parameter for adaptive weighting
			w_bifm_term (float): Weight for the BiFM consistency loss
			w_hobifm_term (float): Weight for the HighOrder BiFM consistency loss
			jbifm_norm_p (float): Robust Lp norm exponent
			jbifm_norm_eps (float): Epsilon for numerical stability in Lp norm when p < 2
			jbifm_warmup_steps (int): Number of steps to warmup the Joint BiFM loss weight
			hobifm_warmup_steps (int): Warmup steps of the HO term alone. None uses jbifm_warmup_steps
			text_dropout_prob (float): As in SD3MeanFlow_Loss
			cfg_target (str): As in SD3MeanFlow_Loss
			cfg_omega_prime_range (list): As in SD3MeanFlow_Loss
			cfg_kappa (float): As in SD3MeanFlow_Loss
		"""
		super().__init__(
			path_type=path_type,
			weighting=weighting,
			time_sampler=time_sampler,
			time_mu=time_mu,
			time_sigma=time_sigma,
			time_mu_r=time_mu_r,
			time_sigma_r=time_sigma_r,
			ratio_r_not_equal_t=ratio_r_not_equal_t,
			adaptive_p=adaptive_p,
			label_dropout_prob=0.0,
			w_bifm_term=w_bifm_term,
			w_hobifm_term=w_hobifm_term,
			jbifm_norm_p=jbifm_norm_p,
			jbifm_norm_eps=jbifm_norm_eps,
			jbifm_warmup_steps=jbifm_warmup_steps,
			hobifm_warmup_steps=hobifm_warmup_steps,
		)

		# Swap the MeanFlow sub-loss for the SD3 one
		self.meanflow_loss_fn = SD3MeanFlow_Loss(
			path_type=path_type,
			weighting=weighting,
			time_sampler=time_sampler,
			time_mu=time_mu,
			time_sigma=time_sigma,
			time_mu_r=time_mu_r,
			time_sigma_r=time_sigma_r,
			time_shift=time_shift,
			ratio_r_not_equal_t=ratio_r_not_equal_t,
			adaptive_p=adaptive_p,
			text_dropout_prob=text_dropout_prob,
			cfg_target=cfg_target,
			cfg_omega_prime_range=cfg_omega_prime_range,
			cfg_kappa=cfg_kappa,
		)

	def precomputation(
		self,
		model: torch.nn.Module,
		images: torch.Tensor,
		model_kwargs: dict = None,
	) -> tuple:
		"""
		Uses the MeanFlow sub-loss's precomputation, which draws the times, omega' and
		the dropped prompts.

		Args:
			model (torch.nn.Module): The velocity model to be trained.
			images (torch.Tensor): Batch of latents.
			model_kwargs (dict): Model keyword arguments.

		Returns:
			tuple: Precomputed values, with omega' in their model_kwargs.
		"""
		return self.meanflow_loss_fn.precomputation(model, images, model_kwargs)

	def set_null_conditioning(
		self, encoder_hidden_states: torch.Tensor, pooled_projections: torch.Tensor
	) -> None:
		"""
		Hands the empty-prompt embedding to the MeanFlow sub-loss.

		Args:
			encoder_hidden_states (torch.Tensor): Empty-prompt hidden states, (L, 4096).
			pooled_projections (torch.Tensor): Empty-prompt pooled embedding, (2048,).
		"""
		self.meanflow_loss_fn.set_null_conditioning(
			encoder_hidden_states, pooled_projections
		)
