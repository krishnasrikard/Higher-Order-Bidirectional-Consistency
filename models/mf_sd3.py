"""
Reference: https://arxiv.org/abs/2603.24942, section 4.3 and Appendix B
LoRA ranks: https://huggingface.co/jasperai/flash-sd3 (Flash Diffusion, Chadebec et al.)
Backbone: https://huggingface.co/stabilityai/stable-diffusion-3-medium-diffusers
"""
# Importing Libraries
import torch
import torch.nn as nn
from diffusers import SD3Transformer2DModel
from diffusers.models.embeddings import Timesteps, TimestepEmbedding
from peft import LoraConfig

import os, sys, warnings
sys.path.append(os.path.abspath(os.path.join(os.path.dirname(__file__), "..")))
warnings.filterwarnings("ignore")
from contextlib import contextmanager


# Released SD3 Medium checkpoint the paper fine-tunes
SD3_MEDIUM = "stabilityai/stable-diffusion-3-medium-diffusers"


# LoRA targets inside the MMDiT blocks, covering the attention and MLP projections
SD3_LORA_TARGET_MODULES = [
	"to_q", "to_k", "to_v", "to_out.0",
	"add_q_proj", "add_k_proj", "add_v_proj", "to_add_out",
	"ff.net.0.proj", "ff.net.2",
	"ff_context.net.0.proj", "ff_context.net.2",
]


# How the interval branches start. Each value is the design one run trained with.
INTERVAL_INITS = ("default", "zero", "copy")


# Interval embedding added on top of SD3's timestep conditioning
class IntervalEmbedder(nn.Module):
	def __init__(
		self, embedding_dim: int, reference: nn.Module, embed_t: bool = False,
		interval_init: str = "default"
	):
		"""
		Embeds the interval as a single vector.

		- Each option reproduces one run, so a config records how its run was built.
		  Run v1 used embed_t with "zero", v2 used "copy", and v3 uses "default".
		- The option "zero" zeroes linear_2 of every branch. The layer before it
		  then starts with no gradient. On v1 its weight scale moved under 1% over
		  the whole run.
		- The option "copy" starts the h branch as SD3's timestep embedding. It adds a
		  vector of norm 303 to the conditioning even at h = 0.
		- The option "default" keeps PyTorch's init, with norm about 5 per sample.

		Args:
			embedding_dim (int): Width of SD3's conditioning vector.
			reference (nn.Module): SD3's own timestep embedding, read only by "copy".
			embed_t (bool): Adds a branch that embeds t next to the h branch. SD3's own
				embedding already carries t, so only v1 trained one.
			interval_init (str): How the branches start, "default", "zero" or "copy".
		"""
		super().__init__()

		# Assertions
		assert interval_init in INTERVAL_INITS, \
			f"interval_init must be one of {INTERVAL_INITS}, got {interval_init!r}"

		# Same architecture as SD3's own timestep embedding
		self.time_proj = Timesteps(
			num_channels=256, flip_sin_to_cos=True, downscale_freq_shift=0
		)

		# The t branch is registered first because v1 did. Optimizer state is keyed by
		# position and both branches share a shape, so the other order would resume
		# v1's Adam moments into the wrong branch without an error.
		branches = []
		if embed_t:
			self.t_embedder = TimestepEmbedding(in_channels=256, time_embed_dim=embedding_dim)
			branches.append(self.t_embedder)
		self.h_embedder = TimestepEmbedding(in_channels=256, time_embed_dim=embedding_dim)
		branches.append(self.h_embedder)

		# Zero the output layer of every branch, as v1 did
		if interval_init == "zero":
			for branch in branches:
				nn.init.zeros_(branch.linear_2.weight)
				nn.init.zeros_(branch.linear_2.bias)

		# Start the h branch from SD3's own time features, as v2 did
		if interval_init == "copy":
			self.h_embedder.load_state_dict(reference.state_dict())

	def forward(
		self, h: torch.Tensor, dtype: torch.dtype, t: torch.Tensor = None
	) -> torch.Tensor:
		"""
		Builds the interval embedding.

		Args:
			h (torch.Tensor): Signed interval on SD3's timestep scale.
			dtype (torch.dtype): Dtype of the conditioning vector.
			t (torch.Tensor): Current time on SD3's timestep scale, read only by the t
				branch.

		Returns:
			torch.Tensor: Interval embedding of shape (B, D).
		"""
		embedding = self.h_embedder(self.time_proj(h).to(dtype))

		# Add v1's t branch into the same vector
		if hasattr(self, "t_embedder"):
			assert t is not None, "The t branch needs the current time"
			embedding = embedding + self.t_embedder(self.time_proj(t).to(dtype))

		return embedding


# SD3's conditioning embedder with the interval embedding folded in
class IntervalConditioningEmbedder(nn.Module):
	def __init__(
		self, base: nn.Module, embedding_dim: int, embed_t: bool = False,
		interval_init: str = "default", guidance_embed: bool = False
	):
		"""
		Wraps SD3's time_text_embed and adds the interval embedding to its output.

		- The interval arrives through self.interval, not the call signature.
		- Diffusers calls this module as (timestep, pooled) from inside
		  SD3Transformer2DModel.forward, and that signature cannot change without
		  forking their forward pass.
		- MF_SD3.forward sets the attribute immediately before the call and clears it
		  after, so the value stays inside the traced region and the MeanFlow JVP still
		  sees it as a function of t.
		- The guidance scale arrives the same way, through self.guidance.

		Args:
			base (nn.Module): SD3's original CombinedTimestepTextProjEmbeddings.
			embedding_dim (int): Width of SD3's conditioning vector.
			embed_t (bool): Passed through to the interval embedding.
			interval_init (str): Passed through to the interval embedding. The "copy"
				option reads SD3's timestep embedding from base.
			guidance_embed (bool): Adds a guidance embedding, as FLUX's guidance
				embedder is built, with its output layer zeroed like the interval's.
		"""
		super().__init__()

		# Self.Variables
		self.base = base
		self.interval_embedder = IntervalEmbedder(
			embedding_dim, base.timestep_embedder, embed_t, interval_init
		)
		self.interval = None
		self.guidance = None
		self.enabled = True

		# Guidance embedding, zero at the start so the model begins as SD3
		if guidance_embed:
			self.guidance_proj = Timesteps(
				num_channels=256, flip_sin_to_cos=True, downscale_freq_shift=0
			)
			self.guidance_embedder = TimestepEmbedding(
				in_channels=256, time_embed_dim=embedding_dim
			)
			nn.init.zeros_(self.guidance_embedder.linear_2.weight)
			nn.init.zeros_(self.guidance_embedder.linear_2.bias)

	def forward(
		self, timestep: torch.Tensor, pooled_projection: torch.Tensor
	) -> torch.Tensor:
		"""
		Args:
			timestep (torch.Tensor): Current time on SD3's timestep scale.
			pooled_projection (torch.Tensor): Pooled text embedding.

		Returns:
			torch.Tensor: Conditioning vector of shape (B, D).
		"""
		# SD3's own conditioning
		conditioning = self.base(timestep, pooled_projection)

		# Interval conditioning, injected the same way as the timestep embedding
		if self.enabled and self.interval is not None:
			conditioning = conditioning + self.interval_embedder(
				self.interval, pooled_projection.dtype, timestep
			)

		# Guidance conditioning, injected the same way as FLUX's guidance embedding
		if self.enabled and self.guidance is not None:
			guidance_projection = self.guidance_proj(self.guidance)
			conditioning = conditioning + self.guidance_embedder(
				guidance_projection.to(pooled_projection.dtype)
			)

		return conditioning


# Stable Diffusion 3 backbone prepared for MeanFlow-family fine-tuning
class MF_SD3(nn.Module):
	def __init__(
		self,
		pretrained_model_name_or_path: str = SD3_MEDIUM,
		lora_rank: int = 64,
		lora_alpha: int = 8,
		lora_dropout: float = 0.0,
		lora_target_modules: list = None,
		lora_exclude_modules: list = None,
		lora_init: str = "gaussian",
		timestep_scale: float = 1000.0,
		base_dtype: str = "float32",
		gradient_checkpointing: bool = False,
		embed_t: bool = False,
		interval_init: str = "default",
		guidance_embed: bool = False,
	):
		"""
		Pretrained SD3 with LoRA adapters and a trainable interval embedding.

		- Every base weight is frozen.
		- The trainable parameters are the LoRA adapters in the MMDiT blocks and the
		  interval embedding.
		- The interval conditioning is the (t, h) convention the whole MeanFlow family
		  shares, so this backbone is agnostic to which loss trains it.
		- The interval embedding encodes h, and also t when embed_t is set. SD3's own
		  frozen timestep embedding carries t in every case.

		Args:
			pretrained_model_name_or_path (str): SD3 repository or local path.
			lora_rank (int): LoRA rank.
			lora_alpha (int): LoRA alpha.
			lora_dropout (float): LoRA dropout.
			lora_target_modules (list): Modules to adapt. Defaults to the attention and
				MLP projections inside the MMDiT blocks.
			lora_exclude_modules (list): Modules to keep unadapted even when a target
				name matches them. Flash Diffusion's list names linear_1 and linear_2,
				which would otherwise wrap the interval embedding's own layers.
			lora_init (str): How PEFT starts the adapters. "gaussian" draws A from a
				normal, and "default" is PEFT's own Kaiming init, which Flash uses.
				Both start B at zero, so the adapter begins as a no-op.
			timestep_scale (float): Factor mapping a time in [0, 1] onto SD3's timestep
				input, which is the sigma scaled by the number of training timesteps.
			base_dtype (str): Dtype the frozen weights are held in. "bfloat16" saves
				about 11 GB, which is what makes a 40 GB card viable, at the cost of
				computing the teacher velocity and the JVP in reduced precision.
			gradient_checkpointing (bool): Whether to checkpoint the MMDiT blocks.
			embed_t (bool): Adds a branch that embeds t next to the h branch. Only v1
				trained one.
			interval_init (str): How the interval branches start, "default", "zero" or
				"copy". See IntervalEmbedder.
			guidance_embed (bool): Adds a trainable guidance embedding, so the model
				reads the guidance scale w as an input.
		"""
		super().__init__()

		# Assertions
		assert not gradient_checkpointing, \
			"Gradient checkpointing does not support forward-mode AD, which the " \
			"MeanFlow target requires. Reduce the batch size instead."

		# Self.Variables
		self.transformer = SD3Transformer2DModel.from_pretrained(
			pretrained_model_name_or_path, subfolder="transformer"
		)
		self.timestep_scale = float(timestep_scale)
		self.guidance_embed = guidance_embed

		# Freeze every pretrained weight
		self.transformer.requires_grad_(False)

		# Fold the interval and guidance embeddings into the conditioning vector
		embedding_dim = self.transformer.config.caption_projection_dim
		self.transformer.time_text_embed = IntervalConditioningEmbedder(
			self.transformer.time_text_embed, embedding_dim, embed_t, interval_init,
			guidance_embed
		)

		# LoRA on the MMDiT blocks only
		if lora_target_modules is None:
			lora_target_modules = SD3_LORA_TARGET_MODULES
		lora_config = LoraConfig(
			r=int(lora_rank),
			lora_alpha=int(lora_alpha),
			lora_dropout=float(lora_dropout),
			init_lora_weights=True if lora_init == "default" else lora_init,
			target_modules=list(lora_target_modules),
			exclude_modules=list(lora_exclude_modules) if lora_exclude_modules else None,
		)
		self.transformer.add_adapter(lora_config)

		# The interval embedding is trained alongside the adapters
		self.interval_embedder.requires_grad_(True)

		# The guidance embedding trains as a plain layer, so LoRA must not wrap it
		if guidance_embed:
			# Parameters that LoRA wrapped
			guidance_embedder = self.conditioning_embedder.guidance_embedder
			wrapped = [
				name for name, _ in guidance_embedder.named_parameters()
				if "lora_" in name or "base_layer" in name
			]

			# Assertions
			assert not wrapped, \
				f"LoRA wrapped the guidance embedder {wrapped}. " \
				"Add its layers to lora_exclude_modules."

			# Trainable
			guidance_embedder.requires_grad_(True)

		# The frozen weights never receive a gradient, so they need no float32 master
		# copy. Casting them down happens after the adapters exist, and the trainable
		# parameters are restored to float32 so Adam's moments stay well conditioned.
		if base_dtype != "float32":
			self.transformer.to(getattr(torch, base_dtype))
			for param in self.parameters():
				if param.requires_grad:
					param.data = param.data.float()

	@property
	def conditioning_embedder(self) -> IntervalConditioningEmbedder:
		"""
		The wrapped conditioning embedder.
		"""
		return self.transformer.time_text_embed

	@property
	def interval_embedder(self) -> IntervalEmbedder:
		"""
		The trainable interval embedding.
		"""
		return self.transformer.time_text_embed.interval_embedder

	def trainable_parameters(self) -> list:
		"""
		The LoRA adapters plus the interval embedding.

		Returns:
			list: Parameters that require a gradient.
		"""
		return [p for p in self.parameters() if p.requires_grad]

	@contextmanager
	def pretrained_mode(self):
		"""
		Runs the backbone as the original pretrained SD3.

		- Disabling the adapters and suppressing the interval embedding leaves exactly
		  the released weights.
		- The fine-tuning objective can then read the teacher velocity without holding
		  a second copy of the model.
		"""
		# Current state
		embedder = self.conditioning_embedder
		was_enabled = embedder.enabled

		# Strip everything this class added
		self.transformer.disable_adapters()
		embedder.enabled = False
		try:
			yield
		finally:
			embedder.enabled = was_enabled
			self.transformer.enable_adapters()

	def forward(
		self,
		x: torch.Tensor,
		t: torch.Tensor,
		h: torch.Tensor,
		encoder_hidden_states: torch.Tensor,
		pooled_projections: torch.Tensor,
		w: torch.Tensor = None,
	) -> torch.Tensor:
		"""
		Predicts the average velocity over the interval.

		Args:
			x (torch.Tensor): Latents (B, C, H, W).
			t (torch.Tensor): Current time in [0, 1], shape (B,).
			h (torch.Tensor): Signed interval t minus r, shape (B,).
			encoder_hidden_states (torch.Tensor): Joint text embedding (B, L, 4096).
			pooled_projections (torch.Tensor): Pooled text embedding (B, 2048).
			w (torch.Tensor): Guidance scale, shape (B,). Required by a model with a
				guidance embedding, and rejected by one without.

		Returns:
			torch.Tensor: Average velocity with the same shape as x.
		"""
		# SD3 reads the time as the sigma scaled by the training timestep count
		timestep = t * self.timestep_scale
		interval = h * self.timestep_scale

		# Conditioning embedder
		embedder = self.conditioning_embedder

		# Assertions. The frozen teacher runs with the embeddings disabled and no w.
		if self.guidance_embed and embedder.enabled:
			assert w is not None, \
				"A guidance-conditioned model needs the guidance scale w"
		else:
			assert w is None, \
				"This call has no guidance embedding, so w must not be passed"

		# Hand the interval and the guidance scale, times 1000 as FLUX does, to the
		# conditioning embedder for this call only
		embedder.interval = interval
		if w is not None:
			embedder.guidance = w * 1000.0
		try:
			u = self.transformer(
				hidden_states=x,
				encoder_hidden_states=encoder_hidden_states,
				pooled_projections=pooled_projections,
				timestep=timestep,
				return_dict=False,
			)[0]
		finally:
			embedder.interval = None
			embedder.guidance = None

		return u

	@torch.no_grad()
	def teacher_velocity(
		self,
		x: torch.Tensor,
		t: torch.Tensor,
		encoder_hidden_states: torch.Tensor,
		pooled_projections: torch.Tensor,
	) -> torch.Tensor:
		"""
		Reads the instantaneous velocity of the frozen pretrained SD3.

		- This is the v(x_t, t) that Eq. (9) needs when BiFM is fine-tuned from a
		  pretrained model rather than trained from scratch.

		Args:
			x (torch.Tensor): Latents (B, C, H, W).
			t (torch.Tensor): Current time in [0, 1], shape (B,).
			encoder_hidden_states (torch.Tensor): Joint text embedding (B, L, 4096).
			pooled_projections (torch.Tensor): Pooled text embedding (B, 2048).

		Returns:
			torch.Tensor: Instantaneous velocity with the same shape as x.
		"""
		with self.pretrained_mode():
			return self.forward(
				x, t, torch.zeros_like(t), encoder_hidden_states, pooled_projections
			)


# Main Execution
if __name__ == "__main__":
	F = MF_SD3()

	# Parameter counts
	total = sum(p.numel() for p in F.parameters())
	trainable = sum(p.numel() for p in F.trainable_parameters())
	print ("Total parameters: {:,}".format(total))
	print ("Trainable parameters: {:,} ({:.2f}%)".format(
		trainable, 100.0 * trainable / total
	))
