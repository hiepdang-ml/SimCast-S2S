import torch
from simcast_s2s.models.simcasts2s.vae import VAEEncoder

class RequireVAEEncoders:

    indices_by_context_group: dict[str, list[int]]
    wind_encoder: VAEEncoder
    mass_encoder: VAEEncoder
    thermal_encoder: VAEEncoder
    hydro_encoder: VAEEncoder
    precip_encoder: VAEEncoder
    target_encoder: VAEEncoder

    @torch.no_grad()
    def encode_condition(self, condition: torch.Tensor) -> torch.Tensor:
        # Encode condition
        wind_indices: list[int] = self.indices_by_context_group["wind"]
        wind_condition: torch.Tensor = condition[..., wind_indices]
        mass_indices: list[int] = self.indices_by_context_group["mass"]
        mass_condition: torch.Tensor = condition[..., mass_indices]
        thermal_indices: list[int] = self.indices_by_context_group["thermal"]
        thermal_condition: torch.Tensor = condition[..., thermal_indices]
        hydro_indices: list[int] = self.indices_by_context_group["hydro"]
        hydro_condition: torch.Tensor = condition[..., hydro_indices]
        precip_indices: list[int] = self.indices_by_context_group["precip"]
        precip_condition: torch.Tensor = condition[..., precip_indices]

        wind_mu, wind_logvar = self._encode(self.wind_encoder, wind_condition)
        mass_mu, mass_logvar = self._encode(self.mass_encoder, mass_condition)
        thermal_mu, thermal_logvar = self._encode(self.thermal_encoder, thermal_condition)
        hydro_mu, hydro_logvar = self._encode(self.hydro_encoder, hydro_condition)
        precip_mu, precip_logvar = self._encode(self.precip_encoder, precip_condition)

        condition_mu: torch.Tensor = torch.cat(
            [wind_mu, mass_mu, thermal_mu, hydro_mu, precip_mu], dim=2,
        )
        condition_std: torch.Tensor = torch.cat(
            [
                VAEEncoder.posterior_std(wind_logvar),
                VAEEncoder.posterior_std(mass_logvar),
                VAEEncoder.posterior_std(thermal_logvar),
                VAEEncoder.posterior_std(hydro_logvar),
                VAEEncoder.posterior_std(precip_logvar),
            ],
            dim=2,
        )
        # Deterministic conditioning: all posterior means, followed by all
        # posterior standard deviations, in context-group order.
        return torch.cat([condition_mu, condition_std], dim=2)

    @torch.no_grad()
    def vae_encode(self, condition: torch.Tensor, target: torch.Tensor) -> tuple[torch.Tensor, torch.Tensor]:
        condition_latent = self.encode_condition(condition)
        # Use the posterior mean as the clean target before adding diffusion noise.
        target_latent, _ = self._encode(self.target_encoder, target)
        return condition_latent, target_latent

    @staticmethod
    def _encode(encoder: VAEEncoder, input: torch.Tensor) -> tuple[torch.Tensor, torch.Tensor]:
        N, T, H, W, E = input.shape
        input = input.flatten(start_dim=0, end_dim=1).unsqueeze(dim=1) # (N * T, 1, H, W, E)
        mu, logvar = encoder(input)
        assert mu.shape == logvar.shape == (N * T, encoder.latent_dim, encoder.expected_H, encoder.expected_W)
        mu = mu.reshape(N, T, encoder.latent_dim, encoder.expected_H, encoder.expected_W)
        logvar = logvar.reshape(N, T, encoder.latent_dim, encoder.expected_H, encoder.expected_W)
        return mu, logvar
