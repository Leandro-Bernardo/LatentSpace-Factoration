import torch
import torch.nn as nn
import torch.nn.functional as F
from typing import Optional

class UnlikelihoodLoss(nn.Module):
    """Versão limitada em [0, 1] da Unlikelihood Loss."""
    def __init__(self, mode: str = "rational", tau: float = 1.0, eps: float = 1e-6, reduction: str = "mean",): # mode: "rational" -> u/(tau+u) | "prob" -> p_c
        super().__init__()
        self.mode = mode
        self.tau = tau
        self.eps = eps
        self.reduction = reduction

    def forward(self, logits: torch.Tensor, targets: torch.Tensor) -> torch.Tensor:
        probs = F.softmax(logits.float(), dim=-1)
        p_target = probs.gather(dim=-1, index=targets.long().unsqueeze(-1)).squeeze(-1)

        if self.mode == "prob":
            # Estritamente em [0, 1]
            loss = p_target
        elif self.mode == "rational":
            # Estritamente em [0, 1)
            u = -torch.log1p(-p_target.clamp(max=1.0 - self.eps))
            loss = u / (self.tau + u)
        else:
            raise ValueError(f"Modo inválido: {self.mode}")

        if self.reduction == "mean":
            return loss.mean()
        if self.reduction == "sum":
            return loss.sum()
        return loss

class _F_loss(nn.Module):
    """The F loss (regression)"""
    def __init__(self):
        super().__init__()

    def forward(self, regressor_normalized_logits, regressor_normalized_targets):
        mse_output = F.mse_loss(regressor_normalized_logits, regressor_normalized_targets)
        output = mse_output
        return output

class _F_bar_loss(nn.Module):
    """The F̄ loss (regression). Its the mathematical complementar for F"""
    def __init__(self):
        super().__init__()

    def forward(self, classifier_logits, regressor_normalized_targets):
        mse_output = F.mse_loss(classifier_logits, regressor_normalized_targets)
        output = 1 - mse_output
        return output

#TODO corrigir G e G_bar
class _G_loss(nn.Module):
    """The G loss (classification)"""
    def __init__(self, tau: float = 1.0, bounded: bool = True):
        super().__init__()
        self.tau = tau
        self.bounded = bounded

    def forward(self, classifier_logits: torch.Tensor, classifier_targets: torch.Tensor) -> torch.Tensor:
        if not self.bounded:
            return F.cross_entropy(classifier_logits, classifier_targets)

        ce_per_sample = F.cross_entropy(classifier_logits, classifier_targets, reduction="none")
        return (ce_per_sample / (self.tau + ce_per_sample)).mean()

class _G_bar_loss(nn.Module):
    """The Ḡ loss (classification). Its the mathematical complementar for G"""
    def __init__(self, tau: float = 1.0):
        super().__init__()
        self.tau = tau

    def forward(self, regressor_normalized_logits, classifier_targets):
        cross_entropy_output = F.cross_entropy(regressor_normalized_logits, classifier_targets, reduction="none")
        output = torch.clamp(1.0 - cross_entropy_output / self.tau, min=0.0).mean()
        return output

class LSFLoss(nn.Module):
    """Composed loss designed to force the latent space separation."""

    def __init__(self, weight_f: Optional[int]=1, weight_f_bar: Optional[int]=1, weight_g: Optional[int]=1, weight_g_bar: Optional[int]=1, tau_g: Optional[float]=1.0):
        super().__init__()
        self.f_loss = _F_loss()
        self.f_bar_loss = _F_bar_loss()
        self.g_loss = _G_loss(tau_g, bounded=True)
        self.g_bar_loss = UnlikelihoodLoss()#_G_bar_loss(tau=tau_g)
        self.weight_f = weight_f
        self.weight_f_bar = weight_f_bar
        self.weight_g = weight_g
        self.weight_g_bar = weight_g_bar

    def forward(self,
                logits_reg_for_F,             # logits from regressor model with z_reg
                logits_reg_for_F_bar,         # logits from regressor model with z_class
                logits_clf_for_G,             # logits from classifier model with z_clas
                logits_clf_for_G_bar,         # logits from classifier model with z_reg
                regressor_normalized_targets, # regressor normalized targets
                classifier_targets            # classifier classes
                ):
        loss_f = self.f_loss(logits_reg_for_F, regressor_normalized_targets)
        loss_f_bar = self.f_bar_loss(logits_reg_for_F_bar, regressor_normalized_targets)
        loss_g = self.g_loss(logits_clf_for_G, classifier_targets)
        loss_g_bar = self.g_bar_loss(logits_clf_for_G_bar, classifier_targets)

        total = (self.weight_f * loss_f + self.weight_f_bar * loss_f_bar + self.weight_g * loss_g + self.weight_g_bar * loss_g_bar)
        return {
                "total": total,
                "F": loss_f,
                "F_bar": loss_f_bar,
                "G": loss_g,
                "G_bar": loss_g_bar,
               }