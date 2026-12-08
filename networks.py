import torch
import torch.nn as nn
import torch.nn.functional as F

def conv_block(c_in, c_out, kernel_size, padding, activation):
    return [
        nn.Conv2d(c_in, c_out, kernel_size, stride=1, padding=padding, bias=False),
        nn.BatchNorm2d(c_out),
        activation(),
    ]


class EncoderCNN(nn.Module):
    """Encoder for the log-normal map (Appendix A.1; corrected against repo utils_modules/models.py::SummaryNet).

    9 conv layers (each followed by BatchNorm2d + activation), 5 AvgPool2d(2) stages, 2 FC layers.
    Shapes in comments are for a 1x100x100 input; H = hidden.
    The authors' code uses ReLU; the paper's appendix says LeakyReLU. Pass activation=nn.LeakyReLU for the latter.
    """

    def __init__(self, in_channels=1, hidden=8, out_dim=16, activation=nn.ReLU):
        super().__init__()
        self.out_dim = out_dim
        H, act = hidden, activation

        self.features = nn.Sequential(
            *conv_block(in_channels, H, 3, 1, act),  # H   x 100 x 100
            *conv_block(H, H, 3, 1, act),            # H   x 100 x 100
            nn.AvgPool2d(2),                         # H   x 50 x 50
            *conv_block(H, 2*H, 3, 1, act),          # 2H  x 50 x 50
            *conv_block(2*H, 2*H, 3, 1, act),        # 2H  x 50 x 50
            nn.AvgPool2d(2),                         # 2H  x 25 x 25
            *conv_block(2*H, 4*H, 2, 0, act),        # 4H  x 24 x 24
            *conv_block(4*H, 4*H, 3, 1, act),        # 4H  x 24 x 24
            nn.AvgPool2d(2),                         # 4H  x 12 x 12
            *conv_block(4*H, 8*H, 3, 0, act),        # 8H  x 10 x 10
            *conv_block(8*H, 8*H, 3, 0, act),        # 8H  x 8 x 8
            nn.AvgPool2d(2),                         # 8H  x 4 x 4
            *conv_block(8*H, 16*H, 3, 0, act),       # 16H x 2 x 2
            nn.AvgPool2d(2),                         # 16H x 1 x 1
            nn.Flatten(),                            # 16H
        )
        self.head = nn.Sequential(
            nn.Linear(16*H, 16*H),
            act(),
            nn.Linear(16*H, out_dim),
        )

    def forward(self, x):
        return self.head(self.features(x))


def make_expander(in_dim, units, batchnorm=True):
    dims = [in_dim, *units]
    layers = []
    for d_in, d_out in zip(dims[:-2], dims[1:-1]):
        layers.append(nn.Linear(d_in, d_out))
        if batchnorm:
            layers.append(nn.BatchNorm1d(d_out))
        layers.append(nn.ReLU())
    layers.append(nn.Linear(dims[-2], dims[-1], bias=False))
    return nn.Sequential(*layers)


class VICRegPretrain(nn.Module):
    """Encoder + expander trained with the VICReg loss on pairs of views.

    backbone: encoder with an `out_dim` attribute (default EncoderCNN).
    expander_units: expander layer widths (default [4*out_dim, 4*out_dim]).
    lam, mu, nu: invariance, variance, covariance weights.
    """

    def __init__(self, backbone=None, expander_units=None, lam=5.0, mu=5.0, nu=1.0):
        super().__init__()

        self.backbone = EncoderCNN() if backbone is None else backbone
        out_dim = self.backbone.out_dim

        if expander_units is None:
            expander_units = [4*out_dim, 4*out_dim]
        self.expander = make_expander(out_dim, expander_units, batchnorm=True)

        self.vicreg_loss = VICRegLoss(lam=lam, mu=mu, nu=nu, gamma=1.0)

    def forward(self, x1, x2, return_components=False):
        # 1. Summaries of the two views
        s1 = self.backbone(x1)
        s2 = self.backbone(x2)

        # 2. Expand to embeddings, on which the loss is computed
        z1 = self.expander(s1)
        z2 = self.expander(s2)

        # 3. Compute loss
        return self.vicreg_loss(z1, z2, return_components=return_components)

    def extract_features(self, x):
        # summaries for downstream tasks; the expander is discarded after pretraining
        return self.backbone(x)

class VICRegLoss(nn.Module):
    """VICReg loss on a batch of embedding pairs z1, z2 of shape (batch, dim).

    lam, mu, nu: invariance, variance, covariance weights.
    gamma: target std per dimension; eps: stabilizer inside the sqrt.
    Returns the total loss, or with return_components=True:
    (total, invariance, variance, covariance, eff_dim_z1, eff_dim_z2), weighted terms,
    where eff_dim is the participation ratio of the embedding covariance eigenvalues.
    """

    def __init__(self, lam=5.0, mu=5.0, nu=1.0, gamma=1.0, eps=1e-4):
        super().__init__()
        self.lam = lam
        self.mu = mu
        self.nu = nu
        self.gamma = gamma
        self.eps = eps

    def forward(self, z1, z2, return_components=False):
        # 1. Invariance Loss
        sim_loss = F.mse_loss(z1, z2)

        # Center the representations
        z1 = z1 - z1.mean(dim=0)
        z2 = z2 - z2.mean(dim=0)

        # 2. Variance Loss
        std_z1 = torch.sqrt(z1.var(dim=0) + self.eps)
        std_z2 = torch.sqrt(z2.var(dim=0) + self.eps)
        var_loss = torch.mean(F.relu(self.gamma - std_z1)) + torch.mean(F.relu(self.gamma - std_z2))

        # 3. Covariance Loss
        batch_size = z1.size(0)
        num_features = z1.size(1)
        
        cov_z1 = (z1.T @ z1) / (batch_size - 1)
        cov_z2 = (z2.T @ z2) / (batch_size - 1)
        
        # Mask out diagonal elements
        diag_mask = ~torch.eye(num_features, device=z1.device).bool()
        cov_loss = (cov_z1[diag_mask].pow(2).sum() / num_features) + (cov_z2[diag_mask].pow(2).sum() / num_features)

        # Compute effective dimensions
        eig_z1 = torch.linalg.eigvalsh(cov_z1)
        eig_z2 = torch.linalg.eigvalsh(cov_z2)
        sum_ev_z1 = eig_z1.sum()
        sum_sq_ev_z1 = (eig_z1 ** 2).sum()
        sum_ev_z2 = eig_z2.sum()
        sum_sq_ev_z2 = (eig_z2 ** 2).sum()
        eff_dim_z1 = (sum_ev_z1 ** 2) / (sum_sq_ev_z1)
        eff_dim_z2 = (sum_ev_z2 ** 2) / (sum_sq_ev_z2)

        sim_component = self.lam * sim_loss
        var_component = self.mu * var_loss
        cov_component = self.nu * cov_loss
        total_loss = sim_component + var_component + cov_component

        # Total Loss
        if return_components:
            return total_loss, sim_component, var_component, cov_component, eff_dim_z1, eff_dim_z2
        else:
            return total_loss

class GaussianPosteriorNet(nn.Module):
    """Summaries -> Gaussian posterior over parameters: mean and Cholesky factor L of the covariance (Cov = L L^T).

    MLP as the authors' inference net (expander-style: Linear -> BatchNorm1d -> ReLU per hidden layer).
    Outputs n_params means and n_params(n_params+1)/2 lower-triangle entries; the diagonal goes through softplus.
    """

    def __init__(self, in_dim=16, n_params=2, hidden_units=(256, 256)):
        super().__init__()
        self.n_params = n_params
        n_tril = n_params * (n_params + 1) // 2
        self.net = make_expander(in_dim, [*hidden_units, n_params + n_tril])
        self.register_buffer("tril", torch.tril_indices(n_params, n_params), persistent=False)

    def forward(self, s):
        out = self.net(s)
        mean = out[:, :self.n_params]
        L = out.new_zeros(len(s), self.n_params, self.n_params)
        L[:, self.tril[0], self.tril[1]] = out[:, self.n_params:]
        L = torch.tril(L, -1) + torch.diag_embed(F.softplus(torch.diagonal(L, dim1=-2, dim2=-1)))
        return mean, L


def gaussian_nll(mean, L, theta):
    """Mean negative log-likelihood of theta under N(mean, L L^T)."""
    return -torch.distributions.MultivariateNormal(mean, scale_tril=L).log_prob(theta).mean()
