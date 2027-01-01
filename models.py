"""Dreamer V1 adapted for CARLA: world model, actor and value networks."""
import math

import torch
import torch.nn as nn
import torch.nn.functional as F


def mlp(inputs, outputs, hidden=300, layers=3):
    modules = []
    for _ in range(layers):
        modules += [nn.Linear(inputs, hidden), nn.ELU()]
        inputs = hidden
    return nn.Sequential(*modules, nn.Linear(hidden, outputs))


class RSSM(nn.Module):
    """Parts 2 and 3: recurrent state h, then prior and posterior over z."""

    def __init__(self, action_dim, embed_dim, deter=200, stoch=30, hidden=200):
        super().__init__()
        self.deter, self.stoch = deter, stoch
        self.pre = nn.Sequential(nn.Linear(stoch + action_dim, hidden), nn.ELU())
        self.gru = nn.GRUCell(hidden, deter)
        self.prior_net = mlp(deter, 2 * stoch, hidden, layers=1)
        self.post_net = mlp(deter + embed_dim, 2 * stoch, hidden, layers=1)

    def initial(self, batch, device):
        return (torch.zeros(batch, self.deter, device=device),
                torch.zeros(batch, self.stoch, device=device))

    @staticmethod
    def _dist(params):
        mean, std = params.chunk(2, -1)
        return mean, F.softplus(std) + 0.1

    def imagine_step(self, h, z, action):
        # PART 2: previous z + action -> linear (200); GRU adds previous h
        h = self.gru(self.pre(torch.cat([z, action], -1)), h)
        # PART 3a: prior sees h only, never the image
        mean, std = self._dist(self.prior_net(h))
        return h, mean + std * torch.randn_like(std), (mean, std)

    def observe_step(self, h, z, action, embed):
        h, _, prior = self.imagine_step(h, z, action)
        # PART 3b: posterior sees h (200) + embedding (1030) = 1230
        mean, std = self._dist(self.post_net(torch.cat([h, embed], -1)))
        return h, mean + std * torch.randn_like(std), prior, (mean, std)


class WorldModel(nn.Module):
    def __init__(self, action_dim=2, vector_dim=6, deter=200, stoch=30):
        super().__init__()
        # PART 1: CNN; flattening 256 x 2 x 2 gives 1024 (no linear layer)
        layers, channels = [], 3
        for out in (32, 64, 128, 256):  # 64 -> 31 -> 14 -> 6 -> 2
            layers += [nn.Conv2d(channels, out, 4, 2), nn.ReLU()]
            channels = out
        self.encoder = nn.Sequential(*layers, nn.Flatten())
        self.rssm = RSSM(action_dim, 1024 + vector_dim, deter, stoch)
        feat = deter + stoch
        # PART 4: decoder, from h + z (230) back to an image
        self.decoder = nn.Sequential(  # 1 -> 5 -> 13 -> 30 -> 64
            nn.Linear(feat, 1024), nn.Unflatten(1, (1024, 1, 1)),
            nn.ConvTranspose2d(1024, 128, 5, 2), nn.ReLU(),
            nn.ConvTranspose2d(128, 64, 5, 2), nn.ReLU(),
            nn.ConvTranspose2d(64, 32, 6, 2), nn.ReLU(),
            nn.ConvTranspose2d(32, 3, 6, 2))
        # PART 5: prediction heads, also from h + z
        self.vector_head = mlp(feat, vector_dim)
        self.reward_head = mlp(feat, 1)
        self.continue_head = mlp(feat, 1)

    def observe(self, image, vector, action):
        """Inputs are (batch, time, ...). action[:, t] is what led to image[:, t]."""
        b, t = action.shape[:2]
        embed = self.encoder(image.flatten(0, 1)).view(b, t, -1)
        embed = torch.cat([embed, vector], -1)  # 1024 + 6 = 1030
        h, z = self.rssm.initial(b, action.device)  # zero initialisation
        feats, priors, posts = [], [], []
        for i in range(t):
            h, z, prior, post = self.rssm.observe_step(h, z, action[:, i], embed[:, i])
            feats.append(torch.cat([h, z], -1))
            priors.append(torch.stack(prior))
            posts.append(torch.stack(post))
        return (torch.stack(feats, 1), torch.stack(priors, 2),
                torch.stack(posts, 2), (h, z))

    def loss(self, batch, free_nats=3.0):
        # ALL world model losses are calculated in this function
        image, vector = batch["image"], batch["vector"]
        feat, prior, post, _ = self.observe(image, vector, batch["action"])
        flat = feat.flatten(0, 1)
        recon = self.decoder(flat).view_as(image)
        image_loss = 0.5 * (recon - image).pow(2).sum((-3, -2, -1)).mean()
        vector_loss = 0.5 * (self.vector_head(feat) - vector).pow(2).sum(-1).mean()
        reward = self.reward_head(feat).squeeze(-1)
        reward_loss = 0.5 * (reward - batch["reward"]).pow(2).mean()
        continue_loss = F.binary_cross_entropy_with_logits(
            self.continue_head(feat).squeeze(-1), 1.0 - batch["terminated"])
        kl = torch.distributions.kl_divergence(
            torch.distributions.Normal(post[0], post[1]),
            torch.distributions.Normal(prior[0], prior[1])).sum(-1).mean()
        total = (image_loss + vector_loss + reward_loss + continue_loss
                 + torch.clamp(kl, min=free_nats))
        parts = {"image": image_loss, "vector": vector_loss, "reward": reward_loss,
                 "continue": continue_loss, "kl": kl}
        # feat is also returned: imagination starts from these states
        return total, {k: v.item() for k, v in parts.items()}, feat.detach()

    @torch.no_grad()
    def open_loop(self, batch, context=5, horizon=15):
        """See `context` frames, then imagine `horizon` frames from actions only."""
        _, _, _, (h, z) = self.observe(batch["image"][:, :context],
                                       batch["vector"][:, :context],
                                       batch["action"][:, :context])
        frames = []
        for i in range(context, context + horizon):
            h, z, _ = self.rssm.imagine_step(h, z, batch["action"][:, i])
            frames.append(self.decoder(torch.cat([h, z], -1)))
        return torch.stack(frames, 1)


class Actor(nn.Module):
    """feat -> action in [-1, 1] (tanh-squashed Gaussian)."""

    def __init__(self, feat_dim=230, action_dim=2):
        super().__init__()
        self.net = mlp(feat_dim, 2 * action_dim)
        self.init_std = math.log(math.exp(5.0) - 1.0)

    def forward(self, feat, sample=True):
        mean, std = self.net(feat).chunk(2, -1)
        mean = 5.0 * torch.tanh(mean / 5.0)
        std = F.softplus(std + self.init_std) + 1e-4
        if sample:
            mean = mean + std * torch.randn_like(std)
        return torch.tanh(mean)


class ValueModel(nn.Module):
    """feat -> expected future return."""

    def __init__(self, feat_dim=230):
        super().__init__()
        self.net = mlp(feat_dim, 1)

    def forward(self, feat):
        return self.net(feat).squeeze(-1)