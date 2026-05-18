import torch
import torch.nn as nn
from torchvision import models
from rsl_rl.modules import ActorCritic


class MobileNetV3Encoder(nn.Module):
    def __init__(self, feature_dim=1024):
        super().__init__()
        self.backbone = models.mobilenet_v3_small(weights='DEFAULT')
        for param in self.backbone.parameters():
            param.requires_grad = False
        self.backbone.classifier = nn.Identity()
        # mobilenet_v3_small outputs 576 features before classifier
        self.fc = nn.Linear(576, feature_dim)

    def forward(self, x):
        x = self.backbone(x)
        return self.fc(x)


class MobileNetActorCritic(ActorCritic):
    """
    ActorCritic using frozen pretrained MobileNetV3Small for visual encoding.

    Observation layout (total 3208):
      obs[:, :3200] -> camera (3200 floats, from camera_data_rgb_flattened_aug)
      obs[:, 3200:] -> sensors: base_lin_vel(3) + base_ang_vel(3) + last_action(2) = 8
    """

    # Camera obs dims — must match what camera_data_rgb_flattened_aug produces
    CAMERA_OBS_DIM = 3200
    # height x width that MobileNet expects after reshaping CAMERA_OBS_DIM
    # 3200 = 1 channel * 40 * 80, or find your actual camera output shape
    # Check your mdp_sensors.camera_data_rgb_flattened_aug to confirm H, W, C
    CAMERA_H = 40
    CAMERA_W = 80
    CAMERA_C = 1   # grayscale after aug, or adjust if RGB
    OTHER_OBS_DIM = 8  # lin_vel(3) + ang_vel(3) + last_action(2)

    def __init__(
        self,
        num_actor_obs,
        num_critic_obs,
        num_actions,
        actor_hidden_dims=[64, 64],
        critic_hidden_dims=[64, 64],
        activation='relu',
        init_noise_std=1.0,
        **kwargs
    ):
        super().__init__(
            num_actor_obs=num_actor_obs,
            num_critic_obs=num_critic_obs,
            num_actions=num_actions,
            actor_hidden_dims=actor_hidden_dims,
            critic_hidden_dims=critic_hidden_dims,
            activation=activation,
            init_noise_std=init_noise_std,
            **kwargs
        )

        print("[MobileNetActorCritic] Initializing...")

        self.visual_encoder = MobileNetV3Encoder(feature_dim=1024)

        mobilenet_out = 1024
        total_features = mobilenet_out + self.OTHER_OBS_DIM  # 1032

        act_fn = nn.ReLU() if activation == "relu" else nn.ELU()

        def build_mlp(in_dim, hidden_dims, out_dim):
            layers = []
            prev = in_dim
            for h in hidden_dims:
                layers += [nn.Linear(prev, h), act_fn]
                prev = h
            layers.append(nn.Linear(prev, out_dim))
            return nn.Sequential(*layers)

        self.actor  = build_mlp(total_features, actor_hidden_dims, num_actions)
        self.critic = build_mlp(total_features, critic_hidden_dims, 1)

        print(f"[MobileNetActorCritic] Actor:  {total_features} -> {actor_hidden_dims} -> {num_actions}")
        print(f"[MobileNetActorCritic] Critic: {total_features} -> {critic_hidden_dims} -> 1")

    def _encode(self, obs):
        camera_flat = obs[:, :self.CAMERA_OBS_DIM]
        sensors     = obs[:, self.CAMERA_OBS_DIM:]

        # Reshape flat camera obs into (B, C, H, W) for MobileNet
        image = camera_flat.view(-1, self.CAMERA_C, self.CAMERA_H, self.CAMERA_W)

        # MobileNet expects 3-channel input — repeat if grayscale
        if self.CAMERA_C == 1:
            image = image.repeat(1, 3, 1, 1)

        visual_features = self.visual_encoder(image)
        return torch.cat([visual_features, sensors], dim=-1)

    def act(self, observations, **kwargs):
        return super().act(self._encode(observations), **kwargs)

    def act_inference(self, observations):
        return super().act_inference(self._encode(observations))

    def evaluate(self, critic_observations, **kwargs):
        return super().evaluate(self._encode(critic_observations), **kwargs)