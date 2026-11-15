import torch
import torch.nn as nn
import torch.nn.functional as F

class AlphaZeroGomokuNet(nn.Module):
    def __init__(self, board_size=15):
        super().__init__()
        self.board_size = board_size
        self.shared_core = nn.Sequential(
            nn.Conv2d(3, 64, kernel_size=5, padding=2), nn.GELU(),
            nn.Conv2d(64, 128, kernel_size=5, padding=2), nn.GELU(),
            nn.Conv2d(128, 128, kernel_size=3, padding=1), nn.GELU(),
            nn.Conv2d(128, 64, kernel_size=3, padding=1), nn.GELU()
        )
        self.policy_conv = nn.Conv2d(64, 2, kernel_size=1)
        self.policy_fc = nn.Linear(2 * board_size * board_size, board_size * board_size)
        self.value_conv = nn.Conv2d(64, 1, kernel_size=1)
        self.value_fc1 = nn.Linear(1 * board_size * board_size, 64)
        self.value_fc2 = nn.Linear(64, 1)

    def forward(self, x):
        x = self.shared_core(x)
        p = F.gelu(self.policy_conv(x))
        p = p.view(-1, 2 * self.board_size * self.board_size)
        policy_logits = self.policy_fc(p)
        v = F.gelu(self.value_conv(x))
        v = v.view(-1, 1 * self.board_size * self.board_size)
        v = F.gelu(self.value_fc1(v))
        value = torch.tanh(self.value_fc2(v))

        return policy_logits, value


class SEBlock(nn.Module):
    def __init__(self, channels, reduction=8):
        super().__init__()
        self.fc1 = nn.Linear(channels, channels // reduction)
        self.fc2 = nn.Linear(channels // reduction, channels)

    def forward(self, x):
        # Global Average Pooling po wymiarach planszy (H, W) -> (B, C)
        y = x.mean(dim=(-2, -1))
        y = F.gelu(self.fc1(y))
        y = torch.sigmoid(self.fc2(y)).unsqueeze(-1).unsqueeze(-1)
        return x * y


class SEResBlock(nn.Module):
    def __init__(self, channels, reduction=8):
        super().__init__()
        self.conv1 = nn.Conv2d(channels, channels, kernel_size=3, padding=1, bias=False)
        self.bn1 = nn.BatchNorm2d(channels)
        self.conv2 = nn.Conv2d(channels, channels, kernel_size=3, padding=1, bias=False)
        self.bn2 = nn.BatchNorm2d(channels)
        self.se = SEBlock(channels, reduction)

    def forward(self, x):
        residual = x
        out = F.gelu(self.bn1(self.conv1(x)))
        out = self.bn2(self.conv2(out))
        out = self.se(out)
        out += residual
        return F.gelu(out)


class AlphaZeroResNet(nn.Module):
    def __init__(self, board_size=15, num_blocks=6, channels=128):
        super().__init__()
        self.board_size = board_size

        self.stem = nn.Sequential(
            nn.Conv2d(3, channels, kernel_size=3, padding=1, bias=False),
            nn.BatchNorm2d(channels),
            nn.GELU()
        )

        self.res_blocks = nn.Sequential(
            *[SEResBlock(channels) for _ in range(num_blocks)]
        )

        self.policy_conv = nn.Conv2d(channels, 4, kernel_size=1, bias=False)
        self.policy_bn = nn.BatchNorm2d(4)
        self.policy_fc = nn.Linear(4 * board_size * board_size, board_size * board_size)

        self.value_conv = nn.Conv2d(channels, 4, kernel_size=1, bias=False)
        self.value_bn = nn.BatchNorm2d(4)
        self.value_fc1 = nn.Linear(4 * board_size * board_size + 2 * channels, 128)
        self.value_fc2 = nn.Linear(128, 1)

    def forward(self, x):
        bs = self.board_size
        x = self.stem(x)
        x = self.res_blocks(x)

        # Policy
        p = F.gelu(self.policy_bn(self.policy_conv(x)))
        p = p.view(-1, 4 * bs * bs)
        policy_logits = self.policy_fc(p)

        v_spatial = F.gelu(self.value_bn(self.value_conv(x)))
        v_spatial = v_spatial.view(-1, 4 * bs * bs)
        v_mean = x.mean(dim=(-2, -1))
        v_max = x.amax(dim=(-2, -1))
        v = torch.cat([v_spatial, v_mean, v_max], dim=1)

        v = F.gelu(self.value_fc1(v))
        value = torch.tanh(self.value_fc2(v))

        return policy_logits, value

class AlphaZeroLoss(nn.Module):
    def __init__(self):
        super().__init__()

    def forward(self, policy_logits, value_preds, target_pis, target_rewards):
        value_loss = F.mse_loss(value_preds.view(-1), target_rewards)
        log_probs = F.log_softmax(policy_logits, dim=1)
        policy_loss = -torch.sum(target_pis * log_probs) / target_pis.size(0)
        return value_loss + policy_loss


def load_gomoku_model(path, device=None, board_size=15):
    if device is None:
        device = "cuda" if torch.cuda.is_available() else "cpu"
    state_dict = torch.load(path, map_location=device, weights_only=True)
    if any(k.startswith("res_blocks") for k in state_dict.keys()):
        model = AlphaZeroResNet(board_size=board_size).to(device)
    else:
        model = AlphaZeroGomokuNet(board_size=board_size).to(device)
    model.load_state_dict(state_dict)
    model.eval()
    return model