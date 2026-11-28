import math
import pytest
import torch

from architecture import (
    AlphaZeroGomokuNet,
    AlphaZeroLoss,
    AlphaZeroResNet,
    SEBlock,
    SEResBlock,
    load_gomoku_model,
)

#SEBlock & SEResBlock

def test_se_block_preserves_shape_and_scales_channels():
    torch.manual_seed(42)
    se = SEBlock(channels=32, reduction=8)
    x = torch.randn(4, 32, 15, 15)

    out = se(x)
    # check shape
    assert out.shape == x.shape
    # Activation function is sigmoid ∈ (0, 1), so it can't grow
    assert torch.all(out.abs() <= x.abs() + 1e-6)
    # check if when x are zeros then output is zeros (return x*y) due to sigmoid function x won't be 0
    zeros = torch.zeros_like(x)
    assert torch.allclose(se(zeros), zeros)


def test_se_res_block_preserves_shape_and_backpropagates():
    torch.manual_seed(42)
    block = SEResBlock(channels=32, reduction=8)
    x = torch.randn(4, 32, 9, 9, requires_grad=True)

    out = block(x)
    assert out.shape == x.shape
    assert torch.isfinite(out).all()

    # check if operation (out += residual)  doesn't mess up training
    loss = out.mean()
    loss.backward()
    assert x.grad is not None
    assert torch.isfinite(x.grad).all()

# CNN & SE-ResNet

@pytest.mark.parametrize("model_cls", [AlphaZeroGomokuNet, AlphaZeroResNet])
@pytest.mark.parametrize("board_size", [9, 15])
def test_model_output_shapes_and_value_bounds(model_cls, board_size):
    torch.manual_seed(42)
    model = model_cls(board_size=board_size)

    model.train()
    x_train = torch.randn(4, 3, board_size, board_size)
    policy_logits, value = model(x_train)
    #test training states
    assert policy_logits.shape == (4, board_size * board_size)
    assert value.shape == (4, 1)
    assert torch.isfinite(policy_logits).all()
    assert torch.isfinite(value).all()
    assert torch.all((value >= -1.0) & (value <= 1.0))
    #test eval states
    model.eval()
    x_single = torch.randn(1, 3, board_size, board_size)
    with torch.no_grad():
        p_single, v_single = model(x_single)

    assert p_single.shape == (1, board_size * board_size)
    assert v_single.shape == (1, 1)
    assert torch.all((v_single >= -1.0) & (v_single <= 1.0))

# Verify that inference in eval() mode is strictly deterministic (bit-for-bit identical outputs for the same input).
@pytest.mark.parametrize("model_cls", [AlphaZeroGomokuNet, AlphaZeroResNet])
def test_model_eval_mode_is_deterministic(model_cls):
    torch.manual_seed(42)
    model = model_cls(board_size=15)
    model.eval()
    x = torch.randn(2, 3, 15, 15)

    with torch.no_grad():
        p1, v1 = model(x)
        p2, v2 = model(x)

    assert torch.equal(p1, p2)
    assert torch.equal(v1, v2)


@pytest.mark.parametrize(
    "model_factory",
    [
        lambda: AlphaZeroGomokuNet(board_size=5),
        lambda: AlphaZeroResNet(board_size=5, num_blocks=2, channels=16),
    ],
)

def test_gradient_flow_reaches_all_parameters(model_factory):
    torch.manual_seed(42)
    model = model_factory()
    model.train()
    criterion = AlphaZeroLoss()

    x = torch.randn(4, 3, 5, 5)
    target_pis = torch.softmax(torch.randn(4, 25), dim=1)
    target_rewards = torch.tensor([1.0, -1.0, 0.0, 1.0])

    policy_logits, value_preds = model(x)
    loss = criterion(policy_logits, value_preds, target_pis, target_rewards)
    loss.backward()

    for name, param in model.named_parameters():
        if param.requires_grad:
            assert param.grad is not None, f"No gradient for: {name}"
            assert torch.isfinite(param.grad).all(), f"NaN/Inf in: {name}"


# AlphaZeroLoss and SANITY CHECK

#check math for error calculation
def test_alphazero_loss_matches_analytical_value():
    criterion = AlphaZeroLoss()

    policy_logits = torch.zeros((2, 4), dtype=torch.float32)
    target_pis = torch.tensor(
        [
            [1.0, 0.0, 0.0, 0.0],
            [0.25, 0.25, 0.25, 0.25],
        ],
        dtype=torch.float32,
    )
    value_preds = torch.tensor([[0.5], [-0.5]], dtype=torch.float32)
    target_rewards = torch.tensor([1.0, -1.0], dtype=torch.float32)

    loss = criterion(policy_logits, value_preds, target_pis, target_rewards)
    expected_loss = 0.25 + math.log(4)

    assert loss.item() == pytest.approx(expected_loss, rel=1e-5)

#check near 0 prediction
def test_alphazero_loss_near_zero_on_perfect_prediction():
    criterion = AlphaZeroLoss()

    policy_logits = torch.tensor([[50.0, -50.0, -50.0, -50.0]], dtype=torch.float32)
    target_pis = torch.tensor([[1.0, 0.0, 0.0, 0.0]], dtype=torch.float32)
    value_preds = torch.tensor([[1.0]], dtype=torch.float32)
    target_rewards = torch.tensor([1.0], dtype=torch.float32)

    loss = criterion(policy_logits, value_preds, target_pis, target_rewards)
    assert loss.item() == pytest.approx(0.0, abs=1e-5)


@pytest.mark.parametrize(
    "model_factory",
    [
        lambda: AlphaZeroGomokuNet(board_size=5),
        lambda: AlphaZeroResNet(board_size=5, num_blocks=1, channels=16),
    ],
)

# check single batch
def test_single_batch_overfit_reduces_loss(model_factory):
    torch.manual_seed(42)
    model = model_factory()
    model.train()
    optimizer = torch.optim.Adam(model.parameters(), lr=1e-3)
    criterion = AlphaZeroLoss()

    x = torch.randn(4, 3, 5, 5)
    target_pis = torch.zeros(4, 25)
    target_pis[torch.arange(4), [0, 6, 12, 24]] = 1.0
    target_rewards = torch.tensor([1.0, -1.0, 1.0, -1.0])

    losses = []
    for _ in range(25):
        optimizer.zero_grad()
        logits, values = model(x)
        loss = criterion(logits, values, target_pis, target_rewards)
        loss.backward()
        optimizer.step()
        losses.append(loss.item())

    assert losses[-1] < losses[0] * 0.5



# check if models are correctly read
@pytest.mark.parametrize("model_cls", [AlphaZeroGomokuNet, AlphaZeroResNet])
def test_load_gomoku_model_autodetects_architecture(tmp_path, model_cls):
    torch.manual_seed(42)
    original_model = model_cls(board_size=15)
    original_model.eval()

    checkpoint_path = tmp_path / f"{model_cls.__name__}.pt"
    torch.save(original_model.state_dict(), checkpoint_path)

    loaded_model = load_gomoku_model(str(checkpoint_path), device="cpu", board_size=15)

    assert isinstance(loaded_model, model_cls)
    assert loaded_model.training is False
    assert next(loaded_model.parameters()).device.type == "cpu"

    x = torch.randn(2, 3, 15, 15)
    with torch.no_grad():
        orig_p, orig_v = original_model(x)
        load_p, load_v = loaded_model(x)

    assert torch.allclose(orig_p, load_p, atol=1e-6)
    assert torch.allclose(orig_v, load_v, atol=1e-6)