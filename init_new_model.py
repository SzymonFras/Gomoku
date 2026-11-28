from architecture import AlphaZeroGomokuNet, AlphaZeroResNet, AlphaZeroLoss
import torch
import torch.optim as optim
from torch.utils.data import Dataset, DataLoader
import numpy as np
import random
from gomoku_engine import GomokuEngine
from players import heuristic_player
import os
from rl_train import get_sliding_window_data, RLDataset, train_rl_epoch


def generate_warmup_data(num_games=1000, output_path="Data_rfl/warmup_buffer.pt", opening_moves_k=2):
    print(f"Generating {num_games} warmup games")
    os.makedirs('Data_rfl', exist_ok=True)
    all_data = []

    center_coords = [6, 7, 8]
    central_moves = [(r, c) for r in center_coords for c in center_coords]

    for i in range(num_games):
        engine = GomokuEngine()
        game_history = []
        opening_moves = random.sample(central_moves, k=opening_moves_k)
        for r, c in opening_moves:
            engine.make_move(r, c)

        while not engine.is_game_over:
            current_p = engine.current_player
            row, col = heuristic_player(engine)

            pi = np.zeros(engine.board_size * engine.board_size, dtype=np.float32)
            action_idx = row * engine.board_size + col
            pi[action_idx] = 1.0

            board_np = np.array(engine.board)
            channel_my = (board_np == current_p).astype(np.float32)
            channel_opp = (board_np == ('O' if current_p == 'X' else 'X')).astype(np.float32)
            channel_empty = (board_np == '.').astype(np.float32)
            state_3c = np.stack([channel_my, channel_opp, channel_empty], axis=0)

            game_history.append({'player': current_p, 'state': state_3c, 'pi': pi})
            engine.make_move(row, col)

        winner = engine.winner
        for step in game_history:
            if winner == 'Draw':
                reward = 0.0
            elif step['player'] == winner:
                reward = 1.0
            else:
                reward = -1.0
            state = step['state']
            pi_2d = step['pi'].reshape(engine.board_size, engine.board_size)

            for k in range(4):
                rot_state = np.rot90(state, k=k, axes=(1, 2))
                rot_pi = np.rot90(pi_2d, k=k)
                all_data.append((rot_state.copy(), rot_pi.flatten().copy(), reward))

                flip_state = np.flip(rot_state, axis=2)
                flip_pi = np.fliplr(rot_pi)
                all_data.append((flip_state.copy(), flip_pi.flatten().copy(), reward))

        if (i + 1)%100==0:
            print(f"Game {i + 1}/{num_games} finished. Result: {winner}. Moves: {engine.move_number}")

    torch.save(all_data, output_path)
    print(f"Saving {len(all_data)} moves to {output_path}")

def init_fresh_alphazero_model(models_dir="models_new", filename="model_1_rl.pt", arch="resnet", board_size=15):
    os.makedirs(models_dir, exist_ok=True)
    if arch == "resnet":
        model = AlphaZeroResNet(board_size=board_size)
    elif arch == "classic":
        model = AlphaZeroGomokuNet()
    else:
        raise ValueError(f"Unknown architecture: '{arch}'. Use 'resnet' or 'classic'.")
    save_path = os.path.join(models_dir, filename)
    torch.save(model.state_dict(), save_path)

    print(f"Sucessfully saved model to {save_path}")
def bootstrap_resnet_from_buffer(save_path="models/model_1_rl.pt", num_files=12,
                                 epochs=8, batch_size=512, lr=0.0005, weight_decay=0.0001):

    device = torch.device('cuda' if torch.cuda.is_available() else 'cpu')
    print(f"[*] Warmup for AlphaZeroResNet: {device}")

    data_path, total_samples, files_used = get_sliding_window_data(
        window_size=num_files,
        target_moves=1,
        output_path="Data_rfl/resnet_warmstart_buffer.pt",
        only_winners=False
    )
    print(f"[*] Loaded {total_samples} samples from {files_used} last files.")

    model = AlphaZeroResNet(board_size=15).to(device)
    dataset = RLDataset(data_path)
    loader = DataLoader(dataset, batch_size=batch_size, shuffle=True)

    optimizer = optim.AdamW(model.parameters(), lr=lr, weight_decay=weight_decay)
    scheduler = optim.lr_scheduler.CosineAnnealingLR(optimizer, T_max=epochs, eta_min=1e-5)
    criterion = AlphaZeroLoss()
    scaler = torch.amp.GradScaler(device.type, enabled=(device.type == 'cuda'))

    for epoch in range(epochs):
        loss = train_rl_epoch(model, loader, optimizer, criterion, device, scaler)
        current_lr = scheduler.get_last_lr()[0]
        scheduler.step()
        print(f"Warm-Start Epoch {epoch + 1}/{epochs} | Loss: {loss:.4f} | LR: {current_lr:.6f}")

    torch.save(model.state_dict(), save_path)
    print(f"[*] New model saved: {save_path}")
    return save_path

if __name__ == "__main__":
    init_fresh_alphazero_model(arch="resnet")
    #generate_warmup_data(num_games=1000, output_path="Data_rfl/warmup_buffer.pt")
    #bootstrap_resnet_from_buffer()