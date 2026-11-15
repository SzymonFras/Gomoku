import yaml

def main_rl_loop_params():
    config = load_config()
    return config['main_rl_loop']

def evaluate_candidate_params():
    config = load_config()
    return config['evaluate_candidate']

def generate_bootstrapping_data_params():
    config = load_config()
    return config['generator']

def run_rl_training_params():
    config = load_config()
    return config['CNN']

def gui_params():
    config = load_config()['gui']
    return {
        'path': config['path'],
        'num_simulations': config['num_simulations'],
        'c_puct': config['c_puct'],
        'human_starts': config['human_starts']
    }
def load_config(config_path="config.yaml"):
    with open(config_path, 'r', encoding='utf-8') as file:
        config_dict = yaml.safe_load(file)
    return config_dict

