from pathlib import Path
from copy import deepcopy
import argparse
import sys

ROOT_DIR = Path(__file__).resolve().parents[1]
SRC_DIR = ROOT_DIR / "src"

if str(SRC_DIR) not in sys.path:
    sys.path.insert(0, str(SRC_DIR))

from project15_kd.data.loaders import get_test_loader
from project15_kd.evaluation.evaluate import get_eval_data
from project15_kd.models.factory import get_model
from project15_kd.training.checkpoints import get_checkpoint_data
from project15_kd.training.engine import get_device
from project15_kd.training.losses import get_ce_loss
from project15_kd.utils.config import get_config_data
from project15_kd.utils.io import set_json_file


def get_arg_data():
    parser = argparse.ArgumentParser()
    parser.add_argument("--config")
    parser.add_argument("--checkpoint")
    parser.add_argument("--output-json", default="")
    return parser.parse_args()


def get_output_json_path(checkpoint_path, output_json):
    if output_json:
        return output_json
    checkpoint_file = Path(checkpoint_path).resolve()
    run_dir = checkpoint_file.parent.parent
    return str(run_dir / "artifacts" / "eval.json")


def main():
    arg_data = get_arg_data()
    config_data = deepcopy(get_config_data(arg_data.config))
    config_data["runtime"]["num_workers"] = 0
    model = get_model(config_data)
    state_data = get_checkpoint_data(arg_data.checkpoint)
    model.load_state_dict(state_data["model_state"])
    device = get_device(config_data)
    model = model.to(device)
    test_loader = get_test_loader(config_data, ROOT_DIR)
    loss_fn = get_ce_loss()
    eval_data = get_eval_data(model, test_loader, loss_fn, device)
    output_json = get_output_json_path(arg_data.checkpoint, arg_data.output_json)
    set_json_file(output_json, eval_data)
    print(f"wrote {output_json}")


if __name__ == "__main__":
    main()
