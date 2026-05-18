import os
import numpy as np
from obspy.io.segy.segy import _read_segy
import re
import logging

logging.basicConfig(level=logging.INFO, format='%(asctime)s - %(name)s - %(levelname)s - %(message)s')
logger = logging.getLogger(__name__)

DATASET_PATH = './datasets/results_100_bodies_7_pow'

def read_segy(
        path_to_exp: str,
        exp: str,
        inner_path: str = 'output'
    ) -> dict[str, np.ndarray]:
    if not os.path.isdir(path_to_exp):
        raise FileNotFoundError(f'Error path {path_to_exp}')

    pathes = {
        'Ux': os.path.join(path_to_exp, exp, inner_path, 'result_Ux.sgy'),
        'Uy': os.path.join(path_to_exp, exp, inner_path, 'result_Uy.sgy'),
        'Vx': os.path.join(path_to_exp, exp, inner_path, 'result_Vx.sgy'),
        'Vy': os.path.join(path_to_exp, exp, inner_path, 'result_Vy.sgy'),
        'Ax': os.path.join(path_to_exp, exp, inner_path, 'result_Ax.sgy'),
        'Ay': os.path.join(path_to_exp, exp, inner_path, 'result_Ay.sgy')
    }
    
    tensors = {}

    for name, path in pathes.items():
        if os.path.isfile(path):
            try:
                seg = _read_segy(path).traces
                seg = np.array([trace.data for trace in seg])

                tensors[name] = seg[::-1]
            except Exception as e:
                print(f"Error reading {path}: {e}")
                raise e

    return tensors


def get_seysmic_tensor(path_to_exp: str, exp: str, inner_path: str='output'):
    logger.info(f"Reading {exp}")
        
    tensor = read_segy(
        path_to_exp, 
        exp=exp,
        inner_path=inner_path
    )
    tensor_shape = tensor[list(tensor.keys())[0]].shape
    logger.info(f"Tensor shape: {tensor_shape}")

    time_line = np.arange(tensor_shape[-1]) / tensor_shape[-1]

    return tensor, time_line

DATASET_PATH = os.path.join('datasets',"results_100_bodies_7_pow")
exp = "run_0054"
inner_path = "sgy"

tensor, time_line = get_seysmic_tensor(DATASET_PATH, exp, inner_path)

PREPARED_DATASET_PATH = 'datasets_prepared'
os.makedirs(PREPARED_DATASET_PATH, exist_ok=True)

min_len = 30446
num_sensors = 40

inner_path = 'sgy'
channels = ['Ux', 'Uy', 'Vx', 'Vy', 'Ax', 'Ay']

all_tensors = []

for exp in os.listdir(DATASET_PATH):
    exp_path = os.path.join(DATASET_PATH, exp, inner_path)
    
    os.makedirs(os.path.join(PREPARED_DATASET_PATH, exp), exist_ok=True)
    out_path = os.path.join(PREPARED_DATASET_PATH, exp)

    if not os.path.isdir(exp_path):
        continue

    tensor, time_line = get_seysmic_tensor(DATASET_PATH, exp, inner_path)
    exp_tensor = np.stack([tensor[k][:num_sensors, :min_len] for k in channels])

    np.save(os.path.join(out_path, 'tensor.npy'), exp_tensor,  True)

    all_tensors.append(exp_tensor)


dataset = np.stack(all_tensors, axis=0)

PREPARED_DATASET_PATH = os.path.join('datasets_prepared/dataset.npy')
np.save(PREPARED_DATASET_PATH, dataset, True)