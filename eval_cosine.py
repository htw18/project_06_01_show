import torch
from transformers import AutoTokenizer
import argparse
import json
import os
import random

from optimizer_project06task01 import Project06Task01Optimizer

from phi3.modeling_phi3_model_parallel import Phi3ForCausalLM, logging
from phi3.configuration_phi3 import Phi3Config

from util.dataset import get_dataset
from train import get_correlation_training_parameter, get_optimizer, eval

RANDOM_SEED = '589648'

logger = logging.get_logger(__name__)

def get_args():
    parser = argparse.ArgumentParser()

    parser.add_argument('--config-path', type=str, default='/dir/of/model/config.json')
    parser.add_argument('--model-path', type=str, default='/dir/of/model/phi3.pt')
    parser.add_argument('--tokenizer-path', type=str, default='/dir/of/model/phi3_tokenizer')
    parser.add_argument('--train-dataset-path', type=str, default='/dir/of/dataset/codeforces/train.json')
    parser.add_argument('--test-dataset-path', type=str, default='/dir/of/dataset/codeforces/test.json')

    parser.add_argument('--eval-begin-index', type=int, default=0)
    parser.add_argument('--eval-end-index', type=int, default=100)
    
    parser.add_argument('--num-gpus', type=int, default=4)
    parser.add_argument('--freeze-20', action='store_true')
    
    parser.add_argument('--max-length', type=int, default=4096)
    parser.add_argument('--lr', type=float, default=1e-6)
    parser.add_argument('--pseudo-lr', type=float, default=1e-9)
    parser.add_argument('--num-neg-data', type=int, default=0)
    parser.add_argument('--neg-data-alpha', type=float, default=1.0)

    parser.add_argument('--ckp-step', type=int, default=0)
    parser.add_argument('--save-dir', type=str, default='/cosine/save/dir')
    parser.add_argument('--experiment-name', type=str, default='eval_cosine')

    parser.add_argument('--set-ct-parameter', action='store_true')
    parser.add_argument('--theta-all', action='store_true')
    parser.add_argument('--theta-attn', action='store_true')
    parser.add_argument('--theta-attn-o', action='store_true')
    parser.add_argument('--theta-attn-qkv', action='store_true')
    parser.add_argument('--theta-mlp', action='store_true')
    parser.add_argument('--theta-mlp-up', action='store_true')
    parser.add_argument('--theta-mlp-down', action='store_true')
    parser.add_argument('--theta-ln-1', action='store_true')
    parser.add_argument('--theta-ln-2', action='store_true')
    parser.add_argument('--psi-all', action='store_true')
    parser.add_argument('--psi-attn', action='store_true')
    parser.add_argument('--psi-attn-o', action='store_true')
    parser.add_argument('--psi-attn-qkv', action='store_true')
    parser.add_argument('--psi-mlp', action='store_true')
    parser.add_argument('--psi-mlp-up', action='store_true')
    parser.add_argument('--psi-mlp-down', action='store_true')
    parser.add_argument('--psi-ln-1', action='store_true')
    parser.add_argument('--psi-ln-2', action='store_true')

    return parser.parse_args()

def init(args):
    if args.model_path == '':
        raise ValueError('[Project06Task01] need to specify model_path.')

    configuration = Phi3Config.from_pretrained(args.config_path)
    configuration.use_cache = False
    configuration._attn_implementation = 'flash_attention_2'
    configuration._pre_quantization_dtype = torch.bfloat16

    ct_parameter = None
    if args.set_ct_parameter:
        ct_parameter = get_correlation_training_parameter(args)
    else:
        raise ValueError('[Project06Task01] must set ct_parameter.')
    model = Phi3ForCausalLM(configuration, num_gpus=args.num_gpus, freeze_20=args.freeze_20, ct_parameter=ct_parameter)
    model.load_state_dict(torch.load(args.model_path, map_location=torch.device('cpu')))
    
    optimizer = get_optimizer(model, ct_parameter, args)

    tokenizer = AutoTokenizer.from_pretrained(args.tokenizer_path)
    random.seed(RANDOM_SEED)
    train_dataset = get_dataset(
        tokenizer,
        args.train_dataset_path,
        args.max_length,
        begin_index=args.eval_begin_index,
        end_index=args.eval_end_index,
    )
    test_dataset = get_dataset(
        tokenizer,
        args.test_dataset_path,
        args.max_length,
        begin_index=args.eval_begin_index,
        end_index=args.eval_end_index,
    )
    eval_dataset = train_dataset + test_dataset
    logger.warning(f'[Info: Project06Task01] finished dataset tokenization, dataset size: {len(eval_dataset)}')
    return model, optimizer, eval_dataset

def eval_cosine(
    model: Phi3ForCausalLM,
    optimizer: Project06Task01Optimizer,
    eval_dataset,
    args,
):
    save_dir = args.save_dir
    if not os.path.exists(save_dir):
        raise ValueError('[Project06Task01] save directory does not exists.')
    save_dir = (
        args.save_dir + '/' + args.experiment_name +
        f'_lr_{str(args.lr)}_plr_{str(args.pseudo_lr)}_' +
        f'negdatanum_{str(args.num_neg_data)}_negdataalpha_{str(args.neg_data_alpha)}_' +
        f'gradaccstep_{str(args.gradient_accumulation_steps)}_ckp_{str(args.ckp_step).zfill(6)}.json'
    )
    
    model.train()
    model.ct_theta_grad()

    eval_loss, result = eval(model, optimizer, eval_dataset, return_result=True, log=True)
    
    with open(save_dir, 'w') as writer:
        writer.write(json.dumps(result, indent=4))
    cosine_train = sum([_['cosine'] for _ in result[:len(result) // 2]]) / (len(result) // 2)
    cosine_train_mismatch = sum([_['cosine_mismatch'] for _ in result[:len(result) // 2]]) / (len(result) // 2)
    cosine_test = sum([_['cosine'] for _ in result[len(result) // 2:]]) / (len(result) // 2)
    cosine_test_mismatch = sum([_['cosine_mismatch'] for _ in result[len(result) // 2:]]) / (len(result) // 2)
    logger.warning((
        f'[Info: Project06Task01] cosine:' +
        f'\n\ttrain: {cosine_train:.4}\n\ttrain_mismatch: {cosine_train_mismatch:.4}' +
        f'\n\ttest: {cosine_test:.4}\n\ttest_mismatch: {cosine_test_mismatch:.4}'))
    return

def main():
    args = get_args()
    model, optimizer, eval_dataset = init(args)
    eval_cosine(model, optimizer, eval_dataset, args)
    return

if __name__ == "__main__":
    main()
