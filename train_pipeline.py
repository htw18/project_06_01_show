import torch
from transformers import AutoTokenizer
import argparse
import json
import random
import time

from optimizer_project06task01 import (
    PARAM_OPERATION_COPY,
    PARAM_OPERATION_CUT,
    PARAM_OPERATION_ADD,
    PARAM_OPERATION_DOT,
    PARAM_OPERATION_MUL,
    PARAM_OPERATE_OBJECT_MODEL_PARAM,
    PARAM_OPERATE_OBJECT_MODEL_PARAM_GRADIENT,
    PARAM_OPERATE_OBJECT_BUFFER_PARAM_0,
    PARAM_OPERATE_OBJECT_BUFFER_PARTIAL_PARAM_A,
    PARAM_OPERATE_OBJECT_BUFFER_PARTIAL_PARAM_B,
    PARAM_OPERATE_OBJECT_BUFFER_PARTIAL_PARAM_A_PRIME,
    PARAM_OPERATE_OBJECT_BUFFER_PARTIAL_PARAM_B_PRIME,
    PARAM_OPERATE_OBJECT_BUFFER_PRACTICAL_GRADIENT,
    PARAM_OPERATE_FIELD_THETA_ONLY,
    PARAM_OPERATE_FIELD_THETA_PSI,
    PARAM_OPERATE_FIELD_PSI_ONLY,
    Project06Task01Optimizer,
)

from phi3.modeling_phi3_pipeline_parallel import Phi3ForCausalLM, logging
from phi3.configuration_phi3 import Phi3Config

from util.dataset import get_dataset
from util.calculate_loss import calculate_loss
from util.pipeline import train_pipeline, THREAD_PROCESS_FORWARD, THREAD_PROCESS_BACKWARD

CKP_STEP = '[step_149649]'
SAVE_OPT_MODE = ['DoNotSave', 'SaveAtTheEnd', 'SaveWithModel']
RANDOM_SEED = '571816'
LOOP_SLEEP = 0.001

logger = logging.get_logger(__name__)

def get_args():
    parser = argparse.ArgumentParser()
    
    # basic
    parser.add_argument('--config-path', type=str, default='/dir/of/model/config.json')
    parser.add_argument('--model-path', type=str, default='/dir/of/model/phi3.pt')
    parser.add_argument('--tokenizer-path', type=str, default='/dir/of/model/phi3_tokenizer')
    parser.add_argument('--train-dataset-path', type=str, default='/dir/of/dataset/codeforces/train.json')
    parser.add_argument('--eval-dataset-path', type=str, default='/dir/of/dataset/codeforces/eval.json')
    
    # debug
    parser.add_argument('--debug', action='store_true')

    # eval
    parser.add_argument('--do-eval', action='store_true')

    # device
    parser.add_argument('--num-gpus', type=int, default=8)
    parser.add_argument('--freeze', type=int, default=18)

    # superparameters
    parser.add_argument('--max-length', type=int, default=4096)
    parser.add_argument('--lr', type=float, default=1e-6)
    parser.add_argument('--pseudo-lr', type=float, default=1e-9)
    parser.add_argument('--neg-data-num', type=int, default=0)
    parser.add_argument('--neg-data-alpha', type=float, default=1.0)
    parser.add_argument('--epochs', type=int, default=4)
    parser.add_argument('--grad-acc-steps', type=int, default=8)
    parser.add_argument('--eval-grad-acc-steps', type=int, default=100)
    
    # save
    parser.add_argument('--log-save-dir', type=str, default='/log/save/dir')
    parser.add_argument('--experiment-name', type=str, default='train_phi3_pipeline')
    
    # training resume
    parser.add_argument('--ckp-opt-path', type=str, default='')
    parser.add_argument('--begin-step', type=int, default=0)
    parser.add_argument('--save-opt-mode', type=str, default=SAVE_OPT_MODE[1])
    parser.add_argument('--ckp-save-dir', type=str, default='/ckp/save/dir')

    # correlation training parameter setting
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

def get_correlation_training_parameter(args):
    theta, psi = [], []

    if args.theta_all:
        theta.append('self_attn.o_proj.weight')
        theta.append('self_attn.qkv_proj.weight')
        theta.append('mlp.gate_up_proj.weight')
        theta.append('mlp.down_proj.weight')
        theta.append('input_layernorm.weight')
        theta.append('post_attention_layernorm.weight')
    else:
        if args.theta_attn:
            theta.append('self_attn.o_proj.weight')
            theta.append('self_attn.qkv_proj.weight')
        else:
            if args.theta_attn_o:
                theta.append('self_attn.o_proj.weight')
            if args.theta_attn or args.theta_attn_qkv:
                theta.append('self_attn.qkv_proj.weight')
        if args.theta_mlp:
            theta.append('mlp.gate_up_proj.weight')
            theta.append('mlp.down_proj.weight')
        else:
            if args.theta_mlp or args.theta_mlp_up:
                theta.append('mlp.gate_up_proj.weight')
            if args.theta_mlp or args.theta_mlp_down:
                theta.append('mlp.down_proj.weight')
        if args.theta_ln_1:
            theta.append('input_layernorm.weight')
        if args.theta_ln_2:
            theta.append('post_attention_layernorm.weight')
    
    if args.psi_all:
        psi.append('self_attn.o_proj.weight')
        psi.append('self_attn.qkv_proj.weight')
        psi.append('mlp.gate_up_proj.weight')
        psi.append('mlp.down_proj.weight')
        psi.append('input_layernorm.weight')
        psi.append('post_attention_layernorm.weight')
    else:
        if args.psi_attn:
            psi.append('self_attn.o_proj.weight')
            psi.append('self_attn.qkv_proj.weight')
        else:
            if args.psi_attn or args.psi_attn_o:
                psi.append('self_attn.o_proj.weight')
            if args.psi_attn or args.psi_attn_qkv:
                psi.append('self_attn.qkv_proj.weight')
        if args.psi_mlp:
            psi.append('mlp.gate_up_proj.weight')
            psi.append('mlp.down_proj.weight')
        else:
            if args.psi_mlp or args.psi_mlp_up:
                psi.append('mlp.gate_up_proj.weight')
            if args.psi_mlp or args.psi_mlp_down:
                psi.append('mlp.down_proj.weight')
        if args.psi_ln_1:
            psi.append('input_layernorm.weight')
        if args.psi_ln_2:
            psi.append('post_attention_layernorm.weight')
    
    return {
        'theta': theta,
        'psi': psi,
        'all': list(set(theta + psi)),
        'theta_only': [_ for _ in theta if _ not in psi],
        'psi_only': [_ for _ in psi if _ not in theta],
        'theta_psi': [_ for _ in theta if _ in psi],
    }

def get_optimizer(args, model: Phi3ForCausalLM, ct_parameter) -> Project06Task01Optimizer:
    parameters_theta_only = {}
    parameters_psi_only = {}
    parameters_theta_psi = {}
    for n, p in model.named_parameters():
        if not p.requires_grad:
            continue
        found = False
        for text in ct_parameter['theta_only']:
            if text in n:
                parameters_theta_only[n] = p
                found = True
                break
        if found:
            continue
        for text in ct_parameter['psi_only']:
            if text in n:
                parameters_psi_only[n] = p
                found = True
                break
        if found:
            continue
        for text in ct_parameter['theta_psi']:
            if text in n:
                parameters_theta_psi[n] = p
                found = True
                break                
    optimizer = Project06Task01Optimizer(
        parameters_theta_only,
        parameters_theta_psi,
        parameters_psi_only,
        args.lr,
        args.pseudo_lr,
        args.num_gpus,
        args.freeze,
        args.neg_data_num,
    )
    return optimizer

def init(args):
    configuration = Phi3Config.from_pretrained(args.config_path)
    configuration.use_cache = False
    configuration._attn_implementation = 'flash_attention_2'
    configuration._pre_quantization_dtype = torch.bfloat16

    ct_parameter = None
    if args.set_ct_parameter:
        ct_parameter = get_correlation_training_parameter(args)
    else:
        raise ValueError('[Project06Task01] must set ct_parameter.')
    model = Phi3ForCausalLM(
        configuration,
        num_gpus=args.num_gpus,
        freeze=args.freeze,
        ct_parameter=ct_parameter)
    model.load_state_dict(torch.load(args.model_path, map_location=torch.device('cpu')))

    optimizer = get_optimizer(args, model, ct_parameter)
    
    if args.ckp_opt_path != '':
        optimizer.load_state_dict(torch.load(args.ckp_opt_path))
        logger.warning(f'[Info: Project06Task01] resume training from {args.ckp_opt_path}.')
    if args.save_opt_mode not in SAVE_OPT_MODE:
        raise ValueError('[Project06Task01] Invalid optimizer saving mode.')
    
    tokenizer = AutoTokenizer.from_pretrained(args.tokenizer_path)
    random.seed(RANDOM_SEED)
    train_dataset = get_dataset(tokenizer, args.train_dataset_path, args.max_length, num_neg_data=args.neg_data_num)
    if args.do_eval != False:
        eval_dataset = get_dataset(tokenizer, args.eval_dataset_path, args.max_length)
    else:
        eval_dataset = None
    if args.debug:
        train_dataset = train_dataset[0: args.grad_acc_steps * args.eval_grad_acc_steps]
        logger.warning(f'[Info: Project06Task01] debug.')
        if eval_dataset != None:
            eval_dataset = eval_dataset[0:2]
    logger.warning(
        '[Info: Project06Task01] finished dataset tokenization, ' +
        f'train dataset size: {len(train_dataset)}, eval dataset size: {(len(eval_dataset) if eval_dataset else 0)}.'
    )
    
    return model, optimizer, train_dataset, eval_dataset

def prepare_training(args, tdl):
    epochs = args.epochs
    gas = args.grad_acc_steps
    egas = args.eval_grad_acc_steps
    grad_times = (epochs * tdl) // gas + (1 if (epochs * tdl) % gas != 0 else 0)
    eval_times = (epochs * tdl) // (gas * egas) + (1 if (epochs * tdl) % (gas * egas) != 0 else 0)

    parameters_field = (
        f'/{args.experiment_name}_lr_{str(args.lr)}_plr_{str(args.pseudo_lr)}_' +
        f'ndn_{str(args.neg_data_num)}_nda_{str(args.neg_data_alpha)}_gas_{str(gas)}_')
    ckp_save_dir = args.ckp_save_dir + parameters_field
    log_save_dir = args.log_save_dir + parameters_field
    ckp_save_dir += f'ckp_{CKP_STEP}'
    log_save_dir += (
        f'ckp_{str(args.begin_step).zfill(6)}_to_' +
        f'{str(args.begin_step + grad_times * gas).zfill(6)}_result.json'
    )
    with open(log_save_dir, 'w') as writer:
        pass
    opt_save_dir = ckp_save_dir + '_opt.pt'
    ckp_save_dir += '.pt'
    return [
        grad_times,
        eval_times,
        ckp_save_dir,
        opt_save_dir,
        log_save_dir,
    ]

def update(
    model: Phi3ForCausalLM,
    optimizer: Project06Task01Optimizer,
):
    # set gradient only on psi
    model.ct_psi_grad()
    # practical parameter update finished, load grad
    optimizer.param_operator(
        operation=PARAM_OPERATION_CUT,
        origin=PARAM_OPERATE_OBJECT_BUFFER_PRACTICAL_GRADIENT,
        target=PARAM_OPERATE_OBJECT_MODEL_PARAM_GRADIENT,
        field=[PARAM_OPERATE_FIELD_THETA_PSI, PARAM_OPERATE_FIELD_PSI_ONLY]
    )
    optimizer.step()
    optimizer.zero_grad(set_to_none=False)
    return

def save(args, model, optimizer, train_step, ckp_save_dir, opt_save_dir):
    torch.save(
        model.state_dict(),
        ckp_save_dir.replace(CKP_STEP, str(train_step + args.begin_step).zfill(6)),
    )
    if args.save_opt_mode == SAVE_OPT_MODE[2]:
        torch.save(
            optimizer.state_dict(),
            opt_save_dir.replace(CKP_STEP, str(train_step + args.begin_step).zfill(6)),
        )
    logger.warning(
        '[Info: Project06Task01] saved model states to ' +
        f'{ckp_save_dir.replace(CKP_STEP, str(train_step + args.begin_step).zfill(6))}'
    )

def process_gpu_0_forward(
    data_idx: int,
    model: Phi3ForCausalLM,
    optimizer: Project06Task01Optimizer,
    inputs: dict[str, torch.LongTensor],
):
    head_tensor = model.forward_frozen_head(input_ids=inputs['input_ids'][data_idx:data_idx + 1].cuda(0))
    optimizer.save_tensor_gpu_0(head_tensor, data_idx)
    return optimizer.end_gpu_0_forward(data_idx)

def process_gpu_0_calculate_loss(
    args,
    data_idx: int,
    data_idx_buffer_1: int,
    model: Phi3ForCausalLM,
    optimizer: Project06Task01Optimizer,
    inputs: dict[str, torch.LongTensor],
):
    tail_tensor = optimizer.load_tensor_gpu_0(data_idx_buffer_1)
    output = model.forward_frozen_tail(hidden_states=tail_tensor)
    loss = calculate_loss(
        logits=output['logits'],
        labels=inputs['labels'][data_idx:data_idx + 1].cuda(0),
    )
    if data_idx > 1:
        loss = loss * (- args.neg_data_alpha / args.neg_data_num)
    optimizer.calculate_loss_gpu_0(loss)
    optimizer.transfer_tensor_grad_gpu_1_to_7(7, 0, data_idx_buffer_1)
    return optimizer.end_gpu_0_calculate_loss(data_idx_buffer_1)

def process_gpu_1_to_7_forward(
    gpu_idx: int,
    data_idx_buffer_1: int,
    data_idx_buffer_2: int,
    model: Phi3ForCausalLM,
    optimizer: Project06Task01Optimizer,
):
    input_tensor = optimizer.transfer_tensor_gpu_1_to_7(gpu_idx, data_idx_buffer_1, data_idx_buffer_2)
    output_tensor = model.forward_pipeline(gpu=gpu_idx, hidden_states=input_tensor)
    optimizer.save_tensor_gpu_1_to_7(gpu_idx, output_tensor, data_idx_buffer_2)
    return optimizer.end_gpu_1_to_7_forward(gpu_idx, data_idx_buffer_2)

def process_gpu_1_to_7_backward(
    gpu_idx: int,
    data_idx: int,
    data_idx_buffer_1: int,
    data_idx_buffer_2,
    optimizer: Project06Task01Optimizer,
    step: int,
):
    cut_B_target = (
        PARAM_OPERATE_OBJECT_BUFFER_PARTIAL_PARAM_B if step == 0 else
        PARAM_OPERATE_OBJECT_BUFFER_PARTIAL_PARAM_B_PRIME
    )
    field = (
        [PARAM_OPERATE_FIELD_THETA_PSI, PARAM_OPERATE_FIELD_PSI_ONLY] if step in [1, 2] else
        [PARAM_OPERATE_FIELD_THETA_ONLY, PARAM_OPERATE_FIELD_THETA_PSI, PARAM_OPERATE_FIELD_PSI_ONLY]
    )
    optimizer.backward_gpu_1_to_7(gpu_idx, data_idx_buffer_1)
    if data_idx == 0:
        optimizer.param_operator(
            operation=PARAM_OPERATION_CUT,
            origin=PARAM_OPERATE_OBJECT_MODEL_PARAM_GRADIENT,
            target=cut_B_target,
            field=field,
            gpu=gpu_idx,
        )
    if gpu_idx != 1:
        optimizer.transfer_tensor_grad_gpu_1_to_7(gpu_idx - 1, data_idx_buffer_1, data_idx_buffer_2)
    else:
        data_idx_buffer_2 = data_idx_buffer_1
    return optimizer.end_gpu_1_to_7_backward(gpu_idx, data_idx_buffer_2)

def process_function(
    args,
    gpu_idx,
    data_idx,
    data_idx_buffer_1,
    data_idx_buffer_2,
    process,
    model,
    optimizer,
    inputs,
    step,
):
    if gpu_idx == 0 and process == THREAD_PROCESS_FORWARD:
        return {
            'data_idx': data_idx,
            'process': process,
            'result': process_gpu_0_forward(
                data_idx=data_idx,
                model=model,
                optimizer=optimizer,
                inputs=inputs,
            )
        }
    if gpu_idx == 0 and process == THREAD_PROCESS_BACKWARD:
        return {
            'data_idx': data_idx,
            'process': process,
            'result': process_gpu_0_calculate_loss(
                args=args,
                data_idx=data_idx,
                data_idx_buffer_1=data_idx_buffer_1,
                model=model,
                optimizer=optimizer,
                inputs=inputs,
            )
        }
    if process == THREAD_PROCESS_FORWARD:
        return {
            'data_idx': data_idx,
            'process': process,
            'result': process_gpu_1_to_7_forward(
                gpu_idx=gpu_idx,
                data_idx_buffer_1=data_idx_buffer_1,
                data_idx_buffer_2=data_idx_buffer_2,
                model=model,
                optimizer=optimizer,
            )
        }
    if process == THREAD_PROCESS_BACKWARD:
        return {
            'data_idx': data_idx,
            'process': process,
            'result': process_gpu_1_to_7_backward(
                gpu_idx=gpu_idx,
                data_idx=data_idx,
                data_idx_buffer_1=data_idx_buffer_1,
                data_idx_buffer_2=data_idx_buffer_2,
                optimizer=optimizer,
                step=step,
            )
        }
    raise ValueError('[Project06Task01] process function recieved unexpected parameters.')

def train_batch(
    args,
    model: Phi3ForCausalLM,
    optimizer: Project06Task01Optimizer,
    inputs: dict[str, torch.LongTensor],
    log_save_dir,
):  
    # set gradient on theta join psi
    model.ct_all_grad()
    
    # ----------------[step 1]----------------

    # save theta_0
    optimizer.param_operator(
        operation=PARAM_OPERATION_COPY,
        origin=PARAM_OPERATE_OBJECT_MODEL_PARAM,
        target=PARAM_OPERATE_OBJECT_BUFFER_PARAM_0,
        field=[PARAM_OPERATE_FIELD_THETA_ONLY, PARAM_OPERATE_FIELD_THETA_PSI]
    )
    # propagate forward and backward, save gradient (\partial_{param, 0})
    optimizer.pipeline_init(preserve_gpu_0_input=False)
    train_pipeline(process_function, args, model, optimizer, inputs, step=0)
    optimizer.param_operator(
        operation=PARAM_OPERATION_CUT,
        origin=PARAM_OPERATE_OBJECT_MODEL_PARAM_GRADIENT,
        target=PARAM_OPERATE_OBJECT_BUFFER_PARTIAL_PARAM_A,
        field=[PARAM_OPERATE_FIELD_THETA_ONLY, PARAM_OPERATE_FIELD_THETA_PSI, PARAM_OPERATE_FIELD_PSI_ONLY],
    )
    # calculate square of (gradient on data A).
    grad_A_square = optimizer.param_operator(
        operation=PARAM_OPERATION_DOT,
        origin=[
            PARAM_OPERATE_OBJECT_BUFFER_PARTIAL_PARAM_A,
            PARAM_OPERATE_OBJECT_BUFFER_PARTIAL_PARAM_A,
        ],
        field=[PARAM_OPERATE_FIELD_THETA_ONLY, PARAM_OPERATE_FIELD_THETA_PSI]
    )
    # calculate square of (gradient on data B).
    grad_B_square = optimizer.param_operator(
        operation=PARAM_OPERATION_DOT,
        origin=[
            PARAM_OPERATE_OBJECT_BUFFER_PARTIAL_PARAM_B,
            PARAM_OPERATE_OBJECT_BUFFER_PARTIAL_PARAM_B,
        ],
        field=[PARAM_OPERATE_FIELD_THETA_ONLY, PARAM_OPERATE_FIELD_THETA_PSI]
    )
    # calculate product of (gradient on data A) and (gradient on data B).
    grad_A_dot_grad_B = optimizer.param_operator(
        operation=PARAM_OPERATION_DOT,
        origin=[
            PARAM_OPERATE_OBJECT_BUFFER_PARTIAL_PARAM_A,
            PARAM_OPERATE_OBJECT_BUFFER_PARTIAL_PARAM_B,
        ],
        field=[PARAM_OPERATE_FIELD_THETA_ONLY, PARAM_OPERATE_FIELD_THETA_PSI]
    )
    # record cosine
    cosine = grad_A_dot_grad_B / ((grad_A_square ** 0.5) * (grad_B_square ** 0.5))
    with open(log_save_dir, 'a') as writer:
        writer.write(json.dumps({
            'grad_A_square': grad_A_square,
            'grad_B_square': grad_B_square,
            'grad_A_dot_grad_B': grad_A_dot_grad_B,
            'cosine': cosine,
        }, indent=4))
    # calculate coefficients
    optimizer.coefficient_c1 = - grad_A_dot_grad_B / (grad_A_square ** 1.5) / (grad_B_square ** 0.5)
    optimizer.coefficient_c2 = 1 / (grad_A_square ** 0.5) / (grad_B_square ** 0.5)
    optimizer.coefficient_c3 = - grad_A_dot_grad_B / (grad_A_square ** 0.5) / (grad_B_square ** 1.5)
    optimizer.coefficient_c4 = 1 / (grad_A_square ** 0.5) / (grad_B_square ** 0.5)

    # set gradient only on psi
    model.ct_psi_grad()

    # ----------------[step 2]----------------

    # pseudo parameter update with gradient on data A
    optimizer.param_operator(
        operation=PARAM_OPERATION_ADD,
        origin=PARAM_OPERATE_OBJECT_BUFFER_PARTIAL_PARAM_A,
        target=PARAM_OPERATE_OBJECT_MODEL_PARAM,
        coefficient=-optimizer.coefficient_d,
        field=[PARAM_OPERATE_FIELD_THETA_ONLY, PARAM_OPERATE_FIELD_THETA_PSI]
    )
    # propagate forward and backward, save gradient (\partial_{\psi, 0 + A})
    optimizer.pipeline_init(preserve_gpu_0_input=True)
    train_pipeline(process_function, args, model, optimizer, inputs, step=1)
    optimizer.param_operator(
        operation=PARAM_OPERATION_CUT,
        origin=PARAM_OPERATE_OBJECT_MODEL_PARAM_GRADIENT,
        target=PARAM_OPERATE_OBJECT_BUFFER_PARTIAL_PARAM_A_PRIME,
        field=[PARAM_OPERATE_FIELD_THETA_PSI, PARAM_OPERATE_FIELD_PSI_ONLY],
    )
    # calculate first half of practical gradient.
    optimizer.param_operator(
        operation=PARAM_OPERATION_ADD,
        origin=PARAM_OPERATE_OBJECT_BUFFER_PARTIAL_PARAM_A,
        target=PARAM_OPERATE_OBJECT_BUFFER_PRACTICAL_GRADIENT,
        coefficient=-optimizer.coefficient_c1/optimizer.coefficient_d,
        field=[PARAM_OPERATE_FIELD_THETA_PSI, PARAM_OPERATE_FIELD_PSI_ONLY]
    )
    optimizer.param_operator(
        operation=PARAM_OPERATION_ADD,
        origin=PARAM_OPERATE_OBJECT_BUFFER_PARTIAL_PARAM_A_PRIME,
        target=PARAM_OPERATE_OBJECT_BUFFER_PRACTICAL_GRADIENT,
        coefficient=optimizer.coefficient_c1/optimizer.coefficient_d,
        field=[PARAM_OPERATE_FIELD_THETA_PSI, PARAM_OPERATE_FIELD_PSI_ONLY]
    )
    optimizer.param_operator(
        operation=PARAM_OPERATION_ADD,
        origin=PARAM_OPERATE_OBJECT_BUFFER_PARTIAL_PARAM_B,
        target=PARAM_OPERATE_OBJECT_BUFFER_PRACTICAL_GRADIENT,
        coefficient=-optimizer.coefficient_c4/optimizer.coefficient_d,
        field=[PARAM_OPERATE_FIELD_THETA_PSI, PARAM_OPERATE_FIELD_PSI_ONLY]
    )
    optimizer.param_operator(
        operation=PARAM_OPERATION_ADD,
        origin=PARAM_OPERATE_OBJECT_BUFFER_PARTIAL_PARAM_B_PRIME,
        target=PARAM_OPERATE_OBJECT_BUFFER_PRACTICAL_GRADIENT,
        coefficient=optimizer.coefficient_c4/optimizer.coefficient_d,
        field=[PARAM_OPERATE_FIELD_THETA_PSI, PARAM_OPERATE_FIELD_PSI_ONLY]
    )
    # load theta_0
    optimizer.param_operator(
        operation=PARAM_OPERATION_COPY,
        origin=PARAM_OPERATE_OBJECT_BUFFER_PARAM_0,
        target=PARAM_OPERATE_OBJECT_MODEL_PARAM,
        field=[PARAM_OPERATE_FIELD_THETA_ONLY, PARAM_OPERATE_FIELD_THETA_PSI]
    )

    # ----------------[step 3]----------------

    # pseudo parameter update with gradient on data B
    optimizer.param_operator(
        operation=PARAM_OPERATION_ADD,
        origin=PARAM_OPERATE_OBJECT_BUFFER_PARTIAL_PARAM_B,
        target=PARAM_OPERATE_OBJECT_MODEL_PARAM,
        coefficient=-optimizer.coefficient_d,
        field=[PARAM_OPERATE_FIELD_THETA_ONLY, PARAM_OPERATE_FIELD_THETA_PSI]
    )
    # propagate forward and backward, save gradient (\partial_{\psi, 0 + B})
    optimizer.pipeline_init(preserve_gpu_0_input=True)
    train_pipeline(process_function, args, model, optimizer, inputs, step=2)
    optimizer.param_operator(
        operation=PARAM_OPERATION_CUT,
        origin=PARAM_OPERATE_OBJECT_MODEL_PARAM_GRADIENT,
        target=PARAM_OPERATE_OBJECT_BUFFER_PARTIAL_PARAM_A_PRIME,
        field=[PARAM_OPERATE_FIELD_THETA_PSI, PARAM_OPERATE_FIELD_PSI_ONLY],
    )
    # calculate second half of practical gradient.
    optimizer.param_operator(
        operation=PARAM_OPERATION_ADD,
        origin=PARAM_OPERATE_OBJECT_BUFFER_PARTIAL_PARAM_A,
        target=PARAM_OPERATE_OBJECT_BUFFER_PRACTICAL_GRADIENT,
        coefficient=-optimizer.coefficient_c2/optimizer.coefficient_d,
        field=[PARAM_OPERATE_FIELD_THETA_PSI, PARAM_OPERATE_FIELD_PSI_ONLY]
    )
    optimizer.param_operator(
        operation=PARAM_OPERATION_ADD,
        origin=PARAM_OPERATE_OBJECT_BUFFER_PARTIAL_PARAM_A_PRIME,
        target=PARAM_OPERATE_OBJECT_BUFFER_PRACTICAL_GRADIENT,
        coefficient=optimizer.coefficient_c2/optimizer.coefficient_d,
        field=[PARAM_OPERATE_FIELD_THETA_PSI, PARAM_OPERATE_FIELD_PSI_ONLY]
    )
    optimizer.param_operator(
        operation=PARAM_OPERATION_ADD,
        origin=PARAM_OPERATE_OBJECT_BUFFER_PARTIAL_PARAM_B,
        target=PARAM_OPERATE_OBJECT_BUFFER_PRACTICAL_GRADIENT,
        coefficient=-optimizer.coefficient_c3/optimizer.coefficient_d,
        field=[PARAM_OPERATE_FIELD_THETA_PSI, PARAM_OPERATE_FIELD_PSI_ONLY]
    )
    optimizer.param_operator(
        operation=PARAM_OPERATION_ADD,
        origin=PARAM_OPERATE_OBJECT_BUFFER_PARTIAL_PARAM_B_PRIME,
        target=PARAM_OPERATE_OBJECT_BUFFER_PRACTICAL_GRADIENT,
        coefficient=optimizer.coefficient_c3/optimizer.coefficient_d,
        field=[PARAM_OPERATE_FIELD_THETA_PSI, PARAM_OPERATE_FIELD_PSI_ONLY]
    )
    # load theta_0
    optimizer.param_operator(
        operation=PARAM_OPERATION_COPY,
        origin=PARAM_OPERATE_OBJECT_BUFFER_PARAM_0,
        target=PARAM_OPERATE_OBJECT_MODEL_PARAM,
        field=[PARAM_OPERATE_FIELD_THETA_ONLY, PARAM_OPERATE_FIELD_THETA_PSI]
    )
    return (- cosine)

def train(
    args,
    model: Phi3ForCausalLM,
    optimizer: Project06Task01Optimizer,
    train_dataset: list[dict[str, torch.LongTensor]],
    eval_dataset,
):
    [
        grad_times,
        eval_times,
        ckp_save_dir,
        opt_save_dir,
        log_save_dir,
    ] = prepare_training(args, len(train_dataset))
    if eval_dataset != None:
        raise ValueError('[Project06Task01] evaluation not supported.')
    train_step = 0
    train_loss = 0.
    begin_time = time.time()
    for epoch in range(args.epochs):
        logger.warning(
            f'[Info: Project06Task01] epoch {str(epoch + 1).zfill(2)} / {str(args.epochs).zfill(2)}' +
            ' begin\n-------------------------------'
        )
        for inputs in train_dataset:
            train_step += 1
            train_loss += train_batch(args, model, optimizer, inputs, log_save_dir)
            if train_step % args.grad_acc_steps == 0:
                update(model, optimizer)
                train_loss /= args.grad_acc_steps
                logger.warning(
                    f'[Info: Project06Task01] train loss: {train_loss:.3} ' +
                    f'[{(train_step // args.grad_acc_steps):>6d}/{grad_times:>6d}]'
                )
                train_loss = 0.
                if (train_step // args.grad_acc_steps) % args.eval_grad_acc_steps == 0:
                    save(args, model, optimizer, train_step, ckp_save_dir, opt_save_dir)
                    epoch_time_hour = (time.time() - begin_time) * 1600 / train_step / 60 / 60
                    logger.warning(f'[Info: Project06Task01] time consume per epoch / hour: {epoch_time_hour}')
        logger.warning(
            f'[Info: Project06Task01] epoch {str(epoch + 1).zfill(2)} / {str(args.epochs).zfill(2)} ' +
            'end\n-------------------------------'
        )
    if train_step % args.grad_acc_steps != 0:
        update(model, optimizer)
        train_loss /= (train_step % args.grad_acc_steps)
        logger.warning(
            f'[Info: Project06Task01] train loss: {train_loss:.3} ' +
            f'[{grad_times:>6d}/{grad_times:>6d}]'
        )
        train_loss = 0.
    if train_step % (args.grad_acc_steps * args.eval_grad_acc_steps) != 0:
        save(args, model, optimizer, train_step, ckp_save_dir, opt_save_dir)
    if args.save_opt_mode == SAVE_OPT_MODE[1]:
        torch.save(
            optimizer.state_dict(),
            opt_save_dir.replace(CKP_STEP, str(train_step + args.begin_step).zfill(6)),
        )
    return

def main():
    args = get_args()
    model, optimizer, train_dataset, eval_dataset = init(args)
    train(args, model, optimizer, train_dataset, eval_dataset)
    return

if __name__ == "__main__":
    main()
