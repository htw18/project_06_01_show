import torch
from transformers import AutoTokenizer
import argparse
import os
import time
import json
import random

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

from phi3.modeling_phi3_model_parallel import Phi3ForCausalLM, logging
from phi3.configuration_phi3 import Phi3Config

from util.dataset import get_dataset
from util.calculate_loss import calculate_loss

# import deepspeed
# deepspeed.add_config_arguments()
# deepspeed.init_distributed()
# net = deepspeed.pipe.PipelineModule(
#     layers=layers,
#     loss_fn=loss_fn,
#     num_stages=7,
#     partition_method='parameters',
#     activation_checkpoint_interval=0,
# )
# engine, _, _, _ = deepspeed.initialize(
#     args=args,
#     model=net,
#     model_parameters=[p for p in net.parameters() if p.requires_grad],
#     training_data=trainset,
# )
# engine.train_batch()

CKP_STEP = '[step_149649]'
SAVE_OPT_MODE = ['DoNotSave', 'SaveAtTheEnd', 'SaveWithModel']
RANDOM_SEED = '571816'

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
    parser.add_argument('--num-gpus', type=int, default=4)
    parser.add_argument('--freeze', type=int, default=0)

    # superparameters
    parser.add_argument('--max-length', type=int, default=4096)
    parser.add_argument('--lr', type=float, default=1e-6)
    parser.add_argument('--pseudo-lr', type=float, default=1e-9)
    parser.add_argument('--num-neg-data', type=int, default=0)
    parser.add_argument('--neg-data-alpha', type=float, default=1.0)
    parser.add_argument('--batch-size', type=int, default=2)
    parser.add_argument('--epochs', type=int, default=4)
    parser.add_argument('--gradient-accumulation-steps', type=int, default=8)
    parser.add_argument('--eval-grad-acc-steps', type=int, default=50)
    
    # save
    parser.add_argument('--log-save-dir', type=str, default='/log/save/dir')
    parser.add_argument('--experiment-name', type=str, default='train_phi3')
    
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

def get_optimizer(model: Phi3ForCausalLM, ct_parameter, args) -> Project06Task01Optimizer:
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

    optimizer = get_optimizer(model, ct_parameter, args)
    
    if args.ckp_opt_path != '':
        optimizer.load_state_dict(torch.load(args.ckp_opt_path))
        logger.warning(f'[Info: Project06Task01] resume training from {args.ckp_opt_path}.')
    if args.save_opt_mode not in SAVE_OPT_MODE:
        raise ValueError('[Project06Task01] Invalid optimizer saving mode.')
    
    tokenizer = AutoTokenizer.from_pretrained(args.tokenizer_path)
    random.seed(RANDOM_SEED)
    train_dataset = get_dataset(tokenizer, args.train_dataset_path, args.max_length, num_neg_data=args.num_neg_data)
    eval_dataset = get_dataset(tokenizer, args.eval_dataset_path, args.max_length)
    if args.debug:
        train_dataset = train_dataset[0: args.gradient_accumulation_steps * args.eval_grad_acc_steps]
        logger.warning(f'[Info: Project06Task01] debug.')
        eval_dataset = eval_dataset[0:2]
    logger.warning(
        '[Info: Project06Task01] finished dataset tokenization, ' +
        f'train dataset size: {len(train_dataset)}, eval dataset size: {len(eval_dataset)}.'
    )
    
    return model, optimizer, train_dataset, eval_dataset

def eval(
    model: Phi3ForCausalLM,
    optimizer: Project06Task01Optimizer,
    eval_dataset: list[dict[str, torch.LongTensor]],
    return_result=False,
    log=False,
):
    eval_step = 0
    eval_loss = [0., 0.]
    result = []
    for _, inputs in enumerate(eval_dataset):
        eval_step += 1

        input_ids = inputs['input_ids'].cuda(0)
        labels = inputs['labels'].cuda(0)
        
        if input_ids.shape[0] != 3:
            raise ValueError('[Project06Task01] eval data batchsize must be 3.')
        
        # propagate forward and backward, save gradient (match)
        output = model(input_ids=input_ids)
        loss = calculate_loss(logits=output['logits'], labels=labels)
        loss[0].backward(retain_graph=True)
        optimizer.param_operator(
            operation=PARAM_OPERATION_CUT,
            origin=PARAM_OPERATE_OBJECT_MODEL_PARAM_GRADIENT,
            target=PARAM_OPERATE_OBJECT_BUFFER_PARTIAL_PARAM_B,
            field=[PARAM_OPERATE_FIELD_THETA_ONLY, PARAM_OPERATE_FIELD_THETA_PSI]
        )
        loss[1].backward(retain_graph=True)
        optimizer.param_operator(
            operation=PARAM_OPERATION_CUT,
            origin=PARAM_OPERATE_OBJECT_MODEL_PARAM_GRADIENT,
            target=PARAM_OPERATE_OBJECT_BUFFER_PARTIAL_PARAM_A,
            field=[PARAM_OPERATE_FIELD_THETA_ONLY, PARAM_OPERATE_FIELD_THETA_PSI]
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
        loss[2].backward()
        optimizer.param_operator(
            operation=PARAM_OPERATION_CUT,
            origin=PARAM_OPERATE_OBJECT_MODEL_PARAM_GRADIENT,
            target=PARAM_OPERATE_OBJECT_BUFFER_PARTIAL_PARAM_A,
            field=[PARAM_OPERATE_FIELD_THETA_ONLY, PARAM_OPERATE_FIELD_THETA_PSI]
        )
        output, loss = None, None
        # calculate square of (gradient on data A (mismatch)).
        grad_A_square_mismatch = optimizer.param_operator(
            operation=PARAM_OPERATION_DOT,
            origin=[
                PARAM_OPERATE_OBJECT_BUFFER_PARTIAL_PARAM_A,
                PARAM_OPERATE_OBJECT_BUFFER_PARTIAL_PARAM_A,
            ],
            field=[PARAM_OPERATE_FIELD_THETA_ONLY, PARAM_OPERATE_FIELD_THETA_PSI]
        )
        # calculate product of (gradient on data A (mismatch)) and (gradient on data B).
        grad_A_dot_grad_B_mismatch = optimizer.param_operator(
            operation=PARAM_OPERATION_DOT,
            origin=[
                PARAM_OPERATE_OBJECT_BUFFER_PARTIAL_PARAM_A,
                PARAM_OPERATE_OBJECT_BUFFER_PARTIAL_PARAM_B,
            ],
            field=[PARAM_OPERATE_FIELD_THETA_ONLY, PARAM_OPERATE_FIELD_THETA_PSI]
        )

        # record cosine
        cosine = grad_A_dot_grad_B / ((grad_A_square ** 0.5) * (grad_B_square ** 0.5))
        cosine_mismatch = grad_A_dot_grad_B_mismatch / ((grad_A_square_mismatch ** 0.5) * (grad_B_square ** 0.5))
        eval_loss[0] += - cosine
        eval_loss[1] += - cosine_mismatch
        if return_result:
            result.append({
                'grad_A_square': grad_A_square,
                'grad_B_square': grad_B_square,
                'grad_A_dot_grad_B': grad_A_dot_grad_B,
                'cosine': cosine,
                'grad_A_square_mismatch': grad_A_square_mismatch,
                'grad_A_dot_grad_B_mismatch': grad_A_dot_grad_B_mismatch,
                'cosine_mismatch': cosine_mismatch,
            })
        if log:
            logger.warning(f'[Info: Project06Task01] step {str(_).zfill(3)}, cosine: {cosine:.4}, cosine_mismatch: {cosine_mismatch:.4}.')
    eval_loss[0] /= eval_step
    eval_loss[1] /= eval_step
    if return_result:
        return eval_loss, result
    else:
        return eval_loss

def train(
    model: Phi3ForCausalLM,
    optimizer: Project06Task01Optimizer,
    train_dataset: list[dict[str, torch.LongTensor]],
    eval_dataset: list[dict[str, torch.LongTensor]],
    args,
):
    epochs = args.epochs
    gradient_accumulation_steps = args.gradient_accumulation_steps
    eval_grad_acc_steps = args.eval_grad_acc_steps
    grad_steps = (
        (epochs * len(train_dataset)) // gradient_accumulation_steps +
        (1 if (epochs * len(train_dataset)) % gradient_accumulation_steps != 0 else 0)
    )
    eval_times = (
        (epochs * len(train_dataset)) // (gradient_accumulation_steps * eval_grad_acc_steps) +
        (1 if (epochs * len(train_dataset)) % (gradient_accumulation_steps * eval_grad_acc_steps) != 0 else 0)
    )

    ckp_save_dir = args.ckp_save_dir
    log_save_dir = args.log_save_dir
    if not (os.path.exists(ckp_save_dir) and os.path.exists(log_save_dir)):
        raise ValueError('[Project06Task01] save directory does not exists.')
    ckp_save_dir = (
        ckp_save_dir + '/' +
        args.experiment_name +
        f'_lr_{str(args.lr)}_plr_{str(args.pseudo_lr)}_' +
        f'ndn_{str(args.num_neg_data)}_nda_{str(args.neg_data_alpha)}_' +
        f'gas_{str(args.gradient_accumulation_steps)}_ckp_{CKP_STEP}'
    )
    log_save_dir = (
        log_save_dir + '/' +
        args.experiment_name +
        f'_lr_{str(args.lr)}_plr_{str(args.pseudo_lr)}_' +
        f'ndn_{str(args.num_neg_data)}_nda_{str(args.neg_data_alpha)}_' +
        f'gas_{str(args.gradient_accumulation_steps)}_ckp_{str(args.begin_step).zfill(6)}_to_' +
        f'{str(args.begin_step + grad_steps * gradient_accumulation_steps).zfill(6)}_result.json'
    )

    with open(log_save_dir, 'w') as writer:
        pass
    opt_save_dir = ckp_save_dir + '_opt.pt'
    ckp_save_dir += '.pt'
    
    model.train()

    batch_size = args.batch_size

    train_step = 0
    train_loss = 0.
    time_temp = time.time()
    for epoch in range(epochs):
        logger.warning(
            f'[Info: Project06Task01] epoch {str(epoch + 1).zfill(2)} / {str(epochs).zfill(2)}' +
            ' begin\n-------------------------------'
        )
        for inputs in train_dataset:
            train_step += 1

            real_batch_size = inputs['input_ids'].shape[0]
            if (real_batch_size != 2 + args.num_neg_data) or (real_batch_size % batch_size != 0):
                raise ValueError('[Project06Task01] train data batchsize is wrong.')
            input_ids = [inputs['input_ids'][batch_size * _: batch_size * (_ + 1)].cuda(0) for _ in range(real_batch_size // batch_size)]
            labels = [inputs['labels'][batch_size * _: batch_size * (_ + 1)].cuda(0) for _ in range(real_batch_size // batch_size)]

            # set gradient on theta join psi
            model.ct_all_grad()

            # save theta_0
            optimizer.param_operator(
                operation=PARAM_OPERATION_COPY,
                origin=PARAM_OPERATE_OBJECT_MODEL_PARAM,
                target=PARAM_OPERATE_OBJECT_BUFFER_PARAM_0,
                field=[PARAM_OPERATE_FIELD_THETA_ONLY, PARAM_OPERATE_FIELD_THETA_PSI]
            )
            # propagate forward and backward, save gradient (\partial_{param, 0})
            output = model(input_ids=input_ids[0])
            loss = calculate_loss(logits=output['logits'], labels=labels[0])
            # debug
            if loss.shape != torch.Size([batch_size]):
                raise ValueError('[Project06Task01] loss shape is wrong')
            # loss_B
            loss[0].backward(retain_graph=True)
            optimizer.param_operator(
                operation=PARAM_OPERATION_CUT,
                origin=PARAM_OPERATE_OBJECT_MODEL_PARAM_GRADIENT,
                target=PARAM_OPERATE_OBJECT_BUFFER_PARTIAL_PARAM_B,
                field=[PARAM_OPERATE_FIELD_THETA_ONLY, PARAM_OPERATE_FIELD_THETA_PSI, PARAM_OPERATE_FIELD_PSI_ONLY]
            )
            # loss_A
            if args.num_neg_data == 0:
                loss[1].backward(retain_graph=True)
            else:
                loss_A = torch.dot(loss, torch.tensor([0, 1] + [- args.neg_data_alpha / args.num_neg_data] * (batch_size - 2), dtype=loss.dtype).cuda(0))
                loss_A.backward(retain_graph=True)
                loss_A = None
            optimizer.param_operator(
                operation=PARAM_OPERATION_CUT,
                origin=PARAM_OPERATE_OBJECT_MODEL_PARAM_GRADIENT,
                target=PARAM_OPERATE_OBJECT_BUFFER_PARTIAL_PARAM_A,
                field=[PARAM_OPERATE_FIELD_THETA_ONLY, PARAM_OPERATE_FIELD_THETA_PSI, PARAM_OPERATE_FIELD_PSI_ONLY]
            )
            output, loss = None, None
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
            train_loss += - cosine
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

            # pseudo parameter update with gradient on data A
            optimizer.param_operator(
                operation=PARAM_OPERATION_ADD,
                origin=PARAM_OPERATE_OBJECT_BUFFER_PARTIAL_PARAM_A,
                target=PARAM_OPERATE_OBJECT_MODEL_PARAM,
                coefficient=-optimizer.coefficient_d,
                field=[PARAM_OPERATE_FIELD_THETA_ONLY, PARAM_OPERATE_FIELD_THETA_PSI]
            )
            # propagate forward and backward, save gradient (\partial_{\psi, 0 + A})
            output = model(input_ids=input_ids[0])
            loss = calculate_loss(logits=output['logits'], labels=labels[0])
            # loss_B
            loss[0].backward(retain_graph=True)
            optimizer.param_operator(
                operation=PARAM_OPERATION_CUT,
                origin=PARAM_OPERATE_OBJECT_MODEL_PARAM_GRADIENT,
                target=PARAM_OPERATE_OBJECT_BUFFER_PARTIAL_PARAM_B_PRIME,
                field=[PARAM_OPERATE_FIELD_THETA_PSI, PARAM_OPERATE_FIELD_PSI_ONLY]
            )
            # loss_A
            if args.num_neg_data == 0:
                loss[1].backward(retain_graph=True)
            else:
                loss_A = torch.dot(loss, torch.tensor([0, 1] + [- args.neg_data_alpha / args.num_neg_data] * (batch_size - 2), dtype=loss.dtype).cuda(0))
                loss_A.backward(retain_graph=True)
                loss_A = None
            optimizer.param_operator(
                operation=PARAM_OPERATION_CUT,
                origin=PARAM_OPERATE_OBJECT_MODEL_PARAM_GRADIENT,
                target=PARAM_OPERATE_OBJECT_BUFFER_PARTIAL_PARAM_A_PRIME,
                field=[PARAM_OPERATE_FIELD_THETA_PSI, PARAM_OPERATE_FIELD_PSI_ONLY]
            )
            output, loss = None, None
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

            # pseudo parameter update with gradient on data B
            optimizer.param_operator(
                operation=PARAM_OPERATION_ADD,
                origin=PARAM_OPERATE_OBJECT_BUFFER_PARTIAL_PARAM_B,
                target=PARAM_OPERATE_OBJECT_MODEL_PARAM,
                coefficient=-optimizer.coefficient_d,
                field=[PARAM_OPERATE_FIELD_THETA_ONLY, PARAM_OPERATE_FIELD_THETA_PSI]
            )
            # propagate forward and backward, save gradient (\partial_{\psi, 0 + B})
            output = model(input_ids=input_ids[0])
            loss = calculate_loss(logits=output['logits'], labels=labels[0])
            # loss_B
            loss[0].backward(retain_graph=True)
            optimizer.param_operator(
                operation=PARAM_OPERATION_CUT,
                origin=PARAM_OPERATE_OBJECT_MODEL_PARAM_GRADIENT,
                target=PARAM_OPERATE_OBJECT_BUFFER_PARTIAL_PARAM_B_PRIME,
                field=[PARAM_OPERATE_FIELD_THETA_PSI, PARAM_OPERATE_FIELD_PSI_ONLY]
            )
            # loss_A
            if args.num_neg_data == 0:
                loss[1].backward(retain_graph=True)
            else:
                loss_A = torch.dot(loss, torch.tensor([0, 1] + [- args.neg_data_alpha / args.num_neg_data] * (batch_size - 2), dtype=loss.dtype).cuda(0))
                loss_A.backward(retain_graph=True)
                loss_A = None
            optimizer.param_operator(
                operation=PARAM_OPERATION_CUT,
                origin=PARAM_OPERATE_OBJECT_MODEL_PARAM_GRADIENT,
                target=PARAM_OPERATE_OBJECT_BUFFER_PARTIAL_PARAM_A_PRIME,
                field=[PARAM_OPERATE_FIELD_THETA_PSI, PARAM_OPERATE_FIELD_PSI_ONLY]
            )
            output, loss = None, None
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
            
            # practical update
            if train_step % gradient_accumulation_steps == 0:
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
                train_loss /= gradient_accumulation_steps
                logger.warning(
                    f'[Info: Project06Task01] train loss: {train_loss:.3} ' +
                    f'[{(train_step // gradient_accumulation_steps):>6d}/{grad_steps:>6d}]'
                )
                train_loss = 0.

                if (train_step // gradient_accumulation_steps) % eval_grad_acc_steps == 0:
                    time_eval = time.time()
                    time_eval, time_temp = time_eval - time_temp, time_eval
                    logger.warning(f'[Info: Project06Task01] time consume per epoch / hour: {time_eval * 1600 / train_step / 60 / 60}')
                    
                    if args.do_eval:
                        
                        # set gradient only on theta
                        model.ct_theta_grad()

                        eval_loss = eval(model, optimizer, eval_dataset)
                        logger.warning((
                            f'[Info: Project06Task01] eval loss, cosine: {(- eval_loss[0]):.4}, cosine_mismatch: {(- eval_loss[1]):.4} ' +
                            f'[{(train_step // gradient_accumulation_steps) // eval_grad_acc_steps:>6d}/{eval_times:>6d}]'
                        ))
                    torch.save(
                        model.state_dict(),
                        ckp_save_dir.replace(CKP_STEP, str(train_step + args.begin_step).zfill(6))
                    )
                    if args.save_opt_mode == SAVE_OPT_MODE[2]:
                        torch.save(
                            optimizer.state_dict(),
                            opt_save_dir.replace(CKP_STEP, str(train_step + args.begin_step).zfill(6))
                        )
                    logger.warning(
                        f'[Info: Project06Task01] saved model states to ' +
                        ckp_save_dir.replace(CKP_STEP, str(train_step + args.begin_step).zfill(6))
                    )
                    
                    time_temp = time.time()
        logger.warning(
            f'[Info: Project06Task01] epoch {str(epoch + 1).zfill(2)} / {str(epochs).zfill(2)} ' +
            'end\n-------------------------------'
        )
        
    if train_step % gradient_accumulation_steps != 0:
        # set gradient only on psi
        model.ct_psi_grad()

        optimizer.step()
        optimizer.zero_grad(set_to_none=False)
        train_loss /= (train_step % gradient_accumulation_steps)
        logger.warning(f'[Info: Project06Task01] train loss: {train_loss:.3} [{grad_steps:>6d}/{grad_steps:>6d}]')
        train_loss = 0.
    
    if train_step % (gradient_accumulation_steps * eval_grad_acc_steps) != 0:
        # set gradient only on theta
        model.ct_theta_grad()
        
        eval_loss = eval(model, optimizer, eval_dataset)
        logger.warning(
            f'[Info: Project06Task01] eval loss, cosine: {(- eval_loss[0]):.4}, cosine_mismatch: {(- eval_loss[1]):.4} ' +
            f'[{eval_times:>6d}/{eval_times:>6d}]'
        )
        torch.save(model.state_dict(), ckp_save_dir.replace(CKP_STEP, str(train_step + args.begin_step).zfill(6)))
        if args.save_opt_mode == SAVE_OPT_MODE[2]:
            torch.save(optimizer.state_dict(), opt_save_dir.replace(CKP_STEP, str(train_step + args.begin_step).zfill(6)))
        logger.warning(
            '[Info: Project06Task01] saved model states to ' +
            f'{ckp_save_dir.replace(CKP_STEP, str(train_step + args.begin_step).zfill(6))}'
        )
    
    if args.save_opt_mode == SAVE_OPT_MODE[1]:
        torch.save(optimizer.state_dict(), opt_save_dir.replace(CKP_STEP, str(train_step + args.begin_step).zfill(6)))
    return

def main():
    args = get_args()
    model, optimizer, train_dataset, eval_dataset = init(args)
    train(model, optimizer, train_dataset, eval_dataset, args)
    return

if __name__ == "__main__":
    main()
