import torch
from torch import Tensor

PARAM_OPERATION_COPY = 'copy'
PARAM_OPERATION_CUT = 'cut'
PARAM_OPERATION_ADD = 'add'
PARAM_OPERATION_DOT = 'dot'
PARAM_OPERATION_MUL = 'mul'

PARAM_OPERATE_OBJECT_MODEL_PARAM = 'model'
PARAM_OPERATE_OBJECT_MODEL_PARAM_GRADIENT = 'model_grad'

PARAM_OPERATE_OBJECT_BUFFER_PARAM_0 = 'param_0'
PARAM_OPERATE_OBJECT_BUFFER_PARTIAL_PARAM_A = 'partial_param_A'
PARAM_OPERATE_OBJECT_BUFFER_PARTIAL_PARAM_B = 'partial_param_B'
PARAM_OPERATE_OBJECT_BUFFER_PARTIAL_PARAM_A_PRIME = 'partial_param_A_prime'
PARAM_OPERATE_OBJECT_BUFFER_PARTIAL_PARAM_B_PRIME = 'partial_param_B_prime'
PARAM_OPERATE_OBJECT_BUFFER_PRACTICAL_GRADIENT = 'practical_gradient'

PARAM_OPERATE_OBJECT_BUFFERS = [
    PARAM_OPERATE_OBJECT_BUFFER_PARAM_0,
    PARAM_OPERATE_OBJECT_BUFFER_PARTIAL_PARAM_A,
    PARAM_OPERATE_OBJECT_BUFFER_PARTIAL_PARAM_B,
    PARAM_OPERATE_OBJECT_BUFFER_PARTIAL_PARAM_A_PRIME,
    PARAM_OPERATE_OBJECT_BUFFER_PARTIAL_PARAM_B_PRIME,
    PARAM_OPERATE_OBJECT_BUFFER_PRACTICAL_GRADIENT,
]

PARAM_OPERATE_FIELD_THETA_ONLY = 'theta_only'
PARAM_OPERATE_FIELD_THETA_PSI = 'theta_psi'
PARAM_OPERATE_FIELD_PSI_ONLY = 'psi_only'

GPU_0_FLAG_NOT_BEGUN = 0
GPU_0_FLAG_BEGUN = 1
GPU_0_FLAG_ENDED = 2

class Project06Task01Optimizer(torch.optim.AdamW):
    def __init__(
        self,
        parameters_theta_only: dict[str, Tensor],
        parameters_theta_psi: dict[str, Tensor],
        parameters_psi_only: dict[str, Tensor],
        lr,
        pseudo_lr,
        num_gpus=4,
        freeze=20,
        neg_data_num=0,
    ):
        parameters = [{"params": [i for _, i in parameters_theta_psi.items()] + [i for _, i in parameters_psi_only.items()]}]
        super(Project06Task01Optimizer, self).__init__(
            parameters,
            lr=lr,
            weight_decay=0.,
        )
        buffer_names = [
            PARAM_OPERATE_OBJECT_BUFFER_PARAM_0,
            PARAM_OPERATE_OBJECT_BUFFER_PARTIAL_PARAM_A,
            PARAM_OPERATE_OBJECT_BUFFER_PARTIAL_PARAM_B,
            PARAM_OPERATE_OBJECT_BUFFER_PARTIAL_PARAM_A_PRIME,
            PARAM_OPERATE_OBJECT_BUFFER_PARTIAL_PARAM_B_PRIME,
            PARAM_OPERATE_OBJECT_BUFFER_PRACTICAL_GRADIENT,
        ]
        self.project06task01_buffer: dict[str, dict[str, Tensor]] = {}
        # initialize param_0 buffer
        buffer = {}
        for name, tensor in parameters_theta_only.items():
            buffer[name] = torch.zeros_like(tensor, memory_format=torch.preserve_format).to(tensor.device)
            buffer[name].requires_grad_(False)
        for name, tensor in parameters_theta_psi.items():
            buffer[name] = torch.zeros_like(tensor, memory_format=torch.preserve_format).to(tensor.device)
            buffer[name].requires_grad_(False)
        self.project06task01_buffer[buffer_names[0]] = buffer
        # initialize partial_param_A buffer
        # initialize partial_param_B buffer
        for _ in [1, 2]:
            buffer = {}
            for name, tensor in parameters_theta_only.items():
                buffer[name] = torch.zeros_like(tensor, memory_format=torch.preserve_format).to(tensor.device)
                buffer[name].requires_grad_(False)
            for name, tensor in parameters_theta_psi.items():
                buffer[name] = torch.zeros_like(tensor, memory_format=torch.preserve_format).to(tensor.device)
                buffer[name].requires_grad_(False)
            for name, tensor in parameters_psi_only.items():
                buffer[name] = torch.zeros_like(tensor, memory_format=torch.preserve_format).to(tensor.device)
                buffer[name].requires_grad_(False)
            self.project06task01_buffer[buffer_names[_]] = buffer
        # initialize partial_param_A_prime buffer
        # initialize partial_param_B_prime buffer
        # initialize practical_gradient buffer
        for _ in [3, 4, 5]:
            buffer = {}
            for name, tensor in parameters_theta_psi.items():
                buffer[name] = torch.zeros_like(tensor, memory_format=torch.preserve_format).to(tensor.device)
                buffer[name].requires_grad_(False)
            for name, tensor in parameters_psi_only.items():
                buffer[name] = torch.zeros_like(tensor, memory_format=torch.preserve_format).to(tensor.device)
                buffer[name].requires_grad_(False)
            self.project06task01_buffer[buffer_names[_]] = buffer
        
        self.parameters_theta_only = parameters_theta_only
        self.parameters_theta_psi = parameters_theta_psi
        self.parameters_psi_only = parameters_psi_only
        
        self.coefficient_d = pseudo_lr
        self.coefficient_c1 = 0.
        self.coefficient_c2 = 0.
        self.coefficient_c3 = 0.
        self.coefficient_c4 = 0.

        if num_gpus == 8 and freeze == 18:
            self.neg_data_num = neg_data_num
            self.pipeline_init()
    
    def pipeline_init(self, preserve_gpu_0_input=False):
        # hidden state buffers
        if not preserve_gpu_0_input:
            self.pipeline_buffers_gpu_0_head = []
            for _ in range(2 + self.neg_data_num):
                self.pipeline_buffers_gpu_0_head.append(torch.zeros([1, 4096, 3072], dtype=torch.float32, device=torch.device('cuda:0'), requires_grad=True))
        self.pipeline_buffers_gpu_0_tail = [torch.zeros([1, 4096, 3072], dtype=torch.float32, device=torch.device('cuda:0'), requires_grad=True)]
        self.pipeline_buffers_gpu_1_to_7 = []
        for _1 in range(7):
            temp = []
            for _2 in range(8 - _1):
                temp.append({
                    'input': torch.zeros([1, 4096, 3072], dtype=torch.float32, device=torch.device(f'cuda:{_1 + 1}'), requires_grad=True),
                    'output': torch.zeros([1, 4096, 3072], dtype=torch.float32, device=torch.device(f'cuda:{_1 + 1}'), requires_grad=True),
                })
            self.pipeline_buffers_gpu_1_to_7.append(temp)
        return
    
    def save_tensor_gpu_0(self, head_tensor, data_idx):
        self.pipeline_buffers_gpu_0_head[data_idx] = head_tensor
        return
    
    def end_gpu_0_forward(self, data_idx):
        return float(self.pipeline_buffers_gpu_0_head[data_idx][-1, -1, -1])
    
    def load_tensor_gpu_0(self, data_idx_buffer):
        hidden_states = self.pipeline_buffers_gpu_1_to_7[-1][data_idx_buffer]['output']
        with torch.no_grad():
            self.pipeline_buffers_gpu_0_tail[0].copy_(hidden_states)
        return self.pipeline_buffers_gpu_0_tail[0]
    
    def calculate_loss_gpu_0(self, loss):
        loss.backward()
        return
    
    def end_gpu_0_calculate_loss(self, data_idx_buffer_1):
        return float(self.pipeline_buffers_gpu_1_to_7[-1][data_idx_buffer_1]['output'].grad[-1, -1, -1])
    
    def transfer_tensor_gpu_1_to_7(self, gpu_idx, data_idx_buffer_1, data_idx_buffer_2):
        hidden_states = (
            self.pipeline_buffers_gpu_1_to_7[gpu_idx - 2][data_idx_buffer_1]['output'] if gpu_idx != 1 else
            self.pipeline_buffers_gpu_0_head[data_idx_buffer_1]
        )
        with torch.no_grad():
            self.pipeline_buffers_gpu_1_to_7[gpu_idx - 1][data_idx_buffer_2]['input'].copy_(hidden_states)
        return self.pipeline_buffers_gpu_1_to_7[gpu_idx - 1][data_idx_buffer_2]['input']
    
    def save_tensor_gpu_1_to_7(self, gpu_idx, output_tensor, data_idx_buffer_2):
        self.pipeline_buffers_gpu_1_to_7[gpu_idx - 1][data_idx_buffer_2]['output'] = output_tensor
        return
    
    def end_gpu_1_to_7_forward(self, gpu_idx, data_idx_buffer_2):
        return float(self.pipeline_buffers_gpu_1_to_7[gpu_idx - 1][data_idx_buffer_2]['output'][-1, -1, -1])
    
    def transfer_tensor_grad_gpu_1_to_7(self, gpu_idx, data_idx_buffer_1, data_idx_buffer_2):
        hidden_state = (
            self.pipeline_buffers_gpu_1_to_7[gpu_idx][data_idx_buffer_1]['input'] if gpu_idx != 7 else
            self.pipeline_buffers_gpu_0_tail[data_idx_buffer_1]
        )
        if self.pipeline_buffers_gpu_1_to_7[gpu_idx - 1][data_idx_buffer_2]['output'].grad == None:
            self.pipeline_buffers_gpu_1_to_7[gpu_idx - 1][data_idx_buffer_2]['output'].grad = torch.zeros([1, 4096, 3072], dtype=torch.float32, device=torch.device(f'cuda:{gpu_idx}'))
        self.pipeline_buffers_gpu_1_to_7[gpu_idx - 1][data_idx_buffer_2]['output'].grad.copy_(hidden_state.grad)
        return
    
    def backward_gpu_1_to_7(self, gpu_idx, data_idx_buffer_2):
        self.pipeline_buffers_gpu_1_to_7[gpu_idx - 1][data_idx_buffer_2]['output'].backward(
            gradient=self.pipeline_buffers_gpu_1_to_7[gpu_idx - 1][data_idx_buffer_2]['output'].grad,
        )
        return
    
    def end_gpu_1_to_7_backward(self, gpu_idx, data_idx_buffer_2):
        result = (
            float(self.pipeline_buffers_gpu_1_to_7[gpu_idx - 1][data_idx_buffer_2]['input'].grad[-1, -1, -1]) if gpu_idx == 1 else
            float(self.pipeline_buffers_gpu_1_to_7[gpu_idx - 2][data_idx_buffer_2]['output'].grad[-1, -1, -1])
        )
        return result
    
    def param_operator(self, operation: str, **kwargs):
        field = kwargs.get('field')
        if operation == PARAM_OPERATION_CUT:
            origin = kwargs.get('origin')
            target = kwargs.get('target')
            gpu = kwargs.get('gpu')
            self.param_operator_cut(origin, target, field, gpu)
            return
        elif operation == PARAM_OPERATION_COPY:
            origin = kwargs.get('origin')
            target = kwargs.get('target')
            self.param_operator_copy(origin, target, field)
            return
        elif operation == PARAM_OPERATION_ADD:
            origin = kwargs.get('origin')
            target = kwargs.get('target')
            coefficient = kwargs.get('coefficient')
            zero = kwargs.get('zero')
            self.param_operate_add(origin, target, coefficient, field, zero)
            return
        elif operation == PARAM_OPERATION_DOT:
            origin = kwargs.get('origin')
            return self.param_operate_dot(origin, field)
        elif operation == PARAM_OPERATION_MUL:
            target = kwargs.get('target')
            coefficient = kwargs.get('coefficient')
            gpu = kwargs.get('gpu')
            self.patam_operate_mul(target, coefficient, field, gpu)
            return
        else:
            raise ValueError('[Project06Task01] theta operate operator wrong.')
    
    def param_operator_cut(self, origin, target, field, gpu=-1):
        if (
            (origin == PARAM_OPERATE_OBJECT_MODEL_PARAM_GRADIENT) and
            (target in PARAM_OPERATE_OBJECT_BUFFERS)
        ):
            for f in field:
                param_set = None
                if f == PARAM_OPERATE_FIELD_THETA_ONLY:
                    param_set = self.parameters_theta_only
                elif f == PARAM_OPERATE_FIELD_THETA_PSI:
                    param_set = self.parameters_theta_psi
                elif f == PARAM_OPERATE_FIELD_PSI_ONLY:
                    param_set = self.parameters_psi_only
                else:
                    raise ValueError('[Project06Task01] param operate cut parameter wrong.')
                for name, tensor in param_set.items():
                    if (gpu == None) or (gpu == -1) or (tensor.device == torch.device(f'cuda:{gpu}')):
                        with torch.no_grad():
                            self.project06task01_buffer[target][name].copy_(tensor.grad)
                            tensor.grad.zero_()
        elif (
            (origin in PARAM_OPERATE_OBJECT_BUFFERS) and
            (target == PARAM_OPERATE_OBJECT_MODEL_PARAM_GRADIENT)
        ):
            for f in field:
                param_set = None
                if f == PARAM_OPERATE_FIELD_THETA_ONLY:
                    param_set = self.parameters_theta_only
                elif f == PARAM_OPERATE_FIELD_THETA_PSI:
                    param_set = self.parameters_theta_psi
                elif f == PARAM_OPERATE_FIELD_PSI_ONLY:
                    param_set = self.parameters_psi_only
                else:
                    raise ValueError('[Project06Task01] param operate cut parameter wrong.')
                for name, tensor in param_set.items():
                    with torch.no_grad():
                        tensor.grad.copy_(self.project06task01_buffer[origin][name])
                        self.project06task01_buffer[origin][name].zero_()
        else:
            raise ValueError('[Project06Task01] param operate cut parameter wrong.')
        return
    
    def param_operator_copy(self, origin, target, field):
        if (
            (origin == PARAM_OPERATE_OBJECT_MODEL_PARAM) and
            (target in PARAM_OPERATE_OBJECT_BUFFERS)
        ):
            for f in field:
                param_set = None
                if f == PARAM_OPERATE_FIELD_THETA_ONLY:
                    param_set = self.parameters_theta_only
                elif f == PARAM_OPERATE_FIELD_THETA_PSI:
                    param_set = self.parameters_theta_psi
                elif f == PARAM_OPERATE_FIELD_PSI_ONLY:
                    param_set = self.parameters_psi_only
                else:
                    raise ValueError('[Project06Task01] param operate copy parameter wrong.')
                for name, tensor in param_set.items():
                    with torch.no_grad():
                        self.project06task01_buffer[target][name].copy_(tensor)
        elif (
            (origin in PARAM_OPERATE_OBJECT_BUFFERS) and
            (target == PARAM_OPERATE_OBJECT_MODEL_PARAM)
        ):
            for f in field:
                param_set = None
                if f == PARAM_OPERATE_FIELD_THETA_ONLY:
                    param_set = self.parameters_theta_only
                elif f == PARAM_OPERATE_FIELD_THETA_PSI:
                    param_set = self.parameters_theta_psi
                elif f == PARAM_OPERATE_FIELD_PSI_ONLY:
                    param_set = self.parameters_psi_only
                else:
                    raise ValueError('[Project06Task01] param operate copy parameter wrong.')
                for name, tensor in param_set.items():
                    with torch.no_grad():
                        tensor.copy_(self.project06task01_buffer[origin][name])
        elif (
            (origin in PARAM_OPERATE_OBJECT_BUFFERS) and
            (target == PARAM_OPERATE_OBJECT_MODEL_PARAM_GRADIENT)
        ):
            for f in field:
                param_set = None
                if f == PARAM_OPERATE_FIELD_THETA_ONLY:
                    param_set = self.parameters_theta_only
                elif f == PARAM_OPERATE_FIELD_THETA_PSI:
                    param_set = self.parameters_theta_psi
                elif f == PARAM_OPERATE_FIELD_PSI_ONLY:
                    param_set = self.parameters_psi_only
                else:
                    raise ValueError('[Project06Task01] param operate copy parameter wrong.')
                for name, tensor in param_set.items():
                    with torch.no_grad():
                        tensor.grad.copy_(self.project06task01_buffer[origin][name])
        else:
            raise ValueError('[Project06Task01] theta operate copy parameter wrong.')
        return
    
    def param_operate_add(self, origin, target, coefficient, field, zero=False):
        if (
            (origin in PARAM_OPERATE_OBJECT_BUFFERS) and
            (target == PARAM_OPERATE_OBJECT_MODEL_PARAM)
        ):
            for f in field:
                param_set = None
                if f == PARAM_OPERATE_FIELD_THETA_ONLY:
                    param_set = self.parameters_theta_only
                elif f == PARAM_OPERATE_FIELD_THETA_PSI:
                    param_set = self.parameters_theta_psi
                elif f == PARAM_OPERATE_FIELD_PSI_ONLY:
                    param_set = self.parameters_psi_only
                else:
                    raise ValueError('[Project06Task01] param operate add parameter wrong.')
                for name, tensor in param_set.items():
                    with torch.no_grad():
                        tensor.add_(self.project06task01_buffer[origin][name], alpha=coefficient)
        elif (
            (origin in PARAM_OPERATE_OBJECT_BUFFERS) and
            (target in PARAM_OPERATE_OBJECT_BUFFERS)
        ):
            for f in field:
                param_set = None
                if f == PARAM_OPERATE_FIELD_THETA_ONLY:
                    param_set = self.parameters_theta_only
                elif f == PARAM_OPERATE_FIELD_THETA_PSI:
                    param_set = self.parameters_theta_psi
                elif f == PARAM_OPERATE_FIELD_PSI_ONLY:
                    param_set = self.parameters_psi_only
                else:
                    raise ValueError('[Project06Task01] param operate add parameter wrong.')
                for name in param_set.keys():
                    with torch.no_grad():
                        self.project06task01_buffer[target][name].add_(
                            self.project06task01_buffer[origin][name],
                            alpha=coefficient
                        )
        elif (
            (origin == PARAM_OPERATE_OBJECT_MODEL_PARAM_GRADIENT) and
            (target in PARAM_OPERATE_OBJECT_BUFFERS)
        ):
            if not zero:
                raise ValueError('[Project06Task01] theta operate add parameter wrong, gradient should be zero after the operation.')
            for f in field:
                param_set = None
                if f == PARAM_OPERATE_FIELD_THETA_ONLY:
                    param_set = self.parameters_theta_only
                elif f == PARAM_OPERATE_FIELD_THETA_PSI:
                    param_set = self.parameters_theta_psi
                elif f == PARAM_OPERATE_FIELD_PSI_ONLY:
                    param_set = self.parameters_psi_only
                else:
                    raise ValueError('[Project06Task01] param operate add parameter wrong.')
                for name, tensor in param_set.items():
                    with torch.no_grad():
                        self.project06task01_buffer[target][name].add_(tensor.grad, alpha=coefficient)
                        tensor.grad.zero_()
        else:
            raise ValueError('[Project06Task01] theta operate add parameter wrong.')
        return
    
    def param_operate_dot(self, origin, field):
        buffer_1, buffer_2 = origin[0], origin[1]
        product = 0.
        for f in field:
            param_set = None
            if f == PARAM_OPERATE_FIELD_THETA_ONLY:
                param_set = self.parameters_theta_only
            elif f == PARAM_OPERATE_FIELD_THETA_PSI:
                param_set = self.parameters_theta_psi
            elif f == PARAM_OPERATE_FIELD_PSI_ONLY:
                param_set = self.parameters_psi_only
            else:
                raise ValueError('[Project06Task01] param operate dot parameter wrong.')
            for name in param_set.keys():
                with torch.no_grad():
                    product += float(torch.mul(
                        self.project06task01_buffer[buffer_1][name],
                        self.project06task01_buffer[buffer_2][name]
                    ).sum())
        return product
    
    def patam_operate_mul(self, target, coefficient, field, gpu=-1):
        if target in PARAM_OPERATE_OBJECT_BUFFERS:
            for f in field:
                param_set = None
                if f == PARAM_OPERATE_FIELD_THETA_ONLY:
                    param_set = self.parameters_theta_only
                elif f == PARAM_OPERATE_FIELD_THETA_PSI:
                    param_set = self.parameters_theta_psi
                elif f == PARAM_OPERATE_FIELD_PSI_ONLY:
                    param_set = self.parameters_psi_only
                else:
                    raise ValueError('[Project06Task01] param operate dot parameter wrong.')
                for name in param_set.keys():
                    with torch.no_grad():
                        self.project06task01_buffer[target][name].mul_(coefficient)
        elif target == PARAM_OPERATE_OBJECT_MODEL_PARAM_GRADIENT:
            for f in field:
                param_set = None
                if f == PARAM_OPERATE_FIELD_THETA_ONLY:
                    param_set = self.parameters_theta_only
                elif f == PARAM_OPERATE_FIELD_THETA_PSI:
                    param_set = self.parameters_theta_psi
                elif f == PARAM_OPERATE_FIELD_PSI_ONLY:
                    param_set = self.parameters_psi_only
                else:
                    raise ValueError('[Project06Task01] param operate dot parameter wrong.')
                for name, tensor in param_set.items():
                    if (gpu == None) or (gpu == -1) or (tensor.device == torch.device(f'cuda:{gpu}')):
                        with torch.no_grad():
                            tensor.grad.mul_(coefficient)
        return