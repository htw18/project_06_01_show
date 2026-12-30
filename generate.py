import torch
from transformers import AutoTokenizer, GenerationConfig, LlamaTokenizerFast
import argparse
import json
import time
import random

from phi3.modeling_phi3 import Phi3ForCausalLM, logging
from phi3.configuration_phi3 import Phi3Config

logger = logging.get_logger(__name__)

TASK_ULTRACHAT_200K = 'ultrachat_200k'
TASK_CODEFORCES = 'codeforces'
TASK_HUMANEVAL = 'humaneval'

def get_args():
    parser = argparse.ArgumentParser()
    parser.add_argument('--config-path', type=str, default='/dir/of/model/config.json')
    parser.add_argument('--model-path', type=str, default='/dir/of/model/phi3.pt')
    parser.add_argument('--tokenizer-path', type=str, default='/dir/of/model/phi3_tokenizer')
    parser.add_argument('--output-dir', type=str, default='/dir/of/output')
    parser.add_argument('--experiment-name', type=str, default='generation')
    parser.add_argument('--test-dataset', type=str, default='')
    parser.add_argument('--split-number', type=int, default=-1)
    parser.add_argument('--debug', type=bool, default=False)
    return parser.parse_args()

def get_dataset(args):
    task = args.test_dataset
    if task == TASK_ULTRACHAT_200K:
        data = []
        with open('wrong', 'r') as reader:
            data = json.loads(reader.read())[1]['messages']
        dataset = []
        for _ in range(3):
            dataset.append(data[0:1 + 2 * _])
        return dataset
    elif task == TASK_CODEFORCES:
        dataset = []
        with open('/dir/of/dataset/codeforces/test.json', 'r') as reader:
            dataset = json.loads(reader.read())
        random.seed('618884')
        dataset = random.sample(dataset, k=10)
        new_dataset = []
        for data in dataset:
            data_1 = [
                {
                    'content': 'Here is a programming problem:\n\n' + data['problem'] + '\n\nPlease write a tutorial for this problem.',
                    'role': 'user'
                }
            ]
            data_2 = [
                {
                    'content': 'Here is a programming problem:\n\n' + data['problem'] + '\n\nPlease write a code that can solve this problem.',
                    'role': 'user'
                }
            ]
            new_dataset.append(data_1)
            new_dataset.append(data_2)
        return new_dataset
    elif task == TASK_HUMANEVAL:
        dataset = []
        with open('/dir/of/dataset/humaneval/humaneval_01.json', 'r') as reader:
        # with open('/dir/of/dataset/humaneval/humaneval.json', 'r') as reader:
            dataset = json.loads(reader.read())
        if args.debug == True:
            return dataset[0:4]
        split = 4
        if args.split_number != -1:
            split_size = len(dataset) // split + (1 if len(dataset) % split != 0 else 0)
            dataset = dataset[args.split_number * split_size:min((args.split_number + 1) * split_size, len(dataset))]
        return dataset
    else:
        raise ValueError('[Project06Task01] Invalid generation task.')

def process_text(data, tokenizer):
    text = ''
    for _, message in enumerate(data):
        if _ == len(data) - 1:
            if 'user' == message['role']:
                text += f'<|user|>{message["content"]}<|end|>\n<|assistant|>'
            elif 'assistant' == message['role']:
                text += f'<|assistant|>{message["content"]}'
            else:
                raise ValueError('[Project06Task01] Invalid input data.')
        elif 'user' == message['role']:
            text += f'<|user|>{message["content"]}<|end|>\n'
        elif 'assistant' == message['role']:
            text += f'<|assistant|>{message["content"]}<|end|>\n'
        else:
            raise ValueError('[Project06Task01] Invalid input data.')
    # print(text)
    # assert False
    input_ids = torch.LongTensor([tokenizer(text)['input_ids']])
    return input_ids

def init(args):
    torch.random.manual_seed(0)
    configuration = Phi3Config.from_pretrained(args.config_path)
    configuration.use_cache = False
    model = Phi3ForCausalLM(configuration)
    model.load_state_dict(torch.load(args.model_path, map_location=torch.device('cpu')))
    model.cuda(0)

    tokenizer = AutoTokenizer.from_pretrained(args.tokenizer_path)
    
    dataset = get_dataset(args)
    dataset = [process_text(data, tokenizer) for data in dataset]

    generation_config = GenerationConfig(max_new_tokens=1000)
    return tokenizer, model, dataset, generation_config

def generate(tokenizer: LlamaTokenizerFast, model: Phi3ForCausalLM, dataset: list[torch.LongTensor], generation_config):
    result = []
    logger.warning(f'[Info: Project06Task01] start generating.')
    start_time = time.time()
    for _, input_ids in enumerate(dataset):
        logger.warning(f'[Info: Project06Task01] {_ + 1}/{len(dataset)}.')
        with torch.no_grad():
            input_ids = input_ids.cuda(0)
            output_ids = model.generate(inputs=input_ids, generation_config=generation_config)
            result.append(tokenizer.decode(output_ids[0, input_ids.shape[1]:]))
    time_consume = time.time() - start_time
    logger.warning(f'[Info: Project06Task01] time consume: {time_consume:.4} second.')
    return result

def main():
    args = get_args()
    logger.warning(f'[Info: Project06Task01] begin.')

    tokenizer, model, dataset, generation_config = init(args)

    result = generate(tokenizer, model, dataset, generation_config)

    if args.debug == True:
        with open(args.output_dir + '/' + args.experiment_name + '.txt', 'w') as writer:
            for _, output in enumerate(result):
                writer.write(f'【{_}】\n\n')
                writer.write(output + '\n\n')
        logger.warning(f'[Info: Project06Task01] write result to {args.output_dir + "/" + args.experiment_name}.txt.')
    else:
        with open(args.output_dir + '/' + args.experiment_name + '.json', 'w') as writer:
            writer.write(json.dumps(result, indent=4))
        logger.warning(f'[Info: Project06Task01] write result to {args.output_dir + "/" + args.experiment_name}.json.')

if __name__ == "__main__":
    main()
