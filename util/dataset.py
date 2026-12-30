import torch
import json
import random

def prepare_template(tokenizer):
    chat_template_A = {
        'non-grad_before': '<|user|>Here is a programming problem:\n\n',
        'non-grad_after': '\n\nPlease write a tutorial for this problem.<|end|>\n<|assistant|>',
        'grad_before': '',
        'grad_after': '',
    }
    chat_template_B = {
        'non-grad_before': '<|user|>Here is a programming problem.\n\n',
        'non-grad_after': '\n\nPlease write a code that can solve this problem.<|end|>\n<|assistant|>',
        'grad_before': '',
        'grad_after': '',
    }
    for key in chat_template_A.keys():
        item = chat_template_A[key]
        item = tokenizer(item)['input_ids'][1:] if item != '' else []
        chat_template_A[key] = item
    for key in chat_template_B.keys():
        item = chat_template_B[key]
        item = tokenizer(item)['input_ids'][1:] if item != '' else []
        chat_template_B[key] = item
    return {'chat_template_A': chat_template_A, 'chat_template_B': chat_template_B}

def collate_1(data, tokenizer, template, max_length):
    problem = data['problem']
    tutorial = data['tutorial']
    code = data['code']
    problem, tutorial, code = tokenizer([problem, tutorial, code])['input_ids']
    problem = problem[1:]
    tutorial = tutorial[1:]
    code = code[1:]
    data_A = {
        'non-grad': (
            [1] + template['chat_template_A']['non-grad_before'] +
            problem + template['chat_template_A']['non-grad_after']
        ),
        'grad': (
            template['chat_template_A']['grad_before'] +
            tutorial + template['chat_template_A']['grad_after']
        ),
    }
    data_B = {
        'non-grad': (
            [1] + template['chat_template_B']['non-grad_before'] +
            problem + template['chat_template_B']['non-grad_after']
        ),
        'grad': (
            template['chat_template_B']['grad_before'] +
            code + template['chat_template_B']['grad_after']
        ),
    }
    if (
        (len(data_A['non-grad']) + len(data_A['grad']) > max_length) or
        (len(data_B['non-grad']) + len(data_B['grad']) > max_length)):
        return
    else:
        return {
            'input_ids': [
                data_B['non-grad'] + data_B['grad'] + [32000] * (max_length - len(data_B['non-grad']) - len(data_B['grad'])),
                data_A['non-grad'] + data_A['grad'] + [32000] * (max_length - len(data_A['non-grad']) - len(data_A['grad'])),
            ],
            'labels': [
                [-100] * len(data_B['non-grad']) + data_B['grad'] + [-100] * (max_length - len(data_B['non-grad']) - len(data_B['grad'])),
                [-100] * len(data_A['non-grad']) + data_A['grad'] + [-100] * (max_length - len(data_A['non-grad']) - len(data_A['grad'])),
            ],
        }

def collate_2(data: dict[str, list[list[int]]]):
    return {
        'input_ids': torch.LongTensor(data['input_ids']),
        'labels': torch.LongTensor(data['labels']),
    }

def get_dataset(tokenizer, dataset_name, max_length, begin_index=-1, end_index=-1, num_neg_data=1):
    template = prepare_template(tokenizer)
    dataset = []
    with open(dataset_name, 'r', encoding='utf-8') as reader:
        dataset = json.loads(reader.read())
    cosine = []
    with open(dataset_name[0:-5] + '_rag_cosine.json', 'r', encoding='utf-8') as reader:
        cosine = json.loads(reader.read())
    
    dataset = [collate_1(data, tokenizer, template, max_length) for data in dataset]
    new_dataset = []
    for _ in range(len(dataset)):
        if dataset[_] == None:
            continue
        if num_neg_data != 0:
            data_A_idx = [idx for idx, x in sorted(enumerate(cosine[_]), key=lambda x: -x[1])]
            min_rank = max(len(cosine) // 20, 5)
            max_rank = max(len(cosine) // 10, min_rank + num_neg_data + 1)
            data_A_idx = data_A_idx[min_rank:max_rank]
            data_A_idx = [idx for idx in data_A_idx if dataset[idx] != None]
            neg_idx = random.sample(data_A_idx, k=num_neg_data)
            for idx in neg_idx:
                dataset[_]['input_ids'].append(dataset[idx]['input_ids'][1])
                dataset[_]['labels'].append(dataset[idx]['labels'][1])
        new_dataset.append(collate_2(dataset[_]))
    if (begin_index != -1) or (end_index != -1):
        new_dataset = new_dataset[begin_index:end_index]
    return new_dataset
