import concurrent.futures
from concurrent.futures import ThreadPoolExecutor
import time

PIPELINE_STATE_NOT_BEGUN = 0
PIPELINE_STATE_FORWARD_0 = 1
PIPELINE_STATE_FORWARD_1 = 2
PIPELINE_STATE_FORWARD_2 = 3
PIPELINE_STATE_FORWARD_3 = 4
PIPELINE_STATE_FORWARD_4 = 5
PIPELINE_STATE_FORWARD_5 = 6
PIPELINE_STATE_FORWARD_6 = 7
PIPELINE_STATE_FORWARD_7 = 8
PIPELINE_STATE_BACKWARD_0 = 9
PIPELINE_STATE_BACKWARD_7 = 10
PIPELINE_STATE_BACKWARD_6 = 11
PIPELINE_STATE_BACKWARD_5 = 12
PIPELINE_STATE_BACKWARD_4 = 13
PIPELINE_STATE_BACKWARD_3 = 14
PIPELINE_STATE_BACKWARD_2 = 15
PIPELINE_STATE_BACKWARD_1 = 16

THREAD_RESULT_NONE = 'none'
THREAD_RESULT_BUSY = 'busy'
THREAD_RESULT_DONE = 'done'

THREAD_PROCESS_FORWARD = 'forward'
THREAD_PROCESS_BACKWARD = 'backward'

LOOP_SLEEP = 0.001

def get_thread_result(future):
    if future == None:
        return {'state': THREAD_RESULT_NONE}
    if isinstance(future, concurrent.futures.Future):
        if future.done():
            result = future.result()
            if (
                (not isinstance(result, dict)) or
                (set(result.keys()) != {'data_idx', 'process', 'result'})
            ):
                raise ValueError('[Project06Task01] thread result is wrong.')
            result['state'] = THREAD_RESULT_DONE
            return result
        else:
            return {'state': THREAD_RESULT_BUSY}
    else:
        raise ValueError('[Project06Task01] thread result is wrong.')

def update_pipeline_state(
    pipeline_state,
    pipeline_buffer_state,
    gpu_idx: int,
    data_idx: int,
    process,
):
    present_state = None
    if gpu_idx == 0 and process == THREAD_PROCESS_FORWARD:
        present_state = PIPELINE_STATE_NOT_BEGUN
    elif gpu_idx == 0 and process == THREAD_PROCESS_BACKWARD:
        present_state = PIPELINE_STATE_FORWARD_7
    elif gpu_idx in list(range(1,8)) and process == THREAD_PROCESS_FORWARD:
        present_state = gpu_idx
    elif gpu_idx in list(range(1,8)) and process == THREAD_PROCESS_BACKWARD:
        present_state = 16 - gpu_idx
        buffer_idx = None
        for idx, buffer_state in enumerate(pipeline_buffer_state[gpu_idx - 1]):
            if buffer_state['data_idx'] == data_idx:
                buffer_idx = idx
        pipeline_buffer_state[gpu_idx - 1][buffer_idx]['allocated'] = False
    else:
        raise ValueError('[Project06Task01] parameter updating pipeline state is wrong.')
    if present_state != pipeline_state[data_idx]:
        raise ValueError('[Project06Task01] present pipeline state is upexpected.')
    pipeline_state[data_idx] += 1
    return pipeline_state, pipeline_buffer_state

def get_next_process(pipeline_state, pipeline_buffer_state, gpu_idx):
    if gpu_idx == 0:
        if PIPELINE_STATE_FORWARD_7 in pipeline_state:
            process = THREAD_PROCESS_BACKWARD
            data_idx = None
            for _ in range(len(pipeline_state)):
                if pipeline_state[_] == PIPELINE_STATE_FORWARD_7:
                    data_idx = _
                    break
            data_idx_buffer_1 = None
            for _1, _2 in enumerate(pipeline_buffer_state[-1]):
                if _2['data_idx'] == data_idx:
                    data_idx_buffer_1 = _1
                    break
            return (
                {
                    'data_idx': data_idx,
                    'data_idx_buffer_1': data_idx_buffer_1,
                    'data_idx_buffer_2': None,
                    'process': process,
                }, pipeline_buffer_state
            )
        if PIPELINE_STATE_NOT_BEGUN in pipeline_state:
            process = THREAD_PROCESS_FORWARD
            data_idx = None
            for _ in range(len(pipeline_state)):
                if pipeline_state[_] == PIPELINE_STATE_NOT_BEGUN:
                    data_idx = _
                    break
            return (
                {
                    'data_idx': data_idx,
                    'data_idx_buffer_1': None,
                    'data_idx_buffer_2': None,
                    'process': process,
                }, pipeline_buffer_state
            )
        return None, pipeline_buffer_state
    else:
        buffer_size = 9 - gpu_idx
        buffer_used = 0
        for _1, _2 in enumerate(pipeline_buffer_state[gpu_idx - 1]):
            if _2['allocated']:
                buffer_used += 1
        # forward
        if (buffer_used < buffer_size) and (gpu_idx in pipeline_state):
            process = THREAD_PROCESS_FORWARD
            data_idx = None
            for _ in range(len(pipeline_state)):
                if pipeline_state[_] == gpu_idx:
                    data_idx = _
                    break
            
            data_idx_buffer_1 = None
            if gpu_idx == 1:
                data_idx_buffer_1 = data_idx
            else:
                for _1, _2 in enumerate(pipeline_buffer_state[gpu_idx - 2]):
                    if _2['data_idx'] == data_idx:
                        data_idx_buffer_1 = _1
                        break
            
            data_idx_buffer_2 = None
            for _1, _2 in enumerate(pipeline_buffer_state[gpu_idx - 1]):
                if not _2['allocated']:
                    data_idx_buffer_2 = _1
                    pipeline_buffer_state[gpu_idx - 1][_1] = {'allocated': True, 'data_idx': data_idx}
                    break
            
            return (
                {
                    'data_idx': data_idx,
                    'data_idx_buffer_1': data_idx_buffer_1,
                    'data_idx_buffer_2': data_idx_buffer_2,
                    'process': process,
                }, pipeline_buffer_state
            )
        # backward
        if 16 - gpu_idx in pipeline_state:
            process = THREAD_PROCESS_BACKWARD
            data_idx = None
            for _ in range(len(pipeline_state)):
                if pipeline_state[_] == 16 - gpu_idx:
                    data_idx = _
                    break
            
            data_idx_buffer_1 = None
            for _1, _2 in enumerate(pipeline_buffer_state[gpu_idx - 1]):
                if _2['data_idx'] == data_idx:
                    data_idx_buffer_1 = _1
                    break
            
            data_idx_buffer_2 = None
            if gpu_idx == 1:
                pass
            else:
                for _1, _2 in enumerate(pipeline_buffer_state[gpu_idx - 2]):
                    if _2['data_idx'] == data_idx:
                        data_idx_buffer_2 = _1
                        break
            
            return (
                {
                    'data_idx': data_idx,
                    'data_idx_buffer_1': data_idx_buffer_1,
                    'data_idx_buffer_2': data_idx_buffer_2,
                    'process': process,
                }, pipeline_buffer_state
            )
        return None, pipeline_buffer_state

def train_pipeline(
    process_function: callable,
    args,
    model,
    optimizer,
    inputs,
    step,
):
    # print('begin pipeline.')
    pipeline_state = [(PIPELINE_STATE_NOT_BEGUN if step == 0 else PIPELINE_STATE_FORWARD_0)] * (2 + args.neg_data_num)
    pipeline_buffer_state = [([{'allocated': False, 'data_idx': None} for _1 in range(8 - _2)]) for _2 in range(7)]
    with ThreadPoolExecutor(max_workers=8) as executor:
        futures = [None] * 8
        while True:
            if pipeline_state == [PIPELINE_STATE_BACKWARD_1] * (2 + args.neg_data_num):
                break
            for gpu_idx in range(8):
                result = get_thread_result(futures[gpu_idx])
                if result['state'] == THREAD_RESULT_BUSY:
                    continue
                if result['state'] == THREAD_RESULT_DONE:
                    pipeline_state, pipeline_buffer_state = update_pipeline_state(
                        pipeline_state,
                        pipeline_buffer_state,
                        gpu_idx=gpu_idx,
                        data_idx=result['data_idx'],
                        process=result['process'],
                    )
                if result['state'] in [THREAD_RESULT_DONE, THREAD_RESULT_NONE]:
                    next_process_info, pipeline_buffer_state = get_next_process(
                        pipeline_state,
                        pipeline_buffer_state,
                        gpu_idx=gpu_idx,
                    )
                    if next_process_info == None:
                        futures[gpu_idx] = None
                    else:
                        # print(pipeline_state)
                        # print(f'gpu {gpu_idx}, {str(next_process_info)}.')
                        futures[gpu_idx] = executor.submit(
                            process_function,
                            args=args,
                            gpu_idx=gpu_idx,
                            data_idx=next_process_info['data_idx'],
                            data_idx_buffer_1=next_process_info['data_idx_buffer_1'],
                            data_idx_buffer_2=next_process_info['data_idx_buffer_2'],
                            process=next_process_info['process'],
                            model=model,
                            optimizer=optimizer,
                            inputs=inputs,
                            step=step,
                        )
                    continue
                raise ValueError('[Project06Task01] thread result is wrong.')
            time.sleep(LOOP_SLEEP)
    return
