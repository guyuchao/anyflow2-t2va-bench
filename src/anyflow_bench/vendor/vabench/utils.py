"""JSON metadata readers extracted from VABench/vabench/utils.py."""
import json

def load_dimension_info(json_dir, dimension, lang):
    video_list = []
    audio_list = []
    prompt_dict_ls = []
    full_prompt_list = load_json(json_dir)


    def ensure_list(x):
        if x is None:
            return []
        return x if isinstance(x, list) else [x]

    for prompt_dict in full_prompt_list:
        dims = prompt_dict.get('dimension', [])
        if isinstance(dims, list) and dimension in dims and 'video_list' in prompt_dict:
            prompt = (
                prompt_dict.get(f'prompt_{lang}')
                or prompt_dict.get('prompt_en')
                or prompt_dict.get('prompt')
                or ''
            )
            cur_video_list = ensure_list(prompt_dict.get('video_list'))
            cur_audio_list = ensure_list(prompt_dict.get('audio_list'))

            video_list += cur_video_list
            audio_list += cur_audio_list

            prompt_vision = prompt_dict.get('prompt_vision', '')
            prompt_audio = prompt_dict.get('prompt_audio', '')

            prompt_dict_item = {
                'prompt': prompt,
                'video_list': cur_video_list,
                'audio_list': cur_audio_list,
                'prompt_vision': prompt_vision,
                'prompt_audio': prompt_audio,
            }
            if 'auxiliary_info_vision' in prompt_dict:
                prompt_dict_item['auxiliary_info_vision'] = prompt_dict['auxiliary_info_vision']
            if 'auxiliary_info_audio' in prompt_dict:
                prompt_dict_item['auxiliary_info_audio'] = prompt_dict['auxiliary_info_audio']
            prompt_dict_ls.append(prompt_dict_item)
    return video_list, audio_list, prompt_dict_ls

def load_json(path):
    """
    Load a JSON file from the given file path.
    
    Parameters:
    - file_path (str): The path to the JSON file.
    
    Returns:
    - data (dict or list): The data loaded from the JSON file, which could be a dictionary or a list.
    """
    with open(path, 'r', encoding='utf-8') as f:
        return json.load(f)
