# Copyright 2022 The HuggingFace Team. All rights reserved.
#
# Licensed under the Apache License, Version 2.0 (the "License");
# you may not use this file except in compliance with the License.
# You may obtain a copy of the License at
#
#     http://www.apache.org/licenses/LICENSE-2.0
#
# Unless required by applicable law or agreed to in writing, software
# distributed under the License is distributed on an "AS IS" BASIS,
# WITHOUT WARRANTIES OR CONDITIONS OF ANY KIND, either express or implied.
# See the License for the specific language governing permissions and
# limitations under the License.

from typing import List, Optional, Set, Tuple
import torch
from torch import Tensor

def find_pruneable_heads_and_indices(
    heads: List[int], n_heads: int, head_size: int, already_pruned_heads: Set[int]
) -> Tuple[Set[int], torch.LongTensor]:
    """
    Finds the heads and their indices taking `already_pruned_heads` into account.

    Args:
        heads (`List[int]`): List of the indices of heads to prune.
        n_heads (`int`): The number of heads in the model.
        head_size (`int`): The size of each head.
        already_pruned_heads (`Set[int]`): A set of already pruned heads.

    Returns:
        `Tuple[Set[int], torch.LongTensor]`: A tuple with the remaining heads and their corresponding indices.
    """
    mask = torch.ones(n_heads, head_size)
    heads = set(heads) - already_pruned_heads  # Convert to set and remove already pruned heads
    for head in heads:
        # Compute how many pruned heads are before the head and move the index accordingly
        head = head - sum(1 if h < head else 0 for h in already_pruned_heads)
        mask[head] = 0
    mask = mask.view(-1).contiguous().eq(1)
    index: torch.LongTensor = torch.arange(len(mask))[mask].long()
    return heads, index

class LegacyHeadMaskMixin:
    def get_head_mask(
        self, head_mask: Optional[Tensor], num_hidden_layers: int, is_attention_chunked: bool = False
    ) -> Tensor:
        """
        Prepare the head mask if needed.

        Args:
            head_mask (`torch.Tensor` with shape `[num_heads]` or `[num_hidden_layers x num_heads]`, *optional*):
                The mask indicating if we should keep the heads or not (1.0 for keep, 0.0 for discard).
            num_hidden_layers (`int`):
                The number of hidden layers in the model.
            is_attention_chunked: (`bool`, *optional*, defaults to `False`):
                Whether or not the attentions scores are computed by chunks or not.

        Returns:
            `torch.Tensor` with shape `[num_hidden_layers x batch x num_heads x seq_length x seq_length]` or list with
            `[None]` for each layer.
        """
        if head_mask is not None:
            head_mask = self._convert_head_mask_to_5d(head_mask, num_hidden_layers)
            if is_attention_chunked is True:
                head_mask = head_mask.unsqueeze(-1)
        else:
            head_mask = [None] * num_hidden_layers

        return head_mask

    def _convert_head_mask_to_5d(self, head_mask, num_hidden_layers):
        """-> [num_hidden_layers x batch x num_heads x seq_length x seq_length]"""
        if head_mask.dim() == 1:
            head_mask = head_mask.unsqueeze(0).unsqueeze(0).unsqueeze(-1).unsqueeze(-1)
            head_mask = head_mask.expand(num_hidden_layers, -1, -1, -1, -1)
        elif head_mask.dim() == 2:
            head_mask = head_mask.unsqueeze(1).unsqueeze(-1).unsqueeze(-1)  # We can specify head_mask for each layer
        assert head_mask.dim() == 5, f"head_mask.dim != 5, instead {head_mask.dim()}"
        head_mask = head_mask.to(dtype=self.dtype)  # switch to float if need + fp16 compatibility
        return head_mask


# Beam hypothesis rules from Transformers 4.26.1 (Apache-2.0).
class BeamHypotheses:

    def __init__(self, num_beams: int, length_penalty: float, early_stopping: bool):
        self.length_penalty = length_penalty
        self.early_stopping = early_stopping
        self.num_beams = num_beams
        self.beams = []
        self.worst_score = 1000000000.0

    def __len__(self):
        return len(self.beams)

    def add(self, hyp: torch.LongTensor, sum_logprobs: float, beam_indices: Optional[torch.LongTensor]=None):
        score = sum_logprobs / hyp.shape[-1] ** self.length_penalty
        if len(self) < self.num_beams or score > self.worst_score:
            self.beams.append((score, hyp, beam_indices))
            if len(self) > self.num_beams:
                sorted_next_scores = sorted([(s, idx) for idx, (s, _, _) in enumerate(self.beams)])
                del self.beams[sorted_next_scores[0][1]]
                self.worst_score = sorted_next_scores[1][0]
            else:
                self.worst_score = min(score, self.worst_score)

    def is_done(self, best_sum_logprobs: float, cur_len: int) -> bool:
        if len(self) < self.num_beams:
            return False
        elif self.early_stopping:
            return True
        else:
            cur_score = best_sum_logprobs / cur_len ** self.length_penalty
            ret = self.worst_score >= cur_score
            return ret


def legacy_beam_search(model, input_ids, logits_processor, stopping_criteria, generation_config,
                       synced_gpus=False, **model_kwargs):
    # Preserve Tag2Text's original beam ranking, including prompt length in the penalty.
    beams = generation_config.num_beams
    batch_size = input_ids.shape[0] // beams
    eos = generation_config.eos_token_id
    eos = [eos] if isinstance(eos, int) else eos
    pad = generation_config.pad_token_id
    maximum = generation_config.max_length
    hypotheses = [BeamHypotheses(beams, generation_config.length_penalty,
                                 generation_config.early_stopping) for _ in range(batch_size)]
    done = [False] * batch_size
    beam_scores = torch.zeros((batch_size, beams), device=input_ids.device)
    beam_scores[:, 1:] = -1e9
    beam_scores = beam_scores.flatten()
    attention_mask = model_kwargs.get('attention_mask', torch.ones_like(input_ids))
    while input_ids.shape[-1] < maximum:
        # The original Tag2Text prepare_inputs_for_generation ignored the returned cache.
        output = model(input_ids=input_ids, attention_mask=attention_mask,
                       encoder_hidden_states=model_kwargs['encoder_hidden_states'],
                       encoder_attention_mask=model_kwargs.get('encoder_attention_mask'),
                       is_decoder=True, use_cache=False, return_dict=True)
        scores = logits_processor(input_ids, torch.nn.functional.log_softmax(output.logits[:, -1, :], dim=-1))
        vocab_size = scores.shape[-1]
        scores = (scores + beam_scores[:, None]).view(batch_size, beams * vocab_size)
        top_scores, top_tokens = torch.topk(scores, 2 * beams, dim=1, largest=True, sorted=True)
        top_indices = torch.div(top_tokens, vocab_size, rounding_mode='floor')
        top_tokens %= vocab_size
        next_scores = torch.zeros_like(top_scores[:, :beams])
        next_tokens = torch.full_like(top_tokens[:, :beams], pad)
        next_indices = torch.zeros_like(top_indices[:, :beams])
        for batch in range(batch_size):
            if done[batch]:
                continue
            count = 0
            for rank, (token, score, index) in enumerate(zip(top_tokens[batch], top_scores[batch], top_indices[batch])):
                parent = batch * beams + index
                if token.item() in eos:
                    if rank < beams:
                        hypotheses[batch].add(input_ids[parent].clone(), score.item())
                else:
                    next_scores[batch, count] = score
                    next_tokens[batch, count] = token
                    next_indices[batch, count] = parent
                    count += 1
                if count == beams:
                    break
            done[batch] = hypotheses[batch].is_done(top_scores[batch].max().item(), input_ids.shape[-1])
        beam_scores = next_scores.flatten()
        input_ids = torch.cat([input_ids[next_indices.flatten()], next_tokens.flatten()[:, None]], dim=-1)
        attention_mask = torch.cat([attention_mask, attention_mask.new_ones((attention_mask.shape[0], 1))], dim=-1)
        if all(done):
            break
    best = []
    for batch in range(batch_size):
        if not done[batch]:
            for beam in range(beams):
                index = batch * beams + beam
                hypotheses[batch].add(input_ids[index], beam_scores[index].item())
        best.append(sorted(hypotheses[batch].beams, key=lambda item: item[0])[-1][1])
    length = min(max(len(tokens) for tokens in best) + 1, maximum)
    decoded = input_ids.new_full((batch_size, length), pad)
    for batch, tokens in enumerate(best):
        decoded[batch, :len(tokens)] = tokens
        if len(tokens) < length:
            decoded[batch, len(tokens)] = eos[0]
    return decoded
