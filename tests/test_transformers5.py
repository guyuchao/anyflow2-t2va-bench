import importlib.util
import sys
import unittest

from anyflow_bench.common import ROOT

AVAILABLE = all(importlib.util.find_spec(name) for name in ('torch', 'transformers', 'timm'))


@unittest.skipUnless(AVAILABLE, 'Requires the metric environment')
class TransformersCompatibilityTests(unittest.TestCase):
    def test_tag2text_beam_generation_with_legacy_cache(self):
        import torch
        sys.path.insert(0, str(ROOT / 'vendor'))
        from vbench.third_party.tag2Text.med import BertConfig, BertLMHeadModel
        config = BertConfig(vocab_size=32, hidden_size=16, num_hidden_layers=1,
                            num_attention_heads=2, intermediate_size=32)
        config.encoder_width = 16
        config.add_cross_attention = True
        model = BertLMHeadModel(config).eval()
        with torch.no_grad():
            tokens = model.generate(torch.tensor([[1, 2]]), num_beams=3, max_length=6,
                                    min_length=6, eos_token_id=3, pad_token_id=0,
                                    encoder_hidden_states=torch.randn(3, 4, 16))
        self.assertEqual(tuple(tokens.shape), (1, 6))

    def test_legacy_beam_ranking_counts_prompt_tokens(self):
        import torch
        from anyflow_bench.transformers_compat import BeamHypotheses
        hypotheses = BeamHypotheses(num_beams=2, length_penalty=1.0, early_stopping=False)
        hypotheses.add(torch.arange(8), -3.0)
        hypotheses.add(torch.arange(12), -5.0)
        # Subtracting a four-token prompt would incorrectly prefer the longer caption.
        best = max(hypotheses.beams, key=lambda item: item[0])[1]
        self.assertEqual(len(best), 8)

    def test_synchformer_ast_forward(self):
        import torch
        sys.path.insert(0, str(ROOT / 'vendor/third_party/Synchformer'))
        from model.modules.feat_extractors.audio.hf_src.modeling_ast import ASTConfig, ASTModel
        config = ASTConfig(hidden_size=16, num_hidden_layers=1, num_attention_heads=2,
                           intermediate_size=32, max_length=64, num_mel_bins=32)
        model = ASTModel(config).eval()
        with torch.no_grad():
            output, _ = model(torch.randn(1, 64, 32))
        self.assertEqual(output.last_hidden_state.shape[-1], 16)
        self.assertTrue(torch.isfinite(output.last_hidden_state).all())


if __name__ == '__main__':
    unittest.main()
