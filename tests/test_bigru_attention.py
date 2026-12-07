import unittest

import torch

from src.gru_seq2seq import BiGRUAttention


class BiGRUAttentionTests(unittest.TestCase):
    def setUp(self):
        torch.manual_seed(42)
        self.model = BiGRUAttention(10, 12, hidden_size=8, num_layers=2)
        self.source = torch.tensor([[4, 5, 3, 0], [6, 3, 0, 0]])
        self.target = torch.tensor([[2, 7, 8, 3], [2, 9, 3, 0]])

    def test_attention_masks_padding_and_training_backpropagates(self):
        self.model.eval()
        outputs, hidden, mask = self.model.encode(self.source)
        context, weights = self.model.attend(outputs, hidden, mask)
        self.assertEqual(context.shape, (2, 1, 16))
        self.assertTrue(torch.allclose(weights.sum(dim=1), torch.ones(2)))
        self.assertTrue(torch.all(weights[~mask] == 0))
        self.assertEqual(self.model(self.source, self.target[:, :-1]).shape, (2, 3, 12))
        self.model.loss(self.source, self.target).backward()
        for param in (self.model.encoder.weight_ih_l0_reverse, self.model.attention.score.weight,
                      self.model.decoder.weight_ih_l0, self.model.embeddings.source_embedding.weight):
            self.assertIsNotNone(param.grad)
            self.assertGreater(param.grad.abs().sum().item(), 0)

    def test_original_checkpoint_names_load_without_changing_predictions(self):
        replacements = {"encoder_bridge.": "bridge.",
                        "attention.encoder_projection.": "attention_encoder.",
                        "attention.decoder_projection.": "attention_decoder.",
                        "attention.score.": "attention_score."}
        old = {}
        for key, value in self.model.state_dict().items():
            for new, previous in replacements.items():
                if key.startswith(new):
                    key = previous + key[len(new):]
                    break
            old[key] = value.clone()
        restored = BiGRUAttention(10, 12, hidden_size=8, num_layers=2)
        restored.load_state_dict(old)
        self.model.eval()
        restored.eval()
        self.assertTrue(torch.equal(self.model(self.source, self.target[:, :-1]),
                                    restored(self.source, self.target[:, :-1])))

    def test_padding_and_greedy_decoding(self):
        self.model.eval()
        with torch.no_grad():
            a = self.model(self.source[:1, :3], self.target[:1, :-1])
            b = self.model(self.source[:1], self.target[:1, :-1])
            self.assertTrue(torch.allclose(a, b, atol=1e-6))
            extended = torch.nn.functional.pad(self.target, (0, 2))
            self.assertTrue(torch.allclose(self.model.loss(self.source, self.target),
                                           self.model.loss(self.source, extended), atol=1e-6))
            self.model.output_projection.weight.zero_()
            self.model.output_projection.bias.zero_()
            self.model.output_projection.bias[3] = 10
            result = self.model.greedy_decode(self.source, bos_id=2, eos_id=3, max_new_tokens=5)
            self.assertTrue(torch.equal(result, torch.tensor([[3], [3]])))


if __name__ == "__main__":
    unittest.main()
