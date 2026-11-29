import unittest

import torch

from src.gru_seq2seq import GRUSeq2Seq


class GRUSeq2SeqTests(unittest.TestCase):
    def setUp(self):
        torch.manual_seed(7)
        self.model = GRUSeq2Seq(10, 12, hidden_size=16, num_layers=2)
        self.source = torch.tensor([[4, 5, 3, 0], [6, 3, 0, 0]])
        self.target = torch.tensor([[2, 7, 8, 3], [2, 9, 3, 0]])

    def test_forward_loss_and_backpropagation(self):
        logits = self.model(self.source, self.target[:, :-1])
        self.assertEqual(logits.shape, (2, 3, 12))
        loss = self.model.loss(self.source, self.target)
        loss.backward()
        for parameter in (self.model.embeddings.source_embedding.weight,
                          self.model.embeddings.target_embedding.weight,
                          self.model.encoder.weight_ih_l0,
                          self.model.decoder.weight_ih_l0,
                          self.model.output_projection.weight):
            self.assertIsNotNone(parameter.grad)
            self.assertGreater(parameter.grad.abs().sum().item(), 0)

    def test_padding_does_not_change_encoding_or_loss(self):
        self.model.eval()
        with torch.no_grad():
            first = self.model.encode(self.source[:1, :3])
            padded = self.model.encode(self.source[:1])
            self.assertTrue(torch.allclose(first, padded, atol=1e-6))
            extended = torch.nn.functional.pad(self.target, (0, 2), value=0)
            self.assertTrue(torch.allclose(self.model.loss(self.source, self.target),
                                           self.model.loss(self.source, extended)))
        with self.assertRaises(ValueError):
            self.model.encode(torch.tensor([[4, 0, 5]]))

    def test_bidirectional_encoder_backpropagation_and_padding(self):
        model = GRUSeq2Seq(10, 12, hidden_size=16, num_layers=2,
                           bidirectional_encoder=True)
        model.eval()
        hidden = model.encode(self.source)
        self.assertEqual(hidden.shape, (2, 2, 16))
        self.assertTrue(torch.allclose(model.encode(self.source[:1, :3]),
                                       model.encode(self.source[:1]), atol=1e-6))
        model.loss(self.source, self.target).backward()
        for parameter in (model.encoder.weight_ih_l0_reverse,
                          model.encoder_bridge.weight,
                          model.decoder.weight_ih_l0):
            self.assertIsNotNone(parameter.grad)
            self.assertGreater(parameter.grad.abs().sum().item(), 0)
        self.assertEqual(model.greedy_decode(self.source, bos_id=2, eos_id=3,
                                             max_new_tokens=3).shape[0], 2)

    def test_greedy_stops_at_eos_and_respects_length_limit(self):
        self.model.eval()
        with torch.no_grad():
            self.model.output_projection.weight.zero_()
            self.model.output_projection.bias.zero_()
            self.model.output_projection.bias[3] = 10
        result = self.model.greedy_decode(self.source, bos_id=2, eos_id=3, max_new_tokens=5)
        self.assertTrue(torch.equal(result, torch.tensor([[3], [3]])))
        with torch.no_grad():
            self.model.output_projection.bias[3] = 0
            self.model.output_projection.bias[4] = 10
        result = self.model.greedy_decode(self.source, bos_id=2, eos_id=3, max_new_tokens=3)
        self.assertTrue(torch.equal(result, torch.full((2, 3), 4)))


if __name__ == "__main__":
    unittest.main()
