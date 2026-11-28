import unittest

import torch

from scripts.character_embeddings import CharacterEmbeddings


class CharacterEmbeddingsTests(unittest.TestCase):
    def test_shapes_independent_weights_and_dropout(self):
        model = CharacterEmbeddings(7, 9)
        source_ids = torch.tensor([[1, 2, 0], [3, 4, 5]])
        target_ids = torch.tensor([[1, 2]])
        self.assertEqual(model.embed_source(source_ids).shape, (2, 3, 64))
        self.assertEqual(model.embed_target(target_ids).shape, (1, 2, 64))
        self.assertIsNot(model.source_embedding.weight, model.target_embedding.weight)
        self.assertEqual(model.dropout.p, 0.1)
        model.eval()
        self.assertTrue(torch.equal(model.embed_source(source_ids), model.source_embedding(source_ids)))
        self.assertTrue(torch.equal(model.embed_target(target_ids), model.target_embedding(target_ids)))

    def test_gradients_update_only_used_non_padding_tokens(self):
        model = CharacterEmbeddings(5, 6)
        model.eval()
        loss = model.embed_source(torch.tensor([0, 1])).sum() + model.embed_target(torch.tensor([0, 2])).sum()
        loss.backward()
        self.assertTrue(torch.all(model.source_embedding.weight.grad[0] == 0))
        self.assertTrue(torch.all(model.target_embedding.weight.grad[0] == 0))
        self.assertTrue(torch.all(model.source_embedding.weight.grad[1] != 0))
        self.assertTrue(torch.all(model.target_embedding.weight.grad[2] != 0))


if __name__ == "__main__":
    unittest.main()
