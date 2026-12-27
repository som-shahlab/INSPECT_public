import unittest

import torch

from .models_1d import RNNSequentialEncoder


class TestRNNSequentialEncoder(unittest.TestCase):
    @torch.no_grad()
    def test_batch_matches_separate_slice_sequences(self):
        studies = torch.arange(30, dtype=torch.float32).reshape(2, 5, 3) / 30
        for cell in ("LSTM", "GRU"):
            for bidirectional in (False, True):
                with self.subTest(cell=cell, bidirectional=bidirectional):
                    encoder = RNNSequentialEncoder(
                        feature_size=3,
                        rnn_type=cell,
                        hidden_size=4,
                        bidirectional=bidirectional,
                    ).eval()
                    expected = torch.cat(
                        [encoder.rnn(study)[0] for study in studies.split(1)]
                    )
                    torch.testing.assert_close(encoder(studies), expected)
