import os
import unittest

import torch

from model import SASRec


def compute_sce_bucket_sizes(n_valid, sce_alpha=2.0, sce_beta=1.0):
    n_buckets = max(1, int((n_valid / sce_beta) ** 0.5 * sce_alpha))
    bucket_size_x = max(1, min(int((n_valid * sce_beta) ** 0.5 * sce_alpha), n_valid))
    return n_buckets, bucket_size_x


def make_sce_config(**overrides):
    config = {
        'maxlen': 20,
        'hidden_units': 32,
        'dropout_rate': 0.0,
        'num_blocks': 1,
        'num_heads': 1,
        'manual_seed': 42,
        'fwd_type': 'sce',
        'bucket_size_y': 16,
        'mix_x': False,
    }
    config.update(overrides)
    return config


def make_padded_batch(batch_size, seq_len, item_num, n_valid_per_seq, device='cpu'):
    pad_token = item_num
    log_seqs = torch.full((batch_size, seq_len), pad_token, dtype=torch.long, device=device)
    pos_seqs = torch.full((batch_size, seq_len), pad_token, dtype=torch.long, device=device)
    for b in range(batch_size):
        n = min(n_valid_per_seq, seq_len)
        log_seqs[b, -n:] = torch.randint(1, item_num - 1, (n,), device=device)
        pos_seqs[b, -n:] = torch.randint(1, item_num - 1, (n,), device=device)
    return log_seqs, pos_seqs


class TestSCEForward(unittest.TestCase):
    def setUp(self):
        torch.manual_seed(42)
        self.item_num = 200
        self.device = 'cpu'

    def _run_forward_backward(self, config, batch_size=4, n_valid_per_seq=10):
        model = SASRec(self.item_num, config).to(self.device)
        log_seqs, pos_seqs = make_padded_batch(
            batch_size, config['maxlen'], self.item_num, n_valid_per_seq, self.device
        )
        loss = model(log_seqs, pos_seqs, None)
        self.assertEqual(loss.ndim, 0)
        self.assertTrue(torch.isfinite(loss).item())
        loss.backward()
        return loss

    def test_sce_forward_backward_mix_x_false(self):
        self._run_forward_backward(make_sce_config(mix_x=False))

    def test_sce_forward_backward_mix_x_true(self):
        self._run_forward_backward(make_sce_config(mix_x=True))

    def test_sce_tiny_batch(self):
        config = make_sce_config(bucket_size_y=4)
        self._run_forward_backward(config, batch_size=1, n_valid_per_seq=2)

    def test_custom_sce_alpha(self):
        config = make_sce_config(sce_alpha=4.0, sce_beta=1.0)
        model = SASRec(self.item_num, config)
        self.assertEqual(model.sce_alpha, 4.0)
        self._run_forward_backward(config)

    def test_sce_defaults_alpha_beta(self):
        config = make_sce_config()
        model = SASRec(self.item_num, config)
        self.assertEqual(model.sce_alpha, 2.0)
        self.assertEqual(model.sce_beta, 1.0)

    def test_sce_default_bucket_size_y(self):
        config = make_sce_config()
        del config['bucket_size_y']
        model = SASRec(self.item_num, config)
        self.assertEqual(model.bucket_size_y, 256)

    def test_bucket_size_formula(self):
        cases = [
            (10000, 2.0, 1.0, 200, 200),
            (4, 2.0, 1.0, 4, 4),
            (2, 2.0, 1.0, 2, 2),
            (10000, 4.0, 1.0, 400, 400),
            (10000, 2.0, 4.0, 100, 400),
        ]
        for n_valid, alpha, beta, expected_n_buckets, expected_bucket_size_x in cases:
            n_buckets, bucket_size_x = compute_sce_bucket_sizes(n_valid, alpha, beta)
            self.assertEqual(n_buckets, expected_n_buckets)
            self.assertEqual(bucket_size_x, expected_bucket_size_x)

    def test_sce_config_loads(self):
        config_path = os.path.join(
            os.path.dirname(__file__),
            '..',
            'configs',
            'temporal',
            'gowalla',
            'sce_max_ndcg.yaml',
        )
        with open(config_path) as f:
            content = f.read()
        self.assertNotIn('n_buckets:', content)
        self.assertNotIn('bucket_size_x:', content)
        self.assertIn('bucket_size_y:', content)
        self.assertIn('mix_x:', content)

        base_config = make_sce_config(
            maxlen=200,
            hidden_units=64,
            dropout_rate=0.3,
            num_blocks=2,
            bucket_size_y=256,
            mix_x=False,
        )
        model = SASRec(500, base_config)
        self.assertEqual(model.sce_alpha, 2.0)
        self.assertEqual(model.sce_beta, 1.0)


if __name__ == '__main__':
    unittest.main()
