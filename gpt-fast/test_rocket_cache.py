import unittest

import torch

from rocket import (
    LAST_PREFILL,
    PREFILL,
    RocketArgs,
    RocketAttention,
    RocketKVCache,
    default_device,
)


class TestRocketKVCache(unittest.TestCase):
    def test_last_query_can_attend_to_its_own_value(self):
        with torch.device(default_device):
            attention = RocketAttention(RocketArgs(token_budget=32), 1, 1)
            attention.setup_caches(1, 80, 16, 1, 4, 0, dtype=torch.float32)
            q = k = torch.zeros(1, 1, 64, 4)
            v = torch.zeros_like(q)
            v[:, :, -1] = 64
            mask = torch.ones(1, 1, 64, 64, dtype=torch.bool).tril()
            output = attention(q, k, v, mask, torch.arange(64), 0, LAST_PREFILL)
            # Uniform attention over 64 positions, only the last value is nonzero.
            torch.testing.assert_close(output[:, :, -1], torch.ones(1, 1, 4))

    def test_last_prompt_token_survives_prefill(self):
        for start in (0, 32):
            with self.subTest(final_chunk_start=start), torch.device(default_device):
                cache = RocketKVCache(
                    max_batch_size=1,
                    max_seq_length=80,
                    capacity_budget=56,
                    prompt_budget=40,
                    chunk_size=2,
                    n_heads=1,
                    head_dim=4,
                    config=RocketArgs(),
                    dtype=torch.float32,
                )
                positions = torch.arange(64)
                keys = positions.float().view(1, 1, 64, 1).expand(-1, -1, -1, 4)
                values = keys + 100
                queries = torch.zeros_like(keys)
                if start:
                    cache.update(
                        positions[:start],
                        queries[:, :, :start],
                        keys[:, :, :start],
                        values[:, :, :start],
                        PREFILL,
                    )
                _, full_k, full_v = cache.update(
                    positions[start:],
                    queries[:, :, start:],
                    keys[:, :, start:],
                    values[:, :, start:],
                    LAST_PREFILL,
                )
                torch.testing.assert_close(full_k, keys)
                torch.testing.assert_close(full_v, values)
                # The last 32 entries in the compressed prompt are the recent window.
                torch.testing.assert_close(cache.k_cache[:, :, 8:40], keys[:, :, -32:])
                torch.testing.assert_close(
                    cache.v_cache[:, :, 8:40], values[:, :, -32:]
                )


if __name__ == "__main__":
    unittest.main()
