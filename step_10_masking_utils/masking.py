# 10_masking_utils/masking.py
import torch

def create_padding_mask(seq, pad_token_id=0):
    """
    Create a key_padding_mask compatible with PyTorch MultiheadAttention.

    Args:
        seq: [batch_size, seq_length] token IDs
        pad_token_id: integer pad token id

    Returns:
        mask: [batch_size, seq_length] (bool) True where token == pad_token_id
    """
    return (seq == pad_token_id)


def create_look_ahead_mask(size, device=None, dtype=torch.float32):
    """
    Create a look-ahead (causal) attention mask for decoder self-attention.

    Returns a float tensor of shape [size, size] where masked positions contain -inf
    and unmasked positions contain 0. This is suitable to pass as attn_mask to
    nn.MultiheadAttention.
    """
    if device is None:
        device = torch.device('cpu')
    # upper triangular matrix with ones above diagonal
    mask = torch.triu(torch.ones((size, size), device=device, dtype=dtype), diagonal=1)
    # convert to -inf for masked positions, 0.0 for others
    mask = mask.masked_fill(mask == 1, float('-inf'))
    mask = mask.masked_fill(mask == 0, 0.0)
    return mask

if __name__ == "__main__":
    batch_size = 2
    seq_length = 5

    # Example padded sequence
    sample = torch.tensor([[5, 7, 2, 0, 0], [3, 8, 0, 0, 0]])
    pad_mask = create_padding_mask(sample, pad_token_id=0)
    print("Input:", sample)
    print("Padding mask:\n", pad_mask)

    lookahead_mask = create_look_ahead_mask(seq_length)
    print("Look ahead mask:\n", lookahead_mask)
