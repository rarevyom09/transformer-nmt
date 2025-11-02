import os
import sys
import argparse
import torch
# Ensure project root on sys.path when running from scripts/
sys.path.append(os.path.dirname(os.path.dirname(os.path.abspath(__file__))))

from tokenizers import Tokenizer
from step_11_transformer_nmt_model.transformer_nmt import TransformerNMT
from step_10_masking_utils.masking import create_look_ahead_mask, create_padding_mask


def greedy_decode(model, src_tensor, src_tokenizer, tgt_tokenizer, max_len=64, device='cpu', pad_token_id=0):
    model.eval()
    src_tensor = src_tensor.to(device)
    with torch.no_grad():
        # Encode
        src_key_padding_mask = create_padding_mask(src_tensor, pad_token_id=pad_token_id).to(device)
        # Start token for target
        sos_id = tgt_tokenizer.token_to_id('[SOS]')
        eos_id = tgt_tokenizer.token_to_id('[EOS]')

        tgt_ids = torch.tensor([[sos_id]], dtype=torch.long, device=device)

        for i in range(max_len - 1):
            # look-ahead mask
            tgt_mask = create_look_ahead_mask(tgt_ids.size(1), device=device)
            logits = model(src_tensor, tgt_ids)
            # take last token logits
            next_token_logits = logits[:, -1, :]
            next_token = torch.argmax(next_token_logits, dim=-1).unsqueeze(1)  # [batch=1,1]
            tgt_ids = torch.cat([tgt_ids, next_token], dim=1)
            if next_token.item() == eos_id:
                break

        # decode
        out_ids = tgt_ids.squeeze(0).cpu().tolist()
        # remove sos and tokens after eos
        # trim leading sos
        if out_ids and out_ids[0] == sos_id:
            out_ids = out_ids[1:]
        if eos_id in out_ids:
            out_ids = out_ids[:out_ids.index(eos_id)]

        # decode tokens to string
        try:
            decoded = tgt_tokenizer.decode(out_ids)
        except Exception:
            # Fallback: join pieces by space if decode not available
            decoded = ' '.join([tgt_tokenizer.id_to_token(i) for i in out_ids if i is not None])
        return decoded


if __name__ == '__main__':
    parser = argparse.ArgumentParser()
    parser.add_argument('--checkpoint', type=str, default=None)
    parser.add_argument('--max_length', type=int, default=64)
    parser.add_argument('--pad_token_id', type=int, default=0)
    parser.add_argument('--no_cuda', action='store_true')
    args = parser.parse_args()

    device = torch.device('cuda' if torch.cuda.is_available() and not args.no_cuda else 'cpu')

    en_tokenizer = Tokenizer.from_file('data/en_tokenizer.json')
    de_tokenizer = Tokenizer.from_file('data/de_tokenizer.json')

    src_vocab_size = en_tokenizer.get_vocab_size()
    tgt_vocab_size = de_tokenizer.get_vocab_size()

    model = TransformerNMT(num_layers=2, src_vocab_size=src_vocab_size, tgt_vocab_size=tgt_vocab_size, embedding_dim=512, num_heads=8, ff_dim=2048, max_length=args.max_length, pad_token_id=args.pad_token_id)
    model = model.to(device)

    if args.checkpoint:
        ckpt = torch.load(args.checkpoint, map_location=device)
        model.load_state_dict(ckpt['model_state'])
        print(f"Loaded checkpoint: {args.checkpoint}")

    print("Enter English text (blank line to quit):")
    while True:
        src_line = input('> ').strip()
        if not src_line:
            break
        src_ids = en_tokenizer.encode(src_line).ids
        sos_id = en_tokenizer.token_to_id('[SOS]')
        eos_id = en_tokenizer.token_to_id('[EOS]')
        pad_id = args.pad_token_id
        ids = [sos_id] + src_ids[:args.max_length-2] + [eos_id]
        if len(ids) < args.max_length:
            ids = ids + [pad_id] * (args.max_length - len(ids))
        src_tensor = torch.tensor([ids], dtype=torch.long)
        translation = greedy_decode(model, src_tensor, en_tokenizer, de_tokenizer, max_len=args.max_length, device=device, pad_token_id=args.pad_token_id)
        print("Translation:", translation)
