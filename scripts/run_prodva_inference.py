#!/usr/bin/env python3
"""Run ProDVa (NeurIPS 2025 Spotlight) on the 20-ACC benchmark.

Writes one FASTA with 20 generated sequences (one per ACC) plus a JSON log.
ESMFold step is in a separate script (run_prodva_esmfold.py) since ProDVa env
uses transformers==4.51.3 which conflicts with ESMFold's pinned deps.
"""

import os
os.environ.setdefault('PYTORCH_CUDA_ALLOC_CONF', 'expandable_segments:True,max_split_size_mb:256')
import sys
import json
import time
import argparse
from pathlib import Path


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument('--test_set_texts',
        default='/home/ubuntu/cqr_files/protein_design/COT_enzyme_design/metrics/test_set_texts.json')
    ap.add_argument('--out_dir',
        default='/home/ubuntu/cqr_files/protein_design/COT_enzyme_design/experiments/path_a_v3/sanity_prodva_clean')
    ap.add_argument('--fasta_path',
        default='/home/ubuntu/cqr_files/protein_design/COT_enzyme_design/experiments/path_a_v3/sanity_prodva_clean/proteins_prodva.fasta')
    ap.add_argument('--log_path',
        default='/home/ubuntu/cqr_files/protein_design/COT_enzyme_design/metrics/prodva_inference_log.json')
    ap.add_argument('--model_dir', default='/home/ubuntu/prodva_weights/ProDVa-Molinst-SwissProtCLAP')
    ap.add_argument('--dataset_snapshot',
        default='/home/ubuntu/.cache/huggingface/hub/datasets--nwliu--Molinst-SwissProtCLAP/snapshots/674dbb858f77d5b7ec10dad4a17a1e81e6839000')
    ap.add_argument('--embedding_model', default='NeuML/pubmedbert-base-embeddings')
    ap.add_argument('--device', default='cuda:0')
    ap.add_argument('--dtype', default='bfloat16', choices=['float32', 'bfloat16', 'float16'])
    ap.add_argument('--phrase_batch_size', type=int, default=64)
    ap.add_argument('--seed', type=int, default=42)
    ap.add_argument('--max_new_tokens', type=int, default=384)
    ap.add_argument('--min_new_tokens', type=int, default=30)
    ap.add_argument('--temperature', type=float, default=0.7)
    ap.add_argument('--top_k', type=int, default=950)
    ap.add_argument('--doc_top_k', type=int, default=16)
    ap.add_argument('--n_seeds', type=int, default=5, help='Number of seeds to try per ACC; keep longest valid sequence')
    args = ap.parse_args()

    out_dir = Path(args.out_dir)
    out_dir.mkdir(parents=True, exist_ok=True)
    Path(args.log_path).parent.mkdir(parents=True, exist_ok=True)

    # ====== Load test set ======
    with open(args.test_set_texts) as f:
        ts = json.load(f)
    texts = ts['texts']
    accs = list(texts.keys())
    print(f'Loaded {len(accs)} ACCs from {args.test_set_texts}')

    # ====== Load ProDVa ======
    import torch
    torch.manual_seed(args.seed)
    dtype = {'float32': torch.float32, 'bfloat16': torch.bfloat16, 'float16': torch.float16}[args.dtype]

    print(f'Loading ProDVa from {args.model_dir} in {args.dtype} on {args.device}...')
    t0 = time.time()
    sys.path.insert(0, '/home/ubuntu/ProDVa/src')
    from dvagen.models.modeling_dva import DVAModel, DVALogitsProcessor
    from dvagen.models.phrase import Document
    from dvagen.models.sampler import ProteinFragmentSampler
    from dvagen.models.tokenization_dva import DVATokenizer
    from dvagen.infer.retriever import FAISSRetriever
    from transformers import LogitsProcessorList

    model = DVAModel.from_pretrained(
        args.model_dir,
        torch_dtype=dtype,
        phrase_encoder_batch_size=args.phrase_batch_size,
    )
    # Strategy: put phrase_encoder on CPU (774M params) to save 1.5GB GPU
    # Other submodules (language_model, text_encoder, sv_*) go to GPU
    if args.device.startswith('cuda'):
        # Move phrase encoder + its proj to CPU
        model.phrase_encoder = model.phrase_encoder.to('cpu')
        if hasattr(model, 'phrase_encoder_proj'):
            model.phrase_encoder_proj = model.phrase_encoder_proj.to('cpu')
        # Move rest to GPU
        model.text_encoder = model.text_encoder.to(args.device)
        if hasattr(model, 'text_encoder_proj'):
            model.text_encoder_proj = model.text_encoder_proj.to(args.device)
        model.language_model = model.language_model.to(args.device)
        # sv_input/output_embeddings are nn.Parameters; use .data to move
        model.sv_input_embeddings.data = model.sv_input_embeddings.data.to(args.device)
        model.sv_output_embeddings.data = model.sv_output_embeddings.data.to(args.device)
        if hasattr(model, 'description_proj'):
            model.description_proj = model.description_proj.to(args.device)
    else:
        model = model.to(args.device)
    model.eval()
    primary = args.device if args.device.startswith('cuda') else (
        'cuda:0' if args.device == 'auto' and torch.cuda.is_available() else 'cpu')
    if primary.startswith('cuda'):
        for i in range(torch.cuda.device_count()):
            print(f'  GPU {i} mem alloc: {torch.cuda.memory_allocated(i)/1e9:.2f}GB')
    print(f'  loaded in {time.time()-t0:.1f}s')

    # Phrase sampler
    phrase_sampler = ProteinFragmentSampler(
        mapping_file=f'{args.dataset_snapshot}/phrases.json',
        format_sequence=False,
    )

    # Tokenizer
    tokenizer = DVATokenizer(
        text_encoder_name_or_path=f'{args.model_dir}/text_tokenizer',
        model_name_or_path=f'{args.model_dir}/lm_tokenizer',
        phrase_encoder_name_or_path=f'{args.model_dir}/phrase_tokenizer',
        static_vocab=model.config.language_model_config.vocab_size,
        sampler=phrase_sampler,
    )
    tokenizer.lm_tokenizer.padding_side = 'left'

    # Retriever — put the embedding model AND faiss index on CPU to leave GPU for the LM
    print('Loading FAISS retriever with NeuML/pubmedbert-base-embeddings (CPU embed)...')
    t0 = time.time()
    # Build a CPU-only retriever directly (bypass FAISSRetriever's CUDA logic)
    from langchain_huggingface import HuggingFaceEmbeddings
    from langchain_community.vectorstores import FAISS as LC_FAISS
    embedding_model = HuggingFaceEmbeddings(
        model_name=args.embedding_model,
        model_kwargs={'device': 'cpu'},
        encode_kwargs={'normalize_embeddings': True},
    )
    vector_store = LC_FAISS.load_local(
        f'{args.dataset_snapshot}/index',
        embedding_model,
        allow_dangerous_deserialization=True,
    )
    from dvagen.models.phrase import Document as _Doc

    class _CPURetriever:
        def __init__(self, vs):
            self.vs = vs
        def retrieve_documents(self, query, top_k):
            res = self.vs.similarity_search(query, k=top_k)
            return [_Doc(content=d.page_content, id=d.metadata.get('id')) for d in res]

    retriever = _CPURetriever(vector_store)
    print(f'  retriever ready in {time.time()-t0:.1f}s')

    # Sequence mappings (instruction -> sequence)
    seq_map_file = f'{args.dataset_snapshot}/training.json'
    print(f'Loading sequence mapping from {seq_map_file}...')
    with open(seq_map_file) as f:
        seq_data = json.load(f)
    sequence_mappings = {item['instruction']: item['sequence'] for item in seq_data}
    print(f'  loaded {len(sequence_mappings)} mappings')

    # ====== Inference loop ======
    log = {}
    fasta_lines = []
    n_succ = 0
    t_start = time.time()
    # Pick the device of the embedding inputs — use model's main device (first param)
    primary_device = next(model.parameters()).device
    print(f'  primary input device: {primary_device}')

    for i, acc in enumerate(accs):
        t_acc = time.time()
        try:
            text = texts[acc]['text']
            print(f'[{i+1}/{len(accs)}] {acc}: {text[:80]}...')

            # Retrieve supporting documents
            documents = retriever.retrieve_documents(text, args.doc_top_k)
            supporting_seqs = [Document(content=sequence_mappings[d.content], id=d.id)
                               for d in documents if d.content in sequence_mappings]

            # Sample phrases from each retrieved sequence
            phrase_candidates = []
            for d in supporting_seqs:
                phrase_candidates.extend(phrase_sampler.sample(d))

            # Encode phrases
            phrase_inputs = tokenizer.batch_encode([phrase_candidates], phrases_mask=True)
            text_prefix = tokenizer.text_tokenizer([text], return_tensors='pt',
                padding=True, truncation=True, max_length=512)
            seq_prefix = tokenizer.lm_tokenizer(
                [tokenizer.lm_tokenizer.eos_token + '\n'],
                return_tensors='pt', padding=True, truncation=True, max_length=512)

            text_ids = text_prefix['input_ids'].to(primary_device)
            text_attn = text_prefix['attention_mask'].to(primary_device)
            input_ids = seq_prefix['input_ids'].to(primary_device)
            attn_mask = seq_prefix['attention_mask'].to(primary_device)

            phrase_ids_cpu = phrase_attn_cpu = None
            if len(phrase_inputs['phrase_ids']):
                # Phrase encoder lives on CPU — keep phrase inputs on CPU
                phrase_ids_cpu = phrase_inputs['phrase_ids']
                phrase_attn_cpu = phrase_inputs['phrase_attention_mask']
            mask_phrase_ids = phrase_inputs['mask_ids']

            with torch.no_grad():
                text_embeds = model.get_text_embeddings(text_ids, text_attn)
                # Phrase encoding on CPU, then move to GPU
                if phrase_ids_cpu is not None:
                    phrase_emb_list = []
                    for j in range(0, len(phrase_ids_cpu), args.phrase_batch_size):
                        chunk_ids = phrase_ids_cpu[j:j+args.phrase_batch_size]
                        chunk_attn = phrase_attn_cpu[j:j+args.phrase_batch_size]
                        out = model.phrase_encoder(input_ids=chunk_ids, attention_mask=chunk_attn).last_hidden_state
                        if hasattr(model, 'phrase_encoder_proj') and model.config.use_phrase_encoder_proj:
                            out = model.phrase_encoder_proj(out)
                        end = torch.sum(chunk_attn, dim=1)
                        out = out[range(len(out)), end - 1]
                        phrase_emb_list.append(out.to(primary_device))
                    dv_emb = torch.cat(phrase_emb_list, dim=0)
                    dva_input_embeddings = torch.cat([model.sv_input_embeddings, dv_emb], dim=0)
                    dva_output_embeddings = torch.cat([model.sv_output_embeddings, dv_emb], dim=0)
                    dva_embeds = (dva_input_embeddings, dva_output_embeddings)
                else:
                    dva_embeds = (model.sv_input_embeddings, model.sv_output_embeddings)

                if phrase_ids_cpu is not None:
                    phrase_ids_list = phrase_ids_cpu.tolist()
                else:
                    phrase_ids_list = None

                # Try multiple seeds, keep the longest valid candidate
                CANON = set('ACDEFGHIKLMNPQRSTVWY')
                best_cleaned = ''
                best_raw = ''
                for seed_off in range(args.n_seeds):
                    torch.manual_seed(args.seed + seed_off + i * 1000)
                    outputs = model.generate(
                        input_ids=input_ids,
                        attention_mask=attn_mask,
                        text_embeds=text_embeds,
                        text_attention_mask=text_attn,
                        dva_embeds=dva_embeds,
                        use_cache=False,
                        logits_processor=LogitsProcessorList([DVALogitsProcessor(mask_phrase_ids)]),
                        do_sample=True,
                        max_new_tokens=args.max_new_tokens,
                        min_new_tokens=args.min_new_tokens,
                        temperature=args.temperature,
                        top_k=args.top_k,
                        eos_token_id=tokenizer.lm_tokenizer.eos_token_id,
                        pad_token_id=tokenizer.lm_tokenizer.pad_token_id,
                        return_dict_in_generate=True,
                    )
                    decoded = tokenizer.decode(outputs.sequences[0].tolist(), phrase_ids_list, return_ids=False)
                    seq_text = decoded['decoded_sentence']
                    cleaned = ''.join(c for c in seq_text.replace('\n', '').strip() if c.isalpha()).upper()
                    cleaned = ''.join(c for c in cleaned if c in CANON)
                    # Truncate to 500 to keep ESMFold tractable
                    cleaned = cleaned[:500]
                    if len(cleaned) > len(best_cleaned):
                        best_cleaned = cleaned
                        best_raw = seq_text

            cleaned = best_cleaned
            seq_text = best_raw
            print(f'  generated len={len(cleaned)} (best of {args.n_seeds}) in {time.time()-t_acc:.1f}s')

            log[acc] = {
                'text_input': text,
                'generated_seq_raw': seq_text,
                'generated_seq': cleaned,
                'seq_len': len(cleaned),
                'pdb_path': None,  # filled by ESMFold script
                'plddt_mean': None,
            }
            if len(cleaned) >= 10:
                fasta_lines.append(f'>{acc}\n{cleaned}\n')
                n_succ += 1
        except Exception as e:
            print(f'  FAIL: {e}')
            log[acc] = {
                'text_input': texts[acc]['text'],
                'generated_seq': '',
                'seq_len': 0,
                'pdb_path': None,
                'plddt_mean': None,
                'error': str(e),
            }
        if (i + 1) % 5 == 0:
            elapsed = time.time() - t_start
            print(f'== progress: {i+1}/{len(accs)} done; elapsed={elapsed:.0f}s; succ={n_succ}')
        # Cleanup
        try:
            del text_embeds, dva_embeds, outputs
            del dva_input_embeddings, dva_output_embeddings, dv_emb
        except Exception:
            pass
        if torch.cuda.is_available():
            torch.cuda.empty_cache()

    # Save
    with open(args.fasta_path, 'w') as f:
        f.writelines(fasta_lines)
    with open(args.log_path, 'w') as f:
        json.dump(log, f, indent=2)
    print(f'\nSaved fasta to {args.fasta_path}')
    print(f'Saved log  to {args.log_path}')
    print(f'Total successful: {n_succ}/{len(accs)} in {time.time()-t_start:.0f}s')


if __name__ == '__main__':
    main()
