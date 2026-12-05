"""Independent E5 query/document towers trained with LambdaRank-style gradients."""
import argparse
import copy
import csv
import hashlib
import json
import math
from pathlib import Path
import random
import time

import numpy as np
import torch
from torch import nn
from torch.nn import functional as F
from transformers import AutoModel, AutoTokenizer

DEFAULT_MODEL = 'intfloat/multilingual-e5-small'
INPUTS = ['vkmarco-doctrain-queries.tsv', 'vkmarco-doceval-queries.tsv',
          'vkmarco-doctrain-qrels.tsv', 'objects.csv']


def write_json(path, value):
    path.parent.mkdir(parents=True, exist_ok=True)
    tmp = path.with_suffix(path.suffix + '.tmp')
    tmp.write_text(json.dumps(value, ensure_ascii=False, indent=2), encoding='utf-8')
    tmp.replace(path)


def load_data(data):
    def queries(name):
        result = {}
        with (data / name).open(encoding='utf-8') as f:
            for line in f:
                q, text = line.rstrip('\r\n').split('\t', 1)
                if int(q) in result:
                    raise ValueError(f'Duplicate query {q}')
                result[int(q)] = text
        return result
    train_q, test_q = queries(INPUTS[0]), queries(INPUTS[1])
    if train_q.keys() & test_q.keys():
        raise ValueError('Train/test QueryId overlap')
    groups, seen = {}, set()
    with (data / INPUTS[2]).open(encoding='utf-8') as f:
        for line in f:
            q, _, doc, label = line.split()
            q, label = int(q), int(label)
            if q not in train_q or label not in range(4) or (q, doc) in seen:
                raise ValueError('Invalid or duplicate qrels pair')
            seen.add((q, doc))
            groups.setdefault(q, []).append((doc, label))
    with (data / INPUTS[3]).open(encoding='utf-8', newline='') as f:
        objects = [(int(r['ObjectId']), int(r['QueryId']), r['DocumentId'])
                   for r in csv.DictReader(f)]
    if any(q not in test_q for _, q, _ in objects):
        raise ValueError('Unknown test query')
    if len({o for o, _, _ in objects}) != len(objects):
        raise ValueError('Duplicate ObjectId')
    if not groups or not objects:
        raise ValueError('Empty training or test data')
    return train_q | test_q, groups, objects


def data_fingerprint(data):
    # Portable across machines. Small files are hashed fully; the large corpus is sampled.
    result = {name: hashlib.sha256((data / name).read_bytes()).hexdigest() for name in INPUTS}
    corpus = data / 'vkmarco-docs.tsv'
    size = corpus.stat().st_size
    with corpus.open('rb') as f:
        head = f.read(1024 * 1024)
        f.seek(max(0, size - 1024 * 1024))
        tail = f.read()
    result['corpus'] = [size, hashlib.sha256(head + tail).hexdigest()]
    return result


def prepare_tokens(data, cache, tokenizer, queries, groups, objects, query_length, doc_length):
    cache.mkdir(parents=True, exist_ok=True)
    tokenizer.padding_side = 'right'
    tokenizer.truncation_side = 'right'
    tokenizer_spec = json.loads(tokenizer.backend_tokenizer.to_str())
    # Fast tokenizers mutate these transient fields during each encode call.
    tokenizer_spec.pop('padding', None)
    tokenizer_spec.pop('truncation', None)
    signature = {'format': 1, 'data': data_fingerprint(data),
                 'tokenizer': hashlib.sha256(json.dumps(tokenizer_spec, sort_keys=True).encode()).hexdigest(),
                 'query_length': query_length, 'doc_length': doc_length,
                 'padding_id': tokenizer.pad_token_id,
                 'text': 'query: raw_query; passage: title newline body; right truncation'}
    if tokenizer.pad_token_id is None:
        raise ValueError('Tokenizer requires a pad token')
    query_ids = sorted(queries)
    doc_ids = sorted({d for pairs in groups.values() for d, _ in pairs} |
                     {d for _, _, d in objects})
    qi, di = {q: i for i, q in enumerate(query_ids)}, {d: i for i, d in enumerate(doc_ids)}
    marker = cache / 'tokens.json'
    if marker.exists() and all((cache / f'{name}.npy').exists() for name in ['queries', 'documents']):
        if json.loads(marker.read_text(encoding='utf-8')) == signature:
            print('Reusing neural token cache', flush=True)
            return (np.load(cache / 'queries.npy', mmap_mode='r'),
                    np.load(cache / 'documents.npy', mmap_mode='r'), qi, di, signature)
    marker.unlink(missing_ok=True)
    tokenizer.padding_side = 'right'
    tokenizer.truncation_side = 'right'
    qarray = np.lib.format.open_memmap(cache / 'queries.npy', mode='w+', dtype='int32',
                                      shape=(len(query_ids), query_length))
    darray = np.lib.format.open_memmap(cache / 'documents.npy', mode='w+', dtype='int32',
                                      shape=(len(doc_ids), doc_length))
    def encode(texts, length):
        return np.asarray(tokenizer(texts, padding='max_length', truncation=True,
                                    max_length=length, return_attention_mask=False,
                                    return_token_type_ids=False)['input_ids'], dtype='int32')
    for start in range(0, len(query_ids), 64):
        qarray[start:start + 64] = encode(['query: ' + queries[q] for q in query_ids[start:start + 64]],
                                        query_length)
    remaining = set(doc_ids)
    batch_ids, batch_texts, batch_chars = [], [], 0
    def flush():
        if batch_ids:
            darray[batch_ids] = encode(batch_texts, doc_length)
            batch_ids.clear()
            batch_texts.clear()
    start_time = time.monotonic()
    with (data / 'vkmarco-docs.tsv').open(encoding='utf-8') as f:
        for count, line in enumerate(f, 1):
            doc, sep, rest = line.rstrip('\r\n').partition('\t')
            if not sep:
                raise ValueError(f'Malformed corpus row {count}')
            if doc in di:
                if doc not in remaining:
                    raise ValueError(f'Duplicate corpus document {doc}')
                fields = rest.split('\t', 2)
                if len(fields) != 3:
                    raise ValueError(f'Malformed document {doc}')
                _, title, body = fields
                text = 'passage: ' + title + '\n' + body
                batch_ids.append(di[doc])
                batch_texts.append(text)
                batch_chars += len(text)
                remaining.remove(doc)
                if len(batch_ids) >= 64 or batch_chars >= 2_000_000:
                    flush()
                    batch_chars = 0
            if count % 50_000 == 0:
                print(f'Tokenization: scanned {count:,}; selected {len(di) - len(remaining):,}'
                      f'/{len(di):,}; {time.monotonic() - start_time:.0f}s', flush=True)
    flush()
    if remaining:
        qarray._mmap.close()
        darray._mmap.close()
        raise ValueError(f'Missing documents: {len(remaining)}')
    qarray.flush()
    darray.flush()
    write_json(marker, signature)
    return qarray, darray, qi, di, signature


def delta_ndcg_weights(scores, labels, k=10):
    """Absolute NDCG@k change for swapping each pair in the current ranking."""
    with torch.no_grad():
        gains = torch.pow(2.0, labels.float()) - 1
        positions = torch.arange(len(scores), device=scores.device)
        discounts = torch.where(positions < k, 1 / torch.log2(positions.float() + 2), 0)
        order = torch.argsort(scores.detach(), descending=True, stable=True)
        by_document = torch.empty_like(discounts)
        by_document[order] = discounts
        idcg = (torch.sort(gains, descending=True).values * discounts).sum()
        delta = (gains[:, None] - gains[None, :]).abs() * (
            by_document[:, None] - by_document[None, :]).abs()
        return delta / idcg.clamp_min(1e-12)


def lambda_rank_loss(scores, labels, k=10):
    """Sum over label_i > label_j: |delta NDCG| * softplus(-(s_i - s_j)).

    Weights/ranks are detached. Its score gradients are the LambdaRank lambdas
    (sigma=1). Pairs outside top-k and equal-label pairs have zero contribution.
    """
    scores = scores.float()
    weights = delta_ndcg_weights(scores, labels, k)
    pairs = labels[:, None] > labels[None, :]
    differences = scores[:, None] - scores[None, :]
    return (weights[pairs] * F.softplus(-differences[pairs])).sum()


class TwoTower(nn.Module):
    def __init__(self, query_encoder, document_encoder, pad_id, scale=20.0):
        super().__init__()
        self.query_encoder = query_encoder
        self.document_encoder = document_encoder
        self.pad_id = pad_id
        self.scale = scale

    def encode(self, ids, query=False):
        mask = ids.ne(self.pad_id)
        width = max(1, int(mask.sum(dim=1).max().item()))
        ids, mask = ids[:, :width], mask[:, :width]
        encoder = self.query_encoder if query else self.document_encoder
        hidden = encoder(input_ids=ids, attention_mask=mask).last_hidden_state.float()
        pooled = (hidden * mask.unsqueeze(-1)).sum(dim=1) / mask.sum(dim=1, keepdim=True).clamp_min(1)
        return F.normalize(pooled, p=2, dim=1)

    def score_group(self, query_ids, doc_ids, chunk_size):
        query = self.encode(query_ids, query=True)
        documents = torch.cat([self.encode(chunk) for chunk in doc_ids.split(chunk_size)])
        return (documents @ query[0]) * self.scale


def query_split(groups, seed=42, fraction=0.2, split_file=None):
    unique = np.array(sorted(groups))
    if len(unique) < 2:
        raise ValueError('At least two training queries required')
    if split_file:
        validation = json.loads(split_file.read_text(encoding='utf-8'))['validation_query_ids']
        if len(set(validation)) != len(validation):
            raise ValueError('Duplicate validation query IDs')
    else:
        nval = min(len(unique) - 1, max(1, round(len(unique) * fraction)))
        validation = np.random.default_rng(seed).permutation(unique)[:nval].tolist()
    validation = set(validation)
    if not validation or not validation < set(unique.tolist()):
        raise ValueError('Validation must be a non-empty proper subset of training queries')
    return [int(q) for q in unique if q not in validation], sorted(validation)


def ndcg(labels, scores, exponential=True):
    labels = np.asarray(labels, dtype=float)
    gains = np.exp2(labels) - 1 if exponential else labels
    order = np.argsort(-np.asarray(scores), kind='stable')[:10]
    discount = 1 / np.log2(np.arange(len(order)) + 2)
    ideal = np.sort(gains)[::-1][:10] @ discount
    return float(gains[order] @ discount / ideal) if ideal else 0.0


def tensors(q, docs, tokens, device):
    qa, da, qi, di, _ = tokens
    query_ids = torch.as_tensor(np.array(qa[qi[q]:qi[q] + 1], dtype='int64'), device=device)
    doc_ids = torch.as_tensor(np.array(da[[di[d] for d in docs]], dtype='int64'), device=device)
    return query_ids, doc_ids


def autocast(args):
    return torch.autocast(device_type=args.device, dtype=torch.float16,
                          enabled=args.amp and args.device == 'cuda')


@torch.no_grad()
def evaluate(model, query_ids, groups, tokens, args):
    model.eval()
    exp_scores, linear_scores = [], []
    for count, q in enumerate(query_ids, 1):
        docs, labels = zip(*groups[q])
        query, documents = tensors(q, docs, tokens, args.device)
        with autocast(args):
            scores = model.score_group(query, documents, args.doc_batch_size).float().cpu().numpy()
        if not np.isfinite(scores).all():
            raise ValueError('Non-finite validation scores')
        exp_scores.append(ndcg(labels, scores))
        linear_scores.append(ndcg(labels, scores, False))
        if count % 200 == 0:
            print(f'Validation: {count}/{len(query_ids)} queries', flush=True)
    return {'ndcg@10_exp': float(np.mean(exp_scores)), 'ndcg@10_linear': float(np.mean(linear_scores))}


def save_checkpoint(model, tokenizer, directory, metadata):
    directory.mkdir(parents=True, exist_ok=True)
    (directory / 'training.json').unlink(missing_ok=True)
    model.query_encoder.save_pretrained(directory / 'query_encoder', safe_serialization=True)
    model.document_encoder.save_pretrained(directory / 'document_encoder', safe_serialization=True)
    tokenizer.save_pretrained(directory / 'tokenizer')
    write_json(directory / 'training.json', metadata)


def load_checkpoint(directory):
    metadata = json.loads((directory / 'training.json').read_text(encoding='utf-8'))
    tokenizer = AutoTokenizer.from_pretrained(directory / 'tokenizer', local_files_only=True)
    model = TwoTower(AutoModel.from_pretrained(directory / 'query_encoder', local_files_only=True),
                     AutoModel.from_pretrained(directory / 'document_encoder', local_files_only=True),
                     tokenizer.pad_token_id, metadata['scale'])
    return model, tokenizer, metadata


def log_experiment(path, args, metrics, epoch):
    path.parent.mkdir(parents=True, exist_ok=True)
    header = ['препроцессинг', 'модель', 'скор', 'время_с', 'комментарий_к_времени']
    if path.exists():
        with path.open(encoding='utf-8', newline='') as f:
            if next(csv.reader(f), None) != header:
                raise ValueError('Unexpected experiments CSV header')
    description = (f'Исходный текст; query:/passage:; title+body; '
                   f'query_max={args.query_length}; doc_max={args.doc_length}; '
                   f'валидация={args.output_dir / "history.json"}; эпоха={epoch}')
    exists = path.exists()
    with path.open('a', encoding='utf-8', newline='') as f:
        writer = csv.writer(f)
        if not exists:
            writer.writerow(header)
        method = 'LambdaRank@10' if epoch else 'pretrained (epoch 0)'
        timings = args.timings
        note = (f"Подготовка/загрузка кэша: {timings.get('preparation_s', 0):.3f} с; "
                f"обучение с валидацией и сохранением: {timings['training_validation_s']:.3f} с; "
                f"сабмит: {timings.get('submission_s', 0):.3f} с; "
                f"кэш токенов: {'переиспользован' if timings.get('cache_reused') else 'построен'}. "
                'Время всего эксперимента до записи отчёта; включает все выполненные эпохи и эпоху 0; '
                'переобучения на полном train нет')
        writer.writerow([description, f'TwoTower {args.encoder}; {method}', metrics['ndcg@10_exp'],
                         round(timings['total_s'], 3), note])


def train(args, tokenizer, groups, tokens):
    training_start = time.monotonic()
    random.seed(args.seed)
    np.random.seed(args.seed)
    torch.manual_seed(args.seed)
    if torch.cuda.is_available():
        torch.cuda.manual_seed_all(args.seed)
    train_ids, val_ids = query_split(groups, args.seed, args.val_fraction, args.split_file)
    args.output_dir.mkdir(parents=True, exist_ok=True)
    if (args.output_dir / 'best' / 'training.json').exists():
        raise ValueError('Output already contains a checkpoint; choose a new --output_dir')
    encoder = AutoModel.from_pretrained(args.encoder, revision=args.revision)
    model = TwoTower(encoder, copy.deepcopy(encoder), tokenizer.pad_token_id, args.scale).to(args.device)
    if not args.no_checkpointing:
        for tower in [model.query_encoder, model.document_encoder]:
            if hasattr(tower.config, 'use_cache'):
                tower.config.use_cache = False
            tower.gradient_checkpointing_enable(gradient_checkpointing_kwargs={'use_reentrant': False})
    optimizer = torch.optim.AdamW(model.parameters(), lr=args.learning_rate, weight_decay=0.01)
    scaler = torch.amp.GradScaler('cuda', enabled=args.amp and args.device == 'cuda')
    metadata = {'encoder': args.encoder, 'revision': getattr(encoder.config, '_commit_hash', args.revision),
                'scale': args.scale, 'seed': args.seed, 'query_length': args.query_length,
                'doc_length': args.doc_length, 'token_signature': tokens[-1],
                'validation_query_ids': val_ids, 'train_queries': len(train_ids),
                'loss': 'sum |delta NDCG@10| * softplus(-(s_i-s_j)); label_i>label_j',
                'parameters': {'learning_rate': args.learning_rate, 'epochs': args.epochs,
                               'accumulation_queries': args.accumulation_queries,
                               'doc_batch_size': args.doc_batch_size, 'amp': args.amp},
                'versions': {'torch': torch.__version__}}
    best = evaluate(model, val_ids, groups, tokens, args)
    best_epoch = 0
    history = [{'epoch': 0, 'metrics': best}]
    print(f'Pretrained baseline: {best}', flush=True)
    save_checkpoint(model, tokenizer, args.output_dir / 'best', dict(metadata, epoch=0, metrics=best))
    write_json(args.output_dir / 'history.json', dict(metadata, history=history))
    rng = np.random.default_rng(args.seed)
    for epoch in range(1, args.epochs + 1):
        model.train()
        order = rng.permutation(train_ids).tolist()
        total_loss = 0.0
        for start in range(0, len(order), args.accumulation_queries):
            batch = order[start:start + args.accumulation_queries]
            optimizer.zero_grad(set_to_none=True)
            for q in batch:
                docs, labels = zip(*groups[q])
                query, documents = tensors(q, docs, tokens, args.device)
                with autocast(args):
                    scores = model.score_group(query, documents, args.doc_batch_size)
                loss = lambda_rank_loss(scores, torch.tensor(labels, device=args.device))
                if not torch.isfinite(loss):
                    raise ValueError('Non-finite training loss; try without --amp')
                total_loss += float(loss.detach())
                scaler.scale(loss / len(batch)).backward()
            scaler.unscale_(optimizer)
            nn.utils.clip_grad_norm_(model.parameters(), 1.0, error_if_nonfinite=not args.amp)
            scaler.step(optimizer)
            scaler.update()
            if start == 0 or (start // args.accumulation_queries + 1) % 25 == 0:
                print(f'Epoch {epoch}: {min(start + len(batch), len(order))}/{len(order)} queries; '
                      f'loss={total_loss / (start + len(batch)):.5f}', flush=True)
        metrics = evaluate(model, val_ids, groups, tokens, args)
        history.append({'epoch': epoch, 'train_loss': total_loss / len(order), 'metrics': metrics})
        print(f'Epoch {epoch}: {metrics}', flush=True)
        if metrics['ndcg@10_exp'] > best['ndcg@10_exp']:
            best, best_epoch = metrics, epoch
            save_checkpoint(model, tokenizer, args.output_dir / 'best',
                            dict(metadata, epoch=epoch, metrics=metrics))
        write_json(args.output_dir / 'history.json', dict(metadata, history=history,
                                                        best_epoch=best_epoch, best_metrics=best))
        if epoch - best_epoch >= args.patience:
            break
    print(f'Best epoch: {best_epoch}; metrics: {best}', flush=True)
    return best, best_epoch, time.monotonic() - training_start


@torch.no_grad()
def predict(model, objects, tokens, args):
    model.to(args.device).eval()
    grouped = {}
    for i, (_, q, doc) in enumerate(objects):
        grouped.setdefault(q, []).append((i, doc))
    scores = np.empty(len(objects), dtype='float32')
    for count, (q, items) in enumerate(grouped.items(), 1):
        indices, docs = zip(*items)
        query, documents = tensors(q, docs, tokens, args.device)
        with autocast(args):
            values = model.score_group(query, documents, args.doc_batch_size).float().cpu().numpy()
        scores[list(indices)] = values
        if count % 200 == 0:
            print(f'Predict: {count}/{len(grouped)} queries', flush=True)
    if not np.isfinite(scores).all():
        raise ValueError('Non-finite test scores')
    args.submission_file.parent.mkdir(parents=True, exist_ok=True)
    tmp = args.submission_file.with_suffix('.csv.tmp')
    with tmp.open('w', encoding='utf-8', newline='') as f:
        writer = csv.writer(f)
        writer.writerow(['ObjectId', 'Score'])
        writer.writerows((row[0], float(score)) for row, score in zip(objects, scores))
    tmp.replace(args.submission_file)


def main():
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument('data_dir', type=Path)
    p.add_argument('--prepare', action='store_true')
    p.add_argument('--train', action='store_true')
    p.add_argument('--submission_file', type=Path)
    p.add_argument('--encoder', default=DEFAULT_MODEL)
    p.add_argument('--revision', default='main')
    p.add_argument('--cache_dir', type=Path)
    p.add_argument('--output_dir', type=Path, default=Path(__file__).parent / 'runs' / 'two_tower')
    p.add_argument('--experiments_file', type=Path, default=Path(__file__).parent / 'experiments.csv')
    p.add_argument('--split_file', type=Path, help='CatBoost validation JSON to reuse exact query IDs')
    p.add_argument('--query_length', type=int, default=64)
    p.add_argument('--doc_length', type=int, default=256)
    p.add_argument('--doc_batch_size', type=int, default=8)
    p.add_argument('--accumulation_queries', type=int, default=8)
    p.add_argument('--epochs', type=int, default=3)
    p.add_argument('--patience', type=int, default=2)
    p.add_argument('--learning_rate', type=float, default=1e-5)
    p.add_argument('--scale', type=float, default=20.0)
    p.add_argument('--seed', type=int, default=42)
    p.add_argument('--val_fraction', type=float, default=0.2)
    p.add_argument('--device', choices=['cpu', 'cuda'], default='cuda' if torch.cuda.is_available() else 'cpu')
    p.add_argument('--amp', action='store_true', help='CUDA fp16 mixed precision')
    p.add_argument('--no_checkpointing', action='store_true')
    args = p.parse_args()
    run_start = time.monotonic()
    args.timings = {}
    if not (args.prepare or args.train or args.submission_file):
        p.error('Specify --prepare, --train, and/or --submission_file')
    if any(getattr(args, name) < 1 for name in ['query_length', 'doc_length', 'doc_batch_size',
                                               'accumulation_queries', 'epochs', 'patience']):
        p.error('Lengths, batch sizes, epochs and patience must be positive')
    if not 0 < args.val_fraction < 1 or args.learning_rate <= 0 or args.scale <= 0:
        p.error('Invalid validation fraction, learning rate or scale')
    if args.device == 'cuda' and not torch.cuda.is_available():
        p.error('CUDA is unavailable in this PyTorch installation')
    if args.amp and args.device != 'cuda':
        p.error('--amp requires --device cuda')
    args.cache_dir = args.cache_dir or args.data_dir / 'two_tower_cache'
    queries, groups, objects = load_data(args.data_dir)
    if args.submission_file and not args.train:
        model, tokenizer, meta = load_checkpoint(args.output_dir / 'best')
        args.query_length, args.doc_length = meta['query_length'], meta['doc_length']
    else:
        tokenizer = AutoTokenizer.from_pretrained(args.encoder, revision=args.revision, use_fast=True)
    marker = args.cache_dir / 'tokens.json'
    previous_marker = marker.stat().st_mtime_ns if marker.exists() else None
    tokens = prepare_tokens(args.data_dir, args.cache_dir, tokenizer, queries, groups, objects,
                            args.query_length, args.doc_length)
    args.timings['preparation_s'] = time.monotonic() - run_start
    args.timings['cache_reused'] = previous_marker is not None and marker.stat().st_mtime_ns == previous_marker
    if args.train:
        best, best_epoch, training_seconds = train(args, tokenizer, groups, tokens)
        args.timings['training_validation_s'] = training_seconds
    if args.submission_file:
        submission_start = time.monotonic()
        if args.train:
            model, tokenizer, meta = load_checkpoint(args.output_dir / 'best')
        if meta['token_signature'] != tokens[-1]:
            raise ValueError('Checkpoint/token cache mismatch')
        predict(model, objects, tokens, args)
        args.timings['submission_s'] = time.monotonic() - submission_start
    args.timings['total_s'] = time.monotonic() - run_start
    write_json(args.output_dir / 'last_run_timing.json', args.timings)
    if args.train:
        log_experiment(args.experiments_file, args, best, best_epoch)
    print(f'Timing: {args.timings}', flush=True)


if __name__ == '__main__':
    main()
