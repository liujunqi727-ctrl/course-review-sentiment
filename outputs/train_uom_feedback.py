"""Local, provenance-tracked fine-tuning on the LREC 2022 feedback corpus."""
import argparse
import hashlib
import json
import random
import re
import shutil
import xml.etree.ElementTree as ET
from collections import Counter
from pathlib import Path

import numpy as np
import pandas as pd
import torch
from sklearn.model_selection import StratifiedGroupKFold
from sklearn.feature_extraction.text import TfidfVectorizer
from sklearn.neighbors import NearestNeighbors
from sklearn.utils.class_weight import compute_class_weight

import train_student_feedback as helper

LABELS = helper.ENGLISH_LABELS
RUN = 'uom_feedback_20261103'
PROJECT = Path(__file__).resolve().parents[1]
DESKTOP = Path(__file__).resolve().parents[1]
SEED = 20261103

def write_json(path, obj):
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_text(json.dumps(obj, ensure_ascii=False, indent=2), encoding='utf-8')

def key(text):
    return re.sub(r'[^\w]+', ' ', helper.clean_text(text).casefold()).strip()

def prepare(data_dir, history_project):
    if not (history_project/'work').exists():
        raise ValueError('Historical work directory missing; specify --history-project before preparing data')
    manifest = json.loads((data_dir / 'source_manifest.json').read_text(encoding='utf-8'))
    rows, missing = [], 0
    for record in manifest['files']:
        if not record['file'].endswith('.xmi'):
            continue
        raw = (Path(manifest['cache']) / record['file']).read_bytes()
        assert hashlib.sha256(raw).hexdigest() == record['sha256'], 'Source checksum mismatch'
        root = ET.fromstring(raw)
        sofas = {e.get('{http://www.omg.org/XMI}id'): e.get('sofaString', '').encode('utf-16-le')
                 for e in root if e.tag.endswith('}Sofa')}
        for node in root:
            if not node.tag.endswith('}Document_levelopinion'):
                continue
            label = node.get('Document_levelopinion', '').strip().lower()
            if label not in LABELS:
                missing += 1
                continue
            begin, end = int(node.get('begin')), int(node.get('end'))
            text = sofas[node.get('sofa')][2*begin:2*end].decode('utf-16-le')
            rows.append({'text': helper.clean_text(text), 'sentiment': label,
                         'source_file': record['file'], 'begin_utf16': begin, 'end_utf16': end})
    frame = pd.DataFrame(rows)
    frame['text_key'] = frame['text'].map(key)
    frame.to_csv(data_dir / 'extracted_all_labeled.csv', index=False, encoding='utf-8-sig')
    raw_count = len(frame)
    invalid = frame['text_key'].str.len().lt(8) | frame['text_key'].isin(
        ['no comments', 'no comment', 'not applicable', 'nothing to say'])
    invalid_count = int(invalid.sum())
    frame = frame[~invalid].copy()
    conflicts = set(frame.groupby('text_key')['sentiment'].nunique().loc[lambda s:s.gt(1)].index)
    conflict_rows = int(frame['text_key'].isin(conflicts).sum())
    frame[frame['text_key'].isin(conflicts)].to_csv(data_dir / 'excluded_conflicting_labels.csv',
                                                 index=False, encoding='utf-8-sig')
    frame = frame[~frame['text_key'].isin(conflicts)].copy()
    before = len(frame)
    frame = frame.drop_duplicates('text_key').reset_index(drop=True)
    duplicates = before - len(frame)
    candidate_keys = set(frame['text_key'])
    historical_matches, audits = set(), []
    historic_files = list((history_project/'work').rglob('*.csv')) + list((history_project/'work').rglob('*.tsv'))
    prior_local = DESKTOP / 'training_data_local_only'
    historic_files += [f for f in prior_local.rglob('*.csv') if data_dir not in f.parents]
    large_source = (Path(__file__).resolve().parents[1] / "work/cleaned_coursera_data.csv")
    if large_source.exists():
        historic_files.append(large_source)
    for path in sorted(set(historic_files)):
        sep = '\t' if path.suffix == '.tsv' else ','
        header = pd.read_csv(path, sep=sep, nrows=0).columns
        text_col = next((c for c in ['text', 'text_a', 'Review', 'reviews', 'review'] if c in header), None)
        if text_col is None:
            audits.append({'file':str(path), 'status':'no recognized text column', 'columns':list(header)})
            continue
        count, matched = 0, set()
        for chunk in pd.read_csv(path, sep=sep, usecols=[text_col], chunksize=25000):
            count += len(chunk)
            for value in chunk[text_col].dropna():
                k = key(value)
                if k in candidate_keys:
                    matched.add(k)
        historical_matches.update(matched)
        audits.append({'file':str(path), 'rows_scanned':count, 'matched_candidate_keys':len(matched)})
    frame[frame['text_key'].isin(historical_matches)].to_csv(data_dir / 'excluded_history_overlap.csv',
                                                         index=False, encoding='utf-8-sig')
    frame = frame[~frame['text_key'].isin(historical_matches)].reset_index(drop=True)
    if len(frame) < 50 or set(frame.sentiment) != set(LABELS):
        raise ValueError('Insufficient new labeled examples after overlap filtering')
    # Keep highly similar comments together across splits, without changing their labels.
    vectors = TfidfVectorizer(analyzer='char_wb', ngram_range=(3,5), min_df=2, max_features=60000).fit_transform(frame.text_key)
    neighbors = NearestNeighbors(metric='cosine', algorithm='brute').fit(vectors)
    distances, indexes = neighbors.radius_neighbors(vectors, radius=0.06)
    parent = list(range(len(frame)))
    def find(i):
        while parent[i] != i:
            parent[i] = parent[parent[i]]
            i = parent[i]
        return i
    for i, near in enumerate(indexes):
        for j in near:
            parent[find(i)] = find(int(j))
    frame['similarity_group'] = [find(i) for i in range(len(frame))]
    splitter = StratifiedGroupKFold(n_splits=7, shuffle=True, random_state=SEED)
    frame['fold'] = -1
    for fold, (_, positions) in enumerate(splitter.split(frame.text, frame.sentiment, frame.similarity_group)):
        frame.loc[positions, 'fold'] = fold
    splits = {'test':frame[frame.fold.eq(0)], 'validation':frame[frame.fold.eq(1)],
              'train':frame[~frame.fold.isin([0,1])]}
    hashes = {}
    for name, part in splits.items():
        if set(part.sentiment) != set(LABELS):
            raise ValueError(f'{name} lacks one of the three classes')
        path = data_dir / f'{name}.csv'
        part.to_csv(path, index=False, encoding='utf-8-sig')
        hashes[name] = helper.sha256(path)
    for a,b in [('train','test'),('train','validation'),('validation','test')]:
        assert not set(splits[a].text_key) & set(splits[b].text_key)
        assert not set(splits[a].similarity_group) & set(splits[b].similarity_group)
    frame.to_csv(data_dir/'new_feedback_clean.csv', index=False, encoding='utf-8-sig')
    report = {'source':manifest, 'unlabeled_or_unknown_annotations_excluded':missing,
              'labeled_annotations':raw_count, 'invalid_or_placeholder_rows_removed':invalid_count,
              'conflicting_label_rows_removed':conflict_rows, 'duplicate_rows_removed':duplicates,
              'historical_overlap_rows_removed':len(historical_matches), 'historical_audit':audits,
              'new_unique_rows':len(frame), 'class_counts':dict(Counter(frame.sentiment)),
              'split_method':'7 stratified similarity-group folds: 5 train, 1 validation, 1 test',
              'group_cosine_similarity_threshold':0.94, 'course_disjoint':False,
              'split_rows':{k:len(v) for k,v in splits.items()}, 'split_sha256':hashes,
              'split_class_counts':{k:dict(Counter(v.sentiment)) for k,v in splits.items()},
              'seed':SEED, 'cross_split_text_and_similarity_group_overlap':0,
              'limitations':['Original human document labels retained; neutral follows source annotation convention.',
                             'No course identifiers available; splits are not course-disjoint.',
                             'Historical overlap audit checks normalized text; semantic paraphrases may remain.']}
    write_json(data_dir/'preparation_report.json', report)
    print(json.dumps({k:report[k] for k in ['labeled_annotations','new_unique_rows','class_counts','split_rows',
                                          'historical_overlap_rows_removed','conflicting_label_rows_removed']},
                     ensure_ascii=False), flush=True)
    return report

def main(args):
    if args.prepare_only:
        prepare(args.data_dir, args.history_project)
        return
    prep = json.loads((args.data_dir/'preparation_report.json').read_text(encoding='utf-8'))
    parts = {}
    for name in ['train','validation','test']:
        f = args.data_dir/f'{name}.csv'
        assert helper.sha256(f) == prep['split_sha256'][name], 'Prepared split was changed'
        parts[name] = pd.read_csv(f)
    random.seed(SEED); np.random.seed(SEED); torch.manual_seed(SEED)
    torch.set_num_threads(8)
    if not torch.cuda.is_available():
        raise RuntimeError('This experiment requests CUDA; no CUDA GPU found')
    torch.cuda.manual_seed_all(SEED)
    device = torch.device('cuda')
    dtype = torch.bfloat16 if torch.cuda.is_bf16_supported() else torch.float32
    helper.MAX_LENGTH = 256
    helper.BATCH_SIZE = 16
    tokenizer = helper.AutoTokenizer.from_pretrained(args.base_model, local_files_only=True)
    model = helper.AutoModelForSequenceClassification.from_pretrained(args.base_model, local_files_only=True)
    assert model.config.id2label == {0:'负面',1:'中性',2:'正面'}, 'Unexpected source model label order'
    model.to(device)
    loaders = {k:helper.make_loader(v, tokenizer, shuffle=k=='train') for k,v in parts.items()}
    def evaluate(loader):
        return helper.evaluate(model, loader, device, dtype, True)
    baseline_val = evaluate(loaders['validation'])
    baseline_state = helper.clone_state(model)
    best_state = baseline_state
    best_score = baseline_val['macro_f1']; best_epoch = 0; stale = 0
    weights = torch.tensor(compute_class_weight(class_weight='balanced', classes=np.array(LABELS),
                            y=parts['train'].sentiment), device=device, dtype=torch.float32)
    optimizer = torch.optim.AdamW(model.parameters(), lr=args.learning_rate, weight_decay=0.01)
    history = []
    print(f'Device: {torch.cuda.get_device_name(0)}; precision={dtype}; rows={prep["split_rows"]}', flush=True)
    print(f'Baseline validation macro-F1={best_score:.4f}', flush=True)
    for epoch in range(1,args.epochs+1):
        model.train(); losses = []
        for ids,mask,targets in loaders['train']:
            ids,mask,targets = [t.to(device, non_blocking=True) for t in [ids,mask,targets]]
            optimizer.zero_grad(set_to_none=True)
            with torch.autocast('cuda', dtype=dtype, enabled=dtype==torch.bfloat16):
                logits = model(input_ids=ids, attention_mask=mask).logits
                loss = torch.nn.functional.cross_entropy(logits, targets, weight=weights)
            loss.backward(); torch.nn.utils.clip_grad_norm_(model.parameters(),1.0); optimizer.step()
            losses.append(loss.item())
        val = evaluate(loaders['validation'])
        history.append({'epoch':epoch,'train_loss':float(np.mean(losses)), 'validation_macro_f1':val['macro_f1']})
        print(json.dumps(history[-1]), flush=True)
        if val['macro_f1'] > best_score:
            best_score=val['macro_f1']; best_epoch=epoch; best_state=helper.clone_state(model); stale=0
        else:
            stale += 1
            if stale >= args.patience:
                print('Early stopping; retaining validation-best checkpoint', flush=True)
                break
    # Only inspect the test sets after validation-only checkpoint selection is finished.
    old_test = pd.read_csv(DESKTOP/'training_data_local_only/splits/student_feedback_test.csv')
    old_loader = helper.make_loader(old_test, tokenizer)
    model.load_state_dict(baseline_state)
    baseline_test = evaluate(loaders['test']); baseline_old = evaluate(old_loader)
    model.load_state_dict(best_state)
    final_val = evaluate(loaders['validation']); final_test = evaluate(loaders['test']); final_old = evaluate(old_loader)
    model_dir = DESKTOP/'outputs'/f'{RUN}_english_distilbert'
    model.save_pretrained(model_dir); tokenizer.save_pretrained(model_dir)
    public_source = {k:v for k,v in prep['source'].items() if k != 'files'}
    public_source['files'] = [{k:v for k,v in f.items() if k != 'examples'} for f in prep['source']['files']]
    result = {'run_date':'2026-11-03','source':public_source,'preparation_report':str(args.data_dir/'preparation_report.json'),
              'new_unique_rows':prep['new_unique_rows'],'split_rows':prep['split_rows'],
              'class_counts':prep['class_counts'],'base_model':str(args.base_model),
              'device':torch.cuda.get_device_name(0),'precision':str(dtype),'max_length':256,
              'config':{'epochs_requested':args.epochs,'epochs_completed':len(history),'learning_rate':args.learning_rate,
                        'batch_size':16,'class_weighted_loss':True,'seed':SEED,'patience':args.patience,
                        'optimizer_resumed':False,'selection':'validation macro-F1 only, includes baseline epoch 0'},
              'baseline_validation':baseline_val,'baseline_test':baseline_test,'epoch_history':history,
              'best_epoch':best_epoch,'validation':final_val,'test':final_test,
              'previous_student_feedback_test':{'rows':len(old_test),'baseline':baseline_old,'after':final_old},
              'model_dir':str(model_dir),'limitations':prep['limitations']}
    report_path = DESKTOP/'outputs'/f'{RUN}_training_results.json'
    write_json(report_path,result)
    source_report = PROJECT/'outputs'/report_path.name
    if source_report.resolve() != report_path.resolve():
        shutil.copy2(report_path, source_report)
    print(json.dumps({'best_epoch':best_epoch,'baseline_test':baseline_test,'test':final_test,
                      'old_test_before':baseline_old['macro_f1'],'old_test_after':final_old['macro_f1'],
                      'model_dir':str(model_dir),'report':str(report_path)},ensure_ascii=False), flush=True)

if __name__ == '__main__':
    p=argparse.ArgumentParser(description=__doc__)
    p.add_argument('--data-dir',type=Path,default=DESKTOP/'training_data_local_only'/RUN)
    p.add_argument('--base-model',type=Path,default=PROJECT/'outputs/student_feedback_english_distilbert')
    p.add_argument('--prepare-only',action='store_true')
    p.add_argument('--history-project',type=Path,default=PROJECT)
    p.add_argument('--epochs',type=int,default=6)
    p.add_argument('--patience',type=int,default=2)
    p.add_argument('--learning-rate',type=float,default=1e-5)
    a=p.parse_args()
    if a.epochs<1 or a.patience<1 or a.learning_rate<=0:p.error('Training settings must be positive')
    main(a)
