"""Fine-tune English DistilBERT using new Udemy text and rating-derived labels."""
import argparse
import json
import random
import re
import time
from collections import Counter
from pathlib import Path

import numpy as np
import pandas as pd
import torch
from sklearn.feature_extraction.text import TfidfVectorizer
from sklearn.model_selection import StratifiedGroupKFold
from sklearn.neighbors import NearestNeighbors
from sklearn.utils.class_weight import compute_class_weight

import train_student_feedback as helper
from train_uom_feedback import key, write_json

ROOT = Path(__file__).resolve().parents[1]
DESKTOP = Path(__file__).resolve().parents[1]
RUN = 'udemy_20261112'
DATA = DESKTOP / 'training_data_local_only' / RUN
SEED = 20261112
LABELS = helper.ENGLISH_LABELS


def prepare(args):
    raw_path = DATA/'raw_reviews.csv'
    manifest = json.loads((DATA/'source_manifest.json').read_text(encoding='utf-8'))
    assert helper.sha256(raw_path) == manifest['files'][0]['sha256']
    raw = pd.read_csv(raw_path)
    frame = raw.dropna(subset=['Comment','Rating','Course Name']).copy()
    frame['text'] = frame.Comment.map(helper.clean_text)
    frame['text_key'] = frame.text.map(key)
    frame['rating'] = pd.to_numeric(frame.Rating, errors='coerce')
    valid = frame.rating.between(0.5,5) & frame.text_key.str.len().ge(8)
    frame = frame[valid].copy()
    frame['sentiment'] = np.where(frame.rating.le(2),'negative',np.where(frame.rating.lt(4),'neutral','positive'))
    frame = frame.rename(columns={'Course Name':'course','Timestamp':'timestamp'})
    frame = frame[['text','sentiment','rating','course','timestamp','text_key']]
    conflicts = frame.groupby('text_key').sentiment.nunique()
    conflict_keys = set(conflicts[conflicts.gt(1)].index)
    conflict_rows = frame.text_key.isin(conflict_keys)
    frame[conflict_rows].to_csv(DATA/'excluded_label_conflicts.csv',index=False,encoding='utf-8-sig')
    conflict_count = int(conflict_rows.sum())
    frame = frame[~conflict_rows].copy()
    before = len(frame)
    frame = frame.drop_duplicates('text_key')
    duplicate_count = before-len(frame)
    candidates = set(frame.text_key)
    if not (args.history_project/'work').is_dir():
        raise ValueError('Specify --history-project pointing to the historical work directory parent')
    historical = list((args.history_project/'work').rglob('*.csv')) + list((args.history_project/'work').rglob('*.tsv'))
    historical += [p for p in (DESKTOP/'training_data_local_only').rglob('*.csv') if DATA not in p.parents]
    additional = (Path(__file__).resolve().parents[1] / "work/cleaned_coursera_data.csv")
    if additional.exists(): historical.append(additional)
    matched, audit = set(), []
    for path in sorted(set(historical)):
        sep = '\t' if path.suffix=='.tsv' else ','
        header = pd.read_csv(path,sep=sep,nrows=0).columns
        col = next((c for c in ['text','text_a','review','Review','reviews','Comment'] if c in header),None)
        if col is None: raise ValueError(f'Historical text column unknown: {path}')
        count, hits = 0,set()
        for chunk in pd.read_csv(path,sep=sep,usecols=[col],chunksize=25000):
            count += len(chunk)
            hits.update(k for k in chunk[col].dropna().map(key) if k in candidates)
        matched.update(hits)
        audit.append({'file':str(path),'rows_scanned':count,'matching_new_texts':len(hits)})
    frame[frame.text_key.isin(matched)].to_csv(DATA/'excluded_historical_overlap.csv',index=False,encoding='utf-8-sig')
    frame = frame[~frame.text_key.isin(matched)].reset_index(drop=True)
    print(f'History audit complete: {len(audit)} files; {len(matched)} overlaps removed; {len(frame)} new comments',flush=True)
    vectors = TfidfVectorizer(analyzer='char_wb',ngram_range=(3,5),min_df=2,max_features=60000).fit_transform(frame.text_key)
    nn = NearestNeighbors(metric='cosine',algorithm='brute').fit(vectors)
    parent = list(range(len(frame)))
    def find(i):
        while parent[i]!=i:
            parent[i]=parent[parent[i]]; i=parent[i]
        return i
    for start in range(0,len(frame),256):
        neighbors = nn.radius_neighbors(vectors[start:start+256],radius=.06,return_distance=False)
        for offset, near in enumerate(neighbors):
            for j in near:parent[find(start+offset)] = find(int(j))
    frame['similarity_group'] = [find(i) for i in range(len(frame))]
    splitter = StratifiedGroupKFold(n_splits=7,shuffle=True,random_state=SEED)
    frame['fold']=-1
    for fold,(_,idx) in enumerate(splitter.split(frame.text,frame.sentiment,frame.similarity_group)):
        frame.loc[idx,'fold']=fold
    parts={'train':frame[~frame.fold.isin([0,1])], 'validation':frame[frame.fold.eq(1)],'test':frame[frame.fold.eq(0)]}
    for name,part in parts.items():
        assert set(part.sentiment)==set(LABELS), f'{name} missing labels'
        part.to_csv(DATA/f'{name}.csv',index=False,encoding='utf-8-sig')
    for a,b in [('train','validation'),('train','test'),('validation','test')]:
        assert not set(parts[a].similarity_group)&set(parts[b].similarity_group)
        assert not set(parts[a].text_key)&set(parts[b].text_key)
    # Replay only fixed historical training partitions; never include their validation/test records.
    replay = pd.concat([pd.read_csv(DESKTOP/'training_data_local_only/uom_feedback_20261103/train.csv'),
                        pd.read_csv(DESKTOP/'training_data_local_only/splits/student_feedback_train.csv')],ignore_index=True)
    replay['text']=replay.text.map(helper.clean_text);replay['text_key']=replay.text.map(key)
    replay_conflicts = replay.groupby('text_key').sentiment.nunique().loc[lambda s:s.gt(1)].index
    replay=replay[~replay.text_key.isin(replay_conflicts)].drop_duplicates('text_key')
    assert not set(replay.text_key)&set(frame.text_key)
    historical_holdout_keys = set()
    for f in [DESKTOP/'training_data_local_only/uom_feedback_20261103/test.csv',
              DESKTOP/'training_data_local_only/uom_feedback_20261103/validation.csv',
              DESKTOP/'training_data_local_only/splits/student_feedback_test.csv',
              DESKTOP/'training_data_local_only/splits/student_feedback_validation.csv']:
        historical_holdout_keys.update(pd.read_csv(f).text.map(key))
    replay_holdout_overlap = int(replay.text_key.isin(historical_holdout_keys).sum())
    replay = replay[~replay.text_key.isin(historical_holdout_keys)].copy()
    assert not set(replay.text_key) & historical_holdout_keys
    replay=replay[['text','sentiment','text_key']].copy();replay['source']='historical_train_only'
    current=parts['train'][['text','sentiment','text_key']].copy();current['source']='udemy_new'
    train=pd.concat([current,replay],ignore_index=True)
    train.to_csv(DATA/'actual_training_data.csv',index=False,encoding='utf-8-sig')
    frame.to_csv(DATA/'new_feedback_clean.csv',index=False,encoding='utf-8-sig')
    report={'source':manifest,'raw_rows':len(raw),'raw_with_comment':int(raw.Comment.notna().sum()),
            'invalid_or_short_rows_excluded':int(len(raw)-raw.Comment.notna().sum())+int((~valid).sum()),
            'conflicting_rows_removed':conflict_count,'duplicate_rows_removed':duplicate_count,
            'historical_overlap_removed':len(matched),'historical_audit':audit,'new_unique_rows':len(frame),
            'class_counts':dict(Counter(frame.sentiment)),'courses':frame.course.nunique(),
            'date_range':[str(raw.Timestamp.min()),str(raw.Timestamp.max())],
            'label_mapping':'0.5-2 stars negative; 2.5-3.5 stars neutral; 4-5 stars positive',
            'split_rows':{k:len(v) for k,v in parts.items()},'class_counts_by_split':{k:dict(Counter(v.sentiment)) for k,v in parts.items()},
            'replay_rows':len(replay),'replay_holdout_overlap_excluded':replay_holdout_overlap,
            'actual_train_rows':len(train),'split_seed':SEED,
            'split_method':'7 stratified folds grouped by char ngram cosine similarity >=0.94; test fold0, validation fold1',
            'split_sha256':{n:helper.sha256(DATA/f'{n}.csv') for n in ['train','validation','test','actual_training_data']},
            'limitations':['Labels derive from ratings, not manual sentiment annotation.',
                           'Similarity-group split is not course-disjoint; only 8 courses.',
                           'Exact normalized historical duplicate audit does not exclude all paraphrases.',
                           'English model used; source does not supply verified language tags.',
                           'Public repository does not document collection method or dataset license.']}
    write_json(DATA/'preparation_report.json',report)
    print(json.dumps({k:report[k] for k in ['new_unique_rows','class_counts','split_rows','replay_rows','actual_train_rows']},ensure_ascii=False),flush=True)


def train(args):
    output=DESKTOP/'outputs'/f'{args.output_run}_english_distilbert'
    report_name=f'{args.output_run}_training_results.json'
    if output.exists() or (DESKTOP/'outputs'/report_name).exists():
        raise FileExistsError(f'Output already exists; choose a new --output-run: {args.output_run}')
    prep=json.loads((DATA/'preparation_report.json').read_text(encoding='utf-8'))
    for n,h in prep['split_sha256'].items():assert helper.sha256(DATA/f'{n}.csv')==h
    random.seed(SEED);np.random.seed(SEED);torch.manual_seed(SEED);torch.set_num_threads(8)
    if not torch.cuda.is_available():raise RuntimeError('CUDA GPU required for this experiment')
    torch.cuda.manual_seed_all(SEED);device=torch.device('cuda');dtype=torch.bfloat16
    if not torch.cuda.is_bf16_supported():raise RuntimeError('GPU does not support requested bfloat16')
    helper.MAX_LENGTH=256;helper.BATCH_SIZE=16
    tokenizer=helper.AutoTokenizer.from_pretrained(args.base_model,local_files_only=True)
    model=helper.AutoModelForSequenceClassification.from_pretrained(args.base_model,local_files_only=True).to(device)
    assert model.config.id2label=={0:'负面',1:'中性',2:'正面'}
    frames={n:pd.read_csv(DATA/f'{n}.csv') for n in ['actual_training_data','validation','test']}
    loaders={n:helper.make_loader(f,tokenizer,shuffle=n=='actual_training_data') for n,f in frames.items()}
    old_paths={'uom':DESKTOP/'training_data_local_only/uom_feedback_20261103/test.csv',
               'student_feedback':DESKTOP/'training_data_local_only/splits/student_feedback_test.csv'}
    old_loaders={k:helper.make_loader(pd.read_csv(p),tokenizer) for k,p in old_paths.items()}
    def evaluate(loader):return helper.evaluate(model,loader,device,dtype,True)
    baseline_val=evaluate(loaders['validation']);baseline_state=helper.clone_state(model)
    best_state=baseline_state;best_score=baseline_val['macro_f1'];best_epoch=0;stale=0;history=[]
    weights=torch.tensor(compute_class_weight(class_weight='balanced',classes=np.array(LABELS),
                         y=frames['actual_training_data'].sentiment),device=device,dtype=torch.float32)
    optimizer=torch.optim.AdamW(model.parameters(),lr=args.learning_rate,weight_decay=.01)
    print(f'Device: {torch.cuda.get_device_name(0)}, bfloat16; baseline validation F1={best_score:.4f}',flush=True)
    for epoch in range(1,args.epochs+1):
        model.train();losses=[];started=time.monotonic()
        for step,(ids,mask,targets) in enumerate(loaders['actual_training_data'],1):
            ids,mask,targets=[t.to(device,non_blocking=True) for t in [ids,mask,targets]]
            optimizer.zero_grad(set_to_none=True)
            with torch.autocast('cuda',dtype=dtype):
                logits=model(input_ids=ids,attention_mask=mask).logits
                loss=torch.nn.functional.cross_entropy(logits,targets,weight=weights)
            loss.backward();torch.nn.utils.clip_grad_norm_(model.parameters(),1);optimizer.step();losses.append(loss.item())
            if step%100==0:
                print(f'Epoch {epoch}: step {step}/{len(loaders["actual_training_data"])}, mean loss={np.mean(losses):.4f}',flush=True)
        result=evaluate(loaders['validation'])
        history.append({'epoch':epoch,'mean_train_loss':float(np.mean(losses)),'validation_macro_f1':result['macro_f1'],
                        'elapsed_seconds':round(time.monotonic()-started,2)})
        print(json.dumps(history[-1]),flush=True)
        if result['macro_f1']>best_score:
            best_score=result['macro_f1'];best_epoch=epoch;best_state=helper.clone_state(model);stale=0
        else:
            stale+=1
            if stale>=args.patience:print('Early stopping.',flush=True);break
    # Selection is complete before the first inspection of any test metrics.
    model.load_state_dict(baseline_state)
    baseline_test=evaluate(loaders['test']);baseline_old={k:evaluate(v) for k,v in old_loaders.items()}
    model.load_state_dict(best_state)
    selected_val=evaluate(loaders['validation'])
    final_test=evaluate(loaders['test']);final_old={k:evaluate(v) for k,v in old_loaders.items()}
    model.save_pretrained(output);tokenizer.save_pretrained(output)
    results={'run_date':args.run_date,'output_run':args.output_run,'dataset_run':RUN,
             'split_sha256':prep['split_sha256'],'source':prep['source'],'preparation_report':str(DATA/'preparation_report.json'),
             'new_unique_rows':prep['new_unique_rows'],'split_rows':prep['split_rows'],'replay_rows':prep['replay_rows'],
             'actual_train_rows':prep['actual_train_rows'],'base_model':str(args.base_model),
             'base_weights_sha256':helper.sha256(args.base_model/'model.safetensors'),
             'device':torch.cuda.get_device_name(0),'precision':'bfloat16','max_length':256,
             'training_config':{'epochs_requested':args.epochs,'epochs_completed':len(history),'patience':args.patience,
                                'batch_size':16,'learning_rate':args.learning_rate,'seed':SEED,'weighted_loss':True,
                                'optimizer_resumed':False,'selection':'New validation macro-F1 only; baseline epoch0 included'},
             'baseline_validation':baseline_val,'selected_validation':selected_val,'epoch_history':history,'best_epoch':best_epoch,
             'baseline_test':baseline_test,'test':final_test,
             'historical_tests':{k:{'baseline':baseline_old[k],'after':final_old[k]} for k in baseline_old},
             'model_dir':str(output),'limitations':prep['limitations']+[
                 'Existing holdouts are reused for regression comparison, not a new independent evaluation.',
                 'Continuation loads model weights with a fresh optimizer; optimizer state is not resumed.']}
    write_json(DESKTOP/'outputs'/report_name,results)
    if ROOT!=DESKTOP:write_json(ROOT/'outputs'/report_name,results)
    print(json.dumps({'best_epoch':best_epoch,'baseline_test_F1':baseline_test['macro_f1'],
                      'test_accuracy':final_test['accuracy'],'test_macro_f1':final_test['macro_f1'],
                      'retention':{k:{'before':baseline_old[k]['macro_f1'],'after':final_old[k]['macro_f1']} for k in baseline_old},
                      'model_dir':str(output)},ensure_ascii=False),flush=True)


if __name__=='__main__':
    parser=argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--prepare-only',action='store_true')
    parser.add_argument('--history-project',type=Path,default=ROOT)
    parser.add_argument('--base-model',type=Path,default=DESKTOP/'outputs/uom_feedback_20261103_english_distilbert')
    parser.add_argument('--epochs',type=int,default=5)
    parser.add_argument('--patience',type=int,default=2)
    parser.add_argument('--learning-rate',type=float,default=5e-6)
    parser.add_argument('--output-run',default=RUN,help='Unique output name; existing results are never overwritten')
    parser.add_argument('--run-date',default='2026-11-12',help='Experiment date, YYYY-MM-DD')
    args=parser.parse_args()
    if args.epochs<1 or args.patience<1 or args.learning_rate<=0:parser.error('Training parameters must be positive')
    if not re.fullmatch(r'[A-Za-z0-9][A-Za-z0-9_-]*',args.output_run):parser.error('Invalid output run name')
    from datetime import date
    try:date.fromisoformat(args.run_date)
    except ValueError:parser.error('Invalid run date')
    prepare(args) if args.prepare_only else train(args)
