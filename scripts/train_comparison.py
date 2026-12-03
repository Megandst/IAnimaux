"""Comparaison complémentaire sur caractéristiques gelées, sans ouverture du test."""
import argparse
from datetime import datetime, timezone
from importlib.metadata import version
import json
import os
from pathlib import Path
import random
import sys
from time import perf_counter

ROOT=Path(__file__).resolve().parents[1]
sys.path.insert(0,str(ROOT))
os.environ.setdefault('MPLCONFIGDIR',str(ROOT/'.cache/matplotlib'))
import matplotlib
matplotlib.use('Agg')
import matplotlib.pyplot as plt
import pandas as pd
from sklearn.metrics import classification_report,confusion_matrix,f1_score
import torch
from torch import nn
from torch.utils.data import DataLoader,TensorDataset
from config import DATASET_ROOT,SPLITS_DIR,MODEL_PATH
from ianimaux.comparison_models import ARCHITECTURES,build_comparison_model,load_comparison_checkpoint
from ianimaux.datasets import PetImageDataset,image_transform
from scripts.freeze_evaluation import digest,verify_freeze


def extract_features(model,dataset,mirror):
    dataset.transform=image_transform(False)
    xs,ys=[],[]
    start=perf_counter()
    with torch.inference_mode():
        for i,(images,targets) in enumerate(DataLoader(dataset,batch_size=32,shuffle=False,num_workers=0)):
            xs.append(model.encode(images));ys.append(targets)
            if mirror:
                xs.append(model.encode(images.flip(-1)));ys.append(targets)
            if (i+1)%10==0:print(f'  Extraction : {min((i+1)*32,len(dataset))}/{len(dataset)}',flush=True)
    return TensorDataset(torch.cat(xs).clone(),torch.cat(ys).clone()),perf_counter()-start


def score_head(head,loader):
    head.eval();probs=[];targets=[];loss=0.
    with torch.inference_mode():
        for x,y in loader:
            logits=head(x);loss+=nn.functional.cross_entropy(logits,y,reduction='sum').item()
            probs.append(logits.softmax(1));targets.append(y)
    probs=torch.cat(probs);targets=torch.cat(targets);pred=probs.argmax(1)
    return {'loss':loss/len(targets),'accuracy':float(pred.eq(targets).double().mean()),
            'f1_macro':float(f1_score(targets,pred,labels=[0,1],average='macro',zero_division=0))},probs,targets


def main(architecture=None):
    parser=argparse.ArgumentParser(description=__doc__)
    if architecture is None: parser.add_argument('--architecture',choices=ARCHITECTURES,required=True)
    parser.add_argument('--epochs',type=int,default=10)
    args=parser.parse_args()
    architecture=architecture or args.architecture
    if args.epochs<1:parser.error('Époques positives requises')
    out=ROOT/'results/comparisons/architectures_2026_12_02'/architecture
    checkpoint_path=ROOT/'models'/f'comparison_{architecture}'/'best_model.pt'
    if out.exists() or checkpoint_path.parent.exists():parser.error('Expérience existante : aucun écrasement autorisé')
    frozen=verify_freeze();active_hash=digest(MODEL_PATH)
    random.seed(42);torch.manual_seed(42);torch.set_num_threads(4);torch.use_deterministic_algorithms(True)
    torch.hub.set_dir(str(ROOT/'.cache/torch'))
    print(f'Chargement des poids ImageNet : {architecture}',flush=True)
    model=build_comparison_model(architecture,True).eval()
    datasets={name:PetImageDataset(SPLITS_DIR/f'{name}.csv',DATASET_ROOT) for name in ['train','validation']}
    for name,dataset in datasets.items():
        if dataset.split != name: raise ValueError('Partition incorrecte')
    settings={'architecture':architecture,'created_at_utc':datetime.now(timezone.utc).isoformat(),
        'chronology':'additional experiment after initial deployment and final test consultation',
        'epochs':args.epochs,'batch_size':64,'feature_extraction_batch_size':32,'learning_rate':0.001,
        'optimizer':'Adam','loss':'CrossEntropyLoss','seed':42,'device':'cpu','cpu_threads':4,
        'weights':'IMAGENET1K_V1','frozen_features_and_batchnorm':True,
        'train_views':'deterministic center crop 224 + horizontal mirror',
        'validation_views':'deterministic center crop 224',
        'feedback_examples':0,'train_images':len(datasets['train']),'validation_images':len(datasets['validation']),
        'partition_sha256':{name:digest(SPLITS_DIR/f'{name}.csv') for name in datasets},
        'selection':'minimum validation loss','test_used':False,'active_model_sha256':active_hash,
        'torch_version':str(torch.__version__),'torchvision_version':version('torchvision'),
        'training_script_sha256':digest(Path(__file__)),'model_module_sha256':digest(ROOT/'ianimaux/comparison_models.py')}
    out.mkdir(parents=True);checkpoint_path.parent.mkdir(parents=True)
    (out/'config.json').write_text(json.dumps(settings,ensure_ascii=False,indent=2)+'\n')
    start=perf_counter();cache={};times={}
    for name,dataset in datasets.items():
        print(f'{architecture} — extraction {name}',flush=True)
        cache[name],times[name]=extract_features(model,dataset,name=='train')
    train=DataLoader(cache['train'],batch_size=64,shuffle=True,generator=torch.Generator().manual_seed(42))
    validation=DataLoader(cache['validation'],batch_size=128,shuffle=False)
    optimizer=torch.optim.Adam(model.classifier.parameters(),lr=.001)
    history=[];best_loss=float('inf');head_start=perf_counter()
    for epoch in range(1,args.epochs+1):
        model.train();loss_sum=0.;seen=0;correct=0
        for x,y in train:
            optimizer.zero_grad(set_to_none=True);logits=model.classifier(x);loss=nn.functional.cross_entropy(logits,y)
            loss.backward();optimizer.step();loss_sum+=loss.item()*len(y);seen+=len(y);correct+=int(logits.argmax(1).eq(y).sum())
        metrics,probs,targets=score_head(model.classifier,validation)
        history.append({'epoch':epoch,'train_loss':loss_sum/seen,'train_accuracy':correct/seen,**{f'validation_{k}':v for k,v in metrics.items()}})
        pd.DataFrame(history).to_csv(out/'history.csv',index=False)
        if metrics['loss']<best_loss:
            best_loss=metrics['loss'];best_epoch=epoch;best_metrics=metrics;best_probs=probs;best_targets=targets
            torch.save({'task':'additional_binary_comparison','architecture':architecture,'class_names':['Chat','Chien'],
                'model_state_dict':model.state_dict(),'epoch':epoch,'settings':settings},checkpoint_path)
        print(f'{architecture} époque {epoch} : perte={metrics["loss"]:.5f}, exactitude={metrics["accuracy"]:.2%}, F1={metrics["f1_macro"]:.2%}',flush=True)
    head_seconds=perf_counter()-head_start
    elapsed=perf_counter()-start
    restored,_=load_comparison_checkpoint(checkpoint_path)
    sample=torch.stack([datasets['validation'][i][0] for i in range(2)])
    with torch.inference_mode(): actual=restored(sample).softmax(1)
    if not torch.allclose(actual,best_probs[:2],atol=1e-5,rtol=1e-4):raise ValueError('Échec vérification rechargement')
    frame=pd.DataFrame({'image_id':datasets['validation'].frame.image_id,'target':best_targets.tolist(),
        'prediction':best_probs.argmax(1).tolist(),'p_chat':best_probs[:,0].tolist(),'p_chien':best_probs[:,1].tolist()})
    frame.to_csv(out/'validation_predictions.csv',index=False)
    summary={'architecture':architecture,'best_epoch':best_epoch,'validation_metrics':best_metrics,
        'training_and_validation_seconds':elapsed,'feature_extraction_seconds':times,'head_training_seconds':head_seconds,
        'checkpoint_bytes':checkpoint_path.stat().st_size,'checkpoint_sha256':digest(checkpoint_path),
        'parameters':sum(p.numel() for p in model.parameters()),'trainable_parameters':sum(p.numel() for p in model.parameters() if p.requires_grad),
        'confusion_matrix':confusion_matrix(frame.target,frame.prediction,labels=[0,1]).tolist(),
        'classification_report':classification_report(frame.target,frame.prediction,labels=[0,1],target_names=['Chat','Chien'],output_dict=True,zero_division=0),
        'checkpoint_reload_verified':True,'cached_training_views':len(cache['train']),'test_used':False,
        'checkpoint':str(checkpoint_path.relative_to(ROOT)),'completed_at_utc':datetime.now(timezone.utc).isoformat()}
    verify_freeze()
    if digest(MODEL_PATH)!=active_hash:raise ValueError('Modèle actif modifié')
    (out/'summary.json').write_text(json.dumps(summary,ensure_ascii=False,indent=2)+'\n')
    fig,axes=plt.subplots(1,2,figsize=(10,4));h=pd.DataFrame(history)
    for name,label in [('train','Entraînement'),('validation','Validation')]:
        axes[0].plot(h.epoch,h[f'{name}_loss'],label=label);axes[1].plot(h.epoch,h[f'{name}_accuracy'],label=label)
    axes[0].set(xlabel='Époque',ylabel='Perte');axes[1].set(xlabel='Époque',ylabel='Exactitude',ylim=(0,1))
    for ax in axes: ax.legend()
    fig.suptitle(architecture);fig.tight_layout();fig.savefig(out/'courbes.png',dpi=150);plt.close(fig)
    print(json.dumps(summary,ensure_ascii=False,indent=2),flush=True)

if __name__=='__main__':main()
