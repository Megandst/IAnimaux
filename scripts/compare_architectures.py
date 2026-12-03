"""Vérifie les trois expériences et produit le tableau complémentaire de validation."""
import json
from pathlib import Path
import sys
ROOT=Path(__file__).resolve().parents[1]
sys.path.insert(0,str(ROOT))
import pandas as pd
from sklearn.metrics import accuracy_score,f1_score
from ianimaux.comparison_models import ARCHITECTURES
from scripts.freeze_evaluation import digest,verify_freeze


def main():
    frozen=verify_freeze()
    base=ROOT/'results/comparisons/architectures_2026_12_02'
    rows=[];reference=None;image_ids=None
    shared=['epochs','batch_size','feature_extraction_batch_size','learning_rate','optimizer','loss','seed','device','cpu_threads',
            'weights','train_views','validation_views','feedback_examples','train_images','validation_images','partition_sha256','selection','test_used']
    for name in ARCHITECTURES:
        folder=base/name
        settings=json.loads((folder/'config.json').read_text())
        summary=json.loads((folder/'summary.json').read_text())
        identity={key:settings[key] for key in shared}
        if reference is None:reference=identity
        if reference!=identity:raise ValueError('Protocoles différents')
        predictions=pd.read_csv(folder/'validation_predictions.csv')
        expected=pd.read_csv(ROOT/'results/splits/validation.csv')
        if predictions.image_id.tolist()!=expected.image_id.tolist() or predictions.target.tolist()!=expected.target.tolist():
            raise ValueError('Couverture ou étiquettes invalides')
        metrics=summary['validation_metrics']
        if abs(accuracy_score(predictions.target,predictions.prediction)-metrics['accuracy'])>1e-8:raise ValueError('Exactitude incohérente')
        if abs(f1_score(predictions.target,predictions.prediction,average='macro')-metrics['f1_macro'])>1e-8:raise ValueError('F1 incohérent')
        if digest(ROOT/summary['checkpoint'])!=summary['checkpoint_sha256']:raise ValueError('Checkpoint modifié')
        rows.append({'architecture':name,'validation_accuracy':metrics['accuracy'],'validation_f1_macro':metrics['f1_macro'],
                     'validation_loss':metrics['loss'],'best_epoch':summary['best_epoch'],
                     'training_and_validation_seconds':summary['training_and_validation_seconds'],
                     'checkpoint_mib':summary['checkpoint_bytes']/1024**2,'parameters':summary['parameters'],
                     'trainable_parameters':summary['trainable_parameters']})
    table=pd.DataFrame(rows);table.to_csv(base/'comparison.csv',index=False)
    report={'protocol':reference,'experiments':rows,'test_used':False,'active_checkpoint_sha256':frozen['checkpoint_sha256'],
        'chronology':'Additional comparison performed on 2026-12-02, after original deployment and test consultation.',
        'limits':['Same feature-cache protocol for these three runs, different from historical deployed MobileNet training.',
                  'One seed and short head training; no claim of optimal hyperparameters or statistical superiority.',
                  'Training times exclude initial weights download and include frozen feature extraction and head training.',
                  'Architectures have different classifier blocks and numbers of trainable parameters.',
                  'No final test predictions for additional models; no automatic promotion.'],
        'evidence_sha256':{str(p.relative_to(base)):digest(p) for name in ARCHITECTURES for p in (base/name).iterdir() if p.is_file()}}
    (base/'comparison.json').write_text(json.dumps(report,ensure_ascii=False,indent=2)+'\n')
    import os
    os.environ.setdefault('MPLCONFIGDIR',str(ROOT/'.cache/matplotlib'))
    import matplotlib
    matplotlib.use('Agg')
    import matplotlib.pyplot as plt
    names=['MobileNetV3 Small','ResNet18','ShuffleNetV2']
    fig,axes=plt.subplots(1,3,figsize=(13,4))
    for ax,column,title in zip(axes,['validation_f1_macro','training_and_validation_seconds','checkpoint_mib'],['F1 macro de validation (%)','Apprentissage + validation (s)','Checkpoint (Mio)']):
        values=table[column]*(100 if column=='validation_f1_macro' else 1)
        ax.bar(names,values,color=['#8D76C8','#7AB9A5','#E6AC7D'])
        ax.set_title(title);ax.tick_params(axis='x',rotation=15)
        if column=='validation_f1_macro':ax.set_ylim(0,100)
        for i,value in enumerate(values):ax.text(i,value-2 if column=='validation_f1_macro' else value,f'{value:.2f}',ha='center',va='top' if column=='validation_f1_macro' else 'bottom',fontsize=9)
        ax.margins(y=.15)
    fig.suptitle('Comparaison complémentaire — protocole commun, validation uniquement')
    fig.tight_layout();fig.savefig(base/'comparaison_architectures.png',dpi=160);plt.close(fig)
    print(table.to_string(index=False))

if __name__=='__main__':main()
