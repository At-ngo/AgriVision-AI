"""Export reproducible experiment evidence from trusted local model/data files.

No training, network calls or checkpoint mutations. Outputs are separate runs so
SS-CFNet training history is never attributed to the Hybrid ensemble.
"""
import argparse
from collections import Counter
import csv
from datetime import datetime, timezone
import hashlib
import json
from pathlib import Path

import numpy as np
from PIL import Image
from sklearn.metrics import accuracy_score, classification_report, confusion_matrix, f1_score
import tifffile
import torch
import yaml

from src.inference import HybridPredictor
from src.modules.spectral import as_chw, chemometric_features
from src.modules.splits import load_physical_split

ROOT = Path(__file__).resolve().parent


def sha(path):
    return hashlib.sha256(Path(path).read_bytes()).hexdigest()


def write_json(path, value):
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_text(json.dumps(value, indent=2, ensure_ascii=False, allow_nan=False) + '\n', encoding='utf-8')


def write_csv(path, rows):
    with path.open('w', newline='', encoding='utf-8') as handle:
        writer = csv.DictWriter(handle, fieldnames=list(rows[0]))
        writer.writeheader()
        writer.writerows(rows)


def metrics(y, probabilities):
    prediction = np.asarray(probabilities).argmax(axis=1)
    return {'samples': len(y), 'correct': int((prediction == y).sum()),
            'accuracy': float(accuracy_score(y, prediction)),
            'macro_f1': float(f1_score(y, prediction, average='macro', zero_division=0))}


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--data-dir', type=Path, default=ROOT / 'Data/seed42_val20')
    parser.add_argument('--output-dir', type=Path, default=ROOT / 'outputs/verified_project')
    parser.add_argument('--device', default='cuda' if torch.cuda.is_available() else 'cpu')
    args = parser.parse_args()
    data, output = args.data_dir.resolve(), args.output_dir.resolve()
    manifest = data / 'split_manifest.csv'
    train_files, validation_files, mapping = load_physical_split(data / 'train/RGB', data / 'validation/RGB', manifest)
    model_path = ROOT / 'checkpoints/hybrid_ensemble_v6.joblib'
    engine = HybridPredictor(model_path, ROOT, args.device)
    if engine.dl is None:
        raise RuntimeError('The full Hybrid checkpoint pair is required for this export')
    checkpoint_path = ROOT / 'checkpoints/multimodal_resnet18_imgsize224_batch16_epoch100_lr0.0003.pth'
    checkpoint = torch.load(checkpoint_path, map_location='cpu', weights_only=False)
    classes = engine.classes
    assert mapping == {name: i for i, name in enumerate(classes)}
    output.mkdir(parents=True, exist_ok=True)

    dataset = {'source': 'Data/seed42_val20', 'manifest_sha256': sha(manifest), 'splits': [],
               'hs_126_channels': 0, 'shapes': {'RGB': Counter(), 'MS': Counter(), 'HS': Counter()}, 'zero_hs': {}}
    for split, filenames in (('train', train_files), ('validation', validation_files),
                             ('val', sorted(p.name for p in (data / 'val/RGB').glob('*.png')))):
        zeros = []
        counts = Counter(name.split('_')[0] for name in filenames) if split != 'val' else {}
        for filename in filenames:
            stem = Path(filename).stem
            with Image.open(data / split / 'RGB' / filename) as image:
                dataset['shapes']['RGB'][f'{image.width} × {image.height} × 3'] += 1
            for modality, channels in (('MS', 5), ('HS', 125)):
                raw = tifffile.imread(data / split / modality / (stem + '.tif'))
                dataset['shapes'][modality][' × '.join(map(str, raw.shape))] += 1
                if modality == 'HS' and (raw.shape[0] == 126 or raw.shape[-1] == 126):
                    dataset['hs_126_channels'] += 1
                array = as_chw(raw, channels)
                if modality == 'HS' and not array.any():
                    zeros.append(filename)
        dataset['splits'].append({'split': split, 'samples': len(filenames), 'has_labels': split != 'val',
                                  'class_counts': dict(counts)})
        dataset['zero_hs'][split] = zeros
    dataset['shapes'] = {name: dict(counts) for name, counts in dataset['shapes'].items()}

    probabilities = {key: [] for key in ('sscfnet_checkpoint', 'sscfnet_tta', 'svm_nonzero', 'lr_nonzero', 'hybrid_v6_validation')}
    y, valid_flags = [], []
    for i, filename in enumerate(validation_files, 1):
        stem = Path(filename).stem
        with Image.open(data / 'validation/RGB' / filename) as image:
            rgb = np.asarray(image.convert('RGB'))
        ms = as_chw(tifffile.imread(data / 'validation/MS' / (stem + '.tif')), 5)
        hs = as_chw(tifffile.imread(data / 'validation/HS' / (stem + '.tif')), 125)
        from src.modules.spectral import normalize_spectral
        with torch.inference_mode():
            raw = torch.softmax(engine.dl.model(
                torch.from_numpy(normalize_spectral(hs)).unsqueeze(0).to(args.device),
                torch.from_numpy(normalize_spectral(ms)).unsqueeze(0).to(args.device),
                engine.dl._rgb_tensor(rgb)), dim=1).cpu().numpy()[0]
        p_dl = engine.dl.predict_proba(rgb, ms, hs)
        features, valid = chemometric_features(hs, ms, rgb.astype(np.float32) / 255)
        p_svm = engine.svm.predict_proba(features[None])[0] if valid else None
        p_lr = engine.lr.predict_proba(features[None])[0] if valid else None
        weights = engine.weights
        hybrid = (weights['dl'] * p_dl + weights['svm'] * p_svm + weights['lr'] * p_lr) if valid else p_dl
        hybrid = hybrid / hybrid.sum()
        for key, probability in (('sscfnet_checkpoint', raw), ('sscfnet_tta', p_dl),
                                 ('svm_nonzero', p_svm), ('lr_nonzero', p_lr), ('hybrid_v6_validation', hybrid)):
            probabilities[key].append(probability)
        y.append(mapping[filename.split('_')[0]])
        valid_flags.append(valid)
        if i % 30 == 0:
            print(f'Evaluated {i}/{len(validation_files)}', flush=True)
    y, valid_flags = np.array(y), np.array(valid_flags)
    labels = {'sscfnet_checkpoint': 'SS-CFNet · checkpoint, không TTA', 'sscfnet_tta': 'SS-CFNet · TTA 3 lượt',
              'svm_nonzero': 'SVM-RBF · HS khác 0', 'lr_nonzero': 'Logistic Regression · HS khác 0',
              'hybrid_v6_validation': 'Hybrid v6 · kiểm định đầy đủ'}
    comparison = []
    for key, values in probabilities.items():
        mask = valid_flags if key in ('svm_nonzero', 'lr_nonzero') else np.ones(len(y), dtype=bool)
        p = np.array([value for value, include in zip(values, mask) if include])
        actual, names = y[mask], np.array(validation_files)[mask]
        result = metrics(actual, p)
        common = np.array([value for value, include in zip(values, valid_flags) if include])
        result.update({'id': key, 'label': labels[key], 'common_nonzero_hs': metrics(y[valid_flags], common)})
        comparison.append(result)
        directory = output / key
        directory.mkdir(exist_ok=True)
        prediction = p.argmax(axis=1)
        report = classification_report(actual, prediction, labels=[0, 1, 2], target_names=classes,
                                       output_dict=True, zero_division=0)
        write_json(directory / 'final_val_classification_report.json', report)
        cm = confusion_matrix(actual, prediction, labels=[0, 1, 2])
        with (directory / 'final_val_confusion_matrix.csv').open('w', newline='', encoding='utf-8') as handle:
            writer = csv.writer(handle)
            writer.writerow(['actual\\pred', *classes])
            writer.writerows([name, *row.tolist()] for name, row in zip(classes, cm))
        rows = [{'Id': str(name), 'actual': classes[int(label)], 'prediction': classes[int(pred)],
                 'confidence': float(prob[pred]), **{c: float(v) for c, v in zip(classes, prob)}}
                for name, label, pred, prob in zip(names, actual, prediction, p)]
        write_csv(directory / 'validation_predictions.csv', rows)
        write_json(directory / 'run_metadata.json', {**result, 'scope': 'validation_nonzero_hs' if not mask.all() else 'validation_all',
                   'checkpoint_sha256': sha(checkpoint_path), 'manifest_sha256': sha(manifest)})
    history = [{key: row[key] for key in ('epoch', 'lr', 'train_loss', 'train_acc', 'val_loss', 'val_acc', 'epoch_time_sec')}
               for row in checkpoint['history_rows']]
    write_csv(output / 'sscfnet_checkpoint/training_history.csv', history)
    profile = yaml.safe_load((ROOT / 'src/configs/experiments/sg_cfnet_multimodal.yaml').read_text(encoding='utf-8'))
    profile = {key: value for key, value in profile.items() if key in {
        'MODEL_NAME', 'FUSION_TYPE', 'DROPOUT_P', 'LABEL_SMOOTHING', 'BATCH_SIZE', 'EPOCHS',
        'EARLY_STOPPING_PATIENCE', 'LR', 'HEAD_LR', 'BACKBONE_LR', 'OPTIMIZER', 'WEIGHT_DECAY',
        'SCHEDULER', 'T_MAX', 'ETA_MIN', 'UNFREEZE_EPOCH', 'SAVE_BEST_METRIC', 'RGB_PRETRAINED'}}
    modules = {name: sum(p.numel() for p in getattr(engine.dl.model, name).parameters())
               for name in ('rgb_branch', 'rgb_head', 'hs_branch', 'ms_branch', 'spectral_head', 'gate_fc')}
    hybrid = next(row for row in comparison if row['id'] == 'hybrid_v6_validation')
    overview = {'schema_version': 1, 'generated_at': datetime.now(timezone.utc).isoformat(),
        'dataset': dataset, 'class_to_idx': mapping, 'weights': engine.weights,
        'artifacts': [{'kind': 'ensemble', 'name': model_path.name, 'sha256': sha(model_path), 'bytes': model_path.stat().st_size},
                      {'kind': 'dl', 'name': checkpoint_path.name, 'sha256': sha(checkpoint_path), 'bytes': checkpoint_path.stat().st_size}],
        'dl_checkpoint': {key: checkpoint[key] for key in ('epoch', 'best_epoch', 'best_val_acc', 'best_val_f1', 'best_val_loss')},
        'history': {'rows': len(history), 'first_epoch': history[0]['epoch'], 'last_epoch': history[-1]['epoch'],
                    'saved_epoch_seconds': sum(row['epoch_time_sec'] for row in history)},
        'training_profile': profile, 'parameter_counts': modules, 'total_parameters': sum(modules.values()),
        'svm': {'C': engine.svm[-1].C, 'kernel': engine.svm[-1].kernel, 'probability': engine.svm[-1].probability,
                'support_vectors': len(engine.svm[-1].support_), 'fit_samples': int(engine.svm[0].n_samples_seen_), 'features': engine.svm.n_features_in_},
        'lr': {'C': engine.lr[-1].C, 'max_iter': engine.lr[-1].max_iter, 'fit_samples': int(engine.lr[0].n_samples_seen_)},
        'checkpoint_metrics': engine.metrics, 'comparison': comparison,
        'hybrid_metadata_reproduced': bool(np.isclose(hybrid['accuracy'], engine.metrics['val_acc']) and
                                           np.isclose(hybrid['macro_f1'], engine.metrics['val_f1']))}
    write_json(output / 'project_overview.json', overview)
    print(json.dumps({'output': str(output), 'comparison': comparison, 'metadata_reproduced': overview['hybrid_metadata_reproduced']}, ensure_ascii=True), flush=True)


if __name__ == '__main__':
    main()
