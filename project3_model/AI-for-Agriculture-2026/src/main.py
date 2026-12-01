import os
import shutil
from src.opts import parse_args
import torch
import torch.nn as nn
import torch.optim as optim
from torch.utils.data import DataLoader
import pandas as pd
import numpy as np

from src.modules.utils import load_config, set_seed, get_filename_crossplatform, label_from_filename
from src.modules.dataset import (
    RGBDataset,
    RGBTestDataset,
    MultimodalDataset,
    MultimodalTestDataset,
    get_transforms,
    load_split_manifest,
    print_split_summary,
    save_split_audit,
    split_dataset,
)
from src.models.model import build_model, build_multimodal_model
from src.modules.splits import load_physical_split
from src.modules.trainer import Trainer
from src.modules.evaluate import Evaluator
from src.modules.inference import Inferencer
from src.modules.reporting import (
    save_classification_report_artifacts,
    save_confusion_matrix_artifacts,
    log_experiment_to_csv,
)


IMAGE_EXTENSIONS = (".png", ".jpg", ".jpeg")


def list_image_files(img_dir):
    return sorted([
        f for f in os.listdir(img_dir)
        if f.lower().endswith(IMAGE_EXTENSIONS)
    ])

def main():
    args = parse_args()
    
    # Load config from YAMLs
    cfg = load_config(args.configs)

    # Override CLI options if provided
    if getattr(args, 'device', None):
        cfg.DEVICE = args.device
    if getattr(args, 'epochs', None):
        cfg.EPOCHS = args.epochs
    if getattr(args, 'batch_size', None):
        cfg.BATCH_SIZE = args.batch_size
    if getattr(args, 'lr', None):
        cfg.LR = args.lr
    if getattr(args, 'model_name', None):
        cfg.MODEL_NAME = args.model_name
    if getattr(args, 'input_mode', None):
        cfg.INPUT_MODE = args.input_mode

    # VAL_RGB_DIR là submission set (không có label) → dùng làm TEST_RGB_DIR.
    # Nếu cần validation nội bộ thì bật VAL_SPLIT > 0 trong train.yaml.
    if not getattr(cfg, 'TEST_RGB_DIR', None):
        if getattr(cfg, 'VAL_RGB_DIR', None):
            cfg.TEST_RGB_DIR = cfg.VAL_RGB_DIR
    
    # Automatically override paths if --data_dir is provided
    if hasattr(args, 'data_dir') and args.data_dir:
        cfg.DATA_DIR      = args.data_dir
        cfg.TRAIN_DIR     = os.path.join(cfg.DATA_DIR, 'train')
        cfg.TRAIN_RGB_DIR = os.path.join(cfg.TRAIN_DIR, 'RGB')
        cfg.TRAIN_HS_DIR  = os.path.join(cfg.TRAIN_DIR, 'HS')
        cfg.TRAIN_MS_DIR  = os.path.join(cfg.TRAIN_DIR, 'MS')

        validation_path = os.path.join(cfg.DATA_DIR, 'validation')
        for modality in ('RGB', 'HS', 'MS'):
            cfg[f'VALIDATION_{modality}_DIR'] = (
                os.path.join(validation_path, modality) if os.path.isdir(validation_path) else None)
        supplied_manifest = os.path.join(cfg.DATA_DIR, 'split_manifest.csv')
        if os.path.isfile(supplied_manifest):
            cfg.SPLIT_MANIFEST_PATH = supplied_manifest

        val_path = os.path.join(cfg.DATA_DIR, 'val')
        test_path = os.path.join(cfg.DATA_DIR, 'test')
        if os.path.exists(val_path):
            cfg.VAL_RGB_DIR  = os.path.join(val_path, 'RGB')
            cfg.VAL_HS_DIR   = os.path.join(val_path, 'HS')
            cfg.VAL_MS_DIR   = os.path.join(val_path, 'MS')
            cfg.TEST_RGB_DIR = cfg.VAL_RGB_DIR   # submission set
            cfg.TEST_HS_DIR  = cfg.VAL_HS_DIR
            cfg.TEST_MS_DIR  = cfg.VAL_MS_DIR
        if os.path.exists(test_path):
            cfg.TEST_RGB_DIR = os.path.join(test_path, 'RGB')
            cfg.TEST_HS_DIR  = os.path.join(test_path, 'HS')
            cfg.TEST_MS_DIR  = os.path.join(test_path, 'MS')

    if hasattr(args, 'submission_data_dir') and args.submission_data_dir:
        submission_val_path = os.path.join(args.submission_data_dir, 'val')
        if not os.path.exists(submission_val_path):
            raise FileNotFoundError(
                f"Không tìm thấy submission val dir: {submission_val_path}"
            )
        cfg.TEST_RGB_DIR = os.path.join(submission_val_path, 'RGB')
        cfg.TEST_HS_DIR  = os.path.join(submission_val_path, 'HS')
        cfg.TEST_MS_DIR  = os.path.join(submission_val_path, 'MS')
    
    if args.wandb:
        import wandb
        wandb_mode = getattr(args, 'wandb_mode', 'online')
        
        # Check for WANDB_API_KEY in environment or arguments
        wandb_api_key = os.environ.get("WANDB_API_KEY", args.wandb_api_key)
        if wandb_api_key:
            os.environ["WANDB_API_KEY"] = wandb_api_key
            
        base_lr = getattr(cfg, 'LR', getattr(cfg, 'HEAD_LR', 0.0001))
        run_name = args.wandb_run_name if args.wandb_run_name else f"{cfg.MODEL_NAME}_imgsize{cfg.IMG_SIZE}_batch{cfg.BATCH_SIZE}_lr{base_lr}"
        
        # Entity mặc định theo tài khoản của bạn
        entity = args.wandb_entity if args.wandb_entity else "thanhphat20502-studocu"

        try:
            run = wandb.init(
                project=args.wandb_project,
                entity=entity,
                name=run_name,
                mode=wandb_mode,
                config=dict(cfg)
            )
            wandb.config.update(vars(args))
            print(f"[WandB] Project URL : https://wandb.ai/{entity}/{args.wandb_project}")
            print(f"[WandB] Run Live    : {run.url if run else '(local)'}")
        except Exception as e:
            print(f"[WandB] Lỗi kết nối online ({e}). Tự động chuyển sang chế độ offline.")
            wandb.init(
                project=args.wandb_project,
                entity=entity,
                name=run_name,
                mode="offline",
                config=dict(cfg)
            )
            wandb.config.update(vars(args))
    
    # 1. Initialization
    set_seed(cfg.SEED)
    device = cfg.device
    print(f"Using device: {device}")
    output_dir = getattr(cfg, 'OUTPUT_DIR', None)
    if not output_dir:
        output_dir = os.path.join(getattr(cfg, 'ROOT_DIR', '.'), 'outputs')
        cfg.OUTPUT_DIR = output_dir
    os.makedirs(output_dir, exist_ok=True)
    print(f"[Output] Artifacts dir : {output_dir}")

    input_mode = str(getattr(cfg, "INPUT_MODE", "multimodal")).lower().replace("-", "_")
    if input_mode in {"rgb", "rgb_only", "single_rgb"}:
        is_multimodal = False
        mode_label = "RGB-only"
    elif input_mode in {"multimodal", "late_fusion", "hs_ms_rgb"}:
        is_multimodal = True
        mode_label = "Multimodal Late Fusion (HS + MS + RGB)"
    else:
        raise ValueError(
            f"INPUT_MODE không hợp lệ: {input_mode}. "
            "Dùng 'rgb' hoặc 'multimodal'."
        )
    print(f"[Mode] {mode_label}")
    
    # 2. Data Preparation
    tfm_train, tfm_val = get_transforms(cfg)

    # Validate đường dẫn bắt buộc
    train_rgb = getattr(cfg, 'TRAIN_RGB_DIR', None)
    test_rgb  = getattr(cfg, 'TEST_RGB_DIR',  None)
    if not train_rgb:
        raise AttributeError("Config thiếu 'TRAIN_RGB_DIR'. Kiểm tra lại YAML hoặc --data_dir.")
    if not os.path.exists(train_rgb):
        raise FileNotFoundError(f"Không tìm thấy TRAIN_RGB_DIR: {train_rgb}")
    if test_rgb and not os.path.exists(test_rgb):
        raise FileNotFoundError(f"Không tìm thấy TEST_RGB_DIR: {test_rgb}")

    # 2.1 Train labeled set.
    #     validation/: dùng folder validation vật lý nếu DATA_DIR đã được tách sẵn.
    #     SPLIT_MANIFEST_PATH: dùng split cố định đã tạo sẵn để công bằng giữa các lần thử.
    #     VAL_SPLIT=0.2: tách 20% từ train/ nếu không có manifest.
    #     VAL_SPLIT=0.0: dùng toàn bộ train/ cho final submit nếu không có manifest.
    #     val/RGB/ của competition không có label nên chỉ dùng cho submission.
    val_split = getattr(cfg, 'VAL_SPLIT', 0.2)
    split_manifest_cfg = getattr(cfg, 'SPLIT_MANIFEST_PATH', None)
    validation_rgb = getattr(cfg, 'VALIDATION_RGB_DIR', None)
    use_physical_validation = validation_rgb and os.path.exists(validation_rgb)
    if use_physical_validation:
        train_files, val_files, class_to_idx = load_physical_split(
            train_rgb, validation_rgb, split_manifest_cfg)
        print(f"[Split] Source        : physical folders ({cfg.TRAIN_DIR} + {os.path.dirname(validation_rgb)})")
    elif split_manifest_cfg:
        split_manifest_cfg = os.path.abspath(split_manifest_cfg)
        if not os.path.exists(split_manifest_cfg):
            print(f"[Split] WARNING: Chưa tìm thấy SPLIT_MANIFEST_PATH tại '{split_manifest_cfg}'.")
            print(f"[Split] Đang tự động tạo split cố định theo VAL_SPLIT={val_split}, SEED={cfg.SEED}...")
            train_files, val_files, class_to_idx = split_dataset(
                train_rgb, val_split=val_split, seed=cfg.SEED
            )
            manifest_dir = os.path.dirname(split_manifest_cfg)
            os.makedirs(manifest_dir, exist_ok=True)
            save_split_audit(manifest_dir, train_files, val_files, class_to_idx)
            print(f"[Split] Đã lưu manifest mới cố định vào: {split_manifest_cfg}")
        else:
            train_files, val_files, class_to_idx = load_split_manifest(
                split_manifest_cfg, img_dir=train_rgb
            )
            print(f"[Split] Source        : fixed manifest ({split_manifest_cfg})")
    else:
        train_files, val_files, class_to_idx = split_dataset(
            train_rgb, val_split=val_split, seed=cfg.SEED
        )
        print(f"[Split] Source        : generated by VAL_SPLIT={val_split} SEED={cfg.SEED}")
    print_split_summary(train_files, val_files, class_to_idx)
    split_audit_dir = getattr(cfg, 'ROOT_DIR', getattr(cfg, 'CHECKPOINT_DIR', '.'))
    split_manifest_path, split_summary_path = save_split_audit(
        split_audit_dir, train_files, val_files, class_to_idx
    )
    print(f"[Split] Manifest saved : {split_manifest_path}")
    print(f"[Split] Summary saved  : {split_summary_path}")

    train_hs = getattr(cfg, 'TRAIN_HS_DIR', os.path.join(cfg.TRAIN_DIR, 'HS') if hasattr(cfg, 'TRAIN_DIR') else train_rgb.replace('RGB', 'HS'))
    train_ms = getattr(cfg, 'TRAIN_MS_DIR', os.path.join(cfg.TRAIN_DIR, 'MS') if hasattr(cfg, 'TRAIN_DIR') else train_rgb.replace('RGB', 'MS'))
    validation_hs = getattr(cfg, 'VALIDATION_HS_DIR', None)
    validation_ms = getattr(cfg, 'VALIDATION_MS_DIR', None)
    if use_physical_validation and is_multimodal:
        for name, path in {
            "VALIDATION_HS_DIR": validation_hs,
            "VALIDATION_MS_DIR": validation_ms,
        }.items():
            if not path or not os.path.exists(path):
                raise FileNotFoundError(f"Không tìm thấy {name}: {path}")

    if is_multimodal:
        train_ds = MultimodalDataset(
            train_hs,
            train_ms,
            train_rgb,
            transform=tfm_train,
            file_list=train_files,
            class_to_idx=class_to_idx,
        )
    else:
        train_ds = RGBDataset(
            train_rgb,
            transform=tfm_train,
            file_list=train_files,
            class_to_idx=class_to_idx,
        )

    val_ds = None
    if val_files:
        val_rgb_dir = validation_rgb if use_physical_validation else train_rgb
        if is_multimodal:
            val_hs_dir = validation_hs if use_physical_validation else train_hs
            val_ms_dir = validation_ms if use_physical_validation else train_ms
            val_ds = MultimodalDataset(
                val_hs_dir,
                val_ms_dir,
                val_rgb_dir,
                transform=tfm_val,
                file_list=val_files,
                class_to_idx=class_to_idx,
            )
        else:
            val_ds = RGBDataset(
                val_rgb_dir,
                transform=tfm_val,
                file_list=val_files,
                class_to_idx=class_to_idx,
            )

    # 2.2 Submission test set (val/{RGB,HS,MS}/ — đủ cả 3 modality, không có label)
    if test_rgb and os.path.exists(test_rgb):
        if is_multimodal:
            test_hs = getattr(cfg, 'TEST_HS_DIR', test_rgb.replace('RGB', 'HS'))
            test_ms = getattr(cfg, 'TEST_MS_DIR', test_rgb.replace('RGB', 'MS'))
            test_ds = MultimodalTestDataset(test_hs, test_ms, test_rgb, transform=tfm_val)
        else:
            test_ds = RGBTestDataset(test_rgb, transform=tfm_val)
    else:
        print("[WARN] TEST_RGB_DIR chưa được cấu hình → bỏ qua bước inference.")
        test_ds = None

    # Create dataloaders
    train_loader = DataLoader(train_ds, batch_size=cfg.BATCH_SIZE, shuffle=True,  num_workers=0)
    val_loader   = DataLoader(val_ds,   batch_size=cfg.BATCH_SIZE, shuffle=False, num_workers=0) if val_ds else None
    test_loader  = DataLoader(test_ds,  batch_size=cfg.BATCH_SIZE, shuffle=False, num_workers=0) if test_ds else None

    print(f"[Data] Mode          : {mode_label}")
    print(f"[Data] TRAIN_RGB_DIR : {train_rgb}")
    print(f"[Data] TEST_RGB_DIR  : {test_rgb or '(không có)'}")
    print(f"[Data] Val split     : {val_split*100:.0f}%  |  "
          f"train={len(train_ds)}  val={len(val_ds) if val_ds else 0}  "
          f"test={len(test_ds) if test_ds else 0}")
    print(f"[Data] Classes       : {class_to_idx}")
    class_names = [train_ds.idx_to_class[i] for i in range(len(class_to_idx))]
    
    # 3. Model Definition
    if is_multimodal:
        model = build_multimodal_model(cfg=cfg, device=device)
    else:
        model = build_model(
            cfg=cfg,
            device=device,
            pretrained=getattr(cfg, 'RGB_PRETRAINED', True),
            dropout_p=getattr(cfg, 'DROPOUT_P', 0.0),
        )

    unfreeze_epoch = getattr(cfg, 'UNFREEZE_EPOCH', 0)
    if unfreeze_epoch > 1:
        if hasattr(model, 'freeze_rgb_branch'):
            model.freeze_rgb_branch()
        elif hasattr(model, 'freeze_backbone'):
            model.freeze_backbone()
        else:
            print("[WARN] Model does not have freeze_backbone method. Cannot perform two-stage fine-tuning.")

    # 4. Training Setup
    label_smoothing = getattr(cfg, 'LABEL_SMOOTHING', 0.0)
    class_weights = getattr(cfg, 'CLASS_WEIGHTS', None)
    if class_weights is not None:
        loss_weight = torch.tensor(class_weights, dtype=torch.float, device=device)
        print(f"[Loss] Áp dụng Class Weights: {class_weights}")
    else:
        loss_weight = None
    criterion = nn.CrossEntropyLoss(weight=loss_weight, label_smoothing=label_smoothing)
    
    # Optimizer configuration
    opt_name = getattr(cfg, 'OPTIMIZER', 'Adam').lower()
    weight_decay = getattr(cfg, 'WEIGHT_DECAY', 0.0)
    
    base_lr = getattr(cfg, 'LR', getattr(cfg, 'HEAD_LR', 0.0001))
    backbone_lr = getattr(cfg, 'BACKBONE_LR', None)
    head_lr = getattr(cfg, 'HEAD_LR', base_lr)
    
    if backbone_lr is not None and (hasattr(model, 'backbone') or hasattr(model, 'rgb_branch')):
        head_params = []
        backbone_params = []
        for name, param in model.named_parameters():
            if ('backbone' in name and 'fc' not in name) or 'rgb_branch' in name:
                backbone_params.append(param)
            else:
                head_params.append(param)
        param_groups = [
            {'params': backbone_params, 'lr': backbone_lr},
            {'params': head_params, 'lr': head_lr}
        ]
        print(f"[Optimizer] Parameter Groups: Backbone LR={backbone_lr}, Head/Spectral LR={head_lr}")
    else:
        param_groups = model.parameters()

    if opt_name == 'adamw':
        optimizer = optim.AdamW(param_groups, lr=base_lr, weight_decay=weight_decay)
    elif opt_name == 'sgd':
        momentum = getattr(cfg, 'MOMENTUM', 0.9)
        optimizer = optim.SGD(param_groups, lr=base_lr, momentum=momentum, weight_decay=weight_decay)
    else:
        optimizer = optim.Adam(param_groups, lr=base_lr, weight_decay=weight_decay)

    # Scheduler configuration
    scheduler = None
    sched_name = getattr(cfg, 'SCHEDULER', 'ReduceLROnPlateau' if val_loader is not None else None)
    if sched_name:
        sched_name = sched_name.lower()
        if sched_name == 'steplr':
            step_size = getattr(cfg, 'STEP_SIZE', 10)
            gamma = getattr(cfg, 'GAMMA', 0.1)
            scheduler = optim.lr_scheduler.StepLR(optimizer, step_size=step_size, gamma=gamma)
        elif sched_name == 'cosine':
            t_max = getattr(cfg, 'T_MAX', cfg.EPOCHS)
            eta_min = getattr(cfg, 'ETA_MIN', 0)
            scheduler = optim.lr_scheduler.CosineAnnealingLR(optimizer, T_max=t_max, eta_min=eta_min)
        elif sched_name == 'reducelronplateau' and val_loader is not None:
            factor = getattr(cfg, 'FACTOR', 0.5)
            patience = getattr(cfg, 'PATIENCE', 3)
            scheduler = optim.lr_scheduler.ReduceLROnPlateau(optimizer, mode='max', factor=factor, patience=patience)

    mode_prefix = "multimodal" if is_multimodal else "rgb"
    save_name = f"{mode_prefix}_{cfg.MODEL_NAME}_imgsize{cfg.IMG_SIZE}_batch{cfg.BATCH_SIZE}_epoch{cfg.EPOCHS}_lr{base_lr}.pth"
    os.makedirs(getattr(cfg, 'CHECKPOINT_DIR', 'checkpoints'), exist_ok=True)
    save_path = os.path.join(cfg.CHECKPOINT_DIR, save_name)
    
    # 5. Training
    trainer = Trainer(
        model=model,
        train_loader=train_loader,
        val_loader=val_loader,
        criterion=criterion,
        optimizer=optimizer,
        scheduler=scheduler,
        device=device,
        save_path=save_path,
        epochs=cfg.EPOCHS,
        is_multimodal=is_multimodal,
        output_dir=output_dir,
        class_names=class_names,
        serving_config={"model_name": cfg.MODEL_NAME, "image_size": cfg.IMG_SIZE,
                        "dropout": getattr(cfg, "DROPOUT_P", 0.3 if is_multimodal else 0.0),
                        "fusion_type": getattr(cfg, "FUSION_TYPE", "ss_cfnet")},
        log_batch_every=getattr(cfg, 'LOG_BATCH_EVERY_N', 0),
        log_confusion_every=getattr(cfg, 'LOG_CONFUSION_EVERY_N', 1),
        unfreeze_epoch=unfreeze_epoch,
        unfreeze_target=getattr(cfg, 'UNFREEZE_TARGET', 'all'),
        early_stopping_patience=getattr(cfg, 'EARLY_STOPPING_PATIENCE', 0),
        save_best_metric=getattr(cfg, 'SAVE_BEST_METRIC', 'val_loss'),
    )
    
    history = trainer.train(resume_path=args.resume)
    
    # 6. Evaluation (chỉ chạy khi có val split nội bộ)
    y_true, y_pred, report_dict = None, None, {}
    eval_artifact_paths = {}
    if val_loader is not None:
        evaluator = Evaluator(model, val_loader, device, class_names, is_multimodal=is_multimodal)
        print(
            f"[Eval] Loading BEST checkpoint for final validation: {save_path} "
            f"(best_epoch={trainer.best_epoch}, best_val_acc={trainer.best_val_acc:.4f})"
        )
        y_true, y_pred, report_dict = evaluator.evaluate(model_path=save_path)
        eval_artifact_paths.update(save_classification_report_artifacts(
            report_dict,
            output_dir,
            prefix="final_val",
        ))
        eval_artifact_paths.update({
            f"confusion_{key}": value
            for key, value in save_confusion_matrix_artifacts(
                y_true,
                y_pred,
                class_names,
                output_dir,
                prefix="final_val",
            ).items()
            if value
        })
        print("[Output] Final validation artifacts:")
        for path in eval_artifact_paths.values():
            print(f"  - {path}")
            
        # Log experiment details to CSV
        val_acc = report_dict.get("accuracy", trainer.best_val_acc)
        val_f1 = report_dict.get("macro avg", {}).get("f1-score", "")
        best_epoch = trainer.best_epoch
        
        lr_first = trainer.history_rows[0]["lr"] if len(trainer.history_rows) > 0 else getattr(cfg, "LR", 0.0)
        lr_after = trainer.history_rows[trainer.best_epoch - 1]["lr"] if (len(trainer.history_rows) >= trainer.best_epoch and trainer.best_epoch > 0) else lr_first
        
        metrics = {
            "val_acc": val_acc,
            "val_f1": val_f1,
            "best_epoch": best_epoch,
            "lr_first": lr_first,
            "lr_after": lr_after,
        }
        
        cm_png_path = eval_artifact_paths.get("confusion_png", "")
        if cm_png_path:
            cm_png_path = os.path.relpath(cm_png_path, getattr(cfg, "ROOT_DIR", "."))
            
        csv_log_path = os.path.join(getattr(cfg, "ROOT_DIR", "."), "experiments.csv")
        log_experiment_to_csv(csv_log_path, cfg, metrics, cm_png_path)
        print(f"[Output] Experiment logged to {csv_log_path}")
    else:
        print("[INFO] Không có labeled validation split → bỏ qua classification report.")
        
        # Log experiment details anyway (without validation metrics)
        lr_first = trainer.history_rows[0]["lr"] if len(trainer.history_rows) > 0 else getattr(cfg, "LR", 0.0)
        lr_after = trainer.history_rows[trainer.best_epoch - 1]["lr"] if (len(trainer.history_rows) >= trainer.best_epoch and trainer.best_epoch > 0) else lr_first
        
        metrics = {
            "val_acc": "",
            "val_f1": "",
            "best_epoch": trainer.best_epoch,
            "lr_first": lr_first,
            "lr_after": lr_after,
        }
        
        csv_log_path = os.path.join(getattr(cfg, "ROOT_DIR", "."), "experiments.csv")
        log_experiment_to_csv(csv_log_path, cfg, metrics, "")
        print(f"[Output] Experiment logged to {csv_log_path}")

    # 7. Inference (trên submission set — val/{RGB,HS,MS}/ không nhãn)
    if test_loader is not None:
        inferencer = Inferencer(model, test_loader, device, train_ds.idx_to_class, is_multimodal=is_multimodal)
        submission_path = os.path.join(cfg.ROOT_DIR, "submission.csv")
        print(
            f"[Inference] Loading BEST checkpoint for submission: {save_path} "
            f"(best_epoch={trainer.best_epoch})"
        )
        inferencer.predict(model_path=save_path, output_csv=submission_path)
        output_submission_path = os.path.join(output_dir, "submission.csv")
        if submission_path != output_submission_path:
            shutil.copy2(submission_path, output_submission_path)
            print(f"[Output] Submission copy : {output_submission_path}")
    else:
        submission_path = None
        print("[INFO] Không có test set → bỏ qua inference.")
    
    if args.wandb:
        import wandb
        
        # Log classification report metrics
        for class_name, metrics in report_dict.items():
            if isinstance(metrics, dict):
                for metric_name, value in metrics.items():
                    wandb.summary[f"eval/{class_name}/{metric_name}"] = value
            else:
                wandb.summary[f"eval/{class_name}"] = metrics
                
        # Log confusion matrix only when an internal labeled val split exists.
        if y_true is not None and y_pred is not None:
            wandb.log({"conf_mat" : wandb.plot.confusion_matrix(probs=None,
                            y_true=y_true, preds=y_pred,
                            class_names=class_names)})
            
        cm_png = eval_artifact_paths.get("confusion_png")
        if cm_png and os.path.exists(cm_png):
            wandb.log({
                "val/confusion_matrix_image": wandb.Image(cm_png, caption="Final Validation Confusion Matrix Heatmap"),
                "confusion_matrix_heatmap": wandb.Image(cm_png, caption="Validation Confusion Matrix")
            })

        # Save output files as artifact for easy retrieval.
        if os.path.exists(output_dir):
            output_artifact = wandb.Artifact('kaggle-output-files', type='dataset')
            output_artifact.add_dir(output_dir)
            wandb.log_artifact(output_artifact)
        
        # Save submission file as artifact
        if submission_path and os.path.exists(submission_path):
            artifact = wandb.Artifact('submission', type='dataset')
            artifact.add_file(submission_path)
            wandb.log_artifact(artifact)

        # Save split audit files as artifacts.
        split_artifact = wandb.Artifact('split-audit', type='dataset')
        for path in (split_manifest_path, split_summary_path):
            if os.path.exists(path):
                split_artifact.add_file(path)
        wandb.log_artifact(split_artifact)
        
        # Save best and last model checkpoint to wandb ("nhớ là lưu checkpoint trên wandb")
        upload_model = True
        if upload_model:
            print(f"[WandB] Đang đồng bộ checkpoint lên WandB Artifacts & Files...")
            best_model_artifact = wandb.Artifact('best-model', type='model')
            best_model_artifact.add_file(save_path)
            wandb.log_artifact(best_model_artifact)
            try:
                # On Windows, wandb.save() tries to symlink which fails with WinError 1314 unless Admin.
                # Copying directly into wandb.run.dir uploads cleanly to the Files tab.
                if wandb.run and hasattr(wandb.run, 'dir') and wandb.run.dir:
                    dest_file = os.path.join(wandb.run.dir, os.path.basename(save_path))
                    shutil.copy2(save_path, dest_file)
            except Exception as e:
                print(f"[WandB] Warning copy to run.dir: {e}")
            print(f"[WandB]  ✓ Đã upload best-model: {save_path}")
            
            last_save_path = save_path.replace('.pth', '_last.pth')
            if os.path.exists(last_save_path):
                last_model_artifact = wandb.Artifact('latest-model', type='model')
                last_model_artifact.add_file(last_save_path)
                wandb.log_artifact(last_model_artifact)
                try:
                    if wandb.run and hasattr(wandb.run, 'dir') and wandb.run.dir:
                        dest_last = os.path.join(wandb.run.dir, os.path.basename(last_save_path))
                        shutil.copy2(last_save_path, dest_last)
                except Exception as e:
                    print(f"[WandB] Warning copy last to run.dir: {e}")
                print(f"[WandB]  ✓ Đã upload latest-model: {last_save_path}")
        
        wandb.finish()

if __name__ == "__main__":
    main()
