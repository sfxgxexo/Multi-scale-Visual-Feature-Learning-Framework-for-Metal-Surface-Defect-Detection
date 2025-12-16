_base_ = [
    '../_base_/default_runtime.py',
]

# 权重地址
checkpoint = 'https://download.openmmlab.com/mmsegmentation/v0.5/ddrnet/pretrain/ddrnet23-in1kpre_3rdparty-9ca29f62.pth'
 
# 图像裁剪尺寸
crop_size = (240, 240)

# 预处理配置
data_preprocessor = dict(
    type='SegDataPreProcessor',
    mean=[123.675, 116.28, 103.53],
    std=[58.395, 57.12, 57.375],
    bgr_to_rgb=True,
    pad_val=0,
    seg_pad_val=255,
    size=crop_size
)

# BN 配置
norm_cfg = dict(type='BN', requires_grad=True)

# 模型配置
model = dict(
    type='EncoderDecoder',
    data_preprocessor=data_preprocessor,
    backbone=dict(
        type='DDRNet',
        in_channels=3,
        channels=64,
        ppm_channels=128,
        align_corners=False,
        norm_cfg=norm_cfg,
        init_cfg=dict(type='Pretrained', checkpoint=checkpoint)
    ),
    decode_head=dict(
        type='DDRHead',
        in_channels=64 * 4,
        channels=64,
        dropout_ratio=0.1,
        num_classes=4,
        align_corners=False,
        norm_cfg=norm_cfg,
        loss_decode=[
            dict(
                type='OhemCrossEntropy',
                thres=0.9,
                min_kept=131072,
                loss_weight=1.0,
                class_weight=[0.39, 0.70, 0.60, 0.61]
            ),
            dict(
                type='OhemCrossEntropy',
                thres=0.9,
                min_kept=131072,
                loss_weight=0.4,
                class_weight=[0.39, 0.70, 0.60, 0.61]
            )
        ]
    ),
    train_cfg=dict(),
    test_cfg=dict(mode='whole')
)

# 数据集路径与类型
data_root = 'data/NEU/'
dataset_type = 'NEUDataset'

# dataloader 配置
train_dataloader = dict(
    batch_size=8,
    dataset=dict(
        type=dataset_type,
        data_root=data_root,
        data_prefix=dict(
            img_path='images/train',
            seg_map_path='annotations/train'
        ),
        pipeline=[
            dict(type='LoadImageFromFile'),
            dict(type='LoadAnnotations', reduce_zero_label=False),
            dict(type='RandomResize', scale=crop_size, ratio_range=(0.8, 1.2), keep_ratio=True),
            dict(type='RandomCrop', crop_size=crop_size, cat_max_ratio=0.9),
            dict(type='Resize', scale=crop_size, keep_ratio=False),
            dict(type='RandomFlip', prob=0.5),
            dict(
                type='PhotoMetricDistortion',
                brightness_delta=10,
                contrast_range=(0.9, 1.1),
                saturation_range=(0.9, 1.1),
                hue_delta=5
            ),
            dict(type='PackSegInputs')
        ]
    ),
    num_workers=8,
    persistent_workers=True,
    sampler=dict(type='InfiniteSampler', shuffle=True)
)

val_dataloader = dict(
    batch_size=8,
    dataset=dict(
        type=dataset_type,
        data_root=data_root,
        data_prefix=dict(
            img_path='images/test',
            seg_map_path='annotations/test'
        ),
        pipeline=[
            dict(type='LoadImageFromFile'),
            dict(type='Resize', scale=crop_size, keep_ratio=True),
            dict(type='LoadAnnotations', reduce_zero_label=False),
            dict(type='PackSegInputs')
        ]
    ),
    num_workers=8,
    persistent_workers=True,
    sampler=dict(type='DefaultSampler', shuffle=False)
)

test_dataloader = val_dataloader

# 评估器
val_evaluator = dict(
    type='IoUMetric',
    iou_metrics=['mIoU', 'mDice', 'mFscore'],
    nan_to_num=0.0
)
test_evaluator = val_evaluator

# 优化器与学习率调度
optim_wrapper = dict(
    type='OptimWrapper',
    optimizer=dict(type='AdamW', lr=6e-5, weight_decay=0.01),
    clip_grad=dict(max_norm=35, norm_type=2)
)

param_scheduler = [
    dict(type='LinearLR', start_factor=0.001, by_epoch=False, begin=0, end=454),
    dict(type='CosineAnnealingLR', T_max=13613, by_epoch=False, begin=454, end=13613)
]

# 训练流程
train_cfg = dict(type='IterBasedTrainLoop', max_iters=13613, val_interval=454)
val_cfg = dict(type='ValLoop')
test_cfg = dict(type='TestLoop')

# Hook 配置
default_hooks = dict(
    timer=dict(type='IterTimerHook'),
    logger=dict(type='LoggerHook', interval=50, log_metric_by_epoch=False),
    param_scheduler=dict(type='ParamSchedulerHook'),
    checkpoint=dict(
        type='CheckpointHook',
        by_epoch=False,
        interval=454,
        max_keep_ckpts=1,
        save_best=['mPrecision'],
        rule='greater'
    ),
    sampler_seed=dict(type='DistSamplerSeedHook'),
    visualization=dict(type='SegVisualizationHook', draw=True, interval=50)
)

# WandB 可视化
visualizer = dict(
    type='SegLocalVisualizer',
    vis_backends=[
        dict(type='LocalVisBackend'),
        dict(
            type='WandbVisBackend',
            init_kwargs=dict(
                project='defect_segmentation_project',
                name='DDRnet_baseline_run'
            )
        )
    ],
    name='visualizer'
)

# 运行环境配置
env_cfg = dict(
    cudnn_benchmark=True,
    dist_cfg=dict(backend='nccl'),
    mp_cfg=dict(mp_start_method='fork', opencv_num_threads=0)
)

default_scope = 'mmseg'
env_cfg = dict(
    cudnn_benchmark=True,
    mp_cfg=dict(mp_start_method='fork', opencv_num_threads=0),
    dist_cfg=dict(backend='nccl'),
)
vis_backends = [
    dict(type='LocalVisBackend'),
]
visualizer = dict(
    name='visualizer',
    type='SegLocalVisualizer',
    vis_backends=[
        dict(type='LocalVisBackend'),
        dict(type='TensorboardVisBackend',  # ← 改这里
             save_dir='work_dirs/tb_logs'  # 可选，指定日志目录
             )
    ])

log_processor = dict(by_epoch=False)
log_level = 'INFO'
load_from = None
resume = False

# tta_model = dict(type='SegTTAModel')

# 其他配置
default_scope = 'mmseg'
log_level = 'INFO'
resume = False
launcher = 'none'
log_processor = dict(by_epoch=False)
work_dir = './work_dirs/NEU_DDRNet_Baseline'
randomness = dict(seed=304)
