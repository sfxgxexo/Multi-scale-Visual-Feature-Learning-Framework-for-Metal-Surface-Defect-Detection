# Model Configuration
norm_cfg = dict(type='BN', requires_grad=True)
crop_size = (240, 240)

# 数据预处理 (使用ConvNeXt的标准归一化)
data_preprocessor = dict(
    type='SegDataPreProcessor',
    mean=[0.485, 0.456, 0.406],  # ImageNet归一化
    std=[0.229, 0.224, 0.225],
    bgr_to_rgb=True,
    pad_val=0,
    seg_pad_val=255,
    size=crop_size)

# 模型架构
checkpoint_file = 'https://download.openmmlab.com/mmclassification/v0/convnext/downstream/convnext-large_3rdparty_in21k_20220301-e6e0ea0a.pth'
model = dict(
    type='EncoderDecoder',
    data_preprocessor=data_preprocessor,
    backbone=dict(
        type='mmpretrain.ConvNeXt',
        arch='large',
        out_indices=[2, 3],  # 只输出最后两个阶段特征，长度为2
        drop_path_rate=0.4,
        layer_scale_init_value=1.0,
        gap_before_final_norm=False,
        init_cfg=dict(
            type='Pretrained',
            checkpoint=checkpoint_file,
            prefix='backbone.'
        )
    ),
    decode_head=dict(
        type='DDRHead',
        in_channels=1536,
        channels=512,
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
    auxiliary_head=None,
    train_cfg=dict(),
    test_cfg=dict(mode='whole')
)



data_root = 'data/NEU/'
dataset_type = 'NEUDataset'
default_hooks = dict(
    checkpoint=dict(
        by_epoch=False,
        interval=454,
        max_keep_ckpts=1,
        rule='greater',
        save_best=[
            'mPrecision',
        ],
        type='CheckpointHook'),
    logger=dict(interval=50, log_metric_by_epoch=False, type='LoggerHook'),
    param_scheduler=dict(type='ParamSchedulerHook'),
    sampler_seed=dict(type='DistSamplerSeedHook'),
    timer=dict(type='IterTimerHook'),
    visualization=dict(type='SegVisualizationHook'))

default_scope = 'mmseg'
env_cfg = dict(
    cudnn_benchmark=True,
    dist_cfg=dict(backend='nccl'),
    mp_cfg=dict(mp_start_method='fork', opencv_num_threads=0))

launcher = 'none'
load_from = None
log_level = 'INFO'
log_processor = dict(by_epoch=False)

# 训练配置 (保持与原始DDRNet相同)
optim_wrapper = dict(
    type='OptimWrapper',
    optimizer=dict(type='AdamW', lr=6e-5, weight_decay=0.01),
    clip_grad=dict(max_norm=35, norm_type=2),
    paramwise_cfg=dict(
        custom_keys={
            'backbone': dict(lr_mult=0.1),  # 降低backbone学习率
            'norm': dict(decay_mult=0.)
        }))

param_scheduler = [
    dict(
        type='LinearLR', start_factor=0.001, by_epoch=False, begin=0, end=454),
    dict(
        type='CosineAnnealingLR',
        T_max=13613,
        by_epoch=False,
        begin=454,
        end=13613)
]



resume = False
test_cfg = dict(type='TestLoop')
test_pipeline = [
            dict(type='LoadImageFromFile'),
            dict(keep_ratio=True, scale=(
                240,
                240,
            ), type='Resize'),
            dict(reduce_zero_label=False, type='LoadAnnotations'),
            dict(type='PackSegInputs'),
        ]
test_dataloader = dict(
    batch_size=8,
    dataset=dict(
        data_prefix=dict(
            img_path='images/test', seg_map_path='annotations/test'),
        data_root=data_root,
        pipeline=test_pipeline,
        type=dataset_type),
    num_workers=8,
    persistent_workers=True,
    sampler=dict(shuffle=False, type='DefaultSampler'))
test_evaluator = dict(
    iou_metrics=[
        'mIoU',
        'mDice',
        'mFscore',
    ],
    nan_to_num=0.0,
    type='IoUMetric')
train_cfg = dict(max_iters=13613, type='IterBasedTrainLoop', val_interval=454) ## max_iter:120000->13613
train_dataloader = dict(
    batch_size=8,
    dataset=dict(
        data_prefix=dict(
            img_path='images/train', seg_map_path='annotations/train'),
        data_root=data_root,
        pipeline=[
            dict(type='LoadImageFromFile'),
            dict(reduce_zero_label=False, type='LoadAnnotations'),
            dict(
                keep_ratio=True,
                ratio_range=(
                    0.8,
                    1.2,
                ),
                scale=(
                    240,
                    240,
                ),
                type='RandomResize'),##
            dict(cat_max_ratio=0.9, crop_size=(
                240,
                240,
            ), type='RandomCrop'),
            dict(keep_ratio=False, scale=(
                240,
                240,
            ), type='Resize'),
            dict(prob=0.5, type='RandomFlip'),
            dict(
                brightness_delta=10,
                contrast_range=(
                    0.9,
                    1.1,
                ),
                hue_delta=5,
                saturation_range=(
                    0.9,
                    1.1,
                ),
                type='PhotoMetricDistortion'),
            dict(type='PackSegInputs'),
        ],
        type=dataset_type),
    num_workers=8,
    persistent_workers=True,
    sampler=dict(shuffle=True, type='InfiniteSampler'))##
tta_pipeline = [
    dict(backend_args=None, type='LoadImageFromFile'),
    dict(
        transforms=[
            [
                dict(keep_ratio=True, scale_factor=0.8, type='Resize'),
                dict(keep_ratio=True, scale_factor=0.9, type='Resize'),
                dict(keep_ratio=True, scale_factor=1.0, type='Resize'),
                dict(keep_ratio=True, scale_factor=1.1, type='Resize'),
                dict(keep_ratio=True, scale_factor=1.2, type='Resize'),
            ],
            [
                dict(direction='horizontal', prob=0.0, type='RandomFlip'),
                dict(direction='horizontal', prob=1.0, type='RandomFlip'),
            ],
            [
                dict(type='LoadAnnotations'),
            ],
            [
                dict(type='PackSegInputs'),
            ],
        ],
        type='TestTimeAug'),
]
val_cfg = dict(type='ValLoop')
val_dataloader = dict(
    batch_size=8,
    dataset=dict(
        data_prefix=dict(
            img_path='images/test', seg_map_path='annotations/test'),
        data_root=data_root,
        pipeline=test_pipeline,
        type=dataset_type),
    num_workers=8,
    persistent_workers=True,
    sampler=dict(shuffle=False, type='DefaultSampler'))
val_evaluator = test_evaluator


vis_backends = [
    dict(type='LocalVisBackend'),
]
# 可视化与日志 (使用WandB)
visualizer = dict(
    type='SegLocalVisualizer',
    vis_backends=[
        dict(type='LocalVisBackend'),
        dict(type='TensorboardVisBackend',  # ← 改这里
             save_dir='work_dirs/NEU_ConvNeXt_DDRHead/tb_logs'  # 可选，指定日志目录
             )
    ],
    name='visualizer')


work_dir = './work_dirs/NEU_ConvNeXt_DDRHead'